// IVFHyperHullIndex: a two-level IVF over PCA space, searched through quantized cell "hulls" and member sketches,
// with an SQ8, FP16, or TieredQ final rerank (the production path of ann-prototypes/hyperhull-ivf, #55/#67).
//
// Build: PCA basis (pca_dims, zero-padded past the input width) from a seeded sample; coarse lists by e-means in PCA
// space; fine cells by e-means inside each list; 4-bit Gaussian-clipped codes of every fine centroid and of every row's
// residual to its fine centroid ("sketch"), stored bit-plane split (2-bit MSBs of the first 128 PCA dims scanned first,
// the rest completed for survivors); optional k-NN graph from a self-search with reverse edges.
// Search per query: project, rank coarse lists on the first coarse_dims PCA dims, rank the shortlisted lists' fine cells
// (MSB pass, then exact 4-bit for the best), scan the selected cells' sketches (MSB pass, then exact 4-bit for the best
// `refine`), rerank the best `rerank` with the final store, optionally expand graph neighbours of the best results.
// L2 routing (normalize rows and queries for cosine); scores are -|q - x|^2 from the final store (larger is better;
// with final_stage == tieredq and final_metric cosine/inner_product, scores are 2 * sim - 2, matching -|q - x|^2 on
// unit-normalized vectors).
#pragma once
#include "tieredq/tieredq.h"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace tq {
// Rows the final rerank reads: per-dimension min/max uint8 (dimensions bytes per row), binary16 (2x), or compact
// TieredQ codes (final_code_bits / 8 + 5 bytes per row).
enum class IVFHyperHullFinal : uint32_t { sq8 = 0, fp16 = 1, tieredq = 2 };
// How the build keeps the rows' PCA projections (rows x pca_dims) between stages: held as float32 or float16, or
// not held and re-projected by each stage (stream: lowest RAM, costs projections in proportion to dimensions).
// fp16 and stream yield a slightly different, equivalent partition.
enum class IVFHyperHullProjections : uint32_t { fp32 = 0, fp16 = 1, stream = 2 };

// Search widths; IVFHyperHullIndex::search_params(effort) derives them from the index's list count.
struct IVFHyperHullSearch {
  uint32_t shortlist = 32;    // coarse lists whose fine cells are ranked
  uint32_t fine_cells = 80;   // fine cells whose sketches are scanned
  uint32_t rerank = 20;       // sketch survivors scored by the final store
  uint32_t refine = 140;      // MSB-pass survivors completed to exact 4-bit sketch scores (0: rank on the MSB pass)
  uint32_t hops = 1;          // graph expansion rounds (ignored without a graph)
  uint32_t expand_from = 16;  // best results whose neighbours are expanded per round
  uint32_t expand_k = 16;     // neighbours per expanded result
  uint32_t expand_exact = 8;  // expanded neighbours scored by the final store per round
  uint32_t ef = 0;            // best-first graph search beam width (> 0 replaces fixed-hop expand when a graph exists)
  TieredQKernel kernel = TieredQKernel::automatic;  // automatic, scalar or avx2 (AVX2 + FMA + F16C)
};

struct IVFHyperHullConfig {
  uint32_t dimensions = 0;       // required
  uint32_t coarse_lists = 0;     // 0: automatic_lists(rows)
  uint32_t fine_per_coarse = 32;
  uint32_t pca_dims = 0;         // 0: min(256, dimensions rounded up to 64), at least 128; else a multiple of 64 >= 128
                                 // (PCA dims past the input width are zero)
  uint32_t coarse_dims = 64;     // leading PCA dims that rank coarse lists; even, at most pca_dims
  IVFHyperHullFinal final_stage = IVFHyperHullFinal::sq8;
  uint32_t final_code_bits = 0;  // tieredq final bit budget (0: 2 * dimensions); ignored for sq8 / fp16
  TieredQMetric final_metric = TieredQMetric::l2;  // tieredq final metric (l2 preserves -|q-x|^2; cosine/ip for unit norm)
  uint32_t graph_k = 24;         // max RNG graph degree per row; 0 builds no graph (pure IVF, faster builds)
  std::optional<IVFHyperHullSearch> graph_search;  // unset: automatic_graph_search(lists)
  float gamma = 0.5f;            // weight of the energy outside the PCA subspace in sketch scores
  uint32_t pca_sample = 32768;
  uint32_t sample_rows_per_list = 256;  // coarse training sample per list
  double coarse_epochs = 2.5;
  double fine_epochs = 2.5;
  uint64_t seed = 42;
  // Unset: stream when dimensions <= 2 x pca_dims (re-projecting is cheap), else fp16. Build-only (not serialized).
  std::optional<IVFHyperHullProjections> projections;

  // The power of two nearest sqrt(rows), at least 16 and at most rows (256 at 100K, 1024 at 1M rows).
  static uint32_t automatic_lists(size_t rows);
  uint32_t resolved_pca_dims() const;
  uint32_t resolved_final_code_bits() const;
  IVFHyperHullProjections resolved_projections() const;
  // Self-search widths of the graph build for an index of `lists` coarse lists.
  static IVFHyperHullSearch automatic_graph_search(uint32_t lists);
  void validate() const;
};

struct IVFHyperHullBuildStats {
  double pca_s = 0, project_s = 0, coarse_s = 0, fine_s = 0, encode_s = 0, graph_s = 0;
};

class IVFHyperHullIndex {
 public:
  // Trains and builds over rows (count x config.dimensions, float32 row-major); row i is answered as id i.
  static IVFHyperHullIndex build(const IVFHyperHullConfig& config, const float* rows, size_t count);
  IVFHyperHullIndex(IVFHyperHullIndex&&) noexcept;
  IVFHyperHullIndex& operator=(IVFHyperHullIndex&&) noexcept;
  ~IVFHyperHullIndex();

  // Widths at a search effort (1: the default; larger is slower and more accurate). With a graph, uses a compact
  // scale-invariant 2-bit MSB seed (~1.5 sqrt(rows) * effort^0.25 rows) followed by a best-first RNG graph walk
  // (beam ef = 32 * effort; on dimensions > pca_dims the walk runs on 4-bit PCA nav_q4 codes and reranks the top
  // `rerank` candidates on the final store). Without a graph (graph_k == 0), uses pure two-level IVF. Derived from
  // landmark-nomic-768 / DBpedia-1536 / SIFT-1M / GloVe-1.18M frontiers; recall is data dependent.
  IVFHyperHullSearch search_params(double effort = 1.0) const;
  // Results are rows x k, row-major: scores -|q - x|^2 from the final store, best first; slots past the found rows hold
  // id UINT32_MAX and score -inf. Queries are split across OpenMP workers.
  void search(const float* queries, size_t rows, size_t k, const IVFHyperHullSearch& params, float* scores,
              uint32_t* ids) const;
  void search(const float* queries, size_t rows, size_t k, double effort, float* scores, uint32_t* ids) const {
    search(queries, rows, k, search_params(effort), scores, ids);
  }

  size_t size() const;
  uint32_t dimensions() const;
  uint32_t lists() const;
  uint32_t graph_k() const;
  const IVFHyperHullConfig& config() const;
  IVFHyperHullBuildStats build_stats() const;  // zeros once deserialized
  // RAM the index holds: codes, sketches, final store, graph, ids and the routing model.
  size_t storage_bytes() const;
  std::vector<uint8_t> serialize() const;
  static IVFHyperHullIndex deserialize(const std::vector<uint8_t>& bytes);

  struct State;

 private:
  explicit IVFHyperHullIndex(std::unique_ptr<State> state);
  std::unique_ptr<State> state_;
};
}  // namespace tq
