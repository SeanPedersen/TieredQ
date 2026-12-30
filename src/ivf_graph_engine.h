// IVFGraphIndex query engine: routes blocks of queries (projection and coarse scores as two sgemms) and finishes
// each query through the fine-cell, sketch/direct-seed, best-first graph walk (on SQ8 for low-dim or contiguous
// 128-B 4-bit PCA nav_q4 for high-dim) and final-store rerank stages (ivf_graph.h). One engine per thread.
// Engines carry index-sized scratch (visited bits, cell scores), so searches lease them from the index's EnginePool.
#pragma once
#include "ivf_graph_kernels.h"
#include "ivf_graph_select.h"
#include "ivf_graph_state.h"
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace tq::ivf_graph {
using Scored = std::pair<float, uint32_t>;  // squared distance, record

// The rows a search may return.
struct RowScope {
  const uint64_t* allowed = nullptr;  // a bit per record; null: every row
  size_t rows = 0, built = 0;         // allowed rows, and those among the built ones
};

class QueryEngine {
 public:
  static constexpr size_t block_queries = 64;
  // input_rows (count x dimensions in input order) replaces the final store when set; nav_only scores
  // final candidates with nav_q4 (for fast high-dim graph self-search); skip_exact skips exact l2_sq8 rescore.
  QueryEngine(const IVFGraphIndex::State& state, const IVFGraphSearch& params,
              const float* input_rows = nullptr, bool nav_only = false, bool skip_exact = false);
  // Switches a reused engine to other search widths.
  void configure(const IVFGraphSearch& params);
  // Projects count <= block_queries queries and scores every coarse list for them.
  void route(const float* queries, size_t count);
  // Same from projected rows z (count x pca_dims) and their energy outside the PCA subspace.
  void route_projected(const float* z, const float* outside2, size_t count);
  // Position of the fine cell nearest to a routed row, for a row to add.
  uint32_t nearest_cell(size_t slot);
  // Best k of routed query `slot` (query: its float row, may be null when nav_only), ascending squared distance.
  void finish(size_t slot, const float* query, size_t k, std::vector<Scored>& out);

  // The best min(k, scope.rows) allowed rows, built and added ones, always found: a search that comes back short is
  // completed by scoring every allowed row.
  void search_rows(size_t slot, const float* query, size_t k, const RowScope& scope, std::vector<Scored>& out);

 private:
  void begin_query();
  struct Weights {
    float scale = 1, offset = 0;  // <z, decoded> ~ offset + scale * sum_d w_d code_d
  };
  Weights quantize(const float* z, const float* lo, const float* step);
  void coarse_scores(size_t count);
  void rank_fine_cells(const float* z);
  // allowed: skips other records (null: none).
  void scan_sketches(const float* z, float resid, const uint64_t* allowed);
  // Selects more cells until they hold needed_ allowed rows. False: scoring every allowed row costs less than that.
  bool widen_cells(size_t slot, const float* z);
  size_t rows_in_cells() const;
  bool scores_directly(const RowScope& scope) const;
  // Scores the allowed records of [first, last) and merges them into the best k of out.
  void merge_records(const float* query, uint32_t first, uint32_t last, const uint64_t* allowed, size_t k,
                     std::vector<Scored>& out);
  void seed_fine_cells(const float* query, bool use_nav);
  float cell_score(uint32_t pos);  // full fine score of a cell, computed once per query
  void prepare_nav(const float* z, float resid);
  float score_nav(uint32_t rec) const;
  void prepare_final(size_t slot, const float* query);
  float score_final_fast(const float* query, uint32_t rec) const;
  float score_final_exact(const float* query, uint32_t rec) const;
  // Deferred centroid terms (tieredq final): the listed ones, or on first use a tile of neighbours, so that a query
  // that meets every centroid costs no more than preparing them all.
  void fill_centroids_of(const uint32_t* records, size_t count);
  void fill_centroid_tile(uint8_t cid) const;
  void append_final(const float* query, const uint32_t* records, size_t count, bool use_nav);
  void walk_graph(const float* query, uint32_t ef, bool use_nav);
  // walk_graph() through every node, keeping allowed ones only.
  void walk_allowed(const float* query, uint32_t ef, bool use_nav);
  bool first_visit(uint32_t record);
  void forget_visits();

  const IVFGraphIndex::State& state_;
  IVFGraphSearch params_;
  Kernels kernels_;
  const float* input_rows_;
  bool nav_only_, skip_exact_;
  size_t tail_blocks_, suffix_bytes_, nav_blocks_, nav_bytes_, tq_stride_;
  // Routed block.
  std::vector<float> z_, resid_, coarse_;
  mutable std::vector<TieredQQuery> tq_queries_;
  std::vector<float> tq_lifted_, tq_correction_;
  bool tq_deferred_ = false;  // tq_queries_ still miss their centroid terms
  size_t tq_slot_ = 0;
  mutable std::vector<uint8_t> tq_centroid_ready_;
  TieredQQuery tq_single_;
  const TieredQQuery* tq_query_ = nullptr;
  float tq_dist_offset_ = 0, tq_dist_scale_ = 1;
  // Lazy per-manifold query cache when tq_codec->manifolds() > 1 (projects only manifolds hit by rerank candidates).
  mutable std::vector<TieredQQuery> tq_m_queries_;
  mutable std::vector<uint8_t> tq_m_ready_;
  mutable std::vector<float> tq_m_scale_, tq_m_offset_;
  // Per-query state.
  std::vector<int8_t> fine_w_, sketch_w_, nav_w_;
  std::vector<int16_t> sq8_w_;
  float query_norm2_ = 0, sq8_w_scale_ = 1;
  Weights fine_q_, sketch_q_, nav_q_;
  float sketch_offset_ = 0, sketch_scale_ = 0, resid_weight_ = 0;
  float nav_t0_step_ = 0, nav_offset_ = 0, nav_scale_ = 0, nav_resid_step_ = 0;
  std::vector<float> pos_score_;
  std::vector<uint32_t> pos_epoch_;
  uint32_t epoch_ = 0;
  std::vector<uint32_t> coarse_sel_, fine_sel_, selection_, positions_, records_;
  std::vector<int32_t> hi_dots_, suffix_dots_;
  std::vector<float> scores_, exact_, centered_;
  std::vector<Scored> best_, frontier_, kept_;
  const uint64_t* allowed_ = nullptr;  // of the current search_rows()
  RowScope scope_{};
  size_t needed_ = 0;
  std::vector<uint64_t> seen_;
  std::vector<uint32_t> touched_words_;
  SelectScratch select_;
};

// Idle engines of one index, most recently used first. At most one engine exists per concurrent search worker.
class EnginePool {
 public:
  struct Entry {
    QueryEngine engine;
    std::vector<Scored> best;
  };
  std::unique_ptr<Entry> acquire(const IVFGraphIndex::State& state, const IVFGraphSearch& params);
  // Only for engines whose last query completed: an interrupted graph walk leaves visited bits set.
  void release(std::unique_ptr<Entry> entry);

 private:
  std::mutex mutex_;
  std::vector<std::unique_ptr<Entry>> idle_;
};

class HeldProjections;
// Builds state.graph / state.graph_offsets (CSR RNG-pruned navigable graph, degree <= config.graph_k)
// from a fast IVF self-search + forward/reverse RNG pruning, deterministic independent of thread count.
void build_graph(IVFGraphIndex::State& state, const float* rows, const HeldProjections* held,
                 const float* outside2, const IVFGraphSearch& params);
// The graph of next, whose records are the records source of old (merged_state()): keeps the edges between them, links
// the neighbours of deleted records to each other, and searches edges for added ones.
void repair_graph(const IVFGraphIndex::State& old, const std::vector<uint32_t>& source, IVFGraphIndex::State& next);
}  // namespace tq::ivf_graph
