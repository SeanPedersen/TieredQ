// IVFHyperHullIndex query engine: routes blocks of queries (projection and coarse scores as two sgemms) and finishes
// each query through the fine-cell, sketch, final-store and graph-expansion stages (ivf_hyperhull.h). One engine per
// thread; the graph build reuses it on pre-projected rows, scoring finals against the input rows.
#pragma once
#include "ivf_hyperhull_kernels.h"
#include "ivf_hyperhull_select.h"
#include "ivf_hyperhull_state.h"
#include <utility>
#include <vector>

namespace tq::hyperhull {
using Scored = std::pair<float, uint32_t>;  // squared distance, record

class QueryEngine {
 public:
  static constexpr size_t block_queries = 64;
  // input_rows (count x dimensions in input order) replaces the final store when set (graph build).
  QueryEngine(const IVFHyperHullIndex::State& state, const IVFHyperHullSearch& params,
              const float* input_rows = nullptr);
  // Projects count <= block_queries queries and scores every coarse list for them.
  void route(const float* queries, size_t count);
  // Same from projected rows z (count x pca_dims) and their energy outside the PCA subspace.
  void route_projected(const float* z, const float* outside2, size_t count);
  // Best k of routed query `slot` (query: its float row), ascending squared distance.
  void finish(size_t slot, const float* query, size_t k, std::vector<Scored>& out);

 private:
  struct Weights {
    float scale = 1, offset = 0;  // <z, decoded> ~ offset + scale * sum_d w_d code_d
  };
  Weights quantize(const float* z, const float* lo, const float* step);
  void coarse_scores(size_t count);
  void rank_fine_cells(const float* z);
  void scan_sketches(const float* z, float resid);
  float cell_score(uint32_t pos);  // full fine score of a cell, computed once per query
  void append_final(const float* query, const uint32_t* records, size_t count);
  void expand(const float* query);

  const IVFHyperHullIndex::State& state_;
  const IVFHyperHullSearch& params_;
  const Kernels& kernels_;
  const float* input_rows_;
  size_t tail_blocks_, suffix_bytes_;
  // Routed block.
  std::vector<float> z_, resid_, coarse_;
  // Per-query state.
  std::vector<int8_t> fine_w_, sketch_w_;
  Weights fine_q_, sketch_q_;
  float sketch_offset_ = 0, sketch_scale_ = 0, resid_weight_ = 0;
  std::vector<float> pos_score_;
  std::vector<uint32_t> pos_epoch_;
  uint32_t epoch_ = 0;
  std::vector<uint32_t> coarse_sel_, fine_sel_, selection_, positions_, records_;
  std::vector<int32_t> hi_dots_, suffix_dots_;
  std::vector<float> scores_, exact_, centered_;
  std::vector<Scored> best_;
  std::vector<uint64_t> seen_;
  std::vector<uint32_t> touched_;
  SelectScratch select_;
};

class HeldProjections;
// Rebuilds state.graph (graph_k records per record) by a self-search of every record: rows are the input rows, held
// and outside2 their projections and outside energies (input order); held null re-projects each block of rows.
// Adds reverse edges, deterministic.
void build_graph(IVFHyperHullIndex::State& state, const float* rows, const HeldProjections* held,
                 const float* outside2, const IVFHyperHullSearch& params);
}  // namespace tq::hyperhull
