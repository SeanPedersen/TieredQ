// IVFHyperHullIndex build stages shared by ivf_hyperhull_build.cpp (PCA, partition, orchestration) and
// ivf_hyperhull_encode.cpp (cell layout, residual sketch codes, final store). Layout: ivf_hyperhull_state.h.
#pragma once
#include "ivf_hyperhull_state.h"
#include <cstdint>
#include <vector>

namespace tq::hyperhull {
struct FinePartition {
  std::vector<float> centroids;  // fines x pca_dims, cell f = list * m + i (unused cells copy a trained one)
  std::vector<uint32_t> cell;    // row -> cell
};

// Per-dimension sums of the residuals z - c (c: a row's dequantized fine centroid) and of their squares.
struct ResidualMoments {
  std::vector<double> sum, sum2;
};

// Streaming statistics gathered during fine clustering: per cell sum(z), per list sum(z^2), fp64.
struct CellSums {
  std::vector<double> cell_sum;  // fines x pca_dims
  std::vector<double> list_sq;   // lists x pca_dims
};

// Quantizes fine centroids and lays cells out by position (chain order); fills the fine codes, biases and
// record_offsets. Returns cell -> position; decoded receives the dequantized centroids by position.
std::vector<uint32_t> layout_cells(IVFHyperHullIndex::State& s, const FinePartition& part,
                                   const std::vector<float>& coarse, std::vector<float>& decoded);
// ids and record_cell: records grouped by position, input order inside a cell.
void group_records(IVFHyperHullIndex::State& s, const FinePartition& part, const std::vector<uint32_t>& position);
// Residual moments from all projected rows z (input order).
ResidualMoments residual_moments(const IVFHyperHullIndex::State& s, const float* z, const std::vector<float>& decoded);
// The same from per-cell sums, without z.
ResidualMoments residual_moments(const IVFHyperHullIndex::State& s, const CellSums& sums,
                                 const std::vector<uint32_t>& position, const std::vector<float>& decoded);
void set_sketch_grid(IVFHyperHullIndex::State& s, const ResidualMoments& moments, bool full_sketch = true);
// Optional 4-bit PCA navigation grid (when dimensions > pca_dims and graph_k > 0), from z's per-dim sum and sum2.
void set_nav_grid(IVFHyperHullIndex::State& s, const std::vector<double>& sum, const std::vector<double>& sum2);
// Sketch codes and score terms of records [first, first + count). z holds those records' projections in record order
// (record_order) or all rows in input order; outside2 is by input row. Also encodes nav_q4 when allocated.
void encode_sketches(IVFHyperHullIndex::State& s, size_t first, size_t count, const float* z, bool record_order,
                     const float* outside2, const std::vector<float>& decoded);
// SQ8 (per-dimension min/max), FP16, or TieredQ rows in record order.
void encode_final(IVFHyperHullIndex::State& s, const float* rows);
}  // namespace tq::hyperhull
