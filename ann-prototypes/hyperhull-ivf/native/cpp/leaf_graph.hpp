// Leaf-batched k-NN graph candidates (PiPNN-style, GH #67 follow-up): exact brute force inside small overlapping
// leaves instead of one router self-search per vector.
//
// 1. Leaves: the fine cells of each coarse list are ordered along a greedy nearest-neighbour chain of their member
//    means and cut into runs of `leaf_cells` cells; a leaf's own rows are the members of its cells.
// 2. Spill: every row also joins its `spill - 1` nearest other leaves (by leaf mean), chosen among the leaves of the
//    `coarse_probe` coarse lists nearest to its own leaf, so rows near a leaf border meet both sides.
// 3. Per leaf, all members are scored against all members with one sgemm on z (PCA space), using the router's sketch
//    score ||y - mean||² - 2·<z_x, z_y> - 2γ·o_x·o_y (exact up to a per-row constant when pca_dims == dim), and each
//    membership keeps its best `leaf_k` (self excluded).
// The n_rows × (spill · leaf_k) candidates (a row may list a neighbour once per shared leaf) are exactly reranked and
// merged with reverse edges by Router::build_graph_from_candidates.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

#include "cell_graph.hpp"

namespace hh {

struct LeafGraphParams {
    size_t leaf_cells = 8;    // fine cells per leaf
    size_t spill = 3;         // leaves per row: its own + spill - 1 nearest others
    size_t coarse_probe = 4;  // coarse lists (besides its own) whose leaves are spill targets of a leaf
    size_t leaf_k = 16;       // candidates kept per (row, leaf)
    float gamma = 0.5f;       // residual cross-term weight
    bool reassign = true;     // rows join their `spill` nearest leaves by mean (own leaf competes) instead of own + spill - 1
};

inline size_t leaf_graph_width(const LeafGraphParams& p) { return p.spill * p.leaf_k; }

// n_rows × leaf_graph_width(params) stored rows, padded with kNoCandidate. Uses the caller's OpenMP thread budget.
std::vector<uint32_t> leaf_graph_candidates(const CellGraphInput& in, const LeafGraphParams& params);

}  // namespace hh
