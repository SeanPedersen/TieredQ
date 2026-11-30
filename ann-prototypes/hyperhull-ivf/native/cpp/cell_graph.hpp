// Cell-batched k-NN graph candidates (GH #67): one shared candidate pool per fine cell instead of one router
// self-search per vector.
//
// For every coarse list C (one list per thread, BLAS single-threaded inside):
//   1. each fine cell f of C ranks the coarse lists by its member-mean centroid (first coarse_dims dims) and keeps
//      the top `coarse_probe`; C's lists = the union over its cells,
//   2. each f ranks the fine cells of those lists by exact PCA-space centroid distance; f's pool = the members of
//      its `pool_cells` nearest cells and of f itself,
//   3. all members of f are scored against f's pool with one sgemm on z (PCA space):
//      score(x, y) = ||y - mean||² - 2·<z_x, z_y> - 2γ·o_x·o_y, the full squared distance up to the per-row
//      constant ||x - mean||² with the residual cross term <r_x, r_y> modelled as γ·o_x·o_y (o = ||r||, as in the
//      router's sketch score; exact if pca_dims == dim),
//   4. the best `candidates` per row (self excluded) are kept, ordered by score.
// Exact rerank and the reverse-edge merge happen in Router::build_graph_from_candidates.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace hh {

struct CellGraphParams {
    size_t coarse_probe = 8;  // coarse lists ranked per fine cell
    size_t pool_cells = 48;   // fine cells pooled per fine cell
    size_t candidates = 32;   // approx-scored candidates kept per row (exactly reranked later)
    float gamma = 0.5f;       // residual cross-term weight
};

struct CellGraphInput {
    size_t n_rows, pca_dims, coarse_dims, n_coarse, fine_per_coarse;
    const float* z;               // (n_rows, pca_dims) in stored-row order
    const float* centered_norm2;  // (n_rows) ||x - mean||² in stored-row order
    const float* resid;           // (n_rows) o_x = ||x - mean - P^T z_x|| in stored-row order
    const float* coarse_z;        // (n_coarse, coarse_dims)
    const int64_t* coarse_offsets;  // (n_coarse + 1) stored-row ranges
    const int64_t* fine_offsets;    // (n_coarse·fine_per_coarse + 1) stored-row ranges
};

constexpr uint32_t kNoCandidate = UINT32_MAX;

// n_rows × params.candidates stored rows, best first; rows with fewer candidates are padded with kNoCandidate.
// Uses the OpenMP thread budget of the caller.
std::vector<uint32_t> cell_graph_candidates(const CellGraphInput& in, const CellGraphParams& params);

}  // namespace hh
