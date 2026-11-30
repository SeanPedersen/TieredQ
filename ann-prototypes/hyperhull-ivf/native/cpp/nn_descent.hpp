// NN-descent k-NN graph refinement (Dong et al. 2011, with pynndescent's new/old candidate bookkeeping) in the
// PCA space of the index (GH #67).
//
// Distance: d(u, v) = ||z_u - z_v||² + o_u² + o_v² - 2γ·o_u·o_v, i.e. the full squared distance with the residual
// cross term modelled as γ·o_u·o_v (o = residual norm outside the PCA subspace; exact when pca_dims == dim).
// Each iteration
//   1. builds per row bounded candidate lists of its new and old neighbours plus the rows that list it (reverse
//      neighbours); candidates beyond `max_candidates` are dropped by a hashed random priority,
//   2. marks the forwarded new neighbours old,
//   3. local join: every new-new and new-old candidate pair of a row is scored and offered to both rows' heaps,
// and stops when fewer than delta·n·k heap updates happen (or after max_iters).
// Heap updates take a striped spin lock per target row, so results depend slightly on thread timing.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace hh {

struct DescentSpace {
    size_t n_rows, dims;
    const float* z;      // (n_rows, dims) in stored-row order
    const float* resid;  // (n_rows) o_u, or nullptr when the space is exact
    float gamma = 0.5f;
};

struct DescentParams {
    size_t k = 24;               // heap size per row
    size_t max_candidates = 24;  // new / old candidates per row and iteration
    size_t max_iters = 10;
    float delta = 0.001f;
    uint64_t seed = 42;
};

struct DescentStats {
    size_t iterations = 0;
    std::vector<size_t> updates;  // heap updates per iteration
};

// init: n_rows × init_k stored rows (UINT32_MAX = none). Returns n_rows × params.k neighbour rows, nearest first,
// padded with UINT32_MAX. Uses the OpenMP thread budget of the caller.
std::vector<uint32_t> nn_descent(const DescentSpace& space, const uint32_t* init, size_t init_k,
                                 const DescentParams& params, DescentStats* stats = nullptr);

}  // namespace hh
