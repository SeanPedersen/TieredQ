// Leaf-batched k-NN graph candidates (see leaf_graph.hpp).
#include "leaf_graph.hpp"

#include <algorithm>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include <omp.h>

#include <cstdio>
#include <cstdlib>

#include "tieredq_ivf_assign.h"

namespace hh {
namespace {

namespace tqd = tq::tieredq_detail;
using Scored = std::pair<float, uint32_t>;

constexpr size_t kRowBlock = 256;  // member rows scored per sgemm (bounds the dot buffer for crowded leaves)
constexpr size_t kSpillCap = 2;    // spilled-in memberships per leaf ≤ kSpillCap × (spill - 1) × own rows

// Column-major sgemm on row-major operands: out[a·ldc + b] = <A_a, B_b> over `dims`.
void dots(const float* a, size_t n_a, size_t lda, const float* b, size_t n_b, size_t ldb, size_t dims, float* out,
          size_t ldc) {
    const int m = static_cast<int>(n_b), n = static_cast<int>(n_a), k = static_cast<int>(dims);
    const int la = static_cast<int>(lda), lb = static_cast<int>(ldb), lc = static_cast<int>(ldc);
    const float one = 1.0f, zero = 0.0f;
    const char transposed = 'T', normal = 'N';
    tqd::TrainingLinalg::get().gemm(&transposed, &normal, &m, &n, &k, &one, b, &lb, a, &la, &zero, out, &lc);
}

constexpr float kInf = std::numeric_limits<float>::infinity();

// The `keep` smallest of scores[0..n) as (score, position), unordered: a bounded max-heap whose top rejects most
// entries with one compare (keep ≤ n; +inf entries are never kept unless needed to fill).
void top_k(const float* scores, size_t n, size_t keep, std::vector<Scored>& heap) {
    heap.clear();
    for (size_t j = 0; j < keep; ++j) heap.emplace_back(scores[j], static_cast<uint32_t>(j));
    std::make_heap(heap.begin(), heap.end());
    float worst = heap.front().first;
    for (size_t j = keep; j < n; ++j) {
        if (!(scores[j] < worst)) continue;
        std::pop_heap(heap.begin(), heap.end());
        heap.back() = {scores[j], static_cast<uint32_t>(j)};
        std::push_heap(heap.begin(), heap.end());
        worst = heap.front().first;
    }
}

float sq_dist(const float* a, const float* b, size_t dims) {
    float s = 0.0f;
    for (size_t d = 0; d < dims; ++d) {
        const float t = a[d] - b[d];
        s += t * t;
    }
    return s;
}

// Leaves: runs of `leaf_cells` fine cells along a greedy nearest-neighbour chain of each coarse list's cell means.
struct Leaves {
    std::vector<uint32_t> cells;          // fine cells, grouped by leaf
    std::vector<size_t> cell_offsets;     // (n_leaves + 1) into cells
    std::vector<uint32_t> list_of;        // (n_leaves) coarse list
    std::vector<size_t> list_offsets;     // (n_coarse + 1) leaves of each coarse list
    std::vector<float> mean, norm;        // (n_leaves, pca_dims), ||mean||²
    std::vector<uint32_t> rows;           // own rows, grouped by leaf
    std::vector<size_t> row_offsets;      // (n_leaves + 1) into rows
    size_t size() const { return list_of.size(); }
};

Leaves make_leaves(const CellGraphInput& in, size_t leaf_cells) {
    const size_t m = in.fine_per_coarse, dims = in.pca_dims;
    auto cell_size = [&](size_t f) { return static_cast<size_t>(in.fine_offsets[f + 1] - in.fine_offsets[f]); };
    // member-mean sums per fine cell
    std::vector<float> cell_sum(in.n_coarse * m * dims, 0.0f);
#pragma omp parallel for schedule(static)
    for (size_t f = 0; f < in.n_coarse * m; ++f)
        for (int64_t r = in.fine_offsets[f]; r < in.fine_offsets[f + 1]; ++r) {
            const float* zr = in.z + static_cast<size_t>(r) * dims;
            float* s = cell_sum.data() + f * dims;
            for (size_t d = 0; d < dims; ++d) s[d] += zr[d];
        }

    Leaves lv;
    lv.cell_offsets.push_back(0);
    lv.list_offsets.push_back(0);
    std::vector<float> cell_mean(dims);
    std::vector<uint32_t> chain;
    std::vector<std::vector<float>> means(m, std::vector<float>(dims));
    for (size_t c = 0; c < in.n_coarse; ++c) {
        std::vector<uint32_t> open;
        for (size_t i = 0; i < m; ++i) {
            const size_t f = c * m + i, cnt = cell_size(f);
            if (cnt == 0) continue;
            for (size_t d = 0; d < dims; ++d) means[i][d] = cell_sum[f * dims + d] / static_cast<float>(cnt);
            open.push_back(static_cast<uint32_t>(i));
        }
        chain.clear();
        if (!open.empty()) {
            chain.push_back(open.front());
            open.erase(open.begin());
        }
        while (!open.empty()) {
            const auto& last = means[chain.back()];
            auto best = std::min_element(open.begin(), open.end(), [&](uint32_t a, uint32_t b) {
                return sq_dist(last.data(), means[a].data(), dims) < sq_dist(last.data(), means[b].data(), dims);
            });
            chain.push_back(*best);
            open.erase(best);
        }
        for (size_t at = 0; at < chain.size(); at += leaf_cells) {
            const size_t end = std::min(chain.size(), at + leaf_cells);
            for (size_t j = at; j < end; ++j) lv.cells.push_back(static_cast<uint32_t>(c * m + chain[j]));
            lv.cell_offsets.push_back(lv.cells.size());
            lv.list_of.push_back(static_cast<uint32_t>(c));
        }
        lv.list_offsets.push_back(lv.list_of.size());
    }

    const size_t n_leaves = lv.size();
    lv.mean.assign(n_leaves * dims, 0.0f);
    lv.norm.assign(n_leaves, 0.0f);
    lv.row_offsets.assign(n_leaves + 1, 0);
    for (size_t l = 0; l < n_leaves; ++l) {
        size_t cnt = 0;
        float* mean = lv.mean.data() + l * dims;
        for (size_t j = lv.cell_offsets[l]; j < lv.cell_offsets[l + 1]; ++j) {
            const size_t f = lv.cells[j];
            cnt += cell_size(f);
            for (size_t d = 0; d < dims; ++d) mean[d] += cell_sum[f * dims + d];
        }
        float n2 = 0.0f;
        for (size_t d = 0; d < dims; ++d) {
            mean[d] /= static_cast<float>(cnt);
            n2 += mean[d] * mean[d];
        }
        lv.norm[l] = n2;
        lv.row_offsets[l + 1] = lv.row_offsets[l] + cnt;
    }
    lv.rows.resize(lv.row_offsets[n_leaves]);
#pragma omp parallel for schedule(static)
    for (size_t l = 0; l < n_leaves; ++l) {
        size_t at = lv.row_offsets[l];
        for (size_t j = lv.cell_offsets[l]; j < lv.cell_offsets[l + 1]; ++j)
            for (int64_t r = in.fine_offsets[lv.cells[j]]; r < in.fine_offsets[lv.cells[j] + 1]; ++r)
                lv.rows[at++] = static_cast<uint32_t>(r);
    }
    return lv;
}

size_t spill_slots(const LeafGraphParams& p) { return p.reassign ? p.spill : p.spill - 1; }

// Spill targets: for every own row of every leaf, its spill - 1 nearest other leaves among the leaves of the
// leaf's own coarse list and its `coarse_probe` nearest coarse lists. Fills (n_rows, spill - 1) leaf ids and
// their centroid scores ||m||² - 2<z, m> (smaller = nearer).
void spill_targets(const CellGraphInput& in, const Leaves& lv, const LeafGraphParams& p, std::vector<uint32_t>& target,
                   std::vector<float>& target_score) {
    const size_t extra = spill_slots(p), dims = in.pca_dims, n_leaves = lv.size();
    target.assign(in.n_rows * extra, UINT32_MAX);
    target_score.assign(in.n_rows * extra, 0.0f);
    if (extra == 0) return;
    std::vector<float> coarse_norm(in.n_coarse);
    for (size_t c = 0; c < in.n_coarse; ++c) {
        const float* cz = in.coarse_z + c * in.coarse_dims;
        coarse_norm[c] = std::inner_product(cz, cz + in.coarse_dims, cz, 0.0f);
    }
#pragma omp parallel
    {
        std::vector<float> coarse_dot(in.n_coarse), cand_mean, row_dot;
        std::vector<Scored> ranked;
        std::vector<uint32_t> cand;
#pragma omp for schedule(dynamic, 4)
        for (size_t l = 0; l < n_leaves; ++l) {
            const float* mean = lv.mean.data() + l * dims;
            dots(mean, 1, dims, in.coarse_z, in.n_coarse, in.coarse_dims, in.coarse_dims, coarse_dot.data(), in.n_coarse);
            ranked.clear();
            for (size_t c = 0; c < in.n_coarse; ++c)
                if (c != lv.list_of[l] && lv.list_offsets[c + 1] > lv.list_offsets[c])
                    ranked.emplace_back(coarse_norm[c] - 2.0f * coarse_dot[c], static_cast<uint32_t>(c));
            const size_t probe = std::min(p.coarse_probe, ranked.size());
            std::partial_sort(ranked.begin(), ranked.begin() + static_cast<std::ptrdiff_t>(probe), ranked.end());
            ranked.resize(probe);
            ranked.emplace_back(0.0f, lv.list_of[l]);
            cand.clear();
            for (const auto& [score, c] : ranked)
                for (size_t t = lv.list_offsets[c]; t < lv.list_offsets[c + 1]; ++t)
                    if (p.reassign || t != l) cand.push_back(static_cast<uint32_t>(t));
            if (cand.empty()) continue;
            cand_mean.resize(cand.size() * dims);
            for (size_t j = 0; j < cand.size(); ++j)
                std::copy_n(lv.mean.data() + static_cast<size_t>(cand[j]) * dims, dims, cand_mean.data() + j * dims);
            const size_t first = lv.row_offsets[l], count = lv.row_offsets[l + 1] - first;
            for (size_t b = 0; b < count; b += kRowBlock) {
                const size_t nb = std::min(kRowBlock, count - b);
                // own rows of a leaf are not contiguous in z: gather through lv.rows
                std::vector<float> zb(nb * dims);
                for (size_t i = 0; i < nb; ++i)
                    std::copy_n(in.z + static_cast<size_t>(lv.rows[first + b + i]) * dims, dims, zb.data() + i * dims);
                row_dot.resize(nb * cand.size());
                dots(zb.data(), nb, dims, cand_mean.data(), cand.size(), dims, dims, row_dot.data(), cand.size());
                for (size_t i = 0; i < nb; ++i) {
                    ranked.clear();
                    for (size_t j = 0; j < cand.size(); ++j)
                        ranked.emplace_back(lv.norm[cand[j]] - 2.0f * row_dot[i * cand.size() + j], cand[j]);
                    const size_t keep = std::min(extra, ranked.size());
                    std::partial_sort(ranked.begin(), ranked.begin() + static_cast<std::ptrdiff_t>(keep), ranked.end());
                    const size_t at = static_cast<size_t>(lv.rows[first + b + i]) * extra;
                    for (size_t j = 0; j < keep; ++j) {
                        target[at + j] = ranked[j].second;
                        target_score[at + j] = ranked[j].first;
                    }
                }
            }
        }
    }
}

}  // namespace

std::vector<uint32_t> leaf_graph_candidates(const CellGraphInput& in, const LeafGraphParams& p) {
    const size_t width = leaf_graph_width(p), extra = spill_slots(p), dims = in.pca_dims;
    const size_t first_slot = p.reassign ? 0 : 1;
    std::vector<uint32_t> out(in.n_rows * width, kNoCandidate);
    if (in.n_rows == 0 || p.spill == 0 || p.leaf_k == 0) return out;
    const tqd::BlasThreads single_blas(1);
    const bool timing = std::getenv("HH_LEAF_TIMING") != nullptr;
    double t0 = omp_get_wtime();
    auto lap = [&](const char* what) {
        if (!timing) return;
        const double t = omp_get_wtime();
        std::fprintf(stderr, "leaf %-8s %.2f s\n", what, t - t0);
        t0 = t;
    };
    const Leaves lv = make_leaves(in, std::max<size_t>(p.leaf_cells, 1));
    const size_t n_leaves = lv.size();
    std::vector<uint32_t> target;
    std::vector<float> target_score;
    lap("leaves");
    spill_targets(in, lv, p, target, target_score);
    lap("spill");

    // spilled-in memberships per leaf (row, slot 1..spill-1; slot 0 = the row's own leaf), capped at
    // kSpillCap × the leaf's fair share so hub leaves (cost ∝ members²) keep only their nearest spills
    std::vector<std::vector<uint32_t>> incoming(n_leaves);
    for (size_t i = 0; i < target.size(); ++i)
        if (target[i] != UINT32_MAX) incoming[target[i]].push_back(static_cast<uint32_t>(i));
#pragma omp parallel for schedule(dynamic, 16)
    for (size_t l = 0; l < n_leaves; ++l) {
        auto& inc = incoming[l];
        const size_t cap = kSpillCap * extra * (lv.row_offsets[l + 1] - lv.row_offsets[l]);
        if (inc.size() <= cap) continue;
        std::nth_element(inc.begin(), inc.begin() + static_cast<std::ptrdiff_t>(cap), inc.end(),
                         [&](uint32_t a, uint32_t b) { return target_score[a] < target_score[b]; });
        inc.resize(cap);
    }
    std::vector<size_t> member_offsets(n_leaves + 1, 0);
    for (size_t l = 0; l < n_leaves; ++l)
        member_offsets[l + 1] = member_offsets[l] + (p.reassign ? 0 : lv.row_offsets[l + 1] - lv.row_offsets[l]) +
                                incoming[l].size();
    std::vector<uint32_t> member_row(member_offsets[n_leaves]);
    std::vector<uint8_t> member_slot(member_offsets[n_leaves]);
#pragma omp parallel for schedule(dynamic, 16)
    for (size_t l = 0; l < n_leaves; ++l) {
        size_t at = member_offsets[l];
        for (size_t j = lv.row_offsets[l]; !p.reassign && j < lv.row_offsets[l + 1]; ++j, ++at) {
            member_row[at] = lv.rows[j];
            member_slot[at] = 0;
        }
        for (const uint32_t i : incoming[l]) {
            member_row[at] = static_cast<uint32_t>(i / extra);
            member_slot[at++] = static_cast<uint8_t>(i % extra + first_slot);
        }
    }
    incoming = {};

    lap("members");
    if (timing) {
        size_t mx = 0, sq = 0;
        for (size_t l = 0; l < n_leaves; ++l) {
            const size_t m = member_offsets[l + 1] - member_offsets[l];
            mx = std::max(mx, m);
            sq += m * m;
        }
        std::fprintf(stderr, "leaf n_leaves=%zu members=%zu max=%zu pairs/row=%.0f\n", n_leaves, member_offsets[n_leaves],
                     mx, static_cast<double>(sq) / static_cast<double>(in.n_rows));
    }
    // work units: (leaf, block of kRowBlock members), so crowded leaves spread over threads
    std::vector<std::pair<uint32_t, uint32_t>> units;
    for (size_t l = 0; l < n_leaves; ++l) {
        const size_t n_mem = member_offsets[l + 1] - member_offsets[l];
        if (n_mem < 2) continue;
        for (size_t b = 0; b < n_mem; b += kRowBlock) units.emplace_back(static_cast<uint32_t>(l), static_cast<uint32_t>(b));
    }
#pragma omp parallel
    {
        std::vector<float> member_z, bias, resid, block_dot, row_score;
        std::vector<Scored> heap;
        size_t loaded = SIZE_MAX;
#pragma omp for schedule(dynamic, 1)
        for (size_t u = 0; u < units.size(); ++u) {
            const size_t l = units[u].first, b = units[u].second;
            const size_t first = member_offsets[l], n_mem = member_offsets[l + 1] - first;
            const uint32_t* rows = member_row.data() + first;
            if (loaded != l) {
                member_z.resize(n_mem * dims);
                bias.resize(n_mem);
                resid.resize(n_mem);
                for (size_t j = 0; j < n_mem; ++j) {
                    std::copy_n(in.z + static_cast<size_t>(rows[j]) * dims, dims, member_z.data() + j * dims);
                    bias[j] = in.centered_norm2[rows[j]];
                    resid[j] = in.resid[rows[j]];
                }
                row_score.resize(n_mem);
                loaded = l;
            }
            const size_t keep = std::min(p.leaf_k, n_mem - 1), nb = std::min(kRowBlock, n_mem - b);
            block_dot.resize(nb * n_mem);
            dots(member_z.data() + b * dims, nb, dims, member_z.data(), n_mem, dims, dims, block_dot.data(), n_mem);
            for (size_t i = 0; i < nb; ++i) {
                const size_t a = b + i;
                const float resid_weight = 2.0f * p.gamma * resid[a];
                const float* row = block_dot.data() + i * n_mem;
                for (size_t j = 0; j < n_mem; ++j) row_score[j] = bias[j] - resid_weight * resid[j] - 2.0f * row[j];
                row_score[a] = kInf;
                top_k(row_score.data(), n_mem, keep, heap);
                uint32_t* dst = out.data() + static_cast<size_t>(rows[a]) * width + member_slot[first + a] * p.leaf_k;
                for (size_t j = 0; j < keep; ++j) dst[j] = rows[heap[j].second];
            }
        }
    }
    lap("score");
    return out;
}

}  // namespace hh
