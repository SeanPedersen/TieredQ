// Cell-batched k-NN graph candidates (see cell_graph.hpp).
#include "cell_graph.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

#include <omp.h>

#include "tieredq_ivf_assign.h"

namespace hh {
namespace {

namespace tqd = tq::tieredq_detail;
using Scored = std::pair<float, uint32_t>;

constexpr float kEmpty = std::numeric_limits<float>::infinity();

// Column-major sgemm on row-major operands: out[a·ldc + b] = <A_a, B_b> over `dims`.
void dots(const float* a, size_t n_a, size_t lda, const float* b, size_t n_b, size_t ldb, size_t dims, float* out,
          size_t ldc) {
    const int m = static_cast<int>(n_b), n = static_cast<int>(n_a), k = static_cast<int>(dims);
    const int la = static_cast<int>(lda), lb = static_cast<int>(ldb), lc = static_cast<int>(ldc);
    const float one = 1.0f, zero = 0.0f;
    const char transposed = 'T', normal = 'N';
    tqd::TrainingLinalg::get().gemm(&transposed, &normal, &m, &n, &k, &one, b, &lb, a, &la, &zero, out, &lc);
}

// Keeps the `keep` smallest (unordered) of `items`.
void keep_smallest(std::vector<Scored>& items, size_t keep) {
    if (items.size() <= keep) return;
    std::nth_element(items.begin(), items.begin() + static_cast<std::ptrdiff_t>(keep), items.end());
    items.resize(keep);
}

// Member means per fine cell (+inf norm for empty cells, so they are never pooled).
void fine_means(const CellGraphInput& in, std::vector<float>& means, std::vector<float>& norms) {
    const size_t n_fine = in.n_coarse * in.fine_per_coarse, dims = in.pca_dims;
    means.assign(n_fine * dims, 0.0f);
    norms.assign(n_fine, kEmpty);
#pragma omp parallel for schedule(static)
    for (size_t f = 0; f < n_fine; ++f) {
        const int64_t first = in.fine_offsets[f], last = in.fine_offsets[f + 1];
        if (first == last) continue;
        float* mean = means.data() + f * dims;
        for (int64_t r = first; r < last; ++r) {
            const float* zr = in.z + static_cast<size_t>(r) * dims;
            for (size_t d = 0; d < dims; ++d) mean[d] += zr[d];
        }
        const float inv = 1.0f / static_cast<float>(last - first);
        float n2 = 0.0f;
        for (size_t d = 0; d < dims; ++d) {
            mean[d] *= inv;
            n2 += mean[d] * mean[d];
        }
        norms[f] = n2;
    }
}

class ListWorker {
   public:
    ListWorker(const CellGraphInput& in, const CellGraphParams& p, const std::vector<float>& fine_mean,
               const std::vector<float>& fine_norm, const std::vector<float>& coarse_norm)
        : in_(in), p_(p), fine_mean_(fine_mean), fine_norm_(fine_norm), coarse_norm_(coarse_norm),
          list_mark_(in.n_coarse, kUnmarked) {}

    void run(size_t list, uint32_t* out) {
        if (in_.coarse_offsets[list + 1] == in_.coarse_offsets[list]) return;
        gather_lists(list);
        score_fine_cells(list);
        for (size_t i = 0; i < in_.fine_per_coarse; ++i)
            if (!cell_empty(list * in_.fine_per_coarse + i)) score_cell(list, i, out);
    }

   private:
    static constexpr uint32_t kUnmarked = UINT32_MAX;

    bool cell_empty(size_t f) const { return in_.fine_offsets[f + 1] == in_.fine_offsets[f]; }

    // Union over C's cells of their `coarse_probe` nearest coarse lists (C itself always included).
    void gather_lists(size_t list) {
        const size_t m = in_.fine_per_coarse, n_coarse = in_.n_coarse;
        const auto epoch = static_cast<uint32_t>(list);
        const float* cell_means = fine_mean_.data() + list * m * in_.pca_dims;
        coarse_dots_.resize(m * n_coarse);
        dots(cell_means, m, in_.pca_dims, in_.coarse_z, n_coarse, in_.coarse_dims, in_.coarse_dims,
             coarse_dots_.data(), n_coarse);
        lists_.clear();
        list_mark_[list] = epoch;
        lists_.push_back(static_cast<uint32_t>(list));
        const size_t probe = std::min(p_.coarse_probe, n_coarse);
        for (size_t i = 0; i < m; ++i) {
            if (cell_empty(list * m + i)) continue;
            ranked_.clear();
            const float* row = coarse_dots_.data() + i * n_coarse;
            for (size_t c = 0; c < n_coarse; ++c)
                ranked_.emplace_back(coarse_norm_[c] - 2.0f * row[c], static_cast<uint32_t>(c));
            keep_smallest(ranked_, probe);
            for (const auto& [score, c] : ranked_) {
                if (list_mark_[c] == epoch) continue;
                list_mark_[c] = epoch;
                lists_.push_back(c);
            }
        }
    }

    // Centroid dots of C's cells against every fine cell of the gathered lists (one sgemm per list).
    void score_fine_cells(size_t list) {
        const size_t m = in_.fine_per_coarse, dims = in_.pca_dims, width = lists_.size() * m;
        const float* cell_means = fine_mean_.data() + list * m * dims;
        fine_dots_.resize(m * width);
        for (size_t j = 0; j < lists_.size(); ++j)
            dots(cell_means, m, dims, fine_mean_.data() + static_cast<size_t>(lists_[j]) * m * dims, m, dims, dims,
                 fine_dots_.data() + j * m, width);
    }

    // Pool of cell i = members of its `pool_cells` nearest fine cells (own cell included), gathered in row order.
    void gather_pool(size_t list, size_t i) {
        const size_t m = in_.fine_per_coarse, width = lists_.size() * m, own = list * m + i;
        ranked_.clear();
        const float* row = fine_dots_.data() + i * width;
        for (size_t j = 0; j < lists_.size(); ++j)
            for (size_t s = 0; s < m; ++s) {
                const size_t g = static_cast<size_t>(lists_[j]) * m + s;
                if (g != own && !cell_empty(g))
                    ranked_.emplace_back(fine_norm_[g] - 2.0f * row[j * m + s], static_cast<uint32_t>(g));
            }
        keep_smallest(ranked_, p_.pool_cells);
        ranked_.emplace_back(0.0f, static_cast<uint32_t>(own));
        std::sort(ranked_.begin(), ranked_.end(), [](const Scored& a, const Scored& b) { return a.second < b.second; });
        const size_t dims = in_.pca_dims;
        pool_rows_.clear();
        for (const auto& [score, g] : ranked_)
            for (int64_t r = in_.fine_offsets[g]; r < in_.fine_offsets[g + 1]; ++r) pool_rows_.push_back(static_cast<uint32_t>(r));
        pool_z_.resize(pool_rows_.size() * dims);
        pool_bias_.resize(pool_rows_.size());
        pool_resid_.resize(pool_rows_.size());
        for (size_t j = 0; j < pool_rows_.size(); ++j) {
            const uint32_t r = pool_rows_[j];
            std::copy_n(in_.z + static_cast<size_t>(r) * dims, dims, pool_z_.data() + j * dims);
            pool_bias_[j] = in_.centered_norm2[r];
            pool_resid_[j] = in_.resid[r];
        }
    }

    // Scores the members of cell i against its pool with one sgemm, keeping the best `candidates` per member.
    void score_cell(size_t list, size_t i, uint32_t* out) {
        gather_pool(list, i);
        const size_t f = list * in_.fine_per_coarse + i, dims = in_.pca_dims, keep = p_.candidates;
        const auto first = static_cast<size_t>(in_.fine_offsets[f]);
        const size_t count = static_cast<size_t>(in_.fine_offsets[f + 1]) - first, width = pool_rows_.size();
        cell_dots_.resize(count * width);
        dots(in_.z + first * dims, count, dims, pool_z_.data(), width, dims, dims, cell_dots_.data(), width);
        for (size_t a = 0; a < count; ++a) {
            const auto self = static_cast<uint32_t>(first + a);
            const float* row = cell_dots_.data() + a * width;
            const float resid_weight = 2.0f * p_.gamma * in_.resid[self];
            scored_.clear();
            for (size_t j = 0; j < width; ++j)
                if (pool_rows_[j] != self)
                    scored_.emplace_back(pool_bias_[j] - resid_weight * pool_resid_[j] - 2.0f * row[j], pool_rows_[j]);
            keep_smallest(scored_, keep);
            std::sort(scored_.begin(), scored_.end());
            uint32_t* dst = out + static_cast<size_t>(self) * keep;
            for (size_t j = 0; j < keep; ++j) dst[j] = j < scored_.size() ? scored_[j].second : kNoCandidate;
        }
    }

    const CellGraphInput& in_;
    const CellGraphParams& p_;
    const std::vector<float>& fine_mean_;
    const std::vector<float>& fine_norm_;
    const std::vector<float>& coarse_norm_;
    std::vector<uint32_t> list_mark_, lists_, pool_rows_;
    std::vector<float> coarse_dots_, fine_dots_, pool_z_, pool_bias_, pool_resid_, cell_dots_;
    std::vector<Scored> ranked_, scored_;
};

}  // namespace

std::vector<uint32_t> cell_graph_candidates(const CellGraphInput& in, const CellGraphParams& params) {
    std::vector<float> fine_mean, fine_norm;
    fine_means(in, fine_mean, fine_norm);
    std::vector<float> coarse_norm(in.n_coarse);
    for (size_t c = 0; c < in.n_coarse; ++c) {
        const float* cz = in.coarse_z + c * in.coarse_dims;
        float n2 = 0.0f;
        for (size_t d = 0; d < in.coarse_dims; ++d) n2 += cz[d] * cz[d];
        coarse_norm[c] = n2;
    }
    std::vector<uint32_t> out(in.n_rows * params.candidates, kNoCandidate);
    const tqd::BlasThreads single_blas(1);
#pragma omp parallel
    {
        ListWorker worker(in, params, fine_mean, fine_norm, coarse_norm);
#pragma omp for schedule(dynamic, 1)
        for (size_t list = 0; list < in.n_coarse; ++list) worker.run(list, out.data());
    }
    return out;
}

}  // namespace hh
