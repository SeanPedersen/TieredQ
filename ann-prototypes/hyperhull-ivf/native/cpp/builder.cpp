// All-C++ streaming PCA-first TieredQ index builder (see builder.hpp).
#include "builder.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <vector>

#include <immintrin.h>
#include <omp.h>

#include "tieredq_encode_float.h"
#include "tieredq_train_emeans.h"

extern "C" {
void ssyrk_(const char* uplo, const char* trans, const int* n, const int* k,
            const float* alpha, const float* a, const int* lda,
            const float* beta, float* c, const int* ldc);
void dsyevr_(const char* jobz, const char* range, const char* uplo, const int* n,
             double* a, const int* lda, const double* vl, const double* vu,
             const int* il, const int* iu, const double* abstol, int* m,
             double* w, double* z, const int* ldz, int* isuppz,
             double* work, const int* lwork, int* iwork, const int* liwork, int* info);
}

namespace hh {
namespace {

double secs_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

#if defined(__x86_64__) || defined(__i386__)
__attribute__((target("avx2,f16c")))
void decode_f16_avx2(const uint16_t* src, size_t n, float* dst) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i))));
    for (; i < n; ++i) dst[i] = tq::tieredq_detail::half_decode(src[i]);
}
#endif

void decode_f16_row(const uint16_t* src, size_t n, float* dst) {
#if defined(__x86_64__) || defined(__i386__)
    static const bool has_f16c = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c");
    if (has_f16c) return decode_f16_avx2(src, n, dst);
#endif
    for (size_t i = 0; i < n; ++i) dst[i] = tq::tieredq_detail::half_decode(src[i]);
}

void group_by(const uint32_t* labels, size_t n, size_t n_groups, std::vector<int64_t>& offsets,
              std::vector<uint32_t>& members) {
    offsets.assign(n_groups + 1, 0);
    for (size_t i = 0; i < n; ++i) ++offsets[labels[i] + 1];
    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
    members.resize(n);
    std::vector<int64_t> cursor(offsets.begin(), offsets.end() - 1);
    for (size_t i = 0; i < n; ++i) members[cursor[labels[i]]++] = static_cast<uint32_t>(i);
}

// In-place row gather rows[i] = rows_old[order[i]] by cycle following: one row of scratch and an n-byte
// visited map instead of a second (n, width) buffer.
void permute_rows_in_place(float* rows, size_t width, const int64_t* order, size_t n) {
    std::vector<uint8_t> placed(n, 0);
    std::vector<float> held(width);
    for (size_t start = 0; start < n; ++start) {
        if (placed[start]) continue;
        std::copy_n(rows + start * width, width, held.data());
        size_t dst = start;
        for (;;) {
            placed[dst] = 1;
            const size_t src = static_cast<size_t>(order[dst]);
            if (src == start) break;
            std::copy_n(rows + src * width, width, rows + dst * width);
            dst = src;
        }
        std::copy_n(held.data(), width, rows + dst * width);
    }
}

std::vector<float> mean_row(const float* rows, size_t n, size_t dim) {
    std::vector<float> mean(dim, 0.0f);
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < dim; ++j) mean[j] += rows[i * dim + j];
    for (float& v : mean) v /= static_cast<float>(n);
    return mean;
}

// z = Pᵀ(x − mean) for blocks of input rows: centred fp32 copy in a caller-owned slab, one sgemm per block.
class Projector {
   public:
    Projector(const float* rows_f32, const uint16_t* rows_f16, size_t dim, const std::vector<float>& mean,
              const std::vector<float>& proj, size_t pca_dims, const tq::tieredq_detail::TrainingLinalg& linalg)
        : f32_(rows_f32), f16_(rows_f16), dim_(dim), pca_dims_(pca_dims), mean_(mean), proj_(proj), linalg_(linalg) {}

    // Rows row_of(0 .. count) -> z (count × pca_dims); norm2 (nullable) receives ||x − mean||².
    // parallel: OpenMP decode + the caller's BLAS threads; otherwise a single-threaded decode (inside omp loops).
    template <typename RowOf>
    void project(RowOf row_of, size_t count, float* slab, float* z, float* norm2, bool parallel) const {
        auto centre = [&](size_t i) {
            const size_t r = row_of(i);
            float* dst = slab + i * dim_;
            if (f16_ != nullptr)
                decode_f16_row(f16_ + r * dim_, dim_, dst);
            else
                std::copy_n(f32_ + r * dim_, dim_, dst);
            float n2 = 0.0f;
            for (size_t d = 0; d < dim_; ++d) {
                const float c = dst[d] - mean_[d];
                dst[d] = c;
                n2 += c * c;
            }
            if (norm2 != nullptr) norm2[i] = n2;
        };
        if (parallel) {
#pragma omp parallel for schedule(static)
            for (size_t i = 0; i < count; ++i) centre(i);
        } else {
            for (size_t i = 0; i < count; ++i) centre(i);
        }
        const char trans_t = 'T', trans_n = 'N';
        const int m_pca = static_cast<int>(pca_dims_), k_dim = static_cast<int>(dim_), n_cnt = static_cast<int>(count);
        const float one = 1.0f, zero = 0.0f;
        linalg_.gemm(&trans_t, &trans_n, &m_pca, &n_cnt, &k_dim, &one, proj_.data(), &k_dim, slab, &k_dim, &zero, z,
                     &m_pca);
    }

   private:
    const float* f32_;
    const uint16_t* f16_;
    size_t dim_, pca_dims_;
    const std::vector<float>& mean_;
    const std::vector<float>& proj_;
    const tq::tieredq_detail::TrainingLinalg& linalg_;
};

// resid2 = max(||x − mean||² − ||z||², 0): the energy outside the PCA subspace.
void outside_energy(const float* z, const float* norm2, size_t count, size_t pca_dims, float* resid2) {
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < count; ++i) {
        const float* zr = z + i * pca_dims;
        float zn2 = 0.0f;
        for (size_t d = 0; d < pca_dims; ++d) zn2 += zr[d] * zr[d];
        resid2[i] = std::max(norm2[i] - zn2, 0.0f);
    }
}

// Pack 4-bit codes (dims multiple of 64) into the AVX2 layout: block b byte j = c[64b+j] | (c[64b+32+j] << 4).
inline void pack4_row(const uint8_t* c, size_t dims, uint8_t* dst) {
    const size_t n_blocks = dims / 64;
    for (size_t b = 0; b < n_blocks; ++b) {
        const uint8_t* src = c + b * 64;
        uint8_t* out = dst + b * 32;
        for (size_t j = 0; j < 32; ++j) out[j] = static_cast<uint8_t>(src[j] | (src[32 + j] << 4));
    }
}

}  // namespace

FastBuild::FastBuild(const float* rows_f32, const uint16_t* rows_f16, size_t n_rows_, size_t dim_, const BuildConfig& cfg)
    : n_rows(n_rows_),
      dim(dim_),
      pca_dims(cfg.pca_dims),
      coarse_dims(cfg.coarse_dims),
      n_coarse(cfg.coarse_lists),
      fine_per_coarse(cfg.fine_per_coarse),
      is_f16(rows_f16 != nullptr) {
    if (!rows_f32 && !rows_f16) throw std::invalid_argument("FastBuild: rows must be non-null");
    if (pca_dims == 0 || pca_dims % 64 != 0 || pca_dims > dim)
        throw std::invalid_argument("FastBuild: pca_dims must be a multiple of 64 and <= dim");
    if (coarse_dims > pca_dims) throw std::invalid_argument("FastBuild: coarse_dims > pca_dims");
    if (n_rows < n_coarse) throw std::invalid_argument("FastBuild: fewer rows than coarse_lists");

    namespace tqd = tq::tieredq_detail;
    const auto& linalg = tqd::TrainingLinalg::get();

    // 1. Streaming PCA: sample -> mean -> FP32 ssyrk scatter -> LAPACK dsyevr top-pca_dims eigenvectors
    auto t0 = std::chrono::steady_clock::now();
    const size_t sample_n = std::min(n_rows, cfg.pca_sample);
    auto picked = tqd::TrainingRng(cfg.seed).choice(n_rows, sample_n);
    std::sort(picked.begin(), picked.end());
    std::vector<float> sample(sample_n * dim);
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < sample_n; ++i) {
        const size_t r = picked[i];
        float* dst = sample.data() + i * dim;
        if (is_f16)
            decode_f16_row(rows_f16 + r * dim, dim, dst);
        else
            std::copy_n(rows_f32 + r * dim, dim, dst);
    }
    mean.assign(dim, 0.0f);
    std::vector<double> mean_acc(dim, 0.0);
#pragma omp parallel
    {
        std::vector<double> local(dim, 0.0);
#pragma omp for schedule(static)
        for (size_t i = 0; i < sample_n; ++i) {
            const float* row = sample.data() + i * dim;
            for (size_t d = 0; d < dim; ++d) local[d] += row[d];
        }
#pragma omp critical
        for (size_t d = 0; d < dim; ++d) mean_acc[d] += local[d];
    }
    for (size_t d = 0; d < dim; ++d) mean[d] = static_cast<float>(mean_acc[d] / static_cast<double>(sample_n));
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < sample_n; ++i) {
        float* row = sample.data() + i * dim;
        for (size_t d = 0; d < dim; ++d) row[d] -= mean[d];
    }
    {
        const tqd::BlasThreads blas_threads;
        std::vector<float> scatter_f32(dim * dim, 0.0f);
        const char uplo = 'L', trans = 'N';
        const int di = static_cast<int>(dim), ni = static_cast<int>(sample_n);
        const float one = 1.0f, zero = 0.0f;
        ssyrk_(&uplo, &trans, &di, &ni, &one, sample.data(), &di, &zero, scatter_f32.data(), &di);
        sample.clear();
        sample.shrink_to_fit();

        std::vector<double> scatter_f64(dim * dim);
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < dim * dim; ++i) scatter_f64[i] = static_cast<double>(scatter_f32[i]);
        scatter_f32.clear();
        scatter_f32.shrink_to_fit();

        const char jobz = 'V', range = 'I';
        const double vl = 0.0, vu = 0.0, abstol = 0.0;
        const int il = static_cast<int>(dim - pca_dims + 1), iu = static_cast<int>(dim);
        int found = 0, info = 0;
        std::vector<double> evals(dim), evecs(dim * pca_dims);
        std::vector<int> isuppz(2 * pca_dims);
        double work_q = 0.0;
        int iwork_q = 0, lwork = -1, liwork = -1;
        dsyevr_(&jobz, &range, &uplo, &di, scatter_f64.data(), &di, &vl, &vu, &il, &iu, &abstol, &found,
                evals.data(), evecs.data(), &di, isuppz.data(), &work_q, &lwork, &iwork_q, &liwork, &info);
        lwork = static_cast<int>(work_q);
        liwork = iwork_q;
        std::vector<double> work(static_cast<size_t>(lwork));
        std::vector<int> iwork(static_cast<size_t>(liwork));
        dsyevr_(&jobz, &range, &uplo, &di, scatter_f64.data(), &di, &vl, &vu, &il, &iu, &abstol, &found,
                evals.data(), evecs.data(), &di, isuppz.data(), work.data(), &lwork, iwork.data(), &liwork, &info);
        if (info != 0 || found != static_cast<int>(pca_dims))
            throw std::runtime_error("FastBuild: dsyevr failed");
        proj.resize(pca_dims * dim);
        proj_offset.assign(pca_dims, 0.0f);
        for (size_t p = 0; p < pca_dims; ++p) {
            const double* col = evecs.data() + (pca_dims - 1 - p) * dim;
            float* dst = proj.data() + p * dim;
            double off = 0.0;
            for (size_t d = 0; d < dim; ++d) {
                dst[d] = static_cast<float>(col[d]);
                off += col[d] * static_cast<double>(mean[d]);
            }
            proj_offset[p] = static_cast<float>(off);
        }
    }
    stats.pca_s = secs_since(t0);

    // 2. Chunked parallel FP16/FP32 -> centered slab -> sgemm projection + exact norm2 & resid2.
    // Streaming (cfg.stream_z) never holds the full (n_rows, pca_dims) z: each stage re-projects the rows it needs.
    t0 = std::chrono::steady_clock::now();
    const bool stream = cfg.stream_z;
    const Projector projector(rows_f32, rows_f16, dim, mean, proj, pca_dims, linalg);
    std::vector<float> z;
    std::vector<float> norm2(n_rows), resid2(n_rows);
    constexpr size_t kChunk = 8192;
    std::vector<float> slab(std::min(n_rows, kChunk) * dim);
    if (!stream) {
        z.resize(n_rows * pca_dims);
        const tqd::BlasThreads blas_threads;
        for (size_t first = 0; first < n_rows; first += kChunk) {
            const size_t cnt = std::min(kChunk, n_rows - first);
            float* z_block = z.data() + first * pca_dims;
            projector.project([first](size_t i) { return first + i; }, cnt, slab.data(), z_block, norm2.data() + first, true);
            outside_energy(z_block, norm2.data() + first, cnt, pca_dims, resid2.data() + first);
        }
        slab.clear();
        slab.shrink_to_fit();
    }
    stats.project_s = secs_since(t0);

    // 3a. Coarse TieredQ e-means partition directly in PCA space
    t0 = std::chrono::steady_clock::now();
    const size_t coarse_sample = std::min(n_rows, n_coarse * cfg.sample_rows_per_list);
    auto coarse_picked = tqd::TrainingRng(cfg.seed).choice(n_rows, coarse_sample);
    std::sort(coarse_picked.begin(), coarse_picked.end());
    std::vector<float> coarse_rows;  // streaming: the projected training sample only
    if (stream) {
        coarse_rows.resize(coarse_sample * pca_dims);
        const tqd::BlasThreads blas_threads;
        for (size_t first = 0; first < coarse_sample; first += kChunk) {
            const size_t cnt = std::min(kChunk, coarse_sample - first);
            projector.project([&](size_t i) { return static_cast<size_t>(coarse_picked[first + i]); }, cnt,
                              slab.data(), coarse_rows.data() + first * pca_dims, nullptr, true);
        }
    }
    const tqd::TrainingRowSource source = [&](const uint32_t* positions, size_t n, float* out) {
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i) {
            const float* src = stream ? coarse_rows.data() + static_cast<size_t>(positions[i]) * pca_dims
                                      : z.data() + static_cast<size_t>(coarse_picked[positions[i]]) * pca_dims;
            std::copy_n(src, pca_dims, out + i * pca_dims);
        }
    };
    tq::TieredQCoarseTraining training;
    training.assignment_supers = 0;
    training.sample_rows_per_list = cfg.sample_rows_per_list;
    training.emeans_epochs = cfg.coarse_epochs;
    const auto coarse = tqd::train_coarse_rows(source, coarse_sample, pca_dims, n_coarse, cfg.seed, training);
    const auto coarse_full = coarse.centroids();
    coarse_z.resize(n_coarse * coarse_dims);
    for (size_t c = 0; c < n_coarse; ++c)
        std::copy_n(coarse_full.data() + c * pca_dims, coarse_dims, coarse_z.data() + c * coarse_dims);
    coarse_rows.clear(); coarse_rows.shrink_to_fit();
    std::vector<uint32_t> assignment(n_rows);
    const tqd::BlasAssigner assigner(coarse);
    if (!stream) {
        assigner.assign(z.data(), n_rows, assignment.data());
    } else {
        std::vector<float> z_block(std::min(n_rows, kChunk) * pca_dims);
        const tqd::BlasThreads blas_threads;
        for (size_t first = 0; first < n_rows; first += kChunk) {
            const size_t cnt = std::min(kChunk, n_rows - first);
            projector.project([first](size_t i) { return first + i; }, cnt, slab.data(), z_block.data(),
                              norm2.data() + first, true);
            outside_energy(z_block.data(), norm2.data() + first, cnt, pca_dims, resid2.data() + first);
            assigner.assign(z_block.data(), cnt, assignment.data() + first);
        }
    }
    stats.coarse_s = secs_since(t0);

    // 3b. Fine TieredQ e-means inside each coarse list in PCA space (one list per thread)
    t0 = std::chrono::steady_clock::now();
    const size_t m = fine_per_coarse;
    const size_t n_fine = n_coarse * m;
    std::vector<uint32_t> members;
    group_by(assignment.data(), n_rows, n_coarse, coarse_offsets, members);
    ids.resize(n_rows);
    fine_offsets.assign(n_fine + 1, 0);
    std::vector<float> fine_cent_z(n_fine * pca_dims);
    // streaming: per-cell Σz and per-list Σz² (fp64) replace the later pass over z for the sketch statistics
    std::vector<double> cell_sum(stream ? n_fine * pca_dims : 0), list_sq(stream ? n_coarse * pca_dims : 0);
    {
        const tqd::BlasThreads single_blas(1);
#pragma omp parallel
        {
            omp_set_num_threads(1);
#pragma omp for schedule(dynamic, 1)
            for (size_t list = 0; list < n_coarse; ++list) {
                const int64_t first = coarse_offsets[list];
                const size_t count = static_cast<size_t>(coarse_offsets[list + 1] - first);
                const uint32_t* list_rows = members.data() + first;
                std::vector<float> cell(count * pca_dims), centroids, half_norms;
                if (stream) {
                    std::vector<float> list_slab(count * dim);
                    projector.project([list_rows](size_t i) { return static_cast<size_t>(list_rows[i]); }, count,
                                      list_slab.data(), cell.data(), nullptr, false);
                } else {
                    for (size_t i = 0; i < count; ++i)
                        std::copy_n(z.data() + static_cast<size_t>(list_rows[i]) * pca_dims, pca_dims, cell.data() + i * pca_dims);
                }
                const size_t k = std::min(m, count);
                std::vector<uint32_t> labels(count, 0), fine_members;
                if (k >= 2) {
                    centroids = tqd::train_emeans(cell.data(), count, pca_dims, k, cfg.seed + list, cfg.fine_epochs);
                    half_norms.resize(k);
                    for (size_t c = 0; c < k; ++c) {
                        const float* cent = centroids.data() + c * pca_dims;
                        half_norms[c] = 0.5f * std::inner_product(cent, cent + pca_dims, cent, 0.0f);
                    }
                    tqd::nearest_centroids(centroids.data(), half_norms.data(), k, pca_dims, cell.data(), count, labels.data());
                } else if (k == 1) {
                    centroids = mean_row(cell.data(), count, pca_dims);
                } else {
                    centroids.assign(coarse_full.begin() + static_cast<ptrdiff_t>(list * pca_dims),
                                     coarse_full.begin() + static_cast<ptrdiff_t>((list + 1) * pca_dims));
                }
                const size_t trained = std::max<size_t>(k, 1);
                std::vector<int64_t> fine_local;
                group_by(labels.data(), count, trained, fine_local, fine_members);
                for (size_t i = 0; i < count; ++i) ids[first + static_cast<int64_t>(i)] = list_rows[fine_members[i]];
                if (stream) {
                    double* sq = list_sq.data() + list * pca_dims;
                    for (size_t c = 0; c < trained; ++c) {
                        double* sum = cell_sum.data() + (list * m + c) * pca_dims;
                        for (int64_t j = fine_local[c]; j < fine_local[c + 1]; ++j) {
                            const float* zr = cell.data() + static_cast<size_t>(fine_members[static_cast<size_t>(j)]) * pca_dims;
                            for (size_t d = 0; d < pca_dims; ++d) {
                                sum[d] += zr[d];
                                sq[d] += static_cast<double>(zr[d]) * zr[d];
                            }
                        }
                    }
                }
                for (size_t slot = 0; slot < m; ++slot) {
                    const size_t src_c = slot % trained;
                    const size_t sz = slot < trained ? static_cast<size_t>(fine_local[src_c + 1] - fine_local[src_c]) : 0;
                    fine_offsets[list * m + slot + 1] = static_cast<int64_t>(sz);
                    std::copy_n(centroids.data() + src_c * pca_dims, pca_dims,
                                fine_cent_z.data() + (list * m + slot) * pca_dims);
                }
            }
        }
    }
    std::partial_sum(fine_offsets.begin(), fine_offsets.end(), fine_offsets.begin());
    stats.fine_s = secs_since(t0);

    // 3c. Reorder z in place (no second n×pca_dims buffer), then stored vectors and per-row norms in parallel
    t0 = std::chrono::steady_clock::now();
    members.clear(); members.shrink_to_fit();
    assignment.clear(); assignment.shrink_to_fit();
    if (!stream) {
        permute_rows_in_place(z.data(), pca_dims, ids.data(), n_rows);
        z_ordered = std::move(z);
    }
    std::vector<float> resid2_ord(n_rows);
    centered_norm2.resize(n_rows);
    if (is_f16)
        vectors_f16.resize(n_rows * dim);
    else
        vectors_f32.resize(n_rows * dim);
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n_rows; ++i) {
        const size_t src = static_cast<size_t>(ids[i]);
        resid2_ord[i] = resid2[src];
        centered_norm2[i] = norm2[src];
        if (is_f16)
            std::copy_n(rows_f16 + src * dim, dim, vectors_f16.data() + i * dim);
        else
            std::copy_n(rows_f32 + src * dim, dim, vectors_f32.data() + i * dim);
    }
    norm2.clear(); norm2.shrink_to_fit();
    resid2.clear(); resid2.shrink_to_fit();
    stats.reorder_s = secs_since(t0);

    // 4. Parallel OpenMP Gaussian-clipped 4-bit quantization of fine centroids and residuals
    t0 = std::chrono::steady_clock::now();
    // 4a. Fine centroids
    std::vector<double> f_sum(pca_dims, 0.0), f_sum2(pca_dims, 0.0);
    size_t n_nonempty = 0;
    for (size_t f = 0; f < n_fine; ++f) {
        if (fine_offsets[f + 1] == fine_offsets[f]) continue;
        ++n_nonempty;
        const float* c = fine_cent_z.data() + f * pca_dims;
        for (size_t d = 0; d < pca_dims; ++d) {
            f_sum[d] += c[d];
            f_sum2[d] += static_cast<double>(c[d]) * c[d];
        }
    }
    fine_lo.resize(pca_dims);
    fine_step.resize(pca_dims);
    for (size_t d = 0; d < pca_dims; ++d) {
        const double mu = f_sum[d] / static_cast<double>(std::max<size_t>(n_nonempty, 1));
        const double var = std::max(f_sum2[d] / static_cast<double>(std::max<size_t>(n_nonempty, 1)) - mu * mu, 0.0);
        const double sd = std::sqrt(var) + 1e-12;
        fine_lo[d] = static_cast<float>(mu - cfg.fine_span * sd);
        fine_step[d] = static_cast<float>(2.0 * cfg.fine_span * sd / 15.0);
    }
    fine_codes.resize(n_fine * (pca_dims / 2));
    fine_bias.resize(n_fine);
    fine_rank_bias.resize(n_fine);
    std::vector<float> cent_hat(n_fine * pca_dims);
#pragma omp parallel for schedule(static)
    for (size_t f = 0; f < n_fine; ++f) {
        const float* src = fine_cent_z.data() + f * pca_dims;
        float* deq = cent_hat.data() + f * pca_dims;
        std::vector<uint8_t> c(pca_dims);
        float n2 = 0.0f;
        for (size_t d = 0; d < pca_dims; ++d) {
            const float qv = std::clamp(std::rint((src[d] - fine_lo[d]) / fine_step[d]), 0.0f, 15.0f);
            c[d] = static_cast<uint8_t>(qv);
            const float v = fine_lo[d] + fine_step[d] * qv;
            deq[d] = v;
            n2 += v * v;
        }
        pack4_row(c.data(), pca_dims, fine_codes.data() + f * (pca_dims / 2));
        fine_bias[f] = n2;
        if (cfg.beta != 0.0f && fine_offsets[f + 1] > fine_offsets[f]) {
            const int64_t rb = fine_offsets[f], re = fine_offsets[f + 1];
            double m_x = 0.0;
            for (int64_t r = rb; r < re; ++r) m_x += centered_norm2[static_cast<size_t>(r)];
            m_x /= static_cast<double>(re - rb);
            float cn2_pca = 0.0f;
            for (size_t d = 0; d < pca_dims; ++d) cn2_pca += src[d] * src[d];
            fine_rank_bias[f] = n2 + cfg.beta * static_cast<float>(std::max(m_x - cn2_pca, 0.0));
        } else {
            fine_rank_bias[f] = n2;
        }
    }

    // 4b. Member sketch (residual or absolute) stats + quantization + packing
    std::vector<uint32_t> cell_of_row(n_rows);
    for (size_t f = 0; f < n_fine; ++f)
        for (int64_t r = fine_offsets[f]; r < fine_offsets[f + 1]; ++r)
            cell_of_row[static_cast<size_t>(r)] = static_cast<uint32_t>(f);

    std::vector<double> s_sum(pca_dims, 0.0), s_sum2(pca_dims, 0.0);
    if (stream) {
        // Σ(z − ĉ) = Σ_f (S1_f − n_f ĉ_f), Σ(z − ĉ)² = Σz² − 2 Σ_f ĉ_f·S1_f + Σ_f n_f ĉ_f² (ĉ = 0 without residual)
        for (size_t list = 0; list < n_coarse; ++list)
            for (size_t d = 0; d < pca_dims; ++d) s_sum2[d] += list_sq[list * pca_dims + d];
        for (size_t f = 0; f < n_fine; ++f) {
            const double n_f = static_cast<double>(fine_offsets[f + 1] - fine_offsets[f]);
            const double* sum = cell_sum.data() + f * pca_dims;
            const float* ch = cent_hat.data() + f * pca_dims;
            for (size_t d = 0; d < pca_dims; ++d) {
                const double c = cfg.residual ? static_cast<double>(ch[d]) : 0.0;
                s_sum[d] += sum[d] - n_f * c;
                s_sum2[d] += n_f * c * c - 2.0 * c * sum[d];
            }
        }
        cell_sum.clear(); cell_sum.shrink_to_fit();
    } else {
#pragma omp parallel
        {
            std::vector<double> lsum(pca_dims, 0.0), lsum2(pca_dims, 0.0);
#pragma omp for schedule(static)
            for (size_t r = 0; r < n_rows; ++r) {
                const float* zr = z_ordered.data() + r * pca_dims;
                const float* ch = cfg.residual ? (cent_hat.data() + static_cast<size_t>(cell_of_row[r]) * pca_dims) : nullptr;
                for (size_t d = 0; d < pca_dims; ++d) {
                    const double v = ch ? (zr[d] - ch[d]) : zr[d];
                    lsum[d] += v;
                    lsum2[d] += v * v;
                }
            }
#pragma omp critical
            for (size_t d = 0; d < pca_dims; ++d) {
                s_sum[d] += lsum[d];
                s_sum2[d] += lsum2[d];
            }
        }
    }
    sketch_lo.resize(pca_dims);
    sketch_step.resize(pca_dims);
    for (size_t d = 0; d < pca_dims; ++d) {
        const double mu = s_sum[d] / static_cast<double>(n_rows);
        const double var = std::max(s_sum2[d] / static_cast<double>(n_rows) - mu * mu, 0.0);
        const double sd = std::sqrt(var) + 1e-12;
        sketch_lo[d] = static_cast<float>(mu - cfg.sketch_span * sd);
        sketch_step[d] = static_cast<float>(2.0 * cfg.sketch_span * sd / 15.0);
    }

    sketch_codes.resize(n_rows * (pca_dims / 2));
    sketch_bias.resize(n_rows);
    sketch_resid.resize(n_rows);
    auto encode_row = [&](size_t r, const float* zr, uint8_t* c) {
        const float* ch = cfg.residual ? (cent_hat.data() + static_cast<size_t>(cell_of_row[r]) * pca_dims) : nullptr;
        float en2 = 0.0f, cross = 0.0f;
        for (size_t d = 0; d < pca_dims; ++d) {
            const float val = ch ? (zr[d] - ch[d]) : zr[d];
            const float qv = std::clamp(std::rint((val - sketch_lo[d]) / sketch_step[d]), 0.0f, 15.0f);
            c[d] = static_cast<uint8_t>(qv);
            const float eh = sketch_lo[d] + sketch_step[d] * qv;
            en2 += eh * eh;
            if (ch) cross += ch[d] * eh;
        }
        pack4_row(c, pca_dims, sketch_codes.data() + r * (pca_dims / 2));
        const float r2 = resid2_ord[r];
        sketch_bias[r] = en2 + 2.0f * cross + r2;
        sketch_resid[r] = std::sqrt(r2);
    };
    if (!stream) {
#pragma omp parallel
        {
            std::vector<uint8_t> c(pca_dims);
#pragma omp for schedule(static)
            for (size_t r = 0; r < n_rows; ++r) encode_row(r, z_ordered.data() + r * pca_dims, c.data());
        }
    } else {
        // re-project the reordered stored vectors slab by slab
        const Projector ordered(is_f16 ? nullptr : vectors_f32.data(), is_f16 ? vectors_f16.data() : nullptr, dim, mean,
                                proj, pca_dims, linalg);
        std::vector<float> z_block(std::min(n_rows, kChunk) * pca_dims);
        const tqd::BlasThreads blas_threads;
        for (size_t first = 0; first < n_rows; first += kChunk) {
            const size_t cnt = std::min(kChunk, n_rows - first);
            ordered.project([first](size_t i) { return first + i; }, cnt, slab.data(), z_block.data(), nullptr, true);
#pragma omp parallel
            {
                std::vector<uint8_t> c(pca_dims);
#pragma omp for schedule(static)
                for (size_t i = 0; i < cnt; ++i) encode_row(first + i, z_block.data() + i * pca_dims, c.data());
            }
        }
        slab.clear(); slab.shrink_to_fit();
    }
    stats.quantize_s = secs_since(t0);
}

}  // namespace hh
