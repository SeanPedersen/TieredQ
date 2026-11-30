// All-C++ streaming PCA-first index builder for HullRouter:
// 1. Streaming PCA from FP16 or FP32 input (ssyrk + LAPACK dsyevr top-k eigenvectors; no full FP32 copy).
// 2. Chunked parallel FP16->FP32 projection + exact norm2/resid2 computation via sgemm.
// 3. Two-level TieredQ e-means partition directly in PCA space (6x fewer FLOPs on 1536-d, tighter cells).
// 4. Parallel OpenMP Gaussian-clipped 4-bit quantization of fine centroids & cell residuals.
// 5. Retains ordered z, resid and centered norms so graph builds skip re-projection (unless stream_z).
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace hh {

struct BuildConfig {
    size_t coarse_lists = 1024;
    size_t fine_per_coarse = 32;
    size_t pca_dims = 256;
    size_t coarse_dims = 64;
    size_t pca_sample = 32768;
    double coarse_epochs = 2.5;
    uint32_t sample_rows_per_list = 256;
    double fine_epochs = 2.5;
    float fine_span = 2.55f;
    float sketch_span = 2.40f;
    float beta = 0.0f;
    bool residual = true;
    uint64_t seed = 42;
    // never hold the full (n_rows, pca_dims) fp32 z: re-project rows per stage (~3 projections instead of 1);
    // z_ordered stays empty, so graphs must re-project their rows
    bool stream_z = false;
};

struct BuildStats {
    double pca_s = 0, project_s = 0, coarse_s = 0, fine_s = 0, reorder_s = 0, quantize_s = 0;
};

class FastBuild {
   public:
    // Exactly one of rows_f32 or rows_f16 must be non-null. Output vectors keep the input dtype.
    FastBuild(const float* rows_f32, const uint16_t* rows_f16, size_t n_rows, size_t dim, const BuildConfig& cfg);

    size_t n_rows = 0, dim = 0, pca_dims = 0, coarse_dims = 0, n_coarse = 0, fine_per_coarse = 0;
    bool is_f16 = false;
    std::vector<float> mean;            // (dim)
    std::vector<float> proj;            // (pca_dims, dim)
    std::vector<float> proj_offset;     // (pca_dims)
    std::vector<float> coarse_z;        // (n_coarse, coarse_dims)
    std::vector<uint8_t> fine_codes;    // (n_fine, pca_dims / 2)
    std::vector<float> fine_lo, fine_step, fine_bias, fine_rank_bias;
    std::vector<uint8_t> sketch_codes;  // (n_rows, pca_dims / 2)
    std::vector<float> sketch_lo, sketch_step, sketch_bias, sketch_resid;
    std::vector<float> vectors_f32;     // populated iff !is_f16
    std::vector<uint16_t> vectors_f16;  // populated iff is_f16
    std::vector<int64_t> ids;           // (n_rows)
    std::vector<int64_t> coarse_offsets;
    std::vector<int64_t> fine_offsets;
    std::vector<float> z_ordered;       // (n_rows, pca_dims) in stored-row order (for zero-reproj graph build)
    std::vector<float> centered_norm2;  // (n_rows) ||x - mean||² in stored-row order (cell graph scores)
    BuildStats stats;
};

}  // namespace hh
