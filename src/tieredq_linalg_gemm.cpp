// Cache-blocked SIMD BLAS-3 (sgemm, dgemm, ssyrk, dsyrk) + direct SIMD GEMV fast paths.
// Follows the BLIS 5-loop structure (L3/L2/L1 blocking with 64-byte aligned packed micro-panels), AVX2 8x8 transpose
// packing, 4x-unrolled 16x6 FP32 / 8x6 FP64 AVX2+FMA micro-kernels (12 YMM accumulators, zero spills), 32x6 FP32 /
// 16x6 FP64 AVX-512 micro-kernels, NEON on AArch64, and portable scalar fallback.
#include "tieredq_linalg_native.h"
#include "tieredq_parallel.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <vector>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define TQ_LINALG_X86 1
#elif defined(__aarch64__)
#include <arm_neon.h>
#define TQ_LINALG_NEON 1
#endif

namespace tq::tieredq_detail {
namespace {

inline bool is_trans(char c) noexcept { return c == 'T' || c == 't' || c == 'C' || c == 'c'; }
inline bool is_lower(char c) noexcept { return c == 'L' || c == 'l'; }

// 64-byte-aligned reusable scratch buffer (avoids unaligned vector stores and repeated allocations).
template <class T>
class AlignedScratch {
 public:
  ~AlignedScratch() { release(); }
  AlignedScratch() = default;
  AlignedScratch(const AlignedScratch&) = delete;
  AlignedScratch& operator=(const AlignedScratch&) = delete;

  T* ensure(size_t count) {
    if (count > capacity_) {
      release();
      const size_t bytes = ((count * sizeof(T) + 63) / 64) * 64;
      data_ = static_cast<T*>(::operator new(bytes, std::align_val_t{64}));
      capacity_ = bytes / sizeof(T);
    }
    return data_;
  }

 private:
  void release() {
    if (data_) {
      ::operator delete(data_, std::align_val_t{64});
      data_ = nullptr;
      capacity_ = 0;
    }
  }
  T* data_ = nullptr;
  size_t capacity_ = 0;
};

#ifdef TQ_LINALG_X86
inline bool has_avx512f() {
  static const bool supported = __builtin_cpu_supports("avx512f");
  return supported;
}
inline bool has_avx2_fma() {
  static const bool supported = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
  return supported;
}

__attribute__((target("avx2"), always_inline)) inline float hsum256_ps_avx2(__m256 v) {
  const __m128 lo = _mm256_castps256_ps128(v);
  const __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 s = _mm_add_ps(lo, hi);
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 0x55));
  return _mm_cvtss_f32(s);
}

inline float hsum256_ps_fallback(const float* buf) {
  return (buf[0] + buf[4]) + (buf[1] + buf[5]) + (buf[2] + buf[6]) + (buf[3] + buf[7]);
}

// In-register 8x8 FP32 AVX2 transpose writing 8 rows of stride `dst_stride`.
__attribute__((target("avx2"), always_inline)) inline void transpose8x8_regs_avx2(
    __m256 r0, __m256 r1, __m256 r2, __m256 r3, __m256 r4, __m256 r5, __m256 r6, __m256 r7,
    float* dst, size_t dst_stride) {
  __m256 t0 = _mm256_unpacklo_ps(r0, r1);
  __m256 t1 = _mm256_unpackhi_ps(r0, r1);
  __m256 t2 = _mm256_unpacklo_ps(r2, r3);
  __m256 t3 = _mm256_unpackhi_ps(r2, r3);
  __m256 t4 = _mm256_unpacklo_ps(r4, r5);
  __m256 t5 = _mm256_unpackhi_ps(r4, r5);
  __m256 t6 = _mm256_unpacklo_ps(r6, r7);
  __m256 t7 = _mm256_unpackhi_ps(r6, r7);

  __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
  __m256 s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
  __m256 s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
  __m256 s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
  __m256 s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
  __m256 s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
  __m256 s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
  __m256 s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));

  _mm256_storeu_ps(dst + 0 * dst_stride, _mm256_permute2f128_ps(s0, s4, 0x20));
  _mm256_storeu_ps(dst + 1 * dst_stride, _mm256_permute2f128_ps(s1, s5, 0x20));
  _mm256_storeu_ps(dst + 2 * dst_stride, _mm256_permute2f128_ps(s2, s6, 0x20));
  _mm256_storeu_ps(dst + 3 * dst_stride, _mm256_permute2f128_ps(s3, s7, 0x20));
  _mm256_storeu_ps(dst + 4 * dst_stride, _mm256_permute2f128_ps(s0, s4, 0x31));
  _mm256_storeu_ps(dst + 5 * dst_stride, _mm256_permute2f128_ps(s1, s5, 0x31));
  _mm256_storeu_ps(dst + 6 * dst_stride, _mm256_permute2f128_ps(s2, s6, 0x31));
  _mm256_storeu_ps(dst + 7 * dst_stride, _mm256_permute2f128_ps(s3, s7, 0x31));
}

// 8x8 in-register FP32 AVX2 transpose: reads 8 rows of stride `src_stride`, writes 8 transposed rows of stride `dst_stride`.
__attribute__((target("avx2"))) inline void transpose8x8_ps_avx2(const float* src, size_t src_stride, float* dst,
                                                                 size_t dst_stride) {
  transpose8x8_regs_avx2(_mm256_loadu_ps(src + 0 * src_stride), _mm256_loadu_ps(src + 1 * src_stride),
                         _mm256_loadu_ps(src + 2 * src_stride), _mm256_loadu_ps(src + 3 * src_stride),
                         _mm256_loadu_ps(src + 4 * src_stride), _mm256_loadu_ps(src + 5 * src_stride),
                         _mm256_loadu_ps(src + 6 * src_stride), _mm256_loadu_ps(src + 7 * src_stride),
                         dst, dst_stride);
}

// 4x4 in-register FP64 AVX2 transpose: reads 4 rows of stride `src_stride`, writes 4 transposed rows of stride `dst_stride`.
__attribute__((target("avx2"))) inline void transpose4x4_pd_avx2(const double* src, size_t src_stride, double* dst,
                                                                 size_t dst_stride) {
  const __m256d r0 = _mm256_loadu_pd(src + 0 * src_stride);
  const __m256d r1 = _mm256_loadu_pd(src + 1 * src_stride);
  const __m256d r2 = _mm256_loadu_pd(src + 2 * src_stride);
  const __m256d r3 = _mm256_loadu_pd(src + 3 * src_stride);

  const __m256d t0 = _mm256_unpacklo_pd(r0, r1);
  const __m256d t1 = _mm256_unpackhi_pd(r0, r1);
  const __m256d t2 = _mm256_unpacklo_pd(r2, r3);
  const __m256d t3 = _mm256_unpackhi_pd(r2, r3);

  _mm256_storeu_pd(dst + 0 * dst_stride, _mm256_permute2f128_pd(t0, t2, 0x20));
  _mm256_storeu_pd(dst + 1 * dst_stride, _mm256_permute2f128_pd(t1, t3, 0x20));
  _mm256_storeu_pd(dst + 2 * dst_stride, _mm256_permute2f128_pd(t0, t2, 0x31));
  _mm256_storeu_pd(dst + 3 * dst_stride, _mm256_permute2f128_pd(t1, t3, 0x31));
}

// Fast AVX2 packer for FP64 op(A) with MR=8 (uses 4x4 AVX2 transpose when ta == true).
__attribute__((target("avx2"))) void pack_a_f64_mr8_avx2(bool ta, size_t mc, size_t kc, const double* a, size_t lda,
                                                         size_t row0, size_t k0, double* out) {
  for (size_t ir = 0; ir < mc; ir += 8) {
    const size_t mr = std::min<size_t>(8, mc - ir);
    if (!ta) {
      if (mr == 8) {
        for (size_t p = 0; p < kc; ++p) {
          const double* src = a + (row0 + ir) + (k0 + p) * lda;
          _mm256_store_pd(out, _mm256_loadu_pd(src));
          _mm256_store_pd(out + 4, _mm256_loadu_pd(src + 4));
          out += 8;
        }
      } else {
        for (size_t p = 0; p < kc; ++p) {
          const double* src = a + (row0 + ir) + (k0 + p) * lda;
          for (size_t i = 0; i < mr; ++i) out[i] = src[i];
          for (size_t i = mr; i < 8; ++i) out[i] = 0.0;
          out += 8;
        }
      }
    } else if (mr == 8) {
      size_t p = 0;
      for (; p + 4 <= kc; p += 4) {
        const double* s0 = a + (k0 + p) + (row0 + ir) * lda;
        transpose4x4_pd_avx2(s0, lda, out, 8);
        transpose4x4_pd_avx2(s0 + 4 * lda, lda, out + 4, 8);
        out += 4 * 8;
      }
      for (; p < kc; ++p) {
        const double* src = a + (k0 + p) + (row0 + ir) * lda;
        for (size_t i = 0; i < 8; ++i) out[i] = src[i * lda];
        out += 8;
      }
    } else {
      for (size_t p = 0; p < kc; ++p) {
        const double* src = a + (k0 + p) + (row0 + ir) * lda;
        for (size_t i = 0; i < mr; ++i) out[i] = src[i * lda];
        for (size_t i = mr; i < 8; ++i) out[i] = 0.0;
        out += 8;
      }
    }
  }
}

// Fast AVX2 packer for FP64 op(B) with NR=6 (4x unrolled reads when !tb).
__attribute__((target("avx2"))) void pack_b_f64_nr6_avx2(bool tb, size_t kc, size_t nc, const double* b, size_t ldb,
                                                         size_t k0, size_t col0, double* out) {
  for (size_t jr = 0; jr < nc; jr += 6) {
    const size_t nr = std::min<size_t>(6, nc - jr);
    if (!tb && nr == 6) {
      const double* b0 = b + k0 + (col0 + jr + 0) * ldb;
      const double* b1 = b + k0 + (col0 + jr + 1) * ldb;
      const double* b2 = b + k0 + (col0 + jr + 2) * ldb;
      const double* b3 = b + k0 + (col0 + jr + 3) * ldb;
      const double* b4 = b + k0 + (col0 + jr + 4) * ldb;
      const double* b5 = b + k0 + (col0 + jr + 5) * ldb;
      size_t p = 0;
      for (; p + 4 <= kc; p += 4) {
        out[0] = b0[p + 0]; out[1] = b1[p + 0]; out[2] = b2[p + 0]; out[3] = b3[p + 0]; out[4] = b4[p + 0]; out[5] = b5[p + 0];
        out[6] = b0[p + 1]; out[7] = b1[p + 1]; out[8] = b2[p + 1]; out[9] = b3[p + 1]; out[10] = b4[p + 1]; out[11] = b5[p + 1];
        out[12] = b0[p + 2]; out[13] = b1[p + 2]; out[14] = b2[p + 2]; out[15] = b3[p + 2]; out[16] = b4[p + 2]; out[17] = b5[p + 2];
        out[18] = b0[p + 3]; out[19] = b1[p + 3]; out[20] = b2[p + 3]; out[21] = b3[p + 3]; out[22] = b4[p + 3]; out[23] = b5[p + 3];
        out += 24;
      }
      for (; p < kc; ++p) {
        out[0] = b0[p]; out[1] = b1[p]; out[2] = b2[p]; out[3] = b3[p]; out[4] = b4[p]; out[5] = b5[p];
        out += 6;
      }
    } else if (!tb) {
      for (size_t p = 0; p < kc; ++p) {
        const double* src = b + (k0 + p) + (col0 + jr) * ldb;
        for (size_t j = 0; j < nr; ++j) out[j] = src[j * ldb];
        for (size_t j = nr; j < 6; ++j) out[j] = 0.0;
        out += 6;
      }
    } else {
      for (size_t p = 0; p < kc; ++p) {
        const double* src = b + (col0 + jr) + (k0 + p) * ldb;
        for (size_t j = 0; j < nr; ++j) out[j] = src[j];
        for (size_t j = nr; j < 6; ++j) out[j] = 0.0;
        out += 6;
      }
    }
  }
}

__attribute__((target("avx2,fma"), always_inline)) inline __m256 decode_sq8_8_avx2(const int8_t* ptr, __m256 sc,
                                                                                   __m256 off) {
  const __m128i bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(ptr));
  return _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes)), sc, off);
}

// On-the-fly SQ8 (int8 -> float32: code * scale + offset) AVX2+FMA packer for row-major A with MR=16.
__attribute__((target("avx2,fma"))) void pack_a_sq8_f32_mr16_avx2(size_t mc, size_t kc, const int8_t* codes, size_t lda,
                                                                  const float* scales, const float* offsets,
                                                                  size_t row0, size_t k0, float* out) {
  for (size_t ir = 0; ir < mc; ir += 16) {
    const size_t mr = std::min<size_t>(16, mc - ir);
    if (mr == 16) {
      size_t p = 0;
      for (; p + 8 <= kc; p += 8) {
        const __m256 sc = _mm256_loadu_ps(scales + k0 + p);
        const __m256 off = _mm256_loadu_ps(offsets + k0 + p);
        const int8_t* s0 = codes + (k0 + p) + (row0 + ir) * lda;
        transpose8x8_regs_avx2(decode_sq8_8_avx2(s0 + 0 * lda, sc, off), decode_sq8_8_avx2(s0 + 1 * lda, sc, off),
                               decode_sq8_8_avx2(s0 + 2 * lda, sc, off), decode_sq8_8_avx2(s0 + 3 * lda, sc, off),
                               decode_sq8_8_avx2(s0 + 4 * lda, sc, off), decode_sq8_8_avx2(s0 + 5 * lda, sc, off),
                               decode_sq8_8_avx2(s0 + 6 * lda, sc, off), decode_sq8_8_avx2(s0 + 7 * lda, sc, off),
                               out, 16);
        const int8_t* s8 = s0 + 8 * lda;
        transpose8x8_regs_avx2(decode_sq8_8_avx2(s8 + 0 * lda, sc, off), decode_sq8_8_avx2(s8 + 1 * lda, sc, off),
                               decode_sq8_8_avx2(s8 + 2 * lda, sc, off), decode_sq8_8_avx2(s8 + 3 * lda, sc, off),
                               decode_sq8_8_avx2(s8 + 4 * lda, sc, off), decode_sq8_8_avx2(s8 + 5 * lda, sc, off),
                               decode_sq8_8_avx2(s8 + 6 * lda, sc, off), decode_sq8_8_avx2(s8 + 7 * lda, sc, off),
                               out + 8, 16);
        out += 8 * 16;
      }
      for (; p < kc; ++p) {
        const float sc = scales[k0 + p], off = offsets[k0 + p];
        const int8_t* src = codes + (k0 + p) + (row0 + ir) * lda;
        for (size_t i = 0; i < 16; ++i) out[i] = float(src[i * lda]) * sc + off;
        out += 16;
      }
    } else {
      for (size_t p = 0; p < kc; ++p) {
        const float sc = scales[k0 + p], off = offsets[k0 + p];
        const int8_t* src = codes + (k0 + p) + (row0 + ir) * lda;
        for (size_t i = 0; i < mr; ++i) out[i] = float(src[i * lda]) * sc + off;
        for (size_t i = mr; i < 16; ++i) out[i] = 0.0f;
        out += 16;
      }
    }
  }
}

// Fast AVX2 packer for FP32 op(A) with MR=16 (uses 8x8 AVX2 transpose when ta == true!).
__attribute__((target("avx2"))) void pack_a_f32_mr16_avx2(bool ta, size_t mc, size_t kc, const float* a, size_t lda,
                                                          size_t row0, size_t k0, float* out) {
  for (size_t ir = 0; ir < mc; ir += 16) {
    const size_t mr = std::min<size_t>(16, mc - ir);
    if (!ta) {
      if (mr == 16) {
        for (size_t p = 0; p < kc; ++p) {
          const float* src = a + (row0 + ir) + (k0 + p) * lda;
          _mm256_store_ps(out, _mm256_loadu_ps(src));
          _mm256_store_ps(out + 8, _mm256_loadu_ps(src + 8));
          out += 16;
        }
      } else {
        for (size_t p = 0; p < kc; ++p) {
          const float* src = a + (row0 + ir) + (k0 + p) * lda;
          for (size_t i = 0; i < mr; ++i) out[i] = src[i];
          for (size_t i = mr; i < 16; ++i) out[i] = 0.0f;
          out += 16;
        }
      }
    } else if (mr == 16) {
      size_t p = 0;
      for (; p + 8 <= kc; p += 8) {
        const float* s0 = a + (k0 + p) + (row0 + ir) * lda;
        transpose8x8_ps_avx2(s0, lda, out, 16);
        transpose8x8_ps_avx2(s0 + 8 * lda, lda, out + 8, 16);
        out += 8 * 16;
      }
      for (; p < kc; ++p) {
        const float* src = a + (k0 + p) + (row0 + ir) * lda;
        for (size_t i = 0; i < 16; ++i) out[i] = src[i * lda];
        out += 16;
      }
    } else {
      for (size_t p = 0; p < kc; ++p) {
        const float* src = a + (k0 + p) + (row0 + ir) * lda;
        for (size_t i = 0; i < mr; ++i) out[i] = src[i * lda];
        for (size_t i = mr; i < 16; ++i) out[i] = 0.0f;
        out += 16;
      }
    }
  }
}

// Fast AVX2 packer for FP32 op(B) with NR=6 (SIMD 4x6 transpose when !tb && nr == 6).
__attribute__((target("avx2"))) void pack_b_f32_nr6_avx2(bool tb, size_t kc, size_t nc, const float* b, size_t ldb,
                                                         size_t k0, size_t col0, float* out) {
  for (size_t jr = 0; jr < nc; jr += 6) {
    const size_t nr = std::min<size_t>(6, nc - jr);
    if (!tb && nr == 6) {
      const float* b0 = b + k0 + (col0 + jr + 0) * ldb;
      const float* b1 = b + k0 + (col0 + jr + 1) * ldb;
      const float* b2 = b + k0 + (col0 + jr + 2) * ldb;
      const float* b3 = b + k0 + (col0 + jr + 3) * ldb;
      const float* b4 = b + k0 + (col0 + jr + 4) * ldb;
      const float* b5 = b + k0 + (col0 + jr + 5) * ldb;
      size_t p = 0;
      for (; p + 4 <= kc; p += 4) {
        const __m128 r0 = _mm_loadu_ps(b0 + p);
        const __m128 r1 = _mm_loadu_ps(b1 + p);
        const __m128 r2 = _mm_loadu_ps(b2 + p);
        const __m128 r3 = _mm_loadu_ps(b3 + p);
        const __m128 r4 = _mm_loadu_ps(b4 + p);
        const __m128 r5 = _mm_loadu_ps(b5 + p);
        const __m128 t0 = _mm_unpacklo_ps(r0, r1);  // [b0[0], b1[0], b0[1], b1[1]]
        const __m128 t1 = _mm_unpackhi_ps(r0, r1);  // [b0[2], b1[2], b0[3], b1[3]]
        const __m128 t2 = _mm_unpacklo_ps(r2, r3);  // [b2[0], b3[0], b2[1], b3[1]]
        const __m128 t3 = _mm_unpackhi_ps(r2, r3);  // [b2[2], b3[2], b2[3], b3[3]]
        const __m128 t4 = _mm_unpacklo_ps(r4, r5);  // [b4[0], b5[0], b4[1], b5[1]]
        const __m128 t5 = _mm_unpackhi_ps(r4, r5);  // [b4[2], b5[2], b4[3], b5[3]]
        _mm_storeu_ps(out + 0, _mm_movelh_ps(t0, t2));
        _mm_storel_pi(reinterpret_cast<__m64*>(out + 4), t4);
        _mm_storeu_ps(out + 6, _mm_movehl_ps(t2, t0));
        _mm_storeh_pi(reinterpret_cast<__m64*>(out + 10), t4);
        _mm_storeu_ps(out + 12, _mm_movelh_ps(t1, t3));
        _mm_storel_pi(reinterpret_cast<__m64*>(out + 16), t5);
        _mm_storeu_ps(out + 18, _mm_movehl_ps(t3, t1));
        _mm_storeh_pi(reinterpret_cast<__m64*>(out + 22), t5);
        out += 24;
      }
      for (; p < kc; ++p) {
        out[0] = b0[p]; out[1] = b1[p]; out[2] = b2[p]; out[3] = b3[p]; out[4] = b4[p]; out[5] = b5[p];
        out += 6;
      }
    } else if (!tb) {
      for (size_t p = 0; p < kc; ++p) {
        const float* src = b + (k0 + p) + (col0 + jr) * ldb;
        for (size_t j = 0; j < nr; ++j) out[j] = src[j * ldb];
        for (size_t j = nr; j < 6; ++j) out[j] = 0.0f;
        out += 6;
      }
    } else {
      for (size_t p = 0; p < kc; ++p) {
        const float* src = b + (col0 + jr) + (k0 + p) * ldb;
        for (size_t j = 0; j < nr; ++j) out[j] = src[j];
        for (size_t j = nr; j < 6; ++j) out[j] = 0.0f;
        out += 6;
      }
    }
  }
}

__attribute__((target("avx2,fma"))) void sgemv_trans_range_avx2(size_t begin, size_t end, size_t k, float alpha,
                                                                const float* a, size_t lda, const float* b, float beta,
                                                                float* c) {
  size_t i = begin;
  for (; i + 4 <= end; i += 4) {
    const float* a0 = a + (i + 0) * lda;
    const float* a1 = a + (i + 1) * lda;
    const float* a2 = a + (i + 2) * lda;
    const float* a3 = a + (i + 3) * lda;
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    size_t p = 0;
    for (; p + 8 <= k; p += 8) {
      const __m256 bv = _mm256_loadu_ps(b + p);
      s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + p), bv, s0);
      s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a1 + p), bv, s1);
      s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a2 + p), bv, s2);
      s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a3 + p), bv, s3);
    }
    alignas(32) float t0[8], t1[8], t2[8], t3[8];
    _mm256_store_ps(t0, s0); _mm256_store_ps(t1, s1);
    _mm256_store_ps(t2, s2); _mm256_store_ps(t3, s3);
    float r0 = hsum256_ps_fallback(t0), r1 = hsum256_ps_fallback(t1);
    float r2 = hsum256_ps_fallback(t2), r3 = hsum256_ps_fallback(t3);
    for (; p < k; ++p) {
      const float bv = b[p];
      r0 += a0[p] * bv; r1 += a1[p] * bv; r2 += a2[p] * bv; r3 += a3[p] * bv;
    }
    if (beta == 0.0f) {
      c[i + 0] = alpha * r0; c[i + 1] = alpha * r1; c[i + 2] = alpha * r2; c[i + 3] = alpha * r3;
    } else {
      c[i + 0] = alpha * r0 + beta * c[i + 0]; c[i + 1] = alpha * r1 + beta * c[i + 1];
      c[i + 2] = alpha * r2 + beta * c[i + 2]; c[i + 3] = alpha * r3 + beta * c[i + 3];
    }
  }
  for (; i < end; ++i) {
    const float* ai = a + i * lda;
    __m256 s0 = _mm256_setzero_ps();
    size_t p = 0;
    for (; p + 8 <= k; p += 8) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(ai + p), _mm256_loadu_ps(b + p), s0);
    alignas(32) float t0[8];
    _mm256_store_ps(t0, s0);
    float r = hsum256_ps_fallback(t0);
    for (; p < k; ++p) r += ai[p] * b[p];
    c[i] = beta == 0.0f ? alpha * r : alpha * r + beta * c[i];
  }
}

__attribute__((target("avx2,fma"))) void sgemv_notrans_avx2(size_t m, size_t k, float alpha, const float* a, size_t lda,
                                                            const float* b, size_t incb, float beta, float* c) {
  if (beta == 0.0f) {
    std::memset(c, 0, m * sizeof(float));
  } else if (beta != 1.0f) {
    for (size_t i = 0; i < m; ++i) c[i] *= beta;
  }
  size_t p = 0;
  for (; p + 4 <= k; p += 4) {
    const __m256 b0 = _mm256_set1_ps(alpha * b[(p + 0) * incb]);
    const __m256 b1 = _mm256_set1_ps(alpha * b[(p + 1) * incb]);
    const __m256 b2 = _mm256_set1_ps(alpha * b[(p + 2) * incb]);
    const __m256 b3 = _mm256_set1_ps(alpha * b[(p + 3) * incb]);
    const float* a0 = a + (p + 0) * lda;
    const float* a1 = a + (p + 1) * lda;
    const float* a2 = a + (p + 2) * lda;
    const float* a3 = a + (p + 3) * lda;
    size_t i = 0;
    for (; i + 8 <= m; i += 8) {
      __m256 acc = _mm256_loadu_ps(c + i);
      acc = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + i), b0, acc);
      acc = _mm256_fmadd_ps(_mm256_loadu_ps(a1 + i), b1, acc);
      acc = _mm256_fmadd_ps(_mm256_loadu_ps(a2 + i), b2, acc);
      acc = _mm256_fmadd_ps(_mm256_loadu_ps(a3 + i), b3, acc);
      _mm256_storeu_ps(c + i, acc);
    }
    const float s0 = alpha * b[(p + 0) * incb], s1 = alpha * b[(p + 1) * incb];
    const float s2 = alpha * b[(p + 2) * incb], s3 = alpha * b[(p + 3) * incb];
    for (; i < m; ++i) c[i] += a0[i] * s0 + a1[i] * s1 + a2[i] * s2 + a3[i] * s3;
  }
  for (; p < k; ++p) {
    const float sp = alpha * b[p * incb];
    const __m256 bv = _mm256_set1_ps(sp);
    const float* ap = a + p * lda;
    size_t i = 0;
    for (; i + 8 <= m; i += 8) _mm256_storeu_ps(c + i, _mm256_fmadd_ps(_mm256_loadu_ps(ap + i), bv, _mm256_loadu_ps(c + i)));
    for (; i < m; ++i) c[i] += ap[i] * sp;
  }
}

void sgemv_avx2(bool ta, size_t m, size_t k, float alpha, const float* a, size_t lda, const float* b, size_t incb,
                float beta, float* c) {
  if (ta && incb == 1) {
    if (!in_parallel() && m * k >= 262144 && m >= 32) {
      parallel_for_chunks(m, [&](size_t b0, size_t b1, size_t) {
        sgemv_trans_range_avx2(b0, b1, k, alpha, a, lda, b, beta, c);
      });
    } else {
      sgemv_trans_range_avx2(0, m, k, alpha, a, lda, b, beta, c);
    }
    return;
  }
  if (!ta) {
    sgemv_notrans_avx2(m, k, alpha, a, lda, b, incb, beta, c);
    return;
  }
  std::vector<float> b_contig(k);
  for (size_t p = 0; p < k; ++p) b_contig[p] = b[p * incb];
  sgemv_avx2(true, m, k, alpha, a, lda, b_contig.data(), 1, beta, c);
}

__attribute__((target("avx2,fma"))) void dgemv_trans_range_avx2(size_t begin, size_t end, size_t k, double alpha,
                                                                const double* a, size_t lda, const double* b,
                                                                double beta, double* c) {
  size_t i = begin;
  for (; i + 4 <= end; i += 4) {
    const double* a0 = a + (i + 0) * lda;
    const double* a1 = a + (i + 1) * lda;
    const double* a2 = a + (i + 2) * lda;
    const double* a3 = a + (i + 3) * lda;
    __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
    __m256d s2 = _mm256_setzero_pd(), s3 = _mm256_setzero_pd();
    size_t p = 0;
    for (; p + 4 <= k; p += 4) {
      const __m256d bv = _mm256_loadu_pd(b + p);
      s0 = _mm256_fmadd_pd(_mm256_loadu_pd(a0 + p), bv, s0);
      s1 = _mm256_fmadd_pd(_mm256_loadu_pd(a1 + p), bv, s1);
      s2 = _mm256_fmadd_pd(_mm256_loadu_pd(a2 + p), bv, s2);
      s3 = _mm256_fmadd_pd(_mm256_loadu_pd(a3 + p), bv, s3);
    }
    alignas(32) double t0[4], t1[4], t2[4], t3[4];
    _mm256_store_pd(t0, s0); _mm256_store_pd(t1, s1);
    _mm256_store_pd(t2, s2); _mm256_store_pd(t3, s3);
    double r0 = (t0[0] + t0[2]) + (t0[1] + t0[3]);
    double r1 = (t1[0] + t1[2]) + (t1[1] + t1[3]);
    double r2 = (t2[0] + t2[2]) + (t2[1] + t2[3]);
    double r3 = (t3[0] + t3[2]) + (t3[1] + t3[3]);
    for (; p < k; ++p) {
      const double bv = b[p];
      r0 += a0[p] * bv; r1 += a1[p] * bv; r2 += a2[p] * bv; r3 += a3[p] * bv;
    }
    if (beta == 0.0) {
      c[i + 0] = alpha * r0; c[i + 1] = alpha * r1; c[i + 2] = alpha * r2; c[i + 3] = alpha * r3;
    } else {
      c[i + 0] = alpha * r0 + beta * c[i + 0]; c[i + 1] = alpha * r1 + beta * c[i + 1];
      c[i + 2] = alpha * r2 + beta * c[i + 2]; c[i + 3] = alpha * r3 + beta * c[i + 3];
    }
  }
  for (; i < end; ++i) {
    const double* ai = a + i * lda;
    __m256d s0 = _mm256_setzero_pd();
    size_t p = 0;
    for (; p + 4 <= k; p += 4) s0 = _mm256_fmadd_pd(_mm256_loadu_pd(ai + p), _mm256_loadu_pd(b + p), s0);
    alignas(32) double t0[4];
    _mm256_store_pd(t0, s0);
    double r = (t0[0] + t0[2]) + (t0[1] + t0[3]);
    for (; p < k; ++p) r += ai[p] * b[p];
    c[i] = beta == 0.0 ? alpha * r : alpha * r + beta * c[i];
  }
}

__attribute__((target("avx2,fma"))) void dgemv_notrans_avx2(size_t m, size_t k, double alpha, const double* a,
                                                            size_t lda, const double* b, size_t incb, double beta,
                                                            double* c) {
  if (beta == 0.0) {
    std::memset(c, 0, m * sizeof(double));
  } else if (beta != 1.0) {
    for (size_t i = 0; i < m; ++i) c[i] *= beta;
  }
  size_t p = 0;
  for (; p + 4 <= k; p += 4) {
    const __m256d b0 = _mm256_set1_pd(alpha * b[(p + 0) * incb]);
    const __m256d b1 = _mm256_set1_pd(alpha * b[(p + 1) * incb]);
    const __m256d b2 = _mm256_set1_pd(alpha * b[(p + 2) * incb]);
    const __m256d b3 = _mm256_set1_pd(alpha * b[(p + 3) * incb]);
    const double* a0 = a + (p + 0) * lda;
    const double* a1 = a + (p + 1) * lda;
    const double* a2 = a + (p + 2) * lda;
    const double* a3 = a + (p + 3) * lda;
    size_t i = 0;
    for (; i + 4 <= m; i += 4) {
      __m256d acc = _mm256_loadu_pd(c + i);
      acc = _mm256_fmadd_pd(_mm256_loadu_pd(a0 + i), b0, acc);
      acc = _mm256_fmadd_pd(_mm256_loadu_pd(a1 + i), b1, acc);
      acc = _mm256_fmadd_pd(_mm256_loadu_pd(a2 + i), b2, acc);
      acc = _mm256_fmadd_pd(_mm256_loadu_pd(a3 + i), b3, acc);
      _mm256_storeu_pd(c + i, acc);
    }
    const double s0 = alpha * b[(p + 0) * incb], s1 = alpha * b[(p + 1) * incb];
    const double s2 = alpha * b[(p + 2) * incb], s3 = alpha * b[(p + 3) * incb];
    for (; i < m; ++i) c[i] += a0[i] * s0 + a1[i] * s1 + a2[i] * s2 + a3[i] * s3;
  }
  for (; p < k; ++p) {
    const double sp = alpha * b[p * incb];
    const __m256d bv = _mm256_set1_pd(sp);
    const double* ap = a + p * lda;
    size_t i = 0;
    for (; i + 4 <= m; i += 4) _mm256_storeu_pd(c + i, _mm256_fmadd_pd(_mm256_loadu_pd(ap + i), bv, _mm256_loadu_pd(c + i)));
    for (; i < m; ++i) c[i] += ap[i] * sp;
  }
}

void dgemv_avx2(bool ta, size_t m, size_t k, double alpha, const double* a, size_t lda, const double* b, size_t incb,
                double beta, double* c) {
  if (ta && incb == 1) {
    if (!in_parallel() && m * k >= 131072 && m >= 32) {
      parallel_for_chunks(m, [&](size_t b0, size_t b1, size_t) {
        dgemv_trans_range_avx2(b0, b1, k, alpha, a, lda, b, beta, c);
      });
    } else {
      dgemv_trans_range_avx2(0, m, k, alpha, a, lda, b, beta, c);
    }
    return;
  }
  if (!ta) {
    dgemv_notrans_avx2(m, k, alpha, a, lda, b, incb, beta, c);
    return;
  }
  std::vector<double> b_contig(k);
  for (size_t p = 0; p < k; ++p) b_contig[p] = b[p * incb];
  dgemv_avx2(true, m, k, alpha, a, lda, b_contig.data(), 1, beta, c);
}

// Direct TN AVX2+FMA small-N kernel (2 <= BN <= 6): skips all pack_a/pack_b overhead when packed A would only be
// used once (single NR=6 B micro-panel). Streams BM rows of A against BN rows of B contiguously in K.
template <size_t BM, size_t BN>
__attribute__((target("avx2,fma"))) void sgemm_tn_small_n_range_avx2(size_t begin, size_t end, size_t k, float alpha,
                                                                     const float* a, size_t lda, const float* b,
                                                                     size_t ldb, float beta, float* c, size_t ldc) {
  const float* bp[BN];
  for (size_t j = 0; j < BN; ++j) bp[j] = b + j * ldb;

  size_t i = begin;
  for (; i + BM <= end; i += BM) {
    const float* ap[BM];
    for (size_t r = 0; r < BM; ++r) ap[r] = a + (i + r) * lda;
    __m256 acc[BM][BN];
    for (size_t r = 0; r < BM; ++r)
      for (size_t j = 0; j < BN; ++j) acc[r][j] = _mm256_setzero_ps();

    size_t p = 0;
    for (; p + 8 <= k; p += 8) {
      for (size_t r = 0; r < BM; ++r) {
        const __m256 av = _mm256_loadu_ps(ap[r] + p);
        for (size_t j = 0; j < BN; ++j) acc[r][j] = _mm256_fmadd_ps(av, _mm256_loadu_ps(bp[j] + p), acc[r][j]);
      }
    }
    float res[BM][BN];
    for (size_t r = 0; r < BM; ++r)
      for (size_t j = 0; j < BN; ++j) res[r][j] = hsum256_ps_avx2(acc[r][j]);
    for (; p < k; ++p) {
      for (size_t r = 0; r < BM; ++r) {
        const float av = ap[r][p];
        for (size_t j = 0; j < BN; ++j) res[r][j] += av * bp[j][p];
      }
    }
    for (size_t j = 0; j < BN; ++j) {
      float* col = c + j * ldc + i;
      if (beta == 0.0f) {
        for (size_t r = 0; r < BM; ++r) col[r] = alpha * res[r][j];
      } else if (beta == 1.0f) {
        for (size_t r = 0; r < BM; ++r) col[r] += alpha * res[r][j];
      } else {
        for (size_t r = 0; r < BM; ++r) col[r] = beta * col[r] + alpha * res[r][j];
      }
    }
  }
  for (; i < end; ++i) {
    const float* ai = a + i * lda;
    __m256 acc[BN];
    for (size_t j = 0; j < BN; ++j) acc[j] = _mm256_setzero_ps();
    size_t p = 0;
    for (; p + 8 <= k; p += 8) {
      const __m256 av = _mm256_loadu_ps(ai + p);
      for (size_t j = 0; j < BN; ++j) acc[j] = _mm256_fmadd_ps(av, _mm256_loadu_ps(bp[j] + p), acc[j]);
    }
    float res[BN];
    for (size_t j = 0; j < BN; ++j) res[j] = hsum256_ps_avx2(acc[j]);
    for (; p < k; ++p) {
      const float av = ai[p];
      for (size_t j = 0; j < BN; ++j) res[j] += av * bp[j][p];
    }
    for (size_t j = 0; j < BN; ++j) {
      float& dst = c[i + j * ldc];
      dst = (beta == 0.0f) ? (alpha * res[j]) : (beta * dst + alpha * res[j]);
    }
  }
}

void sgemm_tn_small_n_avx2(size_t m, size_t n, size_t k, float alpha, const float* a, size_t lda, const float* b,
                           size_t ldb, float beta, float* c, size_t ldc) {
  auto run_range = [&](size_t b0, size_t b1) {
    switch (n) {
      case 2: sgemm_tn_small_n_range_avx2<4, 2>(b0, b1, k, alpha, a, lda, b, ldb, beta, c, ldc); break;
      case 3: sgemm_tn_small_n_range_avx2<4, 3>(b0, b1, k, alpha, a, lda, b, ldb, beta, c, ldc); break;
      case 4: sgemm_tn_small_n_range_avx2<3, 4>(b0, b1, k, alpha, a, lda, b, ldb, beta, c, ldc); break;
      case 5: sgemm_tn_small_n_range_avx2<2, 5>(b0, b1, k, alpha, a, lda, b, ldb, beta, c, ldc); break;
      case 6: sgemm_tn_small_n_range_avx2<2, 6>(b0, b1, k, alpha, a, lda, b, ldb, beta, c, ldc); break;
      default: break;
    }
  };
  if (!in_parallel() && uint64_t(m) * n * k >= 262144 && m >= 32) {
    parallel_for_chunks(m, [&](size_t b0, size_t b1, size_t) { run_range(b0, b1); });
  } else {
    run_range(0, m);
  }
}

// Direct SQ8 TN AVX2+FMA small-N kernel (1 <= BN <= 6): decodes int8 -> f32 in registers without packing.
template <size_t BM, size_t BN>
__attribute__((target("avx2,fma"))) void sgemm_sq8_tn_small_n_range_avx2(size_t begin, size_t end, size_t k,
                                                                         const int8_t* codes, size_t lda,
                                                                         const float* scales, const float* offsets,
                                                                         const float* b, size_t ldb, float* c,
                                                                         size_t ldc) {
  const float* bp[BN];
  for (size_t j = 0; j < BN; ++j) bp[j] = b + j * ldb;

  size_t i = begin;
  for (; i + BM <= end; i += BM) {
    const int8_t* ap[BM];
    for (size_t r = 0; r < BM; ++r) ap[r] = codes + (i + r) * lda;
    __m256 acc[BM][BN];
    for (size_t r = 0; r < BM; ++r)
      for (size_t j = 0; j < BN; ++j) acc[r][j] = _mm256_setzero_ps();

    size_t p = 0;
    for (; p + 8 <= k; p += 8) {
      const __m256 sc = _mm256_loadu_ps(scales + p);
      const __m256 off = _mm256_loadu_ps(offsets + p);
      for (size_t r = 0; r < BM; ++r) {
        const __m128i bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(ap[r] + p));
        const __m256 av = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes)), sc, off);
        for (size_t j = 0; j < BN; ++j) acc[r][j] = _mm256_fmadd_ps(av, _mm256_loadu_ps(bp[j] + p), acc[r][j]);
      }
    }
    float res[BM][BN];
    for (size_t r = 0; r < BM; ++r)
      for (size_t j = 0; j < BN; ++j) res[r][j] = hsum256_ps_avx2(acc[r][j]);
    for (; p < k; ++p) {
      const float sc = scales[p], off = offsets[p];
      for (size_t r = 0; r < BM; ++r) {
        const float av = float(ap[r][p]) * sc + off;
        for (size_t j = 0; j < BN; ++j) res[r][j] += av * bp[j][p];
      }
    }
    for (size_t j = 0; j < BN; ++j) {
      float* col = c + j * ldc + i;
      for (size_t r = 0; r < BM; ++r) col[r] = res[r][j];
    }
  }
  for (; i < end; ++i) {
    const int8_t* ai = codes + i * lda;
    __m256 acc[BN];
    for (size_t j = 0; j < BN; ++j) acc[j] = _mm256_setzero_ps();
    size_t p = 0;
    for (; p + 8 <= k; p += 8) {
      const __m256 sc = _mm256_loadu_ps(scales + p);
      const __m256 off = _mm256_loadu_ps(offsets + p);
      const __m128i bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(ai + p));
      const __m256 av = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes)), sc, off);
      for (size_t j = 0; j < BN; ++j) acc[j] = _mm256_fmadd_ps(av, _mm256_loadu_ps(bp[j] + p), acc[j]);
    }
    float res[BN];
    for (size_t j = 0; j < BN; ++j) res[j] = hsum256_ps_avx2(acc[j]);
    for (; p < k; ++p) {
      const float av = float(ai[p]) * scales[p] + offsets[p];
      for (size_t j = 0; j < BN; ++j) res[j] += av * bp[j][p];
    }
    for (size_t j = 0; j < BN; ++j) c[i + j * ldc] = res[j];
  }
}

void sgemm_sq8_tn_small_n_avx2(size_t m, size_t n, size_t k, const int8_t* codes, size_t lda,
                               const float* scales, const float* offsets, const float* b, size_t ldb,
                               float* c, size_t ldc) {
  auto run_range = [&](size_t b0, size_t b1) {
    switch (n) {
      case 1: sgemm_sq8_tn_small_n_range_avx2<4, 1>(b0, b1, k, codes, lda, scales, offsets, b, ldb, c, ldc); break;
      case 2: sgemm_sq8_tn_small_n_range_avx2<4, 2>(b0, b1, k, codes, lda, scales, offsets, b, ldb, c, ldc); break;
      case 3: sgemm_sq8_tn_small_n_range_avx2<4, 3>(b0, b1, k, codes, lda, scales, offsets, b, ldb, c, ldc); break;
      case 4: sgemm_sq8_tn_small_n_range_avx2<3, 4>(b0, b1, k, codes, lda, scales, offsets, b, ldb, c, ldc); break;
      case 5: sgemm_sq8_tn_small_n_range_avx2<2, 5>(b0, b1, k, codes, lda, scales, offsets, b, ldb, c, ldc); break;
      case 6: sgemm_sq8_tn_small_n_range_avx2<2, 6>(b0, b1, k, codes, lda, scales, offsets, b, ldb, c, ldc); break;
      default: break;
    }
  };
  if (!in_parallel() && uint64_t(m) * n * k >= 262144 && m >= 32) {
    parallel_for_chunks(m, [&](size_t b0, size_t b1, size_t) { run_range(b0, b1); });
  } else {
    run_range(0, m);
  }
}

// 2x-unrolled 16 x 6 FP32 AVX2+FMA micro-kernel templated on BetaMode (0: beta==0, 1: beta==1, 2: general beta).
// Keeping BetaMode=0/1 free of `vb = set1(beta)` prevents GCC from hoisting beta into a YMM register across the kc
// loop and spilling accumulators (12 accs + 2 A + 1 B = 15 YMM regs, zero spills).
template <int BetaMode>
__attribute__((target("avx2,fma"))) void sgemm_ukernel_16x6_avx2_mode(size_t kc, float alpha,
                                                                      const float* __restrict ap,
                                                                      const float* __restrict bp, float beta,
                                                                      float* __restrict c, size_t ldc,
                                                                      size_t mr, size_t nr) {
  __m256 c00 = _mm256_setzero_ps(), c10 = _mm256_setzero_ps();
  __m256 c01 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
  __m256 c02 = _mm256_setzero_ps(), c12 = _mm256_setzero_ps();
  __m256 c03 = _mm256_setzero_ps(), c13 = _mm256_setzero_ps();
  __m256 c04 = _mm256_setzero_ps(), c14 = _mm256_setzero_ps();
  __m256 c05 = _mm256_setzero_ps(), c15 = _mm256_setzero_ps();

#define TQ_F32_STEP(AP, BP)                                                 \
  do {                                                                      \
    const __m256 a0 = _mm256_load_ps((AP));                                 \
    const __m256 a1 = _mm256_load_ps((AP) + 8);                             \
    __m256 b = _mm256_broadcast_ss((BP) + 0);                               \
    c00 = _mm256_fmadd_ps(a0, b, c00); c10 = _mm256_fmadd_ps(a1, b, c10);   \
    b = _mm256_broadcast_ss((BP) + 1);                                      \
    c01 = _mm256_fmadd_ps(a0, b, c01); c11 = _mm256_fmadd_ps(a1, b, c11);   \
    b = _mm256_broadcast_ss((BP) + 2);                                      \
    c02 = _mm256_fmadd_ps(a0, b, c02); c12 = _mm256_fmadd_ps(a1, b, c12);   \
    b = _mm256_broadcast_ss((BP) + 3);                                      \
    c03 = _mm256_fmadd_ps(a0, b, c03); c13 = _mm256_fmadd_ps(a1, b, c13);   \
    b = _mm256_broadcast_ss((BP) + 4);                                      \
    c04 = _mm256_fmadd_ps(a0, b, c04); c14 = _mm256_fmadd_ps(a1, b, c14);   \
    b = _mm256_broadcast_ss((BP) + 5);                                      \
    c05 = _mm256_fmadd_ps(a0, b, c05); c15 = _mm256_fmadd_ps(a1, b, c15);   \
  } while (0)

  size_t p = 0;
  for (; p + 4 <= kc; p += 4, ap += 64, bp += 24) {
    _mm_prefetch(reinterpret_cast<const char*>(ap + 128), _MM_HINT_T0);
    TQ_F32_STEP(ap + 0, bp + 0);
    TQ_F32_STEP(ap + 16, bp + 6);
    TQ_F32_STEP(ap + 32, bp + 12);
    TQ_F32_STEP(ap + 48, bp + 18);
  }
  for (; p < kc; ++p, ap += 16, bp += 6) {
    TQ_F32_STEP(ap, bp);
  }
#undef TQ_F32_STEP

  if (alpha != 1.0f) {
    const __m256 va = _mm256_set1_ps(alpha);
    c00 = _mm256_mul_ps(c00, va); c10 = _mm256_mul_ps(c10, va);
    c01 = _mm256_mul_ps(c01, va); c11 = _mm256_mul_ps(c11, va);
    c02 = _mm256_mul_ps(c02, va); c12 = _mm256_mul_ps(c12, va);
    c03 = _mm256_mul_ps(c03, va); c13 = _mm256_mul_ps(c13, va);
    c04 = _mm256_mul_ps(c04, va); c14 = _mm256_mul_ps(c14, va);
    c05 = _mm256_mul_ps(c05, va); c15 = _mm256_mul_ps(c15, va);
  }

  if (mr == 16 && nr == 6) {
#define TQ_STORE_F32_AVX2(J, V0, V1)                                                    \
  do {                                                                                  \
    float* col = c + (J) * ldc;                                                         \
    if constexpr (BetaMode == 0) {                                                      \
      _mm256_storeu_ps(col, (V0));                                                      \
      _mm256_storeu_ps(col + 8, (V1));                                                  \
    } else if constexpr (BetaMode == 1) {                                               \
      _mm256_storeu_ps(col, _mm256_add_ps(_mm256_loadu_ps(col), (V0)));                 \
      _mm256_storeu_ps(col + 8, _mm256_add_ps(_mm256_loadu_ps(col + 8), (V1)));         \
    } else {                                                                            \
      const __m256 vb = _mm256_set1_ps(beta);                                           \
      _mm256_storeu_ps(col, _mm256_fmadd_ps(_mm256_loadu_ps(col), vb, (V0)));           \
      _mm256_storeu_ps(col + 8, _mm256_fmadd_ps(_mm256_loadu_ps(col + 8), vb, (V1)));   \
    }                                                                                   \
  } while (0)
    TQ_STORE_F32_AVX2(0, c00, c10); TQ_STORE_F32_AVX2(1, c01, c11); TQ_STORE_F32_AVX2(2, c02, c12);
    TQ_STORE_F32_AVX2(3, c03, c13); TQ_STORE_F32_AVX2(4, c04, c14); TQ_STORE_F32_AVX2(5, c05, c15);
#undef TQ_STORE_F32_AVX2
    return;
  }

  alignas(32) float tmp[6][16];
  _mm256_store_ps(tmp[0], c00); _mm256_store_ps(tmp[0] + 8, c10);
  _mm256_store_ps(tmp[1], c01); _mm256_store_ps(tmp[1] + 8, c11);
  _mm256_store_ps(tmp[2], c02); _mm256_store_ps(tmp[2] + 8, c12);
  _mm256_store_ps(tmp[3], c03); _mm256_store_ps(tmp[3] + 8, c13);
  _mm256_store_ps(tmp[4], c04); _mm256_store_ps(tmp[4] + 8, c14);
  _mm256_store_ps(tmp[5], c05); _mm256_store_ps(tmp[5] + 8, c15);
  for (size_t j = 0; j < nr; ++j) {
    float* col = c + j * ldc;
    if constexpr (BetaMode == 0) {
      for (size_t i = 0; i < mr; ++i) col[i] = tmp[j][i];
    } else if constexpr (BetaMode == 1) {
      for (size_t i = 0; i < mr; ++i) col[i] += tmp[j][i];
    } else {
      for (size_t i = 0; i < mr; ++i) col[i] = beta * col[i] + tmp[j][i];
    }
  }
}

void sgemm_ukernel_16x6_avx2(size_t kc, float alpha, const float* __restrict ap, const float* __restrict bp,
                             float beta, float* __restrict c, size_t ldc, size_t mr, size_t nr) {
  if (beta == 0.0f) sgemm_ukernel_16x6_avx2_mode<0>(kc, alpha, ap, bp, 0.0f, c, ldc, mr, nr);
  else if (beta == 1.0f) sgemm_ukernel_16x6_avx2_mode<1>(kc, alpha, ap, bp, 1.0f, c, ldc, mr, nr);
  else sgemm_ukernel_16x6_avx2_mode<2>(kc, alpha, ap, bp, beta, c, ldc, mr, nr);
}

// 32 x 6 FP32 AVX-512 micro-kernel (12 ZMM accumulators).
__attribute__((target("avx512f"))) void sgemm_ukernel_32x6_avx512(size_t kc, float alpha, const float* __restrict ap,
                                                                  const float* __restrict bp, float beta,
                                                                  float* __restrict c, size_t ldc, size_t mr, size_t nr) {
  __m512 c00 = _mm512_setzero_ps(), c10 = _mm512_setzero_ps();
  __m512 c01 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps();
  __m512 c02 = _mm512_setzero_ps(), c12 = _mm512_setzero_ps();
  __m512 c03 = _mm512_setzero_ps(), c13 = _mm512_setzero_ps();
  __m512 c04 = _mm512_setzero_ps(), c14 = _mm512_setzero_ps();
  __m512 c05 = _mm512_setzero_ps(), c15 = _mm512_setzero_ps();

  for (size_t p = 0; p < kc; ++p, ap += 32, bp += 6) {
    const __m512 a0 = _mm512_load_ps(ap);
    const __m512 a1 = _mm512_load_ps(ap + 16);
    __m512 b = _mm512_set1_ps(bp[0]); c00 = _mm512_fmadd_ps(a0, b, c00); c10 = _mm512_fmadd_ps(a1, b, c10);
    b = _mm512_set1_ps(bp[1]); c01 = _mm512_fmadd_ps(a0, b, c01); c11 = _mm512_fmadd_ps(a1, b, c11);
    b = _mm512_set1_ps(bp[2]); c02 = _mm512_fmadd_ps(a0, b, c02); c12 = _mm512_fmadd_ps(a1, b, c12);
    b = _mm512_set1_ps(bp[3]); c03 = _mm512_fmadd_ps(a0, b, c03); c13 = _mm512_fmadd_ps(a1, b, c13);
    b = _mm512_set1_ps(bp[4]); c04 = _mm512_fmadd_ps(a0, b, c04); c14 = _mm512_fmadd_ps(a1, b, c14);
    b = _mm512_set1_ps(bp[5]); c05 = _mm512_fmadd_ps(a0, b, c05); c15 = _mm512_fmadd_ps(a1, b, c15);
  }

  if (alpha != 1.0f) {
    const __m512 va = _mm512_set1_ps(alpha);
    c00 = _mm512_mul_ps(c00, va); c10 = _mm512_mul_ps(c10, va);
    c01 = _mm512_mul_ps(c01, va); c11 = _mm512_mul_ps(c11, va);
    c02 = _mm512_mul_ps(c02, va); c12 = _mm512_mul_ps(c12, va);
    c03 = _mm512_mul_ps(c03, va); c13 = _mm512_mul_ps(c13, va);
    c04 = _mm512_mul_ps(c04, va); c14 = _mm512_mul_ps(c14, va);
    c05 = _mm512_mul_ps(c05, va); c15 = _mm512_mul_ps(c15, va);
  }

  if (mr == 32 && nr == 6) {
#define TQ_STORE_F32_AVX512(J, V0, V1)                                                   \
  do {                                                                                   \
    float* col = c + (J) * ldc;                                                          \
    if (beta == 0.0f) {                                                                  \
      _mm512_storeu_ps(col, (V0));                                                       \
      _mm512_storeu_ps(col + 16, (V1));                                                  \
    } else if (beta == 1.0f) {                                                           \
      _mm512_storeu_ps(col, _mm512_add_ps(_mm512_loadu_ps(col), (V0)));                  \
      _mm512_storeu_ps(col + 16, _mm512_add_ps(_mm512_loadu_ps(col + 16), (V1)));        \
    } else {                                                                             \
      const __m512 vb = _mm512_set1_ps(beta);                                            \
      _mm512_storeu_ps(col, _mm512_fmadd_ps(_mm512_loadu_ps(col), vb, (V0)));            \
      _mm512_storeu_ps(col + 16, _mm512_fmadd_ps(_mm512_loadu_ps(col + 16), vb, (V1)));  \
    }                                                                                    \
  } while (0)
    TQ_STORE_F32_AVX512(0, c00, c10); TQ_STORE_F32_AVX512(1, c01, c11); TQ_STORE_F32_AVX512(2, c02, c12);
    TQ_STORE_F32_AVX512(3, c03, c13); TQ_STORE_F32_AVX512(4, c04, c14); TQ_STORE_F32_AVX512(5, c05, c15);
#undef TQ_STORE_F32_AVX512
    return;
  }

  alignas(64) float tmp[6][32];
  _mm512_store_ps(tmp[0], c00); _mm512_store_ps(tmp[0] + 16, c10);
  _mm512_store_ps(tmp[1], c01); _mm512_store_ps(tmp[1] + 16, c11);
  _mm512_store_ps(tmp[2], c02); _mm512_store_ps(tmp[2] + 16, c12);
  _mm512_store_ps(tmp[3], c03); _mm512_store_ps(tmp[3] + 16, c13);
  _mm512_store_ps(tmp[4], c04); _mm512_store_ps(tmp[4] + 16, c14);
  _mm512_store_ps(tmp[5], c05); _mm512_store_ps(tmp[5] + 16, c15);
  for (size_t j = 0; j < nr; ++j) {
    float* col = c + j * ldc;
    if (beta == 0.0f) {
      for (size_t i = 0; i < mr; ++i) col[i] = tmp[j][i];
    } else {
      for (size_t i = 0; i < mr; ++i) col[i] = beta * col[i] + tmp[j][i];
    }
  }
}

// 2x-unrolled 8 x 6 FP64 AVX2+FMA micro-kernel templated on BetaMode (zero YMM spills on GCC/ftlc).
template <int BetaMode>
__attribute__((target("avx2,fma"))) void dgemm_ukernel_8x6_avx2_mode(size_t kc, double alpha,
                                                                     const double* __restrict ap,
                                                                     const double* __restrict bp, double beta,
                                                                     double* __restrict c, size_t ldc,
                                                                     size_t mr, size_t nr) {
  __m256d c00 = _mm256_setzero_pd(), c10 = _mm256_setzero_pd();
  __m256d c01 = _mm256_setzero_pd(), c11 = _mm256_setzero_pd();
  __m256d c02 = _mm256_setzero_pd(), c12 = _mm256_setzero_pd();
  __m256d c03 = _mm256_setzero_pd(), c13 = _mm256_setzero_pd();
  __m256d c04 = _mm256_setzero_pd(), c14 = _mm256_setzero_pd();
  __m256d c05 = _mm256_setzero_pd(), c15 = _mm256_setzero_pd();

#define TQ_F64_STEP(AP, BP)                                                   \
  do {                                                                        \
    const __m256d a0 = _mm256_load_pd((AP));                                  \
    const __m256d a1 = _mm256_load_pd((AP) + 4);                              \
    __m256d b = _mm256_broadcast_sd((BP) + 0);                                \
    c00 = _mm256_fmadd_pd(a0, b, c00); c10 = _mm256_fmadd_pd(a1, b, c10);     \
    b = _mm256_broadcast_sd((BP) + 1);                                        \
    c01 = _mm256_fmadd_pd(a0, b, c01); c11 = _mm256_fmadd_pd(a1, b, c11);     \
    b = _mm256_broadcast_sd((BP) + 2);                                        \
    c02 = _mm256_fmadd_pd(a0, b, c02); c12 = _mm256_fmadd_pd(a1, b, c12);     \
    b = _mm256_broadcast_sd((BP) + 3);                                        \
    c03 = _mm256_fmadd_pd(a0, b, c03); c13 = _mm256_fmadd_pd(a1, b, c13);     \
    b = _mm256_broadcast_sd((BP) + 4);                                        \
    c04 = _mm256_fmadd_pd(a0, b, c04); c14 = _mm256_fmadd_pd(a1, b, c14);     \
    b = _mm256_broadcast_sd((BP) + 5);                                        \
    c05 = _mm256_fmadd_pd(a0, b, c05); c15 = _mm256_fmadd_pd(a1, b, c15);     \
  } while (0)

  size_t p = 0;
  for (; p + 4 <= kc; p += 4, ap += 32, bp += 24) {
    _mm_prefetch(reinterpret_cast<const char*>(ap + 64), _MM_HINT_T0);
    TQ_F64_STEP(ap + 0, bp + 0);
    TQ_F64_STEP(ap + 8, bp + 6);
    TQ_F64_STEP(ap + 16, bp + 12);
    TQ_F64_STEP(ap + 24, bp + 18);
  }
  for (; p < kc; ++p, ap += 8, bp += 6) {
    TQ_F64_STEP(ap, bp);
  }
#undef TQ_F64_STEP

  if (alpha != 1.0) {
    const __m256d va = _mm256_set1_pd(alpha);
    c00 = _mm256_mul_pd(c00, va); c10 = _mm256_mul_pd(c10, va);
    c01 = _mm256_mul_pd(c01, va); c11 = _mm256_mul_pd(c11, va);
    c02 = _mm256_mul_pd(c02, va); c12 = _mm256_mul_pd(c12, va);
    c03 = _mm256_mul_pd(c03, va); c13 = _mm256_mul_pd(c13, va);
    c04 = _mm256_mul_pd(c04, va); c14 = _mm256_mul_pd(c14, va);
    c05 = _mm256_mul_pd(c05, va); c15 = _mm256_mul_pd(c15, va);
  }

  if (mr == 8 && nr == 6) {
#define TQ_STORE_F64_AVX2(J, V0, V1)                                                    \
  do {                                                                                  \
    double* col = c + (J) * ldc;                                                        \
    if constexpr (BetaMode == 0) {                                                      \
      _mm256_storeu_pd(col, (V0));                                                      \
      _mm256_storeu_pd(col + 4, (V1));                                                  \
    } else if constexpr (BetaMode == 1) {                                               \
      _mm256_storeu_pd(col, _mm256_add_pd(_mm256_loadu_pd(col), (V0)));                 \
      _mm256_storeu_pd(col + 4, _mm256_add_pd(_mm256_loadu_pd(col + 4), (V1)));         \
    } else {                                                                            \
      const __m256d vb = _mm256_set1_pd(beta);                                          \
      _mm256_storeu_pd(col, _mm256_fmadd_pd(_mm256_loadu_pd(col), vb, (V0)));           \
      _mm256_storeu_pd(col + 4, _mm256_fmadd_pd(_mm256_loadu_pd(col + 4), vb, (V1)));   \
    }                                                                                   \
  } while (0)
    TQ_STORE_F64_AVX2(0, c00, c10); TQ_STORE_F64_AVX2(1, c01, c11); TQ_STORE_F64_AVX2(2, c02, c12);
    TQ_STORE_F64_AVX2(3, c03, c13); TQ_STORE_F64_AVX2(4, c04, c14); TQ_STORE_F64_AVX2(5, c05, c15);
#undef TQ_STORE_F64_AVX2
    return;
  }

  alignas(32) double tmp[6][8];
  _mm256_store_pd(tmp[0], c00); _mm256_store_pd(tmp[0] + 4, c10);
  _mm256_store_pd(tmp[1], c01); _mm256_store_pd(tmp[1] + 4, c11);
  _mm256_store_pd(tmp[2], c02); _mm256_store_pd(tmp[2] + 4, c12);
  _mm256_store_pd(tmp[3], c03); _mm256_store_pd(tmp[3] + 4, c13);
  _mm256_store_pd(tmp[4], c04); _mm256_store_pd(tmp[4] + 4, c14);
  _mm256_store_pd(tmp[5], c05); _mm256_store_pd(tmp[5] + 4, c15);
  for (size_t j = 0; j < nr; ++j) {
    double* col = c + j * ldc;
    if constexpr (BetaMode == 0) {
      for (size_t i = 0; i < mr; ++i) col[i] = tmp[j][i];
    } else if constexpr (BetaMode == 1) {
      for (size_t i = 0; i < mr; ++i) col[i] += tmp[j][i];
    } else {
      for (size_t i = 0; i < mr; ++i) col[i] = beta * col[i] + tmp[j][i];
    }
  }
}

void dgemm_ukernel_8x6_avx2(size_t kc, double alpha, const double* __restrict ap, const double* __restrict bp,
                            double beta, double* __restrict c, size_t ldc, size_t mr, size_t nr) {
  if (beta == 0.0) dgemm_ukernel_8x6_avx2_mode<0>(kc, alpha, ap, bp, 0.0, c, ldc, mr, nr);
  else if (beta == 1.0) dgemm_ukernel_8x6_avx2_mode<1>(kc, alpha, ap, bp, 1.0, c, ldc, mr, nr);
  else dgemm_ukernel_8x6_avx2_mode<2>(kc, alpha, ap, bp, beta, c, ldc, mr, nr);
}

// 16 x 6 FP64 AVX-512 micro-kernel (12 ZMM accumulators).
__attribute__((target("avx512f"))) void dgemm_ukernel_16x6_avx512(size_t kc, double alpha, const double* __restrict ap,
                                                                  const double* __restrict bp, double beta,
                                                                  double* __restrict c, size_t ldc, size_t mr, size_t nr) {
  __m512d c00 = _mm512_setzero_pd(), c10 = _mm512_setzero_pd();
  __m512d c01 = _mm512_setzero_pd(), c11 = _mm512_setzero_pd();
  __m512d c02 = _mm512_setzero_pd(), c12 = _mm512_setzero_pd();
  __m512d c03 = _mm512_setzero_pd(), c13 = _mm512_setzero_pd();
  __m512d c04 = _mm512_setzero_pd(), c14 = _mm512_setzero_pd();
  __m512d c05 = _mm512_setzero_pd(), c15 = _mm512_setzero_pd();

  for (size_t p = 0; p < kc; ++p, ap += 16, bp += 6) {
    const __m512d a0 = _mm512_load_pd(ap);
    const __m512d a1 = _mm512_load_pd(ap + 8);
    __m512d b = _mm512_set1_pd(bp[0]); c00 = _mm512_fmadd_pd(a0, b, c00); c10 = _mm512_fmadd_pd(a1, b, c10);
    b = _mm512_set1_pd(bp[1]); c01 = _mm512_fmadd_pd(a0, b, c01); c11 = _mm512_fmadd_pd(a1, b, c11);
    b = _mm512_set1_pd(bp[2]); c02 = _mm512_fmadd_pd(a0, b, c02); c12 = _mm512_fmadd_pd(a1, b, c12);
    b = _mm512_set1_pd(bp[3]); c03 = _mm512_fmadd_pd(a0, b, c03); c13 = _mm512_fmadd_pd(a1, b, c13);
    b = _mm512_set1_pd(bp[4]); c04 = _mm512_fmadd_pd(a0, b, c04); c14 = _mm512_fmadd_pd(a1, b, c14);
    b = _mm512_set1_pd(bp[5]); c05 = _mm512_fmadd_pd(a0, b, c05); c15 = _mm512_fmadd_pd(a1, b, c15);
  }

  if (alpha != 1.0) {
    const __m512d va = _mm512_set1_pd(alpha);
    c00 = _mm512_mul_pd(c00, va); c10 = _mm512_mul_pd(c10, va);
    c01 = _mm512_mul_pd(c01, va); c11 = _mm512_mul_pd(c11, va);
    c02 = _mm512_mul_pd(c02, va); c12 = _mm512_mul_pd(c12, va);
    c03 = _mm512_mul_pd(c03, va); c13 = _mm512_mul_pd(c13, va);
    c04 = _mm512_mul_pd(c04, va); c14 = _mm512_mul_pd(c14, va);
    c05 = _mm512_mul_pd(c05, va); c15 = _mm512_mul_pd(c15, va);
  }

  if (mr == 16 && nr == 6) {
#define TQ_STORE_F64_AVX512(J, V0, V1)                                                   \
  do {                                                                                   \
    double* col = c + (J) * ldc;                                                         \
    if (beta == 0.0) {                                                                   \
      _mm512_storeu_pd(col, (V0));                                                       \
      _mm512_storeu_pd(col + 8, (V1));                                                   \
    } else if (beta == 1.0) {                                                            \
      _mm512_storeu_pd(col, _mm512_add_pd(_mm512_loadu_pd(col), (V0)));                  \
      _mm512_storeu_pd(col + 8, _mm512_add_pd(_mm512_loadu_pd(col + 8), (V1)));          \
    } else {                                                                             \
      const __m512d vb = _mm512_set1_pd(beta);                                           \
      _mm512_storeu_pd(col, _mm512_fmadd_pd(_mm512_loadu_pd(col), vb, (V0)));            \
      _mm512_storeu_pd(col + 8, _mm512_fmadd_pd(_mm512_loadu_pd(col + 8), vb, (V1)));    \
    }                                                                                    \
  } while (0)
    TQ_STORE_F64_AVX512(0, c00, c10); TQ_STORE_F64_AVX512(1, c01, c11); TQ_STORE_F64_AVX512(2, c02, c12);
    TQ_STORE_F64_AVX512(3, c03, c13); TQ_STORE_F64_AVX512(4, c04, c14); TQ_STORE_F64_AVX512(5, c05, c15);
#undef TQ_STORE_F64_AVX512
    return;
  }

  alignas(64) double tmp[6][16];
  _mm512_store_pd(tmp[0], c00); _mm512_store_pd(tmp[0] + 8, c10);
  _mm512_store_pd(tmp[1], c01); _mm512_store_pd(tmp[1] + 8, c11);
  _mm512_store_pd(tmp[2], c02); _mm512_store_pd(tmp[2] + 8, c12);
  _mm512_store_pd(tmp[3], c03); _mm512_store_pd(tmp[3] + 8, c13);
  _mm512_store_pd(tmp[4], c04); _mm512_store_pd(tmp[4] + 8, c14);
  _mm512_store_pd(tmp[5], c05); _mm512_store_pd(tmp[5] + 8, c15);
  for (size_t j = 0; j < nr; ++j) {
    double* col = c + j * ldc;
    if (beta == 0.0) {
      for (size_t i = 0; i < mr; ++i) col[i] = tmp[j][i];
    } else {
      for (size_t i = 0; i < mr; ++i) col[i] = beta * col[i] + tmp[j][i];
    }
  }
}
#endif

#ifdef TQ_LINALG_NEON
void sgemm_ukernel_8x4_neon(size_t kc, float alpha, const float* ap, const float* bp, float beta, float* c, size_t ldc,
                            size_t mr, size_t nr) {
  float32x4_t c00 = vdupq_n_f32(0), c10 = vdupq_n_f32(0);
  float32x4_t c01 = vdupq_n_f32(0), c11 = vdupq_n_f32(0);
  float32x4_t c02 = vdupq_n_f32(0), c12 = vdupq_n_f32(0);
  float32x4_t c03 = vdupq_n_f32(0), c13 = vdupq_n_f32(0);
  for (size_t p = 0; p < kc; ++p, ap += 8, bp += 4) {
    const float32x4_t a0 = vld1q_f32(ap), a1 = vld1q_f32(ap + 4);
    c00 = vfmaq_n_f32(c00, a0, bp[0]); c10 = vfmaq_n_f32(c10, a1, bp[0]);
    c01 = vfmaq_n_f32(c01, a0, bp[1]); c11 = vfmaq_n_f32(c11, a1, bp[1]);
    c02 = vfmaq_n_f32(c02, a0, bp[2]); c12 = vfmaq_n_f32(c12, a1, bp[2]);
    c03 = vfmaq_n_f32(c03, a0, bp[3]); c13 = vfmaq_n_f32(c13, a1, bp[3]);
  }
  alignas(16) float tmp[4][8];
  vst1q_f32(tmp[0], vmulq_n_f32(c00, alpha)); vst1q_f32(tmp[0] + 4, vmulq_n_f32(c10, alpha));
  vst1q_f32(tmp[1], vmulq_n_f32(c01, alpha)); vst1q_f32(tmp[1] + 4, vmulq_n_f32(c11, alpha));
  vst1q_f32(tmp[2], vmulq_n_f32(c02, alpha)); vst1q_f32(tmp[2] + 4, vmulq_n_f32(c12, alpha));
  vst1q_f32(tmp[3], vmulq_n_f32(c03, alpha)); vst1q_f32(tmp[3] + 4, vmulq_n_f32(c13, alpha));
  for (size_t j = 0; j < nr; ++j) {
    float* col = c + j * ldc;
    if (beta == 0.0f) {
      for (size_t i = 0; i < mr; ++i) col[i] = tmp[j][i];
    } else {
      for (size_t i = 0; i < mr; ++i) col[i] = beta * col[i] + tmp[j][i];
    }
  }
}

void dgemm_ukernel_4x4_neon(size_t kc, double alpha, const double* ap, const double* bp, double beta, double* c,
                            size_t ldc, size_t mr, size_t nr) {
  float64x2_t c00 = vdupq_n_f64(0), c10 = vdupq_n_f64(0);
  float64x2_t c01 = vdupq_n_f64(0), c11 = vdupq_n_f64(0);
  float64x2_t c02 = vdupq_n_f64(0), c12 = vdupq_n_f64(0);
  float64x2_t c03 = vdupq_n_f64(0), c13 = vdupq_n_f64(0);
  for (size_t p = 0; p < kc; ++p, ap += 4, bp += 4) {
    const float64x2_t a0 = vld1q_f64(ap), a1 = vld1q_f64(ap + 2);
    c00 = vfmaq_n_f64(c00, a0, bp[0]); c10 = vfmaq_n_f64(c10, a1, bp[0]);
    c01 = vfmaq_n_f64(c01, a0, bp[1]); c11 = vfmaq_n_f64(c11, a1, bp[1]);
    c02 = vfmaq_n_f64(c02, a0, bp[2]); c12 = vfmaq_n_f64(c12, a1, bp[2]);
    c03 = vfmaq_n_f64(c03, a0, bp[3]); c13 = vfmaq_n_f64(c13, a1, bp[3]);
  }
  alignas(16) double tmp[4][4];
  vst1q_f64(tmp[0], vmulq_n_f64(c00, alpha)); vst1q_f64(tmp[0] + 2, vmulq_n_f64(c10, alpha));
  vst1q_f64(tmp[1], vmulq_n_f64(c01, alpha)); vst1q_f64(tmp[1] + 2, vmulq_n_f64(c11, alpha));
  vst1q_f64(tmp[2], vmulq_n_f64(c02, alpha)); vst1q_f64(tmp[2] + 2, vmulq_n_f64(c12, alpha));
  vst1q_f64(tmp[3], vmulq_n_f64(c03, alpha)); vst1q_f64(tmp[3] + 2, vmulq_n_f64(c13, alpha));
  for (size_t j = 0; j < nr; ++j) {
    double* col = c + j * ldc;
    if (beta == 0.0) {
      for (size_t i = 0; i < mr; ++i) col[i] = tmp[j][i];
    } else {
      for (size_t i = 0; i < mr; ++i) col[i] = beta * col[i] + tmp[j][i];
    }
  }
}
#endif

template <class Real, size_t MR, size_t NR>
void gemm_ukernel_scalar(size_t kc, Real alpha, const Real* ap, const Real* bp, Real beta, Real* c, size_t ldc,
                         size_t mr, size_t nr) {
  Real acc[NR][MR]{};
  for (size_t p = 0; p < kc; ++p, ap += MR, bp += NR) {
    for (size_t j = 0; j < NR; ++j) {
      const Real bj = bp[j];
      for (size_t i = 0; i < MR; ++i) acc[j][i] += ap[i] * bj;
    }
  }
  for (size_t j = 0; j < nr; ++j) {
    Real* col = c + j * ldc;
    if (beta == Real(0)) {
      for (size_t i = 0; i < mr; ++i) col[i] = alpha * acc[j][i];
    } else {
      for (size_t i = 0; i < mr; ++i) col[i] = beta * col[i] + alpha * acc[j][i];
    }
  }
}

template <class Real, size_t MR>
void pack_a_generic(bool ta, size_t mc, size_t kc, const Real* a, size_t lda, size_t row0, size_t k0, Real* out) {
  for (size_t ir = 0; ir < mc; ir += MR) {
    const size_t mr = std::min(MR, mc - ir);
    if (!ta) {
      for (size_t p = 0; p < kc; ++p) {
        const Real* src = a + (row0 + ir) + (k0 + p) * lda;
        for (size_t i = 0; i < mr; ++i) out[i] = src[i];
        for (size_t i = mr; i < MR; ++i) out[i] = Real(0);
        out += MR;
      }
    } else {
      for (size_t p = 0; p < kc; ++p) {
        const Real* src = a + (k0 + p) + (row0 + ir) * lda;
        for (size_t i = 0; i < mr; ++i) out[i] = src[i * lda];
        for (size_t i = mr; i < MR; ++i) out[i] = Real(0);
        out += MR;
      }
    }
  }
}

template <class Real, size_t NR>
void pack_b_generic(bool tb, size_t kc, size_t nc, const Real* b, size_t ldb, size_t k0, size_t col0, Real* out) {
  for (size_t jr = 0; jr < nc; jr += NR) {
    const size_t nr = std::min(NR, nc - jr);
    if (!tb) {
      for (size_t p = 0; p < kc; ++p) {
        const Real* src = b + (k0 + p) + (col0 + jr) * ldb;
        for (size_t j = 0; j < nr; ++j) out[j] = src[j * ldb];
        for (size_t j = nr; j < NR; ++j) out[j] = Real(0);
        out += NR;
      }
    } else {
      for (size_t p = 0; p < kc; ++p) {
        const Real* src = b + (col0 + jr) + (k0 + p) * ldb;
        for (size_t j = 0; j < nr; ++j) out[j] = src[j];
        for (size_t j = nr; j < NR; ++j) out[j] = Real(0);
        out += NR;
      }
    }
  }
}

template <class Real, size_t MR, size_t NR, size_t MC, size_t KC, size_t NC, class PackA, class PackB, class UKernel>
void gemm_blocked_range(bool ta, bool tb, size_t m0, size_t m_len, size_t n0, size_t n_len, size_t k, Real alpha,
                        const Real* a, size_t lda, const Real* b, size_t ldb, Real beta, Real* c, size_t ldc,
                        PackA pack_a_fn, PackB pack_b_fn, UKernel ukernel) {
  thread_local AlignedScratch<Real> pack_a_scratch;
  thread_local AlignedScratch<Real> pack_b_scratch;

  for (size_t jc = 0; jc < n_len; jc += NC) {
    const size_t nc = std::min(NC, n_len - jc);
    const size_t b_panels = (nc + NR - 1) / NR;
    for (size_t pc = 0; pc < k; pc += KC) {
      const size_t kc = std::min(KC, k - pc);
      const Real cur_beta = (pc == 0) ? beta : Real(1);
      Real* bp_base = pack_b_scratch.ensure(b_panels * NR * kc);
      pack_b_fn(tb, kc, nc, b, ldb, pc, n0 + jc, bp_base);

      for (size_t ic = 0; ic < m_len; ic += MC) {
        const size_t mc = std::min(MC, m_len - ic);
        const size_t a_panels = (mc + MR - 1) / MR;
        Real* ap_base = pack_a_scratch.ensure(a_panels * MR * kc);
        pack_a_fn(ta, mc, kc, a, lda, m0 + ic, pc, ap_base);

        for (size_t jr = 0, jb = 0; jr < nc; jr += NR, ++jb) {
          const size_t nr = std::min(NR, nc - jr);
          const Real* bp = bp_base + jb * NR * kc;
          for (size_t ir = 0, ib = 0; ir < mc; ir += MR, ++ib) {
            const size_t mr = std::min(MR, mc - ir);
            const Real* ap = ap_base + ib * MR * kc;
            ukernel(kc, alpha, ap, bp, cur_beta, c + (m0 + ic + ir) + (n0 + jc + jr) * ldc, ldc, mr, nr);
          }
        }
      }
    }
  }
}

template <class Real, size_t MR, size_t NR, size_t MC, size_t KC, size_t NC, class PackA, class PackB, class UKernel>
void gemm_driver(bool ta, bool tb, size_t m, size_t n, size_t k, Real alpha, const Real* a, size_t lda,
                 const Real* b, size_t ldb, Real beta, Real* c, size_t ldc, PackA pack_a_fn, PackB pack_b_fn,
                 UKernel ukernel) {
  if (m == 0 || n == 0) return;
  if (k == 0 || alpha == Real(0)) {
    for (size_t j = 0; j < n; ++j) {
      Real* col = c + j * ldc;
      if (beta == Real(0)) {
        for (size_t i = 0; i < m; ++i) col[i] = Real(0);
      } else if (beta != Real(1)) {
        for (size_t i = 0; i < m; ++i) col[i] *= beta;
      }
    }
    return;
  }

  constexpr uint64_t parallel_flops_threshold = 262144;
  const uint64_t work = uint64_t(m) * uint64_t(n) * uint64_t(k);
  const size_t threads = in_parallel() ? 1 : max_threads();
  if (threads > 1 && work >= parallel_flops_threshold) {
    const size_t n_tiles = (n + NR - 1) / NR;
    const size_t m_tiles = (m + MR - 1) / MR;
    if (n_tiles >= threads) {
      parallel_for_chunks(n_tiles, [&](size_t t0, size_t t1, size_t) {
        const size_t col0 = t0 * NR;
        const size_t col1 = std::min(n, t1 * NR);
        if (col0 < col1)
          gemm_blocked_range<Real, MR, NR, MC, KC, NC>(ta, tb, 0, m, col0, col1 - col0, k, alpha, a, lda, b, ldb,
                                                       beta, c, ldc, pack_a_fn, pack_b_fn, ukernel);
      });
      return;
    }
    if (m_tiles >= 2) {
      parallel_for_chunks(m_tiles, [&](size_t t0, size_t t1, size_t) {
        const size_t row0 = t0 * MR;
        const size_t row1 = std::min(m, t1 * MR);
        if (row0 < row1)
          gemm_blocked_range<Real, MR, NR, MC, KC, NC>(ta, tb, row0, row1 - row0, 0, n, k, alpha, a, lda, b, ldb,
                                                       beta, c, ldc, pack_a_fn, pack_b_fn, ukernel);
      });
      return;
    }
  }
  gemm_blocked_range<Real, MR, NR, MC, KC, NC>(ta, tb, 0, m, 0, n, k, alpha, a, lda, b, ldb, beta, c, ldc,
                                               pack_a_fn, pack_b_fn, ukernel);
}

template <class Real, class GemmFn>
void syrk_driver(bool lower, bool trans, size_t n, size_t k, Real alpha, const Real* a, size_t lda, Real beta,
                 Real* c, size_t ldc, GemmFn gemm_fn) {
  if (n == 0) return;
  if (k == 0 || alpha == Real(0)) {
    for (size_t j = 0; j < n; ++j) {
      const size_t i0 = lower ? j : 0;
      const size_t i1 = lower ? n : j + 1;
      for (size_t i = i0; i < i1; ++i) c[i + j * ldc] = (beta == Real(0)) ? Real(0) : beta * c[i + j * ldc];
    }
    return;
  }

  constexpr size_t tile = 128;
  const size_t tiles = (n + tile - 1) / tile;
  struct Task { size_t tr, tc; };
  std::vector<Task> tasks;
  tasks.reserve((tiles * (tiles + 1)) / 2);
  for (size_t tc = 0; tc < tiles; ++tc) {
    for (size_t tr = lower ? tc : 0; tr < (lower ? tiles : tc + 1); ++tr) {
      tasks.push_back({tr, tc});
    }
  }

  const char ta_c = trans ? 'T' : 'N';
  const char tb_c = trans ? 'N' : 'T';
  const int ki = int(k);
  const int ldai = int(lda);
  const int ldci = int(ldc);

  auto run_task = [&](size_t idx) {
    const size_t tr = tasks[idx].tr, tc = tasks[idx].tc;
    const size_t r0 = tr * tile, c0 = tc * tile;
    const size_t mr = std::min(tile, n - r0);
    const size_t nr = std::min(tile, n - c0);
    const int mri = int(mr), nri = int(nr);
    const Real* a_row = trans ? (a + r0 * lda) : (a + r0);
    const Real* a_col = trans ? (a + c0 * lda) : (a + c0);
    if (tr != tc) {
      gemm_fn(&ta_c, &tb_c, &mri, &nri, &ki, &alpha, a_row, &ldai, a_col, &ldai, &beta, c + r0 + c0 * ldc, &ldci);
    } else {
      Real diag[tile * tile];
      const Real zero = Real(0);
      gemm_fn(&ta_c, &tb_c, &mri, &nri, &ki, &alpha, a_row, &ldai, a_col, &ldai, &zero, diag, &mri);
      for (size_t j = 0; j < nr; ++j) {
        const size_t i0 = lower ? j : 0;
        const size_t i1 = lower ? mr : j + 1;
        Real* dst = c + (r0) + (c0 + j) * ldc;
        if (beta == Real(0)) {
          for (size_t i = i0; i < i1; ++i) dst[i] = diag[i + j * mr];
        } else {
          for (size_t i = i0; i < i1; ++i) dst[i] = beta * dst[i] + diag[i + j * mr];
        }
      }
    }
  };

  if (!in_parallel() && tasks.size() > 1 && uint64_t(n) * n * k >= 262144) {
    parallel_for_dynamic(tasks.size(), 1, run_task);
  } else {
    for (size_t idx = 0; idx < tasks.size(); ++idx) run_task(idx);
  }
}

}  // namespace

void native_sgemm(const char* transa, const char* transb, const int* m, const int* n, const int* k,
                  const float* alpha, const float* a, const int* lda, const float* b, const int* ldb,
                  const float* beta, float* c, const int* ldc) {
  const size_t M = size_t(*m), N = size_t(*n), K = size_t(*k);
  const bool ta = is_trans(*transa), tb = is_trans(*transb);
#ifdef TQ_LINALG_X86
  if (N == 1 && M > 0 && K > 0 && *alpha != 0.0f && has_avx2_fma()) {
    sgemv_avx2(ta, M, K, *alpha, a, size_t(*lda), b, tb ? size_t(*ldb) : 1, *beta, c);
    return;
  }
  if (ta && !tb && N >= 2 && N <= 6 && M > 0 && K > 0 && *alpha != 0.0f && has_avx2_fma()) {
    sgemm_tn_small_n_avx2(M, N, K, *alpha, a, size_t(*lda), b, size_t(*ldb), *beta, c, size_t(*ldc));
    return;
  }
  if (has_avx512f()) {
    gemm_driver<float, 32, 6, 128, 256, 512>(ta, tb, M, N, K, *alpha, a, size_t(*lda), b, size_t(*ldb), *beta, c,
                                             size_t(*ldc), pack_a_generic<float, 32>, pack_b_f32_nr6_avx2,
                                             sgemm_ukernel_32x6_avx512);
    return;
  }
  if (has_avx2_fma()) {
    gemm_driver<float, 16, 6, 128, 256, 512>(ta, tb, M, N, K, *alpha, a, size_t(*lda), b, size_t(*ldb), *beta, c,
                                             size_t(*ldc), pack_a_f32_mr16_avx2, pack_b_f32_nr6_avx2,
                                             sgemm_ukernel_16x6_avx2);
    return;
  }
#elif defined(TQ_LINALG_NEON)
  gemm_driver<float, 8, 4, 128, 256, 512>(ta, tb, M, N, K, *alpha, a, size_t(*lda), b, size_t(*ldb), *beta, c,
                                          size_t(*ldc), pack_a_generic<float, 8>, pack_b_generic<float, 4>,
                                          sgemm_ukernel_8x4_neon);
  return;
#endif
  gemm_driver<float, 8, 4, 128, 256, 512>(ta, tb, M, N, K, *alpha, a, size_t(*lda), b, size_t(*ldb), *beta, c,
                                          size_t(*ldc), pack_a_generic<float, 8>, pack_b_generic<float, 4>,
                                          gemm_ukernel_scalar<float, 8, 4>);
}

void native_dgemm(const char* transa, const char* transb, const int* m, const int* n, const int* k,
                  const double* alpha, const double* a, const int* lda, const double* b, const int* ldb,
                  const double* beta, double* c, const int* ldc) {
  const size_t M = size_t(*m), N = size_t(*n), K = size_t(*k);
  const bool ta = is_trans(*transa), tb = is_trans(*transb);
#ifdef TQ_LINALG_X86
  if (N == 1 && M > 0 && K > 0 && *alpha != 0.0 && has_avx2_fma()) {
    dgemv_avx2(ta, M, K, *alpha, a, size_t(*lda), b, tb ? size_t(*ldb) : 1, *beta, c);
    return;
  }
  if (has_avx512f()) {
    gemm_driver<double, 16, 6, 96, 192, 256>(ta, tb, M, N, K, *alpha, a, size_t(*lda), b, size_t(*ldb), *beta, c,
                                             size_t(*ldc), pack_a_generic<double, 16>, pack_b_f64_nr6_avx2,
                                             dgemm_ukernel_16x6_avx512);
    return;
  }
  if (has_avx2_fma()) {
    gemm_driver<double, 8, 6, 96, 192, 256>(ta, tb, M, N, K, *alpha, a, size_t(*lda), b, size_t(*ldb), *beta, c,
                                            size_t(*ldc), pack_a_f64_mr8_avx2, pack_b_f64_nr6_avx2,
                                            dgemm_ukernel_8x6_avx2);
    return;
  }
#elif defined(TQ_LINALG_NEON)
  gemm_driver<double, 4, 4, 96, 192, 256>(ta, tb, M, N, K, *alpha, a, size_t(*lda), b, size_t(*ldb), *beta, c,
                                          size_t(*ldc), pack_a_generic<double, 4>, pack_b_generic<double, 4>,
                                          dgemm_ukernel_4x4_neon);
  return;
#endif
  gemm_driver<double, 4, 4, 96, 192, 256>(ta, tb, M, N, K, *alpha, a, size_t(*lda), b, size_t(*ldb), *beta, c,
                                          size_t(*ldc), pack_a_generic<double, 4>, pack_b_generic<double, 4>,
                                          gemm_ukernel_scalar<double, 4, 4>);
}

void native_ssyrk(const char* uplo, const char* trans, const int* n, const int* k,
                  const float* alpha, const float* a, const int* lda,
                  const float* beta, float* c, const int* ldc) {
  syrk_driver<float>(is_lower(*uplo), is_trans(*trans), size_t(*n), size_t(*k), *alpha, a, size_t(*lda), *beta, c,
                     size_t(*ldc), native_sgemm);
}

void native_dsyrk(const char* uplo, const char* trans, const int* n, const int* k,
                  const double* alpha, const double* a, const int* lda,
                  const double* beta, double* c, const int* ldc) {
  syrk_driver<double>(is_lower(*uplo), is_trans(*trans), size_t(*n), size_t(*k), *alpha, a, size_t(*lda), *beta, c,
                      size_t(*ldc), native_dgemm);
}

// Fused TN GEMM + bias subtraction + argmax in L2-resident (MC x NC) tiles (zero full m x n dots allocation).
void native_sgemm_tn_argmax(size_t m, size_t n, size_t k, const float* a, size_t lda,
                            const float* b, size_t ldb, const float* bias, uint32_t* best_ids) {
  if (m == 0 || n == 0) return;
  constexpr size_t tile_m = 128;
  constexpr size_t tile_n = 128;
  const size_t n_blocks = (n + tile_n - 1) / tile_n;

  auto run_block = [&](size_t j0, size_t nc) {
    thread_local AlignedScratch<float> c_scratch;
    float* c_buf = c_scratch.ensure(tile_m * tile_n);
    std::vector<float> best_scores(nc, -std::numeric_limits<float>::infinity());
    for (size_t j = 0; j < nc; ++j) best_ids[j0 + j] = 0;

    const char ta = 'T', tb = 'N';
    const float one = 1.0f, zero = 0.0f;
    const int nci = int(nc), ki = int(k), ldai = int(lda), ldbi = int(ldb);
    for (size_t i0 = 0; i0 < m; i0 += tile_m) {
      const size_t mc = std::min(tile_m, m - i0);
      const int mci = int(mc);
      native_sgemm(&ta, &tb, &mci, &nci, &ki, &one, a + i0 * lda, &ldai, b + j0 * ldb, &ldbi, &zero, c_buf, &mci);
      const float* bias_tile = bias + i0;
      for (size_t j = 0; j < nc; ++j) {
        const float* col = c_buf + j * mc;
        float best = best_scores[j];
        uint32_t best_id = best_ids[j0 + j];
        for (size_t i = 0; i < mc; ++i) {
          const float val = col[i] - bias_tile[i];
          if (val > best) {
            best = val;
            best_id = uint32_t(i0 + i);
          }
        }
        best_scores[j] = best;
        best_ids[j0 + j] = best_id;
      }
    }
  };

  if (!in_parallel() && n_blocks > 1 && uint64_t(m) * n * k >= 262144) {
    parallel_for_dynamic(n_blocks, 1, [&](size_t blk) {
      const size_t j0 = blk * tile_n;
      run_block(j0, std::min(tile_n, n - j0));
    });
  } else {
    for (size_t blk = 0; blk < n_blocks; ++blk) {
      const size_t j0 = blk * tile_n;
      run_block(j0, std::min(tile_n, n - j0));
    }
  }
}

// Column-major out (m x n) = A_sq8 * B^T with on-the-fly int8 -> float32 decode inside pack_a (zero FP32 tile buffer).
void native_sgemm_sq8_tn(size_t m, size_t n, size_t k, const int8_t* codes, size_t lda,
                         const float* scales, const float* offsets, const float* b, size_t ldb,
                         float* out, size_t ldc) {
  if (m == 0 || n == 0) return;
  if (k == 0) {
    for (size_t j = 0; j < n; ++j) std::memset(out + j * ldc, 0, m * sizeof(float));
    return;
  }
#ifdef TQ_LINALG_X86
  if (n <= 6 && has_avx2_fma()) {
    sgemm_sq8_tn_small_n_avx2(m, n, k, codes, lda, scales, offsets, b, ldb, out, ldc);
    return;
  }
  if (has_avx2_fma()) {
    constexpr size_t MR = 16, NR = 6, MC = 128, KC = 256, NC = 512;
    auto run_range = [&](size_t m0, size_t m_len, size_t n0, size_t n_len) {
      thread_local AlignedScratch<float> pack_a_scratch;
      thread_local AlignedScratch<float> pack_b_scratch;
      for (size_t jc = 0; jc < n_len; jc += NC) {
        const size_t nc = std::min(NC, n_len - jc);
        const size_t b_panels = (nc + NR - 1) / NR;
        for (size_t pc = 0; pc < k; pc += KC) {
          const size_t kc = std::min(KC, k - pc);
          const float cur_beta = (pc == 0) ? 0.0f : 1.0f;
          float* bp_base = pack_b_scratch.ensure(b_panels * NR * kc);
          pack_b_f32_nr6_avx2(false, kc, nc, b, ldb, pc, n0 + jc, bp_base);
          for (size_t ic = 0; ic < m_len; ic += MC) {
            const size_t mc = std::min(MC, m_len - ic);
            const size_t a_panels = (mc + MR - 1) / MR;
            float* ap_base = pack_a_scratch.ensure(a_panels * MR * kc);
            pack_a_sq8_f32_mr16_avx2(mc, kc, codes, lda, scales, offsets, m0 + ic, pc, ap_base);
            for (size_t jr = 0, jb = 0; jr < nc; jr += NR, ++jb) {
              const size_t nr = std::min(NR, nc - jr);
              const float* bp = bp_base + jb * NR * kc;
              for (size_t ir = 0, ib = 0; ir < mc; ir += MR, ++ib) {
                const size_t mr = std::min(MR, mc - ir);
                const float* ap = ap_base + ib * MR * kc;
                if (cur_beta == 0.0f) {
                  sgemm_ukernel_16x6_avx2_mode<0>(kc, 1.0f, ap, bp, 0.0f,
                                                  out + (m0 + ic + ir) + (n0 + jc + jr) * ldc, ldc, mr, nr);
                } else {
                  sgemm_ukernel_16x6_avx2_mode<1>(kc, 1.0f, ap, bp, 1.0f,
                                                  out + (m0 + ic + ir) + (n0 + jc + jr) * ldc, ldc, mr, nr);
                }
              }
            }
          }
        }
      }
    };
    const uint64_t work = uint64_t(m) * uint64_t(n) * uint64_t(k);
    const size_t threads = in_parallel() ? 1 : max_threads();
    if (threads > 1 && work >= 262144) {
      const size_t n_tiles = (n + NR - 1) / NR;
      if (n_tiles >= threads) {
        parallel_for_chunks(n_tiles, [&](size_t t0, size_t t1, size_t) {
          const size_t col0 = t0 * NR, col1 = std::min(n, t1 * NR);
          if (col0 < col1) run_range(0, m, col0, col1 - col0);
        });
        return;
      }
    }
    run_range(0, m, 0, n);
    return;
  }
#endif
  // Portable fallback: decode in small row tiles and delegate to native_sgemm.
  constexpr size_t fallback_tile = 128;
  std::vector<float> decoded(std::min(m, fallback_tile) * k);
  const char ta = 'T', tb = 'N';
  const float one = 1.0f, zero = 0.0f;
  const int ni = int(n), ki = int(k), ldbi = int(ldb), ldci = int(ldc);
  for (size_t i0 = 0; i0 < m; i0 += fallback_tile) {
    const size_t mc = std::min(fallback_tile, m - i0);
    for (size_t i = 0; i < mc; ++i) {
      const int8_t* src = codes + (i0 + i) * lda;
      float* dst = decoded.data() + i * k;
      for (size_t p = 0; p < k; ++p) dst[p] = float(src[p]) * scales[p] + offsets[p];
    }
    const int mci = int(mc);
    native_sgemm(&ta, &tb, &mci, &ni, &ki, &one, decoded.data(), &ki, b, &ldbi, &zero, out + i0, &ldci);
  }
}

}  // namespace tq::tieredq_detail
