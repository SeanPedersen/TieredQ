// IVFHyperHullIndex scoring kernels: a portable scalar set and an AVX2 + FMA + F16C set with identical integer results
// (float distances differ only by summation order), picked at run time. Code layouts: ivf_hyperhull_state.h.
// Row kernels read rows at base + (index ? index[i] : i) * stride and prefetch ahead, since candidates are scattered.
#pragma once
#include "ivf_hyperhull_state.h"
#include "tieredq_layout.h"
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define TQ_HYPERHULL_X86 1
#endif

namespace tq::hyperhull {
struct Kernels {
  // out[i] = sum_d msb_d * w_d over the 128-dim MSB plane of row i.
  void (*plane_rows)(const int8_t* weights, const uint8_t* base, size_t stride, const uint32_t* index, size_t count,
                     int32_t* out);
  // out[i] = sum_d lsb_d * w_d (dims 0..127) + sum_d code_d * w_d (dims 128..): the suffix of row i.
  void (*suffix_rows)(const int8_t* weights, size_t blocks, const uint8_t* base, size_t stride, const uint32_t* index,
                      size_t count, int32_t* out);
  // Contiguous rows: dots[i] = MSB-plane dot of row i, scores[i] = terms[2i] + add + scale * dots[i] - resid_weight *
  // terms[2i + 1] (the sketch MSB pass, fused).
  void (*plane_scores)(const int8_t* weights, const uint8_t* rows, size_t count, const float* terms, float add,
                       float scale, float resid_weight, int32_t* dots, float* scores);
  float (*l2_sq8)(const float* centered, const float* step, const uint8_t* codes, size_t dims);  // centered = q - lo
  int32_t (*dot_u8_i16)(const int16_t* weights, const uint8_t* codes, size_t dims);
  float (*l2_sq8_pair)(const float* step, const uint8_t* a, const uint8_t* b, size_t dims);
  int32_t (*nibble_dot)(const int8_t* weights, size_t blocks, const uint8_t* codes);
  float (*l2_nibble_pair)(const float* step, size_t blocks, const uint8_t* a, const uint8_t* b);
  float (*l2_fp16)(const float* query, const uint16_t* row, size_t dims);
  float (*l2_f32)(const float* query, const float* row, size_t dims);
};

namespace kernel_detail {
constexpr size_t rows_ahead = 16;
inline const uint8_t* row_at(const uint8_t* base, size_t stride, const uint32_t* index, size_t i) {
  return base + (index ? size_t(index[i]) : i) * stride;
}
inline void prefetch_bytes(const void* start, size_t bytes) {
  const auto* row = static_cast<const uint8_t*>(start);
  for (size_t offset = 0; offset < bytes; offset += 64) __builtin_prefetch(row + offset);
}
inline void prefetch_row(const uint8_t* base, size_t stride, const uint32_t* index, size_t i, size_t count,
                         size_t bytes) {
  if (i < count) prefetch_bytes(row_at(base, stride, index, i), bytes);
}

inline int32_t plane_dot_scalar(const int8_t* w, const uint8_t* row) {
  int32_t sum = 0;
  for (size_t j = 0; j < plane_bytes; ++j)
    for (size_t part = 0; part < 4; ++part) sum += int32_t((row[j] >> (2 * part)) & 3) * w[part * plane_bytes + j];
  return sum;
}
inline int32_t nibble_dot_scalar(const int8_t* w, size_t blocks, const uint8_t* codes) {
  int32_t sum = 0;
  for (size_t b = 0; b < blocks; ++b)
    for (size_t j = 0; j < block_dims / 2; ++j) {
      const uint8_t byte = codes[b * block_dims / 2 + j];
      sum += int32_t(byte & 15) * w[b * block_dims + j] + int32_t(byte >> 4) * w[b * block_dims + block_dims / 2 + j];
    }
  return sum;
}
inline void plane_rows_scalar(const int8_t* w, const uint8_t* base, size_t stride, const uint32_t* index, size_t count,
                              int32_t* out) {
  for (size_t i = 0; i < count; ++i) {
    prefetch_row(base, stride, index, i + rows_ahead, count, plane_bytes);
    out[i] = plane_dot_scalar(w, row_at(base, stride, index, i));
  }
}
inline void suffix_rows_scalar(const int8_t* w, size_t blocks, const uint8_t* base, size_t stride,
                               const uint32_t* index, size_t count, int32_t* out) {
  for (size_t i = 0; i < count; ++i) {
    prefetch_row(base, stride, index, i + rows_ahead, count, stride);
    const uint8_t* row = row_at(base, stride, index, i);
    out[i] = plane_dot_scalar(w, row) + nibble_dot_scalar(w + plane_dims, blocks, row + plane_bytes);
  }
}
inline void plane_scores_scalar(const int8_t* w, const uint8_t* rows, size_t count, const float* terms, float add,
                                float scale, float resid_weight, int32_t* dots, float* scores) {
  plane_rows_scalar(w, rows, plane_bytes, nullptr, count, dots);
  for (size_t i = 0; i < count; ++i)
    scores[i] = terms[2 * i] + add + scale * float(dots[i]) - resid_weight * terms[2 * i + 1];
}
inline float l2_sq8_scalar(const float* centered, const float* step, const uint8_t* codes, size_t dims) {
  float sum = 0;
  for (size_t i = 0; i < dims; ++i) {
    const float d = step[i] * float(codes[i]) - centered[i];
    sum += d * d;
  }
  return sum;
}
inline int32_t dot_u8_i16_scalar(const int16_t* weights, const uint8_t* codes, size_t dims) {
  int32_t sum = 0;
  for (size_t i = 0; i < dims; ++i) sum += int32_t(weights[i]) * int32_t(codes[i]);
  return sum;
}
inline float l2_sq8_pair_scalar(const float* step, const uint8_t* a, const uint8_t* b, size_t dims) {
  float sum = 0;
  for (size_t i = 0; i < dims; ++i) {
    const float d = step[i] * (float(a[i]) - float(b[i]));
    sum += d * d;
  }
  return sum;
}
inline float l2_nibble_pair_scalar(const float* step, size_t blocks, const uint8_t* a, const uint8_t* b) {
  float sum = 0;
  for (size_t blk = 0; blk < blocks; ++blk) {
    const uint8_t* pa = a + blk * (block_dims / 2);
    const uint8_t* pb = b + blk * (block_dims / 2);
    const float* s = step + blk * block_dims;
    for (size_t j = 0; j < block_dims / 2; ++j) {
      const float d0 = s[j] * (float(pa[j] & 15) - float(pb[j] & 15));
      const float d1 = s[block_dims / 2 + j] * (float(pa[j] >> 4) - float(pb[j] >> 4));
      sum += d0 * d0 + d1 * d1;
    }
  }
  return sum;
}
inline float l2_fp16_scalar(const float* query, const uint16_t* row, size_t dims) {
  float sum = 0;
  for (size_t i = 0; i < dims; ++i) {
    const float d = query[i] - tieredq_detail::half_decode(row[i]);
    sum += d * d;
  }
  return sum;
}
inline float l2_f32_scalar(const float* query, const float* row, size_t dims) {
  float sum = 0;
  for (size_t i = 0; i < dims; ++i) sum += (query[i] - row[i]) * (query[i] - row[i]);
  return sum;
}

#ifdef TQ_HYPERHULL_X86
#define TQ_HYPERHULL_AVX2 __attribute__((target("avx2,fma,f16c")))
TQ_HYPERHULL_AVX2 inline int32_t hsum_i32(__m256i v) {
  __m128i x = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
  x = _mm_hadd_epi32(x, x);
  return _mm_cvtsi128_si32(_mm_hadd_epi32(x, x));
}
TQ_HYPERHULL_AVX2 inline float hsum_f32(__m256 v) {
  __m128 x = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  x = _mm_hadd_ps(x, x);
  return _mm_cvtss_f32(_mm_hadd_ps(x, x));
}
// Sums of four rows' int32 lanes, as [a, b, c, d].
TQ_HYPERHULL_AVX2 inline __m128i hsum4_i32(__m256i a, __m256i b, __m256i c, __m256i d) {
  const __m256i sums = _mm256_hadd_epi32(_mm256_hadd_epi32(a, b), _mm256_hadd_epi32(c, d));
  return _mm_add_epi32(_mm256_castsi256_si128(sums), _mm256_extracti128_si256(sums, 1));
}
// Pairwise int16 products of one 32 B 2-bit plane row (|sum| <= 4 * 2 * 3 * 127 fits int16), widened to int32 lanes.
TQ_HYPERHULL_AVX2 inline __m256i plane_lanes(const uint8_t* row, __m256i w0, __m256i w1, __m256i w2, __m256i w3) {
  const __m256i mask = _mm256_set1_epi8(3);
  const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row));
  __m256i pairs = _mm256_maddubs_epi16(_mm256_and_si256(x, mask), w0);
  pairs = _mm256_add_epi16(pairs, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(x, 2), mask), w1));
  pairs = _mm256_add_epi16(pairs, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(x, 4), mask), w2));
  pairs = _mm256_add_epi16(pairs, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(x, 6), mask), w3));
  return _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
}
TQ_HYPERHULL_AVX2 inline __m256i nibble_lanes(const int8_t* w, size_t blocks, const uint8_t* codes) {
  const __m256i mask = _mm256_set1_epi8(15), ones = _mm256_set1_epi16(1);
  __m256i acc = _mm256_setzero_si256();
  for (size_t b = 0; b < blocks; ++b) {
    const __m256i packed = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes + b * block_dims / 2));
    const __m256i lo = _mm256_and_si256(packed, mask), hi = _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask);
    const __m256i w_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + b * block_dims));
    const __m256i w_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + b * block_dims + block_dims / 2));
    // |pair sum| <= 2 * 15 * 127 per maddubs: both fit int16
    const __m256i pairs = _mm256_add_epi16(_mm256_maddubs_epi16(lo, w_lo), _mm256_maddubs_epi16(hi, w_hi));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(pairs, ones));
  }
  return acc;
}
// LSB plane plus the 4-bit tail of one suffix row, as int32 lanes.
TQ_HYPERHULL_AVX2 inline __m256i suffix_lanes(const uint8_t* row, __m256i w0, __m256i w1, __m256i w2, __m256i w3,
                                              const int8_t* tail, size_t blocks) {
  return _mm256_add_epi32(plane_lanes(row, w0, w1, w2, w3), nibble_lanes(tail, blocks, row + plane_bytes));
}
TQ_HYPERHULL_AVX2 inline void plane_rows_avx2(const int8_t* w, const uint8_t* base, size_t stride,
                                              const uint32_t* index, size_t count, int32_t* out) {
  const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w));
  const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 32));
  const __m256i w2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 64));
  const __m256i w3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 96));
  size_t i = 0;
  for (; i + 4 <= count; i += 4) {
    for (size_t r = 0; r < 4; ++r) prefetch_row(base, stride, index, i + rows_ahead + r, count, plane_bytes);
    const __m256i a = plane_lanes(row_at(base, stride, index, i), w0, w1, w2, w3);
    const __m256i b = plane_lanes(row_at(base, stride, index, i + 1), w0, w1, w2, w3);
    const __m256i c = plane_lanes(row_at(base, stride, index, i + 2), w0, w1, w2, w3);
    const __m256i d = plane_lanes(row_at(base, stride, index, i + 3), w0, w1, w2, w3);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i), hsum4_i32(a, b, c, d));
  }
  for (; i < count; ++i) out[i] = hsum_i32(plane_lanes(row_at(base, stride, index, i), w0, w1, w2, w3));
}
TQ_HYPERHULL_AVX2 inline void suffix_rows_avx2(const int8_t* w, size_t blocks, const uint8_t* base, size_t stride,
                                               const uint32_t* index, size_t count, int32_t* out) {
  const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w));
  const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 32));
  const __m256i w2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 64));
  const __m256i w3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 96));
  const int8_t* tail = w + plane_dims;
  size_t i = 0;
  for (; i + 4 <= count; i += 4) {
    for (size_t r = 0; r < 4; ++r) prefetch_row(base, stride, index, i + rows_ahead + r, count, stride);
    const __m256i a = suffix_lanes(row_at(base, stride, index, i), w0, w1, w2, w3, tail, blocks);
    const __m256i b = suffix_lanes(row_at(base, stride, index, i + 1), w0, w1, w2, w3, tail, blocks);
    const __m256i c = suffix_lanes(row_at(base, stride, index, i + 2), w0, w1, w2, w3, tail, blocks);
    const __m256i d = suffix_lanes(row_at(base, stride, index, i + 3), w0, w1, w2, w3, tail, blocks);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i), hsum4_i32(a, b, c, d));
  }
  for (; i < count; ++i) out[i] = hsum_i32(suffix_lanes(row_at(base, stride, index, i), w0, w1, w2, w3, tail, blocks));
}
TQ_HYPERHULL_AVX2 inline void plane_scores_avx2(const int8_t* w, const uint8_t* rows, size_t count,
                                                const float* terms, float add, float scale, float resid_weight,
                                                int32_t* dots, float* scores) {
  const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w));
  const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 32));
  const __m256i w2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 64));
  const __m256i w3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 96));
  const __m128 v_add = _mm_set1_ps(add), v_scale = _mm_set1_ps(scale), v_resid = _mm_set1_ps(resid_weight);
  size_t i = 0;
  for (; i + 4 <= count; i += 4) {
    const uint8_t* row = rows + i * plane_bytes;
    prefetch_bytes(row + rows_ahead * plane_bytes, 4 * plane_bytes);
    const __m128i dot = hsum4_i32(plane_lanes(row, w0, w1, w2, w3), plane_lanes(row + plane_bytes, w0, w1, w2, w3),
                                  plane_lanes(row + 2 * plane_bytes, w0, w1, w2, w3),
                                  plane_lanes(row + 3 * plane_bytes, w0, w1, w2, w3));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dots + i), dot);
    const __m128 lo = _mm_loadu_ps(terms + 2 * i), hi = _mm_loadu_ps(terms + 2 * i + 4);
    const __m128 bias = _mm_shuffle_ps(lo, hi, _MM_SHUFFLE(2, 0, 2, 0));
    const __m128 resid = _mm_shuffle_ps(lo, hi, _MM_SHUFFLE(3, 1, 3, 1));
    const __m128 score = _mm_fnmadd_ps(v_resid, resid, _mm_fmadd_ps(v_scale, _mm_cvtepi32_ps(dot), _mm_add_ps(bias, v_add)));
    _mm_storeu_ps(scores + i, score);
  }
  for (; i < count; ++i) {
    dots[i] = hsum_i32(plane_lanes(rows + i * plane_bytes, w0, w1, w2, w3));
    scores[i] = terms[2 * i] + add + scale * float(dots[i]) - resid_weight * terms[2 * i + 1];
  }
}
TQ_HYPERHULL_AVX2 inline float l2_sq8_avx2(const float* centered, const float* step, const uint8_t* codes,
                                           size_t dims) {
  __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
  size_t i = 0;
  for (; i + 16 <= dims; i += 16) {
    const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes + i));
    const __m256 c0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes));
    const __m256 c1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(bytes, 8)));
    const __m256 d0 = _mm256_fmsub_ps(_mm256_loadu_ps(step + i), c0, _mm256_loadu_ps(centered + i));
    const __m256 d1 = _mm256_fmsub_ps(_mm256_loadu_ps(step + i + 8), c1, _mm256_loadu_ps(centered + i + 8));
    acc0 = _mm256_fmadd_ps(d0, d0, acc0);
    acc1 = _mm256_fmadd_ps(d1, d1, acc1);
  }
  float sum = hsum_f32(_mm256_add_ps(acc0, acc1));
  for (; i < dims; ++i) {
    const float d = step[i] * float(codes[i]) - centered[i];
    sum += d * d;
  }
  return sum;
}
TQ_HYPERHULL_AVX2 inline int32_t dot_u8_i16_avx2(const int16_t* weights, const uint8_t* codes, size_t dims) {
  __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
  size_t i = 0;
  for (; i + 32 <= dims; i += 32) {
    const __m256i c0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(codes + i)));
    const __m256i c1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(codes + i + 16)));
    acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(c0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(weights + i))));
    acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(c1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(weights + i + 16))));
  }
  if (i + 16 <= dims) {
    const __m256i c0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(codes + i)));
    acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(c0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(weights + i))));
    i += 16;
  }
  int32_t sum = hsum_i32(_mm256_add_epi32(acc0, acc1));
  for (; i < dims; ++i) sum += int32_t(weights[i]) * int32_t(codes[i]);
  return sum;
}
TQ_HYPERHULL_AVX2 inline float l2_sq8_pair_avx2(const float* step, const uint8_t* a, const uint8_t* b, size_t dims) {
  __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
  size_t i = 0;
  for (; i + 16 <= dims; i += 16) {
    const __m256i va = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)));
    const __m256i vb = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)));
    const __m256i diff = _mm256_sub_epi16(va, vb);
    const __m256 d0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(diff))),
                                    _mm256_loadu_ps(step + i));
    const __m256 d1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(diff, 1))),
                                    _mm256_loadu_ps(step + i + 8));
    acc0 = _mm256_fmadd_ps(d0, d0, acc0);
    acc1 = _mm256_fmadd_ps(d1, d1, acc1);
  }
  float sum = hsum_f32(_mm256_add_ps(acc0, acc1));
  for (; i < dims; ++i) {
    const float d = step[i] * (float(a[i]) - float(b[i]));
    sum += d * d;
  }
  return sum;
}
TQ_HYPERHULL_AVX2 inline int32_t nibble_dot_avx2(const int8_t* weights, size_t blocks, const uint8_t* codes) {
  return hsum_i32(nibble_lanes(weights, blocks, codes));
}
TQ_HYPERHULL_AVX2 inline void accum_i8_sq32(__m256i diff8, const float* st, __m256& acc0, __m256& acc1) {
  const __m128i lo16 = _mm256_castsi256_si128(diff8);
  const __m128i hi16 = _mm256_extracti128_si256(diff8, 1);
  const __m256 f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo16)), _mm256_loadu_ps(st));
  const __m256 f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo16, 8))),
                                  _mm256_loadu_ps(st + 8));
  const __m256 f2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi16)), _mm256_loadu_ps(st + 16));
  const __m256 f3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi16, 8))),
                                  _mm256_loadu_ps(st + 24));
  acc0 = _mm256_fmadd_ps(f0, f0, acc0);
  acc1 = _mm256_fmadd_ps(f1, f1, acc1);
  acc0 = _mm256_fmadd_ps(f2, f2, acc0);
  acc1 = _mm256_fmadd_ps(f3, f3, acc1);
}
TQ_HYPERHULL_AVX2 inline float l2_nibble_pair_avx2(const float* step, size_t blocks, const uint8_t* a,
                                                   const uint8_t* b) {
  const __m256i mask = _mm256_set1_epi8(15);
  __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
  for (size_t blk = 0; blk < blocks; ++blk) {
    const __m256i pa = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + blk * (block_dims / 2)));
    const __m256i pb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + blk * (block_dims / 2)));
    const __m256i d_lo = _mm256_sub_epi8(_mm256_and_si256(pa, mask), _mm256_and_si256(pb, mask));
    const __m256i d_hi = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(pa, 4), mask),
                                         _mm256_and_si256(_mm256_srli_epi16(pb, 4), mask));
    const float* s = step + blk * block_dims;
    accum_i8_sq32(d_lo, s, acc0, acc1);
    accum_i8_sq32(d_hi, s + block_dims / 2, acc0, acc1);
  }
  return hsum_f32(_mm256_add_ps(acc0, acc1));
}
TQ_HYPERHULL_AVX2 inline float l2_fp16_avx2(const float* query, const uint16_t* row, size_t dims) {
  __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
  size_t i = 0;
  for (; i + 16 <= dims; i += 16) {
    const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(query + i),
                                    _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row + i))));
    const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(query + i + 8),
                                    _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row + i + 8))));
    acc0 = _mm256_fmadd_ps(d0, d0, acc0);
    acc1 = _mm256_fmadd_ps(d1, d1, acc1);
  }
  float sum = hsum_f32(_mm256_add_ps(acc0, acc1));
  for (; i < dims; ++i) {
    const float d = query[i] - tieredq_detail::half_decode(row[i]);
    sum += d * d;
  }
  return sum;
}
TQ_HYPERHULL_AVX2 inline float l2_f32_avx2(const float* query, const float* row, size_t dims) {
  __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
  size_t i = 0;
  for (; i + 16 <= dims; i += 16) {
    const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(query + i), _mm256_loadu_ps(row + i));
    const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(query + i + 8), _mm256_loadu_ps(row + i + 8));
    acc0 = _mm256_fmadd_ps(d0, d0, acc0);
    acc1 = _mm256_fmadd_ps(d1, d1, acc1);
  }
  float sum = hsum_f32(_mm256_add_ps(acc0, acc1));
  for (; i < dims; ++i) sum += (query[i] - row[i]) * (query[i] - row[i]);
  return sum;
}
inline bool avx2_available() {
  static const bool available = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
                                __builtin_cpu_supports("f16c");
  return available;
}
#endif
}  // namespace kernel_detail

inline const Kernels& kernels(TieredQKernel choice) {
  using namespace kernel_detail;
  static const Kernels scalar{plane_rows_scalar, suffix_rows_scalar, plane_scores_scalar, l2_sq8_scalar,
                              dot_u8_i16_scalar, l2_sq8_pair_scalar, nibble_dot_scalar, l2_nibble_pair_scalar,
                              l2_fp16_scalar, l2_f32_scalar};
#ifdef TQ_HYPERHULL_X86
  static const Kernels avx2{plane_rows_avx2, suffix_rows_avx2, plane_scores_avx2, l2_sq8_avx2, dot_u8_i16_avx2,
                            l2_sq8_pair_avx2, nibble_dot_avx2, l2_nibble_pair_avx2, l2_fp16_avx2, l2_f32_avx2};
  if (choice == TieredQKernel::avx2) {
    if (!avx2_available()) throw std::invalid_argument("IVFHyperHullIndex: this CPU lacks AVX2, FMA or F16C");
    return avx2;
  }
  if (choice == TieredQKernel::automatic) return avx2_available() ? avx2 : scalar;
#else
  if (choice == TieredQKernel::automatic) return scalar;
#endif
  if (choice == TieredQKernel::scalar) return scalar;
  throw std::invalid_argument("IVFHyperHullIndex: kernel must be automatic, scalar or avx2");
}
}  // namespace tq::hyperhull
