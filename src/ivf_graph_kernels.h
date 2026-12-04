// IVFGraphIndex scoring kernels: scalar, AVX2, AVX-512 and NEON implementations selected at run time.
// Integer results agree exactly; float distances differ by summation order. Code layouts: ivf_graph_state.h.
// Row kernels read rows at base + (index ? index[i] : i) * stride and prefetch ahead, since candidates are scattered.
#pragma once
#include "ivf_graph_state.h"
#include "tieredq_layout.h"
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define TQ_IVF_GRAPH_X86 1
#endif
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace tq::ivf_graph {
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
  float (*tq_score)(const TqPlan& plan, const uint8_t* doc, const TieredQQuery& query);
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
inline float tq_score_scalar(const TqPlan& plan, const uint8_t* doc, const TieredQQuery& q) {
  const float* weights = q.weights.data();
  const float* levels = plan.levels.data();
  float dot = 0.0f;
  for (const auto& t : plan.tiers) {
    const float* book = levels + t.table_offset;
    const float* w = weights + t.rank_start;
    const uint32_t bits = t.bits;
    const uint32_t mask = (1u << bits) - 1;
    uint32_t bit = t.bit_offset;
    for (uint32_t j = 0; j < t.dimensions; ++j) {
      uint32_t word;
      std::memcpy(&word, doc + (bit >> 3), sizeof(word));
      dot += w[j] * book[(word >> (bit & 7)) & mask];
      bit += bits;
    }
  }
  const size_t cb = plan.code_bytes;
  const uint8_t cid = doc[cb];
  const float factor = tieredq_detail::half_decode(uint16_t(doc[cb + 1]) | (uint16_t(doc[cb + 2]) << 8));
  const float corr = tieredq_detail::half_decode(uint16_t(doc[cb + 3]) | (uint16_t(doc[cb + 4]) << 8));
  return q.centroid_scores[cid] + q.correction_weights[cid] * corr + factor * dot;
}

#ifdef TQ_IVF_GRAPH_X86
#define TQ_IVF_GRAPH_AVX2 __attribute__((target("avx2,fma,f16c")))
TQ_IVF_GRAPH_AVX2 inline int32_t hsum_i32(__m256i v) {
  __m128i x = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
  x = _mm_hadd_epi32(x, x);
  return _mm_cvtsi128_si32(_mm_hadd_epi32(x, x));
}
TQ_IVF_GRAPH_AVX2 inline float hsum_f32(__m256 v) {
  __m128 x = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  x = _mm_hadd_ps(x, x);
  return _mm_cvtss_f32(_mm_hadd_ps(x, x));
}
// Sums of four rows' int32 lanes, as [a, b, c, d].
TQ_IVF_GRAPH_AVX2 inline __m128i hsum4_i32(__m256i a, __m256i b, __m256i c, __m256i d) {
  const __m256i sums = _mm256_hadd_epi32(_mm256_hadd_epi32(a, b), _mm256_hadd_epi32(c, d));
  return _mm_add_epi32(_mm256_castsi256_si128(sums), _mm256_extracti128_si256(sums, 1));
}
// Pairwise int16 products of one 32 B 2-bit plane row (|sum| <= 4 * 2 * 3 * 127 fits int16), widened to int32 lanes.
TQ_IVF_GRAPH_AVX2 inline __m256i plane_lanes(const uint8_t* row, __m256i w0, __m256i w1, __m256i w2, __m256i w3) {
  const __m256i mask = _mm256_set1_epi8(3);
  const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row));
  __m256i pairs = _mm256_maddubs_epi16(_mm256_and_si256(x, mask), w0);
  pairs = _mm256_add_epi16(pairs, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(x, 2), mask), w1));
  pairs = _mm256_add_epi16(pairs, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(x, 4), mask), w2));
  pairs = _mm256_add_epi16(pairs, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(x, 6), mask), w3));
  return _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
}
TQ_IVF_GRAPH_AVX2 inline __m256i nibble_lanes(const int8_t* w, size_t blocks, const uint8_t* codes) {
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
TQ_IVF_GRAPH_AVX2 inline __m256i suffix_lanes(const uint8_t* row, __m256i w0, __m256i w1, __m256i w2, __m256i w3,
                                              const int8_t* tail, size_t blocks) {
  return _mm256_add_epi32(plane_lanes(row, w0, w1, w2, w3), nibble_lanes(tail, blocks, row + plane_bytes));
}
TQ_IVF_GRAPH_AVX2 inline void plane_rows_avx2(const int8_t* w, const uint8_t* base, size_t stride,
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
TQ_IVF_GRAPH_AVX2 inline void suffix_rows_avx2(const int8_t* w, size_t blocks, const uint8_t* base, size_t stride,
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
TQ_IVF_GRAPH_AVX2 inline void plane_scores_avx2(const int8_t* w, const uint8_t* rows, size_t count,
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
TQ_IVF_GRAPH_AVX2 inline float l2_sq8_avx2(const float* centered, const float* step, const uint8_t* codes,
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
TQ_IVF_GRAPH_AVX2 inline int32_t dot_u8_i16_avx2(const int16_t* weights, const uint8_t* codes, size_t dims) {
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
TQ_IVF_GRAPH_AVX2 inline float l2_sq8_pair_avx2(const float* step, const uint8_t* a, const uint8_t* b, size_t dims) {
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
TQ_IVF_GRAPH_AVX2 inline int32_t nibble_dot_avx2(const int8_t* weights, size_t blocks, const uint8_t* codes) {
  return hsum_i32(nibble_lanes(weights, blocks, codes));
}
TQ_IVF_GRAPH_AVX2 inline void accum_i8_sq32(__m256i diff8, const float* st, __m256& acc0, __m256& acc1) {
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
TQ_IVF_GRAPH_AVX2 inline float l2_nibble_pair_avx2(const float* step, size_t blocks, const uint8_t* a,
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
TQ_IVF_GRAPH_AVX2 inline float l2_fp16_avx2(const float* query, const uint16_t* row, size_t dims) {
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
TQ_IVF_GRAPH_AVX2 inline float l2_f32_avx2(const float* query, const float* row, size_t dims) {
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
struct TqPattern8 {
  alignas(32) uint8_t shuffle[32];
  alignas(32) uint32_t shift[8];
};
inline const TqPattern8* tq_patterns8() {
  static const auto patterns = [] {
    std::vector<TqPattern8> out(8 * 9);
    for (uint32_t start = 0; start < 8; ++start) {
      for (uint32_t bits = 1; bits <= 8; ++bits) {
        auto& p = out[start * 9 + bits];
        for (uint32_t k = 0; k < 8; ++k) {
          const uint32_t t = start + k * bits;
          const uint32_t byte = t >> 3;
          const uint32_t rem = t & 7;
          const bool second = rem + bits > 8;
          p.shuffle[4 * k + 0] = uint8_t(byte);
          p.shuffle[4 * k + 1] = second ? uint8_t(byte + 1) : 0x80;
          p.shuffle[4 * k + 2] = 0x80;
          p.shuffle[4 * k + 3] = 0x80;
          p.shift[k] = rem;
        }
      }
    }
    return out;
  }();
  return patterns.data();
}
TQ_IVF_GRAPH_AVX2 inline __m256i tq_unpack8_u32_avx2(const uint8_t* ptr, __m256i shuf, __m256i shft, __m256i mask) {
  uint32_t raw;
  std::memcpy(&raw, ptr, sizeof(raw));
  const __m256i win = _mm256_set1_epi32(int(raw));
  const __m256i word = _mm256_shuffle_epi8(win, shuf);
  return _mm256_and_si256(_mm256_srlv_epi32(word, shft), mask);
}
TQ_IVF_GRAPH_AVX2 inline __m256i tq_unpack8_u64_avx2(const uint8_t* ptr, __m256i shuf, __m256i shft, __m256i mask) {
  const __m256i win = _mm256_broadcastq_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(ptr)));
  const __m256i word = _mm256_shuffle_epi8(win, shuf);
  return _mm256_and_si256(_mm256_srlv_epi32(word, shft), mask);
}
TQ_IVF_GRAPH_AVX2 inline __m256i tq_unpack8_u128_avx2(const uint8_t* ptr, __m256i shuf, __m256i shft, __m256i mask) {
  const __m256i win = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr)));
  const __m256i word = _mm256_shuffle_epi8(win, shuf);
  return _mm256_and_si256(_mm256_srlv_epi32(word, shft), mask);
}
TQ_IVF_GRAPH_AVX2 inline float tq_score_avx2(const TqPlan& plan, const uint8_t* doc, const TieredQQuery& q) {
  const TqPattern8* patterns = tq_patterns8();
  const float* weights = q.weights.data();
  const float* levels = plan.levels.data();
  const size_t row_bytes = plan.row_bytes;
  __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
  float tail_sum = 0.0f;

  for (const auto& t : plan.tiers) {
    const float* book = levels + t.table_offset;
    const float* w = weights + t.rank_start;
    const uint32_t bits = t.bits;
    const uint32_t dims = t.dimensions;
    uint32_t j = 0;

    if (bits >= 1 && bits <= 8) {
      // Stepping by 8 codes advances by `bits` whole bytes, keeping bit_offset % 8 invariant across the tier.
      // 8 codes span at most 4 B for bits<=3 (always fits within code+5B metadata), 8 B for bits<=7, 9 B for bits==8.
      const auto& pat = patterns[(t.bit_offset & 7) * 9 + bits];
      const __m256i shuf = _mm256_load_si256(reinterpret_cast<const __m256i*>(pat.shuffle));
      const __m256i shft = _mm256_load_si256(reinterpret_cast<const __m256i*>(pat.shift));
      const __m256i mask = _mm256_set1_epi32(int((1u << bits) - 1));
      size_t byte_off = t.bit_offset >> 3;

      if (bits <= 3) {
        const __m256 tbl0 = _mm256_loadu_ps(book);
        for (; j + 16 <= dims && byte_off + bits + 4 <= row_bytes; j += 16, byte_off += 2 * bits) {
          const __m256i c0 = tq_unpack8_u32_avx2(doc + byte_off, shuf, shft, mask);
          const __m256i c1 = tq_unpack8_u32_avx2(doc + byte_off + bits, shuf, shft, mask);
          acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + j), _mm256_permutevar8x32_ps(tbl0, c0), acc0);
          acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(w + j + 8), _mm256_permutevar8x32_ps(tbl0, c1), acc1);
        }
        for (; j + 8 <= dims && byte_off + 4 <= row_bytes; j += 8, byte_off += bits) {
          const __m256i c0 = tq_unpack8_u32_avx2(doc + byte_off, shuf, shft, mask);
          acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + j), _mm256_permutevar8x32_ps(tbl0, c0), acc0);
        }
      } else if (bits == 4) {
        const __m256 tbl0 = _mm256_loadu_ps(book);
        const __m256 tbl1 = _mm256_loadu_ps(book + 8);
        for (; j + 16 <= dims && byte_off + 12 <= row_bytes; j += 16, byte_off += 8) {
          const __m256i c0 = tq_unpack8_u64_avx2(doc + byte_off, shuf, shft, mask);
          const __m256i c1 = tq_unpack8_u64_avx2(doc + byte_off + 4, shuf, shft, mask);
          const __m256 lv0 = _mm256_blendv_ps(_mm256_permutevar8x32_ps(tbl0, c0), _mm256_permutevar8x32_ps(tbl1, c0),
                                              _mm256_castsi256_ps(_mm256_slli_epi32(c0, 28)));
          const __m256 lv1 = _mm256_blendv_ps(_mm256_permutevar8x32_ps(tbl0, c1), _mm256_permutevar8x32_ps(tbl1, c1),
                                              _mm256_castsi256_ps(_mm256_slli_epi32(c1, 28)));
          acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + j), lv0, acc0);
          acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(w + j + 8), lv1, acc1);
        }
        for (; j + 8 <= dims && byte_off + 8 <= row_bytes; j += 8, byte_off += 4) {
          const __m256i c0 = tq_unpack8_u64_avx2(doc + byte_off, shuf, shft, mask);
          const __m256 lv0 = _mm256_blendv_ps(_mm256_permutevar8x32_ps(tbl0, c0), _mm256_permutevar8x32_ps(tbl1, c0),
                                              _mm256_castsi256_ps(_mm256_slli_epi32(c0, 28)));
          acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + j), lv0, acc0);
        }
      } else if (bits == 5) {
        const __m256 tbl0 = _mm256_loadu_ps(book);
        const __m256 tbl1 = _mm256_loadu_ps(book + 8);
        const __m256 tbl2 = _mm256_loadu_ps(book + 16);
        const __m256 tbl3 = _mm256_loadu_ps(book + 24);
        for (; j + 8 <= dims && byte_off + 8 <= row_bytes; j += 8, byte_off += 5) {
          const __m256i c0 = tq_unpack8_u64_avx2(doc + byte_off, shuf, shft, mask);
          const __m256 u3 = _mm256_castsi256_ps(_mm256_slli_epi32(c0, 28));
          const __m256 u4 = _mm256_castsi256_ps(_mm256_slli_epi32(c0, 27));
          const __m256 lo = _mm256_blendv_ps(_mm256_permutevar8x32_ps(tbl0, c0), _mm256_permutevar8x32_ps(tbl1, c0), u3);
          const __m256 hi = _mm256_blendv_ps(_mm256_permutevar8x32_ps(tbl2, c0), _mm256_permutevar8x32_ps(tbl3, c0), u3);
          acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + j), _mm256_blendv_ps(lo, hi, u4), acc0);
        }
      } else if (bits <= 7) {
        for (; j + 16 <= dims && byte_off + bits + 8 <= row_bytes; j += 16, byte_off += 2 * bits) {
          const __m256i c0 = tq_unpack8_u64_avx2(doc + byte_off, shuf, shft, mask);
          const __m256i c1 = tq_unpack8_u64_avx2(doc + byte_off + bits, shuf, shft, mask);
          acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + j), _mm256_i32gather_ps(book, c0, 4), acc0);
          acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(w + j + 8), _mm256_i32gather_ps(book, c1, 4), acc1);
        }
        for (; j + 8 <= dims && byte_off + 8 <= row_bytes; j += 8, byte_off += bits) {
          const __m256i c0 = tq_unpack8_u64_avx2(doc + byte_off, shuf, shft, mask);
          acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + j), _mm256_i32gather_ps(book, c0, 4), acc0);
        }
      } else {
        for (; j + 16 <= dims && byte_off + 24 <= row_bytes; j += 16, byte_off += 16) {
          const __m256i c0 = tq_unpack8_u128_avx2(doc + byte_off, shuf, shft, mask);
          const __m256i c1 = tq_unpack8_u128_avx2(doc + byte_off + 8, shuf, shft, mask);
          acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + j), _mm256_i32gather_ps(book, c0, 4), acc0);
          acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(w + j + 8), _mm256_i32gather_ps(book, c1, 4), acc1);
        }
        for (; j + 8 <= dims && byte_off + 16 <= row_bytes; j += 8, byte_off += 8) {
          const __m256i c0 = tq_unpack8_u128_avx2(doc + byte_off, shuf, shft, mask);
          acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + j), _mm256_i32gather_ps(book, c0, 4), acc0);
        }
      }
    }

    if (j < dims) {
      const uint32_t smask = (1u << bits) - 1;
      uint32_t bit = t.bit_offset + j * bits;
      for (; j < dims; ++j) {
        uint32_t word;
        std::memcpy(&word, doc + (bit >> 3), sizeof(word));
        tail_sum += w[j] * book[(word >> (bit & 7)) & smask];
        bit += bits;
      }
    }
  }

  const float dot = hsum_f32(_mm256_add_ps(acc0, acc1)) + tail_sum;
  const size_t cb = plan.code_bytes;
  const uint8_t cid = doc[cb];
  const float factor = _cvtsh_ss(uint16_t(doc[cb + 1]) | (uint16_t(doc[cb + 2]) << 8));
  const float corr = _cvtsh_ss(uint16_t(doc[cb + 3]) | (uint16_t(doc[cb + 4]) << 8));
  return q.centroid_scores[cid] + q.correction_weights[cid] * corr + factor * dot;
}
inline bool avx2_available() {
  static const bool available = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
                                __builtin_cpu_supports("f16c");
  return available;
}
#include "ivf_graph_kernels_avx512.h"
#endif
#if defined(__aarch64__)
#include "ivf_graph_kernels_neon.h"
#endif
}  // namespace kernel_detail

inline const Kernels& kernels(TieredQKernel choice) {
  using namespace kernel_detail;
  static const Kernels scalar{plane_rows_scalar, suffix_rows_scalar, plane_scores_scalar, l2_sq8_scalar,
                              dot_u8_i16_scalar, l2_sq8_pair_scalar, nibble_dot_scalar, l2_nibble_pair_scalar,
                              l2_fp16_scalar, l2_f32_scalar, tq_score_scalar};
#ifdef TQ_IVF_GRAPH_X86
  static const Kernels avx2{plane_rows_avx2, suffix_rows_avx2, plane_scores_avx2, l2_sq8_avx2, dot_u8_i16_avx2,
                            l2_sq8_pair_avx2, nibble_dot_avx2, l2_nibble_pair_avx2, l2_fp16_avx2, l2_f32_avx2,
                            tq_score_avx2};
  static const Kernels avx512{plane_rows_avx2, suffix_rows_avx2, plane_scores_avx2, l2_sq8_avx512,
                              dot_u8_i16_avx512, l2_sq8_pair_avx512, nibble_dot_avx2, l2_nibble_pair_avx2,
                              l2_fp16_avx512, l2_f32_avx512, tq_score_avx2};
  if (choice == TieredQKernel::avx512) {
    if (!avx512_available()) throw std::invalid_argument("IVFGraphIndex: this CPU lacks AVX-512F/BW, AVX2, FMA or F16C");
    return avx512;
  }
  if (choice == TieredQKernel::avx2) {
    if (!avx2_available()) throw std::invalid_argument("IVFGraphIndex: this CPU lacks AVX2, FMA or F16C");
    return avx2;
  }
  if (choice == TieredQKernel::automatic) return avx512_available() ? avx512 : avx2_available() ? avx2 : scalar;
#elif defined(__aarch64__)
  static const Kernels neon{plane_rows_neon, suffix_rows_neon, plane_scores_neon, l2_sq8_neon, dot_u8_i16_neon,
                            l2_sq8_pair_neon, nibble_dot_neon, l2_nibble_pair_neon, l2_fp16_neon, l2_f32_neon,
                            tq_score_neon};
  if (choice == TieredQKernel::automatic || choice == TieredQKernel::neon) return neon;
#else
  if (choice == TieredQKernel::automatic) return scalar;
#endif
  if (choice == TieredQKernel::scalar) return scalar;
  throw std::invalid_argument("IVFGraphIndex: kernel must be automatic, scalar, avx2, avx512 or neon");
}
}  // namespace tq::ivf_graph
