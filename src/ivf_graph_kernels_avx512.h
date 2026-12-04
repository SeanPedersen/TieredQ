// AVX-512F/BW distance kernels for IVFGraphIndex on CPUs including Skylake-X.
#pragma once
#define TQ_IVF_GRAPH_AVX512 __attribute__((target("avx512f,avx512bw,avx2,fma,f16c")))

TQ_IVF_GRAPH_AVX512 inline int32_t dot_u8_i16_avx512(const int16_t* weights, const uint8_t* codes, size_t dims) {
  __m512i acc = _mm512_setzero_si512();
  size_t i = 0;
  for (; i + 32 <= dims; i += 32) {
    const __m512i c = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes + i)));
    acc = _mm512_add_epi32(acc, _mm512_madd_epi16(c, _mm512_loadu_si512(weights + i)));
  }
  int32_t sum = _mm512_reduce_add_epi32(acc);
  for (; i < dims; ++i) sum += int32_t(weights[i]) * int32_t(codes[i]);
  return sum;
}

TQ_IVF_GRAPH_AVX512 inline float l2_f32_avx512(const float* query, const float* row, size_t dims) {
  __m512 acc = _mm512_setzero_ps();
  size_t i = 0;
  for (; i + 16 <= dims; i += 16) {
    const __m512 d = _mm512_sub_ps(_mm512_loadu_ps(query + i), _mm512_loadu_ps(row + i));
    acc = _mm512_fmadd_ps(d, d, acc);
  }
  float sum = _mm512_reduce_add_ps(acc);
  for (; i < dims; ++i) { const float d = query[i] - row[i]; sum += d * d; }
  return sum;
}

TQ_IVF_GRAPH_AVX512 inline float l2_fp16_avx512(const float* query, const uint16_t* row, size_t dims) {
  __m512 acc = _mm512_setzero_ps();
  size_t i = 0;
  for (; i + 16 <= dims; i += 16) {
    const __m512 value = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + i)));
    const __m512 d = _mm512_sub_ps(_mm512_loadu_ps(query + i), value);
    acc = _mm512_fmadd_ps(d, d, acc);
  }
  float sum = _mm512_reduce_add_ps(acc);
  for (; i < dims; ++i) { const float d = query[i] - tieredq_detail::half_decode(row[i]); sum += d * d; }
  return sum;
}

TQ_IVF_GRAPH_AVX512 inline __m512 u8_to_f32_avx512(const uint8_t* codes) {
  return _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(codes))));
}

TQ_IVF_GRAPH_AVX512 inline float l2_sq8_avx512(const float* centered, const float* step, const uint8_t* codes, size_t dims) {
  __m512 acc = _mm512_setzero_ps();
  size_t i = 0;
  for (; i + 16 <= dims; i += 16) {
    const __m512 d = _mm512_fmsub_ps(_mm512_loadu_ps(step + i), u8_to_f32_avx512(codes + i), _mm512_loadu_ps(centered + i));
    acc = _mm512_fmadd_ps(d, d, acc);
  }
  float sum = _mm512_reduce_add_ps(acc);
  for (; i < dims; ++i) { const float d = step[i] * float(codes[i]) - centered[i]; sum += d * d; }
  return sum;
}

TQ_IVF_GRAPH_AVX512 inline float l2_sq8_pair_avx512(const float* step, const uint8_t* a, const uint8_t* b, size_t dims) {
  __m512 acc = _mm512_setzero_ps();
  size_t i = 0;
  for (; i + 16 <= dims; i += 16) {
    const __m512 d = _mm512_mul_ps(_mm512_loadu_ps(step + i), _mm512_sub_ps(u8_to_f32_avx512(a + i), u8_to_f32_avx512(b + i)));
    acc = _mm512_fmadd_ps(d, d, acc);
  }
  float sum = _mm512_reduce_add_ps(acc);
  for (; i < dims; ++i) { const float d = step[i] * (float(a[i]) - float(b[i])); sum += d * d; }
  return sum;
}

inline bool avx512_available() {
  static const bool available = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && avx2_available();
  return available;
}
#undef TQ_IVF_GRAPH_AVX512
