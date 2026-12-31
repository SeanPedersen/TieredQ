// AVX-512F/BW distance kernels for IVFGraphIndex on CPUs including Skylake-X.
#pragma once
#define TQ_IVF_GRAPH_AVX512 __attribute__((target("avx512f,avx512bw,avx2,fma,f16c")))

// Pure AVX-512F 4-vector FP32 horizontal sum into a 128-bit lane vector (avoids 4x serial reduce_add_ps).
TQ_IVF_GRAPH_AVX512 inline __m128 hsum4_f32_avx512(__m512 a, __m512 b, __m512 c, __m512 d) {
  const __m256 a2 = _mm256_add_ps(_mm512_castps512_ps256(a), _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(a), 1)));
  const __m256 b2 = _mm256_add_ps(_mm512_castps512_ps256(b), _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(b), 1)));
  const __m256 c2 = _mm256_add_ps(_mm512_castps512_ps256(c), _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(c), 1)));
  const __m256 d2 = _mm256_add_ps(_mm512_castps512_ps256(d), _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(d), 1)));
  const __m256 ab = _mm256_hadd_ps(a2, b2);
  const __m256 cd = _mm256_hadd_ps(c2, d2);
  const __m256 abcd = _mm256_hadd_ps(ab, cd);
  return _mm_add_ps(_mm256_castps256_ps128(abcd), _mm256_extractf128_ps(abcd, 1));
}

TQ_IVF_GRAPH_AVX512 inline __m128i hsum4_i32_avx512(__m512i a, __m512i b, __m512i c, __m512i d) {
  const __m256i a2 = _mm256_add_epi32(_mm512_castsi512_si256(a), _mm512_extracti64x4_epi64(a, 1));
  const __m256i b2 = _mm256_add_epi32(_mm512_castsi512_si256(b), _mm512_extracti64x4_epi64(b, 1));
  const __m256i c2 = _mm256_add_epi32(_mm512_castsi512_si256(c), _mm512_extracti64x4_epi64(c, 1));
  const __m256i d2 = _mm256_add_epi32(_mm512_castsi512_si256(d), _mm512_extracti64x4_epi64(d, 1));
  const __m256i ab = _mm256_hadd_epi32(a2, b2);
  const __m256i cd = _mm256_hadd_epi32(c2, d2);
  const __m256i abcd = _mm256_hadd_epi32(ab, cd);
  return _mm_add_epi32(_mm256_castsi256_si128(abcd), _mm256_extracti128_si256(abcd, 1));
}

TQ_IVF_GRAPH_AVX512 inline int32_t dot_u8_i16_avx512(const int16_t* weights, const uint8_t* codes, size_t dims) {
  __m512i acc0 = _mm512_setzero_si512(), acc1 = _mm512_setzero_si512();
  size_t i = 0;
  for (; i + 64 <= dims; i += 64) {
    const __m512i c0 = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes + i)));
    const __m512i c1 = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes + i + 32)));
    acc0 = _mm512_add_epi32(acc0, _mm512_madd_epi16(c0, _mm512_loadu_si512(weights + i)));
    acc1 = _mm512_add_epi32(acc1, _mm512_madd_epi16(c1, _mm512_loadu_si512(weights + i + 32)));
  }
  if (i + 32 <= dims) {
    const __m512i c = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes + i)));
    acc0 = _mm512_add_epi32(acc0, _mm512_madd_epi16(c, _mm512_loadu_si512(weights + i)));
    i += 32;
  }
  int32_t sum = _mm512_reduce_add_epi32(_mm512_add_epi32(acc0, acc1));
  for (; i < dims; ++i) sum += int32_t(weights[i]) * int32_t(codes[i]);
  return sum;
}

TQ_IVF_GRAPH_AVX512 inline float l2_f32_avx512(const float* query, const float* row, size_t dims) {
  __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
  __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
  size_t i = 0;
  for (; i + 64 <= dims; i += 64) {
    const __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(query + i), _mm512_loadu_ps(row + i));
    const __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(query + i + 16), _mm512_loadu_ps(row + i + 16));
    const __m512 d2 = _mm512_sub_ps(_mm512_loadu_ps(query + i + 32), _mm512_loadu_ps(row + i + 32));
    const __m512 d3 = _mm512_sub_ps(_mm512_loadu_ps(query + i + 48), _mm512_loadu_ps(row + i + 48));
    acc0 = _mm512_fmadd_ps(d0, d0, acc0);
    acc1 = _mm512_fmadd_ps(d1, d1, acc1);
    acc2 = _mm512_fmadd_ps(d2, d2, acc2);
    acc3 = _mm512_fmadd_ps(d3, d3, acc3);
  }
  for (; i + 16 <= dims; i += 16) {
    const __m512 d = _mm512_sub_ps(_mm512_loadu_ps(query + i), _mm512_loadu_ps(row + i));
    acc0 = _mm512_fmadd_ps(d, d, acc0);
  }
  float sum = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3)));
  for (; i < dims; ++i) { const float d = query[i] - row[i]; sum += d * d; }
  return sum;
}

TQ_IVF_GRAPH_AVX512 inline float l2_fp16_avx512(const float* query, const uint16_t* row, size_t dims) {
  __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
  size_t i = 0;
  for (; i + 32 <= dims; i += 32) {
    const __m512 v0 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + i)));
    const __m512 v1 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + i + 16)));
    const __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(query + i), v0);
    const __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(query + i + 16), v1);
    acc0 = _mm512_fmadd_ps(d0, d0, acc0);
    acc1 = _mm512_fmadd_ps(d1, d1, acc1);
  }
  if (i + 16 <= dims) {
    const __m512 value = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + i)));
    const __m512 d = _mm512_sub_ps(_mm512_loadu_ps(query + i), value);
    acc0 = _mm512_fmadd_ps(d, d, acc0);
    i += 16;
  }
  float sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
  for (; i < dims; ++i) { const float d = query[i] - tieredq_detail::half_decode(row[i]); sum += d * d; }
  return sum;
}

TQ_IVF_GRAPH_AVX512 inline __m512 u8_to_f32_avx512(const uint8_t* codes) {
  return _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(codes))));
}

TQ_IVF_GRAPH_AVX512 inline float l2_sq8_avx512(const float* centered, const float* step, const uint8_t* codes, size_t dims) {
  __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
  size_t i = 0;
  for (; i + 32 <= dims; i += 32) {
    const __m512 d0 = _mm512_fmsub_ps(_mm512_loadu_ps(step + i), u8_to_f32_avx512(codes + i), _mm512_loadu_ps(centered + i));
    const __m512 d1 = _mm512_fmsub_ps(_mm512_loadu_ps(step + i + 16), u8_to_f32_avx512(codes + i + 16), _mm512_loadu_ps(centered + i + 16));
    acc0 = _mm512_fmadd_ps(d0, d0, acc0);
    acc1 = _mm512_fmadd_ps(d1, d1, acc1);
  }
  if (i + 16 <= dims) {
    const __m512 d = _mm512_fmsub_ps(_mm512_loadu_ps(step + i), u8_to_f32_avx512(codes + i), _mm512_loadu_ps(centered + i));
    acc0 = _mm512_fmadd_ps(d, d, acc0);
    i += 16;
  }
  float sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
  for (; i < dims; ++i) { const float d = step[i] * float(codes[i]) - centered[i]; sum += d * d; }
  return sum;
}

TQ_IVF_GRAPH_AVX512 inline float l2_sq8_pair_avx512(const float* step, const uint8_t* a, const uint8_t* b, size_t dims) {
  __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
  size_t i = 0;
  for (; i + 32 <= dims; i += 32) {
    const __m512 d0 = _mm512_mul_ps(_mm512_loadu_ps(step + i), _mm512_sub_ps(u8_to_f32_avx512(a + i), u8_to_f32_avx512(b + i)));
    const __m512 d1 = _mm512_mul_ps(_mm512_loadu_ps(step + i + 16), _mm512_sub_ps(u8_to_f32_avx512(a + i + 16), u8_to_f32_avx512(b + i + 16)));
    acc0 = _mm512_fmadd_ps(d0, d0, acc0);
    acc1 = _mm512_fmadd_ps(d1, d1, acc1);
  }
  if (i + 16 <= dims) {
    const __m512 d = _mm512_mul_ps(_mm512_loadu_ps(step + i), _mm512_sub_ps(u8_to_f32_avx512(a + i), u8_to_f32_avx512(b + i)));
    acc0 = _mm512_fmadd_ps(d, d, acc0);
    i += 16;
  }
  float sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
  for (; i < dims; ++i) { const float d = step[i] * (float(a[i]) - float(b[i])); sum += d * d; }
  return sum;
}

TQ_IVF_GRAPH_AVX512 inline void sq8_scores_batch_avx512(const int16_t* w, const uint8_t* base, size_t dims,
                                                        const float* norm2, const uint32_t* index, size_t count,
                                                        float query_norm2, float neg2_scale, float* out) {
  const __m128 v_qn = _mm_set1_ps(query_norm2), v_sc = _mm_set1_ps(neg2_scale);
  size_t i = 0;
  for (; i + 4 <= count; i += 4) {
    const size_t r0 = index ? size_t(index[i]) : i;
    const size_t r1 = index ? size_t(index[i + 1]) : i + 1;
    const size_t r2 = index ? size_t(index[i + 2]) : i + 2;
    const size_t r3 = index ? size_t(index[i + 3]) : i + 3;
    const uint8_t* p0 = base + r0 * dims, *p1 = base + r1 * dims;
    const uint8_t* p2 = base + r2 * dims, *p3 = base + r3 * dims;
    __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
    __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
    size_t d = 0;
    for (; d + 32 <= dims; d += 32) {
      const __m512i wv = _mm512_loadu_si512(w + d);
      a0 = _mm512_add_epi32(a0, _mm512_madd_epi16(_mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + d))), wv));
      a1 = _mm512_add_epi32(a1, _mm512_madd_epi16(_mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + d))), wv));
      a2 = _mm512_add_epi32(a2, _mm512_madd_epi16(_mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + d))), wv));
      a3 = _mm512_add_epi32(a3, _mm512_madd_epi16(_mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + d))), wv));
    }
    const __m128i dots = hsum4_i32_avx512(a0, a1, a2, a3);
    if (d == dims) {
      const __m128 n2 = _mm_set_ps(norm2[r3], norm2[r2], norm2[r1], norm2[r0]);
      _mm_storeu_ps(out + i, _mm_fmadd_ps(v_sc, _mm_cvtepi32_ps(dots), _mm_add_ps(v_qn, n2)));
    } else {
      alignas(16) int32_t ds[4];
      _mm_store_si128(reinterpret_cast<__m128i*>(ds), dots);
      for (; d < dims; ++d) {
        const int32_t wd = int32_t(w[d]);
        ds[0] += wd * int32_t(p0[d]);
        ds[1] += wd * int32_t(p1[d]);
        ds[2] += wd * int32_t(p2[d]);
        ds[3] += wd * int32_t(p3[d]);
      }
      out[i] = query_norm2 + norm2[r0] + neg2_scale * float(ds[0]);
      out[i + 1] = query_norm2 + norm2[r1] + neg2_scale * float(ds[1]);
      out[i + 2] = query_norm2 + norm2[r2] + neg2_scale * float(ds[2]);
      out[i + 3] = query_norm2 + norm2[r3] + neg2_scale * float(ds[3]);
    }
  }
  for (; i < count; ++i) {
    const size_t r = index ? size_t(index[i]) : i;
    out[i] = query_norm2 + norm2[r] + neg2_scale * float(dot_u8_i16_avx512(w, base + r * dims, dims));
  }
}

TQ_IVF_GRAPH_AVX512 inline void gemv_abt_avx512(const float* a, size_t inner, const float* b, size_t outputs,
                                                float* out) {
  size_t o = 0;
  // 4 rows x 2 K-accumulators hides FMA latency while avoiding 8-way L1d set aliasing at 4KB row strides (D=1024).
  for (; o + 4 <= outputs; o += 4) {
    const float* b0 = b + o * inner, *b1 = b0 + inner, *b2 = b1 + inner, *b3 = b2 + inner;
    __m512 s0a = _mm512_setzero_ps(), s1a = _mm512_setzero_ps(), s2a = _mm512_setzero_ps(), s3a = _mm512_setzero_ps();
    __m512 s0b = _mm512_setzero_ps(), s1b = _mm512_setzero_ps(), s2b = _mm512_setzero_ps(), s3b = _mm512_setzero_ps();
    size_t k = 0;
    for (; k + 32 <= inner; k += 32) {
      const __m512 va0 = _mm512_loadu_ps(a + k);
      const __m512 va1 = _mm512_loadu_ps(a + k + 16);
      s0a = _mm512_fmadd_ps(va0, _mm512_loadu_ps(b0 + k), s0a);
      s1a = _mm512_fmadd_ps(va0, _mm512_loadu_ps(b1 + k), s1a);
      s2a = _mm512_fmadd_ps(va0, _mm512_loadu_ps(b2 + k), s2a);
      s3a = _mm512_fmadd_ps(va0, _mm512_loadu_ps(b3 + k), s3a);
      s0b = _mm512_fmadd_ps(va1, _mm512_loadu_ps(b0 + k + 16), s0b);
      s1b = _mm512_fmadd_ps(va1, _mm512_loadu_ps(b1 + k + 16), s1b);
      s2b = _mm512_fmadd_ps(va1, _mm512_loadu_ps(b2 + k + 16), s2b);
      s3b = _mm512_fmadd_ps(va1, _mm512_loadu_ps(b3 + k + 16), s3b);
    }
    if (k + 16 <= inner) {
      const __m512 va = _mm512_loadu_ps(a + k);
      s0a = _mm512_fmadd_ps(va, _mm512_loadu_ps(b0 + k), s0a);
      s1a = _mm512_fmadd_ps(va, _mm512_loadu_ps(b1 + k), s1a);
      s2a = _mm512_fmadd_ps(va, _mm512_loadu_ps(b2 + k), s2a);
      s3a = _mm512_fmadd_ps(va, _mm512_loadu_ps(b3 + k), s3a);
      k += 16;
    }
    const __m128 sums = hsum4_f32_avx512(_mm512_add_ps(s0a, s0b), _mm512_add_ps(s1a, s1b),
                                         _mm512_add_ps(s2a, s2b), _mm512_add_ps(s3a, s3b));
    _mm_storeu_ps(out + o, sums);
    if (k < inner) {
      float r0 = out[o], r1 = out[o + 1], r2 = out[o + 2], r3 = out[o + 3];
      for (; k < inner; ++k) {
        const float ak = a[k];
        r0 += ak * b0[k];
        r1 += ak * b1[k];
        r2 += ak * b2[k];
        r3 += ak * b3[k];
      }
      out[o] = r0;
      out[o + 1] = r1;
      out[o + 2] = r2;
      out[o + 3] = r3;
    }
  }
  for (; o < outputs; ++o) {
    const float* row = b + o * inner;
    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
    size_t k = 0;
    for (; k + 32 <= inner; k += 32) {
      s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + k), _mm512_loadu_ps(row + k), s0);
      s1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + k + 16), _mm512_loadu_ps(row + k + 16), s1);
    }
    if (k + 16 <= inner) {
      s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + k), _mm512_loadu_ps(row + k), s0);
      k += 16;
    }
    float r = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
    for (; k < inner; ++k) r += a[k] * row[k];
    out[o] = r;
  }
}

inline bool avx512_available() {
  static const bool available = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && avx2_available();
  return available;
}
#undef TQ_IVF_GRAPH_AVX512
