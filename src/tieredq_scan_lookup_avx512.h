// AVX-512BW byte-table full scan: two shuffles score a pair of groups for 64 documents.
// Pair sums and scaled sections fit signed int16; conversion to float occurs once per section.
#pragma once
#include "tieredq_scan_lookup_x86.h"

namespace tq::tieredq_detail {
// Preloaded centroid lookup tables for AVX-512F epilogues: replaces slow vgatherdps on Skylake-X with
// broadcast (k == 1), register permutes (k <= 64), or scalar loads into ZMM (k > 64).
struct LookupCentroidTableAVX512 {
  size_t k = 0;
  __m512 c0, c1, c2, c3;
  __m512 w0, w1, w2, w3;
  const float* cs = nullptr;
  const float* cw = nullptr;
};

__attribute__((target("avx512f"), always_inline))
inline __m512 load_centroid_segment_avx512(const float* p, size_t offset, size_t count) {
  if (offset >= count) return _mm512_setzero_ps();
  const size_t rem = std::min<size_t>(lookup_vector_docs, count - offset);
  return rem == lookup_vector_docs ? _mm512_loadu_ps(p + offset)
                                   : _mm512_maskz_loadu_ps(__mmask16((1u << rem) - 1), p + offset);
}

__attribute__((target("avx512f"), always_inline))
inline LookupCentroidTableAVX512 make_lookup_centroid_table_avx512(const FastScanLookupQuery& q) {
  LookupCentroidTableAVX512 t;
  t.k = q.centroid_scores.size();
  t.cs = q.centroid_scores.data();
  t.cw = q.correction_weights.data();
  if (t.k > 1 && t.k <= 64) {
    t.c0 = load_centroid_segment_avx512(t.cs, 0, t.k);
    t.c1 = load_centroid_segment_avx512(t.cs, 16, t.k);
    t.c2 = load_centroid_segment_avx512(t.cs, 32, t.k);
    t.c3 = load_centroid_segment_avx512(t.cs, 48, t.k);
    t.w0 = load_centroid_segment_avx512(t.cw, 0, t.k);
    t.w1 = load_centroid_segment_avx512(t.cw, 16, t.k);
    t.w2 = load_centroid_segment_avx512(t.cw, 32, t.k);
    t.w3 = load_centroid_segment_avx512(t.cw, 48, t.k);
  }
  return t;
}

__attribute__((target("avx512f"), always_inline))
inline __m512 scalar_gather16_u8_avx512(const float* table, const uint8_t* cids) {
  return _mm512_setr_ps(
      table[cids[0]], table[cids[1]], table[cids[2]], table[cids[3]],
      table[cids[4]], table[cids[5]], table[cids[6]], table[cids[7]],
      table[cids[8]], table[cids[9]], table[cids[10]], table[cids[11]],
      table[cids[12]], table[cids[13]], table[cids[14]], table[cids[15]]);
}

__attribute__((target("avx512f"), always_inline))
inline void fetch_centroid_pair_avx512(const LookupCentroidTableAVX512& t, const uint8_t* cids,
                                       __m512& score, __m512& corr_weight) {
  if (t.k == 1) {
    score = _mm512_set1_ps(t.cs[0]);
    corr_weight = _mm512_set1_ps(t.cw[0]);
    return;
  }
  if (t.k <= 16) {
    const __m512i idx = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(cids)));
    score = _mm512_permutexvar_ps(idx, t.c0);
    corr_weight = _mm512_permutexvar_ps(idx, t.w0);
    return;
  }
  if (t.k <= 32) {
    const __m512i idx = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(cids)));
    score = _mm512_permutex2var_ps(t.c0, idx, t.c1);
    corr_weight = _mm512_permutex2var_ps(t.w0, idx, t.w1);
    return;
  }
  if (t.k <= 64) {
    const __m512i idx = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(cids)));
    const __mmask16 hi = _mm512_test_epi32_mask(idx, _mm512_set1_epi32(32));
    score = _mm512_mask_blend_ps(hi, _mm512_permutex2var_ps(t.c0, idx, t.c1), _mm512_permutex2var_ps(t.c2, idx, t.c3));
    corr_weight = _mm512_mask_blend_ps(hi, _mm512_permutex2var_ps(t.w0, idx, t.w1), _mm512_permutex2var_ps(t.w2, idx, t.w3));
    return;
  }
  score = scalar_gather16_u8_avx512(t.cs, cids);
  corr_weight = scalar_gather16_u8_avx512(t.cw, cids);
}

__attribute__((target("avx512f,avx512bw"), always_inline))
inline void lookup_epilogue_preloaded(const FastScanCache& c, const FastScanLookupQuery& q,
    const LookupCentroidTableAVX512* ct, size_t first, __m512 dot, float* out,
    size_t output_first, size_t output_end, int fixed_cid = -1) {
  __m512 score;
  if (c.compact_meta) {
    __m512 cen, cw, flo, fstep;
    if (fixed_cid >= 0 || q.centroid_scores.size() == 1) {
      const size_t cid_val = fixed_cid >= 0 ? size_t(fixed_cid) : 0;
      const auto m = single_compact_centroid_meta(c, q.centroid_scores, q.correction_weights, cid_val);
      cen = _mm512_set1_ps(m.cen); cw = _mm512_set1_ps(m.cw);
      flo = _mm512_set1_ps(m.f_lo); fstep = _mm512_set1_ps(m.f_step);
    } else if (c.uniform_compact_meta) {
      __m512 cen0, cw0;
      if (ct) fetch_centroid_pair_avx512(*ct, c.centroid.data() + first, cen0, cw0);
      else {
        const uint8_t* cids = c.centroid.data() + first;
        cen0 = scalar_gather16_u8_avx512(q.centroid_scores.data(), cids);
        cw0 = scalar_gather16_u8_avx512(q.correction_weights.data(), cids);
      }
      cen = _mm512_add_ps(cen0, _mm512_mul_ps(cw0, _mm512_set1_ps(c.c_lo[0])));
      cw = _mm512_mul_ps(cw0, _mm512_set1_ps(c.c_step[0]));
      flo = _mm512_set1_ps(c.f_lo[0]);
      fstep = _mm512_set1_ps(c.f_step[0]);
    } else {
      const uint8_t* cids = c.centroid.data() + first;
      const __m512 cen0 = scalar_gather16_u8_avx512(q.centroid_scores.data(), cids);
      const __m512 cw0 = scalar_gather16_u8_avx512(q.correction_weights.data(), cids);
      const __m512 clo = scalar_gather16_u8_avx512(c.c_lo.data(), cids);
      const __m512 cstep = scalar_gather16_u8_avx512(c.c_step.data(), cids);
      cen = _mm512_add_ps(cen0, _mm512_mul_ps(cw0, clo));
      cw = _mm512_mul_ps(cw0, cstep);
      flo = scalar_gather16_u8_avx512(c.f_lo.data(), cids);
      fstep = scalar_gather16_u8_avx512(c.f_step.data(), cids);
    }
    const __m512 fq = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(c.factor_q.data() + first))));
    const __m512 cq = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(c.correction_q.data() + first))));
    const __m512 y = _mm512_add_ps(flo, _mm512_mul_ps(fstep, fq));
    const __m512 factor = _mm512_mul_ps(y, y);
    score = _mm512_add_ps(cen, _mm512_mul_ps(cw, cq));
    score = _mm512_add_ps(score, _mm512_mul_ps(factor, dot));
  } else {
    __m512 corr_weight;
    if (fixed_cid >= 0) {
      score = _mm512_set1_ps(q.centroid_scores[size_t(fixed_cid)]);
      corr_weight = _mm512_set1_ps(q.correction_weights[size_t(fixed_cid)]);
    } else if (ct) {
      fetch_centroid_pair_avx512(*ct, c.centroid.data() + first, score, corr_weight);
    } else if (q.centroid_scores.size() == 1) {
      score = _mm512_set1_ps(q.centroid_scores[0]);
      corr_weight = _mm512_set1_ps(q.correction_weights[0]);
    } else {
      const uint8_t* cids = c.centroid.data() + first;
      score = scalar_gather16_u8_avx512(q.centroid_scores.data(), cids);
      corr_weight = scalar_gather16_u8_avx512(q.correction_weights.data(), cids);
    }
    score = _mm512_add_ps(score, _mm512_mul_ps(corr_weight, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c.correction.data() + first)))));
    score = _mm512_add_ps(score, _mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c.factor.data() + first))), dot));
  }
  const size_t n = std::min(lookup_vector_docs, output_end - first);
  _mm512_mask_storeu_ps(out + first - output_first, n == lookup_vector_docs ? 0xffff : (1u << n) - 1, score);
}

__attribute__((target("avx512f,avx512bw"), always_inline))
inline void lookup_epilogue(const FastScanCache& c, const FastScanLookupQuery& q, size_t first, __m512 dot, float* out, size_t output_first, size_t output_end, int fixed_cid = -1) {
  lookup_epilogue_preloaded(c, q, nullptr, first, dot, out, output_first, output_end, fixed_cid);
}
// Adds sections [section_begin, section_end) of Chunks consecutive 64-document chunks of one block, starting at chunk
// `first_chunk`, to dots[chunk][vector]. Split calls add in the same order as one call over every section.
template<size_t Chunks>
__attribute__((target("avx512f,avx512bw"),always_inline))
inline void lookup_sections_avx512(const FastScanLookupCache& lookup, const FastScanLookupQuery& q, const uint8_t* base,
    size_t first_chunk, size_t section_begin, size_t section_end, __m512 (&dots)[Chunks][4],
    size_t stride = lookup_block_docs) {
  const auto mask = _mm512_set1_epi8(lookup_table_entries-1), ones = _mm512_set1_epi8(1);
  const auto order0 = _mm512_setr_epi64(0,1,8,9,2,3,10,11);
  const auto order1 = _mm512_setr_epi64(4,5,12,13,6,7,14,15);
  base += first_chunk*lookup_chunk_docs;
  for (size_t section = section_begin, start = section ? lookup.section_ends[section-1] : 0; section < section_end;
       start = lookup.section_ends[section++]) {
    __m512i sum[Chunks][2];
    for(size_t chunk=0;chunk<Chunks;++chunk)for(auto& x:sum[chunk])x=_mm512_setzero_si512();
    const size_t end = lookup.section_ends[section];
    const uint8_t* pair = base + (start / lookup_pair_groups) * stride;
    const int8_t* tbl = q.tables.data() + start * lookup_table_entries;
    for (size_t g = start; g < end; g += lookup_pair_groups, pair += stride, tbl += 2 * lookup_table_entries) {
      const auto t0 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tbl)));
      const auto t1 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tbl + lookup_table_entries)));
#pragma GCC unroll 4
      for(size_t chunk=0;chunk<Chunks;++chunk){
        const auto packed = _mm512_loadu_si512(pair + chunk*lookup_chunk_docs);
        const auto v0 = _mm512_shuffle_epi8(t0,_mm512_and_si512(packed,mask));
        const auto v1 = _mm512_shuffle_epi8(t1,_mm512_and_si512(_mm512_srli_epi16(packed,lookup_code_bits),mask));
        sum[chunk][0] = _mm512_add_epi16(sum[chunk][0],_mm512_maddubs_epi16(ones,_mm512_unpacklo_epi8(v0,v1)));
        sum[chunk][1] = _mm512_add_epi16(sum[chunk][1],_mm512_maddubs_epi16(ones,_mm512_unpackhi_epi8(v0,v1)));
      }
    }
    const auto scale = _mm512_set1_ps(q.scales[section]);
    // Byte unpacking is lane-local: restore document order before widening the section sums.
#pragma GCC unroll 4
    for(size_t chunk=0;chunk<Chunks;++chunk){
      const auto a = _mm512_permutex2var_epi64(sum[chunk][0],order0,sum[chunk][1]);
      const auto z = _mm512_permutex2var_epi64(sum[chunk][0],order1,sum[chunk][1]);
      dots[chunk][0] = _mm512_add_ps(dots[chunk][0],_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(a))),scale));
      dots[chunk][1] = _mm512_add_ps(dots[chunk][1],_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(a,1))),scale));
      dots[chunk][2] = _mm512_add_ps(dots[chunk][2],_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(z))),scale));
      dots[chunk][3] = _mm512_add_ps(dots[chunk][3],_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(z,1))),scale));
    }
  }
}
template<size_t Chunks>
__attribute__((target("avx512f,avx512bw"),always_inline))
inline void lookup_chunks_avx512(const FastScanLookupCache& lookup, const FastScanLookupQuery& q, const uint8_t* base,
    size_t first_chunk, __m512 (&dots)[Chunks][4], size_t stride = lookup_block_docs) {
  for(size_t chunk=0;chunk<Chunks;++chunk)for(auto& dot:dots[chunk])dot=_mm512_setzero_ps();
  lookup_sections_avx512<Chunks>(lookup,q,base,first_chunk,0,lookup.section_ends.size(),dots,stride);
}
template<size_t Chunks>
__attribute__((target("avx512f,avx512bw")))
inline void scan_lookup_chunks_avx512(const FastScanCache& c, const FastScanLookupQuery& q, size_t block,
    size_t first_chunk, size_t first, size_t count, float* out, int fixed_cid = -1) {
  const auto& lookup=*c.lookup;
  __m512 dots[Chunks][4];
  const uint8_t* base=lookup.codes.data()+block*lookup.pairs()*lookup_block_docs;
  // Whole blocks keep their compile-time stride in the inlined loop; only a short tail block passes its own.
  const size_t stride=lookup.stride(block);
  if (stride==lookup_block_docs) lookup_chunks_avx512<Chunks>(lookup,q,base,first_chunk,dots);
  else lookup_chunks_avx512<Chunks>(lookup,q,base,first_chunk,dots,stride);
  // Preload centroid tables only after the shuffle loop finishes so they add zero register pressure inside it.
  const bool use_ct = (!c.compact_meta || c.uniform_compact_meta) && fixed_cid < 0;
  const LookupCentroidTableAVX512 ct = use_ct ? make_lookup_centroid_table_avx512(q) : LookupCentroidTableAVX512{};
  const LookupCentroidTableAVX512* ct_ptr = use_ct ? &ct : nullptr;
  for(size_t chunk=0;chunk<Chunks;++chunk)for(size_t t=0;t<4;++t){
    const size_t doc=block*lookup_block_docs+(first_chunk+chunk)*lookup_chunk_docs+t*lookup_vector_docs;
    if(doc>=first && doc<first+count)lookup_epilogue_preloaded(c,q,ct_ptr,doc,dots[chunk][t],out,first,first+count,fixed_cid);
  }
}

// Two-query AVX-512BW lookup pass: shares packed code loads and nibble unpacking across two queries per chunk.
template<size_t Chunks>
__attribute__((target("avx512f,avx512bw"),always_inline))
inline void lookup_chunks_avx512_2q(const FastScanLookupCache& lookup, const FastScanLookupQuery& q0,
    const FastScanLookupQuery& q1, const uint8_t* base, size_t first_chunk,
    __m512 (&dots0)[Chunks][4], __m512 (&dots1)[Chunks][4], size_t stride = lookup_block_docs) {
  for(size_t chunk=0;chunk<Chunks;++chunk) for(size_t t=0;t<4;++t) {
    dots0[chunk][t]=_mm512_setzero_ps();
    dots1[chunk][t]=_mm512_setzero_ps();
  }
  const auto mask = _mm512_set1_epi8(lookup_table_entries-1), ones = _mm512_set1_epi8(1);
  const auto order0 = _mm512_setr_epi64(0,1,8,9,2,3,10,11);
  const auto order1 = _mm512_setr_epi64(4,5,12,13,6,7,14,15);
  base += first_chunk*lookup_chunk_docs;
  for (size_t section = 0, start = 0; section < lookup.section_ends.size(); start = lookup.section_ends[section++]) {
    __m512i sum0[Chunks][2], sum1[Chunks][2];
    for(size_t chunk=0;chunk<Chunks;++chunk) for(size_t h=0;h<2;++h) {
      sum0[chunk][h]=_mm512_setzero_si512();
      sum1[chunk][h]=_mm512_setzero_si512();
    }
    const size_t end = lookup.section_ends[section];
    const uint8_t* pair = base + (start / lookup_pair_groups) * stride;
    const int8_t* tbl0 = q0.tables.data() + start * lookup_table_entries;
    const int8_t* tbl1 = q1.tables.data() + start * lookup_table_entries;
    for (size_t g = start; g < end; g += lookup_pair_groups, pair += stride,
         tbl0 += 2 * lookup_table_entries, tbl1 += 2 * lookup_table_entries) {
      const auto a0 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tbl0)));
      const auto a1 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tbl0 + lookup_table_entries)));
      const auto b0 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tbl1)));
      const auto b1 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tbl1 + lookup_table_entries)));
#pragma GCC unroll 2
      for(size_t chunk=0;chunk<Chunks;++chunk){
        const auto packed = _mm512_loadu_si512(pair + chunk*lookup_chunk_docs);
        const auto lo_idx = _mm512_and_si512(packed,mask);
        const auto hi_idx = _mm512_and_si512(_mm512_srli_epi16(packed,lookup_code_bits),mask);
        const auto u0 = _mm512_shuffle_epi8(a0,lo_idx), u1 = _mm512_shuffle_epi8(a1,hi_idx);
        sum0[chunk][0] = _mm512_add_epi16(sum0[chunk][0],_mm512_maddubs_epi16(ones,_mm512_unpacklo_epi8(u0,u1)));
        sum0[chunk][1] = _mm512_add_epi16(sum0[chunk][1],_mm512_maddubs_epi16(ones,_mm512_unpackhi_epi8(u0,u1)));
        const auto w0 = _mm512_shuffle_epi8(b0,lo_idx), w1 = _mm512_shuffle_epi8(b1,hi_idx);
        sum1[chunk][0] = _mm512_add_epi16(sum1[chunk][0],_mm512_maddubs_epi16(ones,_mm512_unpacklo_epi8(w0,w1)));
        sum1[chunk][1] = _mm512_add_epi16(sum1[chunk][1],_mm512_maddubs_epi16(ones,_mm512_unpackhi_epi8(w0,w1)));
      }
    }
    const auto scale0 = _mm512_set1_ps(q0.scales[section]);
    const auto scale1 = _mm512_set1_ps(q1.scales[section]);
    auto finish = [&](const __m512i (&s)[2], __m512 scale, __m512 (&d)[4]) __attribute__((target("avx512f,avx512bw"),always_inline)) {
      const auto a = _mm512_permutex2var_epi64(s[0],order0,s[1]);
      const auto z = _mm512_permutex2var_epi64(s[0],order1,s[1]);
      d[0] = _mm512_add_ps(d[0],_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(a))),scale));
      d[1] = _mm512_add_ps(d[1],_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(a,1))),scale));
      d[2] = _mm512_add_ps(d[2],_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(z))),scale));
      d[3] = _mm512_add_ps(d[3],_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(z,1))),scale));
    };
#pragma GCC unroll 2
    for(size_t chunk=0;chunk<Chunks;++chunk){
      finish(sum0[chunk],scale0,dots0[chunk]);
      finish(sum1[chunk],scale1,dots1[chunk]);
    }
  }
}

template<size_t Chunks>
__attribute__((target("avx512f,avx512bw")))
inline void scan_lookup_chunks_avx512_2q(const FastScanCache& c, const FastScanLookupQuery& q0,
    const FastScanLookupQuery& q1, size_t block, size_t first_chunk, size_t first, size_t count,
    float* out0, float* out1, int fixed_cid = -1) {
  const auto& lookup=*c.lookup;
  __m512 dots0[Chunks][4], dots1[Chunks][4];
  const uint8_t* base=lookup.codes.data()+block*lookup.pairs()*lookup_block_docs;
  const size_t stride=lookup.stride(block);
  if (stride==lookup_block_docs) lookup_chunks_avx512_2q<Chunks>(lookup,q0,q1,base,first_chunk,dots0,dots1);
  else lookup_chunks_avx512_2q<Chunks>(lookup,q0,q1,base,first_chunk,dots0,dots1,stride);
  const bool use_ct = (!c.compact_meta || c.uniform_compact_meta) && fixed_cid < 0;
  const LookupCentroidTableAVX512 ct0 = use_ct ? make_lookup_centroid_table_avx512(q0) : LookupCentroidTableAVX512{};
  const LookupCentroidTableAVX512 ct1 = use_ct ? make_lookup_centroid_table_avx512(q1) : LookupCentroidTableAVX512{};
  const LookupCentroidTableAVX512* ct0_ptr = use_ct ? &ct0 : nullptr;
  const LookupCentroidTableAVX512* ct1_ptr = use_ct ? &ct1 : nullptr;
  for(size_t chunk=0;chunk<Chunks;++chunk)for(size_t t=0;t<4;++t){
    const size_t doc=block*lookup_block_docs+(first_chunk+chunk)*lookup_chunk_docs+t*lookup_vector_docs;
    if(doc>=first && doc<first+count){
      lookup_epilogue_preloaded(c,q0,ct0_ptr,doc,dots0[chunk][t],out0,first,first+count,fixed_cid);
      lookup_epilogue_preloaded(c,q1,ct1_ptr,doc,dots1[chunk][t],out1,first,first+count,fixed_cid);
    }
  }
}

__attribute__((target("avx512f,avx512bw")))
inline void scan_fast_lookup_avx512_range2_cid(const FastScanCache& c, const FastScanLookupQuery& q0,
    const FastScanLookupQuery& q1, size_t first, size_t count, float* out0, float* out1, int fixed_cid) {
  for (size_t b = first / lookup_block_docs; b < (first + count + lookup_block_docs - 1) / lookup_block_docs; ++b) {
    const size_t block_first=b*lookup_block_docs;
    const size_t chunk_begin=std::max(first,block_first)%lookup_block_docs/lookup_chunk_docs;
    const size_t chunk_end=(std::min(first+count,block_first+lookup_block_docs)-block_first+lookup_chunk_docs-1)/lookup_chunk_docs;
    for (size_t fc=chunk_begin;fc<chunk_end;) {
      if (chunk_end-fc>=2) {
        scan_lookup_chunks_avx512_2q<2>(c,q0,q1,b,fc,first,count,out0,out1,fixed_cid);
        fc+=2;
      } else {
        scan_lookup_chunks_avx512_2q<1>(c,q0,q1,b,fc,first,count,out0,out1,fixed_cid);
        fc+=1;
      }
    }
  }
}
// Scores only the 64-document chunks that overlap [first, first + count); first is aligned to lookup_vector_docs.
__attribute__((target("avx512f,avx512bw")))
inline void scan_fast_lookup_avx512_range_cid(const FastScanCache& c, const FastScanLookupQuery& q,
    size_t first, size_t count, float* out, int fixed_cid) {
  constexpr size_t chunks = lookup_block_docs / lookup_chunk_docs;
  for (size_t b = first / lookup_block_docs; b < (first + count + lookup_block_docs - 1) / lookup_block_docs; ++b) {
    const size_t block_first=b*lookup_block_docs;
    const size_t chunk_begin=std::max(first,block_first)%lookup_block_docs/lookup_chunk_docs;
    const size_t chunk_end=(std::min(first+count,block_first+lookup_block_docs)-block_first+lookup_chunk_docs-1)/lookup_chunk_docs;
    switch (chunk_end-chunk_begin) {
      case chunks: scan_lookup_chunks_avx512<chunks>(c,q,b,0,first,count,out,fixed_cid); break;
      case 3: scan_lookup_chunks_avx512<3>(c,q,b,chunk_begin,first,count,out,fixed_cid); break;
      case 2: scan_lookup_chunks_avx512<2>(c,q,b,chunk_begin,first,count,out,fixed_cid); break;
      default: scan_lookup_chunks_avx512<1>(c,q,b,chunk_begin,first,count,out,fixed_cid); break;
    }
  }
}
inline void scan_fast_lookup_avx512_range(const FastScanCache& c, const FastScanLookupQuery& q,
    size_t first, size_t count, float* out) {
  scan_fast_lookup_avx512_range_cid(c,q,first,count,out,-1);
}

__attribute__((target("avx512f,avx512bw")))
inline void scan_fast_lookup_avx512(const FastScanCache& c, const FastScanLookupQuery& q, float* out) {
  scan_fast_lookup_avx512_range(c,q,0,c.count,out);
}

} // namespace tq::tieredq_detail
