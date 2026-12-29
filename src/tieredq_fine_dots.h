// Full-width dots of rescoring candidates, eight documents at a time, one vector lane each. A lane adds its ranks in
// the order of the one-document sum with separate multiplies and adds, so every score keeps its exact bits.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define TQ_FINE_DOTS_X86 1
#endif

namespace tq::tieredq_detail {
constexpr size_t fine_dot_lanes=8;

#ifdef TQ_FINE_DOTS_X86
inline bool fine_dot_lanes_supported() {
  static const bool supported=__builtin_cpu_supports("avx2");
  return supported;
}

// Rows of `bytes` bytes -> 32-bit words with word w of lane i at [w * lanes + i], and one zero word past the end so
// a field may read the word after its first.
__attribute__((target("avx2"))) inline void interleave_words(const uint8_t* const* rows,size_t bytes,
                                                             std::vector<uint32_t>& words) {
  constexpr size_t block_bytes=fine_dot_lanes*sizeof(uint32_t);
  const size_t blocks=bytes/block_bytes+1;
  words.resize(blocks*fine_dot_lanes*fine_dot_lanes+fine_dot_lanes);
  std::fill_n(words.end()-fine_dot_lanes,fine_dot_lanes,0u);
  for (size_t block=0;block<blocks;++block) {
    const size_t first=block*block_bytes,live=std::min(block_bytes,bytes-first);
    __m256i r[fine_dot_lanes];
    for (size_t i=0;i<fine_dot_lanes;++i) {
      if (live==block_bytes) { r[i]=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows[i]+first)); continue; }
      alignas(32) uint8_t tail[block_bytes]={};
      if (live) std::memcpy(tail,rows[i]+first,live);
      r[i]=_mm256_load_si256(reinterpret_cast<const __m256i*>(tail));
    }
    __m256i pairs[fine_dot_lanes],quads[fine_dot_lanes];
    for (size_t i=0;i<fine_dot_lanes;i+=2) {
      pairs[i]=_mm256_unpacklo_epi32(r[i],r[i+1]);
      pairs[i+1]=_mm256_unpackhi_epi32(r[i],r[i+1]);
    }
    for (size_t i=0;i<fine_dot_lanes;i+=4) {
      quads[i]=_mm256_unpacklo_epi64(pairs[i],pairs[i+2]);
      quads[i+1]=_mm256_unpackhi_epi64(pairs[i],pairs[i+2]);
      quads[i+2]=_mm256_unpacklo_epi64(pairs[i+1],pairs[i+3]);
      quads[i+3]=_mm256_unpackhi_epi64(pairs[i+1],pairs[i+3]);
    }
    auto* out=reinterpret_cast<__m256i*>(words.data()+block*fine_dot_lanes*fine_dot_lanes);
    for (size_t i=0;i<fine_dot_lanes/2;++i) {
      _mm256_storeu_si256(out+i,_mm256_permute2x128_si256(quads[i],quads[i+4],0x20));
      _mm256_storeu_si256(out+i+fine_dot_lanes/2,_mm256_permute2x128_si256(quads[i],quads[i+4],0x31));
    }
  }
}

__attribute__((target("avx2"),always_inline)) inline __m256i read_field_lanes(const uint32_t* words,uint32_t offset,
                                                                             uint32_t bits,__m256i mask) {
  constexpr uint32_t word_bits=32;
  const uint32_t shift=offset%word_bits;
  const auto* word=reinterpret_cast<const __m256i*>(words+offset/word_bits*fine_dot_lanes);
  auto value=_mm256_srl_epi32(_mm256_loadu_si256(word),_mm_cvtsi32_si128(int(shift)));
  if (shift+bits>word_bits)
    value=_mm256_or_si256(value,_mm256_sll_epi32(_mm256_loadu_si256(word+1),_mm_cvtsi32_si128(int(word_bits-shift))));
  return _mm256_and_si256(value,mask);
}

// Codes -> levels; up to 16 levels come from registers, wider books from gathers.
struct LevelLanes {
  const float* book;
  __m256 low,high;
  uint32_t bits;
};
__attribute__((target("avx2"),always_inline)) inline LevelLanes load_levels(const std::vector<float>& book,uint32_t bits) {
  alignas(32) float first[2*fine_dot_lanes]={};
  std::copy_n(book.data(),std::min(book.size(),2*fine_dot_lanes),first);
  return {book.data(),_mm256_load_ps(first),_mm256_load_ps(first+fine_dot_lanes),bits};
}
__attribute__((target("avx2"),always_inline)) inline __m256 levels_of(const LevelLanes& levels,__m256i code) {
  constexpr uint32_t register_bits=3,two_register_bits=4;
  if (levels.bits<=register_bits) return _mm256_permutevar8x32_ps(levels.low,code);
  if (levels.bits==two_register_bits)
    return _mm256_blendv_ps(_mm256_permutevar8x32_ps(levels.low,code),_mm256_permutevar8x32_ps(levels.high,code),
                            _mm256_castsi256_ps(_mm256_slli_epi32(code,31-register_bits)));
  return _mm256_i32gather_ps(levels.book,code,sizeof(float));
}

// Tiers are FastFine tiers; out receives fine_dot_lanes dots.
template<class Tiers>
__attribute__((target("avx2"))) inline void fine_dots_avx2(const Tiers& tiers,const std::vector<std::vector<float>>& levels,
    const uint8_t* const* prefix_rows,size_t prefix_bytes,const uint8_t* const* fine_rows,size_t fine_bytes,
    const float* weights,float* out) {
  thread_local std::vector<uint32_t> prefix_words,fine_words;
  interleave_words(prefix_rows,prefix_bytes,prefix_words);
  interleave_words(fine_rows,fine_bytes,fine_words);
  const uint32_t* prefix=prefix_words.data(); const uint32_t* fine=fine_words.data();
  auto sum=_mm256_setzero_ps();
  for (const auto& t:tiers) {
    const auto book=load_levels(levels[t.bits],t.bits);
    const auto prefix_mask=_mm256_set1_epi32(int((1u<<t.prefix_bits)-1)),fine_mask=_mm256_set1_epi32(int((1u<<t.fine_bits)-1));
    const auto fine_shift=_mm_cvtsi32_si128(int(t.fine_bits));
    const float* w=weights+t.start;
    for (uint32_t j=0;j<t.dimensions;++j) {
      auto code=_mm256_setzero_si256();
      if (t.prefix_bits)
        code=_mm256_sll_epi32(read_field_lanes(prefix,t.prefix_offset+j*t.prefix_bits,t.prefix_bits,prefix_mask),fine_shift);
      if (t.fine_bits)
        code=_mm256_or_si256(code,read_field_lanes(fine,t.fine_offset+j*t.fine_bits,t.fine_bits,fine_mask));
      sum=_mm256_add_ps(sum,_mm256_mul_ps(_mm256_set1_ps(w[j]),levels_of(book,code)));
    }
  }
  _mm256_storeu_ps(out,sum);
}
#else
inline bool fine_dot_lanes_supported() { return false; }
template<class Tiers>
inline void fine_dots_avx2(const Tiers&,const std::vector<std::vector<float>>&,const uint8_t* const*,size_t,
    const uint8_t* const*,size_t,const float*,float*) {}
#endif
} // namespace tq::tieredq_detail
