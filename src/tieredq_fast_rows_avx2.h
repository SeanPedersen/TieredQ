// AVX2 decoding of nibble groups into codec rows: 32 documents advance through the ranks together, one byte lane each.
// Rows are identical to read_lookup_codes; only contiguous programs (codes filling the row in rank order) qualify.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define TQ_FAST_ROWS_X86 1
#endif

namespace tq::tieredq_detail::fast_rows {
constexpr size_t decode_lanes=32;

#ifdef TQ_FAST_ROWS_X86
inline bool lane_decoding_supported() {
  static const bool supported=__builtin_cpu_supports("avx2");
  return supported;
}

// Sixteen columns of sixteen documents -> sixteen rows of sixteen bytes.
__attribute__((target("avx2"))) inline void transpose_bytes_16(const uint8_t* columns,size_t column_stride,__m128i* rows) {
  constexpr size_t n=16;
  __m128i from[n],to[n];
  for (size_t i=0;i<n;++i) from[i]=_mm_loadu_si128(reinterpret_cast<const __m128i*>(columns+i*column_stride));
  // Each round interleaves column i with column i + 8; four rounds bring one document's sixteen bytes together.
  for (int round=0;round<4;++round) {
    for (size_t i=0;i<n/2;++i) {
      to[2*i]=_mm_unpacklo_epi8(from[i],from[i+n/2]);
      to[2*i+1]=_mm_unpackhi_epi8(from[i],from[i+n/2]);
    }
    std::copy_n(to,n,from);
  }
  std::copy_n(from,n,rows);
}

// Column-major bytes (columns x decode_lanes) -> `count` rows of `width` bytes; never writes past a row's width.
__attribute__((target("avx2"))) inline void store_rows(const uint8_t* columns,size_t width,size_t count,uint8_t* rows,
                                                       size_t stride) {
  constexpr size_t n=16;
  for (size_t column=0;column<width;column+=n) {
    const size_t bytes=std::min(n,width-column);
    for (size_t half=0;half<count;half+=n) {
      __m128i block[n];
      transpose_bytes_16(columns+column*decode_lanes+half,decode_lanes,block);
      for (size_t i=0;i<std::min(n,count-half);++i) {
        uint8_t* out=rows+(half+i)*stride+column;
        if (bytes==n) _mm_storeu_si128(reinterpret_cast<__m128i*>(out),block[i]);
        else std::memcpy(out,&block[i],bytes);
      }
    }
  }
}

// Byte lanes shift through 16-bit shifts whose bits from the neighbouring byte are masked away.
__attribute__((target("avx2"),always_inline)) inline __m256i shift_bytes_left(__m256i v,uint32_t by) {
  return _mm256_and_si256(_mm256_sll_epi16(v,_mm_cvtsi32_si128(int(by))),_mm256_set1_epi8(char(0xff<<by)));
}
__attribute__((target("avx2"),always_inline)) inline __m256i shift_bytes_right(__m256i v,uint32_t by) {
  return _mm256_and_si256(_mm256_srl_epi16(v,_mm_cvtsi32_si128(int(by))),_mm256_set1_epi8(char(0xff>>by)));
}

// gathered holds pair p of document i at [p * pair_stride + i], with decode_lanes readable documents.
// Program is LookupProgram; every table behind code_of has 16 readable entries.
template<class Program>
__attribute__((target("avx2"))) inline void read_lookup_codes_avx2(const Program& program,const uint8_t* gathered,
    size_t pair_stride,size_t count,std::vector<uint8_t>& columns,uint8_t* rows,size_t stride) {
  constexpr uint32_t byte_bits=8;
  constexpr size_t transpose_width=16;
  const size_t ranks=program.rank_end.size();
  size_t bits=0;
  for (const uint32_t width:program.width) bits+=width;
  const size_t width=(bits+byte_bits-1)/byte_bits;
  columns.resize((width+transpose_width-1)/transpose_width*transpose_width*decode_lanes);
  uint8_t* column=columns.data();
  __m256i pending=_mm256_setzero_si256(); uint32_t filled=0;
  for (size_t rank=0,source=0;rank<ranks;++rank) {
    __m256i part=_mm256_setzero_si256();
    for (const size_t end=program.rank_end[rank];source<end;++source) {
      const auto& s=program.sources[source];
      const auto pair=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(gathered+s.pair*pair_stride));
      const auto field=_mm256_and_si256(_mm256_srl_epi16(pair,_mm_cvtsi32_si128(int(s.shift))),_mm256_set1_epi8(char(s.mask)));
      part=_mm256_or_si256(part,_mm256_sll_epi16(field,_mm_cvtsi32_si128(int(s.part_shift))));
    }
    const auto table=_mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(program.code_of[rank])));
    const auto code=_mm256_shuffle_epi8(table,part);
    pending=_mm256_or_si256(pending,shift_bytes_left(code,filled));
    filled+=program.width[rank];
    if (filled<byte_bits) continue;
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(column),pending);
    column+=decode_lanes; filled-=byte_bits;
    pending=filled ? shift_bytes_right(code,program.width[rank]-filled) : _mm256_setzero_si256();
  }
  if (filled) _mm256_storeu_si256(reinterpret_cast<__m256i*>(column),pending);
  store_rows(columns.data(),width,count,rows,stride);
}
#else
inline bool lane_decoding_supported() { return false; }
template<class Program>
inline void read_lookup_codes_avx2(const Program&,const uint8_t*,size_t,size_t,std::vector<uint8_t>&,uint8_t*,size_t) {}
#endif
} // namespace tq::tieredq_detail::fast_rows
