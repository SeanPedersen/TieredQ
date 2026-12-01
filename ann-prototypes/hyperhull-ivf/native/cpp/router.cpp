// Combined hull router search (see router.hpp for the scoring model).
#include "router.hpp"

#include <tieredq/tieredq.h>
#include <tieredq/tieredq_blocks.h>
#include <tieredq/tieredq_refinement.h>

#include "tieredq_ivf_assign.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "kernels.hpp"
#include "select.hpp"

namespace hh {

using Clock = std::chrono::steady_clock;
using Scored = std::pair<float, uint32_t>;
constexpr uint32_t kExpandedBit = uint32_t{1} << 31;
constexpr uint32_t kRowMask = kExpandedBit - 1;
constexpr uint32_t kNoRow = std::numeric_limits<uint32_t>::max();  // graph candidate slot without a row

// Per-thread buffers; scores and ids are kept as separate contiguous arrays for the selector.
struct Scratch {
    std::vector<float> basis_strip, zq, residual_q, coarse_score, fine_score, cand_score, refine_score;
    std::vector<float> cand_base, fine_pos_score, expand_base, fine_ref_score;
    std::vector<uint32_t> fine_pos_epoch, fine_cand, fine_ref_pos;
    std::vector<int32_t> fine_idot_hi;
    uint32_t query_epoch = 0;
    float fw_offset = 0.0f, fw_scale = 0.0f;
    std::vector<int8_t> weights, fine_weights;
    std::vector<int32_t> idots, cand_idot;
    std::vector<uint32_t> cand_row, coarse_sel, fine_ids, fine_sel, cand_sel, refine_pos;
    std::vector<uint64_t> mask;  // bitmap for sort_by_bitmap (all zero between uses)
    std::vector<Scored> best;
    std::vector<uint64_t> seen;  // row bitmap for graph expansion (all zero between uses)
    // TieredQ final scoring (when set): the query block's weights (one batched GEMM), a reusable fast-scan scanner
    // and a scratch block the candidates' codes are written into
    std::vector<tq::TieredQQuery> tq_weights;
    std::unique_ptr<tq::TieredQFastBlocks::Scanner> tq_scanner;
    uint64_t tq_scanner_generation = 0;
    std::vector<uint8_t> tq_block;
    std::vector<float> tq_scores;
    std::vector<uint8_t> tq_prefix_rows, tq_suffix_rows;  // refinement: the rescored candidates' codes
    std::vector<tq::TieredQRefinementQuery> tq_refine_queries;
    std::vector<float> sq8_centered;  // SQ8 final scoring: query - lo
    std::vector<std::pair<int64_t, int64_t>> tq_ranges;  // stage-1 TieredQ: selected record ranges  // refinement: the query block's suffix queries
    std::vector<uint32_t> tq_docs;
    std::vector<uint32_t> touched, expand_rows, expand_recs, expand_sel;
    std::vector<float> expand_score;
    std::vector<float> q_f32;  // decoded f16 query block for build_graph
    SelectScratch select;
};

namespace {

constexpr size_t kBlockDims = 64;
constexpr float kInt8Max = 127.0f;
#ifndef HH_PROJ_CHUNK
#define HH_PROJ_CHUNK 256
#endif
constexpr size_t kProjChunkDims = HH_PROJ_CHUNK;  // basis dims per L1-resident strip chunk (16 KB fp32)
#ifndef HH_CELLS_AHEAD
#define HH_CELLS_AHEAD 3
#endif
#ifndef HH_RERANK_AHEAD
#define HH_RERANK_AHEAD 3
#endif
#ifndef HH_RECORDS_AHEAD
#define HH_RECORDS_AHEAD 32
#endif
constexpr size_t kGroupRows = 4;                    // sketch records per kernel call
constexpr size_t kRecordsAhead = HH_RECORDS_AHEAD;  // pass-1 prefetch distance (records, multiple of kGroupRows)
constexpr size_t kRefineAhead = 8;               // pass-2 prefetch distance (suffix records)
constexpr size_t kCellsAhead = HH_CELLS_AHEAD;    // fine-stage prefetch distance (coarse cells)
constexpr size_t kRerankAhead = HH_RERANK_AHEAD;  // exact-rerank prefetch distance (vectors)

Scratch& scratch() {
    thread_local Scratch s;
    return s;
}

uint32_t elapsed_ns(Clock::time_point from, Clock::time_point to, size_t share = 1) {
    return static_cast<uint32_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(to - from).count() / share);
}

struct QueryWeights {
    float scale, offset;  // <z_q, ẑ> ≈ offset + scale · Σ w_d·code_d
};

QueryWeights quantize_query(const float* zq, const float* lo, const float* step, size_t dims, int8_t* w) {
    float max_abs = 0.0f, offset = 0.0f;
    for (size_t d = 0; d < dims; ++d) {
        max_abs = std::max(max_abs, std::abs(zq[d] * step[d]));
        offset += zq[d] * lo[d];
    }
    const float scale = max_abs > 0.0f ? max_abs / kInt8Max : 1.0f;
    for (size_t d = 0; d < dims; ++d) w[d] = static_cast<int8_t>(std::lrintf(zq[d] * step[d] / scale));
    return {scale, offset};
}

void check_dims(size_t dims, const char* what) {
    if (dims == 0 || dims % kBlockDims != 0) throw std::invalid_argument(std::string(what) + " must be a multiple of 64");
}

// 4-bit code of dim d in a legacy packed row (see kernels.hpp for the layout)
inline uint8_t code4_u8(const uint8_t* row, size_t d) {
    const uint8_t byte = row[(d / kBlockDims) * (kBlockDims / 2) + d % (kBlockDims / 2)];
    return static_cast<uint8_t>((d % kBlockDims) < kBlockDims / 2 ? byte & 0x0F : byte >> 4);
}
float code4(const uint8_t* row, size_t d) { return static_cast<float>(code4_u8(row, d)); }

// Split packed 4-bit row (dims >= 128) into 32 B 2-bit MSBs of dims 0..127 + (32 + (dims-128)/2) B
// [32 B 2-bit LSBs of dims 0..127 | 4-bit dims 128..dims-1].
void split_u4_bitplane(const uint8_t* src, size_t dims, uint8_t* dst_hi, uint8_t* dst_suff) {
    uint8_t c[128];
    for (size_t d = 0; d < 128; ++d) c[d] = code4_u8(src, d);
    for (size_t j = 0; j < 32; ++j) {
        dst_hi[j] = static_cast<uint8_t>((c[j] >> 2) | ((c[32 + j] >> 2) << 2) |
                                         ((c[64 + j] >> 2) << 4) | ((c[96 + j] >> 2) << 6));
        dst_suff[j] = static_cast<uint8_t>((c[j] & 3) | ((c[32 + j] & 3) << 2) |
                                           ((c[64 + j] & 3) << 4) | ((c[96 + j] & 3) << 6));
    }
    if (dims > 128) std::memcpy(dst_suff + 32, src + 64, (dims - 128) / 2);
}

// Pass-1 bit-plane scan over 32 B 2-bit MSB rows + 8 B [bias_p1, o_p1] aux using U2Weights128.
struct BitplaneScan {
    const uint8_t* hi_codes;  // 32 B/record
    const float* p1_aux;      // 2 floats/record [bias_p1, o_p1]
    const uint32_t* cand;
    const float* cand_base;   // per-candidate cell_score + offset (residual), or nullptr
    size_t count;
    float base_offset, hi_scale, resid_weight;
    int32_t* idots;
    float* scores;
};

template <bool Residual>
void scan_bitplane_p1(const BitplaneScan& p, const U2Weights128& w) {
    constexpr size_t kHiBytes = 32;
    auto hi_of = [&](size_t i) { return p.hi_codes + static_cast<size_t>(p.cand[i]) * kHiBytes; };
    auto aux_of = [&](size_t i) { return p.p1_aux + static_cast<size_t>(p.cand[i]) * 2; };
    auto pf_group = [&](size_t i) {
        _mm_prefetch(reinterpret_cast<const char*>(hi_of(i)), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(hi_of(i + 2)), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(aux_of(i)), _MM_HINT_T0);
    };
    const __m128 v_offset = _mm_set1_ps(p.base_offset), v_scale = _mm_set1_ps(p.hi_scale), v_rw = _mm_set1_ps(p.resid_weight);
    for (size_t i = 0; i < std::min(kRecordsAhead, p.count); i += kGroupRows) pf_group(i);
    for (size_t i = 0; i < p.count; i += kGroupRows) {
        if (i + kRecordsAhead < p.count) pf_group(i + kRecordsAhead);
        const __m128i idot = w(hi_of(i), hi_of(i + 1), hi_of(i + 2), hi_of(i + 3));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p.idots + i), idot);
        const __m128 aux01 = _mm_loadh_pi(_mm_loadl_pi(_mm_setzero_ps(), reinterpret_cast<const __m64*>(aux_of(i))),
                                          reinterpret_cast<const __m64*>(aux_of(i + 1)));
        const __m128 aux23 = _mm_loadh_pi(_mm_loadl_pi(_mm_setzero_ps(), reinterpret_cast<const __m64*>(aux_of(i + 2))),
                                          reinterpret_cast<const __m64*>(aux_of(i + 3)));
        const __m128 bias = _mm_shuffle_ps(aux01, aux23, _MM_SHUFFLE(2, 0, 2, 0));
        const __m128 resid = _mm_shuffle_ps(aux01, aux23, _MM_SHUFFLE(3, 1, 3, 1));
        const __m128 base = Residual ? _mm_add_ps(bias, _mm_loadu_ps(p.cand_base + i)) : _mm_add_ps(bias, v_offset);
        _mm_storeu_ps(p.scores + i, _mm_fnmadd_ps(v_rw, resid, _mm_fmadd_ps(v_scale, _mm_cvtepi32_ps(idot), base)));
    }
}

// Scalar unpack of dim d in a TieredQ packed row (used only during build_layout chain ordering).
float code_tiered(const uint8_t* row, size_t d, const TieredShape& sh) {
    if (d < sh.n4) {
        const size_t blk = d / 32, loc = d % 32;
        const uint8_t byte = row[blk * 16 + (loc % 16)];
        return static_cast<float>(loc < 16 ? (byte & 0x0F) : (byte >> 4));
    }
    const uint8_t* p = row + sh.n4 / 2;
    size_t r = d - sh.n4;
    if (r < sh.n2) {
        size_t rem2 = sh.n2;
        while (rem2 > 0) {
            const size_t chunk = rem2 >= 128 ? 128 : (rem2 >= 64 ? 64 : 32);
            const size_t q = chunk / 4;
            if (r < chunk) {
                const uint8_t byte = p[r % q];
                return static_cast<float>((byte >> (2 * (r / q))) & 0x03);
            }
            p += q;
            r -= chunk;
            rem2 -= chunk;
        }
    }
    const uint8_t* p1 = row + sh.n4 / 2 + sh.n2 / 4;
    const size_t i1 = d - sh.n4 - sh.n2;
    return static_cast<float>((p1[i1 / 8] >> (i1 % 8)) & 1);
}

template <class Fn>
void dispatch_tiered(const TieredShape& sh, const int8_t* w, Fn&& fn) {
    using Row = const uint8_t*;
    if (sh.n4 == 0 && sh.n2 == 192 && sh.n1 == 64) return fn(TieredWeights<0, 192, 64>(w));
    if (sh.n4 == 32 && sh.n2 == 160 && sh.n1 == 64) return fn(TieredWeights<32, 160, 64>(w));
    if (sh.n4 == 32 && sh.n2 == 128 && sh.n1 == 64) return fn(TieredWeights<32, 128, 64>(w));
    if (sh.n4 == 32 && sh.n2 == 96 && sh.n1 == 128) return fn(TieredWeights<32, 96, 128>(w));
    if (sh.n4 == 64 && sh.n2 == 128 && sh.n1 == 0) return fn(TieredWeights<64, 128, 0>(w));
    if (sh.n4 == 64 && sh.n2 == 64 && sh.n1 == 64) return fn(TieredWeights<64, 64, 64>(w));
    if (sh.n4 == 0 && sh.n2 == 256 && sh.n1 == 0) return fn(TieredWeights<0, 256, 0>(w));
    if (sh.n4 == 96 && sh.n2 == 32 && sh.n1 == 0) return fn(TieredWeights<96, 32, 0>(w));
    if (sh.n4 == 112 && sh.n2 == 0 && sh.n1 == 0) return fn(TieredWeights<112, 0, 0>(w));
    if (sh.n4 == 128 && sh.n2 == 0 && sh.n1 == 0) return fn(TieredWeights<128, 0, 0>(w));
    if (sh.n4 == 64 && sh.n2 == 0 && sh.n1 == 0) return fn(TieredWeights<64, 0, 0>(w));
    fn([&](Row a, Row b, Row c, Row d) { return dot_tiered_4rows(a, b, c, d, w, sh); });
}

// Single-pass scan over 64 B aligned TieredQ records: bytes [0..55] = codes, [56..59] = float bias,
// [60..63] = float resid. One single memory stream (zero separate aux stream, zero pass-2 suffix).
struct TieredScan {
    const uint8_t* records;
    const uint32_t* cand;
    const float* cand_base;  // per-candidate cell_score + offset (residual mode), or nullptr
    size_t count;
    float base_offset, scale, resid_weight;
    float* scores;
};

template <bool Residual, class Dot4>
void scan_tiered(const TieredScan& p, const Dot4 dot4) {
    constexpr size_t kRecBytes = 64, kAuxOff = 56;
    auto rec_of = [&](size_t i) { return p.records + static_cast<size_t>(p.cand[i]) * kRecBytes; };
    const __m128 v_offset = _mm_set1_ps(p.base_offset), v_scale = _mm_set1_ps(p.scale), v_rw = _mm_set1_ps(p.resid_weight);
    for (size_t i = 0; i < std::min(kRecordsAhead, p.count); i += kGroupRows) {
        for (size_t r = 0; r < kGroupRows; ++r) _mm_prefetch(reinterpret_cast<const char*>(rec_of(i + r)), _MM_HINT_T0);
    }
    for (size_t i = 0; i < p.count; i += kGroupRows) {
        if (i + kRecordsAhead < p.count) {
            for (size_t r = 0; r < kGroupRows; ++r) _mm_prefetch(reinterpret_cast<const char*>(rec_of(i + kRecordsAhead + r)), _MM_HINT_T0);
        }
        const uint8_t* r0 = rec_of(i);
        const uint8_t* r1 = rec_of(i + 1);
        const uint8_t* r2 = rec_of(i + 2);
        const uint8_t* r3 = rec_of(i + 3);
        const __m128i idot = dot4(r0, r1, r2, r3);
        // Inline [bias, resid] sit on the exact same 64 B cache line as the codes!
        const __m128 aux01 = _mm_loadh_pi(_mm_loadl_pi(_mm_setzero_ps(), reinterpret_cast<const __m64*>(r0 + kAuxOff)),
                                          reinterpret_cast<const __m64*>(r1 + kAuxOff));
        const __m128 aux23 = _mm_loadh_pi(_mm_loadl_pi(_mm_setzero_ps(), reinterpret_cast<const __m64*>(r2 + kAuxOff)),
                                          reinterpret_cast<const __m64*>(r3 + kAuxOff));
        const __m128 bias = _mm_shuffle_ps(aux01, aux23, _MM_SHUFFLE(2, 0, 2, 0));
        const __m128 resid = _mm_shuffle_ps(aux01, aux23, _MM_SHUFFLE(3, 1, 3, 1));
        const __m128 base = Residual ? _mm_add_ps(bias, _mm_loadu_ps(p.cand_base + i)) : _mm_add_ps(bias, v_offset);
        _mm_storeu_ps(p.scores + i, _mm_fnmadd_ps(v_rw, resid, _mm_fmadd_ps(v_scale, _mm_cvtepi32_ps(idot), base)));
    }
}

// Visit order of one coarse cell's m fine cells: a greedy nearest-neighbour chain over their
// (dequantized) centroids, starting at the one farthest from their mean; empty cells go last.
// Fine cells that are close in space tend to be selected together, so they become one contiguous read.
std::vector<uint32_t> chain_order(const std::vector<float>& centroids, const std::vector<bool>& empty, size_t dims) {
    const size_t m = empty.size();
    std::vector<float> mean(dims, 0.0f);
    size_t n_full = 0;
    for (size_t i = 0; i < m; ++i) {
        if (empty[i]) continue;
        ++n_full;
        for (size_t d = 0; d < dims; ++d) mean[d] += centroids[i * dims + d];
    }
    for (auto& v : mean) v /= static_cast<float>(std::max<size_t>(n_full, 1));
    auto dist = [&](const float* a, const float* b) {
        float sum = 0.0f;
        for (size_t d = 0; d < dims; ++d) sum += (a[d] - b[d]) * (a[d] - b[d]);
        return sum;
    };
    std::vector<uint32_t> order;
    std::vector<bool> used(empty);
    size_t current = m;
    float farthest = -1.0f;
    for (size_t i = 0; i < m; ++i)
        if (!empty[i] && dist(&centroids[i * dims], mean.data()) > farthest)
            farthest = dist(&centroids[i * dims], mean.data()), current = i;
    while (current < m) {
        order.push_back(static_cast<uint32_t>(current));
        used[current] = true;
        size_t next = m;
        float nearest = std::numeric_limits<float>::infinity();
        for (size_t i = 0; i < m; ++i)
            if (!used[i] && dist(&centroids[i * dims], &centroids[current * dims]) < nearest)
                nearest = dist(&centroids[i * dims], &centroids[current * dims]), next = i;
        current = next;
    }
    for (size_t i = 0; i < m; ++i)
        if (empty[i]) order.push_back(static_cast<uint32_t>(i));
    return order;
}

[[maybe_unused]] std::vector<uint32_t> identity_order(size_t n) {  // HH_NO_REORDER A/B builds
    std::vector<uint32_t> order(n);
    for (size_t i = 0; i < n; ++i) order[i] = static_cast<uint32_t>(i);
    return order;
}

// Sorts distinct values < universe ascending via a bitmap (cheaper than a sort for dense selections).
void sort_by_bitmap(std::vector<uint32_t>& values, size_t universe, std::vector<uint64_t>& mask) {
    mask.resize(std::max(mask.size(), (universe + 63) / 64));
    for (const uint32_t v : values) mask[v / 64] |= uint64_t{1} << (v % 64);
    values.clear();
    for (size_t w = 0; w < (universe + 63) / 64; ++w) {
        for (uint64_t bits = mask[w]; bits; bits &= bits - 1) values.push_back(static_cast<uint32_t>(w * 64 + std::countr_zero(bits)));
        mask[w] = 0;
    }
}

// Pass-1 scan over candidate sketch records (count a multiple of kGroupRows): idot and score
// aux[0] + offset + scale·idot - resid_weight·aux[1] of each, 4 records per kernel call across cell boundaries.
struct PrefixScan {
    const uint8_t* codes;
    size_t row_bytes;
    const float* aux;
    size_t aux_floats;
    const uint32_t* cand;
    size_t count;
    float offset, scale, resid_weight;
    int32_t* idots;  // nullptr when single-pass
    float* scores;
};

template <bool SaveIdots, class Dot4>
void scan_prefix(const PrefixScan& p, const Dot4 dot4) {
    auto codes_of = [&](size_t i) { return p.codes + static_cast<size_t>(p.cand[i]) * p.row_bytes; };
    auto aux_of = [&](size_t i) { return p.aux + static_cast<size_t>(p.cand[i]) * p.aux_floats; };
    auto prefetch_group = [&](size_t i) {
        for (size_t r = 0; r < kGroupRows; ++r) prefetch(codes_of(i + r), p.row_bytes);
        _mm_prefetch(reinterpret_cast<const char*>(aux_of(i)), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(aux_of(i + kGroupRows - 1) + p.aux_floats - 1), _MM_HINT_T0);
    };
    const __m128 offset = _mm_set1_ps(p.offset), scale = _mm_set1_ps(p.scale), resid_weight = _mm_set1_ps(p.resid_weight);
    for (size_t i = 0; i < std::min(kRecordsAhead, p.count); i += kGroupRows) prefetch_group(i);
    for (size_t i = 0; i < p.count; i += kGroupRows) {
        if (i + kRecordsAhead < p.count) prefetch_group(i + kRecordsAhead);
        const __m128i idot = dot4(codes_of(i), codes_of(i + 1), codes_of(i + 2), codes_of(i + 3));
        if constexpr (SaveIdots) _mm_storeu_si128(reinterpret_cast<__m128i*>(p.idots + i), idot);
        const __m128 aux01 = _mm_loadh_pi(_mm_loadl_pi(_mm_setzero_ps(), reinterpret_cast<const __m64*>(aux_of(i))),
                                          reinterpret_cast<const __m64*>(aux_of(i + 1)));
        const __m128 aux23 = _mm_loadh_pi(_mm_loadl_pi(_mm_setzero_ps(), reinterpret_cast<const __m64*>(aux_of(i + 2))),
                                          reinterpret_cast<const __m64*>(aux_of(i + 3)));
        const __m128 bias = _mm_shuffle_ps(aux01, aux23, _MM_SHUFFLE(2, 0, 2, 0));
        const __m128 prefix_resid = _mm_shuffle_ps(aux01, aux23, _MM_SHUFFLE(3, 1, 3, 1));
        _mm_storeu_ps(p.scores + i, _mm_fnmadd_ps(resid_weight, prefix_resid, _mm_fmadd_ps(scale, _mm_cvtepi32_ps(idot), _mm_add_ps(bias, offset))));
    }
}

// Exact squared distances of the given vector rows, appended to `out` (DRAM-bound: prefetched ahead).
void append_exact(const float* q, const uint32_t* rows, size_t count, const IndexView& ix, std::vector<Scored>& out) {
    if (ix.vectors_f16 != nullptr) {
        const size_t vector_bytes = ix.dim * sizeof(uint16_t);
        auto vector_of = [&](size_t i) { return ix.vectors_f16 + static_cast<size_t>(rows[i]) * ix.dim; };
        for (size_t i = 0; i < std::min(kRerankAhead, count); ++i) prefetch(vector_of(i), vector_bytes);
        for (size_t i = 0; i < count; ++i) {
            if (i + kRerankAhead < count) prefetch(vector_of(i + kRerankAhead), vector_bytes);
            out.emplace_back(l2sq_f16(q, vector_of(i), ix.dim), rows[i]);
        }
        return;
    }
    const size_t vector_bytes = ix.dim * sizeof(float);
    auto vector_of = [&](size_t i) { return ix.vectors + static_cast<size_t>(rows[i]) * ix.dim; };
    for (size_t i = 0; i < std::min(kRerankAhead, count); ++i) prefetch(vector_of(i), vector_bytes);
    for (size_t i = 0; i < count; ++i) {
        if (i + kRerankAhead < count) prefetch(vector_of(i + kRerankAhead), vector_bytes);
        out.emplace_back(l2sq(q, vector_of(i), ix.dim), rows[i]);
    }
}

// Squared L2 from the query to an SQ8 row: centered[i] = q[i] - lo[i], value - q = step * code - centered.
float l2sq_sq8(const float* centered, const float* step, const uint8_t* code, size_t dim) {
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= dim; i += 16) {
        const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(code + i));
        const __m256 c0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes));
        const __m256 c1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(bytes, 8)));
        const __m256 d0 = _mm256_fmsub_ps(_mm256_loadu_ps(step + i), c0, _mm256_loadu_ps(centered + i));
        const __m256 d1 = _mm256_fmsub_ps(_mm256_loadu_ps(step + i + 8), c1, _mm256_loadu_ps(centered + i + 8));
        acc0 = _mm256_fmadd_ps(d0, d0, acc0);
        acc1 = _mm256_fmadd_ps(d1, d1, acc1);
    }
    const __m256 acc = _mm256_add_ps(acc0, acc1);
    __m128 sum = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
    float total = _mm_cvtss_f32(_mm_add_ss(sum, _mm_shuffle_ps(sum, sum, 1)));
    for (; i < dim; ++i) {
        const float d = step[i] * static_cast<float>(code[i]) - centered[i];
        total += d * d;
    }
    return total;
}

// Runs work(begin, end) over contiguous row ranges on n_threads threads.
template <class Work>
void parallel_rows(size_t n, size_t n_threads, const Work& work) {
    n_threads = std::max<size_t>(1, std::min(n_threads, n));
    std::vector<std::jthread> workers;
    const size_t chunk = (n + n_threads - 1) / n_threads;
    for (size_t t = 0; t < n_threads && t * chunk < n; ++t) workers.emplace_back(work, t * chunk, std::min(n, (t + 1) * chunk));
}

}  // namespace

void Router::build_layout() {
    const size_t m = ix_.fine_per_coarse, n_fine = ix_.n_coarse * m;
    std::vector<float> coarse(ix_.coarse_z, ix_.coarse_z + ix_.n_coarse * ix_.coarse_dims);
    std::vector<bool> coarse_empty(ix_.n_coarse);
    for (size_t c = 0; c < ix_.n_coarse; ++c) coarse_empty[c] = ix_.coarse_offsets[c + 1] == ix_.coarse_offsets[c];
#ifdef HH_NO_REORDER
    coarse_at_ = identity_order(ix_.n_coarse);
#else
    coarse_at_ = chain_order(coarse, coarse_empty, ix_.coarse_dims);
#endif

    fine_at_.resize(n_fine);
    fine_pos_.resize(n_fine);
    const TieredShape fsh{fine_n4_, fine_n2_, fine_n1_};
    const size_t src_fine_bytes = tiered_fine_ ? fsh.bytes() : ix_.fine_dims / 2;
    const size_t fdims = tiered_fine_ ? fsh.dims() : ix_.fine_dims;
    std::vector<float> centroids(m * fdims);
    std::vector<bool> empty(m);
    for (size_t slot = 0; slot < ix_.n_coarse; ++slot) {
        const size_t c = coarse_at_[slot];
        for (size_t i = 0; i < m; ++i) {
            const size_t f = c * m + i;
            empty[i] = ix_.fine_offsets[f + 1] == ix_.fine_offsets[f];
            const uint8_t* src = ix_.fine_codes + f * src_fine_bytes;
            for (size_t d = 0; d < fdims; ++d) {
                const float code = tiered_fine_ ? code_tiered(src, d, fsh) : code4(src, d);
                centroids[i * fdims + d] = ix_.fine_lo[d] + ix_.fine_step[d] * code;
            }
        }
#ifdef HH_NO_REORDER
        const std::vector<uint32_t> order = identity_order(m);
#else
        const std::vector<uint32_t> order = chain_order(centroids, empty, fdims);
#endif
        for (size_t k = 0; k < m; ++k) {
            fine_at_[slot * m + k] = static_cast<uint32_t>(c * m + order[k]);
            fine_pos_[slot * m + order[k]] = static_cast<uint32_t>(slot * m + k);
        }
    }
    record_offsets_.resize(n_fine + 1);
    record_offsets_[0] = 0;
    for (size_t pos = 0; pos < n_fine; ++pos) {
        const uint32_t f = fine_at_[pos];
        record_offsets_[pos + 1] = record_offsets_[pos] + (ix_.fine_offsets[f + 1] - ix_.fine_offsets[f]);
    }
}

Router::Router(const IndexView& index) : ix_(index) {
    if (ix_.vectors == nullptr && ix_.vectors_f16 == nullptr)
        throw std::invalid_argument("vectors or vectors_f16 must be non-null");
    check_dims(ix_.pca_dims, "pca_dims");
    if (ix_.coarse_dims > ix_.pca_dims) throw std::invalid_argument("coarse_dims must not exceed pca_dims");
    if (ix_.coarse_dims % 2 != 0) throw std::invalid_argument("coarse_dims must be even");
    if (ix_.dim % 16 != 0) throw std::invalid_argument("dim must be a multiple of 16");

    fine_n4_ = ix_.fine_n4; fine_n2_ = ix_.fine_n2; fine_n1_ = ix_.fine_n1;
    sketch_n4_ = ix_.sketch_n4; sketch_n2_ = ix_.sketch_n2; sketch_n1_ = ix_.sketch_n1;
    tiered_fine_ = (fine_n4_ + fine_n2_ + fine_n1_) > 0;
    tiered_sketch_ = (sketch_n4_ + sketch_n2_ + sketch_n1_) > 0;
    residual_sketch_ = ix_.residual_sketch;
    bitplane_ = ix_.bitplane;
    if (bitplane_) {
        if (tiered_fine_ || tiered_sketch_) throw std::invalid_argument("bitplane mode uses 4-bit fine/sketch codes");
        if (ix_.pca_dims < kBpPrefixDims || ix_.fine_dims < kBpPrefixDims || ix_.sketch_bits != 4)
            throw std::invalid_argument("bitplane mode requires pca_dims >= 128, fine_dims >= 128, sketch_bits == 4");
    }

    if (tiered_fine_) {
        const TieredShape fsh{fine_n4_, fine_n2_, fine_n1_};
        if (fine_n4_ % 32 != 0 || fine_n2_ % 32 != 0 || fine_n1_ % 32 != 0)
            throw std::invalid_argument("TieredQ fine shape dims must be multiples of 32");
        if (fsh.dims() > ix_.pca_dims) throw std::invalid_argument("fine shape exceeds pca_dims");
        fine_used_ = fsh.dims();
        fine_bytes_ = fsh.bytes();
        fine_blocks_ = 0;
    } else {
        check_dims(ix_.fine_dims, "fine_dims");
        if (ix_.fine_dims > ix_.pca_dims) throw std::invalid_argument("fine_dims must not exceed pca_dims");
        fine_used_ = ix_.fine_used_dims ? ix_.fine_used_dims : ix_.fine_dims;
        check_dims(fine_used_, "fine_used_dims");
        if (fine_used_ > ix_.fine_dims) throw std::invalid_argument("fine_used_dims must not exceed fine_dims");
        fine_bytes_ = fine_used_ / 2;
        fine_blocks_ = fine_used_ / kBlockDims;
    }

    if (tiered_sketch_) {
        const TieredShape ssh{sketch_n4_, sketch_n2_, sketch_n1_};
        if (sketch_n4_ % 32 != 0 || sketch_n2_ % 32 != 0 || sketch_n1_ % 32 != 0)
            throw std::invalid_argument("TieredQ sketch shape dims must be multiples of 32");
        if (ssh.dims() > ix_.pca_dims) throw std::invalid_argument("sketch shape exceeds pca_dims");
        if (ssh.bytes() > kTieredAuxOffset) throw std::invalid_argument("TieredQ sketch codes must fit in 56 bytes");
        sketch_bytes_ = ssh.bytes();
        prefix_dims_ = ssh.dims();
        prefix_bytes_ = sketch_bytes_;
        suffix_bytes_ = 0;
    } else {
        if (ix_.sketch_bits != 2 && ix_.sketch_bits != 4) throw std::invalid_argument("sketch_bits must be 2 or 4");
        if (ix_.sketch_bits == 2 && (ix_.pca_dims / 4) % 32 != 0) throw std::invalid_argument("2-bit sketch needs pca_dims % 128 == 0");
        sketch_bytes_ = ix_.pca_dims * ix_.sketch_bits / 8;
        prefix_dims_ = ix_.prefix_dims ? ix_.prefix_dims : ix_.pca_dims;
        check_dims(prefix_dims_, "prefix_dims");
        if (prefix_dims_ > ix_.pca_dims) throw std::invalid_argument("prefix_dims must not exceed pca_dims");
        if (ix_.sketch_bits == 2 && prefix_dims_ != ix_.pca_dims) throw std::invalid_argument("2-bit sketch has no prefix split");
        prefix_bytes_ = prefix_dims_ * ix_.sketch_bits / 8;
        suffix_bytes_ = sketch_bytes_ - prefix_bytes_;
    }
    coarse_padded_ = (ix_.n_coarse + kCentroidBlock - 1) / kCentroidBlock * kCentroidBlock;

    // transposed basis in strips of kStripOutputs outputs: strip k holds proj[16k + o][d] at [d·16 + o]
    proj_strips_.resize(ix_.pca_dims * ix_.dim);
    std::vector<float> strip(ix_.dim * kStripOutputs);
    for (size_t k = 0; k < ix_.pca_dims / kStripOutputs; ++k) {
        for (size_t d = 0; d < ix_.dim; ++d)
            for (size_t o = 0; o < kStripOutputs; ++o) strip[d * kStripOutputs + o] = ix_.proj[(k * kStripOutputs + o) * ix_.dim + d];
        to_f16(strip.data(), strip.size(), proj_strips_.data() + k * strip.size());
    }

    build_layout();  // all search-side arrays below are indexed by layout slot / pos

    static_assert(kCentroidBlock == kStripOutputs, "coarse blocks are projection strips");
    coarse_blocked_.assign(coarse_padded_ * ix_.coarse_dims, 0.0f);  // padding lanes are never selected
    coarse_norm_.resize(ix_.n_coarse);
    for (size_t slot = 0; slot < ix_.n_coarse; ++slot) {
        const float* centroid = ix_.coarse_z + coarse_at_[slot] * ix_.coarse_dims;
        coarse_norm_[slot] = dot(centroid, centroid, ix_.coarse_dims);
        for (size_t d = 0; d < ix_.coarse_dims; ++d)
            coarse_blocked_[(slot / kCentroidBlock) * kCentroidBlock * ix_.coarse_dims + d * kCentroidBlock + slot % kCentroidBlock] =
                centroid[d];
    }

    // Store fine_codes_, fine_bias_, and fine_rank_bias_ in layout position order pos = slot·m + k.
    // Because fine_at_[slot·m + k] = coarse_at_[slot]·m + order[k], slot's m cells remain contiguous!
    const size_t n_fine = ix_.n_coarse * ix_.fine_per_coarse;
    const size_t src_fine_bytes = tiered_fine_ ? fine_bytes_ : ix_.fine_dims / 2;
    fine_bias_.resize(n_fine);
    fine_rank_bias_.resize(n_fine);
    if (bitplane_) {
        bp_fine_suff_bytes_ = kBpPrefixBytes + (ix_.fine_dims - kBpPrefixDims) / 2;
        bp_fine_hi_.resize(n_fine * kBpPrefixBytes);
        bp_fine_suff_.resize(n_fine * bp_fine_suff_bytes_);
        bp_fine_hi_bias_.resize(n_fine);
        const size_t n_thr = std::max<size_t>(1, std::thread::hardware_concurrency());
        parallel_rows(n_fine, n_thr, [&](size_t b, size_t e) {
            for (size_t pos = b; pos < e; ++pos) {
                const size_t f = fine_at_[pos];
                const uint8_t* src = ix_.fine_codes + f * src_fine_bytes;
                split_u4_bitplane(src, ix_.fine_dims, bp_fine_hi_.data() + pos * kBpPrefixBytes,
                                  bp_fine_suff_.data() + pos * bp_fine_suff_bytes_);
                const bool nonempty = ix_.fine_offsets[f + 1] > ix_.fine_offsets[f];
                float hi_bias = 0.0f;
                if (nonempty) {
                    for (size_t d = 0; d < kBpPrefixDims; ++d) {
                        const float v = (ix_.fine_lo[d] + 1.5f * ix_.fine_step[d]) +
                                        (4.0f * ix_.fine_step[d]) * static_cast<float>(code4_u8(src, d) >> 2);
                        hi_bias += v * v;
                    }
                }
                bp_fine_hi_bias_[pos] = nonempty ? hi_bias : std::numeric_limits<float>::infinity();
                const float bias = ix_.fine_bias[f];
                fine_bias_[pos] = nonempty ? bias : std::numeric_limits<float>::infinity();
                const float rbias = ix_.fine_rank_bias ? ix_.fine_rank_bias[f] : bias;
                fine_rank_bias_[pos] = nonempty ? rbias : std::numeric_limits<float>::infinity();
            }
        });
    } else {
        fine_codes_.resize(n_fine * fine_bytes_);
        for (size_t pos = 0; pos < n_fine; ++pos) {
            const size_t f = fine_at_[pos];
            const uint8_t* src = ix_.fine_codes + f * src_fine_bytes;
            std::memcpy(fine_codes_.data() + pos * fine_bytes_, src, fine_bytes_);
            float bias = ix_.fine_bias[f];
            if (!tiered_fine_ && fine_used_ < ix_.fine_dims) {
                bias = 0.0f;
                for (size_t d = 0; d < fine_used_; ++d) {
                    const float v = ix_.fine_lo[d] + ix_.fine_step[d] * code4(src, d);
                    bias += v * v;
                }
            }
            const bool nonempty = ix_.fine_offsets[f + 1] > ix_.fine_offsets[f];
            fine_bias_[pos] = nonempty ? bias : std::numeric_limits<float>::infinity();
            const float rbias = ix_.fine_rank_bias ? ix_.fine_rank_bias[f] : bias;
            fine_rank_bias_[pos] = nonempty ? rbias : std::numeric_limits<float>::infinity();
        }
    }

    record_row_.resize(ix_.n_vectors);
    row_record_.resize(ix_.n_vectors);
    if (bitplane_) {
        bp_sketch_suff_bytes_ = kBpPrefixBytes + (ix_.pca_dims - kBpPrefixDims) / 2;
        bp_sk_hi_.resize(ix_.n_vectors * kBpPrefixBytes);
        bp_sk_suff_.resize(ix_.n_vectors * bp_sketch_suff_bytes_);
        bp_sk_p1_aux_.resize(ix_.n_vectors * 2);
        bp_sk_full_aux_.resize(ix_.n_vectors * 2);
        if (residual_sketch_) record_pos_.resize(ix_.n_vectors);
        const size_t n_thr = std::max<size_t>(1, std::thread::hardware_concurrency());
        parallel_rows(n_fine, n_thr, [&](size_t pb, size_t pe) {
            float c_hat[kBpPrefixDims];
            for (size_t pos = pb; pos < pe; ++pos) {
                const size_t f = fine_at_[pos];
                const int64_t first_row = ix_.fine_offsets[f];
                const int64_t cnt = record_offsets_[pos + 1] - record_offsets_[pos];
                if (cnt == 0) continue;
                if (residual_sketch_) {
                    const uint8_t* fsrc = ix_.fine_codes + f * src_fine_bytes;
                    for (size_t d = 0; d < kBpPrefixDims; ++d) c_hat[d] = ix_.fine_lo[d] + ix_.fine_step[d] * code4(fsrc, d);
                }
                for (int64_t i = 0; i < cnt; ++i) {
                    const size_t r = static_cast<size_t>(first_row + i), rec = static_cast<size_t>(record_offsets_[pos] + i);
                    record_row_[rec] = static_cast<uint32_t>(r);
                    row_record_[r] = static_cast<uint32_t>(rec);
                    if (residual_sketch_) record_pos_[rec] = static_cast<uint32_t>(pos);
                    const uint8_t* codes = ix_.sketch_codes + r * sketch_bytes_;
                    split_u4_bitplane(codes, ix_.pca_dims, bp_sk_hi_.data() + rec * kBpPrefixBytes,
                                      bp_sk_suff_.data() + rec * bp_sketch_suff_bytes_);
                    float hi_term = 0.0f, suffix_norm2 = 0.0f;
                    for (size_t d = 0; d < kBpPrefixDims; ++d) {
                        const float v = (ix_.sketch_lo[d] + 1.5f * ix_.sketch_step[d]) +
                                        (4.0f * ix_.sketch_step[d]) * static_cast<float>(code4_u8(codes, d) >> 2);
                        hi_term += v * v + (residual_sketch_ ? 2.0f * c_hat[d] * v : 0.0f);
                    }
                    for (size_t d = kBpPrefixDims; d < ix_.pca_dims; ++d) {
                        const float v = ix_.sketch_lo[d] + ix_.sketch_step[d] * code4(codes, d);
                        suffix_norm2 += v * v;
                    }
                    const float resid = ix_.sketch_resid[r];
                    const float o_p1_sq = resid * resid + suffix_norm2;
                    bp_sk_p1_aux_[rec * 2 + 0] = hi_term + o_p1_sq;
                    bp_sk_p1_aux_[rec * 2 + 1] = std::sqrt(o_p1_sq);
                    bp_sk_full_aux_[rec * 2 + 0] = ix_.sketch_bias[r];
                    bp_sk_full_aux_[rec * 2 + 1] = resid;
                }
            }
        });
    } else if (tiered_sketch_) {
        tiered_records_.assign(ix_.n_vectors * kTieredRecordBytes, 0);
        if (residual_sketch_) record_pos_.resize(ix_.n_vectors);
        for (size_t pos = 0; pos < fine_at_.size(); ++pos) {
            const int64_t first_row = ix_.fine_offsets[fine_at_[pos]];
            for (int64_t i = 0; i < record_offsets_[pos + 1] - record_offsets_[pos]; ++i) {
                const size_t r = static_cast<size_t>(first_row + i), rec = static_cast<size_t>(record_offsets_[pos] + i);
                record_row_[rec] = static_cast<uint32_t>(r);
                row_record_[r] = static_cast<uint32_t>(rec);
                if (residual_sketch_) record_pos_[rec] = static_cast<uint32_t>(pos);
                uint8_t* dst = tiered_records_.data() + rec * kTieredRecordBytes;
                std::memcpy(dst, ix_.sketch_codes + r * sketch_bytes_, sketch_bytes_);
                const float aux[2] = {ix_.sketch_bias[r], ix_.sketch_resid[r]};
                std::memcpy(dst + kTieredAuxOffset, aux, sizeof(aux));
            }
        }
    } else {
        prefix_codes_.resize(ix_.n_vectors * prefix_bytes_);
        suffix_codes_.resize(ix_.n_vectors * suffix_bytes_);
        record_aux_.resize(ix_.n_vectors * kAuxFloats);
        for (size_t pos = 0; pos < fine_at_.size(); ++pos) {
            const int64_t first_row = ix_.fine_offsets[fine_at_[pos]];
            for (int64_t i = 0; i < record_offsets_[pos + 1] - record_offsets_[pos]; ++i) {
                const size_t r = static_cast<size_t>(first_row + i), rec = static_cast<size_t>(record_offsets_[pos] + i);
                record_row_[rec] = static_cast<uint32_t>(r);
                row_record_[r] = static_cast<uint32_t>(rec);
                const uint8_t* codes = ix_.sketch_codes + r * sketch_bytes_;
                float suffix_norm2 = 0.0f;
                for (size_t d = prefix_dims_; d < ix_.pca_dims; ++d) {
                    const float v = ix_.sketch_lo[d] + ix_.sketch_step[d] * code4(codes, d);
                    suffix_norm2 += v * v;
                }
                const float resid = ix_.sketch_resid[r];
                float* aux = record_aux_.data() + rec * kAuxFloats;
                aux[0] = ix_.sketch_bias[r], aux[1] = std::sqrt(resid * resid + suffix_norm2), aux[2] = resid;
                std::memcpy(prefix_codes_.data() + rec * prefix_bytes_, codes, prefix_bytes_);
                if (suffix_bytes_ > 0) std::memcpy(suffix_codes_.data() + rec * suffix_bytes_, codes + prefix_bytes_, suffix_bytes_);
            }
        }
    }
}

void Router::route_block(const float* queries, size_t count, Scratch& s, QueryStats* stats) const {
    const IndexView& x = ix_;
    const auto t0 = Clock::now();

    // 1. projection as a GEMM, K-blocked: each kProjChunkDims × 16 piece of a basis strip is converted
    //    to fp32 once per block (L1-resident) and applied to all the block's queries; outputs start at
    //    -proj_offset and accumulate across chunks
    const size_t strip_floats = x.dim * kStripOutputs;
    s.basis_strip.resize(kProjChunkDims * kStripOutputs);
    s.zq.resize(count * x.pca_dims);
    for (size_t j = 0; j < count; ++j)
        for (size_t p = 0; p < x.pca_dims; ++p) s.zq[j * x.pca_dims + p] = -x.proj_offset[p];
    for (size_t k = 0; k < x.pca_dims / kStripOutputs; ++k) {
        float* out = s.zq.data() + k * kStripOutputs;
        for (size_t d0 = 0; d0 < x.dim; d0 += kProjChunkDims) {
            const size_t dims = std::min(kProjChunkDims, x.dim - d0);
            f16_to_f32(proj_strips_.data() + k * strip_floats + d0 * kStripOutputs, dims * kStripOutputs, s.basis_strip.data());
            project_strip_rows(s.basis_strip.data(), dims, queries + d0, x.dim, count, out, x.pca_dims);
        }
    }
    s.residual_q.resize(count);
    for (size_t j = 0; j < count; ++j) {
        const float* zq = s.zq.data() + j * x.pca_dims;
        const float z_norm2 = dot(zq, zq, x.pca_dims);
        s.residual_q[j] = std::sqrt(std::max(l2sq(queries + j * x.dim, x.mean, x.dim) - z_norm2, 0.0f));
    }
    const auto t1 = Clock::now();

    // 2. coarse hull scores ||c||² - 2<z_q, c> (||z_q||² dropped) with the projection GEMM kernel:
    //    each 16-centroid block is a strip, applied to the block's queries kProjQueries at a time
    s.coarse_score.assign(count * coarse_padded_, 0.0f);
    for (size_t first = 0; first < coarse_padded_; first += kCentroidBlock) {
        const float* block = coarse_blocked_.data() + first * x.coarse_dims;
        project_strip_rows(block, x.coarse_dims, s.zq.data(), x.pca_dims, count, s.coarse_score.data() + first, coarse_padded_);
    }
    for (size_t j = 0; j < count; ++j) {
        float* scores = s.coarse_score.data() + j * coarse_padded_;
        for (size_t c = 0; c < x.n_coarse; ++c) scores[c] = coarse_norm_[c] - 2.0f * scores[c];
    }
    const auto t2 = Clock::now();
    for (size_t j = 0; j < count; ++j) {
        stats[j].stage_ns[kProject] = elapsed_ns(t0, t1, count);
        stats[j].stage_ns[kCoarse] = elapsed_ns(t1, t2, count);
    }
}

void Router::set_tieredq(const tq::TieredQ* codec, const tq::TieredQFastBlocks* blocks, const uint8_t* codes,
                         size_t bytes_per_vector) {
    tq_ = codec;
    tq_blocks_ = codec != nullptr ? blocks : nullptr;
    ++tq_generation_;
    tq_codes_ = codec != nullptr ? codes : nullptr;
    tq_bytes_ = codec != nullptr ? bytes_per_vector : 0;
}

void Router::set_refinement(const tq::TieredQRefinement* refinement, const uint8_t* suffix_rows, size_t suffix_bytes) {
    tq_refinement_ = refinement;
    tq_suffix_ = refinement != nullptr ? suffix_rows : nullptr;
    tq_suffix_bytes_ = refinement != nullptr ? suffix_bytes : 0;
}

void Router::refine_final(const float* q, size_t slot, const SearchParams& p, Scratch& s) const {
    const size_t count = std::min(p.tq_refine, s.best.size());
    if (count == 0) return;
    std::partial_sort(s.best.begin(), s.best.begin() + count, s.best.end());
    s.best.resize(count);
    // prefix rows: the candidates' slot rows written into the scratch block and unpacked as encode() rows
    constexpr size_t kSlotRound = 16;
    const size_t capacity = (count + kSlotRound - 1) / kSlotRound * kSlotRound;
    const size_t bytes = tq_blocks_->block_bytes(capacity);
    if (s.tq_block.size() < bytes + tq::TieredQFastBlocks::alignment) s.tq_block.assign(bytes + tq::TieredQFastBlocks::alignment, 0);
    auto* block = reinterpret_cast<uint8_t*>(
        (reinterpret_cast<uintptr_t>(s.tq_block.data()) + tq::TieredQFastBlocks::alignment - 1) &
        ~(uintptr_t{tq::TieredQFastBlocks::alignment} - 1));
    const size_t prefix_bytes = tq_->bytes_per_vector();
    s.tq_suffix_rows.resize(count * tq_suffix_bytes_);
    for (size_t i = 0; i < count; ++i) {
        const size_t row = s.best[i].second & kRowMask;
        tq_blocks_->write_slot_row(block, capacity, i, tq_codes_ + row * tq_bytes_);
        std::memcpy(s.tq_suffix_rows.data() + i * tq_suffix_bytes_, tq_suffix_ + row * tq_suffix_bytes_, tq_suffix_bytes_);
    }
    s.tq_docs.resize(count);
    std::iota(s.tq_docs.begin(), s.tq_docs.end(), 0u);
    s.tq_prefix_rows.resize(count * prefix_bytes);
    tq_blocks_->rows(block, capacity, s.tq_docs.data(), count, s.tq_prefix_rows.data());
    s.tq_scores.resize(count);
    tq_refinement_->score(s.tq_prefix_rows.data(), s.tq_suffix_rows.data(), count, s.tq_refine_queries[slot], s.tq_scores.data());
    tq_->map_scores(q, s.tq_scores.data(), count);
    for (size_t i = 0; i < count; ++i) s.best[i].first = -s.tq_scores[i];
}

void Router::set_tieredq_stage1(const uint8_t* block, const uint8_t* suffix_rows) {
    tq_stage1_block_ = block;
    tq_stage1_suffix_ = block != nullptr ? suffix_rows : nullptr;
}

void Router::finish_tieredq_stage1(const float* q, size_t slot, const SearchParams& p, Scratch& s, float* out_dist,
                                   int64_t* out_ids, QueryStats& stats) const {
    const size_t n = ix_.n_vectors;
    if (s.tq_scanner == nullptr || s.tq_scanner_generation != tq_generation_) {
        s.tq_scanner = std::make_unique<tq::TieredQFastBlocks::Scanner>(tq_blocks_->scanner(s.tq_weights[slot]));
        s.tq_scanner_generation = tq_generation_;
    } else {
        tq_blocks_->reset(*s.tq_scanner, s.tq_weights[slot]);
    }
    // The selected cells (address order) as record ranges, merged into spans aligned to the kernel's chunks: each
    // span is scanned once in place and only its selected records are kept, so a chunk shared by neighbouring
    // cells is scored once.
    s.best.clear();
    const int64_t align = static_cast<int64_t>(tq_blocks_->range_alignment()), rows = static_cast<int64_t>(n);
    s.tq_ranges.clear();
    for (const uint32_t pos : s.fine_sel) {
        const int64_t rb = record_offsets_[pos], re = record_offsets_[pos + 1];
        if (rb == re) continue;
        if (!s.tq_ranges.empty() && s.tq_ranges.back().second == rb) s.tq_ranges.back().second = re;
        else s.tq_ranges.emplace_back(rb, re);
    }
    size_t scanned = 0, processed = 0, spans = 0;
    for (size_t i = 0; i < s.tq_ranges.size();) {
        const int64_t span_begin = s.tq_ranges[i].first / align * align;
        int64_t span_end = std::min(rows, (s.tq_ranges[i].second + align - 1) / align * align);
        size_t j = i + 1;
        for (; j < s.tq_ranges.size() && s.tq_ranges[j].first / align * align <= span_end; ++j)
            span_end = std::min(rows, std::max(span_end, (s.tq_ranges[j].second + align - 1) / align * align));
        const size_t count = static_cast<size_t>(span_end - span_begin);
        s.tq_scores.resize(count);
        s.tq_scanner->score_range(tq_stage1_block_, n, static_cast<size_t>(span_begin), count, s.tq_scores.data());
        for (; i < j; ++i)
            for (int64_t rec = s.tq_ranges[i].first; rec < s.tq_ranges[i].second; ++rec)
                s.best.emplace_back(-s.tq_scores[static_cast<size_t>(rec - span_begin)], static_cast<uint32_t>(rec));
        processed += count;
        ++spans;
    }
    scanned = s.best.size();
    const size_t ranges = spans;
    stats.sketched = static_cast<uint32_t>(scanned);
    stats.stage_ns[kSketch] = 0;
    // best records by prefix score; with a refinement, the best tq_refine are rescored by prefix + suffix
    const bool refine = tq_refinement_ != nullptr && p.tq_refine > 0 && slot < s.tq_refine_queries.size();
    const size_t keep = std::min(s.best.size(), refine ? std::max(p.tq_refine, p.k) : p.k);
    std::partial_sort(s.best.begin(), s.best.begin() + keep, s.best.end());
    s.best.resize(keep);
    if (refine) {
        const size_t prefix_bytes = tq_->bytes_per_vector();
        s.tq_docs.resize(keep);
        s.tq_prefix_rows.resize(keep * prefix_bytes);
        s.tq_suffix_rows.resize(keep * tq_suffix_bytes_);
        for (size_t i = 0; i < keep; ++i) {
            s.tq_docs[i] = s.best[i].second;
            std::memcpy(s.tq_suffix_rows.data() + i * tq_suffix_bytes_, tq_stage1_suffix_ + size_t{s.best[i].second} * tq_suffix_bytes_,
                        tq_suffix_bytes_);
        }
        tq_blocks_->rows(tq_stage1_block_, n, s.tq_docs.data(), keep, s.tq_prefix_rows.data());
        s.tq_scores.resize(keep);
        tq_refinement_->score(s.tq_prefix_rows.data(), s.tq_suffix_rows.data(), keep, s.tq_refine_queries[slot], s.tq_scores.data());
        for (size_t i = 0; i < keep; ++i) s.best[i].first = -s.tq_scores[i];
    }
    const size_t n_out = std::min(p.k, s.best.size());
    std::partial_sort(s.best.begin(), s.best.begin() + n_out, s.best.end());
    s.tq_scores.resize(n_out);
    for (size_t i = 0; i < n_out; ++i) s.tq_scores[i] = -s.best[i].first;
    tq_->map_scores(q, s.tq_scores.data(), n_out);  // L2: -|q - x|²
    for (size_t i = 0; i < p.k; ++i) {
        const uint32_t row = i < n_out ? record_row_[s.best[i].second] : 0;
        out_dist[i] = i < n_out ? -s.tq_scores[i] : std::numeric_limits<float>::infinity();
        out_ids[i] = i >= n_out ? -1 : p.rows ? static_cast<int64_t>(row) : ix_.ids[row];
    }
    stats.reranked = static_cast<uint32_t>(ranges);  // stage-1 ops: scanned ranges, and documents processed
    stats.expanded = static_cast<uint32_t>(processed);
}

void Router::set_sq8(const uint8_t* codes, const float* lo, const float* step) {
    sq8_codes_ = codes;
    sq8_lo_ = codes != nullptr ? lo : nullptr;
    sq8_step_ = codes != nullptr ? step : nullptr;
}

void Router::append_final(const float* q, const uint32_t* rows, size_t count, Scratch& s) const {
    if (tq_ == nullptr && sq8_codes_ != nullptr) {
        const size_t dim = ix_.dim;
        s.sq8_centered.resize(dim);
        for (size_t i = 0; i < dim; ++i) s.sq8_centered[i] = q[i] - sq8_lo_[i];
        auto code_of = [&](size_t i) { return sq8_codes_ + static_cast<size_t>(rows[i]) * dim; };
        for (size_t i = 0; i < std::min(kRerankAhead, count); ++i) prefetch(code_of(i), dim);
        for (size_t i = 0; i < count; ++i) {
            if (i + kRerankAhead < count) prefetch(code_of(i + kRerankAhead), dim);
            s.best.emplace_back(l2sq_sq8(s.sq8_centered.data(), sq8_step_, code_of(i), dim), rows[i]);
        }
        return;
    }
    if (tq_ == nullptr || s.tq_weights.empty()) return append_exact(q, rows, count, ix_, s.best);
    constexpr size_t kSlotRound = 16;
    const size_t capacity = (count + kSlotRound - 1) / kSlotRound * kSlotRound;
    const size_t bytes = tq_blocks_->block_bytes(capacity);
    if (s.tq_block.size() < bytes + tq::TieredQFastBlocks::alignment) s.tq_block.assign(bytes + tq::TieredQFastBlocks::alignment, 0);
    auto* block = reinterpret_cast<uint8_t*>(
        (reinterpret_cast<uintptr_t>(s.tq_block.data()) + tq::TieredQFastBlocks::alignment - 1) &
        ~(uintptr_t{tq::TieredQFastBlocks::alignment} - 1));
    // every live slot is overwritten; padding slots keep earlier candidates' bytes and their scores are dropped
    for (size_t i = 0; i < count; ++i)
        tq_blocks_->write_slot_row(block, capacity, i, tq_codes_ + static_cast<size_t>(rows[i]) * tq_bytes_);
    s.tq_scores.resize(count);
    s.tq_scanner->score(block, capacity, count, s.tq_scores.data());
    tq_->map_scores(q, s.tq_scores.data(), count);  // L2: -|q - x|²
    for (size_t i = 0; i < count; ++i) s.best.emplace_back(-s.tq_scores[i], rows[i]);
}

void Router::finish_query(const float* q, size_t slot, const SearchParams& p, Scratch& s, float* out_dist,
                          int64_t* out_ids, QueryStats& stats) const {
    const IndexView& x = ix_;
    const float* zq = s.zq.data() + slot * x.pca_dims;
    auto mark = Clock::now();
    auto lap = [&](Stage stage) {
        const auto now = Clock::now();
        stats.stage_ns[stage] += elapsed_ns(mark, now);
        mark = now;
    };
    stats.stage_ns[kFine] = stats.stage_ns[kSketch] = stats.stage_ns[kRefine] = stats.stage_ns[kRerank] = stats.stage_ns[kExpand] = 0;

    // coarse shortlist (its selection is counted in the coarse stage)
    select_smallest(s.coarse_score.data() + slot * coarse_padded_, nullptr, x.n_coarse, p.shortlist, s.coarse_sel, s.select);
    sort_by_bitmap(s.coarse_sel, x.n_coarse, s.mask);  // fine codes in address order (neighbouring slots adjoin)
    const size_t n_short = s.coarse_sel.size();
    lap(kCoarse);

    // 3. fine hull: F best fine cells of the shortlist
    s.fine_weights.resize(x.pca_dims);
    const QueryWeights fw = quantize_query(zq, x.fine_lo, x.fine_step, fine_used_, s.fine_weights.data());
    s.fw_offset = fw.offset;
    s.fw_scale = fw.scale;
    const size_t m = x.fine_per_coarse;
    const size_t n_fine = fine_bias_.size();
    if (residual_sketch_) {
        if (s.fine_pos_score.size() < n_fine) {
            s.fine_pos_score.resize(n_fine);
            s.fine_pos_epoch.assign(n_fine, 0);
        }
        if (++s.query_epoch == 0) {
            std::fill(s.fine_pos_epoch.begin(), s.fine_pos_epoch.end(), 0);
            s.query_epoch = 1;
        }
    }
    const uint32_t epoch = s.query_epoch;
    const size_t n_fine_short = n_short * m;
    s.fine_score.resize(n_fine_short);
    s.fine_ids.resize(n_fine_short);
    s.idots.resize(std::max(m, s.idots.size()));
    const float fw_neg2_offset = -2.0f * fw.offset;
    const float fw_neg2_scale = -2.0f * fw.scale;

    if (bitplane_) {
        // 2-stage bit-plane fine: pass 1 scans 32 B 2-bit MSBs (dims 0..127) with U2Weights128;
        // pass 2 completes exact 4-bit PCA-256 + beta*r^2 on top M fine survivors.
        const U2Weights128 fw_u2(s.fine_weights.data());
        float fw_hi_offset = 0.0f;
        for (size_t d = 0; d < kBpPrefixDims; ++d) fw_hi_offset += zq[d] * (x.fine_lo[d] + 1.5f * x.fine_step[d]);
        const float hi_off = -2.0f * fw_hi_offset;
        const float hi_scale = -8.0f * fw.scale;
        const size_t cell_hi_bytes = m * kBpPrefixBytes;
        s.fine_idot_hi.resize(n_fine_short);
        for (size_t i = 0; i < std::min(kCellsAhead, n_short); ++i)
            prefetch(bp_fine_hi_.data() + s.coarse_sel[i] * cell_hi_bytes, cell_hi_bytes);
        for (size_t i = 0; i < n_short; ++i) {
            if (i + kCellsAhead < n_short) {
                const size_t ahead = s.coarse_sel[i + kCellsAhead];
                prefetch(bp_fine_hi_.data() + ahead * cell_hi_bytes, cell_hi_bytes);
                prefetch(bp_fine_hi_bias_.data() + ahead * m, m * sizeof(float));
            }
            const size_t first = s.coarse_sel[i] * m;
            const uint8_t* codes = bp_fine_hi_.data() + first * kBpPrefixBytes;
            int32_t* out_id = s.fine_idot_hi.data() + i * m;
            size_t r = 0;
            for (; r + 4 <= m; r += 4) {
                const uint8_t* row = codes + r * kBpPrefixBytes;
                _mm_storeu_si128(reinterpret_cast<__m128i*>(out_id + r),
                                 fw_u2(row, row + kBpPrefixBytes, row + 2 * kBpPrefixBytes, row + 3 * kBpPrefixBytes));
            }
            for (; r < m; ++r) out_id[r] = fw_u2.dot1(codes + r * kBpPrefixBytes);
            const float* hbias = bp_fine_hi_bias_.data() + first;
            float* out = s.fine_score.data() + i * m;
            uint32_t* out_ids = s.fine_ids.data() + i * m;
            for (size_t j = 0; j < m; ++j) {
                out[j] = hbias[j] + hi_off + hi_scale * static_cast<float>(out_id[j]);
                out_ids[j] = static_cast<uint32_t>(first + j);
            }
        }
        // Keep top M candidates for exact 4-bit PCA-256 refinement (4-row SIMD)
        const size_t fine_keep = std::min(n_fine_short, p.fine_cells * 8 / 5 + 96);
        if (fine_keep < n_fine_short) {
            select_about(s.fine_score.data(), nullptr, n_fine_short, fine_keep, s.fine_cand, s.select);
        } else {
            s.fine_cand.resize(n_fine_short);
            std::iota(s.fine_cand.begin(), s.fine_cand.end(), uint32_t{0});
        }
        const size_t n_fk = s.fine_cand.size();
        const size_t n_fk_pad = (n_fk + kGroupRows - 1) / kGroupRows * kGroupRows;
        if (n_fk > 0) s.fine_cand.resize(n_fk_pad, s.fine_cand.back());
        const size_t fine_suff_blocks = (x.fine_dims - kBpPrefixDims) / kBlockDims;
        const int8_t* fine_suff_w = s.fine_weights.data() + kBpPrefixDims;
        s.fine_ref_score.resize(n_fk_pad);
        s.fine_ref_pos.resize(n_fk_pad);
        for (size_t k = 0; k < n_fk_pad; ++k) s.fine_ref_pos[k] = s.fine_ids[s.fine_cand[k]];
        auto suff_of = [&](size_t k) {
            return bp_fine_suff_.data() + static_cast<size_t>(s.fine_ref_pos[k]) * bp_fine_suff_bytes_;
        };
        constexpr size_t kFineRefAhead = 12;
        for (size_t k = 0; k < std::min(kFineRefAhead, n_fk_pad); ++k) prefetch(suff_of(k), bp_fine_suff_bytes_);
        auto score_fine_ref = [&](const auto& dot_suff4) {
            for (size_t k = 0; k < n_fk_pad; k += kGroupRows) {
                if (k + kFineRefAhead < n_fk_pad) {
                    for (size_t r = 0; r < kGroupRows && k + kFineRefAhead + r < n_fk_pad; ++r)
                        prefetch(suff_of(k + kFineRefAhead + r), bp_fine_suff_bytes_);
                }
                const uint32_t c0 = s.fine_cand[k], c1 = s.fine_cand[k + 1], c2 = s.fine_cand[k + 2], c3 = s.fine_cand[k + 3];
                const uint32_t p0 = s.fine_ref_pos[k], p1 = s.fine_ref_pos[k + 1], p2 = s.fine_ref_pos[k + 2], p3 = s.fine_ref_pos[k + 3];
                const uint8_t* sf0 = bp_fine_suff_.data() + static_cast<size_t>(p0) * bp_fine_suff_bytes_;
                const uint8_t* sf1 = bp_fine_suff_.data() + static_cast<size_t>(p1) * bp_fine_suff_bytes_;
                const uint8_t* sf2 = bp_fine_suff_.data() + static_cast<size_t>(p2) * bp_fine_suff_bytes_;
                const uint8_t* sf3 = bp_fine_suff_.data() + static_cast<size_t>(p3) * bp_fine_suff_bytes_;
                const __m128i hi = _mm_set_epi32(s.fine_idot_hi[c3], s.fine_idot_hi[c2], s.fine_idot_hi[c1], s.fine_idot_hi[c0]);
                __m128i idot = _mm_add_epi32(_mm_slli_epi32(hi, 2), fw_u2(sf0, sf1, sf2, sf3));
                if (fine_suff_blocks > 0)
                    idot = _mm_add_epi32(idot, dot_suff4(sf0 + kBpPrefixBytes, sf1 + kBpPrefixBytes, sf2 + kBpPrefixBytes, sf3 + kBpPrefixBytes));
                alignas(16) int32_t ids4[4];
                _mm_store_si128(reinterpret_cast<__m128i*>(ids4), idot);
                const uint32_t ps[4] = {p0, p1, p2, p3};
                for (size_t r = 0; r < 4; ++r) {
                    const float dot_term = fw_neg2_offset + fw_neg2_scale * static_cast<float>(ids4[r]);
                    if (residual_sketch_) {
                        s.fine_pos_score[ps[r]] = fine_bias_[ps[r]] + dot_term;
                        s.fine_pos_epoch[ps[r]] = epoch;
                    }
                    s.fine_ref_score[k + r] = fine_rank_bias_[ps[r]] + dot_term;
                }
            }
        };
        using Row = const uint8_t*;
        if (fine_suff_blocks == 2)
            score_fine_ref(U4Weights<2>(fine_suff_w));
        else
            score_fine_ref([&](Row a, Row b, Row c, Row d) { return dot_u4_s8_4rows(a, b, c, d, fine_suff_w, fine_suff_blocks); });
        select_smallest(s.fine_ref_score.data(), s.fine_ref_pos.data(), n_fk, p.fine_cells, s.fine_sel, s.select);
        sort_by_bitmap(s.fine_sel, fine_bias_.size(), s.mask);
        lap(kFine);
    } else {
        const size_t coarse_cell_bytes = m * fine_bytes_;
        for (size_t i = 0; i < std::min(kCellsAhead, n_short); ++i)
            prefetch(fine_codes_.data() + s.coarse_sel[i] * coarse_cell_bytes, coarse_cell_bytes);
        const TieredShape fine_sh{fine_n4_, fine_n2_, fine_n1_};
        auto run_fine_loop = [&](const auto& score_rows) {
            for (size_t i = 0; i < n_short; ++i) {
                if (i + kCellsAhead < n_short) {
                    const size_t ahead = s.coarse_sel[i + kCellsAhead];
                    prefetch(fine_codes_.data() + ahead * coarse_cell_bytes, coarse_cell_bytes);
                    prefetch(fine_rank_bias_.data() + ahead * m, m * sizeof(float));
                    if (residual_sketch_) prefetch(fine_bias_.data() + ahead * m, m * sizeof(float));
                }
                const size_t first = s.coarse_sel[i] * m;
                score_rows(fine_codes_.data() + first * fine_bytes_, m, s.idots.data());
                const float* rbias = fine_rank_bias_.data() + first;
                const float* raw_bias = fine_bias_.data() + first;
                float* out = s.fine_score.data() + i * m;
                uint32_t* out_ids = s.fine_ids.data() + i * m;
                if (residual_sketch_) {
                    float* pos_sc = s.fine_pos_score.data() + first;
                    uint32_t* pos_ep = s.fine_pos_epoch.data() + first;
                    for (size_t j = 0; j < m; ++j) {
                        const float dot_term = fw_neg2_offset + fw_neg2_scale * static_cast<float>(s.idots[j]);
                        pos_sc[j] = raw_bias[j] + dot_term;
                        pos_ep[j] = epoch;
                        out[j] = rbias[j] + dot_term;
                        out_ids[j] = static_cast<uint32_t>(first + j);
                    }
                } else {
                    for (size_t j = 0; j < m; ++j) {
                        out[j] = rbias[j] + fw_neg2_offset + fw_neg2_scale * static_cast<float>(s.idots[j]);
                        out_ids[j] = static_cast<uint32_t>(first + j);
                    }
                }
            }
        };
        if (tiered_fine_) {
            dispatch_tiered(fine_sh, s.fine_weights.data(), [&](const auto& dot4) {
                run_fine_loop([&](const uint8_t* codes, size_t cnt, int32_t* out_dots) {
                    size_t r = 0;
                    for (; r + 4 <= cnt; r += 4) {
                        const uint8_t* row = codes + r * fine_bytes_;
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_dots + r),
                                         dot4(row, row + fine_bytes_, row + 2 * fine_bytes_, row + 3 * fine_bytes_));
                    }
                    for (; r < cnt; ++r) out_dots[r] = dot_tiered_row(codes + r * fine_bytes_, s.fine_weights.data(), fine_sh);
                });
            });
        } else {
            run_fine_loop([&](const uint8_t* codes, size_t cnt, int32_t* out_dots) {
                dot_u4_s8_rows(codes, cnt, fine_bytes_, s.fine_weights.data(), fine_blocks_, out_dots);
            });
        }
        // selected layout positions, in address order
        select_about(s.fine_score.data(), s.fine_ids.data(), s.fine_score.size(), p.fine_cells, s.fine_sel, s.select);
        sort_by_bitmap(s.fine_sel, fine_bias_.size(), s.mask);
        lap(kFine);
    }

    if (tq_stage1_block_ != nullptr && slot < s.tq_weights.size()) {
        finish_tieredq_stage1(q, slot, p, s, out_dist, out_ids, stats);
        lap(kRerank);
        return;
    }

    // 4. member sketch
    s.weights.resize(x.pca_dims);
    const size_t sketch_dims = tiered_sketch_ ? (sketch_n4_ + sketch_n2_ + sketch_n1_) : x.pca_dims;
    const QueryWeights sw = quantize_query(zq, x.sketch_lo, x.sketch_step, sketch_dims, s.weights.data());
    const float resid_q = s.residual_q[slot];
    const float score_scale = -2.0f * sw.scale;
    const float full_score_offset = -2.0f * sw.offset;
    const float resid_weight = 2.0f * x.gamma * resid_q;
    const int8_t* weights = s.weights.data();

    size_t n_cand = 0;
    if (bitplane_) {
        // Bit-plane nested TieredQ sketch: pass 1 streams 32 B 2-bit MSBs + 8 B aux (40 B/vec = -47% DRAM);
        // pass 2 completes exact 4-bit clipped PCA-256 on top R survivors.
        const U2Weights128 sw_u2(weights);
        float hi_offset = 0.0f, suffix_norm2 = 0.0f;
        for (size_t d = 0; d < kBpPrefixDims; ++d) hi_offset += zq[d] * (x.sketch_lo[d] + 1.5f * x.sketch_step[d]);
        for (size_t d = kBpPrefixDims; d < x.pca_dims; ++d) suffix_norm2 += zq[d] * zq[d];
        const float p1_offset = -2.0f * hi_offset;
        const float p1_scale = -8.0f * sw.scale;
        const float p1_rw = 2.0f * x.gamma * std::sqrt(resid_q * resid_q + suffix_norm2);

        s.cand_row.clear();
        if (residual_sketch_) s.cand_base.clear();
        for (const uint32_t pos : s.fine_sel) {
            const int64_t rb = record_offsets_[pos], re = record_offsets_[pos + 1];
            if (rb == re) continue;
            const size_t len = static_cast<size_t>(re - rb);
            const size_t at = s.cand_row.size();
            s.cand_row.resize(at + len);
            std::iota(s.cand_row.begin() + static_cast<std::ptrdiff_t>(at), s.cand_row.end(), static_cast<uint32_t>(rb));
            if (residual_sketch_) s.cand_base.resize(at + len, s.fine_pos_score[pos] + p1_offset);
        }
        n_cand = s.cand_row.size();
        const size_t n_padded = (n_cand + kGroupRows - 1) / kGroupRows * kGroupRows;
        if (n_cand > 0) {
            s.cand_row.resize(n_padded, s.cand_row.back());
            if (residual_sketch_) s.cand_base.resize(n_padded, s.cand_base.back());
        }
        s.cand_score.resize(n_padded);
        s.cand_idot.resize(n_padded);
        const BitplaneScan bscan{bp_sk_hi_.data(), bp_sk_p1_aux_.data(), s.cand_row.data(),
                                 residual_sketch_ ? s.cand_base.data() : nullptr,
                                 n_padded, p1_offset, p1_scale, p1_rw, s.cand_idot.data(), s.cand_score.data()};
        if (residual_sketch_)
            scan_bitplane_p1<true>(bscan, sw_u2);
        else
            scan_bitplane_p1<false>(bscan, sw_u2);
        const size_t n_ref_target = p.refine > 0 ? std::max(p.refine, p.rerank) : p.rerank;
        select_smallest(s.cand_score.data(), nullptr, n_cand, n_ref_target, s.cand_sel, s.select);
        lap(kSketch);

        // Pass 2: complete exact 4-bit clipped PCA-256 score on top R survivors (4-row SIMD)
        if (p.refine > 0 && s.cand_sel.size() > p.rerank) {
            const size_t n_keep = s.cand_sel.size();
            const size_t n_keep_pad = (n_keep + kGroupRows - 1) / kGroupRows * kGroupRows;
            const size_t sk_suff_blocks = (x.pca_dims - kBpPrefixDims) / kBlockDims;
            const int8_t* sk_suff_w = weights + kBpPrefixDims;
            s.refine_pos.assign(s.cand_sel.begin(), s.cand_sel.end());
            if (n_keep > 0) s.refine_pos.resize(n_keep_pad, s.refine_pos.back());
            s.refine_score.resize(n_keep_pad);
            auto rec_of = [&](size_t i) { return static_cast<size_t>(s.cand_row[s.refine_pos[i]]); };
            auto suff_of = [&](size_t i) { return bp_sk_suff_.data() + rec_of(i) * bp_sketch_suff_bytes_; };
            constexpr size_t kSkRefAhead = 12;
            for (size_t i = 0; i < std::min(kSkRefAhead, n_keep_pad); ++i) {
                prefetch(suff_of(i), bp_sketch_suff_bytes_);
                _mm_prefetch(reinterpret_cast<const char*>(bp_sk_full_aux_.data() + rec_of(i) * 2), _MM_HINT_T0);
            }
            const __m128 v_scale = _mm_set1_ps(score_scale), v_rw = _mm_set1_ps(resid_weight), v_foff = _mm_set1_ps(full_score_offset);
            auto score_sk_ref = [&](const auto& dot_suff4) {
                for (size_t i = 0; i < n_keep_pad; i += kGroupRows) {
                    if (i + kSkRefAhead < n_keep_pad) {
                        for (size_t r = 0; r < kGroupRows && i + kSkRefAhead + r < n_keep_pad; ++r) {
                            prefetch(suff_of(i + kSkRefAhead + r), bp_sketch_suff_bytes_);
                            _mm_prefetch(reinterpret_cast<const char*>(bp_sk_full_aux_.data() + rec_of(i + kSkRefAhead + r) * 2), _MM_HINT_T0);
                        }
                    }
                    const size_t r0 = rec_of(i), r1 = rec_of(i + 1), r2 = rec_of(i + 2), r3 = rec_of(i + 3);
                    const uint8_t* sf0 = bp_sk_suff_.data() + r0 * bp_sketch_suff_bytes_;
                    const uint8_t* sf1 = bp_sk_suff_.data() + r1 * bp_sketch_suff_bytes_;
                    const uint8_t* sf2 = bp_sk_suff_.data() + r2 * bp_sketch_suff_bytes_;
                    const uint8_t* sf3 = bp_sk_suff_.data() + r3 * bp_sketch_suff_bytes_;
                    const __m128i hi = _mm_set_epi32(s.cand_idot[s.refine_pos[i + 3]], s.cand_idot[s.refine_pos[i + 2]],
                                                     s.cand_idot[s.refine_pos[i + 1]], s.cand_idot[s.refine_pos[i]]);
                    __m128i idot = _mm_add_epi32(_mm_slli_epi32(hi, 2), sw_u2(sf0, sf1, sf2, sf3));
                    if (sk_suff_blocks > 0)
                        idot = _mm_add_epi32(idot, dot_suff4(sf0 + kBpPrefixBytes, sf1 + kBpPrefixBytes, sf2 + kBpPrefixBytes, sf3 + kBpPrefixBytes));
                    const float* a0 = bp_sk_full_aux_.data() + r0 * 2;
                    const float* a1 = bp_sk_full_aux_.data() + r1 * 2;
                    const float* a2 = bp_sk_full_aux_.data() + r2 * 2;
                    const float* a3 = bp_sk_full_aux_.data() + r3 * 2;
                    const __m128 bias = _mm_set_ps(a3[0], a2[0], a1[0], a0[0]);
                    const __m128 resid = _mm_set_ps(a3[1], a2[1], a1[1], a0[1]);
                    __m128 base = _mm_add_ps(bias, v_foff);
                    if (residual_sketch_) {
                        const __m128 cell = _mm_set_ps(s.fine_pos_score[record_pos_[r3]], s.fine_pos_score[record_pos_[r2]],
                                                       s.fine_pos_score[record_pos_[r1]], s.fine_pos_score[record_pos_[r0]]);
                        base = _mm_add_ps(base, cell);
                    }
                    _mm_storeu_ps(s.refine_score.data() + i,
                                  _mm_fnmadd_ps(v_rw, resid, _mm_fmadd_ps(v_scale, _mm_cvtepi32_ps(idot), base)));
                }
            };
            using Row = const uint8_t*;
            if (sk_suff_blocks == 2)
                score_sk_ref(U4Weights<2>(sk_suff_w));
            else
                score_sk_ref([&](Row a, Row b, Row c, Row d) { return dot_u4_s8_4rows(a, b, c, d, sk_suff_w, sk_suff_blocks); });
            select_smallest(s.refine_score.data(), s.refine_pos.data(), n_keep, p.rerank, s.cand_sel, s.select);
        }
        for (auto& c : s.cand_sel) c = record_row_[s.cand_row[c]];
        lap(kRefine);
    } else if (tiered_sketch_) {
        // Single-pass 64 B inline-aux TieredQ sketch (one memory stream, zero pass-2 suffix).
        s.cand_row.clear();
        if (residual_sketch_) s.cand_base.clear();
        for (const uint32_t pos : s.fine_sel) {
            const int64_t rb = record_offsets_[pos], re = record_offsets_[pos + 1];
            if (rb == re) continue;
            const size_t len = static_cast<size_t>(re - rb);
            const size_t at = s.cand_row.size();
            s.cand_row.resize(at + len);
            std::iota(s.cand_row.begin() + static_cast<std::ptrdiff_t>(at), s.cand_row.end(), static_cast<uint32_t>(rb));
            if (residual_sketch_) {
                s.cand_base.resize(at + len, s.fine_pos_score[pos] + full_score_offset);
            }
        }
        n_cand = s.cand_row.size();
        const size_t n_padded = (n_cand + kGroupRows - 1) / kGroupRows * kGroupRows;
        if (n_cand > 0) {
            s.cand_row.resize(n_padded, s.cand_row.back());
            if (residual_sketch_) s.cand_base.resize(n_padded, s.cand_base.back());
        }
        s.cand_score.resize(n_padded);
        const TieredShape sk_sh{sketch_n4_, sketch_n2_, sketch_n1_};
        const TieredScan tscan{tiered_records_.data(), s.cand_row.data(),
                               residual_sketch_ ? s.cand_base.data() : nullptr,
                               n_padded, full_score_offset, score_scale, resid_weight, s.cand_score.data()};
        dispatch_tiered(sk_sh, weights, [&](const auto& dot4) {
            if (residual_sketch_)
                scan_tiered<true>(tscan, dot4);
            else
                scan_tiered<false>(tscan, dot4);
        });
        select_smallest(s.cand_score.data(), nullptr, n_cand, p.rerank, s.cand_sel, s.select);
        for (auto& c : s.cand_sel) c = record_row_[s.cand_row[c]];
        lap(kSketch);
    } else {
        // Legacy 2-pass sketch path
        s.cand_row.clear();
        int64_t span_begin = 0, span_end = -1;
        auto flush_span = [&] {
            if (span_end <= span_begin) return;
            const size_t at = s.cand_row.size();
            s.cand_row.resize(at + static_cast<size_t>(span_end - span_begin));
            std::iota(s.cand_row.begin() + static_cast<std::ptrdiff_t>(at), s.cand_row.end(), static_cast<uint32_t>(span_begin));
        };
        const auto gap = static_cast<int64_t>(p.gap);
        for (const uint32_t pos : s.fine_sel) {
            const int64_t rb = record_offsets_[pos], re = record_offsets_[pos + 1];
            if (rb == re) continue;
            if (span_end >= 0 && rb - span_end <= gap) {
                span_end = re;
                continue;
            }
            flush_span();
            span_begin = rb, span_end = re;
        }
        flush_span();
        n_cand = s.cand_row.size();
        const size_t n_padded = (n_cand + kGroupRows - 1) / kGroupRows * kGroupRows;
        if (n_cand > 0) s.cand_row.resize(n_padded, s.cand_row.back());
        const bool two_pass = suffix_bytes_ > 0 && p.refine > 0;
        s.cand_score.resize(n_padded);
        if (two_pass) s.cand_idot.resize(n_padded);

        float prefix_offset = 0.0f, suffix_norm2 = 0.0f;
        for (size_t d = 0; d < prefix_dims_; ++d) prefix_offset += zq[d] * x.sketch_lo[d];
        for (size_t d = prefix_dims_; d < x.pca_dims; ++d) suffix_norm2 += zq[d] * zq[d];
        const size_t prefix_blocks = prefix_dims_ / kBlockDims;
        const uint32_t* cand = s.cand_row.data();
        const PrefixScan scan{prefix_codes_.data(), prefix_bytes_, record_aux_.data(), kAuxFloats, cand, n_padded,
                              -2.0f * prefix_offset, score_scale, 2.0f * x.gamma * std::sqrt(resid_q * resid_q + suffix_norm2),
                              two_pass ? s.cand_idot.data() : nullptr, s.cand_score.data()};
        using Row = const uint8_t*;
        auto run_scan = [&]<bool SaveIdots>() {
            if (x.sketch_bits == 2)
                scan_prefix<SaveIdots>(scan, [&](Row a, Row b, Row c, Row d) { return dot_u2_s8_4rows(a, b, c, d, weights, x.pca_dims); });
            else if (prefix_blocks == 1)
                scan_prefix<SaveIdots>(scan, U4Weights<1>(weights));
            else if (prefix_blocks == 2)
                scan_prefix<SaveIdots>(scan, U4Weights<2>(weights));
            else if (prefix_blocks == 4)
                scan_prefix<SaveIdots>(scan, U4Weights<4>(weights));
            else
                scan_prefix<SaveIdots>(scan, [&](Row a, Row b, Row c, Row d) { return dot_u4_s8_4rows(a, b, c, d, weights, prefix_blocks); });
        };
        if (two_pass)
            run_scan.template operator()<true>();
        else
            run_scan.template operator()<false>();
        select_smallest(s.cand_score.data(), nullptr, n_cand, two_pass ? std::max(p.refine, p.rerank) : p.rerank, s.cand_sel, s.select);
        lap(kSketch);

        // pass 2: complete the sketch score of the pass-1 survivors with their suffix dims
        if (two_pass) {
            const size_t n_keep = s.cand_sel.size(), suffix_blocks = suffix_bytes_ * 2 / kBlockDims;
            const int8_t* suffix_weights = weights + prefix_dims_;
            auto record_of = [&](size_t i) { return static_cast<size_t>(cand[s.cand_sel[i]]); };
            auto suffix_of = [&](size_t i) { return suffix_codes_.data() + record_of(i) * suffix_bytes_; };
            for (size_t i = 0; i < std::min(kRefineAhead, n_keep); ++i) prefetch(suffix_of(i), suffix_bytes_);
            s.refine_score.resize(n_keep);
            for (size_t i = 0; i < n_keep; ++i) {
                if (i + kRefineAhead < n_keep) prefetch(suffix_of(i + kRefineAhead), suffix_bytes_);
                const float* aux = record_aux_.data() + record_of(i) * kAuxFloats;
                const int32_t idot = s.cand_idot[s.cand_sel[i]] + dot_u4_s8(suffix_of(i), suffix_weights, suffix_blocks);
                s.refine_score[i] = aux[0] + full_score_offset + score_scale * static_cast<float>(idot) - resid_weight * aux[2];
            }
            s.refine_pos.assign(s.cand_sel.begin(), s.cand_sel.end());
            select_smallest(s.refine_score.data(), s.refine_pos.data(), n_keep, p.rerank, s.cand_sel, s.select);
        }
        for (auto& c : s.cand_sel) c = record_row_[s.cand_row[c]];  // candidate → sketch record → vector row
        lap(kRefine);
    }

    // 5. exact (or TieredQ-code) rerank
    s.best.clear();
    if (tq_ != nullptr && slot < s.tq_weights.size()) {
        if (s.tq_scanner == nullptr || s.tq_scanner_generation != tq_generation_) {
            s.tq_scanner = std::make_unique<tq::TieredQFastBlocks::Scanner>(tq_blocks_->scanner(s.tq_weights[slot]));
            s.tq_scanner_generation = tq_generation_;
        } else {
            tq_blocks_->reset(*s.tq_scanner, s.tq_weights[slot]);
        }
    }
    append_final(q, s.cand_sel.data(), s.cand_sel.size(), s);
    const size_t n_rerank = s.best.size();
    lap(kRerank);

    // 6. neighbour-graph expansion
    stats.expanded = 0;
    if (p.hops > 0 && graph_k_ > 0 && !s.best.empty()) {
        expand(q, p, s, -2.0f * sw.offset, score_scale, 2.0f * x.gamma * resid_q, stats);
        lap(kExpand);
    }
    if (tq_refinement_ != nullptr && p.tq_refine > 0 && slot < s.tq_refine_queries.size()) refine_final(q, slot, p, s);
    const size_t n_out = std::min(p.k, s.best.size());
    std::partial_sort(s.best.begin(), s.best.begin() + n_out, s.best.end());
    for (size_t i = 0; i < p.k; ++i) {
        const uint32_t row = i < n_out ? (s.best[i].second & kRowMask) : 0;
        out_dist[i] = i < n_out ? s.best[i].first : std::numeric_limits<float>::infinity();
        out_ids[i] = i >= n_out ? -1 : p.rows ? static_cast<int64_t>(row) : x.ids[row];
    }
    lap(kRerank);
    stats.sketched = static_cast<uint32_t>(n_cand);
    stats.reranked = static_cast<uint32_t>(n_rerank);
}

// Each hop: unexpanded graph neighbours among the expand_from best exact results get the full sketch
// score (sliding prefetch window + 4-row SIMD scoring); the best expand_exact are scored exactly.
void Router::expand(const float* q, const SearchParams& p, Scratch& s, float full_offset, float score_scale,
                    float resid_weight, QueryStats& stats) const {
    const IndexView& x = ix_;
    s.seen.resize(std::max(s.seen.size(), (x.n_vectors + 63) / 64));
    s.touched.clear();
    auto mark = [&](uint32_t row) {
        uint64_t& word = s.seen[row / 64];
        const uint64_t bit = uint64_t{1} << (row % 64);
        if (word & bit) return false;
        word |= bit;
        s.touched.push_back(row);
        return true;
    };
    for (const auto& b : s.best) mark(b.second & kRowMask);
    const size_t k_use = std::min(p.expand_k, graph_k_), prefix_blocks = prefix_dims_ / kBlockDims;
    const size_t suffix_blocks = suffix_bytes_ * 2 / kBlockDims;
    const int8_t* weights = s.weights.data();
    const __m128 v_offset = _mm_set1_ps(full_offset), v_scale = _mm_set1_ps(score_scale), v_rw = _mm_set1_ps(resid_weight);
    constexpr size_t kExpandAhead = 12;
    size_t expanded = 0;
    for (size_t hop = 0; hop < p.hops; ++hop) {
        const size_t from = std::min(p.expand_from, s.best.size());
        std::partial_sort(s.best.begin(), s.best.begin() + from, s.best.end());
        for (size_t i = 0; i < from; ++i) {
            if (s.best[i].second & kExpandedBit) continue;
            prefetch(graph_.data() + static_cast<size_t>(s.best[i].second) * graph_k_, k_use * sizeof(uint32_t));
        }
        s.expand_rows.clear();
        for (size_t i = 0; i < from; ++i) {
            if (s.best[i].second & kExpandedBit) continue;
            const uint32_t seed_row = s.best[i].second;
            s.best[i].second |= kExpandedBit;
            const uint32_t* neighbours = graph_.data() + static_cast<size_t>(seed_row) * graph_k_;
            for (size_t j = 0; j < k_use; ++j)
                if (mark(neighbours[j])) s.expand_rows.push_back(neighbours[j]);
        }
        const size_t n_new = s.expand_rows.size();
        if (n_new == 0) break;
        expanded += n_new;
        const size_t n_pad = (n_new + kGroupRows - 1) / kGroupRows * kGroupRows;
        s.expand_recs.resize(n_pad);
        for (size_t i = 0; i < n_new; ++i) s.expand_recs[i] = row_record_[s.expand_rows[i]];
        for (size_t i = n_new; i < n_pad; ++i) s.expand_recs[i] = s.expand_recs[n_new - 1];
        s.expand_score.resize(n_pad);

        if (bitplane_) {
            if (residual_sketch_) {
                s.expand_base.resize(n_pad);
                const U2Weights128 fw_u2(s.fine_weights.data());
                const size_t fine_suff_blocks = (x.fine_dims - kBpPrefixDims) / kBlockDims;
                const int8_t* fine_suff_w = s.fine_weights.data() + kBpPrefixDims;
                const float fw_neg2_offset = -2.0f * s.fw_offset;
                const float fw_neg2_scale = -2.0f * s.fw_scale;
                const uint32_t epoch = s.query_epoch;
                for (size_t i = 0; i < n_new; ++i) {
                    const uint32_t pos = record_pos_[s.expand_recs[i]];
                    if (s.fine_pos_epoch[pos] != epoch) {
                        const uint8_t* fhi = bp_fine_hi_.data() + static_cast<size_t>(pos) * kBpPrefixBytes;
                        const uint8_t* fsuff = bp_fine_suff_.data() + static_cast<size_t>(pos) * bp_fine_suff_bytes_;
                        int32_t fd = 4 * fw_u2.dot1(fhi) + fw_u2.dot1(fsuff);
                        if (fine_suff_blocks > 0) fd += dot_u4_s8(fsuff + kBpPrefixBytes, fine_suff_w, fine_suff_blocks);
                        s.fine_pos_score[pos] = fine_bias_[pos] + fw_neg2_offset + fw_neg2_scale * static_cast<float>(fd);
                        s.fine_pos_epoch[pos] = epoch;
                    }
                    s.expand_base[i] = s.fine_pos_score[pos] + full_offset;
                }
                for (size_t i = n_new; i < n_pad; ++i) s.expand_base[i] = s.expand_base[n_new - 1];
            }
            const U2Weights128 sw_u2(weights);
            const size_t sk_suff_blocks = (x.pca_dims - kBpPrefixDims) / kBlockDims;
            const int8_t* sk_suff_w = weights + kBpPrefixDims;
            auto pf_bp = [&](size_t idx) {
                const size_t rec = s.expand_recs[idx];
                _mm_prefetch(reinterpret_cast<const char*>(bp_sk_hi_.data() + rec * kBpPrefixBytes), _MM_HINT_T0);
                prefetch(bp_sk_suff_.data() + rec * bp_sketch_suff_bytes_, bp_sketch_suff_bytes_);
                _mm_prefetch(reinterpret_cast<const char*>(bp_sk_full_aux_.data() + rec * 2), _MM_HINT_T0);
            };
            for (size_t i = 0; i < std::min(kExpandAhead, n_pad); ++i) pf_bp(i);
            auto score_bp = [&](size_t i, const auto& dot_suff4) {
                if (i + kExpandAhead < n_pad) {
                    for (size_t r = 0; r < kGroupRows && i + kExpandAhead + r < n_pad; ++r) pf_bp(i + kExpandAhead + r);
                }
                const size_t r0 = s.expand_recs[i], r1 = s.expand_recs[i + 1], r2 = s.expand_recs[i + 2], r3 = s.expand_recs[i + 3];
                const __m128i hi = sw_u2(bp_sk_hi_.data() + r0 * kBpPrefixBytes, bp_sk_hi_.data() + r1 * kBpPrefixBytes,
                                         bp_sk_hi_.data() + r2 * kBpPrefixBytes, bp_sk_hi_.data() + r3 * kBpPrefixBytes);
                const uint8_t* s0 = bp_sk_suff_.data() + r0 * bp_sketch_suff_bytes_;
                const uint8_t* s1 = bp_sk_suff_.data() + r1 * bp_sketch_suff_bytes_;
                const uint8_t* s2 = bp_sk_suff_.data() + r2 * bp_sketch_suff_bytes_;
                const uint8_t* s3 = bp_sk_suff_.data() + r3 * bp_sketch_suff_bytes_;
                __m128i idot = _mm_add_epi32(_mm_slli_epi32(hi, 2), sw_u2(s0, s1, s2, s3));
                if (sk_suff_blocks > 0)
                    idot = _mm_add_epi32(idot, dot_suff4(s0 + kBpPrefixBytes, s1 + kBpPrefixBytes, s2 + kBpPrefixBytes, s3 + kBpPrefixBytes));
                const float* a0 = bp_sk_full_aux_.data() + r0 * 2;
                const float* a1 = bp_sk_full_aux_.data() + r1 * 2;
                const float* a2 = bp_sk_full_aux_.data() + r2 * 2;
                const float* a3 = bp_sk_full_aux_.data() + r3 * 2;
                const __m128 bias = _mm_set_ps(a3[0], a2[0], a1[0], a0[0]);
                const __m128 resid = _mm_set_ps(a3[1], a2[1], a1[1], a0[1]);
                const __m128 base = residual_sketch_ ? _mm_add_ps(bias, _mm_loadu_ps(s.expand_base.data() + i)) : _mm_add_ps(bias, v_offset);
                _mm_storeu_ps(s.expand_score.data() + i,
                              _mm_fnmadd_ps(v_rw, resid, _mm_fmadd_ps(v_scale, _mm_cvtepi32_ps(idot), base)));
            };
            using Row = const uint8_t*;
            if (sk_suff_blocks == 2) {
                const U4Weights<2> ws(sk_suff_w);
                for (size_t i = 0; i < n_pad; i += kGroupRows) score_bp(i, ws);
            } else {
                auto ws = [&](Row a, Row b, Row c, Row d) { return dot_u4_s8_4rows(a, b, c, d, sk_suff_w, sk_suff_blocks); };
                for (size_t i = 0; i < n_pad; i += kGroupRows) score_bp(i, ws);
            }
        } else if (tiered_sketch_) {
            if (residual_sketch_) {
                s.expand_base.resize(n_pad);
                const TieredShape fine_sh{fine_n4_, fine_n2_, fine_n1_};
                const float fw_neg2_offset = -2.0f * s.fw_offset;
                const float fw_neg2_scale = -2.0f * s.fw_scale;
                const uint32_t epoch = s.query_epoch;
                for (size_t i = 0; i < n_new; ++i) {
                    const uint32_t pos = record_pos_[s.expand_recs[i]];
                    if (s.fine_pos_epoch[pos] != epoch) {
                        const int32_t fd = tiered_fine_
                            ? dot_tiered_row(fine_codes_.data() + static_cast<size_t>(pos) * fine_bytes_, s.fine_weights.data(), fine_sh)
                            : dot_u4_s8(fine_codes_.data() + static_cast<size_t>(pos) * fine_bytes_, s.fine_weights.data(), fine_blocks_);
                        s.fine_pos_score[pos] = fine_bias_[pos] + fw_neg2_offset + fw_neg2_scale * static_cast<float>(fd);
                        s.fine_pos_epoch[pos] = epoch;
                    }
                    s.expand_base[i] = s.fine_pos_score[pos] + full_offset;
                }
                for (size_t i = n_new; i < n_pad; ++i) s.expand_base[i] = s.expand_base[n_new - 1];
            }
            const TieredShape sk_sh{sketch_n4_, sketch_n2_, sketch_n1_};
            const TieredScan tscan{tiered_records_.data(), s.expand_recs.data(),
                                   residual_sketch_ ? s.expand_base.data() : nullptr,
                                   n_pad, full_offset, score_scale, resid_weight, s.expand_score.data()};
            dispatch_tiered(sk_sh, weights, [&](const auto& dot4) {
                if (residual_sketch_)
                    scan_tiered<true>(tscan, dot4);
                else
                    scan_tiered<false>(tscan, dot4);
            });
        } else {
            auto pf_rec = [&](size_t idx) {
                const size_t rec = s.expand_recs[idx];
                prefetch(prefix_codes_.data() + rec * prefix_bytes_, prefix_bytes_);
                if (suffix_bytes_ > 0) prefetch(suffix_codes_.data() + rec * suffix_bytes_, suffix_bytes_);
                _mm_prefetch(reinterpret_cast<const char*>(record_aux_.data() + rec * kAuxFloats), _MM_HINT_T0);
            };
            for (size_t i = 0; i < std::min(kExpandAhead, n_pad); ++i) pf_rec(i);

            auto score_group = [&](size_t i, const auto& dot_pref, const auto& dot_suff) {
                if (i + kExpandAhead < n_pad) {
                    for (size_t r = 0; r < kGroupRows && i + kExpandAhead + r < n_pad; ++r) pf_rec(i + kExpandAhead + r);
                }
                const size_t r0 = s.expand_recs[i], r1 = s.expand_recs[i + 1], r2 = s.expand_recs[i + 2], r3 = s.expand_recs[i + 3];
                __m128i idot = dot_pref(prefix_codes_.data() + r0 * prefix_bytes_, prefix_codes_.data() + r1 * prefix_bytes_,
                                        prefix_codes_.data() + r2 * prefix_bytes_, prefix_codes_.data() + r3 * prefix_bytes_);
                if (suffix_bytes_ > 0) {
                    idot = _mm_add_epi32(idot, dot_suff(suffix_codes_.data() + r0 * suffix_bytes_, suffix_codes_.data() + r1 * suffix_bytes_,
                                                        suffix_codes_.data() + r2 * suffix_bytes_, suffix_codes_.data() + r3 * suffix_bytes_));
                }
                const float* a0 = record_aux_.data() + r0 * kAuxFloats;
                const float* a1 = record_aux_.data() + r1 * kAuxFloats;
                const float* a2 = record_aux_.data() + r2 * kAuxFloats;
                const float* a3 = record_aux_.data() + r3 * kAuxFloats;
                const __m128 bias = _mm_set_ps(a3[0], a2[0], a1[0], a0[0]);
                const __m128 resid = _mm_set_ps(a3[2], a2[2], a1[2], a0[2]);
                _mm_storeu_ps(s.expand_score.data() + i,
                              _mm_fnmadd_ps(v_rw, resid, _mm_fmadd_ps(v_scale, _mm_cvtepi32_ps(idot), _mm_add_ps(bias, v_offset))));
            };
            using Row = const uint8_t*;
            if (x.sketch_bits == 2) {
                auto dp = [&](Row a, Row b, Row c, Row d) { return dot_u2_s8_4rows(a, b, c, d, weights, x.pca_dims); };
                auto ds = [&](Row, Row, Row, Row) { return _mm_setzero_si128(); };
                for (size_t i = 0; i < n_pad; i += kGroupRows) score_group(i, dp, ds);
            } else if (prefix_blocks == 2 && suffix_blocks == 2) {
                const U4Weights<2> wp(weights), ws(weights + prefix_dims_);
                for (size_t i = 0; i < n_pad; i += kGroupRows) score_group(i, wp, ws);
            } else {
                auto dp = [&](Row a, Row b, Row c, Row d) { return dot_u4_s8_4rows(a, b, c, d, weights, prefix_blocks); };
                auto ds = [&](Row a, Row b, Row c, Row d) { return dot_u4_s8_4rows(a, b, c, d, weights + prefix_dims_, suffix_blocks); };
                for (size_t i = 0; i < n_pad; i += kGroupRows) score_group(i, dp, ds);
            }
        }
        select_smallest(s.expand_score.data(), nullptr, n_new, p.expand_exact, s.expand_sel, s.select);
        for (auto& sel : s.expand_sel) sel = s.expand_rows[sel];
        append_final(q, s.expand_sel.data(), s.expand_sel.size(), s);
    }
    for (const uint32_t row : s.touched) s.seen[row / 64] = 0;
    stats.expanded = static_cast<uint32_t>(expanded);
}

void Router::route_block_z(const float* z_block, const float* resid_block, size_t count, Scratch& s, QueryStats* stats) const {
    const IndexView& x = ix_;
    s.zq.assign(z_block, z_block + count * x.pca_dims);
    s.residual_q.assign(resid_block, resid_block + count);
    s.coarse_score.assign(count * coarse_padded_, 0.0f);
    for (size_t first = 0; first < coarse_padded_; first += kCentroidBlock) {
        const float* block = coarse_blocked_.data() + first * x.coarse_dims;
        project_strip_rows(block, x.coarse_dims, s.zq.data(), x.pca_dims, count, s.coarse_score.data() + first, coarse_padded_);
    }
    for (size_t j = 0; j < count; ++j) {
        float* scores = s.coarse_score.data() + j * coarse_padded_;
        for (size_t c = 0; c < x.n_coarse; ++c) scores[c] = coarse_norm_[c] - 2.0f * scores[c];
        stats[j].stage_ns[kProject] = 0;
        stats[j].stage_ns[kCoarse] = 0;
    }
}

void Router::build_graph(size_t k, const SearchParams& params, size_t n_threads, bool reverse_edges) {
    build_graph_impl(k, params, nullptr, nullptr, n_threads, reverse_edges);
}

void Router::build_graph_from_z(size_t k, const SearchParams& params, const float* z, const float* resid_q,
                                size_t n_threads, bool reverse_edges) {
    build_graph_impl(k, params, z, resid_q, n_threads, reverse_edges);
}

void Router::build_graph_impl(size_t k, const SearchParams& params, const float* pre_z, const float* pre_resid,
                              size_t n_threads, bool reverse_edges) {
    // with params.hops > 0 the current graph expands the self-search (a rebuild pass that finds the
    // neighbours a plain router search misses)
    SearchParams p = params;
    p.k = k + 1, p.rows = true;
    if (graph_k_ == 0) p.hops = 0;
    const size_t n = ix_.n_vectors, dim = ix_.dim;
    const bool from_z = pre_z != nullptr && pre_resid != nullptr, is_f16 = ix_.vectors_f16 != nullptr;
    // each row's self-search result, compacted to uint32 rows (kNoRow = empty slot)
    std::vector<float> dist(n * p.k);
    std::vector<uint32_t> rows(n * p.k);
    auto work = [&](size_t begin, size_t end) {
        Scratch& s = scratch();
        std::array<QueryStats, kQueryBlock> block_stats{};
        std::vector<int64_t> found(p.k);
        std::vector<float> row_f32(is_f16 ? dim : 0);
        if (is_f16 && !from_z) s.q_f32.resize(kQueryBlock * dim);
        for (size_t first = begin; first < end; first += kQueryBlock) {
            const size_t count = std::min(kQueryBlock, end - first);
            if (from_z) {
                route_block_z(pre_z + first * ix_.pca_dims, pre_resid + first, count, s, block_stats.data());
            } else if (is_f16) {
                f16_to_f32(ix_.vectors_f16 + first * dim, count * dim, s.q_f32.data());
                route_block(s.q_f32.data(), count, s, block_stats.data());
            } else {
                route_block(ix_.vectors + first * dim, count, s, block_stats.data());
            }
            for (size_t j = 0; j < count; ++j) {
                const size_t i = first + j;
                const float* q = nullptr;
                if (!is_f16) {
                    q = ix_.vectors + i * dim;
                } else if (from_z) {
                    f16_to_f32(ix_.vectors_f16 + i * dim, dim, row_f32.data());
                    q = row_f32.data();
                } else {
                    q = s.q_f32.data() + j * dim;
                }
                finish_query(q, j, p, s, dist.data() + i * p.k, found.data(), block_stats[j]);
                uint32_t* out = rows.data() + i * p.k;
                for (size_t t = 0; t < p.k; ++t) out[t] = found[t] < 0 ? kNoRow : static_cast<uint32_t>(found[t]);
            }
        }
    };
    parallel_rows(n, n_threads, work);
    merge_graph(k, std::move(dist), std::move(rows), p.k, n_threads, reverse_edges);
}

void Router::merge_graph(size_t k, std::vector<float> dist, std::vector<uint32_t> rows, size_t found_k,
                         size_t n_threads, bool reverse_edges) {
    const size_t n = ix_.n_vectors;
    if (n * found_k >= kNoRow) throw std::length_error("merge_graph: n × found_k must fit uint32 positions");
    auto valid = [&](size_t pos, size_t r) { return rows[pos] != kNoRow && rows[pos] != r; };

    // Reverse edges as CSR of candidate positions pos = r·found_k + j (r found c ⇒ candidate r for c at the same
    // distance; both derive from pos). The merge sorts per row, so output is deterministic and thread-count invariant.
    std::vector<uint32_t> rev_begin(n + 1, 0), rev;
    if (reverse_edges) {
        std::vector<std::atomic<uint32_t>> deg(n);
        for (size_t r = 0; r < n; ++r) deg[r].store(0, std::memory_order_relaxed);
        parallel_rows(n, n_threads, [&](size_t b, size_t e) {
            for (size_t r = b; r < e; ++r)
                for (size_t j = 0; j < found_k; ++j)
                    if (valid(r * found_k + j, r)) deg[rows[r * found_k + j]].fetch_add(1, std::memory_order_relaxed);
        });
        for (size_t r = 0; r < n; ++r) rev_begin[r + 1] = rev_begin[r] + deg[r].load(std::memory_order_relaxed);
        rev.resize(rev_begin[n]);
        for (size_t r = 0; r < n; ++r) deg[r].store(rev_begin[r], std::memory_order_relaxed);
        parallel_rows(n, n_threads, [&](size_t b, size_t e) {
            for (size_t r = b; r < e; ++r)
                for (size_t j = 0; j < found_k; ++j) {
                    const size_t pos = r * found_k + j;
                    if (valid(pos, r)) rev[deg[rows[pos]].fetch_add(1, std::memory_order_relaxed)] = static_cast<uint32_t>(pos);
                }
        });
    }
    // Row r's merged edges overwrite its own candidate slot: only row r reads its forward candidates, and reverse
    // edges read dist (never rows).
    auto merge = [&](size_t begin, size_t end) {
        std::vector<Scored> cand;
        for (size_t r = begin; r < end; ++r) {
            cand.clear();
            uint32_t* slot = rows.data() + r * found_k;
            for (size_t j = 0; j < found_k; ++j)
                if (valid(r * found_k + j, r)) cand.emplace_back(dist[r * found_k + j], slot[j]);
            for (uint32_t e = rev_begin[r]; e < rev_begin[r + 1]; ++e)
                cand.emplace_back(dist[rev[e]], static_cast<uint32_t>(rev[e] / found_k));
            std::sort(cand.begin(), cand.end());
            size_t filled = 0;
            for (size_t i = 0; i < cand.size() && filled < k; ++i)
                if (std::find(slot, slot + filled, cand[i].second) == slot + filled) slot[filled++] = cand[i].second;
            for (; filled < k; ++filled) slot[filled] = static_cast<uint32_t>(r);  // self: always already seen
        }
    };
    parallel_rows(n, n_threads, merge);
    rev = {};
    dist = {};
    rev_begin = {};
    // compact the n × found_k slots to n × k (forward copy: destination never passes its source)
    for (size_t r = 1; r < n && found_k != k; ++r)
        std::copy_n(rows.data() + r * found_k, k, rows.data() + r * k);
    rows.resize(n * k);
    rows.shrink_to_fit();
    graph_ = std::move(rows);
    graph_k_ = k;
}

void Router::build_graph_from_candidates(size_t k, const uint32_t* candidates, size_t n_candidates, size_t n_threads,
                                         bool reverse_edges) {
    const size_t n = ix_.n_vectors;
    std::vector<float> dist(n * k, 0.0f);
    std::vector<uint32_t> rows(n * k, kNoRow);
    parallel_rows(n, n_threads, [&](size_t begin, size_t end) {
        std::vector<Scored> scored;
        std::vector<uint32_t> valid_rows;
        std::vector<float> q_f32(ix_.vectors_f16 != nullptr ? ix_.dim : 0);
        for (size_t r = begin; r < end; ++r) {
            const uint32_t* cand = candidates + r * n_candidates;
            valid_rows.clear();
            for (size_t j = 0; j < n_candidates; ++j)
                if (cand[j] != UINT32_MAX && cand[j] != r) valid_rows.push_back(cand[j]);
            // leaf candidates list a neighbour once per shared leaf
            std::sort(valid_rows.begin(), valid_rows.end());
            valid_rows.erase(std::unique(valid_rows.begin(), valid_rows.end()), valid_rows.end());
            const float* q = ix_.vectors != nullptr ? ix_.vectors + r * ix_.dim : q_f32.data();
            if (ix_.vectors_f16 != nullptr) f16_to_f32(ix_.vectors_f16 + r * ix_.dim, ix_.dim, q_f32.data());
            scored.clear();
            append_exact(q, valid_rows.data(), valid_rows.size(), ix_, scored);
            const size_t keep = std::min(k, scored.size());
            std::partial_sort(scored.begin(), scored.begin() + static_cast<std::ptrdiff_t>(keep), scored.end());
            for (size_t j = 0; j < keep; ++j) {
                dist[r * k + j] = scored[j].first;
                rows[r * k + j] = scored[j].second;
            }
        }
    });
    merge_graph(k, std::move(dist), std::move(rows), k, n_threads, reverse_edges);
}

void Router::refine_graph(size_t fanout, size_t n_threads) {
    const size_t n = ix_.n_vectors, k = graph_k_;
    if (k == 0) return;
    fanout = std::min(fanout, k);
    std::vector<uint32_t> refined(n * k);
    auto work = [&](size_t begin, size_t end) {
        std::vector<uint32_t> cand;
        std::vector<Scored> scored;
        std::vector<float> v_f32(ix_.vectors_f16 ? ix_.dim : 0);
        for (size_t r = begin; r < end; ++r) {
            const uint32_t* own = graph_.data() + r * k;
            cand.assign(own, own + k);
            for (size_t j = 0; j < fanout; ++j) {
                const uint32_t* next = graph_.data() + static_cast<size_t>(own[j]) * k;
                cand.insert(cand.end(), next, next + fanout);
            }
            std::sort(cand.begin(), cand.end());
            cand.erase(std::unique(cand.begin(), cand.end()), cand.end());
            scored.clear();
            if (ix_.vectors_f16 != nullptr) {
                f16_to_f32(ix_.vectors_f16 + r * ix_.dim, ix_.dim, v_f32.data());
                for (const uint32_t c : cand)
                    if (c != r) scored.emplace_back(l2sq_f16(v_f32.data(), ix_.vectors_f16 + static_cast<size_t>(c) * ix_.dim, ix_.dim), c);
            } else {
                const float* v = ix_.vectors + r * ix_.dim;
                for (const uint32_t c : cand)
                    if (c != r) scored.emplace_back(l2sq(v, ix_.vectors + static_cast<size_t>(c) * ix_.dim, ix_.dim), c);
            }
            const size_t keep = std::min(k, scored.size());
            std::partial_sort(scored.begin(), scored.begin() + keep, scored.end());
            for (size_t j = 0; j < k; ++j) refined[r * k + j] = j < keep ? scored[j].second : static_cast<uint32_t>(r);
        }
    };
    parallel_rows(n, n_threads, work);
    graph_ = std::move(refined);
}

void Router::set_graph(const uint32_t* neighbours, size_t k) {
    graph_.assign(neighbours, neighbours + ix_.n_vectors * k);
    graph_k_ = k;
}

void Router::search_range(const float* queries, size_t n_queries, const SearchParams& p, float* out_dist,
                          int64_t* out_ids, QueryStats* stats) const {
    Scratch& s = scratch();
    s.tq_weights.clear();
    for (size_t first = 0; first < n_queries; first += kQueryBlock) {
        const size_t count = std::min(kQueryBlock, n_queries - first);
        const float* block = queries + first * ix_.dim;
        route_block(block, count, s, stats + first);
        if (tq_ != nullptr) {
            const auto t0 = Clock::now();
            s.tq_weights = tq_->query_weights_gemm(block, count);
            if (tq_refinement_ != nullptr && p.tq_refine > 0) s.tq_refine_queries = tq_refinement_->query_gemm(block, count, s.tq_weights);  // one fused GEMM per query block
            const uint64_t per_query = elapsed_ns(t0, Clock::now()) / count;
            for (size_t j = 0; j < count; ++j) stats[first + j].stage_ns[kProject] += per_query;
        }
        for (size_t j = 0; j < count; ++j) {
            const size_t i = first + j;
            finish_query(block + j * ix_.dim, j, p, s, out_dist + i * p.k, out_ids + i * p.k, stats[i]);
        }
    }
    s.tq_weights.clear();
    s.tq_refine_queries.clear();
}

void Router::search_batch(const float* queries, size_t n_queries, const SearchParams& p, size_t n_threads,
                          float* out_dist, int64_t* out_ids, QueryStats* stats) const {
    // the TieredQ query GEMM runs on each search thread: no OpenBLAS pool (it livelocks pinned searches)
    const tq::tieredq_detail::BlasThreads single_blas(1);
    n_threads = std::max<size_t>(1, std::min(n_threads, n_queries));
    if (n_threads == 1) return search_range(queries, n_queries, p, out_dist, out_ids, stats);
    std::vector<std::jthread> workers;
    const size_t chunk = (n_queries + n_threads - 1) / n_threads;
    for (size_t t = 0; t < n_threads; ++t) {
        const size_t begin = t * chunk, end = std::min(n_queries, begin + chunk);
        if (begin >= end) break;
        workers.emplace_back([=, this] {
            search_range(queries + begin * ix_.dim, end - begin, p, out_dist + begin * p.k, out_ids + begin * p.k,
                         stats + begin);
        });
    }
}

}  // namespace hh
