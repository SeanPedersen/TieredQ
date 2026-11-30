// Fast selection of the n smallest scores (result unordered).
//
// A threshold is estimated from every kStride-th score (rank selection on the small sample, with slack),
// all scores at or below it are collected in one SIMD pass, and the exact n are then chosen among
// those ~1.5·n survivors. If the threshold was too tight (rare), fall back to selecting over
// everything. Rank selection is a bisection over order-preserving int32 keys (SIMD counting passes).
// Handles ±inf scores; scores must not be NaN.
#pragma once

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace hh {

struct SelectScratch {
    std::vector<int32_t> sample, keys;
    std::vector<uint32_t> positions, bucket;
};

namespace select_detail {
constexpr size_t kStride = 17;       // prime: coprime to fine_per_coarse (16, 32) so chain-ordered cells sample uniformly
constexpr size_t kMinSampled = 512;  // below this, selecting over everything is cheapest
constexpr float kSlack = 1.5f;
constexpr size_t kSlackAbs = 8;
constexpr size_t kLanes = 8;
constexpr size_t kNthCutoff = 96;

// For each 8-bit lane mask: the indices of its set lanes, packed to the front (AVX2 compress).
inline const std::array<std::array<uint32_t, kLanes>, 256>& compress_table() {
    static const auto table = [] {
        std::array<std::array<uint32_t, kLanes>, 256> t{};
        for (unsigned mask = 0; mask < 256; ++mask) {
            size_t k = 0;
            for (uint32_t lane = 0; lane < kLanes; ++lane)
                if (mask >> lane & 1) t[mask][k++] = lane;
        }
        return t;
    }();
    return table;
}

// Writes the positions i with scores[i] <= threshold to out (needs count + kLanes capacity); returns how many.
inline size_t positions_at_most(const float* scores, size_t count, float threshold, uint32_t* out) {
    const auto& table = compress_table();
    const __m256 limit = _mm256_set1_ps(threshold);
    const __m256i lane_ids = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    size_t kept = 0, i = 0;
    for (; i + kLanes <= count; i += kLanes) {
        const unsigned mask = static_cast<unsigned>(_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(scores + i), limit, _CMP_LE_OQ)));
        const __m256i lanes = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(table[mask].data()));
        const __m256i positions = _mm256_add_epi32(_mm256_permutevar8x32_epi32(lane_ids, lanes), _mm256_set1_epi32(static_cast<int>(i)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + kept), positions);
        kept += static_cast<size_t>(std::popcount(mask));
    }
    for (; i < count; ++i) {
        out[kept] = static_cast<uint32_t>(i);
        kept += scores[i] <= threshold;
    }
    return kept;
}
// Order-preserving int32 key of a float (an involution): a < b ⇔ key(a) < key(b) for non-NaN floats.
inline int32_t float_key(float f) {
    const auto bits = std::bit_cast<int32_t>(f);
    return bits ^ ((bits >> 31) & 0x7FFFFFFF);
}
inline float key_float(int32_t key) { return std::bit_cast<float>(key ^ ((key >> 31) & 0x7FFFFFFF)); }

// Exact rank-th smallest (0-based) key via 8-bit MSB radix select (1-2 passes) with nth_element cutoff.
// Replaces the 32-pass bit bisection: narrows 256x per pass on the highest varying byte. Does not mutate keys.
inline int32_t kth_key(const int32_t* keys, size_t count, size_t rank, std::vector<uint32_t>& bucket) {
    constexpr uint32_t kSignFlip = 0x80000000u;
    bucket.resize(count);
    uint32_t umin = ~uint32_t{0}, umax = 0;
    for (size_t i = 0; i < count; ++i) {
        const uint32_t u = static_cast<uint32_t>(keys[i]) ^ kSignFlip;
        bucket[i] = u;
        if (u < umin) umin = u;
        if (u > umax) umax = u;
    }
    if (umin == umax) return static_cast<int32_t>(umin ^ kSignFlip);
    size_t cur_n = count, cur_rank = rank;
    uint32_t* data = bucket.data();
    while (cur_n > kNthCutoff && umin < umax) {
        const unsigned msb = 31u - static_cast<unsigned>(std::countl_zero(umin ^ umax));
        const unsigned shift = msb >= 7u ? msb - 7u : 0u;
        uint32_t hist[256]{};
        for (size_t i = 0; i < cur_n; ++i) ++hist[(data[i] >> shift) & 0xFFu];
        size_t acc = 0;
        unsigned target = 0;
        for (; target < 256; ++target) {
            if (acc + hist[target] > cur_rank) break;
            acc += hist[target];
        }
        cur_rank -= acc;
        size_t next_n = 0;
        uint32_t next_min = ~uint32_t{0}, next_max = 0;
        for (size_t i = 0; i < cur_n; ++i) {
            const uint32_t u = data[i];
            if (((u >> shift) & 0xFFu) == target) {
                data[next_n++] = u;
                if (u < next_min) next_min = u;
                if (u > next_max) next_max = u;
            }
        }
        cur_n = next_n;
        umin = next_min;
        umax = next_max;
    }
    if (umin == umax) return static_cast<int32_t>(umin ^ kSignFlip);
    std::nth_element(data, data + cur_rank, data + cur_n);
    return static_cast<int32_t>(data[cur_rank] ^ kSignFlip);
}
}  // namespace select_detail

// Writes the ids of the n smallest scores into out. ids == nullptr means id = position.
inline void select_smallest(const float* scores, const uint32_t* ids, size_t count, size_t n,
                            std::vector<uint32_t>& out, SelectScratch& s) {
    using namespace select_detail;
    out.clear();
    auto id_at = [ids](size_t i) { return ids ? ids[i] : static_cast<uint32_t>(i); };
    if (n >= count) {
        for (size_t i = 0; i < count; ++i) out.push_back(id_at(i));
        return;
    }
    if (n == 0) return;

    // exact n smallest among m candidates: the n-th key v, then every key < v plus ties == v as needed
    auto pick_from = [&](const uint32_t* pos, size_t m) {
        auto position = [pos](size_t j) { return pos ? pos[j] : static_cast<uint32_t>(j); };
        s.keys.resize(m);
        for (size_t j = 0; j < m; ++j) s.keys[j] = float_key(scores[position(j)]);
        const int32_t v = kth_key(s.keys.data(), m, n - 1, s.bucket);
        for (size_t j = 0; j < m; ++j)
            if (s.keys[j] < v) out.push_back(id_at(position(j)));
        for (size_t j = 0; j < m && out.size() < n; ++j)
            if (s.keys[j] == v) out.push_back(id_at(position(j)));
    };

    if (count >= kMinSampled) {
        const size_t m = count / kStride;
        const size_t rank = std::min(m - 1, static_cast<size_t>(kSlack * n * m / count) + kSlackAbs);
        s.sample.resize(m);
        for (size_t j = 0; j < m; ++j) s.sample[j] = float_key(scores[j * kStride]);
        const float threshold = key_float(kth_key(s.sample.data(), m, rank, s.bucket));
        s.positions.resize(count + kLanes);
        const size_t kept = positions_at_most(scores, count, threshold, s.positions.data());
        if (kept >= n) return pick_from(s.positions.data(), kept);
    }
    pick_from(nullptr, count);
}

// Approximately the n smallest: every score ≤ the sampled rank-n quantile (≈ n ids, unordered).
// For selections whose size is only a tuning knob (fine cells); falls back to exact for small counts.
inline void select_about(const float* scores, const uint32_t* ids, size_t count, size_t n, std::vector<uint32_t>& out,
                         SelectScratch& s) {
    using namespace select_detail;
    if (n == 0 || n >= count || count < kMinSampled) return select_smallest(scores, ids, count, n, out, s);
    const size_t m = count / kStride;
    const size_t rank = std::min(m - 1, n * m / count);
    s.sample.resize(m);
    for (size_t j = 0; j < m; ++j) s.sample[j] = float_key(scores[j * kStride]);
    const float threshold = key_float(kth_key(s.sample.data(), m, rank, s.bucket));
    out.resize(count + kLanes);
    const size_t kept = positions_at_most(scores, count, threshold, out.data());
    out.resize(kept);
    if (ids)
        for (auto& v : out) v = ids[v];
}

}  // namespace hh
