// Selection of the n smallest scores (unordered) for IVFGraphIndex queries, where candidate lists run to
// thousands: a threshold is estimated from every stride-th score with slack, the scores at or below it are gathered in
// one (AVX2 when available) pass, and the exact n are picked among those ~1.5 n survivors by an MSB radix select on
// order-preserving int32 keys. Falls back to selecting over everything when the sample threshold was too tight.
// Ties at the cut go to the lowest positions, so results are deterministic. Scores must not be NaN.
#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <vector>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace tq::ivf_graph {
struct SelectScratch {
  std::vector<int32_t> sample, keys;
  std::vector<uint32_t> positions, bucket;
};

namespace select_detail {
constexpr size_t stride = 17;       // prime: coprime to the cells per list, so chain-ordered cells sample evenly
constexpr size_t min_sampled = 512;  // below this, selecting over everything is cheapest
constexpr float slack = 1.5f;
constexpr size_t slack_rows = 8;
constexpr size_t lanes = 8;
constexpr size_t nth_cutoff = 96;  // radix passes stop at this many candidates

// Order-preserving int32 key of a float: a < b <=> key(a) < key(b) for non-NaN floats.
inline int32_t float_key(float value) {
  const auto bits = std::bit_cast<int32_t>(value);
  return bits ^ ((bits >> 31) & 0x7FFFFFFF);
}
inline float key_float(int32_t key) { return std::bit_cast<float>(key ^ ((key >> 31) & 0x7FFFFFFF)); }

inline size_t positions_at_most_scalar(const float* scores, size_t count, float threshold, uint32_t* out) {
  size_t kept = 0;
  for (size_t i = 0; i < count; ++i) {
    out[kept] = uint32_t(i);
    kept += scores[i] <= threshold;
  }
  return kept;
}
#if defined(__x86_64__) || defined(__i386__)
// For each 8-lane mask: its set lanes packed to the front.
inline const std::array<std::array<uint32_t, lanes>, 256>& compress_table() {
  static const auto table = [] {
    std::array<std::array<uint32_t, lanes>, 256> t{};
    for (unsigned mask = 0; mask < 256; ++mask) {
      size_t k = 0;
      for (uint32_t lane = 0; lane < lanes; ++lane)
        if (mask >> lane & 1) t[mask][k++] = lane;
    }
    return t;
  }();
  return table;
}
// Whole groups of 8 scores only; the caller handles the tail.
__attribute__((target("avx2"))) inline size_t positions_at_most_avx2(const float* scores, size_t count,
                                                                     float threshold, uint32_t* out) {
  const auto& table = compress_table();
  const __m256 limit = _mm256_set1_ps(threshold);
  const __m256i lane_ids = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
  size_t kept = 0, i = 0;
  for (; i + lanes <= count; i += lanes) {
    const unsigned mask = unsigned(_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(scores + i), limit, _CMP_LE_OQ)));
    const __m256i order = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(table[mask].data()));
    const __m256i positions = _mm256_add_epi32(_mm256_permutevar8x32_epi32(lane_ids, order), _mm256_set1_epi32(int(i)));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + kept), positions);
    kept += size_t(std::popcount(mask));
  }
  return kept;
}
__attribute__((target("avx2"))) inline void float_keys_avx2(const float* scores, size_t count, int32_t* out) {
  const __m256i mask = _mm256_set1_epi32(0x7FFFFFFF);
  size_t i = 0;
  for (; i + lanes <= count; i += lanes) {
    const __m256i bits = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(scores + i));
    const __m256i keys = _mm256_xor_si256(bits, _mm256_and_si256(_mm256_srai_epi32(bits, 31), mask));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), keys);
  }
  for (; i < count; ++i) out[i] = float_key(scores[i]);
}
#endif
// Positions i with scores[i] <= threshold, ascending (out needs count + lanes capacity); returns how many.
inline size_t positions_at_most(const float* scores, size_t count, float threshold, uint32_t* out) {
#if defined(__x86_64__) || defined(__i386__)
  static const bool avx2 = __builtin_cpu_supports("avx2");
  if (avx2) {
    const size_t body = count / lanes * lanes;
    size_t kept = positions_at_most_avx2(scores, body, threshold, out);
    for (size_t i = body; i < count; ++i) {
      out[kept] = uint32_t(i);
      kept += scores[i] <= threshold;
    }
    return kept;
  }
#endif
  return positions_at_most_scalar(scores, count, threshold, out);
}

// Exact rank-th smallest key (0-based) by 8-bit MSB radix passes, then nth_element on the last few. keys unchanged.
inline int32_t kth_key(const int32_t* keys, size_t count, size_t rank, std::vector<uint32_t>& bucket) {
  constexpr uint32_t sign_flip = 0x80000000u;
  bucket.resize(count);
  uint32_t low = ~uint32_t{0}, high = 0;
  for (size_t i = 0; i < count; ++i) {
    const uint32_t u = uint32_t(keys[i]) ^ sign_flip;
    bucket[i] = u;
    low = std::min(low, u);
    high = std::max(high, u);
  }
  uint32_t* data = bucket.data();
  while (count > nth_cutoff && low < high) {
    const unsigned top = 31u - unsigned(std::countl_zero(low ^ high));
    const unsigned shift = top >= 7u ? top - 7u : 0u;
    uint32_t histogram[256]{};
    size_t i = 0;
    for (; i + 2 <= count; i += 2) {
      ++histogram[(data[i] >> shift) & 0xFFu];
      ++histogram[(data[i + 1] >> shift) & 0xFFu];
    }
    if (i < count) ++histogram[(data[i] >> shift) & 0xFFu];
    size_t below = 0;
    unsigned digit = 0;
    for (; digit < 256 && below + histogram[digit] <= rank; ++digit) below += histogram[digit];
    rank -= below;
    size_t next = 0;
    for (size_t j = 0; j < count; ++j) {
      const uint32_t v = data[j];
      data[next] = v;
      next += (((v >> shift) & 0xFFu) == digit);
    }
    low = ~uint32_t{0};
    high = 0;
    for (size_t j = 0; j < next; ++j) {
      low = std::min(low, data[j]);
      high = std::max(high, data[j]);
    }
    count = next;
  }
  if (low == high) return int32_t(low ^ sign_flip);
  std::nth_element(data, data + rank, data + count);
  return int32_t(data[rank] ^ sign_flip);
}

// The threshold below which about `rank` of every stride-th score lie.
inline float sampled_threshold(const float* scores, size_t count, size_t n, float extra, size_t extra_rows,
                               SelectScratch& s) {
  const size_t sampled = count / stride;
  const size_t rank = std::min(sampled - 1, size_t(extra * float(n) * float(sampled) / float(count)) + extra_rows);
  s.sample.resize(sampled);
  for (size_t j = 0; j < sampled; ++j) s.sample[j] = float_key(scores[j * stride]);
  return key_float(kth_key(s.sample.data(), sampled, rank, s.bucket));
}
}  // namespace select_detail

// Positions of the n smallest scores (unordered); ties at the cut go to the lowest positions.
inline void select_smallest(const float* scores, size_t count, size_t n, std::vector<uint32_t>& out,
                            SelectScratch& s) {
  using namespace select_detail;
  out.clear();
  if (n >= count) {
    for (size_t i = 0; i < count; ++i) out.push_back(uint32_t(i));
    return;
  }
  if (n == 0) return;
  auto pick = [&](const uint32_t* positions, size_t m) {
    s.keys.resize(m);
    int32_t* const keys_ptr = s.keys.data();
    if (!positions) {
#if defined(__x86_64__) || defined(__i386__)
      static const bool avx2 = __builtin_cpu_supports("avx2");
      if (avx2 && m >= lanes) {
        float_keys_avx2(scores, m, keys_ptr);
      } else {
        for (size_t j = 0; j < m; ++j) keys_ptr[j] = float_key(scores[j]);
      }
#else
      for (size_t j = 0; j < m; ++j) keys_ptr[j] = float_key(scores[j]);
#endif
    } else {
      for (size_t j = 0; j < m; ++j) keys_ptr[j] = float_key(scores[positions[j]]);
    }
    const int32_t cut = kth_key(keys_ptr, m, n - 1, s.bucket);
    out.resize(m);
    uint32_t* const dst = out.data();
    size_t kept = 0;
    if (!positions) {
      for (size_t j = 0; j < m; ++j) {
        dst[kept] = uint32_t(j);
        kept += (keys_ptr[j] < cut);
      }
      for (size_t j = 0; j < m && kept < n; ++j) {
        dst[kept] = uint32_t(j);
        kept += (keys_ptr[j] == cut);
      }
    } else {
      for (size_t j = 0; j < m; ++j) {
        dst[kept] = positions[j];
        kept += (keys_ptr[j] < cut);
      }
      for (size_t j = 0; j < m && kept < n; ++j) {
        dst[kept] = positions[j];
        kept += (keys_ptr[j] == cut);
      }
    }
    out.resize(kept);
  };
  if (count >= min_sampled) {
    const float threshold = sampled_threshold(scores, count, n, slack, slack_rows, s);
    s.positions.resize(count + lanes);
    const size_t kept = positions_at_most(scores, count, threshold, s.positions.data());
    if (kept >= n) return pick(s.positions.data(), kept);
  }
  pick(nullptr, count);
}

// About the n smallest (every score at or below the sampled rank-n quantile), for widths that are only a tuning knob;
// exact below min_sampled.
inline void select_about(const float* scores, size_t count, size_t n, std::vector<uint32_t>& out, SelectScratch& s) {
  using namespace select_detail;
  if (n == 0 || n >= count || count < min_sampled) return select_smallest(scores, count, n, out, s);
  const float threshold = sampled_threshold(scores, count, n, 1.0f, 0, s);
  out.resize(count + lanes);
  out.resize(positions_at_most(scores, count, threshold, out.data()));
}
}  // namespace tq::ivf_graph
