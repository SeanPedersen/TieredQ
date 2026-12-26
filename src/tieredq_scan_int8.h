// Shared fast-cache geometry, metadata and builders for nibble lookup and signed int8 levels.
#pragma once
#include "tieredq_block_array.h"
#include "tieredq_layout.h"
#include "tieredq_lookup_layout.h"
#include "tieredq/tieredq.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <omp.h>
#include <stdexcept>
#include <vector>

namespace tq::tieredq_detail {
constexpr size_t fast_scan_block_docs = 16;
constexpr size_t fast_scan_coordinates_per_group = 4;
constexpr size_t fast_scan_vector_docs = 4;
constexpr size_t fast_scan_vector_bytes = fast_scan_vector_docs * fast_scan_coordinates_per_group;
constexpr size_t fast_scan_group_bytes = fast_scan_block_docs * fast_scan_coordinates_per_group;
constexpr size_t fast_scan_quant_max = 127;
constexpr int x86_fast_level_max=63,arm_fast_level_max=127;
struct FastScanLookupCache;
struct FastScanCache {
  size_t count = 0, dimensions = 0, groups = 0, blocks = 0;
  std::shared_ptr<FastScanLookupCache> lookup; // x86 query-specific byte tables for narrow tiers
  int level_max = 127;
  BlockArray<int8_t> levels;           // signed numerical levels
  // Per-document scale and correction as binary16 bits (legacy / TieredQFastBlocks) or compact per-centroid
  // 8+8 metadata: y = f_lo[cid] + f_step[cid] * factor_q, factor = y * y; correction = c_lo[cid] + c_step[cid] * correction_q.
  bool compact_meta = false;
  BlockArray<uint16_t> factor, correction;
  BlockArray<uint8_t> factor_q, correction_q;
  std::vector<float> f_lo, f_step, c_lo, c_step;
  std::vector<uint8_t> cal_seen;
  float factor_at(size_t doc, int fixed_cid = -1) const {
    if (!compact_meta) return half_decode(factor[doc]);
    const size_t cid = fixed_cid >= 0 ? size_t(fixed_cid) : size_t(centroid[doc]);
    const float y = f_lo[cid] + f_step[cid] * float(factor_q[doc]);
    return y * y;
  }
  float correction_at(size_t doc, int fixed_cid = -1) const {
    if (!compact_meta) return half_decode(correction[doc]);
    const size_t cid = fixed_cid >= 0 ? size_t(fixed_cid) : size_t(centroid[doc]);
    return c_lo[cid] + c_step[cid] * float(correction_q[doc]);
  }
  BlockArray<uint8_t> centroid;
  std::vector<float> level_scale;      // per tier
  std::vector<uint8_t> tier_of;        // per coded rank; 0xFF for group padding
  // Bytes of one 16-document block in `levels`.
  size_t level_block_bytes() const { return groups * fast_scan_group_bytes; }
};

inline size_t fast_level_position(size_t groups,size_t doc,size_t rank) {
  const size_t lane=doc%fast_scan_block_docs;
  return doc/fast_scan_block_docs*groups*fast_scan_group_bytes+rank/fast_scan_coordinates_per_group*fast_scan_group_bytes+
      lane/fast_scan_vector_docs*fast_scan_vector_bytes+lane%fast_scan_vector_docs*fast_scan_coordinates_per_group+
      rank%fast_scan_coordinates_per_group;
}

inline uint32_t read_code(const uint8_t* doc, uint32_t offset, uint32_t bits) {
  uint32_t value = uint32_t(doc[offset/8]) >> (offset%8);
  if (offset%8 + bits > 8) value |= uint32_t(doc[offset/8+1]) << (8 - offset%8);
  return value & ((1u<<bits)-1);
}

// 16-byte-aligned per-centroid compact metadata folded with a query's centroid_scores and correction_weights.
// Built once per query/list scan in L1 (<= 4 KiB for K <= 256) without mutating query.centroid_scores.
struct alignas(16) CompactCentroidMeta {
  float cen;    // centroid_scores[c] + correction_weights[c] * c_lo[c]
  float cw;     // correction_weights[c] * c_step[c]
  float f_lo;   // cache.f_lo[c]
  float f_step; // cache.f_step[c]
};

constexpr size_t compact_meta_max_centroids = 256;
constexpr float compact_meta_levels = 255.0f;

inline void build_compact_centroid_meta(const FastScanCache& cache, const std::vector<float>& centers,
    const std::vector<float>& corrections, CompactCentroidMeta* out) {
  const size_t k = cache.f_lo.size();
  for (size_t c = 0; c < k; ++c) {
    out[c] = {centers[c] + corrections[c] * cache.c_lo[c],
              corrections[c] * cache.c_step[c],
              cache.f_lo[c],
              cache.f_step[c]};
  }
}

inline CompactCentroidMeta single_compact_centroid_meta(const FastScanCache& cache, const std::vector<float>& centers,
    const std::vector<float>& corrections, size_t cid) {
  return {centers[cid] + corrections[cid] * cache.c_lo[cid],
          corrections[cid] * cache.c_step[cid],
          cache.f_lo[cid],
          cache.f_step[cid]};
}

inline uint8_t quantize_u8_affine(float value, float lo, float inv_step) {
  if (!(inv_step > 0.0f)) return 0;
  const long q = std::lround((value - lo) * inv_step);
  return uint8_t(std::clamp<long>(q, 0L, long(compact_meta_levels)));
}

// Updates per-centroid [lo, step] calibration for incoming rows [base_doc, base_doc + count), re-quantizing
// any previously stored rows whose centroid bounds expanded, and quantizes the new batch into factor_q/correction_q.
inline void calibrate_compact_metadata(FastScanCache& cache, size_t base_doc, size_t count,
    size_t stride, size_t code_bytes, size_t num_centroids, const uint8_t* rows) {
  if (cache.f_lo.size() != num_centroids) {
    cache.f_lo.assign(num_centroids, 0.0f);
    cache.f_step.assign(num_centroids, 0.0f);
    cache.c_lo.assign(num_centroids, 0.0f);
    cache.c_step.assign(num_centroids, 0.0f);
    cache.cal_seen.assign(num_centroids, 0);
  }
  if (!count) return;
  const Layout layout{code_bytes};
  constexpr float inf = std::numeric_limits<float>::infinity();
  std::vector<float> b_fmin(num_centroids, inf), b_fmax(num_centroids, -inf);
  std::vector<float> b_cmin(num_centroids, inf), b_cmax(num_centroids, -inf);
  std::vector<uint8_t> b_seen(num_centroids, 0);
  for (size_t i = 0; i < count; ++i) {
    const uint8_t* row = rows + i * stride;
    const uint8_t cid = row[code_bytes];
    if (cid >= num_centroids)
      throw std::runtime_error("TieredQ: invalid centroid id while building fast scan");
    const float f = layout.factor(row);
    const float c = layout.correction(row);
    if (!std::isfinite(f) || !std::isfinite(c))
      throw std::runtime_error("TieredQ: nonfinite fp16 metadata");
    const float sf = std::sqrt(std::max(0.0f, f));
    b_seen[cid] = 1;
    if (sf < b_fmin[cid]) b_fmin[cid] = sf;
    if (sf > b_fmax[cid]) b_fmax[cid] = sf;
    if (c < b_cmin[cid]) b_cmin[cid] = c;
    if (c > b_cmax[cid]) b_cmax[cid] = c;
  }
  std::vector<float> old_flo(num_centroids), old_fstep(num_centroids);
  std::vector<float> old_clo(num_centroids), old_cstep(num_centroids);
  std::vector<uint8_t> need_f(num_centroids, 0), need_c(num_centroids, 0);
  bool any_requant = false;
  for (size_t c = 0; c < num_centroids; ++c) {
    if (!b_seen[c]) continue;
    if (!cache.cal_seen[c]) {
      cache.f_lo[c] = b_fmin[c];
      cache.f_step[c] = b_fmax[c] > b_fmin[c] ? (b_fmax[c] - b_fmin[c]) / compact_meta_levels : 0.0f;
      cache.c_lo[c] = b_cmin[c];
      cache.c_step[c] = b_cmax[c] > b_cmin[c] ? (b_cmax[c] - b_cmin[c]) / compact_meta_levels : 0.0f;
      cache.cal_seen[c] = 1;
      continue;
    }
    const float old_fhi = cache.f_lo[c] + compact_meta_levels * cache.f_step[c];
    if (b_fmin[c] < cache.f_lo[c] || b_fmax[c] > old_fhi) {
      old_flo[c] = cache.f_lo[c]; old_fstep[c] = cache.f_step[c]; need_f[c] = 1; any_requant = true;
      const float lo = std::min(cache.f_lo[c], b_fmin[c]), hi = std::max(old_fhi, b_fmax[c]);
      cache.f_lo[c] = lo;
      cache.f_step[c] = hi > lo ? (hi - lo) / compact_meta_levels : 0.0f;
    }
    const float old_chi = cache.c_lo[c] + compact_meta_levels * cache.c_step[c];
    if (b_cmin[c] < cache.c_lo[c] || b_cmax[c] > old_chi) {
      old_clo[c] = cache.c_lo[c]; old_cstep[c] = cache.c_step[c]; need_c[c] = 1; any_requant = true;
      const float lo = std::min(cache.c_lo[c], b_cmin[c]), hi = std::max(old_chi, b_cmax[c]);
      cache.c_lo[c] = lo;
      cache.c_step[c] = hi > lo ? (hi - lo) / compact_meta_levels : 0.0f;
    }
  }
  std::vector<float> inv_fstep(num_centroids, 0.0f), inv_cstep(num_centroids, 0.0f);
  for (size_t c = 0; c < num_centroids; ++c) {
    if (cache.f_step[c] > 0.0f) inv_fstep[c] = 1.0f / cache.f_step[c];
    if (cache.c_step[c] > 0.0f) inv_cstep[c] = 1.0f / cache.c_step[c];
  }
  if (any_requant && base_doc > 0) {
    if (cache.centroid.empty())
      throw std::runtime_error("TieredQ: cannot append to implicit-centroid compact storage");
#pragma omp parallel for schedule(static) if(base_doc >= 4096 && !omp_in_parallel())
    for (size_t doc = 0; doc < base_doc; ++doc) {
      const uint8_t c = cache.centroid[doc];
      if (need_f[c]) {
        const float sf = old_flo[c] + old_fstep[c] * float(cache.factor_q[doc]);
        cache.factor_q[doc] = quantize_u8_affine(sf, cache.f_lo[c], inv_fstep[c]);
      }
      if (need_c[c]) {
        const float co = old_clo[c] + old_cstep[c] * float(cache.correction_q[doc]);
        cache.correction_q[doc] = quantize_u8_affine(co, cache.c_lo[c], inv_cstep[c]);
      }
    }
  }
#pragma omp parallel for schedule(static) if(count >= 1024 && !omp_in_parallel())
  for (size_t i = 0; i < count; ++i) {
    const uint8_t* row = rows + i * stride;
    const size_t doc = base_doc + i;
    const uint8_t c = row[code_bytes];
    cache.centroid[doc] = c;
    const float sf = std::sqrt(std::max(0.0f, layout.factor(row)));
    const float co = layout.correction(row);
    cache.factor_q[doc] = quantize_u8_affine(sf, cache.f_lo[c], inv_fstep[c]);
    cache.correction_q[doc] = quantize_u8_affine(co, cache.c_lo[c], inv_cstep[c]);
  }
}

inline void build_fast_scan_metadata(FastScanCache& cache, size_t padded,
    size_t stride, size_t code_bytes, size_t num_centroids, const uint8_t* rows, bool compact_meta = false) {
  cache.compact_meta = compact_meta;
  cache.centroid.assign(padded, 0);
  if (compact_meta) {
    cache.factor_q.assign(padded, 0);
    cache.correction_q.assign(padded, 0);
    calibrate_compact_metadata(cache, 0, cache.count, stride, code_bytes, num_centroids, rows);
    return;
  }
  cache.factor.assign(padded,0); cache.correction.assign(padded,0);
  const Layout layout{code_bytes};
  for (size_t doc=0;doc<cache.count;++doc) {
    const uint8_t* row=rows+doc*stride;
    if (row[code_bytes]>=num_centroids)
      throw std::runtime_error("TieredQ: invalid centroid id while building fast scan");
    cache.centroid[doc]=row[code_bytes];
    cache.factor[doc]=layout.half(row,layout.factor_offset()); cache.correction[doc]=layout.half(row,layout.correction_offset());
  }
}

inline std::shared_ptr<FastScanCache> build_fast_scan_cache(
    const std::vector<std::vector<float>>& levels, const std::vector<TieredQTier>& tiers,
    size_t dimensions, size_t count, size_t stride, size_t code_bytes, size_t num_centroids,
    int level_max, const uint8_t* rows, bool compact_meta = false) {
  auto cache = std::make_shared<FastScanCache>();
  cache->count = count; cache->dimensions = dimensions; cache->level_max = level_max;
  cache->groups = (dimensions + fast_scan_coordinates_per_group - 1) / fast_scan_coordinates_per_group;
  cache->blocks = (count + fast_scan_block_docs - 1) / fast_scan_block_docs;
  cache->tier_of.assign(dimensions, 0xFF);
  cache->level_scale.resize(tiers.size());
  for (size_t ti=0; ti<tiers.size(); ++ti)
    for (uint32_t j=0; j<tiers[ti].dimensions; ++j) cache->tier_of[tiers[ti].start + j] = uint8_t(ti);
  const size_t padded=cache->blocks*fast_scan_block_docs;
  std::vector<std::vector<int8_t>> quantized(tiers.size());
  for (size_t ti=0; ti<tiers.size(); ++ti) {
    const auto& book = levels.at(tiers[ti].bits);
    float peak = 0;
    for (float value : book) peak = std::max(peak, std::fabs(value));
    const float scale = peak > 0 && level_max ? peak / float(level_max) : 1.0f;
    cache->level_scale[ti] = scale;
    quantized[ti].resize(book.size());
    for (size_t c=0; c<book.size(); ++c)
      quantized[ti][c] = int8_t(std::clamp<long>(std::lround(book[c] / scale), -long(level_max), long(level_max)));
  }
  cache->levels.assign(cache->blocks * cache->level_block_bytes(), 0);
  build_fast_scan_metadata(*cache,padded,stride,code_bytes,num_centroids,rows,compact_meta);
  for (size_t doc=0; doc<count; ++doc) {
    const uint8_t* row = rows + doc*stride;
    for (size_t rank=0; rank<dimensions; ++rank) {
      const size_t ti = cache->tier_of[rank];
      const auto& tier = tiers[ti];
      const uint8_t code = uint8_t(read_code(row, tier.bit_offset + (rank-tier.start)*tier.bits, tier.bits));
      cache->levels[fast_level_position(cache->groups,doc,rank)] = quantized[ti][code];
    }
  }
  return cache;
}
} // namespace tq::tieredq_detail
