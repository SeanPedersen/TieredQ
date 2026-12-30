// IVFGraphIndex query engine (ivf_graph_engine.h). Scores are squared-distance estimates (smaller is better)
// with query-only constants dropped:
//   fine cell f : |c_f|^2 - 2 <z, c_f>
//   sketch x    : cell(f_x) + |e_x|^2 + 2 <c_f, e_x> + o_x^2 - 2 <z, e_x> - 2 gamma o_q o_x   (e_x = z_x - c_f)
//   nav_q4 x    : |z_hat_x|^2 + o_x^2 - 2 <z, z_hat_x> - 2 gamma o_q o_x
// where o is the norm outside the PCA subspace. The MSB pass scores each code as 4 * msb + 1.5 and moves the energy
// of the unseen dims into o (bit-plane layout: ivf_graph_state.h).
#include "ivf_graph_engine.h"
#include "ivf_graph_select.h"
#include "tieredq_train_linalg.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <functional>
#include <numeric>
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define TQ_IVFG_ENG_X86 1
#elif defined(__aarch64__)
#include <arm_neon.h>
#define TQ_IVFG_ENG_NEON 1
#endif

namespace tq::ivf_graph {
namespace {
constexpr float int8_max = 127.0f;
constexpr float msb_center = 1.5f;  // mean of the two unseen LSBs
constexpr float msb_step = 4.0f;
constexpr uint32_t expanded_bit = uint32_t{1} << 31;
constexpr uint32_t record_mask = expanded_bit - 1;
constexpr size_t final_ahead = 3;
constexpr float i16_dot_budget = 2.0e9f;  // keeps sum_d (255 * w_d) strictly inside int32
constexpr float i16_max_weight = 16383.0f;

// Row-major out (rows x outputs) = a (rows x inner, leading dimension lda) * b^T (b: outputs x inner).
void gemm_abt(const float* a, size_t rows, size_t inner, size_t lda, const float* b, size_t outputs, float* out) {
  const char transpose = 'T', normal = 'N';
  const int m = int(outputs), n = int(rows), k = int(inner), ldb = int(inner), ld_a = int(lda), ldc = int(outputs);
  const float one = 1.0f, zero = 0.0f;
  tieredq_detail::TrainingLinalg::get().gemm(&transpose, &normal, &m, &n, &k, &one, b, &ldb, a, &ld_a, &zero, out,
                                             &ldc);
}
}  // namespace

QueryEngine::QueryEngine(const IVFGraphIndex::State& state, const IVFGraphSearch& params,
                         const float* input_rows, bool nav_only, bool skip_exact)
    : state_(state), params_(params), kernels_(kernels(params.kernel)), input_rows_(input_rows),
      nav_only_(nav_only && state.has_nav()), skip_exact_(skip_exact), tail_blocks_(suffix_blocks(state.pca_dims)),
      suffix_bytes_(ivf_graph::suffix_bytes(state.pca_dims)), nav_blocks_(state.nav_blocks()),
      nav_bytes_(state.nav_bytes()), tq_stride_(state.tq_plan.row_bytes), pos_score_(state.fines()),
      pos_epoch_(state.fines(), 0), seen_((state.rows + 63) / 64, 0) {}

void QueryEngine::configure(const IVFGraphSearch& params) {
  params_ = params;
  kernels_ = kernels(params.kernel);
}

std::unique_ptr<EnginePool::Entry> EnginePool::acquire(const IVFGraphIndex::State& state,
                                                       const IVFGraphSearch& params) {
  std::unique_ptr<Entry> entry;
  {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (!idle_.empty()) {
      entry = std::move(idle_.back());
      idle_.pop_back();
    }
  }
  if (!entry) return std::make_unique<Entry>(Entry{QueryEngine(state, params), {}});
  entry->engine.configure(params);
  return entry;
}

void EnginePool::release(std::unique_ptr<Entry> entry) {
  const std::lock_guard<std::mutex> lock(mutex_);
  idle_.push_back(std::move(entry));
}

void QueryEngine::route(const float* queries, size_t count) {
  const size_t dims = state_.dimensions(), pca = state_.pca_dims;
  z_.resize(count * pca);
  if (count == 1)
    kernels_.gemv_abt(queries, dims, state_.basis.data(), pca, z_.data());
  else
    gemm_abt(queries, count, dims, dims, state_.basis.data(), pca, z_.data());
  resid_.resize(count);
  const bool has_outside = dims > pca;
  for (size_t j = 0; j < count; ++j) {
    float* z = z_.data() + j * pca;
    float z_norm2 = 0;
    for (size_t p = 0; p < pca; ++p) {
      z[p] -= state_.basis_offset[p];
      if (has_outside) z_norm2 += z[p] * z[p];
    }
    if (has_outside) {
      const float centered2 = kernels_.l2_f32(queries + j * dims, state_.mean.data(), dims);
      resid_[j] = std::sqrt(std::max(centered2 - z_norm2, 0.0f));
    } else {
      resid_[j] = 0.0f;
    }
  }
  coarse_scores(count);
  tq_deferred_ = false;
  if (!input_rows_ && !nav_only_ && state_.config.final_stage == IVFGraphFinal::tieredq &&
      state_.tq_codec->manifolds() == 1) {
    // Small cosine/ip batches are memory-bandwidth bound on the FP32 GEMM basis; FP16 panels cut traffic 2x.
    const bool small = count <= 4 && state_.config.final_metric != TieredQMetric::l2;
    tq_deferred_ = small && tieredq_detail::TieredQAccess::defers_centroids(*state_.tq_codec);
    if (tq_deferred_)
      tieredq_detail::TieredQAccess::project_ranks(*state_.tq_codec, queries, count, tq_lifted_, tq_correction_,
                                                   tq_queries_);
    else if (small)
      tq_queries_ = state_.tq_codec->query_weights(queries, count);
    else
      tq_queries_ = state_.tq_codec->query_weights_gemm(queries, count);
  } else {
    tq_queries_.clear();
  }
}

void QueryEngine::route_projected(const float* z, const float* outside2, size_t count) {
  z_.assign(z, z + count * state_.pca_dims);
  resid_.resize(count);
  for (size_t j = 0; j < count; ++j) resid_[j] = std::sqrt(std::max(outside2[j], 0.0f));
  coarse_scores(count);
  tq_queries_.clear();
}

void QueryEngine::coarse_scores(size_t count) {
  const size_t lists = state_.lists;
  coarse_.resize(count * lists);
  if (count == 1)
    kernels_.gemv_abt(z_.data(), state_.coarse_dims, state_.coarse.data(), lists, coarse_.data());
  else
    gemm_abt(z_.data(), count, state_.coarse_dims, state_.pca_dims, state_.coarse.data(), lists, coarse_.data());
  for (size_t j = 0; j < count; ++j)
    for (size_t c = 0; c < lists; ++c) coarse_[j * lists + c] = state_.coarse_norm[c] - 2.0f * coarse_[j * lists + c];
}

namespace {
#ifdef TQ_IVFG_ENG_X86
inline bool eng_has_avx2_fma() {
  static const bool supported = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
  return supported;
}

__attribute__((target("avx2,fma"), always_inline)) inline float hsum256_eng(__m256 v) {
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 0x55));
  return _mm_cvtss_f32(s);
}

__attribute__((target("avx2,fma"), always_inline)) inline float hmax256_eng(__m256 v) {
  __m128 m = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  m = _mm_max_ps(m, _mm_movehl_ps(m, m));
  m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 0x55));
  return _mm_cvtss_f32(m);
}

__attribute__((target("avx2,fma"))) void quantize_stats_avx2(const float* z, const float* lo, const float* step,
                                                             size_t pca, float& max_abs, float& offset) {
  const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
  __m256 vmax = _mm256_setzero_ps(), voff = _mm256_setzero_ps();
  size_t d = 0;
  for (; d + 8 <= pca; d += 8) {
    const __m256 zv = _mm256_loadu_ps(z + d);
    vmax = _mm256_max_ps(vmax, _mm256_and_ps(_mm256_mul_ps(zv, _mm256_loadu_ps(step + d)), abs_mask));
    voff = _mm256_fmadd_ps(zv, _mm256_loadu_ps(lo + d), voff);
  }
  max_abs = hmax256_eng(vmax);
  offset = hsum256_eng(voff);
  for (; d < pca; ++d) {
    max_abs = std::max(max_abs, std::abs(z[d] * step[d]));
    offset += z[d] * lo[d];
  }
}

__attribute__((target("avx2,fma"))) void quantized_weights_avx2(const float* z, const float* step, size_t dims,
                                                                float inv_scale, int8_t* out) {
  const __m256 vinv = _mm256_set1_ps(inv_scale);
  size_t d = 0;
  for (; d + 16 <= dims; d += 16) {
    const __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(z + d), _mm256_loadu_ps(step + d)), vinv));
    const __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(z + d + 8), _mm256_loadu_ps(step + d + 8)), vinv));
    const __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
    const __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out + d), _mm_packs_epi16(p0, p1));
  }
  for (; d < dims; ++d) out[d] = int8_t(std::lrintf(z[d] * step[d] * inv_scale));
}

__attribute__((target("avx2,fma"))) float msb_offset_avx2(const float* z, const float* lo, const float* step) {
  const __m256 vc = _mm256_set1_ps(msb_center);
  __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
  size_t d = 0;
  for (; d + 16 <= plane_dims; d += 16) {
    const __m256 t0 = _mm256_fmadd_ps(vc, _mm256_loadu_ps(step + d), _mm256_loadu_ps(lo + d));
    const __m256 t1 = _mm256_fmadd_ps(vc, _mm256_loadu_ps(step + d + 8), _mm256_loadu_ps(lo + d + 8));
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(z + d), t0, acc0);
    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(z + d + 8), t1, acc1);
  }
  float offset = hsum256_eng(_mm256_add_ps(acc0, acc1));
  for (; d < plane_dims; ++d) offset += z[d] * (lo[d] + msb_center * step[d]);
  return offset;
}

__attribute__((target("avx2,fma"))) void prepare_sq8_avx2(const float* query, const float* sq8_lo,
                                                          const float* sq8_step, size_t dims, float* centered,
                                                          int16_t* sq8_w, float& sq8_w_scale, float& query_norm2) {
  const __m256 v128 = _mm256_set1_ps(128.0f);
  const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
  __m256 vnorm = _mm256_setzero_ps(), vmax = _mm256_setzero_ps();
  size_t d = 0;
  for (; d + 8 <= dims; d += 8) {
    const __m256 st = _mm256_loadu_ps(sq8_step + d);
    const __m256 u = _mm256_sub_ps(_mm256_loadu_ps(query + d), _mm256_loadu_ps(sq8_lo + d));
    _mm256_storeu_ps(centered + d, u);
    const __m256 uc = _mm256_fnmadd_ps(v128, st, u);
    vnorm = _mm256_fmadd_ps(uc, uc, vnorm);
    vmax = _mm256_max_ps(vmax, _mm256_and_ps(_mm256_mul_ps(uc, st), abs_mask));
  }
  float norm2 = hsum256_eng(vnorm), max_w = hmax256_eng(vmax);
  for (; d < dims; ++d) {
    const float u = query[d] - sq8_lo[d];
    centered[d] = u;
    const float uc = u - 128.0f * sq8_step[d];
    norm2 += uc * uc;
    max_w = std::max(max_w, std::abs(uc * sq8_step[d]));
  }
  const float limit = std::min(i16_max_weight, i16_dot_budget / (255.0f * float(std::max<size_t>(dims, 1))));
  sq8_w_scale = max_w > 0 ? max_w / limit : 1.0f;
  const float inv = 1.0f / sq8_w_scale;
  const __m256 vinv = _mm256_set1_ps(inv);
  __m256i vsum = _mm256_setzero_si256();
  d = 0;
  for (; d + 8 <= dims; d += 8) {
    const __m256 st = _mm256_loadu_ps(sq8_step + d);
    const __m256 uc = _mm256_fnmadd_ps(v128, st, _mm256_loadu_ps(centered + d));
    const __m256i wi = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_mul_ps(uc, st), vinv));
    vsum = _mm256_add_epi32(vsum, wi);
    const __m128i packed = _mm_packs_epi32(_mm256_castsi256_si128(wi), _mm256_extracti128_si256(wi, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(sq8_w + d), packed);
  }
  alignas(32) int32_t tmp[8];
  _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), vsum);
  int64_t w_sum = int64_t(tmp[0]) + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
  for (; d < dims; ++d) {
    const float uc = centered[d] - 128.0f * sq8_step[d];
    const int16_t w = int16_t(std::lrintf(uc * sq8_step[d] * inv));
    sq8_w[d] = w;
    w_sum += w;
  }
  query_norm2 = norm2 + 256.0f * sq8_w_scale * float(w_sum);
}
#elif defined(TQ_IVFG_ENG_NEON)
void quantize_stats_neon(const float* z, const float* lo, const float* step, size_t pca, float& max_abs,
                         float& offset) {
  float32x4_t vmax = vdupq_n_f32(0), voff = vdupq_n_f32(0);
  size_t d = 0;
  for (; d + 4 <= pca; d += 4) {
    const float32x4_t zv = vld1q_f32(z + d);
    vmax = vmaxq_f32(vmax, vabsq_f32(vmulq_f32(zv, vld1q_f32(step + d))));
    voff = vfmaq_f32(voff, zv, vld1q_f32(lo + d));
  }
  max_abs = vmaxvq_f32(vmax);
  offset = vaddvq_f32(voff);
  for (; d < pca; ++d) {
    max_abs = std::max(max_abs, std::abs(z[d] * step[d]));
    offset += z[d] * lo[d];
  }
}

void quantized_weights_neon(const float* z, const float* step, size_t dims, float inv_scale, int8_t* out) {
  size_t d = 0;
  for (; d + 8 <= dims; d += 8) {
    const int32x4_t i0 = vcvtnq_s32_f32(vmulq_n_f32(vmulq_f32(vld1q_f32(z + d), vld1q_f32(step + d)), inv_scale));
    const int32x4_t i1 = vcvtnq_s32_f32(vmulq_n_f32(vmulq_f32(vld1q_f32(z + d + 4), vld1q_f32(step + d + 4)), inv_scale));
    const int16x8_t p16 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
    vst1_s8(out + d, vqmovn_s16(p16));
  }
  for (; d < dims; ++d) out[d] = int8_t(std::lrintf(z[d] * step[d] * inv_scale));
}

float msb_offset_neon(const float* z, const float* lo, const float* step) {
  constexpr size_t lanes = 4, chains = 4;
  static_assert(plane_dims % (lanes * chains) == 0);
  float32x4_t sums[chains];
  for (auto& chain : sums) chain = vdupq_n_f32(0);
  for (size_t d = 0; d < plane_dims; d += lanes * chains)
    for (size_t c = 0; c < chains; ++c) {
      const size_t at = d + c * lanes;
      const float32x4_t center = vfmaq_n_f32(vld1q_f32(lo + at), vld1q_f32(step + at), msb_center);
      sums[c] = vfmaq_f32(sums[c], vld1q_f32(z + at), center);
    }
  return vaddvq_f32(vaddq_f32(vaddq_f32(sums[0], sums[1]), vaddq_f32(sums[2], sums[3])));
}

void prepare_sq8_neon(const float* query, const float* sq8_lo, const float* sq8_step, size_t dims, float* centered,
                      int16_t* sq8_w, float& sq8_w_scale, float& query_norm2) {
  const float32x4_t v128 = vdupq_n_f32(128.0f);
  float32x4_t vnorm = vdupq_n_f32(0), vmax = vdupq_n_f32(0);
  size_t d = 0;
  for (; d + 4 <= dims; d += 4) {
    const float32x4_t st = vld1q_f32(sq8_step + d);
    const float32x4_t u = vsubq_f32(vld1q_f32(query + d), vld1q_f32(sq8_lo + d));
    vst1q_f32(centered + d, u);
    const float32x4_t uc = vfmsq_f32(u, v128, st);
    vnorm = vfmaq_f32(vnorm, uc, uc);
    vmax = vmaxq_f32(vmax, vabsq_f32(vmulq_f32(uc, st)));
  }
  float norm2 = vaddvq_f32(vnorm), max_w = vmaxvq_f32(vmax);
  for (; d < dims; ++d) {
    const float u = query[d] - sq8_lo[d];
    centered[d] = u;
    const float uc = u - 128.0f * sq8_step[d];
    norm2 += uc * uc;
    max_w = std::max(max_w, std::abs(uc * sq8_step[d]));
  }
  const float limit = std::min(i16_max_weight, i16_dot_budget / (255.0f * float(std::max<size_t>(dims, 1))));
  sq8_w_scale = max_w > 0 ? max_w / limit : 1.0f;
  const float inv = 1.0f / sq8_w_scale;
  int32x4_t vsum = vdupq_n_s32(0);
  d = 0;
  for (; d + 4 <= dims; d += 4) {
    const float32x4_t st = vld1q_f32(sq8_step + d);
    const float32x4_t uc = vfmsq_f32(vld1q_f32(centered + d), v128, st);
    const int32x4_t wi = vcvtnq_s32_f32(vmulq_n_f32(vmulq_f32(uc, st), inv));
    vsum = vaddq_s32(vsum, wi);
    vst1_s16(sq8_w + d, vqmovn_s32(wi));
  }
  int64_t w_sum = int64_t(vaddvq_s32(vsum));
  for (; d < dims; ++d) {
    const float uc = centered[d] - 128.0f * sq8_step[d];
    const int16_t w = int16_t(std::lrintf(uc * sq8_step[d] * inv));
    sq8_w[d] = w;
    w_sum += w;
  }
  query_norm2 = norm2 + 256.0f * sq8_w_scale * float(w_sum);
}
#endif

void quantized_weights(const float* z, const float* step, size_t dims, float scale, std::vector<int8_t>& out) {
  out.resize(dims);
  const float inv = 1.0f / scale;
#ifdef TQ_IVFG_ENG_X86
  if (eng_has_avx2_fma()) {
    quantized_weights_avx2(z, step, dims, inv, out.data());
    return;
  }
#elif defined(TQ_IVFG_ENG_NEON)
  quantized_weights_neon(z, step, dims, inv, out.data());
  return;
#endif
  for (size_t d = 0; d < dims; ++d) out[d] = int8_t(std::lrintf(z[d] * step[d] * inv));
}
// sum_{d < plane_dims} z_d (lo_d + 1.5 step_d): the offset of the MSB pass
float msb_offset(const float* z, const float* lo, const float* step) {
#ifdef TQ_IVFG_ENG_X86
  if (eng_has_avx2_fma()) return msb_offset_avx2(z, lo, step);
#elif defined(TQ_IVFG_ENG_NEON)
  return msb_offset_neon(z, lo, step);
#endif
  float offset = 0;
  for (size_t d = 0; d < plane_dims; ++d) offset += z[d] * (lo[d] + msb_center * step[d]);
  return offset;
}
}  // namespace

QueryEngine::Weights QueryEngine::quantize(const float* z, const float* lo, const float* step) {
  const size_t pca = state_.pca_dims;
  float max_abs = 0, offset = 0;
#ifdef TQ_IVFG_ENG_X86
  if (eng_has_avx2_fma()) {
    quantize_stats_avx2(z, lo, step, pca, max_abs, offset);
    return {max_abs > 0 ? max_abs / int8_max : 1.0f, offset};
  }
#elif defined(TQ_IVFG_ENG_NEON)
  quantize_stats_neon(z, lo, step, pca, max_abs, offset);
  return {max_abs > 0 ? max_abs / int8_max : 1.0f, offset};
#endif
  for (size_t d = 0; d < pca; ++d) {
    max_abs = std::max(max_abs, std::abs(z[d] * step[d]));
    offset += z[d] * lo[d];
  }
  return {max_abs > 0 ? max_abs / int8_max : 1.0f, offset};
}

void QueryEngine::rank_fine_cells(const float* z) {
  const auto& s = state_;
  const size_t m = s.fine_per_coarse;
  fine_q_ = quantize(z, s.fine_lo.data(), s.fine_step.data());
  quantized_weights(z, s.fine_step.data(), s.pca_dims, fine_q_.scale, fine_w_);

  // MSB pass over every cell of the shortlisted lists
  const size_t cells = coarse_sel_.size() * m;
  const float hi_offset = -2.0f * msb_offset(z, s.fine_lo.data(), s.fine_step.data());
  const float hi_scale = -2.0f * msb_step * fine_q_.scale;
  hi_dots_.resize(cells);
  scores_.resize(cells);
  for (size_t i = 0; i < coarse_sel_.size(); ++i) {
    const size_t first = size_t(coarse_sel_[i]) * m;
    kernels_.plane_rows(fine_w_.data(), s.fine_hi.data() + first * plane_bytes, plane_bytes, nullptr, m,
                        hi_dots_.data() + i * m);
    for (size_t j = 0; j < m; ++j)
      scores_[i * m + j] = s.fine_hi_bias[first + j] + hi_offset + hi_scale * float(hi_dots_[i * m + j]);
  }
  // exact 4-bit scores for the best of them
  const size_t keep = std::min<size_t>(cells, size_t(params_.fine_cells) * 8 / 5 + 96);
  select_about(scores_.data(), cells, keep, selection_, select_);
  positions_.resize(selection_.size());
  for (size_t i = 0; i < selection_.size(); ++i)
    positions_[i] = coarse_sel_[selection_[i] / m] * uint32_t(m) + selection_[i] % m;
  suffix_dots_.resize(positions_.size());
  kernels_.suffix_rows(fine_w_.data(), tail_blocks_, s.fine_suffix.data(), suffix_bytes_, positions_.data(),
                       positions_.size(), suffix_dots_.data());
  const float offset = -2.0f * fine_q_.offset, scale = -2.0f * fine_q_.scale;
  exact_.resize(positions_.size());
  for (size_t i = 0; i < positions_.size(); ++i) {
    const uint32_t pos = positions_[i];
    exact_[i] = s.fine_bias[pos] + offset + scale * float(4 * hi_dots_[selection_[i]] + suffix_dots_[i]);
    pos_score_[pos] = exact_[i];
    pos_epoch_[pos] = epoch_;
  }
  select_smallest(exact_.data(), exact_.size(), params_.fine_cells, selection_, select_);
  fine_sel_.resize(selection_.size());
  for (size_t i = 0; i < selection_.size(); ++i) fine_sel_[i] = positions_[selection_[i]];
  std::sort(fine_sel_.begin(), fine_sel_.end());  // records in address order
}

float QueryEngine::cell_score(uint32_t pos) {
  if (pos_epoch_[pos] == epoch_) return pos_score_[pos];
  const auto& s = state_;
  int32_t hi = 0, suffix = 0;
  kernels_.plane_rows(fine_w_.data(), s.fine_hi.data() + size_t(pos) * plane_bytes, plane_bytes, nullptr, 1, &hi);
  kernels_.suffix_rows(fine_w_.data(), tail_blocks_, s.fine_suffix.data() + size_t(pos) * suffix_bytes_,
                       suffix_bytes_, nullptr, 1, &suffix);
  pos_score_[pos] = s.fine_bias[pos] - 2.0f * fine_q_.offset - 2.0f * fine_q_.scale * float(4 * hi + suffix);
  pos_epoch_[pos] = epoch_;
  return pos_score_[pos];
}

void QueryEngine::scan_sketches(const float* z, float resid, const uint64_t* allowed) {
  const auto& s = state_;
  sketch_q_ = quantize(z, s.sketch_lo.data(), s.sketch_step.data());
  quantized_weights(z, s.sketch_step.data(), s.pca_dims, sketch_q_.scale, sketch_w_);
  sketch_offset_ = -2.0f * sketch_q_.offset;
  sketch_scale_ = -2.0f * sketch_q_.scale;
  resid_weight_ = 2.0f * s.config.gamma * resid;

  // MSB pass over every record of the selected cells
  float tail_norm2 = 0;
  for (size_t d = plane_dims; d < s.pca_dims; ++d) tail_norm2 += z[d] * z[d];
  const float p1_offset = -2.0f * msb_offset(z, s.sketch_lo.data(), s.sketch_step.data());
  const float p1_scale = -2.0f * msb_step * sketch_q_.scale;
  const float p1_resid = 2.0f * s.config.gamma * std::sqrt(resid * resid + tail_norm2);
  const float p1_t0_step = s.sketch_hi_affine.step[0];
  const float p1_resid_step = p1_resid * s.sketch_hi_affine.step[1];
  const float p1_eff_offset = p1_offset + s.sketch_hi_affine.lo[0] - p1_resid * s.sketch_hi_affine.lo[1];
  size_t total = 0;
  for (const uint32_t pos : fine_sel_) total += s.record_offsets[pos + 1] - s.record_offsets[pos];
  records_.resize(total);
  hi_dots_.resize(total);
  scores_.resize(total);
  size_t at = 0;
  for (const uint32_t pos : fine_sel_) {
    const uint32_t first = s.record_offsets[pos], count = s.record_offsets[pos + 1] - first;
    if (!count) continue;
    std::iota(records_.begin() + std::ptrdiff_t(at), records_.begin() + std::ptrdiff_t(at + count), first);
    kernels_.plane_scores_u16(sketch_w_.data(), s.sketch_hi.data() + size_t(first) * plane_bytes, count,
                              s.sketch_hi_terms.data() + 2 * size_t(first), p1_t0_step, pos_score_[pos] + p1_eff_offset,
                              p1_scale, p1_resid_step, hi_dots_.data() + at, scores_.data() + at);
    at += count;
  }
  if (allowed) {
    size_t kept = 0;
    for (size_t i = 0; i < total; ++i) {
      if (!tieredq_detail::test_bit(allowed, records_[i])) continue;
      records_[kept] = records_[i];
      hi_dots_[kept] = hi_dots_[i];
      scores_[kept++] = scores_[i];
    }
    records_.resize(kept);
    hi_dots_.resize(kept);
    scores_.resize(kept);
  }
  const size_t rerank = params_.rerank;
  const size_t target = (params_.refine > 0 && !s.sketch_suffix.empty()) ? std::max<size_t>(params_.refine, rerank) : rerank;
  select_smallest(scores_.data(), scores_.size(), target, selection_, select_);
  if (params_.refine == 0 || s.sketch_suffix.empty() || selection_.size() <= rerank) {
    for (auto& sel : selection_) sel = records_[sel];
    return;
  }
  // exact 4-bit scores of the survivors
  positions_.resize(selection_.size());
  for (size_t i = 0; i < selection_.size(); ++i) positions_[i] = records_[selection_[i]];
  suffix_dots_.resize(positions_.size());
  kernels_.suffix_rows(sketch_w_.data(), tail_blocks_, s.sketch_suffix.data(), suffix_bytes_, positions_.data(),
                       positions_.size(), suffix_dots_.data());
  exact_.resize(positions_.size());
  const float full_t0_step = s.sketch_full_affine.step[0];
  const float full_resid_step = resid_weight_ * s.sketch_full_affine.step[1];
  const float full_eff_offset = sketch_offset_ + s.sketch_full_affine.lo[0] - resid_weight_ * s.sketch_full_affine.lo[1];
  for (size_t i = 0; i < positions_.size(); ++i) {
    const uint32_t rec = positions_[i];
    const uint16_t* terms = s.sketch_full_terms.data() + 2 * size_t(rec);
    const int32_t dot = 4 * hi_dots_[selection_[i]] + suffix_dots_[i];
    exact_[i] = float(terms[0]) * full_t0_step + full_eff_offset + pos_score_[s.record_cell[rec]] +
                sketch_scale_ * float(dot) - full_resid_step * float(terms[1]);
  }
  select_smallest(exact_.data(), exact_.size(), rerank, selection_, select_);
  for (auto& sel : selection_) sel = positions_[sel];
}

void QueryEngine::prepare_nav(const float* z, float resid) {
  const auto& s = state_;
  nav_q_ = quantize(z, s.nav_lo.data(), s.nav_step.data());
  quantized_weights(z, s.nav_step.data(), s.pca_dims, nav_q_.scale, nav_w_);
  const float rw = 2.0f * s.config.gamma * resid;
  nav_t0_step_ = s.nav_affine.step[0];
  nav_offset_ = -2.0f * nav_q_.offset + s.nav_affine.lo[0] - rw * s.nav_affine.lo[1];
  nav_scale_ = -2.0f * nav_q_.scale;
  nav_resid_step_ = rw * s.nav_affine.step[1];
}

float QueryEngine::score_nav(uint32_t rec) const {
  const auto& s = state_;
  const int32_t dot = kernels_.nibble_dot(nav_w_.data(), nav_blocks_, s.nav_q4.data() + size_t(rec) * nav_bytes_);
  const uint16_t* terms = s.nav_terms.data() + 2 * size_t(rec);
  return float(terms[0]) * nav_t0_step_ + nav_offset_ + nav_scale_ * float(dot) - nav_resid_step_ * float(terms[1]);
}

void QueryEngine::prepare_final(size_t slot, const float* query) {
  const auto& s = state_;
  if (!query || input_rows_) return;
  if (s.config.final_stage == IVFGraphFinal::tieredq) {
    if (s.tq_codec->manifolds() > 1) {
      const size_t active = s.tq_codec->manifolds();
      tq_m_queries_.resize(active);
      tq_m_ready_.assign(active, 0);
      tq_m_scale_.assign(active, 2.0f);
      tq_m_offset_.assign(active, 2.0f);
      return;
    }
    if (slot < tq_queries_.size()) {
      tq_query_ = &tq_queries_[slot];
      tq_slot_ = slot;
      if (tq_deferred_) tq_centroid_ready_.assign(s.tq_codec->config().num_centroids, 0);
    } else {
      tq_single_ = s.tq_codec->query_weights(query);
      tq_query_ = &tq_single_;
    }
    if (s.config.final_metric == TieredQMetric::l2) {
      const auto [scale, offset] = tieredq_detail::TieredQAccess::score_map(*s.tq_codec, query);
      tq_dist_scale_ = float(scale);
      tq_dist_offset_ = float(-offset);
    } else {
      tq_dist_scale_ = 2.0f;
      tq_dist_offset_ = 2.0f;
    }
    return;
  }
  if (s.config.final_stage != IVFGraphFinal::sq8) return;
  const size_t dims = s.dimensions();
  centered_.resize(dims);
  sq8_w_.resize(dims);
  // Center the dot product around code 128 so |u|^2 and sq8_norm2 stay near the true vector energy (no cancellation).
#ifdef TQ_IVFG_ENG_X86
  if (eng_has_avx2_fma()) {
    prepare_sq8_avx2(query, s.sq8_lo.data(), s.sq8_step.data(), dims, centered_.data(), sq8_w_.data(), sq8_w_scale_,
                     query_norm2_);
    return;
  }
#elif defined(TQ_IVFG_ENG_NEON)
  prepare_sq8_neon(query, s.sq8_lo.data(), s.sq8_step.data(), dims, centered_.data(), sq8_w_.data(), sq8_w_scale_,
                   query_norm2_);
  return;
#endif
  float norm2 = 0, max_w = 0;
  for (size_t d = 0; d < dims; ++d) {
    const float u = query[d] - s.sq8_lo[d];
    centered_[d] = u;
    const float uc = u - 128.0f * s.sq8_step[d];
    norm2 += uc * uc;
    max_w = std::max(max_w, std::abs(uc * s.sq8_step[d]));
  }
  const float limit = std::min(i16_max_weight, i16_dot_budget / (255.0f * float(std::max<size_t>(dims, 1))));
  sq8_w_scale_ = max_w > 0 ? max_w / limit : 1.0f;
  const float inv = 1.0f / sq8_w_scale_;
  int64_t w_sum = 0;
  for (size_t d = 0; d < dims; ++d) {
    const float uc = centered_[d] - 128.0f * s.sq8_step[d];
    const int16_t w = int16_t(std::lrintf(uc * s.sq8_step[d] * inv));
    sq8_w_[d] = w;
    w_sum += w;
  }
  query_norm2_ = norm2 + 256.0f * sq8_w_scale_ * float(w_sum);
}

void QueryEngine::fill_centroids_of(const uint32_t* records, size_t count) {
  const auto& s = state_;
  constexpr size_t cid_values = 256;
  uint8_t ids[cid_values];
  size_t missing = 0;
  for (size_t i = 0; i < count; ++i) {
    const uint8_t cid = s.tq_codes[size_t(records[i]) * tq_stride_ + s.tq_plan.code_bytes];
    if (tq_centroid_ready_[cid]) continue;
    tq_centroid_ready_[cid] = 1;
    ids[missing++] = cid;
  }
  tieredq_detail::TieredQAccess::fill_centroids(*s.tq_codec, tq_lifted_.data() + tq_slot_ * s.tq_codec->model_dimensions(),
                                                tq_correction_[tq_slot_], ids, missing, tq_queries_[tq_slot_]);
}

void QueryEngine::fill_centroid_tile(uint8_t cid) const {
  const auto& codec = *state_.tq_codec;
  constexpr size_t tile = tieredq_detail::centroid_fill_tile;
  const size_t first = cid / tile * tile;
  uint8_t ids[tile];
  size_t count = 0;
  for (; count < tile && first + count < codec.config().num_centroids; ++count) {
    ids[count] = uint8_t(first + count);
    tq_centroid_ready_[first + count] = 1;
  }
  tieredq_detail::TieredQAccess::fill_centroids(codec, tq_lifted_.data() + tq_slot_ * codec.model_dimensions(),
                                                tq_correction_[tq_slot_], ids, count, tq_queries_[tq_slot_]);
}

float QueryEngine::score_final_fast(const float* query, uint32_t rec) const {
  const auto& s = state_;
  const size_t dims = s.dimensions();
  if (input_rows_) return kernels_.l2_f32(query, input_rows_ + size_t(s.ids[rec]) * dims, dims);
  if (s.config.final_stage == IVFGraphFinal::tieredq) {
    const uint8_t* doc = s.tq_codes.data() + size_t(rec) * tq_stride_;
    if (s.tq_codec->manifolds() > 1) {
      const uint32_t m = s.tq_codec->manifold_of_centroid(doc[s.tq_plan.code_bytes]);
      if (!tq_m_ready_[m]) {
        const TieredQ& sub = s.tq_codec->manifold(m);
        tq_m_queries_[m] = sub.query_weights(query);
        if (s.config.final_metric == TieredQMetric::l2) {
          const auto [scale, offset] = tieredq_detail::TieredQAccess::score_map(sub, query);
          tq_m_scale_[m] = float(scale);
          tq_m_offset_[m] = float(-offset);
        }
        tq_m_ready_[m] = 1;
      }
      const float raw = kernels_.tq_score(s.tq_plans[m], doc, tq_m_queries_[m]);
      return tq_m_offset_[m] - tq_m_scale_[m] * raw;
    }
    if (tq_deferred_ && !tq_centroid_ready_[doc[s.tq_plan.code_bytes]]) fill_centroid_tile(doc[s.tq_plan.code_bytes]);
    const float raw = kernels_.tq_score(s.tq_plan, doc, *tq_query_);
    return tq_dist_offset_ - tq_dist_scale_ * raw;
  }
  if (s.config.final_stage == IVFGraphFinal::fp16)
    return kernels_.l2_fp16(query, s.fp16.data() + size_t(rec) * dims, dims);
  const int32_t dot = kernels_.dot_u8_i16(sq8_w_.data(), s.sq8.data() + size_t(rec) * dims, dims);
  return query_norm2_ + s.sq8_norm2[rec] - 2.0f * sq8_w_scale_ * float(dot);
}

float QueryEngine::score_final_exact(const float* query, uint32_t rec) const {
  const auto& s = state_;
  const size_t dims = s.dimensions();
  if (input_rows_) return kernels_.l2_f32(query, input_rows_ + size_t(s.ids[rec]) * dims, dims);
  if (s.config.final_stage == IVFGraphFinal::tieredq) {
    const uint8_t* doc = s.tq_codes.data() + size_t(rec) * tq_stride_;
    if (s.tq_codec->manifolds() > 1) {
      const uint32_t m = s.tq_codec->manifold_of_centroid(doc[s.tq_plan.code_bytes]);
      if (!tq_m_ready_[m]) {
        const TieredQ& sub = s.tq_codec->manifold(m);
        tq_m_queries_[m] = sub.query_weights(query);
        if (s.config.final_metric == TieredQMetric::l2) {
          const auto [scale, offset] = tieredq_detail::TieredQAccess::score_map(sub, query);
          tq_m_scale_[m] = float(scale);
          tq_m_offset_[m] = float(-offset);
        }
        tq_m_ready_[m] = 1;
      }
      const float raw = kernels_.tq_score(s.tq_plans[m], doc, tq_m_queries_[m]);
      return tq_m_offset_[m] - tq_m_scale_[m] * raw;
    }
    if (tq_deferred_ && !tq_centroid_ready_[doc[s.tq_plan.code_bytes]]) fill_centroid_tile(doc[s.tq_plan.code_bytes]);
    const float raw = kernels_.tq_score(s.tq_plan, doc, *tq_query_);
    return tq_dist_offset_ - tq_dist_scale_ * raw;
  }
  if (s.config.final_stage == IVFGraphFinal::fp16)
    return kernels_.l2_fp16(query, s.fp16.data() + size_t(rec) * dims, dims);
  return kernels_.l2_sq8(centered_.data(), s.sq8_step.data(), s.sq8.data() + size_t(rec) * dims, dims);
}

void QueryEngine::seed_fine_cells(const float* query, bool use_nav) {
  const auto& s = state_;
  const size_t dims = s.dimensions();
  const bool is_sq8 = !use_nav && !input_rows_ && s.config.final_stage == IVFGraphFinal::sq8;
  const bool is_tq = !use_nav && !input_rows_ && s.config.final_stage == IVFGraphFinal::tieredq;
  if (use_nav || is_sq8) {
    for (const uint32_t pos : fine_sel_) {
      const uint32_t first = s.record_offsets[pos], last = s.record_offsets[pos + 1];
      const size_t count = last - first;
      if (!count) continue;
      scores_.resize(count);
      if (use_nav) {
        kernels_.nav_scores_batch(nav_w_.data(), nav_blocks_, s.nav_q4.data() + size_t(first) * nav_bytes_, nav_bytes_,
                                  s.nav_terms.data() + 2 * size_t(first), nullptr, count, nav_t0_step_, nav_offset_,
                                  nav_scale_, nav_resid_step_, scores_.data());
      } else {
        kernels_.sq8_scores_batch(sq8_w_.data(), s.sq8.data() + size_t(first) * dims, dims,
                                  s.sq8_norm2.data() + first, nullptr, count, query_norm2_, -2.0f * sq8_w_scale_,
                                  scores_.data());
      }
      for (size_t i = 0; i < count; ++i) best_.emplace_back(scores_[i], first + uint32_t(i));
    }
    return;
  }
  for (const uint32_t pos : fine_sel_) {
    const uint32_t first = s.record_offsets[pos], last = s.record_offsets[pos + 1];
    for (uint32_t rec = first; rec < last; ++rec) {
      if (rec + final_ahead < last && is_tq)
        kernel_detail::prefetch_bytes(s.tq_codes.data() + size_t(rec + final_ahead) * tq_stride_, tq_stride_);
      best_.emplace_back(score_final_fast(query, rec), rec);
    }
  }
}

void QueryEngine::append_final(const float* query, const uint32_t* records, size_t count, bool use_nav) {
  const auto& s = state_;
  if (use_nav) {
    scores_.resize(count);
    kernels_.nav_scores_batch(nav_w_.data(), nav_blocks_, s.nav_q4.data(), nav_bytes_, s.nav_terms.data(), records,
                              count, nav_t0_step_, nav_offset_, nav_scale_, nav_resid_step_, scores_.data());
    for (size_t i = 0; i < count; ++i) best_.emplace_back(scores_[i], records[i]);
    return;
  }
  const size_t dims = s.dimensions();
  if (input_rows_) {
    for (size_t i = 0; i < count; ++i)
      best_.emplace_back(kernels_.l2_f32(query, input_rows_ + size_t(s.ids[records[i]]) * dims, dims), records[i]);
    return;
  }
  if (s.config.final_stage == IVFGraphFinal::tieredq) {
    const uint8_t* base = s.tq_codes.data();
    if (tq_deferred_) fill_centroids_of(records, count);
    for (size_t i = 0; i < count; ++i) {
      if (i + final_ahead < count)
        kernel_detail::prefetch_bytes(base + size_t(records[i + final_ahead]) * tq_stride_, tq_stride_);
      best_.emplace_back(score_final_fast(query, records[i]), records[i]);
    }
    return;
  }
  if (s.config.final_stage == IVFGraphFinal::fp16) {
    auto row = [&](size_t i) { return s.fp16.data() + size_t(records[i]) * dims; };
    for (size_t i = 0; i < count; ++i) {
      if (i + final_ahead < count) kernel_detail::prefetch_bytes(row(i + final_ahead), dims * sizeof(uint16_t));
      best_.emplace_back(kernels_.l2_fp16(query, row(i), dims), records[i]);
    }
    return;
  }
  scores_.resize(count);
  kernels_.sq8_scores_batch(sq8_w_.data(), s.sq8.data(), dims, s.sq8_norm2.data(), records, count, query_norm2_,
                            -2.0f * sq8_w_scale_, scores_.data());
  for (size_t i = 0; i < count; ++i) best_.emplace_back(scores_[i], records[i]);
}

void QueryEngine::walk_graph(const float* query, uint32_t ef, bool use_nav) {
  const auto& s = state_;
  const size_t dims = s.dimensions();
  const bool is_sq8 = !use_nav && !input_rows_ && s.config.final_stage == IVFGraphFinal::sq8;
  const bool is_fp16 = !use_nav && !input_rows_ && s.config.final_stage == IVFGraphFinal::fp16;
  const bool is_tq = !use_nav && !input_rows_ && s.config.final_stage == IVFGraphFinal::tieredq;
  const size_t beam = std::max<size_t>(ef, 1);

  touched_words_.clear();
  uint64_t* const seen_ptr = seen_.data();
  auto first_visit = [&](uint32_t rec) {
    const uint32_t w = rec >> 6;
    uint64_t& word = seen_ptr[w];
    const uint64_t bit = uint64_t{1} << (rec & 63);
    if (word & bit) return false;
    if (word == 0) touched_words_.push_back(w);
    word |= bit;
    return true;
  };

  // Deduplicate and sort initial seeds into a flat sorted beam (LinearPool).
  size_t unique_seeds = 0;
  for (size_t i = 0; i < best_.size(); ++i) {
    const uint32_t rec = best_[i].second & record_mask;
    if (first_visit(rec)) best_[unique_seeds++] = {best_[i].first, rec};
  }
  best_.resize(unique_seeds);
  if (best_.size() > beam) {
    std::partial_sort(best_.begin(), best_.begin() + std::ptrdiff_t(beam), best_.end());
    best_.resize(beam);
  } else {
    std::sort(best_.begin(), best_.end());
  }
  size_t sz = best_.size();
  best_.resize(beam);
  Scored* const beam_data = best_.data();
  float worst = (sz == beam) ? beam_data[beam - 1].first : std::numeric_limits<float>::infinity();

  const uint32_t* offsets = s.graph_offsets.data();
  const uint32_t* edges = s.graph.data();
  const uint8_t* sq8_data = s.sq8.data();
  const float* sq8_norm2 = s.sq8_norm2.data();
  const uint16_t* fp16_data = s.fp16.data();
  const uint8_t* tq_data = s.tq_codes.data();
  const uint8_t* nav_data = s.nav_q4.data();
  const uint16_t* nav_terms = s.nav_terms.data();

  size_t cur = 0;
  while (cur < sz) {
    const uint32_t node = beam_data[cur].second;
    beam_data[cur].second = node | expanded_bit;
    while (cur < sz && (beam_data[cur].second & expanded_bit)) ++cur;

    const uint32_t begin = offsets[node], end = offsets[node + 1];
    positions_.clear();
    for (uint32_t e = begin; e < end; ++e) {
      const uint32_t nb = edges[e];
      if (!first_visit(nb)) continue;
      positions_.push_back(nb);
      if (use_nav) {
        kernel_detail::prefetch_bytes(nav_data + size_t(nb) * nav_bytes_, nav_bytes_);
        __builtin_prefetch(nav_terms + 2 * size_t(nb));
      } else if (is_sq8) {
        kernel_detail::prefetch_bytes(sq8_data + size_t(nb) * dims, dims);
        __builtin_prefetch(sq8_norm2 + nb);
      } else if (is_fp16) {
        kernel_detail::prefetch_bytes(fp16_data + size_t(nb) * dims, dims * sizeof(uint16_t));
      } else if (is_tq) {
        kernel_detail::prefetch_bytes(tq_data + size_t(nb) * tq_stride_, tq_stride_);
      }
    }
    if (cur < sz) {
      const uint32_t next_node = beam_data[cur].second;
      __builtin_prefetch(offsets + next_node);
      __builtin_prefetch(edges + offsets[next_node]);
    }
    const size_t n_pos = positions_.size();
    if (!n_pos) continue;
    const bool batch_score = use_nav || is_sq8;
    if (batch_score) {
      scores_.resize(n_pos);
      if (use_nav) {
        kernels_.nav_scores_batch(nav_w_.data(), nav_blocks_, nav_data, nav_bytes_, nav_terms, positions_.data(), n_pos,
                                  nav_t0_step_, nav_offset_, nav_scale_, nav_resid_step_, scores_.data());
      } else {
        kernels_.sq8_scores_batch(sq8_w_.data(), sq8_data, dims, sq8_norm2, positions_.data(), n_pos, query_norm2_,
                                  -2.0f * sq8_w_scale_, scores_.data());
      }
    }
    const uint32_t* const pos_ptr = positions_.data();
    const float* const sc_ptr = scores_.data();
    for (size_t pi = 0; pi < n_pos; ++pi) {
      const uint32_t nb = pos_ptr[pi];
      const float d = batch_score ? sc_ptr[pi] : score_final_fast(query, nb);
      if (d >= worst) continue;
      size_t lo = 0, hi = sz;
      while (lo < hi) {
        const size_t mid = (lo + hi) >> 1;
        if (beam_data[mid].first < d) lo = mid + 1;
        else hi = mid;
      }
      if (sz < beam) {
        if (lo < sz) std::move_backward(beam_data + lo, beam_data + sz, beam_data + sz + 1);
        ++sz;
        if (sz == beam) worst = beam_data[beam - 1].first;
      } else if (lo + 1 < beam) {
        std::move_backward(beam_data + lo, beam_data + beam - 1, beam_data + beam);
      }
      beam_data[lo] = {d, nb};
      if (sz == beam) worst = beam_data[beam - 1].first;
      if (lo < cur) cur = lo;
    }
  }
  best_.resize(sz);
  for (const uint32_t w : touched_words_) seen_ptr[w] = 0;
}

bool QueryEngine::first_visit(uint32_t record) {
  const uint32_t word = record >> 6;
  const uint64_t bit = uint64_t{1} << (record & 63);
  if (seen_[word] & bit) return false;
  if (!seen_[word]) touched_words_.push_back(word);
  seen_[word] |= bit;
  return true;
}
void QueryEngine::forget_visits() {
  for (const uint32_t word : touched_words_) seen_[word] = 0;
}

void QueryEngine::walk_allowed(const float* query, uint32_t ef, bool use_nav) {
  const auto& s = state_;
  const size_t beam = std::max<size_t>(ef, 1);
  touched_words_.clear();
  frontier_.clear();  // min-heap of nodes to expand
  kept_.clear();      // max-heap of the best allowed nodes
  const auto full_and_worse = [&](float score) { return kept_.size() == beam && score >= kept_.front().first; };
  const auto take_scored = [&] {
    for (const Scored& hit : best_) {
      if (full_and_worse(hit.first)) continue;
      frontier_.push_back(hit);
      std::push_heap(frontier_.begin(), frontier_.end(), std::greater<>());
      if (!tieredq_detail::test_bit(allowed_, hit.second)) continue;
      if (kept_.size() == beam) {
        std::pop_heap(kept_.begin(), kept_.end());
        kept_.pop_back();
      }
      kept_.push_back(hit);
      std::push_heap(kept_.begin(), kept_.end());
    }
    best_.clear();
  };
  std::erase_if(best_, [&](const Scored& seed) { return !first_visit(seed.second); });
  take_scored();
  while (!frontier_.empty() && !full_and_worse(frontier_.front().first)) {
    const uint32_t node = frontier_.front().second;
    std::pop_heap(frontier_.begin(), frontier_.end(), std::greater<>());
    frontier_.pop_back();
    positions_.clear();
    for (uint32_t e = s.graph_offsets[node]; e < s.graph_offsets[node + 1]; ++e)
      if (first_visit(s.graph[e])) positions_.push_back(s.graph[e]);
    append_final(query, positions_.data(), positions_.size(), use_nav);
    take_scored();
  }
  forget_visits();
  std::sort_heap(kept_.begin(), kept_.end());
  best_.swap(kept_);
}

size_t QueryEngine::rows_in_cells() const {
  size_t rows = 0;
  for (const uint32_t pos : fine_sel_) {
    const uint32_t first = state_.record_offsets[pos], count = state_.record_offsets[pos + 1] - first;
    rows += allowed_ ? tieredq_detail::count_bits(allowed_, first, count) : count;
  }
  return rows;
}

bool QueryEngine::widen_cells(size_t slot, const float* z) {
  const auto& s = state_;
  const IVFGraphSearch given = params_;
  bool scans = true;
  while (scans && rows_in_cells() < needed_ && (params_.shortlist < s.lists || params_.fine_cells < s.fines())) {
    params_.shortlist = uint32_t(std::min<size_t>(s.lists, 2 * size_t(params_.shortlist)));
    params_.fine_cells = uint32_t(std::min<size_t>(s.fines(), 2 * size_t(params_.fine_cells)));
    scans = !scores_directly(scope_);
    if (!scans) break;
    select_smallest(coarse_.data() + slot * s.lists, s.lists, params_.shortlist, coarse_sel_, select_);
    std::sort(coarse_sel_.begin(), coarse_sel_.end());
    rank_fine_cells(z);
  }
  params_ = given;
  return scans;
}

bool QueryEngine::scores_directly(const RowScope& scope) const {
  if (!scope.allowed) return false;
  const auto& s = state_;
  const size_t row_bytes = s.config.final_stage == IVFGraphFinal::tieredq ? tq_stride_
                         : s.config.final_stage == IVFGraphFinal::fp16    ? 2 * s.dimensions()
                                                                          : s.dimensions();
  // What the search would score, in final-store rows. A walk needs 1 / selectivity times its unfiltered nodes; cells
  // were widened for that already. Ranking a cell and scoring a sketch each read one bit plane. Costs are measured, per
  // byte of an SQ8 row.
  constexpr double unseen_neighbours = 0.5, random_access = 3.0, plane_cost = 2.0, decoding_cost = 16.0;
  const double row_cost = s.config.final_stage == IVFGraphFinal::tieredq ? decoding_cost : 1.0;
  const bool walks = params_.ef > 0 && s.graph_k > 0;
  const double walked = random_access * unseen_neighbours * params_.ef * s.graph_k * (s.has_nav() ? double(nav_bytes_) / row_bytes : 1.0);
  const double ranked = double(params_.shortlist) * s.fine_per_coarse;
  const double sketched = double(s.rows) * params_.fine_cells / double(s.fines());
  const double scanned = (ranked + sketched) * plane_cost * plane_bytes / (row_cost * double(row_bytes));
  const double selectivity = double(scope.built) / double(s.rows);
  return double(scope.built) <= (walks ? walked / selectivity : scanned) + params_.rerank;
}

void QueryEngine::merge_records(const float* query, uint32_t first, uint32_t last, const uint64_t* allowed, size_t k,
                                std::vector<Scored>& out) {
  best_.clear();
  records_.clear();
  if (allowed) {
    tieredq_detail::for_each_bit(allowed, first, last, [&](size_t rec) { records_.push_back(uint32_t(rec)); });
  } else {
    records_.resize(last - first);
    std::iota(records_.begin(), records_.end(), first);
  }
  append_final(query, records_.data(), records_.size(), false);
  const auto end = best_.begin() + std::ptrdiff_t(std::min(k, best_.size()));
  std::partial_sort(best_.begin(), end, best_.end());
  if (state_.config.final_stage == IVFGraphFinal::sq8) {
    for (auto hit = best_.begin(); hit != end; ++hit) hit->first = score_final_exact(query, hit->second);
    std::sort(best_.begin(), end);
  }
  const auto middle = std::ptrdiff_t(out.size());
  out.insert(out.end(), best_.begin(), end);
  std::inplace_merge(out.begin(), out.begin() + middle, out.end());
  out.resize(std::min(k, out.size()));
}

void QueryEngine::search_rows(size_t slot, const float* query, size_t k, const RowScope& scope,
                              std::vector<Scored>& out) {
  const auto& s = state_;
  const size_t wanted = std::min(k, scope.built);
  out.clear();
  if (wanted && !scores_directly(scope)) {
    scope_ = scope;
    allowed_ = scope.allowed;
    // The selected cells hold this share of the allowed rows on average, but few when those lie far from the query.
    const size_t share = size_t(double(scope.built) * params_.fine_cells / double(s.fines()));
    needed_ = allowed_ ? std::min(scope.built, std::max({wanted, size_t(params_.rerank), share})) : wanted;
    finish(slot, query, wanted, out);
    allowed_ = nullptr;
    needed_ = 0;
  } else {
    prepare_final(slot, query);
  }
  if (out.size() < wanted) {
    out.clear();
    merge_records(query, 0, uint32_t(s.rows), scope.allowed, k, out);
  }
  if (scope.rows > scope.built) merge_records(query, uint32_t(s.rows), uint32_t(s.total()), scope.allowed, k, out);
}

void QueryEngine::begin_query() {
  if (++epoch_) return;
  std::fill(pos_epoch_.begin(), pos_epoch_.end(), 0);
  epoch_ = 1;
}

uint32_t QueryEngine::nearest_cell(size_t slot) {
  begin_query();
  select_smallest(coarse_.data() + slot * state_.lists, state_.lists, params_.shortlist, coarse_sel_, select_);
  std::sort(coarse_sel_.begin(), coarse_sel_.end());
  rank_fine_cells(z_.data() + slot * state_.pca_dims);
  return fine_sel_.front();
}

void QueryEngine::finish(size_t slot, const float* query, size_t k, std::vector<Scored>& out) {
  const auto& s = state_;
  begin_query();
  const float* z = z_.data() + slot * s.pca_dims;
  select_smallest(coarse_.data() + slot * s.lists, s.lists, params_.shortlist, coarse_sel_, select_);
  std::sort(coarse_sel_.begin(), coarse_sel_.end());
  rank_fine_cells(z);

  best_.clear();
  const bool use_walk = params_.ef > 0 && s.graph_k > 0;
  if (needed_ && !use_walk && !widen_cells(slot, z)) {
    prepare_final(slot, query);
    return;
  }
  const bool use_nav = (use_walk || nav_only_) && s.has_nav();
  if (use_nav) prepare_nav(z, resid_[slot]);
  if (!nav_only_) prepare_final(slot, query);

  const bool direct_seed = use_walk && params_.refine == 0 && params_.fine_cells <= 8 && !input_rows_;
  if (direct_seed) {
    seed_fine_cells(query, use_nav);
  } else {
    scan_sketches(z, resid_[slot], use_walk ? nullptr : allowed_);
    append_final(query, selection_.data(), selection_.size(), use_nav);
  }

  if (use_walk && !best_.empty()) {
    const uint32_t beam = use_nav ? std::max({params_.ef, params_.rerank, uint32_t(k)})
                                  : std::max<uint32_t>(params_.ef, uint32_t(k));
    if (allowed_) walk_allowed(query, beam, use_nav);
    else walk_graph(query, beam, use_nav);
  }

  if (nav_only_) {
    const size_t found = std::min(k, best_.size());
    std::partial_sort(best_.begin(), best_.begin() + std::ptrdiff_t(found), best_.end());
    out.resize(found);
    for (size_t i = 0; i < found; ++i) out[i] = {best_[i].first, best_[i].second & record_mask};
    return;
  }

  const size_t found = std::min(k, best_.size());
  if (use_nav && use_walk) {
    // High-dim nav_q4 walk: rerank the top `rerank` beam candidates on the full-dim final store.
    const size_t rr = std::min<size_t>(best_.size(), std::max<size_t>(found, params_.rerank));
    positions_.resize(rr);
    for (size_t i = 0; i < rr; ++i) positions_[i] = best_[i].second & record_mask;
    best_.clear();
    append_final(query, positions_.data(), rr, false);
    std::partial_sort(best_.begin(), best_.begin() + std::ptrdiff_t(found), best_.end());
    if (!input_rows_ && s.config.final_stage == IVFGraphFinal::sq8) {
      for (size_t i = 0; i < found; ++i) {
        const uint32_t rec = best_[i].second & record_mask;
        best_[i] = {score_final_exact(query, rec), rec};
      }
      std::sort(best_.begin(), best_.begin() + std::ptrdiff_t(found));
    }
    out.resize(found);
    for (size_t i = 0; i < found; ++i) out[i] = {best_[i].first, best_[i].second & record_mask};
    return;
  }

  // Exact rescore of the top-k when SQ8 fast dot was used, so returned scores match -|q - x|^2.
  const bool do_exact = !skip_exact_ && !input_rows_ && s.config.final_stage == IVFGraphFinal::sq8;
  if (!use_walk) std::partial_sort(best_.begin(), best_.begin() + std::ptrdiff_t(found), best_.end());
  if (do_exact) {
    for (size_t i = 0; i < found; ++i) {
      const uint32_t rec = best_[i].second & record_mask;
      best_[i] = {score_final_exact(query, rec), rec};
    }
    std::sort(best_.begin(), best_.begin() + std::ptrdiff_t(found));
  }
  out.resize(found);
  for (size_t i = 0; i < found; ++i) out[i] = {best_[i].first, best_[i].second & record_mask};
}
}  // namespace tq::ivf_graph
