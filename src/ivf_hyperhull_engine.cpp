// IVFHyperHullIndex query engine (ivf_hyperhull_engine.h). Scores are squared-distance estimates (smaller is better)
// with query-only constants dropped:
//   fine cell f : |c_f|^2 - 2 <z, c_f>
//   sketch x    : cell(f_x) + |e_x|^2 + 2 <c_f, e_x> + o_x^2 - 2 <z, e_x> - 2 gamma o_q o_x   (e_x = z_x - c_f)
// where o is the norm outside the PCA subspace. The MSB pass scores each code as 4 * msb + 1.5 and moves the energy
// of the unseen dims into o (bit-plane layout: ivf_hyperhull_state.h).
#include "ivf_hyperhull_engine.h"
#include "ivf_hyperhull_projector.h"
#include "ivf_hyperhull_select.h"
#include "tieredq_blas_threads.h"
#include "tieredq_train_linalg.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <numeric>
#include <omp.h>

namespace tq::hyperhull {
namespace {
constexpr float int8_max = 127.0f;
constexpr float msb_center = 1.5f;  // mean of the two unseen LSBs
constexpr float msb_step = 4.0f;
constexpr uint32_t expanded_bit = uint32_t{1} << 31;
constexpr uint32_t record_mask = expanded_bit - 1;
constexpr size_t final_ahead = 3;

// Row-major out (rows x outputs) = a (rows x inner, leading dimension lda) * b^T (b: outputs x inner).
void gemm_abt(const float* a, size_t rows, size_t inner, size_t lda, const float* b, size_t outputs, float* out) {
  const char transpose = 'T', normal = 'N';
  const int m = int(outputs), n = int(rows), k = int(inner), ldb = int(inner), ld_a = int(lda), ldc = int(outputs);
  const float one = 1.0f, zero = 0.0f;
  tieredq_detail::TrainingLinalg::get().gemm(&transpose, &normal, &m, &n, &k, &one, b, &ldb, a, &ld_a, &zero, out,
                                             &ldc);
}
}  // namespace

QueryEngine::QueryEngine(const IVFHyperHullIndex::State& state, const IVFHyperHullSearch& params,
                         const float* input_rows)
    : state_(state), params_(params), kernels_(kernels(params.kernel)), input_rows_(input_rows),
      tail_blocks_(suffix_blocks(state.pca_dims)), suffix_bytes_(hyperhull::suffix_bytes(state.pca_dims)),
      pos_score_(state.fines()), pos_epoch_(state.fines(), 0), seen_((state.rows + 63) / 64, 0) {}

void QueryEngine::route(const float* queries, size_t count) {
  const size_t dims = state_.dimensions(), pca = state_.pca_dims;
  z_.resize(count * pca);
  gemm_abt(queries, count, dims, dims, state_.basis.data(), pca, z_.data());
  resid_.resize(count);
  for (size_t j = 0; j < count; ++j) {
    float* z = z_.data() + j * pca;
    float z_norm2 = 0, centered2 = 0;
    for (size_t p = 0; p < pca; ++p) {
      z[p] -= state_.basis_offset[p];
      z_norm2 += z[p] * z[p];
    }
    const float* q = queries + j * dims;
    for (size_t d = 0; d < dims; ++d) centered2 += (q[d] - state_.mean[d]) * (q[d] - state_.mean[d]);
    resid_[j] = std::sqrt(std::max(centered2 - z_norm2, 0.0f));
  }
  coarse_scores(count);
}

void QueryEngine::route_projected(const float* z, const float* outside2, size_t count) {
  z_.assign(z, z + count * state_.pca_dims);
  resid_.resize(count);
  for (size_t j = 0; j < count; ++j) resid_[j] = std::sqrt(std::max(outside2[j], 0.0f));
  coarse_scores(count);
}

void QueryEngine::coarse_scores(size_t count) {
  const size_t lists = state_.lists;
  coarse_.resize(count * lists);
  gemm_abt(z_.data(), count, state_.coarse_dims, state_.pca_dims, state_.coarse.data(), lists, coarse_.data());
  for (size_t j = 0; j < count; ++j)
    for (size_t c = 0; c < lists; ++c) coarse_[j * lists + c] = state_.coarse_norm[c] - 2.0f * coarse_[j * lists + c];
}

QueryEngine::Weights QueryEngine::quantize(const float* z, const float* lo, const float* step) {
  const size_t pca = state_.pca_dims;
  float max_abs = 0, offset = 0;
  for (size_t d = 0; d < pca; ++d) {
    max_abs = std::max(max_abs, std::abs(z[d] * step[d]));
    offset += z[d] * lo[d];
  }
  return {max_abs > 0 ? max_abs / int8_max : 1.0f, offset};
}

namespace {
void quantized_weights(const float* z, const float* step, size_t dims, float scale, std::vector<int8_t>& out) {
  out.resize(dims);
  for (size_t d = 0; d < dims; ++d) out[d] = int8_t(std::lrintf(z[d] * step[d] / scale));
}
// sum_{d < plane_dims} z_d (lo_d + 1.5 step_d): the offset of the MSB pass
float msb_offset(const float* z, const float* lo, const float* step) {
  float offset = 0;
  for (size_t d = 0; d < plane_dims; ++d) offset += z[d] * (lo[d] + msb_center * step[d]);
  return offset;
}
}  // namespace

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

void QueryEngine::scan_sketches(const float* z, float resid) {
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
  const float p1_resid_weight = 2.0f * s.config.gamma * std::sqrt(resid * resid + tail_norm2);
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
    kernels_.plane_scores(sketch_w_.data(), s.sketch_hi.data() + size_t(first) * plane_bytes, count,
                          s.sketch_hi_terms.data() + 2 * size_t(first), pos_score_[pos] + p1_offset, p1_scale,
                          p1_resid_weight, hi_dots_.data() + at, scores_.data() + at);
    at += count;
  }
  const size_t rerank = params_.rerank;
  const size_t target = params_.refine > 0 ? std::max<size_t>(params_.refine, rerank) : rerank;
  select_smallest(scores_.data(), scores_.size(), target, selection_, select_);
  if (params_.refine == 0 || selection_.size() <= rerank) {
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
  for (size_t i = 0; i < positions_.size(); ++i) {
    const uint32_t rec = positions_[i];
    const float* terms = s.sketch_full_terms.data() + 2 * size_t(rec);
    const int32_t dot = 4 * hi_dots_[selection_[i]] + suffix_dots_[i];
    exact_[i] = terms[0] + sketch_offset_ + pos_score_[s.record_cell[rec]] + sketch_scale_ * float(dot) -
               resid_weight_ * terms[1];
  }
  select_smallest(exact_.data(), exact_.size(), rerank, selection_, select_);
  for (auto& sel : selection_) sel = positions_[sel];
}

void QueryEngine::append_final(const float* query, const uint32_t* records, size_t count) {
  const auto& s = state_;
  const size_t dims = s.dimensions();
  if (input_rows_) {
    for (size_t i = 0; i < count; ++i)
      best_.emplace_back(kernels_.l2_f32(query, input_rows_ + size_t(s.ids[records[i]]) * dims, dims), records[i]);
    return;
  }
  if (s.config.final_stage == IVFHyperHullFinal::fp16) {
    auto row = [&](size_t i) { return s.fp16.data() + size_t(records[i]) * dims; };
    for (size_t i = 0; i < count; ++i) {
      if (i + final_ahead < count) kernel_detail::prefetch_bytes(row(i + final_ahead), dims * sizeof(uint16_t));
      best_.emplace_back(kernels_.l2_fp16(query, row(i), dims), records[i]);
    }
    return;
  }
  auto row = [&](size_t i) { return s.sq8.data() + size_t(records[i]) * dims; };
  for (size_t i = 0; i < count; ++i) {
    if (i + final_ahead < count) kernel_detail::prefetch_bytes(row(i + final_ahead), dims);
    best_.emplace_back(kernels_.l2_sq8(centered_.data(), s.sq8_step.data(), row(i), dims), records[i]);
  }
}

void QueryEngine::expand(const float* query) {
  const auto& s = state_;
  const size_t degree = s.graph_k, fan = std::min<size_t>(params_.expand_k, degree);
  touched_.clear();
  auto first_visit = [&](uint32_t rec) {
    uint64_t& word = seen_[rec / 64];
    const uint64_t bit = uint64_t{1} << (rec % 64);
    if (word & bit) return false;
    word |= bit;
    touched_.push_back(rec);
    return true;
  };
  for (const auto& b : best_) first_visit(b.second & record_mask);
  for (uint32_t hop = 0; hop < params_.hops; ++hop) {
    const size_t from = std::min<size_t>(params_.expand_from, best_.size());
    std::partial_sort(best_.begin(), best_.begin() + std::ptrdiff_t(from), best_.end());
    positions_.clear();
    for (size_t i = 0; i < from; ++i) {
      if (best_[i].second & expanded_bit) continue;
      const uint32_t* neighbours = s.graph.data() + size_t(best_[i].second) * degree;
      best_[i].second |= expanded_bit;
      for (size_t j = 0; j < fan; ++j)
        if (first_visit(neighbours[j])) positions_.push_back(neighbours[j]);
    }
    if (positions_.empty()) break;
    const size_t count = positions_.size();
    hi_dots_.resize(count);
    suffix_dots_.resize(count);
    kernels_.plane_rows(sketch_w_.data(), s.sketch_hi.data(), plane_bytes, positions_.data(), count, hi_dots_.data());
    kernels_.suffix_rows(sketch_w_.data(), tail_blocks_, s.sketch_suffix.data(), suffix_bytes_, positions_.data(),
                         count, suffix_dots_.data());
    scores_.resize(count);
    for (size_t i = 0; i < count; ++i) {
      const uint32_t rec = positions_[i];
      const float* terms = s.sketch_full_terms.data() + 2 * size_t(rec);
      scores_[i] = terms[0] + sketch_offset_ + cell_score(s.record_cell[rec]) +
                   sketch_scale_ * float(4 * hi_dots_[i] + suffix_dots_[i]) - resid_weight_ * terms[1];
    }
    select_smallest(scores_.data(), count, params_.expand_exact, selection_, select_);
    for (auto& sel : selection_) sel = positions_[sel];
    append_final(query, selection_.data(), selection_.size());
  }
  for (const uint32_t rec : touched_) seen_[rec / 64] = 0;
}

void QueryEngine::finish(size_t slot, const float* query, size_t k, std::vector<Scored>& out) {
  const auto& s = state_;
  if (++epoch_ == 0) {
    std::fill(pos_epoch_.begin(), pos_epoch_.end(), 0);
    epoch_ = 1;
  }
  const float* z = z_.data() + slot * s.pca_dims;
  select_smallest(coarse_.data() + slot * s.lists, s.lists, params_.shortlist, coarse_sel_, select_);
  std::sort(coarse_sel_.begin(), coarse_sel_.end());
  rank_fine_cells(z);
  scan_sketches(z, resid_[slot]);

  best_.clear();
  if (!input_rows_ && s.config.final_stage == IVFHyperHullFinal::sq8) {
    centered_.resize(s.dimensions());
    for (size_t d = 0; d < s.dimensions(); ++d) centered_[d] = query[d] - s.sq8_lo[d];
  }
  append_final(query, selection_.data(), selection_.size());
  if (params_.hops > 0 && s.graph_k > 0 && !best_.empty()) expand(query);
  const size_t found = std::min(k, best_.size());
  std::partial_sort(best_.begin(), best_.begin() + std::ptrdiff_t(found), best_.end());
  out.resize(found);
  for (size_t i = 0; i < found; ++i) out[i] = {best_[i].first, best_[i].second & record_mask};
}

namespace {
// graph = best k of each record's found edges (rows x found_k, no_row = empty; self skipped) plus the reverse edges,
// ties by record: deterministic and independent of the thread count. A reverse edge is stored as the position of the
// forward edge in found (Position: uint32_t whenever rows x found_k fits); its source is position / found_k. Each
// record's edges are written into its own found slots, which are then compacted to rows x k in place.
template <class Position>
std::vector<uint32_t> merge_graph(size_t rows, size_t k, std::vector<float> dist, std::vector<uint32_t> found,
                                  size_t found_k) {
  auto valid = [&](size_t at, size_t rec) { return found[at] != no_row && found[at] != rec; };
  std::vector<std::atomic<uint32_t>> degree(rows);
  for (auto& d : degree) d.store(0, std::memory_order_relaxed);
#pragma omp parallel for schedule(static)
  for (size_t r = 0; r < rows; ++r)
    for (size_t j = 0; j < found_k; ++j)
      if (valid(r * found_k + j, r)) degree[found[r * found_k + j]].fetch_add(1, std::memory_order_relaxed);
  std::vector<size_t> reverse_begin(rows + 1, 0);
  for (size_t r = 0; r < rows; ++r) reverse_begin[r + 1] = reverse_begin[r] + degree[r].load();
  for (size_t r = 0; r < rows; ++r) degree[r].store(0, std::memory_order_relaxed);
  std::vector<Position> reverse(reverse_begin[rows]);
#pragma omp parallel for schedule(static)
  for (size_t r = 0; r < rows; ++r)
    for (size_t j = 0; j < found_k; ++j) {
      const size_t at = r * found_k + j;
      if (valid(at, r)) reverse[reverse_begin[found[at]] + degree[found[at]].fetch_add(1)] = Position(at);
    }
  std::vector<std::atomic<uint32_t>>().swap(degree);
#pragma omp parallel
  {
    std::vector<Scored> candidates;
#pragma omp for schedule(static)
    for (size_t r = 0; r < rows; ++r) {
      candidates.clear();
      for (size_t j = 0; j < found_k; ++j)
        if (valid(r * found_k + j, r)) candidates.emplace_back(dist[r * found_k + j], found[r * found_k + j]);
      for (size_t e = reverse_begin[r]; e < reverse_begin[r + 1]; ++e)
        candidates.emplace_back(dist[reverse[e]], uint32_t(size_t(reverse[e]) / found_k));
      std::sort(candidates.begin(), candidates.end());
      uint32_t* slot = found.data() + r * found_k;  // read above; no other record reads it from here on
      size_t filled = 0;
      for (size_t i = 0; i < candidates.size() && filled < k; ++i)
        if (std::find(slot, slot + filled, candidates[i].second) == slot + filled) slot[filled++] = candidates[i].second;
      for (; filled < k; ++filled) slot[filled] = uint32_t(r);  // self: always already seen by expansion
    }
  }
  dist = {};
  reverse = {};
  for (size_t r = 1; r < rows; ++r)
    std::copy_n(found.data() + r * found_k, k, found.data() + r * k);  // destination ends before the source
  found.resize(rows * k);
  found.shrink_to_fit();
  return found;
}
}  // namespace

void build_graph(IVFHyperHullIndex::State& state, const float* rows, const HeldProjections* held,
                 const float* outside2, const IVFHyperHullSearch& params) {
  const size_t n = state.rows, k = state.config.graph_k, found_k = k + 1, pca = state.pca_dims;
  const size_t dims = state.dimensions(), block = QueryEngine::block_queries;
  IVFHyperHullSearch self = params;
  self.hops = 0;
  std::vector<float> dist(n * found_k, std::numeric_limits<float>::infinity());
  std::vector<uint32_t> found(n * found_k, no_row);
  const size_t blocks = (n + block - 1) / block;
  const tieredq_detail::BlasThreads single_blas(1);
#pragma omp parallel
  {
    QueryEngine engine(state, self, rows);
    std::vector<float> z_block(held ? block * pca : 0), outside_block(held ? block : 0);
    std::vector<float> query_block(held ? 0 : block * dims);
    std::vector<Scored> best;
#pragma omp for schedule(dynamic, 1)
    for (size_t b = 0; b < blocks; ++b) {
      const size_t first = b * block, count = std::min(block, n - first);
      if (held) {
        for (size_t j = 0; j < count; ++j) {
          const size_t row = state.ids[first + j];
          held->copy_row(row, z_block.data() + j * pca);
          outside_block[j] = outside2[row];
        }
        engine.route_projected(z_block.data(), outside_block.data(), count);
      } else {
        for (size_t j = 0; j < count; ++j)
          std::copy_n(rows + size_t(state.ids[first + j]) * dims, dims, query_block.data() + j * dims);
        engine.route(query_block.data(), count);
      }
      for (size_t j = 0; j < count; ++j) {
        const size_t rec = first + j;
        engine.finish(j, rows + size_t(state.ids[rec]) * dims, found_k, best);
        for (size_t t = 0; t < best.size(); ++t) {
          dist[rec * found_k + t] = best[t].first;
          found[rec * found_k + t] = best[t].second;
        }
      }
    }
  }
  const bool short_positions = n * found_k <= size_t(std::numeric_limits<uint32_t>::max());
  state.graph = short_positions ? merge_graph<uint32_t>(n, k, std::move(dist), std::move(found), found_k)
                                : merge_graph<size_t>(n, k, std::move(dist), std::move(found), found_k);
  state.graph_k = uint32_t(k);
}
}  // namespace tq::hyperhull
