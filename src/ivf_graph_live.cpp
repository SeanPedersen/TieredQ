// Rows added to a built IVFGraphIndex, caller ids, deletion, allow lists and the rebuild that folds the changes in (#54).
// Records are laid out by cell and linked by the graph, so an added row goes behind them into the final store only,
// where every search scores it. Deleted rows stay graph nodes that searches pass through but do not return.
#include "ivf_graph_engine.h"
#include "ivf_graph_state.h"
#include "tieredq_heap.h"
#include "tieredq_io.h"
#include "tieredq_layout.h"
#include "tieredq_parallel.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>

namespace tq {
namespace tqd = tieredq_detail;
using State = IVFGraphIndex::State;

namespace {
constexpr size_t row_limit = size_t{1} << 31;
// Fewer rows would train a poor model for the rows that follow, and scoring them all is cheap.
constexpr size_t min_build_rows = 256;

// Room for more values, growing by an eighth at least so that single additions rarely copy.
template <class V> void reserve_more(V& values, size_t more) {
  constexpr size_t growth_divisor = 8;
  const size_t needed = values.size() + more;
  if (needed > values.capacity()) values.reserve(std::max(needed, values.size() + values.size() / growth_divisor));
}
template <class V, class W> void append(V& values, const W& more) { values.insert(values.end(), more.begin(), more.end()); }

std::shared_ptr<const std::vector<uint32_t>> built_records(const State& s) {
  auto records = s.records.load();
  if (records) return records;
  auto made = std::make_shared<std::vector<uint32_t>>(s.rows);
  for (size_t rec = 0; rec < s.rows; ++rec) (*made)[s.ids[rec]] = uint32_t(rec);
  s.records.store(made);
  return made;
}
// The record of a row: added rows are stored in row order.
size_t record_of(const State& s, const std::vector<uint32_t>& built, size_t row) { return row < s.rows ? built[row] : row; }

std::vector<uint32_t> live_row_numbers(const State& s) {
  std::vector<uint32_t> rows;
  rows.reserve(s.live.live());
  for (size_t row = 0; row < s.total(); ++row)
    if (s.live.alive(row)) rows.push_back(uint32_t(row));
  return rows;
}

void append_final_rows(State& s, const ivf_graph::FinalRows& rows, size_t count) {
  reserve_more(s.sq8, rows.sq8.size());
  reserve_more(s.sq8_norm2, rows.sq8_norm2.size());
  reserve_more(s.fp16, rows.fp16.size());
  reserve_more(s.tq_codes, rows.tq_codes.size());
  reserve_more(s.ids, count);
  append(s.sq8, rows.sq8);
  append(s.sq8_norm2, rows.sq8_norm2);
  append(s.fp16, rows.fp16);
  append(s.tq_codes, rows.tq_codes);
  s.ids.resize(s.ids.size() + count);
  std::iota(s.ids.end() - std::ptrdiff_t(count), s.ids.end(), uint32_t(s.total()));
  s.added += count;
  s.clipped += rows.clipped;
}

ivf_graph::FinalRows stored_rows(const State& s, const std::vector<uint32_t>& rows) {
  ivf_graph::FinalRows out;
  const auto built = built_records(s);
  const auto copy = [&](const auto& store, auto& target, size_t width) {
    if (store.empty()) return;
    for (const uint32_t row : rows) {
      const auto first = store.begin() + std::ptrdiff_t(record_of(s, *built, row) * width);
      target.insert(target.end(), first, first + std::ptrdiff_t(width));
    }
  };
  copy(s.sq8, out.sq8, s.dimensions());
  copy(s.sq8_norm2, out.sq8_norm2, 1);
  copy(s.fp16, out.fp16, s.dimensions());
  copy(s.tq_codes, out.tq_codes, s.tq_plan.row_bytes);
  return out;
}

// Makes rows the added rows of the model there is, without built ones.
void keep_as_added(State& s, const std::vector<uint32_t>& rows) {
  const auto kept = stored_rows(s, rows);
  s.rows = s.added = s.clipped = 0;
  s.record_offsets.assign(s.record_offsets.size(), 0);
  s.fine_hi_bias.assign(s.fine_hi_bias.size(), std::numeric_limits<float>::infinity());
  s.sketch_hi = {}; s.sketch_suffix = {}; s.sketch_hi_terms = {}; s.sketch_full_terms = {};
  s.record_cell = {}; s.nav_terms = {}; s.nav_q4 = {}; s.graph = {};
  s.graph_offsets.assign(s.graph_k ? 1 : 0, 0);
  s.sq8 = {}; s.sq8_norm2 = {}; s.fp16 = {}; s.tq_codes = {}; s.ids = {};
  append_final_rows(s, kept, rows.size());
}

// TieredQ rows as the codec stores them, from the serving layout.
std::vector<uint8_t> codec_rows(const State& s, const std::vector<uint8_t>& served, size_t count) {
  if (!s.tq_plan.compact_meta) return served;
  const size_t code_bytes = s.tq_plan.code_bytes, served_stride = s.tq_plan.row_bytes;
  const size_t stride = s.tq_codec->bytes_per_vector();
  const tqd::Layout layout{code_bytes};
  std::vector<uint8_t> out(tqd::product(count, stride));
  for (size_t i = 0; i < count; ++i) {
    const uint8_t* source = served.data() + i * served_stride;
    uint8_t* target = out.data() + i * stride;
    std::copy_n(source, code_bytes + 1, target);
    const uint8_t centroid = source[code_bytes];
    const auto& plan = s.tq_plans.empty() ? s.tq_plan : s.tq_plans[s.tq_codec->manifold_of_centroid(centroid)];
    const size_t c = centroid - plan.cid_offset;
    const float root = plan.f_lo[c] + plan.f_step[c] * float(source[code_bytes + 1]);
    layout.store_half(target, layout.factor_offset(), root * root);
    layout.store_half(target, layout.correction_offset(), plan.c_lo[c] + plan.c_step[c] * float(source[code_bytes + 2]));
  }
  return out;
}

// Rows as their stored codes describe them.
std::vector<float> decoded_rows(const State& s, const ivf_graph::FinalRows& stored, size_t count) {
  const size_t dims = s.dimensions();
  std::vector<float> out(tqd::product(count, dims));
  if (s.config.final_stage == IVFGraphFinal::tieredq) {
    s.tq_codec->decode(codec_rows(s, stored.tq_codes, count).data(), count, out.data(),
                       TieredQReconstruction::score_equivalent);
    return out;
  }
  const bool halves = s.config.final_stage == IVFGraphFinal::fp16;
  tqd::parallel_for(count, [&](size_t i) {
    for (size_t d = 0; d < dims; ++d) {
      const size_t at = i * dims + d;
      out[at] = halves ? tqd::half_decode(stored.fp16[at]) : s.sq8_lo[d] + s.sq8_step[d] * float(stored.sq8[at]);
    }
  });
  return out;
}

// Gives a rebuilt index the final store of the old one: its model and the stored rows, reordered into next's records.
void take_stored(const State& s, const ivf_graph::FinalRows& stored, State& next) {
  const auto reorder = [&](const auto& source, auto& target, size_t width) {
    if (source.empty()) return;
    target.resize(next.rows * width);
    for (size_t rec = 0; rec < next.rows; ++rec)
      std::copy_n(source.data() + size_t(next.ids[rec]) * width, width, target.data() + rec * width);
  };
  next.sq8_lo = s.sq8_lo;
  next.sq8_step = s.sq8_step;
  next.tq_codec = s.tq_codec;
  next.tq_plan = s.tq_plan;
  next.tq_plans = s.tq_plans;
  reorder(stored.sq8, next.sq8, s.dimensions());
  reorder(stored.sq8_norm2, next.sq8_norm2, 1);
  reorder(stored.fp16, next.fp16, s.dimensions());
  reorder(stored.tq_codes, next.tq_codes, s.tq_plan.row_bytes);
  next.clipped = s.clipped;
}

// The caller's vectors of rows, which must all be there.
std::vector<float> given_rows(const State& s, const std::vector<uint32_t>& rows, const float* vectors,
                              const uint64_t* ids, size_t count) {
  constexpr size_t missing = std::numeric_limits<size_t>::max();
  std::vector<size_t> source(s.total(), missing);
  for (size_t i = 0; i < count; ++i)
    if (const auto row = s.live.find(ids ? ids[i] : i)) source[*row] = i;
  const size_t dims = s.dimensions();
  std::vector<float> out(tqd::product(rows.size(), dims));
  for (size_t i = 0; i < rows.size(); ++i) {
    if (source[rows[i]] == missing)
      throw std::invalid_argument("IVFGraphIndex: no vector for id " + std::to_string(s.live.id(rows[i])));
    std::copy_n(vectors + source[rows[i]] * dims, dims, out.data() + i * dims);
  }
  return out;
}

// The build options, with a list count for the new size unless the caller had chosen one.
IVFGraphConfig rebuild_config(const State& s, size_t rows) {
  IVFGraphConfig config = s.config;
  const bool automatic = !s.rows || config.coarse_lists == IVFGraphConfig::automatic_lists(s.rows);
  config.coarse_lists = automatic ? 0 : uint32_t(std::min<size_t>(config.coarse_lists, rows));
  return config;
}

void require_finite(const float* values, size_t count) {
  if (!std::all_of(values, values + count, [](float value) { return std::isfinite(value); }))
    throw std::invalid_argument("IVFGraphIndex: vectors must be finite");
}
}  // namespace

void ivf_graph::mark_deleted_records(State& s) {
  s.live_records.clear();
  s.deleted_built = 0;
  if (!s.live.any_dead()) return;
  s.live_records.assign(tqd::bit_words(s.total()), ~uint64_t{0});
  for (size_t rec = 0; rec < s.total(); ++rec) {
    if (s.live.alive(s.ids[rec])) continue;
    tqd::clear_bit(s.live_records, rec);
    s.deleted_built += rec < s.rows;
  }
}

size_t IVFGraphIndex::live_size() const { return state_->live.live(); }
size_t IVFGraphIndex::added_rows() const { return state_->added; }
size_t IVFGraphIndex::clipped_rows() const { return state_->clipped; }
bool IVFGraphIndex::contains(uint64_t id) const { return state_->live.find(id).has_value(); }

void IVFGraphIndex::add(const float* rows, size_t count, const uint64_t* ids) {
  if (!count) return;
  State& s = *state_;
  if (!rows) throw std::invalid_argument("IVFGraphIndex: null rows");
  if (count >= row_limit - s.total()) throw std::invalid_argument("IVFGraphIndex: at most 2^31 - 1 rows");
  require_finite(rows, tqd::product(count, s.dimensions()));
  if (ids) s.live.check_new(ids, count);
  append_final_rows(s, ivf_graph::encode_added(s, rows, count), count);
  s.live.append(ids, count);
  if (!s.live_records.empty()) {
    s.live_records.resize(tqd::bit_words(s.total()), 0);
    for (size_t rec = s.total() - count; rec < s.total(); ++rec) tqd::set_bit(s.live_records, rec);
  }
  s.revision = tqd::next_revision();
}

size_t IVFGraphIndex::remove(const uint64_t* ids, size_t count) {
  if (count && !ids) throw std::invalid_argument("IVFGraphIndex: null ids");
  State& s = *state_;
  size_t removed = 0;
  for (size_t i = 0; i < count; ++i) {
    const auto row = s.live.remove(ids[i]);
    if (!row) continue;
    if (s.live_records.empty()) s.live_records.assign(tqd::bit_words(s.total()), ~uint64_t{0});
    tqd::clear_bit(s.live_records, record_of(s, *built_records(s), *row));
    s.deleted_built += *row < s.rows;
    ++removed;
  }
  if (removed) s.revision = tqd::next_revision();
  return removed;
}

TieredQFilter IVFGraphIndex::make_filter(const uint64_t* ids, size_t count) const {
  if (!count) throw std::invalid_argument("IVFGraphIndex: an allow list needs at least one id");
  if (!ids) throw std::invalid_argument("IVFGraphIndex: null ids");
  const State& s = *state_;
  const auto built = built_records(s);
  TieredQFilter filter;
  filter.revision_ = s.revision;
  auto& bits = filter.documents_.emplace_back(tqd::bit_words(s.total()), 0);
  for (size_t i = 0; i < count; ++i) {
    const auto row = s.live.find(ids[i]);
    if (!row) throw std::out_of_range("IVFGraphIndex: id " + std::to_string(ids[i]) + " is not in the index");
    tqd::set_bit(bits, record_of(s, *built, *row));
  }
  filter.rows_ = tqd::count_bits(bits.data(), 0, s.total());
  filter.list_rows_ = {uint32_t(tqd::count_bits(bits.data(), 0, s.rows))};
  return filter;
}

size_t IVFGraphIndex::result_width(size_t k, const TieredQFilter* filter) const {
  return std::min(k, filter ? filter->size() : live_size());
}

void IVFGraphIndex::compact(const float* vectors, const uint64_t* ids, size_t count) {
  State& s = *state_;
  if (!vectors && !s.added && !s.live.any_dead()) return;
  const auto rows = live_row_numbers(s);
  auto live = s.live.compacted();
  if (rows.size() < min_build_rows) {
    keep_as_added(s, rows);
    s.live = std::move(live);
    s.records.store(nullptr);
    ivf_graph::mark_deleted_records(s);
    s.revision = tqd::next_revision();
    s.engines = std::make_shared<ivf_graph::EnginePool>();
    return;
  }
  const auto config = rebuild_config(s, rows.size());
  std::unique_ptr<State> next;
  if (vectors) {
    const auto source = given_rows(s, rows, vectors, ids, count);
    require_finite(source.data(), source.size());
    next = ivf_graph::build_state(config, source.data(), rows.size());
  } else {
    const auto stored = stored_rows(s, rows);
    const auto source = decoded_rows(s, stored, rows.size());
    next = ivf_graph::build_state(config, source.data(), rows.size(), [&](State& built) { take_stored(s, stored, built); });
  }
  next->live = std::move(live);
  *this = IVFGraphIndex(std::move(next));
  tqd::release_freed_heap();
}
}  // namespace tq
