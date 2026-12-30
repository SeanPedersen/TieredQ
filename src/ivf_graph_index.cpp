// IVFGraphIndex: batched search over thread pool workers, accessors and the versioned, checksummed byte format.
#include "ivf_graph_build.h"
#include "ivf_graph_engine.h"
#include "ivf_graph_state.h"
#include "tieredq_io.h"
#include "tieredq_layout.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include "tieredq_parallel.h"
#include <stdexcept>

namespace tq {
namespace {
namespace tqd = tieredq_detail;
using State = IVFGraphIndex::State;
constexpr char magic[8] = {'T', 'Q', 'I', 'V', 'F', 'G', 'R', '1'};
constexpr uint32_t format_version = 5;
constexpr uint32_t changed_version = 7;  // with the added rows and LiveRows
constexpr uint32_t untrained_version = 6;  // the same without the LiveRows' training fit; only read

template <class V> size_t bytes_of(const V& values) { return values.size() * sizeof(typename V::value_type); }

// Little-endian fields passed on in pieces, checksummed on the way.
class Sink {
 public:
  using Write = std::function<void(const void*, size_t)>;
  explicit Sink(Write write) : write_(std::move(write)) {}
  void bytes(const void* data, size_t count) {
    hash_ = tqd::checksum_update(hash_, static_cast<const uint8_t*>(data), count);
    write_(data, count);
  }
  void u32(uint32_t value) { bytes(&value, sizeof(value)); }
  void u64(uint64_t value) { bytes(&value, sizeof(value)); }
  void f32(float value) { bytes(&value, sizeof(value)); }
  uint64_t hash() const { return hash_; }

 private:
  Write write_;
  uint64_t hash_ = tqd::checksum_seed;
};

template <class V> void write_array(Sink& out, const V& values) {
  static_assert(std::endian::native == std::endian::little, "IVFGraphIndex serializes little-endian hosts only");
  out.u64(values.size());
  out.bytes(values.data(), bytes_of(values));
}
template <class V = std::vector<uint32_t>, class R> V read_array(R& in, size_t expected) {
  const uint64_t count = in.u64();
  if (count != expected || tqd::product(expected, sizeof(typename V::value_type)) > in.remaining()) tqd::bad("IVFGraphIndex: array length mismatch");
  V values(expected);
  in.bytes(values.data(), tqd::product(expected, sizeof(typename V::value_type)));
  return values;
}
template <class R> std::vector<float> read_floats(R& in, size_t expected) {
  auto values = read_array<std::vector<float>>(in, expected);
  for (const float v : values)
    if (std::isnan(v)) tqd::bad("IVFGraphIndex: NaN in index");
  return values;
}

void check_index(const State& s) {
  const size_t n = s.rows, total = s.total(), fines = s.fines();
  if (s.record_offsets.front() != 0 || s.record_offsets.back() != n ||
      !std::is_sorted(s.record_offsets.begin(), s.record_offsets.end()))
    tqd::bad("IVFGraphIndex: invalid cell offsets");
  for (size_t rec = 0; rec < total; ++rec)
    if (rec < n ? s.ids[rec] >= n : s.ids[rec] != rec) tqd::bad("IVFGraphIndex: invalid record");
  for (const uint32_t cell : s.record_cell)
    if (cell >= fines) tqd::bad("IVFGraphIndex: invalid record cell");
  for (const uint32_t cell : s.added_cell)
    if (cell >= fines) tqd::bad("IVFGraphIndex: invalid cell of an added row");
  if (s.graph_k > 0) {
    if (s.graph_offsets.size() != n + 1 || s.graph_offsets.front() != 0 || s.graph_offsets.back() != s.graph.size() ||
        !std::is_sorted(s.graph_offsets.begin(), s.graph_offsets.end()))
      tqd::bad("IVFGraphIndex: invalid graph offsets");
  }
  for (const uint32_t neighbour : s.graph)
    if (neighbour >= n) tqd::bad("IVFGraphIndex: invalid graph edge");
  if (s.config.final_stage == IVFGraphFinal::tieredq) {
    if (!s.tq_codec) tqd::bad("IVFGraphIndex: missing TieredQ codec");
    const size_t cb = s.tq_codec->code_bytes();
    const size_t stride = s.tq_plan.compact_meta ? (cb + 3) : s.tq_codec->bytes_per_vector();
    const uint32_t centroids = s.tq_codec->config().num_centroids;
    if (s.tq_codes.size() != tqd::product(total, stride)) tqd::bad("IVFGraphIndex: TieredQ codes size mismatch");
    if (s.tq_plan.compact_meta) {
      if (s.tq_plan.f_lo.size() != centroids || s.tq_plan.f_step.size() != centroids ||
          s.tq_plan.c_lo.size() != centroids || s.tq_plan.c_step.size() != centroids)
        tqd::bad("IVFGraphIndex: invalid TieredQ compact calibration");
      for (size_t rec = 0; rec < total; ++rec) {
        if (s.tq_codes[rec * stride + cb] >= centroids) tqd::bad("IVFGraphIndex: invalid TieredQ centroid id");
      }
    } else {
      const tqd::Layout layout{cb};
      for (size_t rec = 0; rec < total; ++rec) {
        const uint8_t* doc = s.tq_codes.data() + rec * stride;
        if (doc[cb] >= centroids) tqd::bad("IVFGraphIndex: invalid TieredQ centroid id");
        layout.validate_payload(doc);
      }
    }
  }
}

void check_search(const IVFGraphSearch& p) {
  if (!p.shortlist || !p.fine_cells || !p.rerank) throw std::invalid_argument("IVFGraphSearch: widths must be positive");
}
}  // namespace

IVFGraphIndex::IVFGraphIndex(std::unique_ptr<State> state) : state_(std::move(state)) {
  state_->engines = std::make_shared<ivf_graph::EnginePool>();
}
IVFGraphIndex::IVFGraphIndex(IVFGraphIndex&&) noexcept = default;
IVFGraphIndex& IVFGraphIndex::operator=(IVFGraphIndex&&) noexcept = default;
IVFGraphIndex::~IVFGraphIndex() = default;

IVFGraphIndex IVFGraphIndex::build(const IVFGraphConfig& config, const float* rows, size_t count) {
  IVFGraphIndex index(ivf_graph::build_state(config, rows, count));
  ivf_graph::measure_training(*index.state_, rows);
  return index;
}

IVFGraphSearch IVFGraphIndex::search_params(double effort) const {
  if (!(effort > 0) || !std::isfinite(effort)) throw std::invalid_argument("IVFGraphIndex: effort must be positive");
  auto scaled = [](double value) { return uint32_t(std::max(1.0, std::round(value))); };
  IVFGraphSearch p;
  if (state_->graph_k > 0) {
    // Scale-invariant MSB seed (~1.5 sqrt(rows) * effort^0.25 records) plus a linearly growing best-first beam `ef`.
    const double root_e = std::sqrt(effort);
    const double seed_scale = std::clamp(std::sqrt(root_e), 0.75, 1.5);
    const double avg_cell = std::max(1.0, double(state_->rows) / double(state_->fines()));
    const uint32_t target_cells = scaled(1.5 * std::sqrt(double(state_->rows)) * seed_scale / avg_cell);
    p.shortlist = std::min(scaled(0.5 * double(target_cells)), uint32_t(state_->lists));
    p.fine_cells = std::min(target_cells, uint32_t(p.shortlist * state_->fine_per_coarse));
    p.refine = 0;
    if (state_->has_nav()) {
      const double dim_ratio = std::max(1.0, double(state_->dimensions()) / double(3 * state_->pca_dims));
      p.rerank = scaled(24.0 * root_e * dim_ratio);
    } else {
      p.rerank = scaled(16.0 * root_e);
    }
    p.ef = scaled(32.0 * effort);
    // Sparse cells benefit from a broader set of seeds more than from expanding a wider graph beam.
    constexpr double sparse_cell_rows = 4.0;
    constexpr double sparse_seed_fraction = 0.75;
    constexpr uint32_t sparse_beam_divisor = 2;
    if (!state_->has_nav() && state_->config.final_stage != IVFGraphFinal::tieredq && avg_cell < sparse_cell_rows) {
      p.rerank = std::max(p.rerank, scaled(sparse_seed_fraction * p.ef));
      p.ef = std::max(1u, p.ef / sparse_beam_divisor);
    }
    return p;
  }
  // Pure IVF path (graph_k == 0): up to effort 2 lists and cells grow together; above it fine_cells grows linearly.
  constexpr double balanced_effort = 2.0;
  const double list_scale = 2.0 * std::sqrt(double(state_->lists));
  const double list_effort = effort <= balanced_effort ? effort : std::sqrt(balanced_effort * effort);
  p.shortlist = std::min(scaled(list_scale * list_effort), uint32_t(state_->lists));
  p.fine_cells = std::min(scaled(2.5 * list_scale * effort), uint32_t(p.shortlist * state_->fine_per_coarse));
  p.refine = scaled(140.0 * effort);
  p.rerank = scaled(20.0 * std::sqrt(effort));
  p.ef = 0;
  return p;
}

namespace {
// Calls deliver(query, hits) for every query with its best k rows in scope.
template <class Deliver>
void search_queries(const State& s, const float* queries, size_t rows, size_t k, IVFGraphSearch params,
                    const ivf_graph::RowScope& scope, const Deliver& deliver) {
  check_search(params);
  ivf_graph::kernels(params.kernel);  // rejects an unsupported kernel before the parallel region
  params.rerank = uint32_t(std::max<size_t>(params.rerank, std::min(k, scope.built)));
  if (params.refine) params.refine = std::max(params.refine, params.rerank);
  const bool walks = params.ef > 0 && s.graph_k > 0;
  if (scope.allowed && scope.built && !walks) {
    // As many allowed rows as an unfiltered search scans rows.
    const double widening = double(s.rows) / double(scope.built);
    params.shortlist = uint32_t(std::min(double(s.lists), std::ceil(params.shortlist * widening)));
    params.fine_cells = uint32_t(std::min(double(s.fines()), std::ceil(params.fine_cells * widening)));
  }
  const size_t dims = s.dimensions(), block = ivf_graph::QueryEngine::block_queries;
  const size_t blocks = (rows + block - 1) / block;
  std::atomic<size_t> next{0};
  tieredq_detail::parallel_workers(tieredq_detail::choose_workers(blocks, blocks > 1 ? 0 : 1), [&](size_t) {
    auto lease = s.engines->acquire(s, params);
    auto& [engine, best] = *lease;
    while (true) {
      const size_t b = next.fetch_add(1, std::memory_order_relaxed);
      if (b >= blocks) break;
      const size_t first = b * block, count = std::min(block, rows - first);
      engine.route(queries + first * dims, count);
      for (size_t j = 0; j < count; ++j) {
        engine.search_rows(j, queries + (first + j) * dims, k, scope, best);
        deliver(first + j, best);
      }
    }
    s.engines->release(std::move(lease));
  });
}
ivf_graph::RowScope live_scope(const State& s) {
  return {s.live_records.empty() ? nullptr : s.live_records.data(), s.live.live(), s.rows - s.deleted_built};
}
}  // namespace

void IVFGraphIndex::search(const float* queries, size_t rows, size_t k, const IVFGraphSearch& params,
                               float* scores, uint32_t* ids) const {
  if (rows == 0 || k == 0) return;
  if (!queries || !scores || !ids) throw std::invalid_argument("IVFGraphIndex: null search buffer");
  const State& s = *state_;
  search_queries(s, queries, rows, k, params, live_scope(s), [&](size_t query, const auto& best) {
    for (size_t t = 0; t < k; ++t) {
      const bool found = t < best.size();
      scores[query * k + t] = found ? -best[t].first : -std::numeric_limits<float>::infinity();
      ids[query * k + t] = found ? s.ids[best[t].second] : ivf_graph::no_row;
    }
  });
}

void IVFGraphIndex::search(const float* queries, size_t rows, size_t k, const IVFGraphSearch& params, float* scores,
                           uint64_t* ids, const TieredQFilter* filter) const {
  const State& s = *state_;
  if (filter && filter->revision_ != s.revision)
    throw std::invalid_argument("IVFGraphIndex: the filter was prepared for other index content");
  const size_t width = result_width(k, filter);
  if (rows == 0 || width == 0) return;
  if (!queries || !scores || !ids) throw std::invalid_argument("IVFGraphIndex: null search buffer");
  const auto scope = filter ? ivf_graph::RowScope{filter->documents_.front().data(), filter->rows_, filter->list_rows_.front()}
                            : live_scope(s);
  search_queries(s, queries, rows, width, params, scope, [&](size_t query, const auto& best) {
    if (best.size() != width) throw std::runtime_error("IVFGraphIndex: a search came back short");
    for (size_t t = 0; t < width; ++t) {
      scores[query * width + t] = -best[t].first;
      ids[query * width + t] = s.live.id(s.ids[best[t].second]);
    }
  });
}

size_t IVFGraphIndex::size() const { return state_->total(); }
uint32_t IVFGraphIndex::dimensions() const { return state_->config.dimensions; }
uint32_t IVFGraphIndex::lists() const { return uint32_t(state_->lists); }
uint32_t IVFGraphIndex::graph_k() const { return state_->graph_k; }
const IVFGraphConfig& IVFGraphIndex::config() const { return state_->config; }
IVFGraphBuildStats IVFGraphIndex::build_stats() const { return state_->stats; }

size_t IVFGraphIndex::storage_bytes() const {
  const State& s = *state_;
  const auto held = [](const auto& array) { return array.capacity() * sizeof(array[0]); };  // with room to add rows
  size_t total = bytes_of(s.mean) + bytes_of(s.basis) + bytes_of(s.basis_offset) + bytes_of(s.coarse) +
                 bytes_of(s.coarse_norm) + bytes_of(s.fine_lo) + bytes_of(s.fine_step) + bytes_of(s.sketch_lo) +
                 bytes_of(s.sketch_step) + bytes_of(s.fine_hi) + bytes_of(s.fine_suffix) + bytes_of(s.fine_bias) +
                 bytes_of(s.fine_hi_bias) + bytes_of(s.record_offsets) + bytes_of(s.record_cell) + held(s.added_cell) +
                 held(s.ids) + bytes_of(s.sq8_lo) + bytes_of(s.sq8_step) + bytes_of(s.nav_lo) + bytes_of(s.nav_step) +
                 bytes_of(s.graph_offsets) +
                 bytes_of(s.graph);
  if (s.tq_codec) {
    total += s.tq_codec->memory_bytes() + bytes_of(s.tq_plan.f_lo) +
             bytes_of(s.tq_plan.f_step) + bytes_of(s.tq_plan.c_lo) + bytes_of(s.tq_plan.c_step);
  }
  ivf_graph::for_each_record_array(s, [&](auto array, size_t) { total += held(s.*array); });
  total += s.live.allocated_bytes() + s.live_records.capacity() * sizeof(uint64_t);
  if (const auto records = s.records.load()) total += bytes_of(*records);
  return total;
}

namespace {
void write_state(Sink& out, const State& s) {
  const IVFGraphConfig& c = s.config;
  const bool changed = s.added || s.clipped || s.rows == 0 || !s.live.plain();
  out.bytes(magic, sizeof(magic));
  out.u32(changed ? changed_version : format_version);
  for (const uint32_t v : {c.dimensions, c.coarse_lists, c.fine_per_coarse, c.pca_dims, c.coarse_dims,
                           uint32_t(c.final_stage), c.graph_k, c.pca_sample, c.sample_rows_per_list})
    out.u32(v);
  out.f32(c.gamma);
  out.u64(std::bit_cast<uint64_t>(c.coarse_epochs));
  out.u64(std::bit_cast<uint64_t>(c.fine_epochs));
  out.u64(c.seed);
  out.u32(c.final_code_bits);
  out.u32(uint32_t(c.final_metric));
  out.u64(s.rows);
  out.u32(s.graph_k);
  if (changed) {
    out.u64(s.added);
    out.u64(s.clipped);
    write_array(out, s.added_cell);
    tqd::Writer live;
    s.live.write(live);
    write_array(out, live.data);
  }
  for (const auto* v : {&s.mean, &s.basis, &s.basis_offset, &s.coarse, &s.coarse_norm, &s.fine_lo, &s.fine_step,
                        &s.sketch_lo, &s.sketch_step, &s.fine_bias, &s.fine_hi_bias, &s.sq8_lo, &s.sq8_step,
                        &s.sq8_norm2, &s.nav_lo, &s.nav_step})
    write_array(out, *v);
  for (const auto* a : {&s.sketch_hi_affine, &s.sketch_full_affine, &s.nav_affine}) {
    out.f32(a->lo[0]);
    out.f32(a->lo[1]);
    out.f32(a->step[0]);
    out.f32(a->step[1]);
  }
  for (const auto* v : {&s.sketch_hi_terms, &s.sketch_full_terms, &s.nav_terms}) write_array(out, *v);
  for (const auto* v : {&s.fine_hi, &s.fine_suffix, &s.sketch_hi, &s.sketch_suffix, &s.sq8, &s.nav_q4})
    write_array(out, *v);
  for (const auto* v : {&s.record_offsets, &s.record_cell, &s.ids, &s.graph_offsets, &s.graph}) write_array(out, *v);
  write_array(out, s.fp16);
  if (c.final_stage == IVFGraphFinal::tieredq) {
    const auto codec_bytes = s.tq_codec->serialize();
    write_array(out, codec_bytes);
    out.u32(uint32_t(s.tq_plan.compact_meta));
    if (s.tq_plan.compact_meta) {
      for (const auto* v : {&s.tq_plan.f_lo, &s.tq_plan.f_step, &s.tq_plan.c_lo, &s.tq_plan.c_step}) write_array(out, *v);
    }
    write_array(out, s.tq_codes);
  } else {
    out.u64(0);
    out.u64(0);
  }
  out.u64(out.hash());
}

constexpr size_t checksum_bytes = 8;

// Reads what write_state() wrote, up to its checksum.
template <class R> std::unique_ptr<State> read_state(R& in) {
  char found[sizeof(magic)];
  in.bytes(found, sizeof(found));
  if (std::memcmp(found, magic, sizeof(magic)) != 0) tqd::bad("IVFGraphIndex: not an IVFGraph index");
  const uint32_t version = in.u32();
  if (version != format_version && version != changed_version && version != untrained_version) tqd::bad("IVFGraphIndex: unsupported format version");
  auto s = std::make_unique<State>();
  IVFGraphConfig& c = s->config;
  c.dimensions = in.u32();
  c.coarse_lists = in.u32();
  c.fine_per_coarse = in.u32();
  c.pca_dims = in.u32();
  c.coarse_dims = in.u32();
  c.final_stage = IVFGraphFinal(in.u32());
  c.graph_k = in.u32();
  c.pca_sample = in.u32();
  c.sample_rows_per_list = in.u32();
  c.gamma = in.f32();
  c.coarse_epochs = std::bit_cast<double>(in.u64());
  c.fine_epochs = std::bit_cast<double>(in.u64());
  c.seed = in.u64();
  c.final_code_bits = in.u32();
  c.final_metric = TieredQMetric(in.u32());
  c.validate();
  s->rows = in.u64();
  s->graph_k = in.u32();
  const bool changed = version != format_version;
  if (changed) {
    s->added = in.u64();
    s->clipped = in.u64();
    if (s->added > in.remaining()) tqd::bad("IVFGraphIndex: invalid header");
    s->added_cell = read_array<std::vector<uint32_t>>(in, s->added);
    const uint64_t live_bytes = in.u64();
    if (live_bytes > in.remaining()) tqd::bad("IVFGraphIndex: invalid row ids");
    std::vector<uint8_t> live(static_cast<size_t>(live_bytes));
    in.bytes(live.data(), live.size());
    tqd::Reader reader{live};
    s->live = tqd::LiveRows::read(reader, version == changed_version);
  } else {
    s->live.reset(s->rows);
  }
  s->lists = c.coarse_lists;
  s->fine_per_coarse = c.fine_per_coarse;
  s->pca_dims = c.pca_dims;
  s->coarse_dims = c.coarse_dims;
  constexpr size_t row_limit = size_t{1} << 31;
  if (s->rows >= row_limit || s->added >= row_limit - s->rows || s->live.rows() != s->total() ||
      (s->rows == 0 && !changed) || s->lists == 0 || (!changed && s->lists > s->rows) ||
      (s->graph_k != 0 && s->graph_k != c.graph_k))
    tqd::bad("IVFGraphIndex: invalid header");
  const size_t n = s->rows, total = s->total(), dims = c.dimensions, pca = s->pca_dims, fines = s->fines();
  const bool sq8 = c.final_stage == IVFGraphFinal::sq8;
  const bool fp16 = c.final_stage == IVFGraphFinal::fp16;
  const bool is_tq = c.final_stage == IVFGraphFinal::tieredq;
  const size_t sq8_dims = sq8 ? dims : 0, suffix = ivf_graph::suffix_bytes(pca);
  s->mean = read_floats(in, dims);
  s->basis = read_floats(in, tqd::product(pca, dims));
  s->basis_offset = read_floats(in, pca);
  s->coarse = read_floats(in, tqd::product(s->lists, s->coarse_dims));
  s->coarse_norm = read_floats(in, s->lists);
  s->fine_lo = read_floats(in, pca);
  s->fine_step = read_floats(in, pca);
  s->sketch_lo = read_floats(in, pca);
  s->sketch_step = read_floats(in, pca);
  s->fine_bias = read_floats(in, fines);
  s->fine_hi_bias = read_floats(in, fines);
  const bool has_full_sketch = s->graph_k == 0;
  const bool has_nav = s->graph_k > 0 && dims > pca;
  s->sq8_lo = read_floats(in, sq8_dims);
  s->sq8_step = read_floats(in, sq8_dims);
  s->sq8_norm2 = read_floats(in, sq8 ? total : 0);
  s->nav_lo = read_floats(in, has_nav ? pca : 0);
  s->nav_step = read_floats(in, has_nav ? pca : 0);
  auto read_affine = [&]() {
    ivf_graph::TermAffine a;
    a.lo[0] = in.f32();
    a.lo[1] = in.f32();
    a.step[0] = in.f32();
    a.step[1] = in.f32();
    if (!std::isfinite(a.lo[0]) || !std::isfinite(a.lo[1]) || !std::isfinite(a.step[0]) || !std::isfinite(a.step[1]) ||
        a.step[0] < 0.0f || a.step[1] < 0.0f)
      tqd::bad("IVFGraphIndex: invalid term affine");
    return a;
  };
  s->sketch_hi_affine = read_affine();
  s->sketch_full_affine = read_affine();
  s->nav_affine = read_affine();
  s->sketch_hi_terms = read_array<std::vector<uint16_t>>(in, 2 * total);
  s->sketch_full_terms = read_array<std::vector<uint16_t>>(in, has_full_sketch ? 2 * total : 0);
  s->nav_terms = read_array<std::vector<uint16_t>>(in, has_nav ? 2 * total : 0);
  s->fine_hi = read_array<ivf_graph::LineVector<uint8_t>>(in, fines * ivf_graph::plane_bytes);
  s->fine_suffix = read_array<ivf_graph::LineVector<uint8_t>>(in, tqd::product(fines, suffix));
  s->sketch_hi = read_array<ivf_graph::LineVector<uint8_t>>(in, total * ivf_graph::plane_bytes);
  s->sketch_suffix = read_array<ivf_graph::LineVector<uint8_t>>(in, has_full_sketch ? tqd::product(total, suffix) : 0);
  s->sq8 = read_array<ivf_graph::LineVector<uint8_t>>(in, tqd::product(total, sq8_dims));
  s->nav_q4 = read_array<ivf_graph::LineVector<uint8_t>>(in, has_nav ? tqd::product(total, s->nav_bytes()) : 0);
  s->record_offsets = read_array<std::vector<uint32_t>>(in, fines + 1);
  s->record_cell = read_array<std::vector<uint32_t>>(in, has_full_sketch ? n : 0);
  s->ids = read_array<std::vector<uint32_t>>(in, total);
  s->graph_offsets = read_array<std::vector<uint32_t>>(in, s->graph_k > 0 ? n + 1 : 0);
  const size_t total_edges = s->graph_k > 0 ? s->graph_offsets.back() : 0;
  s->graph = read_array<std::vector<uint32_t>>(in, total_edges);
  s->fp16 = read_array<ivf_graph::LineVector<uint16_t>>(in, fp16 ? tqd::product(total, dims) : 0);
  if (is_tq) {
    const uint64_t codec_len = in.u64();
    if (codec_len == 0 || codec_len > in.remaining()) tqd::bad("IVFGraphIndex: invalid TieredQ codec length");
    std::vector<uint8_t> codec_bytes(static_cast<size_t>(codec_len));
    in.bytes(codec_bytes.data(), codec_bytes.size());
    s->tq_codec = TieredQ::deserialize(codec_bytes);
    if (s->tq_codec->config().dimensions != dims || s->tq_codec->config().metric != c.final_metric ||
        s->tq_codec->fast_prefix_bits() != 0)
      tqd::bad("IVFGraphIndex: TieredQ codec mismatch");
    const size_t centroids = s->tq_codec->config().num_centroids;
    const uint32_t compact_flag = in.u32();
    if (compact_flag > 1) tqd::bad("IVFGraphIndex: invalid TieredQ compact flag");
    s->tq_plan.compact_meta = (compact_flag != 0);
    if (s->tq_plan.compact_meta) {
      s->tq_plan.f_lo = read_floats(in, centroids);
      s->tq_plan.f_step = read_floats(in, centroids);
      s->tq_plan.c_lo = read_floats(in, centroids);
      s->tq_plan.c_step = read_floats(in, centroids);
      for (size_t i = 0; i < centroids; ++i) {
        if (!std::isfinite(s->tq_plan.f_lo[i]) || !std::isfinite(s->tq_plan.f_step[i]) ||
            !std::isfinite(s->tq_plan.c_lo[i]) || !std::isfinite(s->tq_plan.c_step[i]) ||
            s->tq_plan.f_step[i] < 0.0f || s->tq_plan.c_step[i] < 0.0f)
          tqd::bad("IVFGraphIndex: invalid TieredQ compact calibration");
      }
    }
    ivf_graph::prepare_tq_serving(*s);
    s->tq_codes = read_array<ivf_graph::LineVector<uint8_t>>(in, tqd::product(total, s->tq_plan.row_bytes));
  } else {
    if (in.u64() != 0 || in.u64() != 0) tqd::bad("IVFGraphIndex: unexpected TieredQ payload");
  }
  if (in.remaining() != 0) tqd::bad("IVFGraphIndex: trailing bytes");
  check_index(*s);
  ivf_graph::mark_deleted_records(*s);
  s->revision = tqd::next_revision();
  return s;
}
}  // namespace

std::vector<uint8_t> IVFGraphIndex::serialize() const {
  std::vector<uint8_t> bytes;
  Sink sink([&](const void* data, size_t count) {
    const auto* first = static_cast<const uint8_t*>(data);
    bytes.insert(bytes.end(), first, first + count);
  });
  write_state(sink, *state_);
  return bytes;
}

IVFGraphIndex IVFGraphIndex::deserialize(const std::vector<uint8_t>& bytes) {
  if (bytes.size() < sizeof(magic) + checksum_bytes || std::memcmp(bytes.data(), magic, sizeof(magic)) != 0)
    tqd::bad("IVFGraphIndex: not an IVFGraph index");
  const size_t body = bytes.size() - checksum_bytes;
  tqd::Reader trailer{bytes, body};
  if (trailer.u64() != tqd::checksum(bytes.data(), body)) tqd::bad("IVFGraphIndex: checksum mismatch");
  tqd::Reader whole{bytes};
  tqd::BoundedReader<tqd::Reader> in(whole, body);
  return IVFGraphIndex(read_state(in));
}

void IVFGraphIndex::save(const std::string& path) const {
  tqd::install_file(path, [&](std::ostream& file) {
    Sink sink([&](const void* data, size_t count) {
      file.write(static_cast<const char*>(data), std::streamsize(count));
    });
    write_state(sink, *state_);
  });
}

IVFGraphIndex IVFGraphIndex::load(const std::string& path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file) tqd::bad("cannot open " + path);
  const auto length = size_t(file.tellg());
  if (length < sizeof(magic) + checksum_bytes) tqd::bad("IVFGraphIndex: not an IVFGraph index");
  const auto body = std::streamoff(length - checksum_bytes);
  std::vector<uint8_t> trailer(checksum_bytes);
  file.seekg(body);
  file.read(reinterpret_cast<char*>(trailer.data()), std::streamsize(trailer.size()));
  file.seekg(0);
  if (!file) tqd::bad("read failed");
  const uint64_t expected = tqd::Reader{trailer}.u64();
  tqd::StreamReader in(file, size_t(body));
  std::unique_ptr<State> state;
  try {
    state = read_state(in);
  } catch (...) {
    // Corruption is the likelier cause of a failed parse.
    if (!in.verify(expected)) tqd::bad("IVFGraphIndex: checksum mismatch");
    throw;
  }
  if (!in.verify(expected)) tqd::bad("IVFGraphIndex: checksum mismatch");
  return IVFGraphIndex(std::move(state));
}
}  // namespace tq
