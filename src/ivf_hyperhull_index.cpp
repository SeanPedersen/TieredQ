// IVFHyperHullIndex: batched search over OpenMP workers, accessors and the versioned, checksummed byte format.
#include "ivf_hyperhull_engine.h"
#include "ivf_hyperhull_state.h"
#include "tieredq_blas_threads.h"
#include "tieredq_io.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <omp.h>
#include <stdexcept>

namespace tq {
namespace {
namespace tqd = tieredq_detail;
using State = IVFHyperHullIndex::State;
constexpr char magic[8] = {'T', 'Q', 'H', 'H', 'I', 'V', 'F', '1'};
constexpr uint32_t format_version = 1;

template <class V> size_t bytes_of(const V& values) { return values.size() * sizeof(typename V::value_type); }

template <class V> void write_array(tqd::Writer& out, const V& values) {
  static_assert(std::endian::native == std::endian::little, "IVFHyperHullIndex serializes little-endian hosts only");
  out.u64(values.size());
  const auto* p = reinterpret_cast<const uint8_t*>(values.data());
  out.data.insert(out.data.end(), p, p + bytes_of(values));
}
template <class V = std::vector<uint32_t>> V read_array(tqd::Reader& in, size_t expected) {
  const uint64_t count = in.u64();
  if (count != expected) tqd::bad("IVFHyperHullIndex: array length mismatch");
  V values(expected);
  in.bytes(values.data(), tqd::product(expected, sizeof(typename V::value_type)));
  return values;
}
std::vector<float> read_floats(tqd::Reader& in, size_t expected) {
  auto values = read_array<std::vector<float>>(in, expected);
  for (const float v : values)
    if (std::isnan(v)) tqd::bad("IVFHyperHullIndex: NaN in index");
  return values;
}

void check_index(const State& s) {
  const size_t n = s.rows, fines = s.fines();
  if (s.record_offsets.front() != 0 || s.record_offsets.back() != n ||
      !std::is_sorted(s.record_offsets.begin(), s.record_offsets.end()))
    tqd::bad("IVFHyperHullIndex: invalid cell offsets");
  for (size_t rec = 0; rec < n; ++rec)
    if (s.ids[rec] >= n || s.record_cell[rec] >= fines) tqd::bad("IVFHyperHullIndex: invalid record");
  for (const uint32_t neighbour : s.graph)
    if (neighbour >= n) tqd::bad("IVFHyperHullIndex: invalid graph edge");
}

void check_search(const IVFHyperHullSearch& p) {
  if (!p.shortlist || !p.fine_cells || !p.rerank) throw std::invalid_argument("IVFHyperHullSearch: widths must be positive");
  if (p.hops && (!p.expand_from || !p.expand_k || !p.expand_exact))
    throw std::invalid_argument("IVFHyperHullSearch: graph hops need positive expand widths");
}
}  // namespace

IVFHyperHullIndex::IVFHyperHullIndex(std::unique_ptr<State> state) : state_(std::move(state)) {}
IVFHyperHullIndex::IVFHyperHullIndex(IVFHyperHullIndex&&) noexcept = default;
IVFHyperHullIndex& IVFHyperHullIndex::operator=(IVFHyperHullIndex&&) noexcept = default;
IVFHyperHullIndex::~IVFHyperHullIndex() = default;

IVFHyperHullIndex IVFHyperHullIndex::build(const IVFHyperHullConfig& config, const float* rows, size_t count) {
  return IVFHyperHullIndex(hyperhull::build_state(config, rows, count));
}

IVFHyperHullSearch IVFHyperHullIndex::search_params(double effort) const {
  if (!(effort > 0) || !std::isfinite(effort)) throw std::invalid_argument("IVFHyperHullIndex: effort must be positive");
  auto scaled = [](double value) { return uint32_t(std::max(1.0, std::round(value))); };
  IVFHyperHullSearch p;
  p.shortlist = std::min(scaled(2.0 * std::sqrt(double(state_->lists)) * effort), uint32_t(state_->lists));
  p.fine_cells = scaled(2.5 * p.shortlist);
  p.refine = scaled(140.0 * effort);
  p.rerank = scaled(20.0 * std::sqrt(effort));
  p.hops = state_->graph_k ? 1 : 0;
  p.expand_k = std::min<uint32_t>(p.expand_k, std::max<uint32_t>(state_->graph_k, 1));
  return p;
}

void IVFHyperHullIndex::search(const float* queries, size_t rows, size_t k, const IVFHyperHullSearch& params,
                               float* scores, uint32_t* ids) const {
  if (rows == 0 || k == 0) return;
  if (!queries || !scores || !ids) throw std::invalid_argument("IVFHyperHullIndex: null search buffer");
  check_search(params);
  hyperhull::kernels(params.kernel);  // rejects an unsupported kernel before the parallel region
  const State& s = *state_;
  const size_t dims = s.dimensions(), block = hyperhull::QueryEngine::block_queries;
  const size_t blocks = (rows + block - 1) / block;
  const tqd::BlasThreads single_blas(1);  // projection GEMMs run per worker
#pragma omp parallel if (blocks > 1)
  {
    hyperhull::QueryEngine engine(s, params);
    std::vector<hyperhull::Scored> best;
#pragma omp for schedule(dynamic, 1)
    for (size_t b = 0; b < blocks; ++b) {
      const size_t first = b * block, count = std::min(block, rows - first);
      engine.route(queries + first * dims, count);
      for (size_t j = 0; j < count; ++j) {
        const size_t i = first + j;
        engine.finish(j, queries + i * dims, k, best);
        for (size_t t = 0; t < k; ++t) {
          const bool found = t < best.size();
          scores[i * k + t] = found ? -best[t].first : -std::numeric_limits<float>::infinity();
          ids[i * k + t] = found ? s.ids[best[t].second] : hyperhull::no_row;
        }
      }
    }
  }
}

size_t IVFHyperHullIndex::size() const { return state_->rows; }
uint32_t IVFHyperHullIndex::dimensions() const { return state_->config.dimensions; }
uint32_t IVFHyperHullIndex::lists() const { return uint32_t(state_->lists); }
uint32_t IVFHyperHullIndex::graph_k() const { return state_->graph_k; }
const IVFHyperHullConfig& IVFHyperHullIndex::config() const { return state_->config; }
IVFHyperHullBuildStats IVFHyperHullIndex::build_stats() const { return state_->stats; }

size_t IVFHyperHullIndex::storage_bytes() const {
  const State& s = *state_;
  return bytes_of(s.mean) + bytes_of(s.basis) + bytes_of(s.basis_offset) + bytes_of(s.coarse) +
         bytes_of(s.coarse_norm) + bytes_of(s.fine_lo) + bytes_of(s.fine_step) + bytes_of(s.sketch_lo) +
         bytes_of(s.sketch_step) + bytes_of(s.fine_hi) + bytes_of(s.fine_suffix) + bytes_of(s.fine_bias) +
         bytes_of(s.fine_hi_bias) + bytes_of(s.record_offsets) + bytes_of(s.sketch_hi) + bytes_of(s.sketch_suffix) +
         bytes_of(s.sketch_hi_terms) + bytes_of(s.sketch_full_terms) + bytes_of(s.record_cell) + bytes_of(s.ids) +
         bytes_of(s.sq8) + bytes_of(s.sq8_lo) + bytes_of(s.sq8_step) + bytes_of(s.fp16) + bytes_of(s.graph);
}

std::vector<uint8_t> IVFHyperHullIndex::serialize() const {
  const State& s = *state_;
  const IVFHyperHullConfig& c = s.config;
  tqd::Writer out;
  out.data.assign(magic, magic + sizeof(magic));
  out.u32(format_version);
  for (const uint32_t v : {c.dimensions, c.coarse_lists, c.fine_per_coarse, c.pca_dims, c.coarse_dims,
                           uint32_t(c.final_stage), c.graph_k, c.pca_sample, c.sample_rows_per_list})
    out.u32(v);
  out.f32(c.gamma);
  out.u64(std::bit_cast<uint64_t>(c.coarse_epochs));
  out.u64(std::bit_cast<uint64_t>(c.fine_epochs));
  out.u64(c.seed);
  out.u64(s.rows);
  out.u32(s.graph_k);
  for (const auto* v : {&s.mean, &s.basis, &s.basis_offset, &s.coarse, &s.coarse_norm, &s.fine_lo, &s.fine_step,
                        &s.sketch_lo, &s.sketch_step, &s.fine_bias, &s.fine_hi_bias, &s.sketch_hi_terms,
                        &s.sketch_full_terms, &s.sq8_lo, &s.sq8_step})
    write_array(out, *v);
  for (const auto* v : {&s.fine_hi, &s.fine_suffix, &s.sketch_hi, &s.sketch_suffix, &s.sq8}) write_array(out, *v);
  for (const auto* v : {&s.record_offsets, &s.record_cell, &s.ids, &s.graph}) write_array(out, *v);
  write_array(out, s.fp16);
  out.u64(tqd::checksum(out.data.data(), out.data.size()));
  return std::move(out.data);
}

IVFHyperHullIndex IVFHyperHullIndex::deserialize(const std::vector<uint8_t>& bytes) {
  constexpr size_t checksum_bytes = 8;
  if (bytes.size() < sizeof(magic) + checksum_bytes || std::memcmp(bytes.data(), magic, sizeof(magic)) != 0)
    tqd::bad("IVFHyperHullIndex: not an IVFHyperHull index");
  const size_t body = bytes.size() - checksum_bytes;
  uint64_t stored = 0;
  for (size_t i = 0; i < checksum_bytes; ++i) stored |= uint64_t(bytes[body + i]) << (8 * i);
  if (stored != tqd::checksum(bytes.data(), body)) tqd::bad("IVFHyperHullIndex: checksum mismatch");
  tqd::Reader in{bytes, sizeof(magic)};
  if (in.u32() != format_version) tqd::bad("IVFHyperHullIndex: unsupported format version");
  auto s = std::make_unique<State>();
  IVFHyperHullConfig& c = s->config;
  c.dimensions = in.u32();
  c.coarse_lists = in.u32();
  c.fine_per_coarse = in.u32();
  c.pca_dims = in.u32();
  c.coarse_dims = in.u32();
  c.final_stage = IVFHyperHullFinal(in.u32());
  c.graph_k = in.u32();
  c.pca_sample = in.u32();
  c.sample_rows_per_list = in.u32();
  c.gamma = in.f32();
  c.coarse_epochs = std::bit_cast<double>(in.u64());
  c.fine_epochs = std::bit_cast<double>(in.u64());
  c.seed = in.u64();
  c.validate();
  s->rows = in.u64();
  s->graph_k = in.u32();
  s->lists = c.coarse_lists;
  s->fine_per_coarse = c.fine_per_coarse;
  s->pca_dims = c.pca_dims;
  s->coarse_dims = c.coarse_dims;
  if (s->rows == 0 || s->rows >= (size_t{1} << 31) || s->lists == 0 || s->lists > s->rows ||
      (s->graph_k != 0 && s->graph_k != c.graph_k))
    tqd::bad("IVFHyperHullIndex: invalid header");
  const size_t n = s->rows, dims = c.dimensions, pca = s->pca_dims, fines = s->fines();
  const bool sq8 = c.final_stage == IVFHyperHullFinal::sq8;
  const size_t sq8_dims = sq8 ? dims : 0, suffix = hyperhull::suffix_bytes(pca);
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
  s->sketch_hi_terms = read_floats(in, 2 * n);
  s->sketch_full_terms = read_floats(in, 2 * n);
  s->sq8_lo = read_floats(in, sq8_dims);
  s->sq8_step = read_floats(in, sq8_dims);
  s->fine_hi = read_array<hyperhull::LineVector<uint8_t>>(in, fines * hyperhull::plane_bytes);
  s->fine_suffix = read_array<hyperhull::LineVector<uint8_t>>(in, tqd::product(fines, suffix));
  s->sketch_hi = read_array<hyperhull::LineVector<uint8_t>>(in, n * hyperhull::plane_bytes);
  s->sketch_suffix = read_array<hyperhull::LineVector<uint8_t>>(in, tqd::product(n, suffix));
  s->sq8 = read_array<hyperhull::LineVector<uint8_t>>(in, tqd::product(n, sq8_dims));
  s->record_offsets = read_array<std::vector<uint32_t>>(in, fines + 1);
  s->record_cell = read_array<std::vector<uint32_t>>(in, n);
  s->ids = read_array<std::vector<uint32_t>>(in, n);
  s->graph = read_array<std::vector<uint32_t>>(in, tqd::product(n, s->graph_k));
  s->fp16 = read_array<hyperhull::LineVector<uint16_t>>(in, sq8 ? 0 : tqd::product(n, dims));
  if (in.remaining() != checksum_bytes) tqd::bad("IVFHyperHullIndex: trailing bytes");
  check_index(*s);
  return IVFHyperHullIndex(std::move(s));
}
}  // namespace tq
