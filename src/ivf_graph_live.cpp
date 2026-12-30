// Rows added to a built IVFGraphIndex, caller ids, deletion and allow lists (#54). Records are laid out by cell and
// linked by the graph, so an added row goes behind them, fully encoded, and every search scores it on the final store
// until compact() moves it into its cell. Deleted rows stay graph nodes that searches pass through but do not return.
#include "ivf_graph_build.h"
#include "ivf_graph_engine.h"
#include "ivf_graph_projector.h"
#include "ivf_graph_state.h"
#include "tieredq_heap.h"
#include "tieredq_io.h"
#include "tieredq_layout.h"
#include "tieredq_parallel.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>

namespace tq {
namespace tqd = tieredq_detail;
using State = IVFGraphIndex::State;

namespace {
constexpr size_t row_limit = size_t{1} << 31;
constexpr uint32_t assign_lists = 16;  // coarse lists whose cells compete for an added row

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

// Rows projected and routed to their nearest cells a chunk at a time: visit(first, n, z, outside, centroids) gets the
// chunk's projections, the energies they miss and the cells' centroids. cells receives every row's cell.
template <class Visit>
void for_each_routed_chunk(const State& s, const float* rows, size_t count, std::vector<uint32_t>& cells, const Visit& visit) {
  constexpr size_t chunk = 8192, block = ivf_graph::QueryEngine::block_queries;
  const size_t pca = s.pca_dims;
  cells.resize(count);
  IVFGraphSearch nearest;
  nearest.shortlist = uint32_t(std::min<size_t>(s.lists, assign_lists));
  nearest.fine_cells = 1;
  const ivf_graph::Projector projector(s, rows);
  const size_t room = std::min(count, chunk);
  std::vector<float> slab(projector.slab_floats(room)), z(room * pca), centroids(room * pca), outside(count);
  for (size_t first = 0; first < count; first += chunk) {
    const size_t n = std::min(chunk, count - first), blocks = (n + block - 1) / block;
    projector.project(first, nullptr, n, slab.data(), z.data(), outside.data() + first, n > 1);
    projector.outside_energy(z.data(), n, outside.data() + first);
    std::atomic<size_t> next{0};
    tqd::parallel_workers(tqd::choose_workers(blocks, blocks > 1 ? 0 : 1), [&](size_t) {
      auto lease = s.engines->acquire(s, nearest);
      for (size_t b; (b = next.fetch_add(1, std::memory_order_relaxed)) < blocks;) {
        const size_t begin = b * block, queries = std::min(block, n - begin);
        lease->engine.route_projected(z.data() + begin * pca, outside.data() + first + begin, queries);
        for (size_t i = begin; i < begin + queries; ++i) {
          cells[first + i] = lease->engine.nearest_cell(i - begin);
          ivf_graph::decode_cell(s, cells[first + i], centroids.data() + i * pca);
        }
      }
      s.engines->release(std::move(lease));
    });
    visit(first, n, z, outside, centroids);
  }
}

// Sum of the squared distances between a chunk's rows and their coarse lists' centroids, which span the leading
// dimensions. Fine cells hold so few rows that the built rows would seem closer than any added ones.
double list_distances(const State& s, size_t n, const uint32_t* cells, const std::vector<float>& z, const float* outside) {
  double sum = 0;
  for (size_t i = 0; i < n; ++i) {
    const float* row = z.data() + i * s.pca_dims;
    const float* centroid = s.coarse.data() + size_t(cells[i] / s.fine_per_coarse) * s.coarse_dims;
    sum += outside[i];
    for (size_t p = 0; p < s.pca_dims; ++p) {
      const double off = double(row[p]) - (p < s.coarse_dims ? centroid[p] : 0.0f);
      sum += off * off;
    }
  }
  return sum;
}

// Encodes rows as the build encodes records, on the trained grids: out's arrays in input order, and their cells.
// distance receives their mean squared distance to their coarse lists' centroids.
State encode_rows(const State& s, const float* rows, size_t count, double& distance) {
  State out;
  ivf_graph::encode_final_rows(s, rows, count, out);
  out.ids.resize(count);
  std::iota(out.ids.begin(), out.ids.end(), 0u);
  out.record_cell.resize(count);  // of a row's centroid in its chunk's centroids
  ivf_graph::for_each_record_array(s, [&](auto array, size_t width) { (out.*array).resize(count * width); });
  ivf_graph::SketchTermBuffers terms;
  terms.hi.resize(2 * count);
  terms.full.resize(s.config.graph_k ? 0 : 2 * count);
  terms.nav.resize(s.has_nav() ? 2 * count : 0);
  distance = 0;
  for_each_routed_chunk(s, rows, count, out.added_cell, [&](size_t first, size_t n, const std::vector<float>& z,
                                                          const std::vector<float>& outside, const std::vector<float>& centroids) {
    std::iota(out.record_cell.begin() + std::ptrdiff_t(first), out.record_cell.begin() + std::ptrdiff_t(first + n), 0u);
    distance += list_distances(s, n, out.added_cell.data() + first, z, outside.data() + first) / double(count);
    ivf_graph::encode_sketches(s, out, terms, first, n, z.data(), true, outside.data(), centroids);
  });
  ivf_graph::encode_affine_u16_terms(terms.hi, s.sketch_hi_affine, out.sketch_hi_terms);
  ivf_graph::encode_affine_u16_terms(terms.full, s.sketch_full_affine, out.sketch_full_terms);
  ivf_graph::encode_affine_u16_terms(terms.nav, s.nav_affine, out.nav_terms);
  return out;
}

std::vector<uint32_t> list_sizes(const State& s) {
  std::vector<uint32_t> sizes(s.lists);
  for (size_t list = 0; list < s.lists; ++list)
    sizes[list] = uint32_t(s.record_offsets[(list + 1) * s.fine_per_coarse] - s.record_offsets[list * s.fine_per_coarse]);
  for (const uint32_t cell : s.added_cell) ++sizes[cell / s.fine_per_coarse];
  return sizes;
}

void append_rows(State& s, const State& rows, size_t count) {
  // Reserved first, so that running out of memory leaves the index as it was.
  ivf_graph::for_each_record_array(s, [&](auto array, size_t) { reserve_more(s.*array, (rows.*array).size()); });
  reserve_more(s.ids, count);
  reserve_more(s.added_cell, count);
  ivf_graph::for_each_record_array(s, [&](auto array, size_t) { append(s.*array, rows.*array); });
  append(s.added_cell, rows.added_cell);
  s.ids.resize(s.ids.size() + count);
  std::iota(s.ids.end() - std::ptrdiff_t(count), s.ids.end(), uint32_t(s.total()));
  s.added += count;
  s.clipped += rows.clipped;
}

void require_finite(const float* values, size_t count) {
  if (!std::all_of(values, values + count, [](float value) { return std::isfinite(value); }))
    throw std::invalid_argument("IVFGraphIndex: vectors must be finite");
}
}  // namespace

void ivf_graph::measure_training(State& s, const float* rows) {
  const size_t dims = s.dimensions();
  const auto sample = tqd::TrainingFit::sample(s.rows);
  std::vector<float> measured(tqd::product(sample.size(), dims));
  for (size_t i = 0; i < sample.size(); ++i)
    std::copy_n(rows + size_t(sample[i]) * dims, dims, measured.data() + i * dims);
  double distance = 0;
  std::vector<uint32_t> cells;
  for_each_routed_chunk(s, measured.data(), sample.size(), cells, [&](size_t first, size_t n, const std::vector<float>& z,
                                                                     const std::vector<float>& outside, const std::vector<float>&) {
    distance += list_distances(s, n, cells.data() + first, z, outside.data() + first) / double(sample.size());
  });
  s.live.training = {.rows = s.rows, .distance = distance, .imbalance = tqd::list_imbalance(list_sizes(s))};
}

TieredQDrift IVFGraphIndex::drift() const {
  return tqd::drift_of(state_->live, state_->added, tqd::list_imbalance(list_sizes(*state_)));
}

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
  double distance = 0;
  append_rows(s, encode_rows(s, rows, count, distance), count);
  s.live.append(ids, count);
  s.live.training.add(count, distance);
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

void IVFGraphIndex::compact() {
  if (!state_->added && !state_->live.any_dead()) return;
  *this = IVFGraphIndex(ivf_graph::merged_state(*state_));
  tqd::release_freed_heap();
}
}  // namespace tq
