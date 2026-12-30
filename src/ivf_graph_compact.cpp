// IVFGraphIndex::compact() (#54): drops deleted records and moves added ones into their cells. The model stays, stored
// codes are copied bit for bit and the graph is repaired around the changed records only, so no vectors are needed and
// repeated compactions lose nothing.
#include "ivf_graph_engine.h"
#include "ivf_graph_state.h"
#include "tieredq_io.h"
#include "tieredq_layout.h"
#include "tieredq_parallel.h"
#include <algorithm>
#include <cstring>
#include <numeric>

namespace tq::ivf_graph {
namespace tqd = tieredq_detail;
using State = IVFGraphIndex::State;

namespace {
// Everything of s that does not depend on its rows.
std::unique_ptr<State> copy_model(const State& s) {
  auto out = std::make_unique<State>();
  out->config = s.config;
  out->lists = s.lists;
  out->fine_per_coarse = s.fine_per_coarse;
  out->pca_dims = s.pca_dims;
  out->coarse_dims = s.coarse_dims;
  out->mean = s.mean;
  out->basis = s.basis;
  out->basis_offset = s.basis_offset;
  out->coarse = s.coarse;
  out->coarse_norm = s.coarse_norm;
  out->fine_lo = s.fine_lo;
  out->fine_step = s.fine_step;
  out->sketch_lo = s.sketch_lo;
  out->sketch_step = s.sketch_step;
  out->fine_hi = s.fine_hi;
  out->fine_suffix = s.fine_suffix;
  out->fine_bias = s.fine_bias;
  out->fine_hi_bias = s.fine_hi_bias;
  out->sketch_hi_affine = s.sketch_hi_affine;
  out->sketch_full_affine = s.sketch_full_affine;
  out->sq8_lo = s.sq8_lo;
  out->sq8_step = s.sq8_step;
  out->tq_codec = s.tq_codec;
  out->tq_plan = s.tq_plan;
  out->tq_plans = s.tq_plans;
  out->nav_lo = s.nav_lo;
  out->nav_step = s.nav_step;
  out->nav_affine = s.nav_affine;
  out->graph_k = s.graph_k;
  out->stats = s.stats;
  out->clipped = s.clipped;
  return out;
}

// The live records of s by cell, in input order inside a cell; fills next's record_offsets.
std::vector<uint32_t> records_by_cell(const State& s, State& next) {
  const auto alive = [&](size_t rec) { return s.live_records.empty() || tqd::test_bit(s.live_records.data(), rec); };
  const auto for_each_live = [&](const auto& visit) {
    for (size_t pos = 0; pos < s.fines(); ++pos)
      for (uint32_t rec = s.record_offsets[pos]; rec < s.record_offsets[pos + 1]; ++rec)
        if (alive(rec)) visit(rec, pos);
    for (size_t i = 0; i < s.added; ++i)
      if (alive(s.rows + i)) visit(uint32_t(s.rows + i), size_t(s.added_cell[i]));
  };
  next.record_offsets.assign(s.fines() + 1, 0);
  for_each_live([&](uint32_t, size_t pos) { ++next.record_offsets[pos + 1]; });
  std::partial_sum(next.record_offsets.begin(), next.record_offsets.end(), next.record_offsets.begin());
  std::vector<uint32_t> cursor(next.record_offsets.begin(), next.record_offsets.end() - 1);
  std::vector<uint32_t> source(s.live.live());
  for_each_live([&](uint32_t rec, size_t pos) { source[cursor[pos]++] = rec; });
  return source;
}

// A TieredQ row as the codec stores it, from the serving layout.
void codec_row(const State& s, const uint8_t* served, uint8_t* out) {
  if (!s.tq_plan.compact_meta) {
    std::copy_n(served, s.tq_plan.row_bytes, out);
    return;
  }
  const size_t code_bytes = s.tq_plan.code_bytes;
  const tqd::Layout layout{code_bytes};
  std::copy_n(served, code_bytes + 1, out);
  const uint8_t centroid = served[code_bytes];
  const auto& plan = s.tq_plans.empty() ? s.tq_plan : s.tq_plans[s.tq_codec->manifold_of_centroid(centroid)];
  const size_t c = centroid - plan.cid_offset;
  const float root = plan.f_lo[c] + plan.f_step[c] * float(served[code_bytes + 1]);
  layout.store_half(out, layout.factor_offset(), root * root);
  layout.store_half(out, layout.correction_offset(), plan.c_lo[c] + plan.c_step[c] * float(served[code_bytes + 2]));
}
}  // namespace

void decode_records(const State& s, const uint32_t* records, size_t count, float* out) {
  const size_t dims = s.dimensions();
  if (s.config.final_stage == IVFGraphFinal::tieredq) {
    const size_t stride = s.tq_codec->bytes_per_vector();
    std::vector<uint8_t> rows(tqd::product(count, stride));
    for (size_t i = 0; i < count; ++i)
      codec_row(s, s.tq_codes.data() + size_t(records[i]) * s.tq_plan.row_bytes, rows.data() + i * stride);
    s.tq_codec->decode(rows.data(), count, out, TieredQReconstruction::score_equivalent);
    return;
  }
  const bool halves = s.config.final_stage == IVFGraphFinal::fp16;
  for (size_t i = 0; i < count; ++i) {
    const size_t first = size_t(records[i]) * dims;
    if (halves) {
      tqd::half_decode_row(s.fp16.data() + first, out + i * dims, dims);
      continue;
    }
    for (size_t d = 0; d < dims; ++d) out[i * dims + d] = s.sq8_lo[d] + s.sq8_step[d] * float(s.sq8[first + d]);
  }
}

std::unique_ptr<State> merged_state(const State& s) {
  auto next = copy_model(s);
  const auto source = records_by_cell(s, *next);
  const size_t n = source.size();
  next->rows = n;
  for_each_record_array(s, [&](auto array, size_t width) {
    const auto& from = s.*array;
    auto& to = (*next).*array;
    to.resize(n * width);
    if (width) tqd::parallel_for(n, [&](size_t rec) {
      std::copy_n(from.data() + size_t(source[rec]) * width, width, to.data() + rec * width);
    });
  });
  // Rows keep their order.
  std::vector<uint32_t> new_row(s.total());
  for (size_t row = 0, kept = 0; row < s.total(); ++row) {
    new_row[row] = uint32_t(kept);
    kept += s.live.alive(row);
  }
  next->ids.resize(n);
  for (size_t rec = 0; rec < n; ++rec) next->ids[rec] = new_row[s.ids[source[rec]]];
  if (s.config.graph_k) {
    repair_graph(s, source, *next);
  } else {
    next->record_cell.resize(n);
    for (size_t pos = 0; pos < s.fines(); ++pos)
      std::fill(next->record_cell.begin() + next->record_offsets[pos],
                next->record_cell.begin() + next->record_offsets[pos + 1], uint32_t(pos));
  }
  next->live = s.live.compacted();
  next->revision = tqd::next_revision();
  return next;
}
}  // namespace tq::ivf_graph
