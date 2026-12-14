#include <tieredq/tieredq.h>
#include "entropy.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <exception>
#include <limits>
#include <optional>
#include <vector>

extern "C" tq::TieredQ* fit(const float* base, size_t n, unsigned d, const uint32_t* sample,
                           size_t ns, unsigned bits, int l2, unsigned seed) {
  try {
    auto cfg = tq::TieredQConfig::target_code_bits(d, bits);
    cfg.num_centroids = 256;
    cfg.target_mode = tq::TieredQIndexMode::full;
    cfg.metric = l2 ? tq::TieredQMetric::l2 : tq::TieredQMetric::cosine;
    cfg.fine_tiers = false;
    const auto model = tq::TieredQ::train_sampled(cfg, base, n, sample, ns, seed);
    return new tq::TieredQ(tq::TieredQ::deserialize(model.serialize()));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return nullptr;
  }
}

extern "C" void drop(tq::TieredQ* model) { delete model; }

extern "C" size_t vanilla_size(const tq::TieredQ* model, size_t n) {
  return ((n + 15) / 16 * 16) * model->bytes_per_vector() + model->memory_bytes();
}

extern "C" int score(const tq::TieredQ* model, const float* base, size_t n,
                     const float* queries, size_t nq, float* out) {
  try {
    auto codes = model->encode(base, n);
    std::vector<uint8_t> planes((n + 15) / 16 * 16 * model->bytes_per_vector());
    model->pack(codes.data(), n, planes.data());
    const auto d = model->config().dimensions;
#pragma omp parallel for schedule(static)
    for (size_t first = 0; first < nq; first += 4) {
      const auto count = std::min<size_t>(4, nq-first);
      std::array<tq::TieredQQuery, 4> prepared;
      for (size_t i = 0; i < count; ++i) prepared[i] = model->query(queries + (first+i)*d);
      model->score_planes_batch(planes.data(), n, prepared.data(), count, out + first*n, n);
      for (size_t i = 0; i < count; ++i) model->map_scores(queries + (first+i)*d, out + (first+i)*n, n);
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}

namespace {
struct Range {
  float min = std::numeric_limits<float>::max();
  float max = -std::numeric_limits<float>::max();
  void add(float value) {
    min = std::min(min, value);
    max = std::max(max, value);
  }
  uint8_t encode(float value) const {
    return max == min ? 0 : uint8_t(std::clamp(std::lround((value - min) * 127 / (max - min)), 0l, 127l));
  }
  float decode(uint8_t value) const {
    return std::clamp(min + value * ((max - min) / 127), min, max);
  }
};
struct Metadata {
  Range factor, correction;
};
void write7(std::vector<uint8_t>& data, size_t index, uint8_t value) {
  const size_t bit = 7 * index, byte = bit / 8;
  const unsigned shift = bit % 8;
  data[byte] |= value << shift;
  if (shift > 1) data[byte+1] |= value >> (8-shift);
}
uint8_t read7(const std::vector<uint8_t>& data, size_t index) {
  const size_t bit = 7 * index, byte = bit / 8;
  const unsigned shift = bit % 8;
  unsigned word = data[byte];
  if (shift > 1) word |= unsigned(data[byte+1]) << 8;
  return (word >> shift) & 127;
}
}

namespace {
struct CompactRows {
  tq::TieredQ model;
  size_t count;
  std::vector<Metadata> tables;
  std::vector<uint8_t> payload, metadata;
  std::optional<compact_metadata::EntropyCodes> entropy;

  CompactRows(const tq::TieredQ& source, const float* base, size_t count, bool use_entropy)
      : model(tq::TieredQ::deserialize(source.serialize())), count(count),
        tables(model.config().num_centroids) {
    const auto stride = model.bytes_per_vector(), code_bytes = model.code_bytes();
    const auto padded = (count + 15) / 16 * 16;
    const auto payload_stride = use_entropy ? 1 : code_bytes + 1;
    const tq::tieredq_detail::Layout layout{code_bytes};
    const auto rows = source.encode(base, count);
    payload.resize(padded * payload_stride);
    metadata.resize(padded / 4 * 7);
    for (size_t i = 0; i < count; ++i) {
      const auto* row = rows.data() + i * stride;
      auto& table = tables[row[code_bytes]];
      table.factor.add(layout.factor(row));
      table.correction.add(layout.correction(row));
    }
    for (size_t i = 0; i < count; ++i) {
      const auto* row = rows.data() + i * stride;
      const auto& table = tables[row[code_bytes]];
      std::copy_n(use_entropy ? row + code_bytes : row, payload_stride, payload.data() + i * payload_stride);
      write7(metadata, 2*i, table.factor.encode(layout.factor(row)));
      write7(metadata, 2*i+1, table.correction.encode(layout.correction(row)));
    }
    if (use_entropy) entropy.emplace(model, rows, count);
  }

  size_t memory_bytes() const {
    return sizeof(*this) - sizeof(model) + model.memory_bytes() + tables.capacity() * sizeof(Metadata) +
           payload.capacity() + metadata.capacity() + (entropy ? entropy->memory_bytes() - sizeof(*entropy) : 0);
  }

  void expand(size_t tile, size_t live, const compact_metadata::EntropyCodes::DecodeTable& lookup,
              uint8_t* expanded) const {
    const size_t start = tile * compact_metadata::EntropyCodes::tile_rows;
    const auto stride = model.bytes_per_vector(), code_bytes = model.code_bytes();
    const tq::tieredq_detail::Layout layout{code_bytes};
    if (entropy) entropy->decode(tile, live, stride, code_bytes, lookup, expanded);
    for (size_t i = 0; i < live; ++i) {
      auto* row = expanded + i * stride;
      if (entropy) row[code_bytes] = payload[start+i];
      else std::copy_n(payload.data() + (start+i) * (code_bytes+1), code_bytes+1, row);
      const auto& table = tables[row[code_bytes]];
      layout.store_half(row, layout.factor_offset(), table.factor.decode(read7(metadata, 2*(start+i))));
      layout.store_half(row, layout.correction_offset(), table.correction.decode(read7(metadata, 2*(start+i)+1)));
    }
  }
};
}

extern "C" CompactRows* compact_build(const tq::TieredQ* model, const float* base, size_t n, int use_entropy) {
  try {
    return new CompactRows(*model, base, n, use_entropy != 0);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return nullptr;
  }
}

extern "C" void compact_drop(CompactRows* rows) { delete rows; }

extern "C" size_t compact_size(const CompactRows* rows) { return rows->memory_bytes(); }

extern "C" int compact_score(const CompactRows* rows, const float* queries, size_t nq, float* out) {
  try {
    const auto& model = rows->model;
    const size_t n = rows->count, d = model.config().dimensions, stride = model.bytes_per_vector();
    std::vector<tq::TieredQQuery> prepared(nq);
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < nq; ++i) prepared[i] = model.query(queries + i*d);
    // Expand one tile per worker and reuse it across the query batch.
    constexpr auto tile_rows = compact_metadata::EntropyCodes::tile_rows;
    const size_t tiles = (n + tile_rows - 1) / tile_rows;
    const auto lookup = rows->entropy ? rows->entropy->decode_table() : compact_metadata::EntropyCodes::DecodeTable{};
#pragma omp parallel
    {
      std::vector<uint8_t> expanded(tile_rows * stride), planes(tile_rows * stride);
#pragma omp for schedule(static)
      for (size_t tile = 0; tile < tiles; ++tile) {
        const size_t start = tile * tile_rows;
        const size_t count = std::min(tile_rows, n - start);
        rows->expand(tile, count, lookup, expanded.data());
        model.pack(expanded.data(), count, planes.data());
        for (size_t query = 0; query < nq; query += 4) {
          const size_t count_query = std::min<size_t>(4, nq-query);
          model.score_planes_batch(planes.data(), count, prepared.data()+query, count_query,
                                   out + query*n + start, n, tq::TieredQKernel::automatic, false);
        }
      }
    }
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < nq; ++i) model.map_scores(queries + i*d, out + i*n, n);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
