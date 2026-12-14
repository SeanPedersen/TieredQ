#pragma once

#include "tieredq_layout.h"

#include <array>
#include <limits>
#include <stdexcept>
#include <vector>

namespace compact_metadata {

// One rANS stream per tile, with a distribution shared by all ranks of the same width.
class EntropyCodes {
 public:
  static constexpr size_t tile_rows = 1024;
  static constexpr unsigned precision = 12;
  static constexpr uint32_t scale = 1u << precision;
  using DecodeTable = std::array<std::array<uint8_t, scale>, 9>;

  EntropyCodes(const tq::TieredQ& model, const std::vector<uint8_t>& rows, size_t count) {
    std::array<std::array<uint64_t, 256>, 9> histogram{};
    for (const auto& tier : model.tiers()) {
      if (tier.bits > 8) throw std::invalid_argument("entropy prototype supports tiers up to eight bits");
      for (uint32_t j = 0; j < tier.dimensions; ++j)
        ranks_.push_back({tier.bit_offset + j * tier.bits, tier.bits});
    }
    const size_t stride = model.bytes_per_vector();
    for (size_t i = 0; i < count; ++i) {
      const auto* row = rows.data() + i * stride;
      for (const auto& rank : ranks_)
        ++histogram[rank.width][tq::tieredq_detail::read_wide_code(row, rank.offset, rank.width)];
    }
    for (unsigned width = 1; width <= 8; ++width) {
      const auto alphabet = 1u << width;
      const auto& counts = histogram[width];
      uint64_t total = 0;
      unsigned used = 0;
      for (unsigned symbol = 0; symbol < alphabet; ++symbol) {
        total += counts[symbol];
        used += counts[symbol] != 0;
      }
      if (!total) continue;
      auto& cdf = distributions_[width];
      cdf.resize(alphabet + 1);
      uint64_t cumulative = 0;
      unsigned seen = 0;
      for (unsigned symbol = 0; symbol < alphabet; ++symbol) {
        cumulative += counts[symbol];
        seen += counts[symbol] != 0;
        cdf[symbol+1] = uint16_t(seen + cumulative * (scale - used) / total);
      }
    }
    for (size_t first = 0; first < count; first += tile_rows) {
      const size_t end = std::min(count, first + tile_rows);
      uint32_t state = initial_state;
      for (size_t i = end; i > first; --i) {
        const auto* row = rows.data() + (i-1) * stride;
        for (auto rank = ranks_.rbegin(); rank != ranks_.rend(); ++rank) {
          const auto symbol = tq::tieredq_detail::read_wide_code(row, rank->offset, rank->width);
          const auto& cdf = distributions_[rank->width];
          const uint32_t start = cdf[symbol], frequency = cdf[symbol+1] - start;
          const uint32_t limit = ((initial_state >> precision) << 8) * frequency;
          while (state >= limit) {
            frames_.push_back(uint8_t(state));
            state >>= 8;
          }
          state = ((state / frequency) << precision) + state % frequency + start;
        }
      }
      for (unsigned shift = 0; shift < 32; shift += 8) frames_.push_back(uint8_t(state >> shift));
      if (frames_.size() > std::numeric_limits<uint32_t>::max()) throw std::length_error("entropy stream exceeds 4 GiB");
      offsets_.push_back(uint32_t(frames_.size()));
    }
    ranks_.shrink_to_fit();
    offsets_.shrink_to_fit();
    frames_.shrink_to_fit();
  }

  size_t memory_bytes() const {
    size_t bytes = sizeof(*this) + ranks_.capacity() * sizeof(Rank) +
                   frames_.capacity() + offsets_.capacity() * sizeof(uint32_t);
    for (const auto& distribution : distributions_) bytes += distribution.capacity() * sizeof(uint16_t);
    return bytes;
  }

  DecodeTable decode_table() const {
    DecodeTable lookup{};
    for (size_t width = 1; width < distributions_.size(); ++width) {
      const auto& cdf = distributions_[width];
      for (size_t symbol = 1; symbol < cdf.size(); ++symbol)
        std::fill(lookup[width].begin() + cdf[symbol-1], lookup[width].begin() + cdf[symbol], uint8_t(symbol-1));
    }
    return lookup;
  }

  // Writes only the PCA payload of each row. The caller fills in the ordinary TieredQ metadata.
  void decode(size_t tile, size_t count, size_t stride, size_t code_bytes,
              const DecodeTable& lookup, uint8_t* rows) const {
    const auto* input = frames_.data() + offsets_[tile+1] - 4;
    uint32_t state = 0;
    for (unsigned byte = 0; byte < 4; ++byte) state |= uint32_t(input[byte]) << (8 * byte);
    for (size_t i = 0; i < count; ++i) {
      auto* row = rows + i * stride;
      std::fill_n(row, code_bytes, uint8_t(0));
      for (const auto& rank : ranks_) {
        const auto& cdf = distributions_[rank.width];
        const uint32_t slot = state & (scale - 1);
        const auto symbol = lookup[rank.width][slot];
        tq::tieredq_detail::write_code(row, rank.offset, rank.width, symbol);
        const uint32_t start = cdf[symbol], frequency = cdf[symbol+1] - start;
        state = frequency * (state >> precision) + slot - start;
        while (state < initial_state) state = (state << 8) | *--input;
      }
    }
  }

 private:
  static constexpr uint32_t initial_state = 1u << 23;
  struct Rank {
    uint32_t offset;
    uint32_t width;
  };
  std::array<std::vector<uint16_t>, 9> distributions_;
  std::vector<Rank> ranks_;
  std::vector<uint8_t> frames_;
  std::vector<uint32_t> offsets_{0};
};
}
