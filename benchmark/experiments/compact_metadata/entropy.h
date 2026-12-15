// Fast 8-way interleaved, 16-bit-renorm rANS tile coder for TieredQ PCA codes.
// Skips incompressible 1-bit ranks (stored densely raw), pairs adjacent 2-bit ranks into 4-bit symbols,
// encodes 1,024-row tiles in parallel, and decodes via an L1-resident packed uint32_t lookup table.
#pragma once

#include "tieredq_layout.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>
#include <omp.h>

namespace compact_metadata {

class EntropyCodes {
 public:
  static constexpr size_t tile_rows = 1024;
  static constexpr size_t lanes = 8;
  static constexpr unsigned precision = 11;
  static constexpr uint32_t scale = 1u << precision;
  static constexpr uint32_t rans_l = 1u << 16;

  // Packed entry: symbol (8b) | freq (12b) | (slot - start) (12b).
  // Single L1-resident lookup replaces the two dependent loads (lookup[slot] -> cdf[symbol]).
  using DecodeTable = std::array<std::array<uint32_t, scale>, 9>;

  EntropyCodes(const tq::TieredQ& model, const std::vector<uint8_t>& rows, size_t count) {
    std::vector<uint32_t> two_bit_offsets;
    for (const auto& tier : model.tiers()) {
      if (tier.bits > 8) throw std::invalid_argument("entropy prototype supports tiers up to eight bits");
      for (uint32_t j = 0; j < tier.dimensions; ++j) {
        const uint32_t off = tier.bit_offset + j * tier.bits;
        if (tier.bits == 1) {
          raw_1bit_.push_back(off);
        } else if (tier.bits == 2) {
          two_bit_offsets.push_back(off);
        } else {
          specs_.push_back({off, tier.bits, UINT32_MAX, tier.bits});
        }
      }
    }
    for (size_t i = 0; i + 1 < two_bit_offsets.size(); i += 2) {
      specs_.push_back({two_bit_offsets[i], 2, two_bit_offsets[i + 1], 0});
    }
    if (two_bit_offsets.size() & 1) {
      specs_.push_back({two_bit_offsets.back(), 2, UINT32_MAX, 2});
    }

    const size_t stride = model.bytes_per_vector();
    const size_t n1 = raw_1bit_.size();
    raw_1bit_data_.assign((count * n1 + 7) / 8, 0);
    if (n1 > 0) {
      for (size_t i = 0; i < count; ++i) {
        const uint8_t* row = rows.data() + i * stride;
        const size_t base_bit = i * n1;
        for (size_t b = 0; b < n1; ++b) {
          const uint32_t v = tq::tieredq_detail::read_wide_code(row, raw_1bit_[b], 1);
          const size_t pos = base_bit + b;
          raw_1bit_data_[pos >> 3] |= uint8_t(v << (pos & 7));
        }
      }
    }

    // Build histograms per distribution id (0 = paired 2x2-bit, 2..8 = single widths).
    std::array<std::array<uint64_t, 256>, 9> histogram{};
    for (size_t i = 0; i < count; ++i) {
      const uint8_t* row = rows.data() + i * stride;
      for (const auto& sp : specs_) {
        uint32_t sym = tq::tieredq_detail::read_wide_code(row, sp.offset, sp.width);
        if (sp.second_offset != UINT32_MAX) {
          sym |= tq::tieredq_detail::read_wide_code(row, sp.second_offset, 2) << 2;
        }
        ++histogram[sp.dist_id][sym];
      }
    }

    for (unsigned did = 0; did <= 8; ++did) {
      if (did == 1) continue;
      const unsigned alphabet = (did == 0) ? 16u : (1u << did);
      const auto& counts = histogram[did];
      uint64_t total = 0;
      unsigned used = 0;
      for (unsigned sym = 0; sym < alphabet; ++sym) {
        total += counts[sym];
        used += counts[sym] != 0;
      }
      if (!total) continue;
      auto& cdf = distributions_[did];
      cdf.resize(alphabet + 1);
      cdf[0] = 0;
      uint64_t cumulative = 0;
      unsigned seen = 0;
      for (unsigned sym = 0; sym < alphabet; ++sym) {
        cumulative += counts[sym];
        seen += counts[sym] != 0;
        cdf[sym + 1] = uint16_t(seen + cumulative * (scale - used) / total);
      }
    }

    // Encode tiles in parallel, then concatenate into contiguous 16-bit word stream.
    const size_t ntiles = (count + tile_rows - 1) / tile_rows;
    std::vector<std::vector<uint16_t>> tile_words(ntiles);
#pragma omp parallel for schedule(static) if (ntiles > 1 && !omp_in_parallel())
    for (size_t tile = 0; tile < ntiles; ++tile) {
      const size_t first = tile * tile_rows;
      const size_t end = std::min(count, first + tile_rows);
      const size_t live = end - first;
      const size_t padded_live = (live + lanes - 1) / lanes * lanes;
      auto& out = tile_words[tile];
      std::array<uint32_t, lanes> st;
      st.fill(rans_l);

      for (size_t g_end = padded_live; g_end > 0; g_end -= lanes) {
        const size_t g_base = g_end - lanes;
        for (auto sp = specs_.rbegin(); sp != specs_.rend(); ++sp) {
          const auto& cdf = distributions_[sp->dist_id];
          for (int lane = int(lanes) - 1; lane >= 0; --lane) {
            const size_t local_i = g_base + size_t(lane);
            const size_t global_i = first + std::min(local_i, live - 1);
            const uint8_t* row = rows.data() + global_i * stride;
            uint32_t sym = tq::tieredq_detail::read_wide_code(row, sp->offset, sp->width);
            if (sp->second_offset != UINT32_MAX) {
              sym |= tq::tieredq_detail::read_wide_code(row, sp->second_offset, 2) << 2;
            }
            const uint32_t start = cdf[sym], freq = cdf[sym + 1] - start;
            const uint32_t limit = ((rans_l >> precision) << 16) * freq;
            uint32_t s = st[size_t(lane)];
            if (s >= limit) {
              out.push_back(uint16_t(s & 0xFFFFu));
              s >>= 16;
            }
            st[size_t(lane)] = ((s / freq) << precision) + (s % freq) + start;
          }
        }
      }
      for (size_t lane = 0; lane < lanes; ++lane) {
        out.push_back(uint16_t(st[lane] & 0xFFFFu));
        out.push_back(uint16_t(st[lane] >> 16));
      }
    }

    size_t total_words = 0;
    for (const auto& tw : tile_words) total_words += tw.size();
    if (total_words * sizeof(uint16_t) > std::numeric_limits<uint32_t>::max())
      throw std::length_error("entropy stream exceeds 4 GiB");
    words_.reserve(total_words);
    offsets_.reserve(ntiles + 1);
    for (const auto& tw : tile_words) {
      words_.insert(words_.end(), tw.begin(), tw.end());
      offsets_.push_back(uint32_t(words_.size()));
    }
    specs_.shrink_to_fit();
    raw_1bit_.shrink_to_fit();
    raw_1bit_data_.shrink_to_fit();
    offsets_.shrink_to_fit();
    words_.shrink_to_fit();
  }

  size_t memory_bytes() const {
    size_t bytes = sizeof(*this) + specs_.capacity() * sizeof(StreamSpec) +
                   raw_1bit_.capacity() * sizeof(uint32_t) + raw_1bit_data_.capacity() +
                   words_.capacity() * sizeof(uint16_t) + offsets_.capacity() * sizeof(uint32_t);
    for (const auto& distribution : distributions_) bytes += distribution.capacity() * sizeof(uint16_t);
    return bytes;
  }

  DecodeTable decode_table() const {
    DecodeTable lookup{};
    for (size_t did = 0; did < distributions_.size(); ++did) {
      const auto& cdf = distributions_[did];
      if (cdf.empty()) continue;
      for (size_t sym = 0; sym + 1 < cdf.size(); ++sym) {
        const uint32_t start = cdf[sym], freq = cdf[sym + 1] - start;
        for (uint32_t slot = start; slot < start + freq; ++slot) {
          lookup[did][slot] = uint32_t(sym) | (freq << 8) | ((slot - start) << 20);
        }
      }
    }
    return lookup;
  }

  // Writes only the PCA payload of each row. The caller fills in the ordinary TieredQ metadata.
  void decode(size_t tile, size_t count, size_t stride, size_t code_bytes,
              const DecodeTable& lookup, uint8_t* rows) const {
    for (size_t i = 0; i < count; ++i) std::fill_n(rows + i * stride, code_bytes, uint8_t(0));

    const uint16_t* ptr = words_.data() + offsets_[tile + 1] - 2 * lanes;
    std::array<uint32_t, lanes> st;
    for (size_t lane = 0; lane < lanes; ++lane) {
      st[lane] = uint32_t(ptr[2 * lane]) | (uint32_t(ptr[2 * lane + 1]) << 16);
    }

    constexpr uint32_t mask = scale - 1;
    const size_t groups = (count + lanes - 1) / lanes;
    for (size_t g = 0; g < groups; ++g) {
      const size_t g_base = g * lanes;
      const size_t g_live = std::min(lanes, count - g_base);
      for (const auto& sp : specs_) {
        const uint32_t* lut = lookup[sp.dist_id].data();
        alignas(16) uint8_t syms[lanes];
        for (size_t lane = 0; lane < lanes; ++lane) {
          uint32_t x = st[lane];
          const uint32_t e = lut[x & mask];
          syms[lane] = uint8_t(e & 0xFFu);
          x = ((e >> 8) & 0xFFFu) * (x >> precision) + (e >> 20);
          if (x < rans_l) x = (x << 16) | *--ptr;
          st[lane] = x;
        }
        if (sp.second_offset != UINT32_MAX) {
          for (size_t lane = 0; lane < g_live; ++lane) {
            uint8_t* row = rows + (g_base + lane) * stride;
            tq::tieredq_detail::write_code(row, sp.offset, 2, syms[lane] & 3u);
            tq::tieredq_detail::write_code(row, sp.second_offset, 2, syms[lane] >> 2);
          }
        } else {
          for (size_t lane = 0; lane < g_live; ++lane) {
            tq::tieredq_detail::write_code(rows + (g_base + lane) * stride, sp.offset, sp.width, syms[lane]);
          }
        }
      }
    }

    const size_t n1 = raw_1bit_.size();
    if (n1 > 0) {
      const size_t start = tile * tile_rows;
      for (size_t i = 0; i < count; ++i) {
        uint8_t* row = rows + i * stride;
        const size_t base_bit = (start + i) * n1;
        for (size_t b = 0; b < n1; ++b) {
          const size_t pos = base_bit + b;
          const uint32_t v = (raw_1bit_data_[pos >> 3] >> (pos & 7)) & 1u;
          if (v) tq::tieredq_detail::write_code(row, raw_1bit_[b], 1, 1);
        }
      }
    }
  }

 private:
  struct StreamSpec {
    uint32_t offset;
    uint32_t width;
    uint32_t second_offset;
    uint32_t dist_id;
  };
  std::array<std::vector<uint16_t>, 9> distributions_;
  std::vector<StreamSpec> specs_;
  std::vector<uint32_t> raw_1bit_;
  std::vector<uint8_t> raw_1bit_data_;
  std::vector<uint16_t> words_;
  std::vector<uint32_t> offsets_{0};
};
}  // namespace compact_metadata
