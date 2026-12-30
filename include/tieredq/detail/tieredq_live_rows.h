// Caller ids of an index's rows and which rows are deleted (#54). Ids equal row numbers until others are given, which
// costs nothing; explicit ids take 8 bytes a row plus a hash table of row numbers.
#pragma once
#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace tq::tieredq_detail {
struct Writer;

inline size_t bit_words(size_t bits) { return (bits + 63) / 64; }
inline void set_bit(std::vector<uint64_t>& bits, size_t i) { bits[i / 64] |= uint64_t(1) << (i % 64); }
inline void clear_bit(std::vector<uint64_t>& bits, size_t i) { bits[i / 64] &= ~(uint64_t(1) << (i % 64)); }
inline bool test_bit(const uint64_t* bits, size_t i) { return bits[i / 64] >> (i % 64) & 1; }
// Ones among bits [first, first + count).
size_t count_bits(const uint64_t* bits, size_t first, size_t count);

// Calls visit(i) for every one among bits [first, last), ascending.
template<class Visit> void for_each_bit(const uint64_t* bits, size_t first, size_t last, const Visit& visit) {
  constexpr size_t word_bits = 64;
  for (size_t word = first / word_bits; word * word_bits < last; ++word) {
    uint64_t left = bits[word];
    if (word == first / word_bits) left &= ~uint64_t(0) << (first % word_bits);
    for (; left; left &= left - 1) {
      const size_t i = word * word_bits + size_t(std::countr_zero(left));
      if (i >= last) return;
      visit(i);
    }
  }
}

// A bit per stored document, by manifold.
using DocumentBits = std::vector<std::vector<uint64_t>>;
// Every row's document, and its manifold when there are several.
struct RowDocuments {
  std::vector<uint32_t> document;
  std::vector<uint8_t> storage;
  size_t storage_of(size_t row) const { return storage.empty() ? 0 : storage[row]; }
};
// map with a batch of rows added; reuses its memory when the caller's reference is the only one.
std::shared_ptr<const RowDocuments> extended(std::shared_ptr<const RowDocuments> map,
                                             const std::vector<uint32_t>& documents, const std::vector<uint8_t>& storages);
// Unique per index content, so that a filter serves an unchanged index and its copies only.
uint64_t next_revision();

class LiveRows {
 public:
  // Rows 0..rows, all live, with their row numbers as ids.
  void reset(size_t rows);
  size_t rows() const { return rows_; }
  size_t live() const { return rows_ - dead_count_; }
  bool any_dead() const { return dead_count_ != 0; }
  // Whether ids are row numbers and nothing was deleted, so there is nothing to save.
  bool plain() const { return !explicit_ && !dead_count_; }
  bool alive(size_t row) const { return dead_.empty() || !test_bit(dead_.data(), row); }
  uint64_t id(size_t row) const { return explicit_ ? ids_[row] : row; }
  // The live row holding id.
  std::optional<uint32_t> find(uint64_t id) const;
  // The row that held id, now deleted.
  std::optional<uint32_t> remove(uint64_t id);
  // Throws std::invalid_argument for ids that are live or repeated.
  void check_new(const uint64_t* ids, size_t count) const;
  // Rows appended with ids checked by check_new(), or (null) with the ids after the largest one ever used.
  void append(const uint64_t* ids, size_t count);
  // Only the live rows, renumbered in order, under their ids.
  LiveRows compacted() const;
  size_t allocated_bytes() const;
  void write(Writer& writer) const;
  template<class Reader> static LiveRows read(Reader& reader);

 private:
  size_t slot_of(uint64_t id) const;
  void make_explicit();
  void place(uint32_t row);
  void rehash();
  size_t rows_ = 0, dead_count_ = 0;
  uint64_t next_id_ = 0;
  bool explicit_ = false;
  std::vector<uint64_t> ids_;    // of every row, when explicit
  std::vector<uint32_t> table_;  // open addressing over ids_, at most half full; an id's latest row
  std::vector<uint64_t> dead_;   // a bit per row; empty while none is deleted
};
}  // namespace tq::tieredq_detail
