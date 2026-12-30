// Ids, added rows, deletion, allow lists, rebuilding and saving of IVFGraphIndex (#54): seeded random operations
// against a plain id -> vector model with brute-force neighbours.
#include "portable_normal.h"
#include "tieredq/ivf_graph.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace tq;
constexpr size_t min_build_rows = 256, refill = 400;
constexpr size_t rows = 1500, queries = 20, k = 10;
void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error("ivf_graph live: " + message);
}
template <class Error, class F> void rejects(F action, const char* message) {
  try {
    action();
  } catch (const Error&) {
    return;
  }
  throw std::runtime_error(message);
}
// Values stop at a bound that many rows reach, so that SQ8 trains the same range on any subset.
std::vector<float> clustered(size_t count, size_t dims, uint32_t seed) {
  constexpr size_t centres = 12;
  constexpr float bound = 2.5f;
  std::mt19937 centre_random(5), random(seed);
  PortableNormal normal;
  std::vector<float> centre(centres * dims), data(count * dims);
  for (auto& v : centre) v = 1.5f * normal(centre_random);
  for (size_t i = 0; i < count; ++i)
    for (size_t d = 0; d < dims; ++d)
      data[i * dims + d] = std::clamp(centre[i % centres * dims + d] + normal(random), -bound, bound);
  return data;
}

// tolerance: of a score relative to the true squared distance; recall: of the approximate searches.
struct Layout {
  uint32_t dims, graph_k;
  IVFGraphFinal final_stage;
  uint32_t code_bits;
  double tolerance, recall;
};
struct Results {
  size_t width;
  std::vector<float> scores;
  std::vector<uint64_t> ids;
};

// Every query's hits with equal scores in id order, as rebuilding may swap them.
std::vector<std::pair<float, uint64_t>> by_score_and_id(const Results& results) {
  std::vector<std::pair<float, uint64_t>> hits;
  for (size_t i = 0; i < results.ids.size(); ++i) hits.emplace_back(results.scores[i], results.ids[i]);
  for (auto first = hits.begin(); first != hits.end(); first += std::ptrdiff_t(results.width))
    std::sort(first, first + std::ptrdiff_t(results.width));
  return hits;
}

class Lifecycle {
 public:
  Lifecycle(const Layout& layout, bool from_vectors)
      : layout_(layout), from_vectors_(from_vectors), data_(clustered(rows, layout.dims, 1)), probes_(clustered(queries, layout.dims, 2)),
        index_(IVFGraphIndex::build(config(), data_.data(), built)), random_(layout.dims + layout.graph_k) {
    for (size_t row = 0; row < built; ++row) alive_[row] = uint32_t(row), known_.push_back(row);
  }
  void run() {
    check("built");
    size_t next = built;
    for (const size_t batch : {1, 1, 298, 200}) {
      add(next, batch);
      next += batch;
      check("added");
      remove(batch / 2 + 20);
      check("removed");
      reload();
      if (batch == 298) {
        compact();
        check("compacted");
      }
    }
    require(next == rows, "not every row was added");
    while (alive_.size() > 5) erase_first();
    check("nearly emptied");
    compact();
    check("compacted to a few rows");
    while (!alive_.empty()) erase_first();
    require(search(k, nullptr).width == 0, "an emptied index has results");
    compact();
    reload();
    require(index_.size() == 0, "compact() kept deleted rows");
    const uint64_t last = *std::max_element(known_.begin(), known_.end());
    index_.add(data_.data(), refill);
    for (size_t i = 0; i < refill; ++i) alive_[last + 1 + i] = uint32_t(i);
    check("refilled");
    reload();
    compact();
    require(index_.added_rows() == 0, "compact() left added rows");
    check("rebuilt from a refilled index");
  }

 private:
  static constexpr size_t built = 1000;
  IVFGraphConfig config() const {
    IVFGraphConfig config;
    config.dimensions = layout_.dims;
    config.graph_k = layout_.graph_k;
    config.final_stage = layout_.final_stage;
    config.final_code_bits = layout_.code_bits;
    return config;
  }
  float distance(size_t query, uint32_t row) const {
    float sum = 0;
    for (size_t d = 0; d < layout_.dims; ++d) {
      const float difference = probes_[query * layout_.dims + d] - data_[size_t(row) * layout_.dims + d];
      sum += difference * difference;
    }
    return sum;
  }
  void add(size_t first, size_t count) {
    std::vector<uint64_t> ids;
    for (size_t row = first; row < first + count; ++row) {
      uint64_t id = (uint64_t(row) << 33) + 5;
      if (row % 2)
        for (const uint64_t old : known_)
          if (!alive_.count(old) && std::find(ids.begin(), ids.end(), old) == ids.end()) {
            id = old;
            break;
          }
      ids.push_back(id);
    }
    const float* vectors = data_.data() + first * layout_.dims;
    auto taken = ids;
    taken.back() = alive_.begin()->first;
    const size_t before = index_.size();
    rejects<std::invalid_argument>([&] { index_.add(vectors, count, taken.data()); }, "a live id was added again");
    require(index_.size() == before, "a rejected add() changed the index");
    index_.add(vectors, count, ids.data());
    for (size_t i = 0; i < count; ++i) alive_[ids[i]] = uint32_t(first + i), known_.push_back(ids[i]);
  }
  void remove(size_t count) {
    std::vector<uint64_t> ids;
    for (size_t i = 0; i < count; ++i) ids.push_back(known_[random_() % known_.size()]);
    size_t expected = 0;
    for (const uint64_t id : std::set<uint64_t>(ids.begin(), ids.end())) expected += alive_.erase(id);
    ids.push_back(uint64_t(1) << 60);  // never an id
    require(index_.remove(ids.data(), ids.size()) == expected, "remove() counted wrongly");
  }
  void erase_first() {
    require(index_.remove(alive_.begin()->first), "a live id was not removed");
    alive_.erase(alive_.begin());
  }
  void compact() {
    if (!from_vectors_ || alive_.size() < min_build_rows) {
      const auto before = search(rows, nullptr);
      index_.compact();
      const auto after = search(rows, nullptr);
      require(by_score_and_id(before) == by_score_and_id(after), "compact() changed scores");
    } else {
      std::vector<float> vectors;
      std::vector<uint64_t> ids;
      for (auto entry = alive_.rbegin(); entry != alive_.rend(); ++entry) {
        ids.push_back(entry->first);
        const auto row = data_.begin() + std::ptrdiff_t(size_t(entry->second) * layout_.dims);
        vectors.insert(vectors.end(), row, row + layout_.dims);
      }
      rejects<std::invalid_argument>([&] { index_.compact(vectors.data(), ids.data(), ids.size() - 1); },
                                     "compact() accepted a missing vector");
      index_.compact(vectors.data(), ids.data(), ids.size());
    }
    require(index_.size() == alive_.size(), "compact() kept deleted rows");
  }
  void reload() {
    const std::string path = "ivf_graph_live_test.tq";
    const auto before = search(k, nullptr);
    index_.save(path);
    auto loaded = IVFGraphIndex::load(path);
    std::remove(path.c_str());
    require(loaded.serialize() == index_.serialize(), "file and byte formats differ");
    index_ = std::move(loaded);
    const auto after = search(k, nullptr);
    require(before.scores == after.scores && before.ids == after.ids, "saving and loading changed results");
  }
  Results search(size_t wanted, const TieredQFilter* filter) const {
    Results out{index_.result_width(wanted, filter), {}, {}};
    out.scores.resize(queries * out.width);
    out.ids.resize(queries * out.width);
    index_.search(probes_.data(), queries, wanted, index_.search_params(2.0), out.scores.data(), out.ids.data(), filter);
    return out;
  }
  void compare(const Results& found, size_t wanted, const std::map<uint64_t, uint32_t>& allowed,
               const std::string& step) const {
    require(found.width == std::min(wanted, allowed.size()), step + ": wrong result width");
    size_t hits = 0;
    for (size_t q = 0; q < queries; ++q) {
      std::vector<float> best;
      for (const auto& entry : allowed) best.push_back(distance(q, entry.second));
      std::sort(best.begin(), best.end());
      std::set<uint64_t> unique;
      for (size_t i = 0; i < found.width; ++i) {
        const auto hit = allowed.find(found.ids[q * found.width + i]);
        require(hit != allowed.end() && unique.insert(hit->first).second,
                step + ": a deleted, disallowed or repeated id was returned");
        const float expected = distance(q, hit->second);
        require(std::abs(-found.scores[q * found.width + i] - expected) <= layout_.tolerance * expected,
                step + ": id " + std::to_string(hit->first) + " scores " + std::to_string(-found.scores[q * found.width + i]) +
                    " at distance " + std::to_string(expected));
        hits += expected <= best[found.width - 1];
      }
    }
    const double recall = double(hits) / double(queries * found.width);
    require(recall >= layout_.recall, step + ": recall " + std::to_string(recall));
  }
  void check(const std::string& step) const {
    require(index_.live_size() == alive_.size(), step + ": wrong live size");
    for (size_t i = 0; i < known_.size(); i += 7)
      require(index_.contains(known_[i]) == (alive_.count(known_[i]) != 0), step + ": contains() disagrees");
    compare(search(k, nullptr), k, alive_, step);
    compare(search(rows, nullptr), rows, alive_, step + ", all rows");
    for (const size_t stride : {2, 5, 100}) {
      std::map<uint64_t, uint32_t> allowed;
      std::vector<uint64_t> ids;
      size_t position = 0;
      for (const auto& entry : alive_)
        if (position++ % stride == 0) allowed.insert(entry), ids.push_back(entry.first);
      ids.push_back(ids.front());  // duplicates count once
      const auto filter = index_.make_filter(ids.data(), ids.size());
      require(filter.size() == allowed.size(), step + ": wrong filter size");
      compare(search(k, &filter), k, allowed, step + ", one in " + std::to_string(stride));
    }
  }

  Layout layout_;
  bool from_vectors_;  // compact() gets the vectors
  std::vector<float> data_, probes_;
  IVFGraphIndex index_;
  std::mt19937 random_;
  std::map<uint64_t, uint32_t> alive_;  // id -> vector
  std::vector<uint64_t> known_;
};

void clipped_rows_are_counted() {
  constexpr size_t dims = 128, count = 300;
  const auto data = clustered(count, dims, 3);
  IVFGraphConfig config;
  config.dimensions = dims;
  auto index = IVFGraphIndex::build(config, data.data(), count);
  auto far = std::vector<float>(data.begin(), data.begin() + 2 * dims);
  index.add(far.data(), 2);
  require(index.clipped_rows() == 0, "rows inside the trained range count as clipped");
  far[0] = 100.0f;
  index.add(far.data(), 1);
  require(index.clipped_rows() == 1, "a row outside the trained range is not counted");
  far[0] = std::nanf("");
  rejects<std::invalid_argument>([&] { index.add(far.data(), 1); }, "a NaN row was added");
}
}  // namespace

void ivf_graph_live_tests() {
  using enum IVFGraphFinal;
  for (const Layout& layout : {Layout{64, 16, sq8, 0, 0.02, 0.9}, Layout{320, 16, sq8, 0, 0.02, 0.9},
                               Layout{64, 0, sq8, 0, 0.02, 0.9}, Layout{160, 16, fp16, 0, 0.002, 0.9},
                               Layout{320, 0, fp16, 0, 0.002, 0.9}, Layout{128, 16, tieredq, 512, 0.25, 0.7},
                               Layout{288, 16, tieredq, 288 * 2, 0.5, 0.5}, Layout{128, 0, tieredq, 512, 0.25, 0.7}})
    try {
      for (const bool from_vectors : {false, true}) Lifecycle(layout, from_vectors).run();
    } catch (const std::exception& error) {
      throw std::runtime_error(std::to_string(layout.dims) + "d graph_k=" + std::to_string(layout.graph_k) + " final " +
                               std::to_string(int(layout.final_stage)) + ", " + error.what());
    }
  clipped_rows_are_counted();
}
