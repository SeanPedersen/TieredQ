// IVFHyperHullIndex: on clustered data it reaches high recall@10 against brute force with SQ8 and FP16 finals, with
// and without a graph, with the projected rows held as fp32 / fp16 or re-projected per stage, and below 128 input dims
// (zero-padded PCA); scores are minus the final store's squared distances; the scalar and AVX2 kernels agree;
// serialization round-trips bit for bit and rejects corruption; short results are padded; builds are deterministic
// on both build paths; invalid configs and search widths are rejected.
#include "tieredq/ivf_hyperhull.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using namespace tq;
void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}
template <class F> bool rejects(F&& action) {
  try {
    action();
  } catch (const std::exception&) {
    return true;
  }
  return false;
}
constexpr size_t k = 10;

// Gaussian mixture: centres spread wide, members close, so the coarse/fine partition matters.
std::vector<float> clustered_rows(size_t count, size_t dims, uint32_t seed) {
  constexpr size_t centres = 40;
  std::mt19937 random(seed);
  std::normal_distribution<float> normal;
  std::vector<float> centre(centres * dims), data(count * dims);
  for (auto& v : centre) v = 4.0f * normal(random);
  for (size_t i = 0; i < count; ++i) {
    const size_t c = random() % centres;
    for (size_t d = 0; d < dims; ++d) data[i * dims + d] = centre[c * dims + d] + normal(random);
  }
  return data;
}

float squared_distance(const float* a, const float* b, size_t dims) {
  float sum = 0;
  for (size_t d = 0; d < dims; ++d) sum += (a[d] - b[d]) * (a[d] - b[d]);
  return sum;
}

std::vector<uint32_t> brute_force(const std::vector<float>& rows, const std::vector<float>& queries, size_t dims) {
  const size_t n = rows.size() / dims, q = queries.size() / dims;
  std::vector<uint32_t> truth(q * k), order(n);
  std::vector<float> dist(n);
  for (size_t i = 0; i < q; ++i) {
    for (size_t r = 0; r < n; ++r) dist[r] = squared_distance(queries.data() + i * dims, rows.data() + r * dims, dims);
    std::iota(order.begin(), order.end(), 0u);
    std::partial_sort(order.begin(), order.begin() + k, order.end(),
                      [&](uint32_t a, uint32_t b) { return dist[a] < dist[b]; });
    std::copy_n(order.begin(), k, truth.begin() + std::ptrdiff_t(i * k));
  }
  return truth;
}

double recall(const std::vector<uint32_t>& ids, const std::vector<uint32_t>& truth) {
  size_t hits = 0;
  for (size_t i = 0; i < truth.size() / k; ++i)
    for (size_t j = 0; j < k; ++j)
      hits += std::count(ids.begin() + std::ptrdiff_t(i * k), ids.begin() + std::ptrdiff_t((i + 1) * k), truth[i * k + j]);
  return double(hits) / double(truth.size());
}

struct Results {
  std::vector<float> scores;
  std::vector<uint32_t> ids;
};
Results run(const IVFHyperHullIndex& index, const std::vector<float>& queries, const IVFHyperHullSearch& params) {
  const size_t q = queries.size() / index.dimensions();
  Results r{std::vector<float>(q * k), std::vector<uint32_t>(q * k)};
  index.search(queries.data(), q, k, params, r.scores.data(), r.ids.data());
  return r;
}

void check_recall_and_scores(IVFHyperHullProjections projections, IVFHyperHullFinal final_stage) {
  constexpr size_t dims = 200, rows = 4000, queries = 100;
  const auto data = clustered_rows(rows, dims, 1), query = clustered_rows(queries, dims, 2);
  const auto truth = brute_force(data, query, dims);
  IVFHyperHullConfig config;
  config.dimensions = dims;
  config.final_stage = final_stage;
  config.projections = projections;
  const auto index = IVFHyperHullIndex::build(config, data.data(), rows);
  require(index.size() == rows && index.lists() == IVFHyperHullConfig::automatic_lists(rows), "index shape");
  require(index.config().pca_dims == 256 && index.graph_k() == 24, "resolved config");
  require(index.config().projections == projections, "build path recorded");
  const auto result = run(index, query, index.search_params(4.0));
  require(recall(result.ids, truth) >= 0.95, "recall@10 at effort 4");
  require(recall(run(index, query, index.search_params(1.0)).ids, truth) >= 0.8, "recall@10 at effort 1");
  const float tolerance = final_stage == IVFHyperHullFinal::sq8 ? 0.05f : 0.002f;
  for (size_t i = 0; i < queries; ++i)
    for (size_t j = 0; j < k; ++j) {
      const float exact = squared_distance(query.data() + i * dims, data.data() + size_t(result.ids[i * k + j]) * dims, dims);
      require(std::abs(-result.scores[i * k + j] - exact) <= tolerance * exact, "score is minus the squared distance");
      require(j == 0 || result.scores[i * k + j] <= result.scores[i * k + j - 1], "best first");
    }
  const size_t row_bytes = final_stage == IVFHyperHullFinal::sq8 ? dims : 2 * dims;
  require(index.storage_bytes() > rows * row_bytes && index.storage_bytes() < rows * (row_bytes + 400) + (2u << 20),
          "storage bytes");
}

void recall_and_scores() {
  using P = IVFHyperHullProjections;
  for (const auto projections : {P::fp32, P::fp16, P::stream})
    for (const auto final_stage : {IVFHyperHullFinal::sq8, IVFHyperHullFinal::fp16})
      check_recall_and_scores(projections, final_stage);
}

void kernels_agree() {
  constexpr size_t dims = 128, rows = 3000, queries = 50;
  const auto data = clustered_rows(rows, dims, 3), query = clustered_rows(queries, dims, 4);
  IVFHyperHullConfig config;
  config.dimensions = dims;
  const auto index = IVFHyperHullIndex::build(config, data.data(), rows);
  auto params = index.search_params(2.0);
  params.kernel = TieredQKernel::scalar;
  const auto scalar = run(index, query, params);
  params.kernel = TieredQKernel::automatic;
  const auto fast = run(index, query, params);
  size_t same = 0;
  for (size_t i = 0; i < scalar.ids.size(); ++i) {
    same += scalar.ids[i] == fast.ids[i];
    require(std::abs(scalar.scores[i] - fast.scores[i]) <= 1e-3f * std::max(1.0f, std::abs(scalar.scores[i])),
            "kernels score alike");
  }
  require(same >= scalar.ids.size() * 99 / 100, "kernels rank alike");
}

void low_dims_without_graph() {
  constexpr size_t dims = 100, rows = 3000, queries = 80;
  const auto data = clustered_rows(rows, dims, 5), query = clustered_rows(queries, dims, 6);
  IVFHyperHullConfig config;
  config.dimensions = dims;
  config.graph_k = 0;
  const auto index = IVFHyperHullIndex::build(config, data.data(), rows);
  require(index.config().pca_dims == 128 && index.graph_k() == 0 && index.search_params().hops == 0 &&
              index.search_params().ef == 0,
          "no graph");
  require(recall(run(index, query, index.search_params(4.0)).ids, brute_force(data, query, dims)) >= 0.9,
          "recall@10 without graph, 100 dims");
}

void high_dims_nav_walk() {
  constexpr size_t dims = 320, rows = 3000, queries = 60;
  // Decaying-spectrum clustered embeddings (like neural embeddings) where PCA-256 holds most energy.
  auto all = clustered_rows(rows + queries, dims, 11);
  for (size_t i = 0; i < rows + queries; ++i)
    for (size_t d = 0; d < dims; ++d) all[i * dims + d] /= std::sqrt(1.0f + float(d) / 16.0f);
  const std::vector<float> data(all.begin(), all.begin() + std::ptrdiff_t(rows * dims));
  const std::vector<float> query(all.begin() + std::ptrdiff_t(rows * dims), all.end());
  const auto truth = brute_force(data, query, dims);
  IVFHyperHullConfig config;
  config.dimensions = dims;  // > pca_dims (256), triggers nav_q4 walk + SQ8 rerank
  const auto index = IVFHyperHullIndex::build(config, data.data(), rows);
  require(index.config().pca_dims == 256 && index.graph_k() == 24 && index.search_params().ef > 0, "nav_q4 config");
  const auto fast = run(index, query, index.search_params(4.0));
  require(recall(fast.ids, truth) >= 0.95, "high-dim nav_q4 recall@10");
  auto scalar_p = index.search_params(4.0);
  scalar_p.kernel = TieredQKernel::scalar;
  const auto scalar = run(index, query, scalar_p);
  size_t same = 0;
  for (size_t i = 0; i < scalar.ids.size(); ++i) same += scalar.ids[i] == fast.ids[i];
  require(same >= scalar.ids.size() * 98 / 100, "high-dim nav_q4 scalar/avx2 agree");
  const auto bytes = index.serialize();
  const auto loaded = IVFHyperHullIndex::deserialize(bytes);
  require(loaded.serialize() == bytes && loaded.storage_bytes() == index.storage_bytes(), "high-dim round trip");
  const auto reloaded = run(loaded, query, index.search_params(2.0));
  const auto orig = run(index, query, index.search_params(2.0));
  require(reloaded.ids == orig.ids && reloaded.scores == orig.scores, "high-dim loaded answers alike");
}

void serialization_and_determinism() {
  constexpr size_t dims = 96, rows = 2000, queries = 30;
  const auto data = clustered_rows(rows, dims, 7), query = clustered_rows(queries, dims, 8);
  IVFHyperHullConfig config;
  config.dimensions = dims;
  config.graph_k = 8;
  config.projections = IVFHyperHullProjections::fp32;
  const auto held = IVFHyperHullIndex::build(config, data.data(), rows).serialize();
  require(IVFHyperHullIndex::build(config, data.data(), rows).serialize() == held, "deterministic build");
  config.projections.reset();
  require(config.resolved_projections() == IVFHyperHullProjections::stream,
          "automatic streaming at dimensions <= 2 x pca_dims");
  auto wide = config;
  wide.dimensions = 1536;
  require(wide.resolved_projections() == IVFHyperHullProjections::fp16, "automatic fp16 above 2 x pca_dims");
  const auto index = IVFHyperHullIndex::build(config, data.data(), rows);
  const auto bytes = index.serialize();
  require(IVFHyperHullIndex::build(config, data.data(), rows).serialize() == bytes, "deterministic streaming build");
  const auto loaded = IVFHyperHullIndex::deserialize(bytes);
  require(loaded.serialize() == bytes && loaded.storage_bytes() == index.storage_bytes(), "round trip");
  const auto params = index.search_params(2.0);
  const auto a = run(index, query, params), b = run(loaded, query, params);
  require(a.ids == b.ids && a.scores == b.scores, "loaded index answers alike");
  auto corrupt = bytes;
  corrupt[bytes.size() / 2] ^= 1;
  require(rejects([&] { IVFHyperHullIndex::deserialize(corrupt); }), "corruption rejected");
  require(rejects([&] { IVFHyperHullIndex::deserialize({bytes.begin(), bytes.end() - 9}); }), "truncation rejected");
}

void padding_and_validation() {
  constexpr size_t dims = 64, rows = 40;
  const auto data = clustered_rows(rows, dims, 9);
  IVFHyperHullConfig config;
  config.dimensions = dims;
  const auto index = IVFHyperHullIndex::build(config, data.data(), rows);
  constexpr size_t wide = 64;
  std::vector<float> scores(wide);
  std::vector<uint32_t> ids(wide);
  auto params = index.search_params(1.0);
  params.shortlist = index.lists();
  params.fine_cells = params.refine = params.rerank = 1000;
  index.search(data.data(), 1, wide, params, scores.data(), ids.data());
  require(ids[0] == 0 && scores[0] > -1.0f, "self found first");
  require(std::count(ids.begin(), ids.end(), UINT32_MAX) == wide - rows, "short results padded");
  require(std::isinf(scores.back()) && scores.back() < 0, "padding scores -inf");

  require(rejects([&] { IVFHyperHullIndex::build(IVFHyperHullConfig{}, data.data(), rows); }), "dimensions required");
  auto bad = config;
  bad.pca_dims = 100;
  require(rejects([&] { IVFHyperHullIndex::build(bad, data.data(), rows); }), "pca_dims multiple of 64");
  bad = config;
  bad.coarse_lists = rows + 1;
  require(rejects([&] { IVFHyperHullIndex::build(bad, data.data(), rows); }), "too many lists");
  params.rerank = 0;
  require(rejects([&] { index.search(data.data(), 1, wide, params, scores.data(), ids.data()); }), "zero rerank");
  require(rejects([&] { index.search_params(0.0); }), "effort must be positive");
}
}  // namespace

int main() {
  try {
    recall_and_scores();
    kernels_agree();
    low_dims_without_graph();
    high_dims_nav_walk();
    serialization_and_determinism();
    padding_and_validation();
  } catch (const std::exception& error) {
    std::cerr << "ivf_hyperhull: " << error.what() << "\n";
    return 1;
  }
  std::cout << "ivf_hyperhull: ok\n";
  return 0;
}
