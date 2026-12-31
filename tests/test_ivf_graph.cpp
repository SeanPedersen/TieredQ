// IVFGraphIndex: on clustered data it reaches high recall@10 against brute force with SQ8 and FP16 finals, with
// and without a graph, with the projected rows held as fp32 / fp16 or re-projected per stage, and below 128 input dims
// (zero-padded PCA); scores are minus the final store's squared distances; the scalar and native kernels agree;
// serialization round-trips bit for bit and rejects corruption; short results are padded; builds are deterministic
// on both build paths; invalid configs and search widths are rejected.
#include "portable_normal.h"
#include "../src/tieredq_io.h"
#include "tieredq/ivf_graph.h"
#include "../src/ivf_graph_kernels.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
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
  PortableNormal normal;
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

// Reports the measured recall on failure, so a CI miss shows its margin.
void require_recall(double measured, double bound, const char* message) {
  if (measured < bound)
    throw std::runtime_error(std::string(message) + ": " + std::to_string(measured) + " < " + std::to_string(bound));
}

struct Results {
  std::vector<float> scores;
  std::vector<uint32_t> ids;
};
Results run(const IVFGraphIndex& index, const std::vector<float>& queries, const IVFGraphSearch& params) {
  const size_t q = queries.size() / index.dimensions();
  Results r{std::vector<float>(q * k), std::vector<uint32_t>(q * k)};
  index.search(queries.data(), q, k, params, r.scores.data(), r.ids.data());
  return r;
}

void check_recall_and_scores(IVFGraphProjections projections, IVFGraphFinal final_stage) {
  constexpr size_t dims = 200, rows = 4000, queries = 100;
  const auto data = clustered_rows(rows, dims, 1), query = clustered_rows(queries, dims, 2);
  const auto truth = brute_force(data, query, dims);
  IVFGraphConfig config;
  config.dimensions = dims;
  config.final_stage = final_stage;
  config.projections = projections;
  const auto index = IVFGraphIndex::build(config, data.data(), rows);
  require(index.size() == rows && index.lists() == IVFGraphConfig::automatic_lists(rows), "index shape");
  require(index.config().pca_dims == 256 && index.graph_k() == 24, "resolved config");
  require(index.config().projections == projections, "build path recorded");
  const auto result = run(index, query, index.search_params(4.0));
  // Data seeds 1-701 (step 100) gave 0.915-0.991 at effort 4 and 0.804-0.929 at effort 1 over all six configs on an
  // AVX2 and an AVX-512 host (BLAS kernels shift the partition like a seed); the bounds sit below that spread so the
  // test checks quality, not the seed or the host.
  require_recall(recall(result.ids, truth), 0.90, "recall@10 at effort 4");
  require_recall(recall(run(index, query, index.search_params(1.0)).ids, truth), 0.78, "recall@10 at effort 1");
  const float tolerance = final_stage == IVFGraphFinal::sq8 ? 0.05f : 0.002f;
  for (size_t i = 0; i < queries; ++i)
    for (size_t j = 0; j < k; ++j) {
      const float exact = squared_distance(query.data() + i * dims, data.data() + size_t(result.ids[i * k + j]) * dims, dims);
      require(std::abs(-result.scores[i * k + j] - exact) <= tolerance * exact, "score is minus the squared distance");
      require(j == 0 || result.scores[i * k + j] <= result.scores[i * k + j - 1], "best first");
    }
  const size_t row_bytes = final_stage == IVFGraphFinal::sq8 ? dims : 2 * dims;
  require(index.storage_bytes() > rows * row_bytes && index.storage_bytes() < rows * (row_bytes + 400) + (2u << 20),
          "storage bytes");
}

void recall_and_scores() {
  using P = IVFGraphProjections;
  for (const auto projections : {P::fp32, P::fp16, P::stream})
    for (const auto final_stage : {IVFGraphFinal::sq8, IVFGraphFinal::fp16})
      check_recall_and_scores(projections, final_stage);
}

bool graph_kernel_available(TieredQKernel kernel) {
  try {
    tq::ivf_graph::kernels(kernel);
    return true;
  } catch (const std::invalid_argument&) {
    return false;
  }
}

void kernel_primitives_agree() {
  using namespace tq::ivf_graph;
  std::mt19937 random(17);
  constexpr size_t max_dims = 257, blocks = 2, count = 9;
  constexpr size_t suffix_bytes = plane_bytes + blocks * block_dims / 2;
  std::vector<int8_t> weights(plane_dims + blocks * block_dims);
  std::vector<int16_t> wide_weights(max_dims);
  std::vector<uint8_t> codes(max_dims), other(max_dims), rows(count * suffix_bytes);
  std::vector<float> query(max_dims), step(max_dims), other_float(max_dims), terms(2 * count);
  for (auto& value : weights) value = int8_t(int(random() % 255) - 127);
  for (auto& value : wide_weights) value = int16_t(int(random() % 2049) - 1024);
  for (auto* values : {&codes, &other, &rows}) for (auto& value : *values) value = uint8_t(random());
  for (auto* values : {&query, &step, &other_float, &terms})
    for (auto& value : *values) value = float(int(random() % 2001) - 1000) / 1000.0f;
  std::vector<uint16_t> half(max_dims);
  for (size_t i = 0; i < max_dims; ++i) half[i] = tieredq_detail::half_encode(other_float[i]);
  std::vector<uint32_t> indices{8, 1, 7, 2, 6, 3, 5, 4, 0};
  const auto& reference = kernels(TieredQKernel::scalar);
  for (auto choice : {TieredQKernel::automatic, TieredQKernel::avx2, TieredQKernel::avx512, TieredQKernel::neon}) {
    if (!graph_kernel_available(choice)) continue;
    const auto& actual = kernels(choice);
    std::vector<int32_t> expected(count), got(count);
    reference.plane_rows(weights.data(), rows.data(), suffix_bytes, indices.data(), count, expected.data());
    actual.plane_rows(weights.data(), rows.data(), suffix_bytes, indices.data(), count, got.data());
    require(expected == got, "plane kernel differs from scalar");
    std::vector<float> expected_scores(count), actual_scores(count);
    reference.plane_scores(weights.data(), rows.data(), count, terms.data(), 0.3f, 0.7f, 0.2f,
                           expected.data(), expected_scores.data());
    actual.plane_scores(weights.data(), rows.data(), count, terms.data(), 0.3f, 0.7f, 0.2f,
                        got.data(), actual_scores.data());
    require(expected == got, "plane score dots differ");
    for (size_t i = 0; i < count; ++i)
      require(std::abs(expected_scores[i] - actual_scores[i]) < 1e-3f, "plane scores differ");
    std::vector<uint16_t> terms_u16(2 * count);
    for (size_t i = 0; i < 2 * count; ++i) terms_u16[i] = uint16_t(random() % 65536);
    reference.plane_scores_u16(weights.data(), rows.data(), count, terms_u16.data(), 1e-4f, 0.3f, 0.7f, 2e-4f,
                               expected.data(), expected_scores.data());
    actual.plane_scores_u16(weights.data(), rows.data(), count, terms_u16.data(), 1e-4f, 0.3f, 0.7f, 2e-4f,
                            got.data(), actual_scores.data());
    require(expected == got, "plane u16 score dots differ");
    for (size_t i = 0; i < count; ++i)
      require(std::abs(expected_scores[i] - actual_scores[i]) < 1e-3f, "plane u16 scores differ");
    std::vector<uint8_t> nav_rows(count * blocks * (block_dims / 2));
    for (auto& value : nav_rows) value = uint8_t(random());
    reference.nav_scores_batch(weights.data(), blocks, nav_rows.data(), blocks * (block_dims / 2), terms_u16.data(),
                               indices.data(), count, 1e-4f, 0.3f, 0.7f, 2e-4f, expected_scores.data());
    actual.nav_scores_batch(weights.data(), blocks, nav_rows.data(), blocks * (block_dims / 2), terms_u16.data(),
                            indices.data(), count, 1e-4f, 0.3f, 0.7f, 2e-4f, actual_scores.data());
    for (size_t i = 0; i < count; ++i)
      require(std::abs(expected_scores[i] - actual_scores[i]) < 1e-3f, "nav batch scores differ");
    std::vector<uint8_t> nav_rows4(count * 4 * (block_dims / 2));
    for (auto& value : nav_rows4) value = uint8_t(random());
    reference.nav_scores_batch(weights.data(), 4, nav_rows4.data(), 4 * (block_dims / 2), terms_u16.data(),
                               indices.data(), count, 1e-4f, 0.3f, 0.7f, 2e-4f, expected_scores.data());
    actual.nav_scores_batch(weights.data(), 4, nav_rows4.data(), 4 * (block_dims / 2), terms_u16.data(),
                            indices.data(), count, 1e-4f, 0.3f, 0.7f, 2e-4f, actual_scores.data());
    for (size_t i = 0; i < count; ++i)
      require(std::abs(expected_scores[i] - actual_scores[i]) < 1e-3f, "nav4 batch scores differ");
    for (size_t sdims : {size_t(100), size_t(128)}) {
      std::vector<uint8_t> sq8_rows(count * sdims);
      for (auto& value : sq8_rows) value = uint8_t(random());
      std::vector<float> norm2(count);
      for (auto& value : norm2) value = float(random() % 1000) / 100.0f;
      reference.sq8_scores_batch(wide_weights.data(), sq8_rows.data(), sdims, norm2.data(), indices.data(), count,
                                 1.2f, -0.01f, expected_scores.data());
      actual.sq8_scores_batch(wide_weights.data(), sq8_rows.data(), sdims, norm2.data(), indices.data(), count,
                              1.2f, -0.01f, actual_scores.data());
      for (size_t i = 0; i < count; ++i)
        require(std::abs(expected_scores[i] - actual_scores[i]) < 1e-2f, "sq8 batch scores differ");
    }
    std::vector<float> mat_b(count * 73), mv_ref(count), mv_act(count);
    for (auto& value : mat_b) value = float(int(random() % 2001) - 1000) / 1000.0f;
    reference.gemv_abt(query.data(), 73, mat_b.data(), count, mv_ref.data());
    actual.gemv_abt(query.data(), 73, mat_b.data(), count, mv_act.data());
    for (size_t i = 0; i < count; ++i)
      require(std::abs(mv_ref[i] - mv_act[i]) < 1e-3f, "gemv_abt differs");
    reference.suffix_rows(weights.data(), blocks, rows.data(), suffix_bytes, indices.data(), count, expected.data());
    actual.suffix_rows(weights.data(), blocks, rows.data(), suffix_bytes, indices.data(), count, got.data());
    require(expected == got, "suffix kernel differs from scalar");
    require(reference.nibble_dot(weights.data(), blocks, codes.data()) == actual.nibble_dot(weights.data(), blocks, codes.data()),
            "nibble kernel differs from scalar");
    auto near = [](float a, float b) { return std::abs(a - b) <= 1e-4f * std::max(1.0f, std::abs(a)); };
    require(near(reference.l2_nibble_pair(step.data(), blocks, codes.data(), other.data()),
                 actual.l2_nibble_pair(step.data(), blocks, codes.data(), other.data())), "nibble distance differs");
    for (size_t dims : {size_t(1), size_t(7), size_t(16), size_t(31), size_t(32), size_t(127), max_dims}) {
      require(reference.dot_u8_i16(wide_weights.data(), codes.data(), dims) == actual.dot_u8_i16(wide_weights.data(), codes.data(), dims),
              "integer dot differs");
      require(near(reference.l2_sq8(query.data(), step.data(), codes.data(), dims), actual.l2_sq8(query.data(), step.data(), codes.data(), dims)), "sq8 distance differs");
      require(near(reference.l2_sq8_pair(step.data(), codes.data(), other.data(), dims), actual.l2_sq8_pair(step.data(), codes.data(), other.data(), dims)), "sq8 pair differs");
      require(near(reference.l2_fp16(query.data(), half.data(), dims), actual.l2_fp16(query.data(), half.data(), dims)), "fp16 distance differs");
      require(near(reference.l2_f32(query.data(), other_float.data(), dims), actual.l2_f32(query.data(), other_float.data(), dims)), "float distance differs");
    }
  }
}

void kernels_agree() {
  constexpr size_t dims = 128, rows = 3000, queries = 50;
  const auto data = clustered_rows(rows, dims, 3), query = clustered_rows(queries, dims, 4);
  IVFGraphConfig config;
  config.dimensions = dims;
  const auto index = IVFGraphIndex::build(config, data.data(), rows);
  auto params = index.search_params(2.0);
  params.kernel = TieredQKernel::scalar;
  const auto scalar = run(index, query, params);
  for (auto kernel : {TieredQKernel::automatic, TieredQKernel::avx2, TieredQKernel::avx512, TieredQKernel::neon}) {
    if (!graph_kernel_available(kernel)) continue;
    params.kernel = kernel;
    const auto fast = run(index, query, params);
    size_t same = 0;
    for (size_t i = 0; i < scalar.ids.size(); ++i) {
      same += scalar.ids[i] == fast.ids[i];
      require(std::abs(scalar.scores[i] - fast.scores[i]) <= 1e-3f * std::max(1.0f, std::abs(scalar.scores[i])),
              "kernels score alike");
    }
    require(same >= scalar.ids.size() * 99 / 100, "kernels rank alike");
  }
}

void low_dims_without_graph() {
  constexpr size_t dims = 100, rows = 3000, queries = 80;
  const auto data = clustered_rows(rows, dims, 5), query = clustered_rows(queries, dims, 6);
  IVFGraphConfig config;
  config.dimensions = dims;
  config.graph_k = 0;
  const auto index = IVFGraphIndex::build(config, data.data(), rows);
  require(index.config().pca_dims == 128 && index.graph_k() == 0 &&
              index.search_params().ef == 0,
          "no graph");
  // Data seeds gave 0.909-0.960; the bound sits below that spread.
  require_recall(recall(run(index, query, index.search_params(4.0)).ids, brute_force(data, query, dims)), 0.88,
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
  IVFGraphConfig config;
  config.dimensions = dims;  // > pca_dims (256), triggers nav_q4 walk + SQ8 rerank
  const auto index = IVFGraphIndex::build(config, data.data(), rows);
  require(index.config().pca_dims == 256 && index.graph_k() == 24 && index.search_params().ef > 0, "nav_q4 config");
  const auto fast = run(index, query, index.search_params(4.0));
  require_recall(recall(fast.ids, truth), 0.95, "high-dim nav_q4 recall@10");
  auto scalar_p = index.search_params(4.0);
  scalar_p.kernel = TieredQKernel::scalar;
  const auto scalar = run(index, query, scalar_p);
  size_t same = 0;
  for (size_t i = 0; i < scalar.ids.size(); ++i) same += scalar.ids[i] == fast.ids[i];
  require(same >= scalar.ids.size() * 98 / 100, "high-dim nav_q4 scalar/avx2 agree");
  const auto bytes = index.serialize();
  const auto loaded = IVFGraphIndex::deserialize(bytes);
  require(loaded.serialize() == bytes && loaded.storage_bytes() == index.storage_bytes(), "high-dim round trip");
  const auto reloaded = run(loaded, query, index.search_params(2.0));
  const auto orig = run(index, query, index.search_params(2.0));
  require(reloaded.ids == orig.ids && reloaded.scores == orig.scores, "high-dim loaded answers alike");
}

void serialization_and_determinism() {
  constexpr size_t dims = 96, rows = 2000, queries = 30;
  const auto data = clustered_rows(rows, dims, 7), query = clustered_rows(queries, dims, 8);
  IVFGraphConfig config;
  config.dimensions = dims;
  config.graph_k = 8;
  config.projections = IVFGraphProjections::fp32;
  const auto held = IVFGraphIndex::build(config, data.data(), rows).serialize();
  require(IVFGraphIndex::build(config, data.data(), rows).serialize() == held, "deterministic build");
  config.projections.reset();
  require(config.resolved_projections() == IVFGraphProjections::stream,
          "automatic streaming at dimensions <= 2 x pca_dims");
  auto wide = config;
  wide.dimensions = 1536;
  require(wide.resolved_projections() == IVFGraphProjections::fp16, "automatic fp16 above 2 x pca_dims");
  const auto index = IVFGraphIndex::build(config, data.data(), rows);
  const auto bytes = index.serialize();
  require(IVFGraphIndex::build(config, data.data(), rows).serialize() == bytes, "deterministic streaming build");
  const auto loaded = IVFGraphIndex::deserialize(bytes);
  require(loaded.serialize() == bytes && loaded.storage_bytes() == index.storage_bytes(), "round trip");
  const auto params = index.search_params(2.0);
  const auto a = run(index, query, params), b = run(loaded, query, params);
  require(a.ids == b.ids && a.scores == b.scores, "loaded index answers alike");
  // The version follows the eight-byte magic. Refresh the checksum to reach the version check.
  auto legacy = bytes;
  const size_t body = legacy.size() - sizeof(uint64_t);
  for (uint8_t version = 1; version <= 4; ++version) {
    legacy.at(8) = version;
    const auto hash = tieredq_detail::checksum(legacy.data(), body);
    for (size_t i = 0; i < sizeof(hash); ++i) legacy[body + i] = uint8_t(hash >> (8 * i));
    bool rejected = false;
    try { (void)IVFGraphIndex::deserialize(legacy); }
    catch (const std::runtime_error& e) {
      rejected = std::string(e.what()).ends_with("unsupported format version");
    }
    require(rejected, "legacy IVFGraph version was not diagnosed");
  }
  auto corrupt = bytes;
  corrupt[bytes.size() / 2] ^= 1;
  require(rejects([&] { IVFGraphIndex::deserialize(corrupt); }), "corruption rejected");
  require(rejects([&] { IVFGraphIndex::deserialize({bytes.begin(), bytes.end() - 9}); }), "truncation rejected");
}

void padding_and_validation() {
  constexpr size_t dims = 64, rows = 40;
  const auto data = clustered_rows(rows, dims, 9);
  IVFGraphConfig config;
  config.dimensions = dims;
  const auto index = IVFGraphIndex::build(config, data.data(), rows);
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

  require(rejects([&] { IVFGraphIndex::build(IVFGraphConfig{}, data.data(), rows); }), "dimensions required");
  auto bad = config;
  bad.pca_dims = 100;
  require(rejects([&] { IVFGraphIndex::build(bad, data.data(), rows); }), "pca_dims multiple of 64");
  bad = config;
  bad.coarse_lists = rows + 1;
  require(rejects([&] { IVFGraphIndex::build(bad, data.data(), rows); }), "too many lists");
  params.rerank = 0;
  require(rejects([&] { index.search(data.data(), 1, wide, params, scores.data(), ids.data()); }), "zero rerank");
  require(rejects([&] { index.search_params(0.0); }), "effort must be positive");
}

// From TieredQCoarseTraining::grouped_lists coarse lists on, rows are assigned through groups of lists: recall stays
// near that of the exact assignment one list below the threshold, and builds stay deterministic.
void grouped_coarse_lists_keep_recall() {
  constexpr size_t dims = 64, rows = 12000, queries = 200;
  constexpr double max_recall_loss = 0.03;
  const auto data = clustered_rows(rows, dims, 31), query = clustered_rows(queries, dims, 32);
  const auto truth = brute_force(data, query, dims);
  for (const auto projections : {IVFGraphProjections::fp32, IVFGraphProjections::fp16, IVFGraphProjections::stream}) {
    IVFGraphConfig config;
    config.dimensions = dims;
    config.fine_per_coarse = 4;
    config.graph_k = 0;
    config.projections = projections;
    const auto recall_at = [&](uint32_t lists) {
      config.coarse_lists = lists;
      const auto index = IVFGraphIndex::build(config, data.data(), rows);
      return recall(run(index, query, index.search_params(4.0)).ids, truth);
    };
    const double exact = recall_at(TieredQCoarseTraining::grouped_lists - 1);
    const double grouped = recall_at(TieredQCoarseTraining::grouped_lists);
    require_recall(grouped, exact - max_recall_loss, "recall@10 with grouped coarse lists");
    require(recall_at(TieredQCoarseTraining::grouped_lists) == grouped, "grouped builds are deterministic");
  }
}

std::vector<float> normalize_rows(std::vector<float> rows, size_t dims) {
  const size_t n = rows.size() / dims;
  for (size_t i = 0; i < n; ++i) {
    float norm2 = 0;
    for (size_t d = 0; d < dims; ++d) norm2 += rows[i * dims + d] * rows[i * dims + d];
    const float inv = norm2 > 0 ? 1.0f / std::sqrt(norm2) : 0.0f;
    for (size_t d = 0; d < dims; ++d) rows[i * dims + d] *= inv;
  }
  return rows;
}

void tieredq_low_dim() {
  constexpr size_t dims = 200, rows = 4000, queries = 100;
  // Arbitrary L2 data (non-unit norm) from the same cluster distribution, with and without graph.
  const auto all = clustered_rows(rows + queries, dims, 21);
  const std::vector<float> data(all.begin(), all.begin() + std::ptrdiff_t(rows * dims));
  const std::vector<float> query(all.begin() + std::ptrdiff_t(rows * dims), all.end());
  const auto truth = brute_force(data, query, dims);
  for (const uint32_t graph_k : {24u, 0u}) {
    IVFGraphConfig config;
    config.dimensions = dims;
    config.final_stage = IVFGraphFinal::tieredq;
    config.final_code_bits = 4 * dims;
    config.final_metric = TieredQMetric::l2;
    config.graph_k = graph_k;
    const auto index = IVFGraphIndex::build(config, data.data(), rows);
    require(index.config().final_stage == IVFGraphFinal::tieredq && index.config().final_code_bits == 4 * dims,
            "tieredq low-dim config");
    const auto res = run(index, query, index.search_params(4.0));
    // Data seeds gave 0.885-0.913; the bound sits below that spread so the test checks quality, not the seed.
    require_recall(recall(res.ids, truth), 0.87, "tieredq low-dim L2 recall@10");
    for (size_t i = 0; i < queries; ++i)
      for (size_t j = 0; j < k; ++j) {
        const float exact =
            squared_distance(query.data() + i * dims, data.data() + size_t(res.ids[i * k + j]) * dims, dims);
        require(std::abs(-res.scores[i * k + j] - exact) <= 0.15f * std::max(1.0f, exact),
                "tieredq L2 score approximates -|q-x|^2");
        require(j == 0 || res.scores[i * k + j] <= res.scores[i * k + j - 1], "tieredq best first");
      }
  }

  // Unit-normalized decaying-spectrum data with cosine and inner_product metrics (default 2 * dims code_bits).
  auto spectral = all;
  for (size_t i = 0; i < rows + queries; ++i)
    for (size_t d = 0; d < dims; ++d) spectral[i * dims + d] /= std::sqrt(1.0f + float(d) / 16.0f);
  spectral = normalize_rows(std::move(spectral), dims);
  const std::vector<float> unit_data(spectral.begin(), spectral.begin() + std::ptrdiff_t(rows * dims));
  const std::vector<float> unit_query(spectral.begin() + std::ptrdiff_t(rows * dims), spectral.end());
  const auto unit_truth = brute_force(unit_data, unit_query, dims);
  for (const auto metric : {TieredQMetric::cosine, TieredQMetric::inner_product}) {
    IVFGraphConfig config;
    config.dimensions = dims;
    config.final_stage = IVFGraphFinal::tieredq;
    config.final_metric = metric;
    const auto index = IVFGraphIndex::build(config, unit_data.data(), rows);
    require(index.config().final_code_bits == 2 * dims && index.config().final_metric == metric,
            "tieredq default code_bits and metric");
    const auto res = run(index, unit_query, index.search_params(4.0));
    // Data seeds gave 0.836-0.876; the bound sits below that spread.
    require_recall(recall(res.ids, unit_truth), 0.82, "tieredq low-dim cosine/ip recall@10");
    for (size_t i = 0; i < queries; ++i)
      for (size_t j = 0; j < k; ++j) {
        const float exact = squared_distance(unit_query.data() + i * dims,
                                             unit_data.data() + size_t(res.ids[i * k + j]) * dims, dims);
        require(std::abs(-res.scores[i * k + j] - exact) <= 0.15f, "tieredq cosine/ip score approximates -|q-x|^2");
        require(j == 0 || res.scores[i * k + j] <= res.scores[i * k + j - 1], "tieredq cosine/ip best first");
      }
  }
}

void tieredq_high_dim_and_serialization() {
  constexpr size_t dims = 320, rows = 3000, queries = 60;
  auto all = clustered_rows(rows + queries, dims, 31);
  for (size_t i = 0; i < rows + queries; ++i)
    for (size_t d = 0; d < dims; ++d) all[i * dims + d] /= std::sqrt(1.0f + float(d) / 16.0f);
  all = normalize_rows(std::move(all), dims);
  const std::vector<float> data(all.begin(), all.begin() + std::ptrdiff_t(rows * dims));
  const std::vector<float> query(all.begin() + std::ptrdiff_t(rows * dims), all.end());
  const auto truth = brute_force(data, query, dims);

  for (const auto metric : {TieredQMetric::l2, TieredQMetric::cosine}) {
    IVFGraphConfig config;
    config.dimensions = dims;  // > pca_dims (256), triggers nav_q4 walk + TieredQ Stage-2 rerank
    config.final_stage = IVFGraphFinal::tieredq;
    config.final_code_bits = 2 * dims;
    config.final_metric = metric;
    const auto index = IVFGraphIndex::build(config, data.data(), rows);
    require(index.config().pca_dims == 256 && index.graph_k() == 24, "tieredq high-dim shape");
    const auto params = index.search_params(4.0);
    const auto fast = run(index, query, params);
    require_recall(recall(fast.ids, truth), 0.80, "tieredq high-dim recall@10");

    // Serialization v5 round-trip, storage_bytes invariance, exact answer match, and corruption rejection.
    const auto bytes = index.serialize();
    const auto loaded = IVFGraphIndex::deserialize(bytes);
    require(loaded.serialize() == bytes && loaded.storage_bytes() == index.storage_bytes(),
            "tieredq v5 round trip and storage_bytes");
    require(loaded.config().final_stage == IVFGraphFinal::tieredq &&
                loaded.config().final_code_bits == 2 * dims && loaded.config().final_metric == metric,
            "tieredq v5 config preserved");
    const auto reloaded = run(loaded, query, params);
    require(reloaded.ids == fast.ids && reloaded.scores == fast.scores, "tieredq v5 loaded answers alike");
    require(loaded.storage_bytes() == index.storage_bytes(), "tieredq storage_bytes stable after search");
    auto corrupt = bytes;
    corrupt[bytes.size() - 20] ^= 1;
    require(rejects([&] { IVFGraphIndex::deserialize(corrupt); }), "tieredq corruption rejected");
    require(rejects([&] { IVFGraphIndex::deserialize({bytes.begin(), bytes.end() - 12}); }),
            "tieredq truncation rejected");
  }

  // High-dim without graph (pure IVF + TieredQ rerank).
  IVFGraphConfig no_graph;
  no_graph.dimensions = dims;
  no_graph.final_stage = IVFGraphFinal::tieredq;
  no_graph.final_code_bits = 3 * dims;
  no_graph.final_metric = TieredQMetric::cosine;
  no_graph.graph_k = 0;
  const auto ivf_only = IVFGraphIndex::build(no_graph, data.data(), rows);
  require_recall(recall(run(ivf_only, query, ivf_only.search_params(4.0)).ids, truth), 0.88,
                 "tieredq high-dim without graph recall@10");
}

void tieredq_kernels_parity_and_validation() {
  constexpr size_t dims = 128, rows = 2000, queries = 40;
  const auto data = normalize_rows(clustered_rows(rows, dims, 41), dims);
  const auto query = normalize_rows(clustered_rows(queries, dims, 42), dims);

  // Exercise multiple TieredQ code widths and compare each available scoring backend with scalar.
  for (const uint32_t bpd : {1u, 2u, 4u, 6u}) {
    IVFGraphConfig config;
    config.dimensions = dims;
    config.final_stage = IVFGraphFinal::tieredq;
    config.final_code_bits = bpd * dims;
    config.final_metric = bpd % 2 ? TieredQMetric::cosine : TieredQMetric::l2;
    const auto index = IVFGraphIndex::build(config, data.data(), rows);
    auto params = index.search_params(2.0);
    params.kernel = TieredQKernel::scalar;
    const auto scalar = run(index, query, params);
    for (auto kernel : {TieredQKernel::automatic, TieredQKernel::avx2, TieredQKernel::avx512, TieredQKernel::neon}) {
      if (!graph_kernel_available(kernel)) continue;
      params.kernel = kernel;
      const auto fast = run(index, query, params);
      size_t same = 0;
      for (size_t i = 0; i < scalar.ids.size(); ++i) {
        same += scalar.ids[i] == fast.ids[i];
        require(std::abs(scalar.scores[i] - fast.scores[i]) <= 1e-3f * std::max(1.0f, std::abs(scalar.scores[i])),
                "tieredq kernel scores match");
      }
      require(same >= scalar.ids.size() * 99 / 100, "tieredq kernel ranks match");
    }
  }

  // Small dataset (< 512 rows) clamps codec centroids and works; invalid configs rejected.
  constexpr size_t small_rows = 40;
  const auto small_data = clustered_rows(small_rows, 64, 43);
  IVFGraphConfig small_cfg;
  small_cfg.dimensions = 64;
  small_cfg.final_stage = IVFGraphFinal::tieredq;
  const auto small_idx = IVFGraphIndex::build(small_cfg, small_data.data(), small_rows);
  require(small_idx.size() == small_rows, "tieredq small build");

  auto bad = small_cfg;
  bad.final_code_bits = 8 * bad.dimensions + 1;
  require(rejects([&] { IVFGraphIndex::build(bad, small_data.data(), small_rows); }),
          "tieredq final_code_bits > 8*D rejected");
  bad = small_cfg;
  bad.final_stage = IVFGraphFinal(99);
  require(rejects([&] { IVFGraphIndex::build(bad, small_data.data(), small_rows); }), "unknown final_stage rejected");
  bad = small_cfg;
  bad.final_metric = TieredQMetric(99);
  require(rejects([&] { IVFGraphIndex::build(bad, small_data.data(), small_rows); }), "unknown final_metric rejected");
  require(rejects([&] { IVFGraphIndex::build(small_cfg, small_data.data(), 1); }),
          "tieredq needs at least 2 rows");
}

// Searches reuse pooled engines: results must not depend on which searches ran before or run at the same time.
void pooled_engines_keep_results() {
  constexpr size_t dims = 160, count = 4000, queries = 64;
  const auto data = clustered_rows(count, dims, 51);
  const auto query = clustered_rows(queries, dims, 52);
  for (const auto stage : {IVFGraphFinal::sq8, IVFGraphFinal::fp16, IVFGraphFinal::tieredq}) {
    IVFGraphConfig config;
    config.dimensions = dims;
    config.final_stage = stage;
    const auto index = IVFGraphIndex::build(config, data.data(), count);
    const auto blob = index.serialize();
    const std::vector<double> efforts{4.0, 0.5, 2.0, 1.0};
    std::vector<decltype(run(index, query, index.search_params(1.0)))> fresh;
    for (const double effort : efforts)
      fresh.push_back(run(IVFGraphIndex::deserialize(blob), query, index.search_params(effort)));
    constexpr size_t callers = 6, rounds = 5;
    std::atomic<size_t> mismatches{0};
    std::vector<std::thread> threads;
    for (size_t caller = 0; caller < callers; ++caller)
      threads.emplace_back([&, caller] {
        for (size_t round = 0; round < rounds * efforts.size(); ++round) {
          const size_t pick = (caller + round) % efforts.size();
          const auto result = run(index, query, index.search_params(efforts[pick]));
          mismatches += result.ids != fresh[pick].ids || result.scores != fresh[pick].scores;
        }
      });
    for (auto& thread : threads) thread.join();
    require(mismatches == 0, "a reused engine changed search results");
  }
}

// Centroid terms filled on demand equal those query_weights() prepares for every centroid, in any order and grouping.
void deferred_centroids_match_query_weights() {
  using Access = tieredq_detail::TieredQAccess;
  constexpr size_t dims = 77, count = 3000, rows = 4;
  const auto data = clustered_rows(count, dims, 61);
  const auto query = clustered_rows(rows, dims, 62);
  TieredQConfig config;
  config.dimensions = dims;
  config.code_bits = 4 * dims;
  config.num_centroids = 37;
  config.max_tier_bits = 8;
  config.metric = TieredQMetric::cosine;
  const auto codec = TieredQ::train(config, data.data(), count);
  if (!Access::defers_centroids(codec)) return;
  const auto expected = codec.query_weights(query.data(), rows);
  std::vector<uint8_t> ids(config.num_centroids);
  for (size_t i = 0; i < ids.size(); ++i) ids[i] = uint8_t(i * 5 % ids.size());
  for (const size_t group : {size_t(1), size_t(3), size_t(16), size_t(20), ids.size()}) {
    std::vector<float> lifted, correction;
    std::vector<TieredQQuery> actual;
    Access::project_ranks(codec, query.data(), rows, lifted, correction, actual);
    for (size_t row = 0; row < rows; ++row) {
      for (size_t first = 0; first < ids.size(); first += group)
        Access::fill_centroids(codec, lifted.data() + row * dims, correction[row], ids.data() + first,
                               std::min(group, ids.size() - first), actual[row]);
      require(actual[row].weights == expected[row].weights, "deferred rank weights differ");
      require(actual[row].centroid_scores == expected[row].centroid_scores, "deferred centroid scores differ");
      require(actual[row].correction_weights == expected[row].correction_weights, "deferred corrections differ");
    }
  }
}

void tieredq_rejects_non_finite_queries() {
  constexpr size_t dims = 160, count = 2000, k = 5;
  const auto data = clustered_rows(count, dims, 63);
  IVFGraphConfig config;
  config.dimensions = dims;
  config.final_stage = IVFGraphFinal::tieredq;
  const auto index = IVFGraphIndex::build(config, data.data(), count);
  std::vector<float> scores(k);
  std::vector<uint32_t> ids(k);
  for (const float value : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
    std::vector<float> query(data.begin(), data.begin() + dims);
    query[dims / 2] = value;
    bool rejected = false;
    try {
      index.search(query.data(), 1, k, 1.0, scores.data(), ids.data());
    } catch (const std::exception&) {
      rejected = true;
    }
    require(rejected, "a non-finite query was accepted");
  }
}
}  // namespace

void ivf_graph_live_tests();

int main(int argc, char** argv) {
  try {
    kernel_primitives_agree();
    kernels_agree();
    if (argc == 2 && std::string(argv[1]) == "--kernels-only") {
      tieredq_kernels_parity_and_validation();
      std::cout << "ivf_graph kernels: ok\n";
      return 0;
    }
    recall_and_scores();
    low_dims_without_graph();
    high_dims_nav_walk();
    serialization_and_determinism();
    padding_and_validation();
    grouped_coarse_lists_keep_recall();
    pooled_engines_keep_results();
    deferred_centroids_match_query_weights();
    tieredq_rejects_non_finite_queries();
    tieredq_low_dim();
    tieredq_high_dim_and_serialization();
    tieredq_kernels_parity_and_validation();
    ivf_graph_live_tests();
  } catch (const std::exception& error) {
    std::cerr << "ivf_graph: " << error.what() << "\n";
    return 1;
  }
  std::cout << "ivf_graph: ok\n";
  return 0;
}
