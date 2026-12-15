// Codec configuration and the seeded training sample shared by the flat and IVF adapters: every index trains on the
// same rows of its first training batch (nested builds draw theirs in the library).
#pragma once
#include <tieredq/tieredq.h>
#include <algorithm>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace tieredq_python {
// A training sample smaller than twice the cap cannot seed that many
// centroids, so the default shrinks to fit instead of failing at train time.
constexpr uint32_t maximum_auto_centroids = 256;
constexpr uint64_t training_seed = 0;
// Recall saturates at 8-16K training rows on 1M-row sets (#19.2), so larger
// batches train on this many rows.
constexpr size_t training_sample_rows = 32768;
constexpr size_t minimum_training_rows = 2;

inline uint32_t auto_centroids(size_t sample_rows) {
  return std::min(maximum_auto_centroids, static_cast<uint32_t>(sample_rows / 2));
}
inline tq::TieredQMetric parse_metric(const std::string& metric) {
  if (metric=="ip") return tq::TieredQMetric::inner_product;
  if (metric=="cosine") return tq::TieredQMetric::cosine;
  if (metric=="l2") return tq::TieredQMetric::l2;
  throw std::invalid_argument("metric must be 'ip', 'cosine' or 'l2'");
}
inline const char* metric_name(tq::TieredQMetric metric) {
  return metric==tq::TieredQMetric::l2 ? "l2" : metric==tq::TieredQMetric::cosine ? "cosine" : "ip";
}
// Rows of a seeded sample of at most training_sample_rows of count rows; all of them, in order, when fewer.
inline std::vector<uint32_t> training_sample_ids(size_t count) {
  std::vector<uint32_t> ids(count);
  std::iota(ids.begin(), ids.end(), 0);
  if (count > training_sample_rows) std::shuffle(ids.begin(), ids.end(), std::mt19937_64(training_seed));
  ids.resize(std::min(count, training_sample_rows));
  return ids;
}
// Trains config on the training sample of rows (count x dimensions), read in place.
inline tq::TieredQ train_codec(tq::TieredQConfig config, const float* rows, size_t count) {
  if (count < minimum_training_rows) throw std::runtime_error("training needs at least 2 rows");
  const auto ids = training_sample_ids(count);
  config.num_centroids = auto_centroids(ids.size());
  config.expected_rows = count;
  return tq::TieredQ::train_sampled(config, rows, count, ids.data(), ids.size(), training_seed);
}
// Trains config on the training sample of count rows read through a loader: the same model as train_codec on the
// float rows they decode to, so float, SQ8 and callable builds train identically.
inline tq::TieredQ train_codec(tq::TieredQConfig config, const tq::TieredQIVFIndex::RowLoader& rows, size_t count) {
  if (count < minimum_training_rows) throw std::runtime_error("training needs at least 2 rows");
  const auto ids = training_sample_ids(count);
  std::vector<float> sample(ids.size() * config.dimensions);
  rows(ids.data(), ids.size(), sample.data());
  config.num_centroids = auto_centroids(ids.size());
  config.expected_rows = count;
  return tq::TieredQ::train(config, sample.data(), ids.size(), training_seed);
}
}  // namespace tieredq_python
