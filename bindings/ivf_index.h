// TieredQIVFIndex behind the Python class: options until the first training, then the index and any attached tier. A
// shared mutex lets searches run concurrently with each other and exclude builds and attachments.
#pragma once
#include "arrays.h"
#include "live_rows.h"
#include "lists.h"
#include "rows.h"
#include "training.h"
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <stdexcept>
#include <string>

namespace tieredq_python {
using Pruning = std::optional<tq::TieredQPruning>;

// How codes are split and where their refine rows live (prefix_bits 0: automatic).
// path: file the index writes them to; empty for refine rows the caller stores.
struct TierChoice {
  bool external = false;
  uint32_t prefix_bits = 0;
  tq::TieredQTierRows rows = tq::TieredQTierRows::suffix;
  uint32_t max_tier_bits = tq::TieredQConfig{}.max_tier_bits;
  uint32_t max_scan_bits = 0;
  std::string path = {};
};

// path with the next number that names no file: refine.rows, refine.1.rows, refine.2.rows.
inline std::string next_free_path(const std::filesystem::path& path) {
  std::filesystem::path stem = path.stem();
  size_t number = 0;
  const std::string suffix = stem.extension().string();
  constexpr size_t longest_number = 9;
  if (suffix.size() > 1 && suffix.size() <= longest_number + 1 &&
      suffix.find_first_not_of("0123456789", 1) == std::string::npos) {
    number = std::stoul(suffix.substr(1));
    stem = stem.stem();
  }
  std::filesystem::path next;
  do next = path.parent_path() / (stem.string() + "." + std::to_string(++number) + path.extension().string());
  while (std::filesystem::exists(next));
  return next.string();
}

class PythonIVFIndex {
 public:
  // lists unset: TieredQIVFIndex::automatic_lists() of the first build's rows.
  PythonIVFIndex(uint32_t dimensions, uint32_t code_bits, std::optional<uint32_t> lists, const std::string& metric,
                 bool fine_tiers, uint32_t max_scan_bits,
                 std::optional<tq::TieredQCoarseTraining> training, RouterChoice router, uint64_t seed,
                 uint32_t scale_search_stride, uint32_t manifolds, TierChoice tier)
      : config_(tq::TieredQConfig::target_code_bits(dimensions, code_bits)), lists_(lists), router_(router),
        tier_(tier), seed_(seed) {
    config_.metric = parse_metric(metric);
    config_.fine_tiers = fine_tiers;
    config_.max_tier_bits = tier.max_tier_bits;
    // A split code trains without the scan cap: only its prefix is scanned, and an external tier caps that itself.
    if (!tier.external) config_.max_scan_bits = max_scan_bits;
    if (!tier.external && !tier.prefix_bits) config_.max_scan_bits = tq::TieredQIVFIndex::automatic_scan_bits(config_);
    tier_.max_scan_bits = max_scan_bits;
    config_.scale_search_stride = scale_search_stride;
    config_.manifolds = manifolds;
    config_.validate();
    if (training) set_coarse_training(*training);
    if (router_.use.value_or(false) && lists_ == 0u) throw std::invalid_argument("a router needs lists > 0");
  }
  size_t size() const {
    std::shared_lock lock(mutex_);
    return index_ ? index_->live_size() : 0;
  }
  // Rows of the last build, deleted ones included, which an external tier holds.
  size_t built() const {
    std::shared_lock lock(mutex_);
    return index_ ? index_->built_rows() : 0;
  }
  // Rows including deleted ones, which tier rows and row numbers cover.
  size_t stored() const {
    std::shared_lock lock(mutex_);
    return index_ ? index_->size() : 0;
  }
  bool external() const { return tier_.external; }
  uint32_t dimensions() const { return config_.dimensions; }
  uint32_t code_bits() const {
    std::shared_lock lock(mutex_);
    return index_ ? index_->codec().config().code_bits : config_.code_bits;
  }
  const char* metric() const { return metric_name(config_.metric); }
  size_t manifolds() const {
    std::shared_lock lock(mutex_);
    return index_ ? index_->codec().manifolds() : size_t(config_.manifolds);
  }
  // The requested count until training (0: one list per codec centroid; unset: automatic); then the index's lists.
  std::optional<size_t> lists() const {
    std::shared_lock lock(mutex_);
    if (index_) return index_->lists();
    return lists_ ? std::optional<size_t>(*lists_) : std::nullopt;
  }
  size_t storage_bytes() const {
    std::shared_lock lock(mutex_);
    return index_ ? index_->storage_bytes() : 0;
  }
  void train_lists(Matrix sample) {
    require_width(sample.shape(1), config_.dimensions);
    require_lists("train_lists");
    std::unique_lock lock(mutex_);
    ensure_codec(float_rows(sample, config_.dimensions));
    index_->train_lists(sample.data(), sample.shape(0));
  }
  // Fixes the lists to given centroids (lists x dimensions); applied when the codec is trained, if it is not yet.
  void set_lists(Matrix centroids) {
    if (require_lists("set_lists") == 0) throw std::invalid_argument("set_lists needs lists > 0");
    require_width(centroids.shape(1), config_.dimensions);
    if (centroids.shape(0) != *lists_) throw std::invalid_argument("set_lists needs one centroid per list");
    std::unique_lock lock(mutex_);
    given_lists_.assign(centroids.data(), centroids.data() + centroids.shape(0) * centroids.shape(1));
    if (index_) index_->set_lists(given_lists_.data());
  }
  // ids (optional) name the rows; checked before the content is replaced.
  void build(const RowInput& rows, const std::optional<IdVector>& ids) {
    if (ids && ids->shape(0) != rows.count) throw std::invalid_argument("ids need one value per row");
    if (ids) tq::tieredq_detail::LiveRows{}.check_new(ids->data(), rows.count);
    std::unique_lock lock(mutex_);
    ensure_codec(rows);
    index_->build(rows.loader, rows.count, new_refine_file());
    refine_file_written_ = true;
    if (ids) index_->set_ids(ids->data(), rows.count);
  }
  // The first rows train and build the index, as build() does. ids are checked before anything changes.
  void add(const Matrix& rows, const std::optional<IdVector>& ids) {
    require_width(rows.shape(1), config_.dimensions);
    if (ids && ids->shape(0) != rows.shape(0)) throw std::invalid_argument("ids need one value per row");
    if (!rows.shape(0)) return;
    std::unique_lock lock(mutex_);
    if (ids && !index_) tq::tieredq_detail::LiveRows{}.check_new(ids->data(), rows.shape(0));
    ensure_codec(float_rows(rows, config_.dimensions));
    const bool builds = !index_->size();
    index_->add(rows.data(), rows.shape(0), ids ? ids->data() : nullptr, builds ? new_refine_file() : std::string());
    refine_file_written_ |= builds;
  }
  IdResult search(FloatArray queries, size_t k, size_t nprobe, tq::TieredQIVFSearch options,
                  const AllowList& allowed) const {
    const auto shape = query_rows(queries, config_.dimensions);
    std::shared_lock lock(mutex_);
    const auto& index = trained();
    std::optional<tq::TieredQFilter> filter;
    options.filter = allowed.filter(index, filter);
    auto result = empty_result<uint64_t>(shape, index.result_width(k, options.filter));
    index.search_batch(queries.data(), shape.rows, k, nprobe, result.scores.data(), result.ids.data(), options);
    return result;
  }
  // Applies to the next list training and build; kept for the index trained later.
  void set_coarse_training(tq::TieredQCoarseTraining training) {
    if (require_lists("set_coarse_training") == 0) throw std::invalid_argument("set_coarse_training needs lists > 0");
    training.validate();
    std::unique_lock lock(mutex_);
    training_ = training;
    if (index_) index_->set_coarse_training(training);
  }
  void build_router(tq::TieredQRouterConfig config) {
    std::unique_lock lock(mutex_);
    if (!index_) throw std::runtime_error("build() the index before build_router()");
    index_->build_router(config);
  }
  void remove_router() {
    std::unique_lock lock(mutex_);
    router_ = {false, {}};
    if (index_) index_->remove_router();
  }
  void set_query_decoder(Matrix basis, Matrix centroids, Matrix corr_dirs, FloatArray scale, FloatArray offset) {
    std::unique_lock lock(mutex_);
    trained().codec().set_query_decoder(make_query_decoder(basis, centroids, corr_dirs, scale, offset));
  }
  void clear_query_decoder() {
    std::unique_lock lock(mutex_);
    trained().codec().clear_query_decoder();
  }
  // The training the next list training uses: the one set, else the library's automatic choice for the lists.
  tq::TieredQCoarseTraining coarse_training() const {
    std::shared_lock lock(mutex_);
    if (index_) return index_->coarse_training();
    if (require_lists("coarse_training") == 0) throw std::invalid_argument("coarse training needs lists > 0");
    return training_.value_or(tq::TieredQCoarseTraining::automatic(*lists_));
  }
  tq::TieredQBuildStats build_stats() const {
    std::shared_lock lock(mutex_);
    return index_ ? index_->build_stats() : tq::TieredQBuildStats{};
  }
  std::vector<uint32_t> probe_lists(FloatArray query, size_t nprobe, tq::TieredQRouting routing) const {
    const auto shape = query_rows(query, config_.dimensions);
    if (shape.rows != 1) throw std::invalid_argument("probe_lists takes one query");
    std::shared_lock lock(mutex_);
    return trained().probe_lists(query.data(), nprobe, routing);
  }
  bool has_router() const {
    std::shared_lock lock(mutex_);
    return index_ && index_->has_router();
  }
  std::vector<uint32_t> list_assignment() const {
    std::shared_lock lock(mutex_);
    return trained().list_assignment();
  }
  void save(const std::filesystem::path& path) const {
    std::shared_lock lock(mutex_);
    trained().save(path.string());
  }
  std::vector<uint8_t> serialize() const {
    std::shared_lock lock(mutex_);
    return trained().serialize();
  }
  static std::unique_ptr<PythonIVFIndex> deserialize(const std::vector<uint8_t>& bytes) {
    return std::unique_ptr<PythonIVFIndex>(new PythonIVFIndex(tq::TieredQIVFIndex::deserialize(bytes)));
  }
  // The trained index under a shared lock, or under the lock that attaching and detaching rows take.
  template<class Read> auto read(Read action) const {
    std::shared_lock lock(mutex_);
    return action(trained());
  }
  template<class Change> void change(Change action) {
    std::unique_lock lock(mutex_);
    trained();
    action(*index_);
  }
  // Without a path, an attached file is replaced by a new one next to it, and refine rows in RAM stay there.
  void compact(const std::optional<std::filesystem::path>& refine_path) {
    change([&](tq::TieredQIVFIndex& index) {
      if (refine_path) return index.compact(refine_path->string());
      index.compact(index.tier_path().empty() ? std::string() : next_free_path(index.tier_path()));
    });
  }
  static std::unique_ptr<PythonIVFIndex> load(const std::filesystem::path& path,
                                              const std::optional<std::filesystem::path>& refine_path) {
    return std::unique_ptr<PythonIVFIndex>(new PythonIVFIndex(
        tq::TieredQIVFIndex::load(path.string(), refine_path ? refine_path->string() : std::string())));
  }

 private:
  explicit PythonIVFIndex(tq::TieredQIVFIndex index)
      : config_(index.codec().config()), lists_(uint32_t(index.lists())) {
    tier_.external = index.has_external_tier();
    tier_.path = index.tier_path();
    refine_file_written_ = true;
    index_.emplace(std::move(index));
  }
  // Where the next build writes the refine rows. Only the first one uses the given path: a saved index may still need the
  // file of an earlier build.
  std::string new_refine_file() const {
    if (tier_.path.empty() || !refine_file_written_) return tier_.path;
    return next_free_path(index_ && !index_->tier_path().empty() ? index_->tier_path() : tier_.path);
  }
  // The requested lists, which list-specific calls before the first build need to be explicit.
  uint32_t require_lists(const char* call) const {
    if (!lists_) throw std::invalid_argument(std::string(call) + " before build() needs an explicit lists=");
    return *lists_;
  }
  // The first training fixes automatic lists from its row count (build()'s rows, or train_lists()'s sample when the
  // lists are explicit).
  void ensure_codec(const RowInput& rows) {
    if (!index_) emplace(train_codec(config_, rows.loader, rows.count), rows.count);
  }
  void emplace(tq::TieredQ codec, size_t rows) {
    if (!lists_) lists_ = tq::TieredQIVFIndex::automatic_lists(rows);
    if (router_.use.value_or(false) && *lists_ == 0) throw std::invalid_argument("a router needs lists > 0");
    if (tier_.external)
      index_.emplace(tq::TieredQIVFIndex::with_external_tier(std::move(codec), *lists_, seed_, tier_.prefix_bits,
                                                             tier_.rows, tier_.max_scan_bits));
    else index_.emplace(std::move(codec), *lists_, seed_, tier_.prefix_bits);
    if (training_) index_->set_coarse_training(*training_);
    if (!given_lists_.empty()) index_->set_lists(given_lists_.data());
    if (router_.use) {
      if (*router_.use) index_->build_router(router_.config);
      else index_->remove_router();
    }
  }
  const tq::TieredQIVFIndex& trained() const {
    if (!index_) throw std::runtime_error("build() the index before using it");
    return *index_;
  }

  tq::TieredQConfig config_;
  std::optional<uint32_t> lists_;
  std::optional<tq::TieredQCoarseTraining> training_;
  RouterChoice router_;
  TierChoice tier_;
  bool refine_file_written_ = false;
  std::vector<float> given_lists_;
  std::optional<tq::TieredQIVFIndex> index_;
  uint64_t seed_ = training_seed;  // list sample and training
  mutable std::shared_mutex mutex_;
};

// Adds the external-tier methods to the class (ivf_tier.cpp).
void bind_ivf_tier(nb::class_<PythonIVFIndex>& index);
// Adds ids, deletion and allow lists (ivf_live.cpp).
void bind_ivf_live(nb::module_& module, nb::class_<PythonIVFIndex>& index);
tq::TieredQTierRows parse_tier_rows(const std::string& layout);
}  // namespace tieredq_python
