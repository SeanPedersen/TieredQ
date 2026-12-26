// Single-model FastFine serving across one or more manifolds. The RAM IVF scans prefixes,
// then reads fine rows from a RAM or SSD TieredQRowSource. SQ8 rows can rerank the finalists.
#pragma once
#include "tieredq/tieredq.h"
#include "tieredq/tieredq_rows.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace tq {
enum class TieredQTierOrder { stored, input };
enum class TieredQTierRows { prefix_and_suffix, suffix };

struct TieredQNestedConfig {
  static constexpr uint32_t automatic_lists = UINT32_MAX;
  uint32_t dimensions = 0;              // required
  uint32_t prefix_bits = 0;             // 0: 1 bit per dimension
  uint32_t total_bits = 0;              // prefix included; 0: 8 bits per dimension
  uint32_t lists = automatic_lists;     // TieredQIVFIndex::automatic_lists(rows); 0: the codec's centroids
  TieredQMetric metric = TieredQMetric::inner_product;
  uint32_t max_scan_bits = 0;           // prefix scan cap; 0: TieredQIVFIndex::automatic_scan_bits
  bool fine_tiers = true;               // suffix widths up to max_tier_bits (inner product and cosine)
  uint32_t max_tier_bits = 12;
  uint32_t scale_search_stride = 1;     // prefix encoding fast build (TieredQConfig::scale_search_stride)
  TieredQTierRows tier_rows = TieredQTierRows::suffix;
  std::optional<TieredQCoarseTraining> coarse_training;  // unset: TieredQCoarseTraining::automatic(lists)
  // Unset: the router (with router_config) from TieredQRouterConfig::automatic_lists lists on; true or false forces it.
  std::optional<bool> router;
  TieredQRouterConfig router_config;
  uint32_t manifolds = 0;  // 0 selects automatically, 1 forces a single manifold
  std::string tier_path;   // optional stored-order output during build
  uint64_t seed = 0;
};

class TieredQNestedIVFIndex {
 public:
  explicit TieredQNestedIVFIndex(TieredQIVFIndex index, TieredQTierRows tier_rows = TieredQTierRows::suffix);
  static TieredQNestedIVFIndex build(const TieredQNestedConfig& config, const TieredQIVFIndex::RowLoader& rows,
                                     size_t count, const float* sample = nullptr, size_t sample_rows = 0);
  static constexpr size_t default_candidates = 40;
  static size_t candidates_for(size_t k) { return std::max(default_candidates, 2 * k); }
  const TieredQIVFIndex& index() const { return index_; }
  uint32_t prefix_bits() const { return index_.external_prefix_bits(); }
  uint32_t total_bits() const { return index_.codec().config().code_bits; }
  uint32_t max_refinement_bits() const { return index_.max_model_tier_bits(); }
  size_t manifolds() const { return index_.codec().manifolds(); }
  TieredQTierOrder tier_order() const { return tier_order_; }
  TieredQTierRows tier_rows() const { return tier_rows_; }
  size_t size() const { return index_.size(); }
  size_t storage_bytes() const;
  size_t tier_bytes_per_vector() const;
  // Tier rows of the input rows with ids [first, first + count) (rows: count x dimensions, as given to build), in id
  // order, for a row source.
  void encode_tier(const float* rows, size_t first, size_t count, uint8_t* out) const;
  // Both writers consume input IDs and emit stored IVF document order.
  void write_tier(const std::string& path, const TieredQIVFIndex::RowLoader& rows) const;
  std::shared_ptr<const TieredQMemoryRows> build_tier(const TieredQIVFIndex::RowLoader& rows) const;
  std::vector<uint8_t> reorder_tier_to_stored(const uint8_t* input_order_rows, size_t count) const;
  void attach_tier(std::shared_ptr<const TieredQRowSource> tier, TieredQTierOrder order = TieredQTierOrder::stored);
  bool has_tier() const { return tier_ != nullptr; }
  // Optional final stage: the tier's best max(k, finals) candidates are rescored with their exact rows (one per
  // indexed vector, in id order), so the ranking matches the exact vectors' while only a few rows per query are read,
  // e.g. an SQ8 store left on SSD. Null detaches it.
  void attach_exact(std::shared_ptr<const TieredQExactRows> exact, size_t finals);
  bool has_exact() const { return exact_ != nullptr; }
  size_t finals() const { return finals_; }
  // The IVF's top `candidates` (k' >= k) by prefix score, rescored by prefix plus suffix (then exactly, with
  // attach_exact); scores are the metric's (as TieredQIVFIndex::search returns them).
  std::vector<TieredQHit> search(const float* query, size_t k, size_t nprobe, size_t candidates,
                                 TieredQPruning pruning = {}) const;
  std::vector<TieredQHit> search(const float* query, size_t k, size_t nprobe) const {
    return search(query, k, nprobe, candidates_for(k));
  }
  // Results are rows x min(k, size()) in row-major order; slots past the probed rows hold id UINT32_MAX and
  // score -inf. The scan and fine stage share query weights across manifolds.
  void search_batch(const float* queries, size_t rows, size_t k, size_t nprobe, size_t candidates, float* scores,
                    uint32_t* ids, TieredQPruning pruning = {}) const;
  void search_batch(const float* queries, size_t rows, size_t k, size_t nprobe, float* scores, uint32_t* ids) const {
    search_batch(queries, rows, k, nprobe, candidates_for(k), scores, ids);
  }
  void candidates_batch(const float* queries, size_t rows, size_t candidates, size_t nprobe, float* scores,
                        uint32_t* ids, TieredQPruning pruning = {}) const;
  // Candidate IDs are in input order with UINT32_MAX padding. Supply one tier row per slot.
  void rescore_batch(const float* queries, size_t rows, const uint32_t* candidates, size_t depth,
                     const uint8_t* tier_rows, size_t k, float* scores, uint32_t* ids) const;
  std::vector<uint8_t> serialize() const;
  static TieredQNestedIVFIndex deserialize(const std::vector<uint8_t>& bytes);

 private:
  // The attached tier's rows of the candidates, in a per-thread buffer valid until the next call.
  const uint8_t* read_tier(const uint32_t* candidates, size_t found) const;
  using Locations = std::vector<TieredQIVFIndex::StoredLocation>;
  std::shared_ptr<const Locations> ensure_locations() const;
  void rank(const float* query, const TieredQIVFIndex::ExternalQueryWeights* weights,
            const TieredQIVFIndex::ExternalCandidate* pool, size_t found, const uint32_t* input_ids,
            const uint8_t* data, size_t width, float* scores, uint32_t* ids) const;
  size_t rescore_exact(const float* query, const uint32_t* candidates, const uint32_t* order, size_t staged, size_t kept,
                       float* scores, uint32_t* ids) const;
  TieredQIVFIndex index_;
  TieredQTierRows tier_rows_;
  TieredQTierOrder tier_order_ = TieredQTierOrder::stored;
  std::vector<uint32_t> manifold_offsets_;
  mutable tieredq_detail::AtomicSharedPtr<Locations> lazy_locations_;
  std::shared_ptr<const TieredQRowSource> tier_;
  std::shared_ptr<const TieredQExactRows> exact_;
  size_t finals_ = 0;
};
} // namespace tq
