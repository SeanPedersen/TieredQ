#include "tieredq/tieredq_nested.h"
#include "tieredq_heap.h"
#include "tieredq_io.h"
#include "training_rng.h"
#include <algorithm>
#include <numeric>

namespace tq {
using tieredq_detail::bad;
using tieredq_detail::product;
namespace {
constexpr size_t training_sample_rows=32768;
constexpr uint64_t training_sample_salt=0xbf58476d1ce4e5b9ULL;
constexpr uint32_t maximum_centroids=256;
constexpr uint32_t default_prefix_bits_per_dimension=1,default_total_bits_per_dimension=8;
// The training rows: all of them up to the cap, else a seeded sample, in id order.
std::vector<float> training_rows(const TieredQIVFIndex::RowLoader& rows,size_t count,size_t width,uint64_t seed) {
  std::vector<uint32_t> ids(std::min(count,training_sample_rows));
  if (count>ids.size()) {
    tieredq_detail::TrainingRng rng(seed^training_sample_salt);  // independent of the codec's own seeded k-means
    const auto picked=rng.choice(count,ids.size());
    std::copy(picked.begin(),picked.end(),ids.begin());
    std::sort(ids.begin(),ids.end());
  } else std::iota(ids.begin(),ids.end(),0u);
  std::vector<float> out(product(ids.size(),width));
  rows(ids.data(),ids.size(),out.data());
  return out;
}

TieredQConfig model_config(const TieredQNestedConfig& config,uint32_t total_bits,size_t sampled) {
  auto model=TieredQConfig::target_code_bits(config.dimensions,total_bits);
  model.metric=config.metric;
  model.fine_tiers=config.fine_tiers;
  model.max_tier_bits=config.max_tier_bits;
  model.manifolds=config.manifolds;
  model.num_centroids=std::min(maximum_centroids,uint32_t(sampled/2));
  model.max_scan_bits=0;
  model.scale_search_stride=config.scale_search_stride;
  model.validate();
  return model;
}

// The lists' training and router as the config asks; unset settings keep the IVF's automatic ones.
void configure_lists(TieredQIVFIndex& index,const TieredQNestedConfig& config) {
  if (config.coarse_training) index.set_coarse_training(*config.coarse_training);
  const bool automatic=index.lists()>=TieredQRouterConfig::automatic_lists;
  if (config.router.value_or(automatic)) index.build_router(config.router_config);
  else index.remove_router();
}
} // namespace

TieredQNestedIVFIndex TieredQNestedIVFIndex::build(const TieredQNestedConfig& config,
                                                   const TieredQIVFIndex::RowLoader& rows,size_t count,
                                                   const float* sample,size_t sample_rows) {
  const size_t d=config.dimensions;
  if (!d) bad("nested build needs the dimensions");
  if (sample && sample_rows<2) bad("training needs at least 2 rows");
  if (!sample && count<2) bad("training needs at least 2 rows");
  if (config.max_scan_bits>8) bad("max_scan_bits must be at most 8");
  if (config.fine_tiers ? (config.max_tier_bits<8 || config.max_tier_bits>12)
                        : (!config.max_tier_bits || config.max_tier_bits>12))
    bad("max tier bits must be in [8, 12]");
  if (config.tier_rows!=TieredQTierRows::suffix && config.tier_rows!=TieredQTierRows::prefix_and_suffix)
    bad("invalid tier layout");
  const TieredQIVFIndex::RowLoader sample_loader=[sample,d](const uint32_t* ids,size_t n,float* out) {
    for (size_t i=0;i<n;++i) std::copy_n(sample+size_t(ids[i])*d,d,out+i*d);
  };
  const auto training=sample ? training_rows(sample_loader,sample_rows,d,config.seed) : training_rows(rows,count,d,config.seed);
  const size_t sampled=training.size()/d;
  if (d>UINT32_MAX/default_total_bits_per_dimension && !config.total_bits) bad("total_bits overflow");
  const uint32_t prefix_bits=config.prefix_bits ? config.prefix_bits : default_prefix_bits_per_dimension*uint32_t(d);
  const uint32_t total_bits=config.total_bits ? config.total_bits : default_total_bits_per_dimension*uint32_t(d);
  if (prefix_bits>=total_bits) bad("prefix_bits must be less than total_bits");
  auto codec=TieredQ::train(model_config(config,total_bits,sampled),training.data(),sampled,config.seed);
  const uint32_t lists=config.lists==TieredQNestedConfig::automatic_lists ? TieredQIVFIndex::automatic_lists(count) : config.lists;
  auto index=TieredQIVFIndex::make_external_fine(std::move(codec),lists,config.seed,prefix_bits,config.max_scan_bits);
  configure_lists(index,config);
  if (sample) index.train_lists(sample,sample_rows);
  if (config.tier_path.empty()) index.build(rows,count);
  else index.build_with_tier(rows,count,config.tier_path,config.tier_rows==TieredQTierRows::prefix_and_suffix);
  return TieredQNestedIVFIndex(std::move(index),config.tier_rows);
}

void TieredQNestedIVFIndex::write_tier(const std::string& path,const TieredQIVFIndex::RowLoader& rows) const {
  if (!rows) bad("null row loader");
  index_.write_external_tier(path,rows,tier_rows_==TieredQTierRows::prefix_and_suffix);
  tieredq_detail::release_freed_heap();
}

std::shared_ptr<const TieredQMemoryRows> TieredQNestedIVFIndex::build_tier(const TieredQIVFIndex::RowLoader& rows) const {
  if (!rows) bad("null row loader");
  const size_t stride=tier_bytes_per_vector(),d=index_.codec().config().dimensions;
  std::vector<uint8_t> data(product(size(),stride));
  const size_t chunk=std::min<size_t>(size(),16384);
  std::vector<uint32_t> ids(chunk);
  std::vector<float> batch(product(chunk,d));
  for (size_t first=0;first<size();first+=chunk) {
    const size_t n=std::min(chunk,size()-first);
    std::iota(ids.begin(),ids.begin()+n,uint32_t(first));
    rows(ids.data(),n,batch.data());
    encode_tier(batch.data(),first,n,data.data()+first*stride);
  }
  return std::make_shared<TieredQMemoryRows>(reorder_tier_to_stored(data.data(),size()),stride);
}
} // namespace tq
