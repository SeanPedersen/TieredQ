#include "tieredq_parallel.h"
#include "tieredq/tieredq_nested.h"
#include "tieredq_io.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <memory>
#include <numeric>
#include <tuple>
#include "tieredq_fast_fine.h"

namespace tq {
using tieredq_detail::bad;
using tieredq_detail::product;
namespace {
constexpr uint32_t padding_id=UINT32_MAX;
constexpr uint32_t nested_payload_version=4;

// Propagate file and decoder failures on the calling thread.
template<class Work>
void parallel_queries(size_t rows,Work work) {
  std::exception_ptr failure;
  std::mutex mutex;
  tieredq_detail::parallel_for_dynamic(rows, 1, [&](size_t q) {
    try {
      work(q);
    } catch (...) {
      std::lock_guard lock(mutex);
      if (!failure) failure=std::current_exception();
    }
  }, rows>1 ? 0 : 1);
  if (failure) std::rethrow_exception(failure);
}

void pad(float* scores,uint32_t* ids,size_t found,size_t width) {
  std::fill(scores+found,scores+width,-std::numeric_limits<float>::infinity());
  std::fill(ids+found,ids+width,padding_id);
}

uint8_t* tier_buffer(size_t bytes) {
  thread_local std::vector<uint8_t> buffer;
  buffer.resize(bytes+tieredq_detail::fine_read_slack);
  std::fill(buffer.begin()+bytes,buffer.end(),0);
  return buffer.data();
}
}

TieredQNestedIVFIndex::TieredQNestedIVFIndex(TieredQIVFIndex index,TieredQTierRows layout)
    : index_(std::move(index)),tier_rows_(layout) {
  if (!index_.external_fine_) bad("nested index requires external fine storage");
  if (layout!=TieredQTierRows::suffix && layout!=TieredQTierRows::prefix_and_suffix) bad("invalid tier layout");
  manifold_offsets_=index_.manifold_doc_offsets();
}

std::shared_ptr<const TieredQNestedIVFIndex::Locations> TieredQNestedIVFIndex::ensure_locations() const {
  auto map=lazy_locations_.load();
  if (!map) {
    map=std::make_shared<Locations>(index_.id_locations());
    lazy_locations_.store(map);
  }
  return map;
}

size_t TieredQNestedIVFIndex::storage_bytes() const {
  const auto map=lazy_locations_.load();
  return index_.storage_bytes()+manifold_offsets_.capacity()*sizeof(uint32_t)
      +(map ? map->capacity()*sizeof(TieredQIVFIndex::StoredLocation) : 0);
}

size_t TieredQNestedIVFIndex::tier_bytes_per_vector() const {
  return index_.external_tier_row_bytes(tier_rows_==TieredQTierRows::prefix_and_suffix);
}

void TieredQNestedIVFIndex::encode_tier(const float* rows,size_t first,size_t count,uint8_t* out) const {
  if (first>size() || count>size()-first) bad("tier range out of bounds");
  if (!count) return;
  if (!rows || !out) bad("null tier buffer");
  const auto map=manifolds()>1 ? ensure_locations() : nullptr;
  index_.encode_external_tier_by_id(rows,first,count,tier_rows_==TieredQTierRows::prefix_and_suffix,
                                    out,tier_bytes_per_vector(),map.get());
}

std::vector<uint8_t> TieredQNestedIVFIndex::reorder_tier_to_stored(const uint8_t* input,size_t count) const {
  if (count!=size() || (count && !input)) bad("expected one tier row per input vector");
  const auto cached=lazy_locations_.load();
  const auto local=cached ? Locations{} : index_.id_locations();
  const auto& map=cached ? *cached : local;
  const size_t stride=tier_bytes_per_vector();
  std::vector<uint8_t> data(product(count,stride));
  for (size_t i=0;i<count;++i)
    std::memcpy(data.data()+map[i].global_stored_doc*stride,input+i*stride,stride);
  return data;
}

void TieredQNestedIVFIndex::attach_tier(std::shared_ptr<const TieredQRowSource> tier,TieredQTierOrder order) {
  if (order!=TieredQTierOrder::stored && order!=TieredQTierOrder::input) bad("invalid tier order");
  if (!tier) bad("null tier source");
  if (tier->row_bytes()!=tier_bytes_per_vector()) bad("tier row size does not match the index");
  if (tier->rows()!=size()) bad("tier row count does not match the index");
  tier_order_=order;
  tier_=std::move(tier);
}


const uint8_t* TieredQNestedIVFIndex::read_tier(const uint32_t* ids,size_t found) const {
  auto* data=tier_buffer(product(found,tier_bytes_per_vector()));
  if (found) tier_->read(ids,found,data);
  return data;
}

void TieredQNestedIVFIndex::rank(const float* query,const TieredQIVFIndex::ExternalQueryWeights* weights,
    const TieredQIVFIndex::ExternalCandidate* pool,size_t found,const uint32_t* input_ids,
    const uint8_t* data,size_t width,float* scores,uint32_t* ids) const {
  const size_t kept=std::min(width,found);
  pad(scores,ids,kept,width);
  if (!kept) return;
  thread_local std::vector<float> refined;
  thread_local std::vector<uint32_t> order;
  refined.resize(found);
  order.resize(found);
  index_.external_rescore_query(query,weights,pool,found,data,tier_bytes_per_vector(),
                                tier_rows_==TieredQTierRows::prefix_and_suffix,refined.data());
  const size_t staged=exact_ ? std::min(std::max(width,finals_),found) : kept;
  std::iota(order.begin(),order.end(),0u);
  std::partial_sort(order.begin(),order.begin()+staged,order.end(),[&](uint32_t a,uint32_t b) {
    if (refined[a]!=refined[b]) return refined[a]>refined[b];
    if (input_ids) return input_ids[a]<input_ids[b];
    return std::tie(pool[a].list,pool[a].pos)<std::tie(pool[b].list,pool[b].pos);
  });
  thread_local std::vector<uint32_t> winners;
  winners.resize(staged);
  if (input_ids) {
    for (size_t i=0;i<staged;++i) winners[i]=input_ids[order[i]];
  } else {
    thread_local std::vector<TieredQIVFIndex::ExternalCandidate> selected;
    selected.resize(staged);
    for (size_t i=0;i<staged;++i) selected[i]=pool[order[i]];
    index_.candidate_input_ids(selected.data(),staged,winners.data());
  }
  if (exact_) {
    std::iota(order.begin(),order.begin()+staged,0u);
    rescore_exact(query,winners.data(),order.data(),staged,kept,scores,ids);
  } else {
    for (size_t i=0;i<kept;++i) {
      scores[i]=refined[order[i]];
      ids[i]=winners[i];
    }
  }
}

size_t TieredQNestedIVFIndex::rescore_exact(const float* query,const uint32_t* candidates,const uint32_t* order,
                                            size_t staged,size_t kept,float* scores,uint32_t* ids) const {
  const size_t d=index_.codec().config().dimensions;
  const TieredQMetric metric=index_.codec().config().metric;
  thread_local std::vector<uint32_t> staged_ids;
  thread_local std::vector<float> rows,exact;
  staged_ids.resize(staged); rows.resize(staged*d); exact.resize(staged);
  for (size_t i=0;i<staged;++i) staged_ids[i]=candidates[order[i]];
  exact_->decode(staged_ids.data(),staged,rows.data());
  if (metric==TieredQMetric::l2) {
    for (size_t i=0;i<staged;++i) {
      const float* row=rows.data()+i*d;
      double distance=0;
      for (size_t j=0;j<d;++j) {
        const double gap=double(query[j])-row[j];
        distance+=gap*gap;
      }
      exact[i]=float(-distance);
    }
  } else if (metric==TieredQMetric::cosine) {
    double query_square=0;
    for (size_t j=0;j<d;++j) query_square+=double(query[j])*query[j];
    for (size_t i=0;i<staged;++i) {
      const float* row=rows.data()+i*d;
      double dot=0,row_norm=0;
      for (size_t j=0;j<d;++j) {
        dot+=double(query[j])*row[j];
        row_norm+=double(row[j])*row[j];
      }
      const double norms=std::sqrt(query_square*row_norm);
      exact[i]=float(norms>0 ? dot/norms : 0);
    }
  } else {
    for (size_t i=0;i<staged;++i) {
      const float* row=rows.data()+i*d;
      double dot=0;
      for (size_t j=0;j<d;++j) dot+=double(query[j])*row[j];
      exact[i]=float(dot);
    }
  }
  thread_local std::vector<uint32_t> slots;
  slots.resize(staged);
  std::iota(slots.begin(),slots.end(),uint32_t(0));
  std::partial_sort(slots.begin(),slots.begin()+kept,slots.end(),[&](uint32_t a,uint32_t b) {
    return exact[a]!=exact[b] ? exact[a]>exact[b] : staged_ids[a]<staged_ids[b];
  });
  for (size_t i=0;i<kept;++i) { scores[i]=exact[slots[i]]; ids[i]=staged_ids[slots[i]]; }
  return kept;
}

void TieredQNestedIVFIndex::attach_exact(std::shared_ptr<const TieredQExactRows> exact,size_t finals) {
  if (!exact) { exact_.reset(); finals_=0; return; }
  if (exact->dimensions()!=index_.codec().config().dimensions) bad("exact row width does not match the index");
  if (exact->rows()!=size()) bad("exact row count does not match the index");
  if (!finals) bad("the exact stage needs at least one final candidate");
  exact_=std::move(exact); finals_=finals;
}

std::vector<TieredQHit> TieredQNestedIVFIndex::search(const float* query,size_t k,size_t nprobe,size_t candidates,
                                                      TieredQPruning pruning) const {
  if (!tier_) bad("no tier rows attached");
  if (candidates<k) bad("rescoring needs at least k candidates");
  if (!k || !size()) return {};
  const size_t width=std::min(k,size());
  std::vector<float> scores(width);
  std::vector<uint32_t> ids(width);
  search_batch(query,1,k,nprobe,candidates,scores.data(),ids.data(),pruning);
  std::vector<TieredQHit> hits;
  for (size_t i=0;i<width && ids[i]!=padding_id;++i) hits.push_back({scores[i],ids[i]});
  return hits;
}

void TieredQNestedIVFIndex::search_batch(const float* queries,size_t rows,size_t k,size_t nprobe,size_t candidates,
                                         float* scores,uint32_t* ids,TieredQPruning pruning) const {
  if (!tier_) bad("no tier rows attached");
  if (candidates<k) bad("rescoring needs at least k candidates");
  if (!rows || !k || !size()) return;
  if (!queries || !scores || !ids) bad("null search buffer");
  std::vector<std::vector<TieredQIVFIndex::ExternalCandidate>> pools;
  std::vector<TieredQIVFIndex::ExternalQueryWeights> weights;
  index_.scan_external_candidates(queries,rows,candidates,nprobe,pruning,{},pools,&weights);
  const size_t width=std::min(k,size()),d=index_.codec().config().dimensions;
  parallel_queries(rows,[&](size_t q) {
    const auto& pool=pools[q];
    thread_local std::vector<uint32_t> read_ids;
    read_ids.resize(pool.size());
    const bool input=tier_order_==TieredQTierOrder::input;
    if (input && !pool.empty()) index_.candidate_input_ids(pool.data(),pool.size(),read_ids.data());
    else for (size_t i=0;i<pool.size();++i)
      read_ids[i]=manifold_offsets_[pool[i].manifold]+pool[i].local_doc;
    const auto* data=read_tier(read_ids.data(),pool.size());
    rank(queries+q*d,&weights[q],pool.data(),pool.size(),input ? read_ids.data() : nullptr,
         data,width,scores+q*width,ids+q*width);
  });
}

void TieredQNestedIVFIndex::candidates_batch(const float* queries,size_t rows,size_t candidates,size_t nprobe,
    float* scores,uint32_t* ids,TieredQPruning pruning) const {
  const size_t width=std::min(candidates,size());
  if (!rows || !width) return;
  if (!queries || !scores || !ids) bad("null candidate buffer");
  std::vector<std::vector<TieredQIVFIndex::ExternalCandidate>> pools;
  index_.scan_external_candidates(queries,rows,candidates,nprobe,pruning,{},pools);
  for (size_t q=0;q<rows;++q) {
    const auto& pool=pools[q];
    if (!pool.empty()) index_.candidate_input_ids(pool.data(),pool.size(),ids+q*width);
    for (size_t i=0;i<pool.size();++i) scores[q*width+i]=pool[i].score;
    pad(scores+q*width,ids+q*width,pool.size(),width);
  }
}

void TieredQNestedIVFIndex::rescore_batch(const float* queries,size_t rows,const uint32_t* candidates,size_t depth,
                                          const uint8_t* tier_rows,size_t k,float* scores,uint32_t* ids) const {
  const size_t width=std::min(k,size()),stride=tier_bytes_per_vector();
  if (!rows || !width) return;
  if (!queries || !scores || !ids || (depth && (!candidates || !tier_rows))) bad("null rescore buffer");
  if (!depth) {
    pad(scores,ids,0,product(rows,width));
    return;
  }
  for (size_t i=0;i<product(rows,depth);++i)
    if (candidates[i]!=padding_id && candidates[i]>=size()) bad("row id out of range");
  product(product(rows,depth),stride);
  const auto map=ensure_locations();
  std::vector<TieredQQuery> gemm;
  if (manifolds()==1) gemm=index_.codec().query_weights_gemm(queries,rows);
  const size_t d=index_.codec().config().dimensions;
  parallel_queries(rows,[&](size_t q) {
    const auto* row=candidates+q*depth;
    const size_t found=std::find(row,row+depth,padding_id)-row;
    thread_local std::vector<TieredQIVFIndex::ExternalCandidate> pool;
    pool.resize(found);
    for (size_t i=0;i<found;++i) {
      const auto& loc=map->at(row[i]);
      pool[i]={0,loc.local_doc,0,0,loc.manifold};
    }
    const size_t bytes=product(found,stride);
    auto* data=tier_buffer(bytes);
    std::memcpy(data,tier_rows+q*depth*stride,bytes);
    TieredQIVFIndex::ExternalQueryWeights weights;
    if (!gemm.empty()) weights.by_manifold.push_back(std::move(gemm[q]));
    rank(queries+q*d,gemm.empty() ? nullptr : &weights,pool.data(),found,row,data,width,scores+q*width,ids+q*width);
  });
}

std::vector<uint8_t> TieredQNestedIVFIndex::serialize() const {
  tieredq_detail::Writer writer;
  writer.u32(nested_payload_version);
  writer.u32(uint32_t(tier_rows_));
  const auto index=index_.serialize();
  writer.u64(index.size());
  writer.data.insert(writer.data.end(),index.begin(),index.end());
  return std::move(writer.data);
}

TieredQNestedIVFIndex TieredQNestedIVFIndex::deserialize(const std::vector<uint8_t>& bytes) {
  tieredq_detail::Reader reader{bytes};
  const auto version=reader.u32();
  if (version==2) bad("unsupported nested index version 2 (legacy TieredQRefinement removed in #88)");
  if (version==3) bad("unsupported nested index version 3 (its prefix metadata lowered recall); rebuild the index and tier");
  if (version!=nested_payload_version) bad("unsupported nested index version");
  const auto layout=TieredQTierRows(reader.u32());
  const auto length=reader.u64();
  if (length>reader.remaining()) bad("truncated nested index");
  std::vector<uint8_t> data(length);
  reader.bytes(data.data(),data.size());
  auto index=TieredQIVFIndex::deserialize(data);
  if (reader.remaining()) bad("trailing nested index bytes");
  return TieredQNestedIVFIndex(std::move(index),layout);
}
} // namespace tq
