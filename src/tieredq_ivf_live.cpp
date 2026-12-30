// Caller ids, deletion and allow lists of TieredQIVFIndex (#54): both reach the list scans as one bit per stored
// document, tested only on documents that beat a query's current top k.
#include "tieredq/tieredq.h"
#include "tieredq_io.h"
#include <algorithm>
#include <atomic>
#include <limits>
#include <stdexcept>
#include <string>

namespace tq {
using tieredq_detail::bad;
using tieredq_detail::product;
namespace {
constexpr size_t word_bits=64;
constexpr size_t widening=4;  // probed lists grow by this factor while a query lacks results
constexpr uint32_t padding_id=UINT32_MAX;
size_t words_for(size_t documents) { return (documents+word_bits-1)/word_bits; }
void set_bit(std::vector<uint64_t>& bits,size_t i) { bits[i/word_bits]|=uint64_t(1)<<(i%word_bits); }
}

// Unique per content, so a filter prepared on an index also serves its unchanged copies and no other.
uint64_t TieredQIVFIndex::next_revision() {
  static std::atomic<uint64_t> revisions{0};
  return ++revisions;
}

void TieredQIVFIndex::reset_live_rows() {
  live_.reset(size_);
  live_documents_=std::vector<uint64_t>();
  row_documents_.store(nullptr);
  revision_=next_revision();
}

std::shared_ptr<const std::vector<uint32_t>> TieredQIVFIndex::row_documents() const {
  auto documents=row_documents_.load();
  if (documents) return documents;
  auto map=std::make_shared<std::vector<uint32_t>>(size_);
  const auto offsets=manifold_doc_offsets();
  for (uint32_t list=0;list<lists();++list) {
    const uint32_t begin=(offsets.size()>1 ? offsets[list_manifold_[list]] : 0)+list_begin_[list];
    ids_.for_each(list,[&](size_t position,uint32_t row) { (*map)[row]=begin+uint32_t(position); });
  }
  row_documents_.store(map);
  return map;
}

void TieredQIVFIndex::set_live_documents() {
  if (!live_.any_dead()) return;
  live_documents_.assign(words_for(size_),~uint64_t(0));
  const auto documents=row_documents();
  for (size_t row=0;row<size_;++row)
    if (!live_.alive(row)) live_documents_[(*documents)[row]/word_bits]&=~(uint64_t(1)<<((*documents)[row]%word_bits));
}

void TieredQIVFIndex::set_ids(const uint64_t* ids,size_t count) {
  if (count!=size_ || live_.any_dead()) bad("set_ids needs one id per row of a freshly built index");
  tieredq_detail::LiveRows given;
  given.check_new(ids,count);
  given.append(ids,count);
  live_=std::move(given);
  revision_=next_revision();
}

bool TieredQIVFIndex::contains(uint64_t id) const { return live_.find(id).has_value(); }

size_t TieredQIVFIndex::remove(const uint64_t* ids,size_t count) {
  if (count && !ids) bad("null ids");
  size_t removed=0;
  for (size_t i=0;i<count;++i) {
    const auto row=live_.remove(ids[i]);
    if (!row) continue;
    if (live_documents_.empty()) live_documents_.assign(words_for(size_),~uint64_t(0));
    const uint32_t document=(*row_documents())[*row];
    live_documents_[document/word_bits]&=~(uint64_t(1)<<(document%word_bits));
    ++removed;
  }
  if (removed) revision_=next_revision();
  return removed;
}

TieredQFilter TieredQIVFIndex::make_filter(const uint64_t* ids,size_t count) const {
  if (!count) throw std::invalid_argument("TieredQ: an allow list needs at least one id");
  if (!ids) bad("null ids");
  TieredQFilter filter;
  filter.revision_=revision_;
  filter.documents_.assign(words_for(size_),0);
  const auto documents=row_documents();
  for (size_t i=0;i<count;++i) {
    const auto row=live_.find(ids[i]);
    if (!row) throw std::out_of_range("TieredQ: id "+std::to_string(ids[i])+" is not in the index");
    set_bit(filter.documents_,(*documents)[*row]);
  }
  filter.list_rows_.resize(lists());
  const auto offsets=manifold_doc_offsets();
  for (size_t list=0;list<lists();++list) {
    const size_t begin=(offsets.size()>1 ? offsets[list_manifold_[list]] : 0)+size_t(list_begin_[list]);
    filter.list_rows_[list]=uint32_t(tieredq_detail::count_bits(filter.documents_.data(),begin,list_rows_[list]));
    filter.rows_+=filter.list_rows_[list];
  }
  return filter;
}

size_t TieredQIVFIndex::result_width(size_t k,const TieredQFilter* filter) const {
  return std::min(k,filter ? filter->size() : live_.live());
}

void TieredQIVFIndex::search_batch(const float* queries,size_t rows,size_t k,size_t nprobe,float* scores,uint64_t* ids,
                                   const TieredQIVFSearch& options) const {
  if (options.filter && options.filter->revision_!=revision_)
    throw std::invalid_argument("TieredQ: the filter was prepared for other index content");
  if (options.candidates && options.candidates<k) bad("rescoring needs at least k candidates");
  const size_t width=result_width(k,options.filter);
  if (!rows || !width) return;
  if (!queries || !scores || !ids) bad("null search buffer");
  RowFilter allowed;
  if (options.filter) allowed={options.filter->documents_.data(),&options.filter->list_rows_};
  const RowFilter* filter=options.filter ? &allowed : nullptr;
  const size_t d=codec().config().dimensions;
  std::vector<uint32_t> found(product(rows,width));
  search_rows(queries,nullptr,rows,width,nprobe,scores,found.data(),options.pruning,options.routing,options.candidates,
              nullptr,nullptr,filter);
  // Queries whose lists held too few rows probe more of them, up to all, so that every slot is filled.
  for (size_t probes=std::max<size_t>(1,nprobe);probes<lists();) {
    std::vector<size_t> lacking;
    for (size_t q=0;q<rows;++q) if (found[(q+1)*width-1]==padding_id) lacking.push_back(q);
    if (lacking.empty()) break;
    probes=std::min(lists(),probes*widening);
    // The router keeps only as many lists as its probed supers hold; ranking every list reaches them all.
    auto routing=options.routing;
    if (probes==lists()) routing.mode=TieredQRouting::Mode::exact;
    std::vector<float> batch(lacking.size()*d),batch_scores(lacking.size()*width);
    std::vector<uint32_t> batch_ids(lacking.size()*width);
    for (size_t i=0;i<lacking.size();++i) std::copy_n(queries+lacking[i]*d,d,batch.data()+i*d);
    search_rows(batch.data(),nullptr,lacking.size(),width,probes,batch_scores.data(),batch_ids.data(),options.pruning,
                routing,options.candidates,nullptr,nullptr,filter);
    for (size_t i=0;i<lacking.size();++i) {
      std::copy_n(batch_scores.data()+i*width,width,scores+lacking[i]*width);
      std::copy_n(batch_ids.data()+i*width,width,found.data()+lacking[i]*width);
    }
  }
  for (size_t i=0;i<found.size();++i)
    ids[i]=found[i]==padding_id ? std::numeric_limits<uint64_t>::max() : live_.id(found[i]);
}
} // namespace tq
