// Caller ids, deletion and allow lists of TieredQIVFIndex (#54): seeded random operations against a plain id -> row
// model, whose expected hits come from the untouched index's complete ranking, so filtered results must match exactly.
#include "portable_normal.h"
#include "tieredq/tieredq.h"
#include "tieredq/tieredq_rows.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>
namespace {
using namespace tq;
constexpr uint32_t dimensions=32;
constexpr size_t rows=1500,queries=5,k=10;
void require(bool condition,const char* message) { if (!condition) throw std::runtime_error(message); }
template<class Error,class F> void rejects(F action,const char* message) {
  try { action(); } catch (const Error&) { return; }
  throw std::runtime_error(message);
}
std::vector<float> clustered(size_t count,uint32_t seed) {
  constexpr size_t centers=8;
  std::mt19937 center_random(3),random(seed); PortableNormal normal;
  std::vector<float> center(centers*dimensions),data(count*dimensions);
  for (auto& value:center) value=2*normal(center_random);
  for (size_t i=0;i<count;++i) for (uint32_t j=0;j<dimensions;++j)
    data[i*dimensions+j]=center[i%centers*dimensions+j]+normal(random)*std::exp(-3*float(j)/dimensions);
  return data;
}
struct Results { size_t width; std::vector<float> scores; std::vector<uint64_t> ids; };
struct Layout { uint32_t bits,lists,manifolds; bool external; TieredQMetric metric; };

class Lifecycle {
 public:
  explicit Lifecycle(const Layout& layout)
      : data_(clustered(rows,1)),probes_(clustered(queries,2)),index_(built(layout)),random_(layout.bits+layout.manifolds) {
    // Every row's score, best first per query: the oracle for any subset of the rows.
    ranking_=search(rows,index_.lists(),nullptr);
    require(ranking_.width==rows,"a full search misses rows");
    std::vector<uint64_t> ids(rows);
    for (size_t row=0;row<rows;++row) ids[row]=(uint64_t(row*7919%rows)<<33)+5;
    index_.set_ids(ids.data(),rows);
    for (size_t row=0;row<rows;++row) alive_[ids[row]]=uint32_t(row);
    all_=ids;
  }
  void run() {
    check();
    for (const size_t removals:{1,40,700}) {
      std::vector<uint64_t> ids;
      for (size_t i=0;i<removals;++i) ids.push_back(all_[random_()%rows]);
      const std::set<uint64_t> distinct(ids.begin(),ids.end());
      size_t expected=0;
      for (uint64_t id:distinct) expected+=alive_.erase(id);
      ids.push_back(12345);  // never an id
      require(index_.remove(ids.data(),ids.size())==expected,"remove() counted wrongly");
      check();
      reload();
      check();
    }
    while (alive_.size()>3) { require(index_.remove(alive_.begin()->first),"a live id was not removed"); alive_.erase(alive_.begin()); }
    check();
    for (const auto& [id,row]:std::map<uint64_t,uint32_t>(alive_)) index_.remove(id);
    alive_.clear();
    require(index_.live_size()==0 && index_.result_width(k)==0,"an emptied index has rows");
    require(search(k,4,nullptr).ids.empty(),"an emptied index has results");
  }

 private:
  TieredQIVFIndex built(const Layout& layout) {
    auto config=TieredQConfig::target_code_bits(dimensions,layout.bits);
    config.metric=layout.metric; config.manifolds=layout.manifolds; config.num_centroids=16; config.fine_tiers=false;
    const auto codec=TieredQ::train(config,data_.data(),rows,0);
    auto index=layout.external ? TieredQIVFIndex::with_external_tier(codec,layout.lists) : TieredQIVFIndex(codec,layout.lists);
    index.build(data_.data(),rows);
    attach(index);
    return index;
  }
  void attach(TieredQIVFIndex& index) {
    if (!index.has_external_tier()) return;
    index.attach_tier(index.build_tier([this](const uint32_t* ids,size_t count,float* out) {
      for (size_t i=0;i<count;++i) std::copy_n(data_.data()+size_t(ids[i])*dimensions,dimensions,out+i*dimensions);
    }));
  }
  void reload() { index_=TieredQIVFIndex::deserialize(index_.serialize()); attach(index_); }
  Results search(size_t wanted,size_t nprobe,const TieredQFilter* filter) const {
    Results out{index_.result_width(wanted,filter),{},{}};
    out.scores.resize(queries*out.width); out.ids.resize(queries*out.width);
    TieredQIVFSearch options; options.filter=filter; options.candidates=rows;  // rescoring every row makes ranks exact
    index_.search_batch(probes_.data(),queries,wanted,nprobe,out.scores.data(),out.ids.data(),options);
    return out;
  }
  // The best allowed rows of the oracle, for a search that reads every list.
  void compare(const Results& found,const std::map<uint64_t,uint32_t>& allowed) const {
    require(found.width==std::min(k,allowed.size()),"wrong result width");
    std::map<uint32_t,uint64_t> id_of;
    for (const auto& [id,row]:allowed) id_of[row]=id;
    for (size_t q=0;q<queries;++q) {
      size_t next=0;
      for (size_t i=0;i<rows && next<found.width;++i) {
        const auto id=id_of.find(uint32_t(ranking_.ids[q*rows+i]));
        if (id==id_of.end()) continue;
        const float score=ranking_.scores[q*rows+i],got=found.scores[q*found.width+next];
        require(std::fabs(score-got)<=1e-5f*(1+std::fabs(score)),"wrong score");
        require(allowed.count(found.ids[q*found.width+next]),"a deleted or disallowed id was returned");
        ++next;
      }
      require(next==found.width,"the oracle lacks rows");
    }
  }
  void check() const {
    require(index_.live_size()==alive_.size() && index_.size()==rows,"wrong live size");
    for (size_t i=0;i<100;++i) {
      const uint64_t id=all_[(i*37)%rows];
      require(index_.contains(id)==(alive_.count(id)!=0),"contains() disagrees with the model");
    }
    compare(search(k,index_.lists(),nullptr),alive_);
    for (const size_t stride:{2,50,400}) {
      std::map<uint64_t,uint32_t> allowed;
      std::vector<uint64_t> ids;
      size_t position=0;
      for (const auto& entry:alive_) if (position++%stride==0) { allowed.insert(entry); ids.push_back(entry.first); }
      ids.push_back(ids.front());  // duplicates count once
      const auto filter=index_.make_filter(ids.data(),ids.size());
      require(filter.size()==allowed.size(),"wrong filter size");
      compare(search(k,index_.lists(),&filter),allowed);
      // One probed list rarely holds k allowed rows; the search still fills every slot with unique allowed ids.
      const auto narrow=search(k,1,&filter);
      for (size_t q=0;q<queries;++q) {
        const std::set<uint64_t> unique(narrow.ids.begin()+q*narrow.width,narrow.ids.begin()+(q+1)*narrow.width);
        require(unique.size()==narrow.width,"a narrow search left slots empty or repeated ids");
        for (uint64_t id:unique) require(allowed.count(id),"a narrow search returned a disallowed id");
      }
    }
  }
  std::vector<float> data_,probes_;
  TieredQIVFIndex index_;
  std::mt19937 random_;
  Results ranking_;
  std::map<uint64_t,uint32_t> alive_;
  std::vector<uint64_t> all_;
};

void errors_test() {
  const auto data=clustered(rows,1);
  auto config=TieredQConfig::target_code_bits(dimensions,2*dimensions);
  config.num_centroids=16; config.fine_tiers=false;
  TieredQIVFIndex index(TieredQ::train(config,data.data(),rows,0));
  index.build(data.data(),rows);
  const auto plain=index.serialize();
  std::vector<uint64_t> ids(rows);
  for (size_t i=0;i<rows;++i) ids[i]=i;
  ids[7]=8;
  rejects<std::invalid_argument>([&] { index.set_ids(ids.data(),rows); },"repeated ids accepted");
  require(index.serialize()==plain,"a rejected set_ids() changed the index");
  const uint64_t unknown=rows,known=3;
  rejects<std::invalid_argument>([&] { index.make_filter(&known,0); },"an empty allow list was accepted");
  rejects<std::out_of_range>([&] { index.make_filter(&unknown,1); },"an unknown id was allowed");
  require(!index.remove(unknown) && index.serialize()==plain,"removing an unknown id changed the index");
  const auto filter=index.make_filter(&known,1);
  float score; uint64_t id;
  TieredQIVFSearch options; options.filter=&filter;
  index.search_batch(data.data(),1,k,1,&score,&id,options);
  require(id==known,"a one-id allow list returned another id");
  require(index.remove(known) && !index.remove(known) && !index.contains(known),"remove() is not final");
  rejects<std::invalid_argument>([&] { index.search_batch(data.data(),1,k,1,&score,&id,options); },"a stale filter was accepted");
  rejects<std::out_of_range>([&] { index.make_filter(&known,1); },"a deleted id was allowed");
  auto damaged=index.serialize();
  damaged.resize(damaged.size()/2);
  rejects<std::runtime_error>([&] { TieredQIVFIndex::deserialize(damaged); },"a truncated index was loaded");
  index.build(data.data(),rows);
  require(index.contains(known) && index.live_size()==rows,"a rebuild keeps deletions");
}
} // namespace

void tieredq_ivf_live_tests() {
  using enum TieredQMetric;
  for (const Layout& layout:{Layout{2*dimensions,0,1,false,inner_product},Layout{8*dimensions,32,1,false,l2},
                             Layout{4*dimensions,32,2,false,cosine},Layout{8*dimensions,0,2,false,l2},
                             Layout{4*dimensions,32,1,true,cosine},Layout{4*dimensions,32,2,true,inner_product}})
    Lifecycle(layout).run();
  errors_test();
  std::cout<<"PASS IVF ids, deletion and allow lists\n";
}
