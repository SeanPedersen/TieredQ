// Ids, deletion, allow lists, compaction and saving of the flat TieredQIndex (#54): seeded random operations against a
// plain id -> vector model, whose expected scores come from an index that never lost a row.
#include "portable_normal.h"
#include "tieredq/tieredq.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>
namespace {
using namespace tq;
constexpr size_t rows=1300,queries=9,k=10;
void require(bool condition,const char* message) { if (!condition) throw std::runtime_error(message); }
template<class Error,class F> void rejects(F action,const char* message) {
  try { action(); } catch (const Error&) { return; }
  throw std::runtime_error(message);
}
std::vector<float> clustered(size_t count,size_t dimensions,uint32_t seed) {
  constexpr size_t centers=8;
  std::mt19937 center_random(3),random(seed); PortableNormal normal;
  std::vector<float> center(centers*dimensions),data(count*dimensions);
  for (auto& value:center) value=2*normal(center_random);
  for (size_t i=0;i<count;++i) for (size_t j=0;j<dimensions;++j)
    data[i*dimensions+j]=center[i%centers*dimensions+j]+normal(random)*std::exp(-3*float(j)/float(dimensions));
  return data;
}
// tolerance: relative score error; 8-bit metadata steps follow the rows stored when they were written. ranked: k
// results are exact, which codes that rescore a limited number of candidates do not promise.
struct Layout {
  uint32_t dimensions,bits,manifolds; TieredQIndexMode mode; TieredQMetric metric;
  bool cached=false; float tolerance=1e-5f; bool ranked=true;
};
struct Results { size_t width; std::vector<float> scores; std::vector<uint64_t> ids; };

class Lifecycle {
 public:
  explicit Lifecycle(const Layout& layout)
      : layout_(layout),data_(clustered(rows,layout.dimensions,1)),probes_(clustered(queries,layout.dimensions,2)),
        index_(empty_index()),random_(layout.bits) {
    auto reference=index_;
    reference.add(data_.data(),rows);
    if (layout.cached) reference.build_fast_scan();
    const auto ranking=search(reference,rows,nullptr);
    require(ranking.width==rows,"a full search misses rows");
    score_.assign(queries,std::vector<float>(rows));
    for (size_t i=0;i<queries*rows;++i) score_[i/rows][ranking.ids[i]]=ranking.scores[i];
  }
  void run() {
    require(search(index_,k,nullptr).width==0,"an empty index has results");
    size_t next=0;
    for (const size_t batch:{600,1,1,298,400}) {
      const auto shared=index_;
      const size_t before=alive_.size();
      add(next,batch);
      next+=batch;
      require(shared.live_size()==before,"adding changed a copy of the index");
      check();
      remove(batch/2+1);
      check();
      if (batch==298) compact();
      reload();
      check();
    }
    require(next==rows,"not every row was added");
    const uint64_t last=*std::max_element(known_.begin(),known_.end());
    if (index_.remove(last)) alive_.erase(last);
    compact();
    add_without_ids(last+1);
    require(index_.contains(last+1) && index_.contains(last+2) && !index_.contains(last),"wrong automatic ids");
    check();
    while (alive_.size()>3) { require(index_.remove(alive_.begin()->first),"a live id was not removed"); alive_.erase(alive_.begin()); }
    check();
    while (!alive_.empty()) { index_.remove(alive_.begin()->first); alive_.erase(alive_.begin()); }
    require(search(index_,k,nullptr).width==0,"an emptied index has results");
    index_.compact();
    require(index_.size()==0,"compact() kept deleted rows");
    reload();
    add_without_ids(last+3);
    check();
  }

 private:
  TieredQIndex empty_index() const {
    auto config=TieredQConfig::target_code_bits(layout_.dimensions,layout_.bits);
    config.metric=layout_.metric; config.manifolds=layout_.manifolds; config.num_centroids=16;
    config.max_tier_bits=8; config.target_mode=layout_.mode;
    return TieredQIndex(TieredQ::train(config,data_.data(),rows,0),layout_.mode);
  }
  void add(size_t first,size_t count) {
    std::vector<uint64_t> ids;
    for (size_t row=first;row<first+count;++row) {
      uint64_t id=(uint64_t(row*7919%rows)<<33)+5;
      if (row%2) for (uint64_t old:known_)
        if (!alive_.count(old) && std::find(ids.begin(),ids.end(),old)==ids.end()) { id=old; break; }
      ids.push_back(id);
    }
    const float* vectors=data_.data()+first*layout_.dimensions;
    if (!alive_.empty()) {
      auto taken=ids;
      taken.back()=alive_.begin()->first;
      const size_t before=index_.size();
      rejects<std::invalid_argument>([&] { index_.add(vectors,count,taken.data()); },"a live id was added again");
      require(index_.size()==before,"a rejected add() changed the index");
    }
    index_.add(vectors,count,ids.data());
    if (layout_.cached) index_.build_fast_scan();
    for (size_t i=0;i<count;++i) { alive_[ids[i]]=uint32_t(first+i); known_.push_back(ids[i]); }
  }
  // The first two vectors, which the index should give the ids first_id and the one after it.
  void add_without_ids(uint64_t first_id) {
    index_.add(data_.data(),2);
    if (layout_.cached) index_.build_fast_scan();  // add() drops the cache, whose scores the model holds
    alive_[first_id]=0; alive_[first_id+1]=1;
  }
  void remove(size_t count) {
    std::vector<uint64_t> ids;
    for (size_t i=0;i<count;++i) ids.push_back(known_[random_()%known_.size()]);
    size_t expected=0;
    for (uint64_t id:std::set<uint64_t>(ids.begin(),ids.end())) expected+=alive_.erase(id);
    ids.push_back(12345);  // never an id
    require(index_.remove(ids.data(),ids.size())==expected,"remove() counted wrongly");
  }
  void compact() {
    const auto before=search(index_,k,nullptr);
    const size_t dropped=index_.size()-alive_.size(),bytes=index_.storage_bytes();
    index_.compact();
    require(index_.size()==alive_.size(),"compact() kept deleted rows");
    require(dropped<300 || index_.storage_bytes()<bytes,"compact() did not shrink the index");
    const auto after=search(index_,k,nullptr);
    if (layout_.ranked) require(before.scores==after.scores && before.ids==after.ids,"compact() changed results");
  }
  void reload() {
    const std::string path="tieredq_index_live_test.tq";
    const auto before=search(index_,k,nullptr);
    index_.save(path);
    index_=TieredQIndex::load(path);
    std::remove(path.c_str());
    if (layout_.cached) index_.build_fast_scan();
    const auto after=search(index_,k,nullptr);
    require(before.scores==after.scores && before.ids==after.ids,"saving and loading changed results");
  }
  Results search(const TieredQIndex& index,size_t wanted,const TieredQFilter* filter) const {
    Results out{index.result_width(wanted,filter),{},{}};
    out.scores.resize(queries*out.width); out.ids.resize(queries*out.width);
    const TieredQSearch options{filter,layout_.cached};
    index.search_batch(probes_.data(),queries,wanted,out.scores.data(),out.ids.data(),options);
    // One query takes other code paths than a batch.
    std::vector<float> scores(out.width); std::vector<uint64_t> ids(out.width);
    index.search_batch(probes_.data(),1,wanted,scores.data(),ids.data(),options);
    if (layout_.ranked) for (size_t i=0;i<out.width;++i)
      require(close(out.scores[i],scores[i]),"a single search scores differently");
    return out;
  }
  bool close(float expected,float score) const { return std::fabs(expected-score)<=layout_.tolerance*(1+std::fabs(expected)); }
  void compare(const Results& found,const std::map<uint64_t,uint32_t>& allowed) const {
    require(found.width==std::min(k,allowed.size()),"wrong result width");
    for (size_t q=0;q<queries;++q) {
      std::vector<float> best;
      for (const auto& entry:allowed) best.push_back(score_[q][entry.second]);
      std::sort(best.rbegin(),best.rend());
      std::set<uint64_t> unique;
      for (size_t i=0;i<found.width;++i) {
        const float score=found.scores[q*found.width+i];
        const auto hit=allowed.find(found.ids[q*found.width+i]);
        require(hit!=allowed.end() && unique.insert(hit->first).second,"a deleted, disallowed or repeated id was returned");
        require(close(score_[q][hit->second],score),"an id has another row's score");
        if (layout_.ranked) require(close(best[i],score),"a better row was missed");
      }
    }
  }
  void check() const {
    require(index_.live_size()==alive_.size(),"wrong live size");
    for (size_t i=0;i<100 && i<known_.size();++i)
      require(index_.contains(known_[i])==(alive_.count(known_[i])!=0),"contains() disagrees with the model");
    compare(search(index_,k,nullptr),alive_);
    for (const size_t stride:{2,60}) {
      std::map<uint64_t,uint32_t> allowed;
      std::vector<uint64_t> ids;
      size_t position=0;
      for (const auto& entry:alive_) if (position++%stride==0) { allowed.insert(entry); ids.push_back(entry.first); }
      ids.push_back(ids.front());  // duplicates count once
      const auto filter=index_.make_filter(ids.data(),ids.size());
      require(filter.size()==allowed.size(),"wrong filter size");
      compare(search(index_,k,&filter),allowed);
    }
    // Searches that write row numbers pad what deletions leave open.
    if (alive_.empty() || alive_.size()==index_.size()) return;
    std::vector<float> scores(queries*index_.size()); std::vector<uint32_t> found(scores.size());
    index_.search_batch(probes_.data(),queries,index_.size(),scores.data(),found.data());
    for (size_t q=0;q<queries;++q)
      require(size_t(std::count(found.begin()+q*index_.size(),found.begin()+(q+1)*index_.size(),UINT32_MAX))==index_.size()-alive_.size(),
              "deleted rows were returned or live ones missed");
  }
  Layout layout_;
  std::vector<float> data_,probes_;
  TieredQIndex index_;
  std::mt19937 random_;
  std::vector<std::vector<float>> score_;  // of every query and vector
  std::map<uint64_t,uint32_t> alive_;      // id -> vector
  std::vector<uint64_t> known_;
};
} // namespace

void tieredq_index_live_tests() {
  using enum TieredQMetric; using enum TieredQIndexMode;
  for (const Layout& layout:{Layout{32,96,1,fast,inner_product},Layout{32,64,1,fast,l2,false,1e-1f},
                             Layout{32,256,1,fast,cosine,false,1e-5f,false},Layout{264,264*6,1,fast,l2,false,1e-5f,false},
                             Layout{32,96,1,full,l2},Layout{32,96,1,full,inner_product,true},
                             Layout{32,96,2,fast,l2},Layout{32,256,2,fast,inner_product,false,1e-5f,false},
                             Layout{32,96,2,full,cosine}})
    Lifecycle(layout).run();
  std::cout<<"PASS flat index ids, deletion, allow lists and compaction\n";
}
