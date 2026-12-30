// Added rows, caller ids, deletion and allow lists of TieredQIVFIndex (#54): seeded random operations against a plain
// id -> row model, whose expected hits come from the complete ranking of an index built from all rows at once.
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
// tolerance: relative score error against the reference. Codes without a split keep 8-bit metadata, whose steps follow
// the rows stored when they were written.
struct Layout { uint32_t bits,lists,manifolds; bool external; TieredQMetric metric; float tolerance=1e-5f; };
constexpr size_t built_rows=900;

class Lifecycle {
 public:
  explicit Lifecycle(const Layout& layout)
      : data_(clustered(rows,1)),probes_(clustered(queries,2)),tolerance_(layout.tolerance),index_(created(layout)),
        random_(layout.bits+layout.manifolds) {
    auto reference=index_;
    reference.build(data_.data(),rows);
    attach(reference,rows,[](uint32_t row) { return row; });
    ranking_=search(reference,rows,reference.lists(),nullptr);
    require(ranking_.width==rows,"a full search misses rows");
    index_.build(data_.data(),built_rows);
    attach_stored();
    std::vector<uint64_t> ids(built_rows);
    for (size_t row=0;row<built_rows;++row) ids[row]=given_id(row);
    index_.set_ids(ids.data(),built_rows);
    for (size_t row=0;row<built_rows;++row) alive_[ids[row]]=uint32_t(row);
    known_=ids;
    for (size_t row=0;row<built_rows;++row) stored_.emplace_back(ids[row],uint32_t(row));
  }
  void run() {
    check();
    size_t next=built_rows;
    for (const size_t batch:{1,1,7,120,1,300,170}) {
      const auto shared=index_;  // a copy keeps its own content
      const size_t before=alive_.size(),stored=index_.size();
      add(next,batch);
      next+=batch;
      require(shared.live_size()==before && shared.size()==stored,"adding changed a copy of the index");
      check();
      remove(batch);
      if (batch==7 || batch==300) compact();
      reload();
      check();
    }
    require(next==rows,"not every row was added");
    // Without ids, rows get the ones after the largest ever used, even when its row is gone.
    const uint64_t last=*std::max_element(known_.begin(),known_.end());
    index_.remove(last); alive_.erase(last);
    index_.add(data_.data(),2);
    stored_.emplace_back(last+1,0); stored_.emplace_back(last+2,1);
    alive_[last+1]=0; alive_[last+2]=1;
    require(index_.contains(last+1) && index_.contains(last+2) && !index_.contains(last),"wrong automatic ids");
    index_.remove(last+1); index_.remove(last+2); alive_.erase(last+1); alive_.erase(last+2);
    remove(700);
    check();
    compact();
    check();
    while (alive_.size()>3) { require(index_.remove(alive_.begin()->first),"a live id was not removed"); alive_.erase(alive_.begin()); }
    check();
    for (const auto& entry:std::map<uint64_t,uint32_t>(alive_)) index_.remove(entry.first);
    alive_.clear();
    require(index_.live_size()==0 && index_.result_width(k)==0,"an emptied index has rows");
    require(search(index_,k,4,nullptr).ids.empty(),"an emptied index has results");
    // A row added to an index whose rows are all deleted is found again.
    const uint64_t id=known_.front();
    index_.add(data_.data(),1,&id);
    stored_.emplace_back(id,0);
    alive_[id]=0;
    check();
    // Compacting an emptied index keeps its lists and never reuses an id.
    index_.remove(id);
    index_.compact();
    require(index_.size()==0 && search(index_,k,4,nullptr).ids.empty(),"an emptied index keeps rows");
    built_=0; stored_.clear();
    reload();
    index_.add(data_.data(),2);
    built_=2; stored_={{last+3,0},{last+4,1}};
    alive_.clear(); alive_[last+3]=0; alive_[last+4]=1;
    require(index_.contains(last+3) && index_.contains(last+4),"compact() forgot the used ids");
    check();
  }

 private:
  // Same results, bit for bit, from no more storage.
  void compact() {
    const auto before=search(index_,k,index_.lists(),nullptr);
    const size_t bytes=index_.storage_bytes(),rows_before=index_.size();
    index_.compact();
    // An id's latest row is its live one.
    std::vector<std::pair<uint64_t,uint32_t>> live;
    std::set<uint64_t> seen;
    for (auto entry=stored_.rbegin();entry!=stored_.rend();++entry)
      if (alive_.count(entry->first) && seen.insert(entry->first).second) live.push_back(*entry);
    stored_.assign(live.rbegin(),live.rend());
    built_=stored_.size();
    require(index_.size()==alive_.size() && index_.built_rows()==built_,"compact() kept deleted or added rows");
    // A rebuilt router can take a few KB more than a loaded one, so a handful of dropped rows proves nothing.
    require(rows_before-index_.size()<100 || index_.storage_bytes()<bytes,"compact() did not shrink the index");
    const auto after=search(index_,k,index_.lists(),nullptr);
    require(before.scores==after.scores && before.ids==after.ids,"compact() changed results");
  }
  static uint64_t given_id(size_t row) { return (uint64_t(row*7919%rows)<<33)+5; }
  // Every other added row takes over the id of a deleted one, if any is left.
  void add(size_t first,size_t count) {
    std::vector<uint64_t> ids;
    for (size_t row=first;row<first+count;++row) {
      uint64_t id=given_id(row);
      if (row%2) for (uint64_t old:known_)
        if (!alive_.count(old) && std::find(ids.begin(),ids.end(),old)==ids.end()) { id=old; break; }
      ids.push_back(id);
    }
    const auto before=index_.serialize();
    auto taken=ids;
    taken.back()=alive_.begin()->first;
    rejects<std::invalid_argument>([&] { index_.add(data_.data()+first*dimensions,count,taken.data()); },"a live id was added again");
    require(index_.serialize()==before,"a rejected add() changed the index");
    index_.add(data_.data()+first*dimensions,count,ids.data());
    for (size_t i=0;i<count;++i) { alive_[ids[i]]=uint32_t(first+i); known_.push_back(ids[i]); stored_.emplace_back(ids[i],uint32_t(first+i)); }
  }
  void remove(size_t count) {
    std::vector<uint64_t> ids;
    for (size_t i=0;i<count;++i) ids.push_back(known_[random_()%known_.size()]);
    size_t expected=0;
    for (uint64_t id:std::set<uint64_t>(ids.begin(),ids.end())) expected+=alive_.erase(id);
    ids.push_back(12345);  // never an id
    require(index_.remove(ids.data(),ids.size())==expected,"remove() counted wrongly");
  }
  // Unbuilt, with fixed coarse lists, so that every build of it assigns rows (and manifolds) alike.
  TieredQIVFIndex created(const Layout& layout) {
    auto config=TieredQConfig::target_code_bits(dimensions,layout.bits);
    config.metric=layout.metric; config.manifolds=layout.manifolds; config.num_centroids=16; config.fine_tiers=false;
    const auto codec=TieredQ::train(config,data_.data(),rows,0);
    auto index=layout.external ? TieredQIVFIndex::with_external_tier(codec,layout.lists) : TieredQIVFIndex(codec,layout.lists);
    if (layout.lists) {
      index.train_lists(data_.data(),rows);
      index.build_router();
    }
    return index;
  }
  void attach_stored() {
    attach(index_,built_,[this](uint32_t row) { return stored_.empty() ? row : stored_[row].second; });
  }
  // The tier of the count built rows, whose vectors are data_'s source(row).
  template<class Source> void attach(TieredQIVFIndex& index,size_t count,Source source) {
    if (!index.has_external_tier()) return;
    require(index.built_rows()==count,"wrong built row count");
    index.attach_tier(index.build_tier([this,source](const uint32_t* ids,size_t count,float* out) {
      for (size_t i=0;i<count;++i) std::copy_n(data_.data()+size_t(source(ids[i]))*dimensions,dimensions,out+i*dimensions);
    }));
  }
  void reload() { index_=TieredQIVFIndex::deserialize(index_.serialize()); attach_stored(); }
  Results search(const TieredQIVFIndex& index,size_t wanted,size_t nprobe,const TieredQFilter* filter) const {
    Results out{index.result_width(wanted,filter),{},{}};
    out.scores.resize(queries*out.width); out.ids.resize(queries*out.width);
    TieredQIVFSearch options; options.filter=filter; options.candidates=2*rows;  // rescoring every row makes ranks exact
    index.search_batch(probes_.data(),queries,wanted,nprobe,out.scores.data(),out.ids.data(),options);
    return out;
  }
  bool close(float expected,float score) const { return std::fabs(expected-score)<=tolerance_*(1+std::fabs(expected)); }
  float score_of(size_t q,uint32_t row) const {
    const auto begin=ranking_.ids.begin()+q*rows;
    return ranking_.scores[size_t(std::find(begin,begin+rows,row)-ranking_.ids.begin())];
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
        require(close(score,got),"wrong score");
        const auto hit=allowed.find(found.ids[q*found.width+next]);
        require(hit!=allowed.end(),"a deleted or disallowed id was returned");
        require(close(score_of(q,hit->second),got),"an id has another row's score");
        ++next;
      }
      require(next==found.width,"the oracle lacks rows");
    }
  }
  void check() const {
    require(index_.live_size()==alive_.size(),"wrong live size");
    for (size_t i=0;i<100;++i) {
      const uint64_t id=known_[(i*37)%known_.size()];
      require(index_.contains(id)==(alive_.count(id)!=0),"contains() disagrees with the model");
    }
    compare(search(index_,k,index_.lists(),nullptr),alive_);
    for (const size_t stride:{2,50,400}) {
      std::map<uint64_t,uint32_t> allowed;
      std::vector<uint64_t> ids;
      size_t position=0;
      for (const auto& entry:alive_) if (position++%stride==0) { allowed.insert(entry); ids.push_back(entry.first); }
      ids.push_back(ids.front());  // duplicates count once
      const auto filter=index_.make_filter(ids.data(),ids.size());
      require(filter.size()==allowed.size(),"wrong filter size");
      compare(search(index_,k,index_.lists(),&filter),allowed);
      // One probed list rarely holds k allowed rows; the search still fills every slot with unique allowed ids.
      const auto narrow=search(index_,k,1,&filter);
      for (size_t q=0;q<queries;++q) {
        const std::set<uint64_t> unique(narrow.ids.begin()+q*narrow.width,narrow.ids.begin()+(q+1)*narrow.width);
        require(unique.size()==narrow.width,"a narrow search left slots empty or repeated ids");
        for (uint64_t id:unique) require(allowed.count(id),"a narrow search returned a disallowed id");
      }
    }
  }
  std::vector<float> data_,probes_;
  float tolerance_;
  TieredQIVFIndex index_;
  std::mt19937 random_;
  std::vector<std::pair<uint64_t,uint32_t>> stored_;  // id and vector of every stored row
  size_t built_=built_rows;
  Results ranking_;
  std::map<uint64_t,uint32_t> alive_;
  std::vector<uint64_t> known_;  // every id ever used, some repeatedly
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
  index.add(data.data(),3);
  std::vector<float> broken(2*dimensions,1); broken.back()=NAN;
  const auto before=index.serialize();
  rejects<std::runtime_error>([&] { index.add(broken.data(),2); },"a NaN row was added");
  require(index.serialize()==before && index.contains(rows+2),"a rejected row changed the index");
  require(TieredQIVFIndex::deserialize(before).serialize()==before,"saving a loaded index changes it");
  auto damaged=index.serialize();
  damaged.resize(damaged.size()/2);
  rejects<std::runtime_error>([&] { TieredQIVFIndex::deserialize(damaged); },"a truncated index was loaded");
  index.build(data.data(),rows);
  require(index.contains(known) && index.live_size()==rows && index.size()==rows,"a rebuild keeps deletions or added rows");
  TieredQIVFIndex fresh(index.codec());
  fresh.add(data.data(),rows);
  require(fresh.serialize()==plain,"adding to an empty index differs from building it");
}
} // namespace

void tieredq_ivf_live_tests() {
  using enum TieredQMetric;
  for (const Layout& layout:{Layout{2*dimensions,0,1,false,inner_product,5e-2f},Layout{3*dimensions,0,1,false,inner_product},
                             Layout{3*dimensions,32,1,false,l2},Layout{8*dimensions,32,1,false,l2},
                             Layout{4*dimensions,32,2,false,cosine},Layout{8*dimensions,0,2,false,l2},
                             Layout{4*dimensions,32,1,true,cosine},Layout{4*dimensions,32,2,true,inner_product}})
    Lifecycle(layout).run();
  errors_test();
  std::cout<<"PASS IVF adding, ids, deletion and allow lists\n";
}
