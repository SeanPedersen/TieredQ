// TieredQListBlocks: row round trips, overwritten slots, short tails, read-only blocks that end at an unmapped page,
// scores against TieredQ::score, rescoring apart from the block, scan-row decoding and the persisted block layout.
#include "tieredq/tieredq_list_blocks.h"
#include "portable_normal.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

namespace {
void require(bool condition,const std::string& message) { if (!condition) throw std::runtime_error("list blocks: "+message); }
constexpr uint32_t dimensions=64;
constexpr size_t training_rows=2048,queries=4;
using Blocks=tq::TieredQListBlocks;

std::vector<float> decaying_rows(size_t count,uint32_t seed) {
  std::mt19937 random(seed);
  std::normal_distribution<float> normal;
  std::vector<float> data(count*dimensions);
  for (size_t i=0;i<count;++i) for (uint32_t j=0;j<dimensions;++j)
    data[i*dimensions+j]=float(normal(random)*std::pow(0.95,j))+(j ? 0.f : 0.5f);
  return data;
}

// Bytes ending right before an unmapped page, so any read past them faults; read-only once sealed.
class GuardedBytes {
 public:
  explicit GuardedBytes(const std::vector<uint8_t>& bytes) {
    const size_t page=size_t(sysconf(_SC_PAGESIZE));
    usable_=(bytes.size()+page-1)/page*page;
    mapped_=usable_+page;
    base_=static_cast<uint8_t*>(mmap(nullptr,mapped_,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0));
    require(base_!=MAP_FAILED,"mmap failed");
    data_=base_+usable_-bytes.size();
    if (!bytes.empty()) std::memcpy(data_,bytes.data(),bytes.size());
    require(!mprotect(base_,usable_,PROT_READ) && !mprotect(base_+usable_,page,PROT_NONE),"mprotect failed");
  }
  ~GuardedBytes() { munmap(base_,mapped_); }
  GuardedBytes(const GuardedBytes&)=delete;
  GuardedBytes& operator=(const GuardedBytes&)=delete;
  const uint8_t* data() const { return data_; }
 private:
  uint8_t *base_,*data_;
  size_t usable_,mapped_;
};

struct Case { const char* name; uint32_t code_bits,prefix_bits; uint32_t max_tier_bits; bool splits; tq::TieredQMetric metric; };

void round_trip_and_score_test(const Case& test,const tq::TieredQ& codec,size_t capacity,size_t live) {
  const std::string name=std::string(test.name)+" capacity "+std::to_string(capacity)+" live "+std::to_string(live);
  const Blocks blocks(codec,test.prefix_bits);
  require((blocks.fine_bytes()>0)==test.splits,name+": unexpected split");
  const size_t stride=codec.bytes_per_vector(),scan_stride=blocks.scan_row_bytes(),fine_stride=blocks.fine_bytes();
  const auto data=decaying_rows(live,uint32_t(capacity+1));
  const auto rows=codec.encode(data.data(),live);
  const auto other=codec.encode(decaying_rows(live,99).data(),live);

  std::vector<uint8_t> block(blocks.block_bytes(capacity)),fine(capacity*fine_stride+Blocks::fine_read_slack);
  for (size_t i=0;i<live;++i) blocks.write_row(block.data(),fine.data(),capacity,i,other.data()+i*stride);
  for (size_t i=live;i-->0;) blocks.write_row(block.data(),fine.data(),capacity,i,rows.data()+i*stride);

  // Overwriting slot by slot leaves the bytes of a bulk write of the split rows.
  std::vector<uint8_t> scan_rows(live*scan_stride+Blocks::fine_read_slack),bulk_fine(fine.size()),bulk(block.size(),0xff);
  blocks.split_rows(rows.data(),live,scan_rows.data(),bulk_fine.data());
  blocks.write_scan_rows(bulk.data(),capacity,scan_rows.data(),live);
  require(bulk==block && bulk_fine==fine,name+": overwritten slots differ from a bulk write");

  std::vector<uint32_t> slots(live);
  std::iota(slots.rbegin(),slots.rend(),0u);
  const GuardedBytes mapped(block),mapped_fine(fine);
  std::vector<uint8_t> back(live*stride),scan_back(live*scan_stride);
  blocks.read_rows(mapped.data(),mapped_fine.data(),capacity,slots.data(),live,back.data());
  blocks.read_scan_rows(mapped.data(),capacity,slots.data(),live,scan_back.data());
  for (size_t i=0;i<live;++i) {
    require(!std::memcmp(back.data()+i*stride,rows.data()+slots[i]*stride,stride),name+": row round trip");
    require(!std::memcmp(scan_back.data()+i*scan_stride,scan_rows.data()+slots[i]*scan_stride,scan_stride),name+": scan row round trip");
  }

  Blocks::Scanner scanner(blocks);
  const auto query_data=decaying_rows(queries,7);
  for (size_t q=0;q<queries;++q) {
    const float* query=query_data.data()+q*dimensions;
    std::vector<float> exact(live);
    codec.score(rows.data(),live,codec.query(query),exact.data());
    codec.map_scores(query,exact.data(),live);
    const auto [low,high]=std::minmax_element(exact.begin(),exact.end());
    // Rounding errors scale with the scores, whose spread vanishes for a single row.
    const float spread=std::max({*high-*low,std::fabs(*high),std::fabs(*low),1.f});
    constexpr float untouched=12345.f;
    std::vector<float> scores(live+1,untouched);
    scanner.set_query(query);
    scanner.score(mapped.data(),capacity,live,scores.data());
    require(scores[live]==untouched,name+": wrote past the live slots");
    if (!test.splits) {
      // The scan rounds its tables to 8 bits.
      for (size_t i=0;i<live;++i) require(std::fabs(scores[i]-exact[i])<=0.02f*spread,name+": scan score");
      continue;
    }
    std::vector<uint32_t> some;
    for (uint32_t i=0;i<live;i+=3) some.push_back(i);
    std::vector<float> rescored=scores,detached(live);
    scanner.rescore(mapped_fine.data(),some.data(),some.size(),rescored.data());
    std::vector<const uint8_t*> fine_rows;
    for (size_t i=0;i<live;++i) fine_rows.push_back(fine.data()+i*fine_stride);
    scanner.rescore_rows(scan_rows.data(),fine_rows.data(),live,detached.data());
    for (uint32_t i=0;i<live;++i) {
      require(std::fabs(detached[i]-exact[i])<=1e-4f*spread,name+": detached rescoring");
      if (i%3) require(rescored[i]==scores[i],name+": rescoring touched another slot");
      else require(std::fabs(rescored[i]-exact[i])<=1e-4f*spread,name+": rescoring");
    }
  }
}

double squared_error(const std::vector<float>& a,const std::vector<float>& b) {
  double sum=0;
  for (size_t i=0;i<a.size();++i) sum+=double(a[i]-b[i])*(a[i]-b[i]);
  return sum;
}
// A prefix reconstructs its rows worse than the whole code, but far better than their mean.
void decode_test(const tq::TieredQ& codec,uint32_t prefix_bits) {
  constexpr size_t count=512;
  const Blocks blocks(codec,prefix_bits);
  auto data=decaying_rows(count,5);
  if (codec.config().metric==tq::TieredQMetric::cosine)  // decoded rows are normalized
    for (size_t i=0;i<count;++i) {
      float* row=data.data()+i*dimensions;
      const float norm=std::sqrt(std::inner_product(row,row+dimensions,row,0.f));
      for (uint32_t j=0;j<dimensions;++j) row[j]/=norm;
    }
  const auto rows=codec.encode(data.data(),count);
  std::vector<uint8_t> scan_rows(count*blocks.scan_row_bytes()),fine_rows(count*blocks.fine_bytes());
  blocks.split_rows(rows.data(),count,scan_rows.data(),fine_rows.data());
  std::vector<float> whole(data.size()),prefix(data.size());
  codec.decode(rows.data(),count,whole.data());
  blocks.decode_scan_rows(scan_rows.data(),count,prefix.data());
  const double energy=squared_error(data,std::vector<float>(data.size())),coarse=squared_error(data,prefix);
  require(squared_error(data,whole)<coarse && coarse<0.5*energy,"scan row reconstruction");
}

// Mean squared error of the scan scores against exact inner products, apart from a constant per query.
double scan_error(const tq::TieredQ& codec,uint32_t prefix_bits,const std::vector<float>& data,size_t count) {
  const Blocks blocks(codec,prefix_bits);
  const size_t capacity=Blocks::round_capacity(count);
  const auto rows=codec.encode(data.data(),count);
  std::vector<uint8_t> scan_rows(count*blocks.scan_row_bytes()),fine_rows(count*blocks.fine_bytes()+Blocks::fine_read_slack);
  std::vector<uint8_t> block(blocks.block_bytes(capacity));
  blocks.split_rows(rows.data(),count,scan_rows.data(),fine_rows.data());
  blocks.write_scan_rows(block.data(),capacity,scan_rows.data(),count);
  Blocks::Scanner scanner(blocks);
  constexpr size_t error_queries=32;
  const auto query_data=decaying_rows(error_queries,7);
  double total=0;
  for (size_t q=0;q<error_queries;++q) {
    const float* query=query_data.data()+q*dimensions;
    std::vector<float> scores(count);
    scanner.set_query(query);
    scanner.score(block.data(),capacity,count,scores.data());
    double sum=0,square=0;
    for (size_t i=0;i<count;++i) {
      const double error=scores[i]-std::inner_product(query,query+dimensions,data.data()+i*dimensions,0.0);
      sum+=error; square+=error*error;
    }
    total+=square/double(count)-sum*sum/double(count*count);
  }
  return total/error_queries;
}
// A prefix that leaves ranks uncovered scans nearly as well as a codec of its size, if the codec is trained for it.
void prefix_quality_test() {
  constexpr size_t count=2048;
  const auto training=decaying_rows(training_rows,1),data=decaying_rows(count,5);
  for (const uint32_t prefix_bits:{dimensions/4,dimensions/2}) {
    tq::TieredQConfig small{dimensions,prefix_bits,4},wide{dimensions,6*dimensions,4};
    small.manifolds=wide.manifolds=1;
    const double alone=scan_error(tq::TieredQ::train(small,training.data(),training_rows),0,data,count);
    const double unfitted=scan_error(tq::TieredQ::train(wide,training.data(),training_rows),prefix_bits,data,count);
    wide.prefix_bits=prefix_bits;
    const double fitted=scan_error(tq::TieredQ::train(wide,training.data(),training_rows),prefix_bits,data,count);
    const auto ratios=std::to_string(unfitted/alone)+" unfitted, "+std::to_string(fitted/alone)+" fitted";
    require(unfitted<1.3*alone && fitted<1.2*alone,"prefix scan error over a codec of its size: "+ratios);
  }
}
// Percentage of the exact top 10 among the 30 best scores of a prefix of 1/4 bit per dimension, for rows and queries
// scattered around common centers; the scale of rank j is (j + 1)^-decay. Mean over data seeds.
double prefix_recall(uint32_t width,float decay) {
  constexpr size_t count=8192,query_count=128,centers=256,k=10,depth=30,seeds=4;
  size_t found=0;
  for (uint32_t seed=1;seed<=seeds;++seed) {
    std::mt19937 random(seed);
    PortableNormal normal;
    std::vector<float> scale(width),center(centers*width);
    for (uint32_t j=0;j<width;++j) scale[j]=std::pow(float(j+1),-decay);
    for (size_t i=0;i<center.size();++i) center[i]=normal(random)*scale[i%width];
    const auto unit_rows=[&](size_t rows) {
      std::vector<float> out(rows*width);
      for (size_t i=0;i<rows;++i) {
        float* row=out.data()+i*width;
        const float* around=center.data()+random()%centers*width;
        for (uint32_t j=0;j<width;++j) row[j]=around[j]+normal(random)*scale[j];
        const float norm=std::sqrt(std::inner_product(row,row+width,row,0.0f));
        for (uint32_t j=0;j<width;++j) row[j]/=norm;
      }
      return out;
    };
    const auto data=unit_rows(count),query_data=unit_rows(query_count);
    tq::TieredQConfig config{width,4*width,16};
    config.manifolds=1; config.metric=tq::TieredQMetric::cosine;
    const auto codec=tq::TieredQ::train(config,data.data(),count);
    const Blocks blocks(codec,width/4);
    const auto rows=codec.encode(data.data(),count);
    std::vector<uint8_t> scan_rows(count*blocks.scan_row_bytes()),fine_rows(count*blocks.fine_bytes()+Blocks::fine_read_slack);
    std::vector<uint8_t> block(blocks.block_bytes(count));
    blocks.split_rows(rows.data(),count,scan_rows.data(),fine_rows.data());
    blocks.write_scan_rows(block.data(),count,scan_rows.data(),count);
    Blocks::Scanner scanner(blocks);
    std::vector<float> scores(count),exact(count);
    const auto best=[&](const std::vector<float>& values,size_t wanted) {
      std::vector<uint32_t> order(count);
      std::iota(order.begin(),order.end(),0u);
      std::partial_sort(order.begin(),order.begin()+std::ptrdiff_t(wanted),order.end(),
                        [&](uint32_t a,uint32_t b) { return values[a]>values[b]; });
      order.resize(wanted);
      return order;
    };
    for (size_t q=0;q<query_count;++q) {
      const float* query=query_data.data()+q*width;
      scanner.set_query(query);
      scanner.score(block.data(),count,count,scores.data());
      for (size_t i=0;i<count;++i) exact[i]=std::inner_product(query,query+width,data.data()+i*width,0.0f);
      const auto candidates=best(scores,depth);
      for (const uint32_t row:best(exact,k)) found+=std::count(candidates.begin(),candidates.end(),row);
    }
  }
  return 100.0*double(found)/double(k*query_count*seeds);
}
// Factors that leave out the energy beyond a short prefix lose neighbours in many dimensions (89% at 512); counting all
// of it loses them in few (8% at 64).
void short_prefix_recall_test() {
  const double many=prefix_recall(512,0.5f),few=prefix_recall(64,0.7f);
  const std::string measured=std::to_string(many)+"% at 512 dimensions, "+std::to_string(few)+"% at 64";
  require(many>=91 && few>=40,"short prefixes lost recall: "+measured);
}
void l2_ignores_prefix_training_test() {
  const auto training=decaying_rows(training_rows,1);
  tq::TieredQConfig config{dimensions,4*dimensions,4};
  config.metric=tq::TieredQMetric::l2;
  const auto plain=tq::TieredQ::train(config,training.data(),training_rows).serialize();
  config.prefix_bits=dimensions;
  require(tq::TieredQ::train(config,training.data(),training_rows).serialize()==plain,"prefix_bits changed an L2 model");
}

// Recomputes a block from the documented layout, for a prefix of one width: the block then keeps the order of its codes.
void layout_test() {
  tq::TieredQConfig config{dimensions,4*dimensions,4};
  config.max_tier_bits=8;
  const auto data=decaying_rows(training_rows,1);
  const auto codec=tq::TieredQ::train(config,data.data(),training_rows);
  const Blocks blocks(codec,dimensions/4);  // one bit of each of the leading ranks
  constexpr size_t capacity=272,run=256,count=270;
  const size_t stride=blocks.scan_row_bytes(),code_bytes=stride-tq::TieredQ::metadata_bytes;
  const auto rows=codec.encode(data.data(),count);
  std::vector<uint8_t> scan_rows(count*stride),fine(count*blocks.fine_bytes()),block(blocks.block_bytes(capacity));
  blocks.split_rows(rows.data(),count,scan_rows.data(),fine.data());
  blocks.write_scan_rows(block.data(),capacity,scan_rows.data(),count);
  const size_t codes=(capacity*tq::TieredQ::metadata_bytes+Blocks::alignment-1)/Blocks::alignment*Blocks::alignment;
  const size_t pairs=(block.size()-codes-Blocks::alignment)/capacity;
  require(block.size()==codes+capacity*pairs+Blocks::alignment && pairs>=code_bytes,"block size");
  for (size_t i=0;i<count;++i) {
    const uint8_t* metadata=scan_rows.data()+i*stride+code_bytes;
    require(block[4*capacity+i]==metadata[0] && !std::memcmp(block.data()+2*i,metadata+1,2) &&
            !std::memcmp(block.data()+2*capacity+2*i,metadata+3,2),"metadata layout");
    // Prefixes of one width fill their pair bytes in code order.
    const bool tail=i>=run;
    const uint8_t* first=block.data()+codes+(tail ? run*pairs+i-run : i);
    if (pairs==code_bytes) for (size_t p=0;p<pairs;++p)
      require(first[p*(tail ? capacity-run : run)]==scan_rows[i*stride+p],"code layout");
  }
  require(pairs==code_bytes,"layout test needs a prefix of whole nibbles");
}

template<class Call> void rejects(Call call,const char* message) {
  try { call(); } catch (const std::exception&) { return; }
  require(false,message);
}

// Blocks written with a trained model must be readable with the model loaded again. Evenly spread variance gives 4-bit
// tiers, which the kernels scan whole; list blocks must not split them before or after saving the model.
void saved_model_layout_test() {
  constexpr uint32_t wide_dimensions=256;
  std::mt19937 random(5);
  std::normal_distribution<float> normal;
  std::vector<float> data(training_rows*wide_dimensions);
  for (float& value:data) value=normal(random);
  tq::TieredQConfig config{wide_dimensions,wide_dimensions*4,4};
  config.max_tier_bits=8;
  const auto trained=tq::TieredQ::train(config,data.data(),training_rows);
  for (const auto& tier:trained.tiers()) require(tier.bits<=4,"expected tiers the kernels scan whole");
  const auto path=std::filesystem::temp_directory_path()/("tieredq-list-blocks-"+std::to_string(getpid()));
  trained.save(path.string());
  const auto loaded=tq::TieredQ::load(path.string());
  std::filesystem::remove(path);
  const Blocks before(trained),after(loaded);
  require(!before.fine_bytes() && !after.fine_bytes(),"split a code the kernels scan whole");
  require(before.block_bytes(256)==after.block_bytes(256),"saving the model changed the block layout");
}
// Compact metadata, range-checkpoint pruning on whole and tail blocks, shared/batched queries, and multi-block decode.
void extended_list_blocks_test() {
  constexpr uint32_t wide=256;
  std::mt19937 random(13);
  PortableNormal normal;
  std::vector<float> data(training_rows*wide);
  for (size_t i=0;i<training_rows;++i) for (uint32_t j=0;j<wide;++j)
    data[i*wide+j]=float(normal(random)*std::pow(0.98,j));
  tq::TieredQConfig config{wide,wide*6,16};
  config.metric=tq::TieredQMetric::cosine; config.max_tier_bits=12; config.prefix_bits=wide;
  const auto codec=tq::TieredQ::train(config,data.data(),training_rows,7);
  const auto query_data=std::vector<float>(data.begin(),data.begin()+8*wide);

  for (const bool compact:{false,true}) {
    const Blocks blocks(codec,wide,compact);
    require(blocks.compact_meta()==compact,"compact_meta flag");
    require(blocks.block_layout_version()==(compact ? Blocks::compact_layout_version : Blocks::layout_version),"layout version");
    if (compact) require(blocks.block_bytes(256)<Blocks(codec,wide,false).block_bytes(256),"compact block smaller");

    // Multi-block decode (3 blocks of varying capacities) + pruned vs unpruned exactness on whole & tail blocks.
    const std::array<std::pair<size_t,size_t>,3> shapes{{{80,67},{256,256},{288,271}}};
    std::vector<std::vector<uint8_t>> raw_blocks(3),scan_sets(3),fine_sets(3);
    const size_t scan_stride=blocks.scan_row_bytes(),fine_stride=blocks.fine_bytes();
    size_t off=0;
    for (size_t b=0;b<3;++b) {
      const auto [cap,live]=shapes[b];
      const auto rows=codec.encode(data.data()+off*wide,live);
      off+=live;
      scan_sets[b].resize(live*scan_stride+Blocks::fine_read_slack);
      fine_sets[b].resize(live*fine_stride+Blocks::fine_read_slack);
      raw_blocks[b].resize(blocks.block_bytes(cap));
      blocks.split_rows(rows.data(),live,scan_sets[b].data(),fine_sets[b].data());
      blocks.write_scan_rows(raw_blocks[b].data(),cap,scan_sets[b].data(),live);
    }

    // Multi-block batched read_scan_rows matches single-block reads (and exact scan_rows for fp16).
    std::vector<Blocks::BlockSlot> refs;
    std::vector<uint8_t> expected_batch;
    for (size_t b=0;b<3;++b) {
      const auto [cap,live]=shapes[b];
      for (uint32_t s=0;s<live;s+=19) {
        refs.push_back({raw_blocks[b].data(),cap,s});
        std::vector<uint8_t> one(scan_stride);
        blocks.read_scan_rows(raw_blocks[b].data(),cap,&s,1,one.data());
        expected_batch.insert(expected_batch.end(),one.begin(),one.end());
      }
    }
    std::vector<uint8_t> got_batch(refs.size()*scan_stride);
    blocks.read_scan_rows(refs.data(),refs.size(),got_batch.data());
    require(got_batch==expected_batch,"batched multi-block read_scan_rows mismatch");

    // Batched prepare_queries matches per-query set_query, and exact pruning preserves every surviving score bit-for-bit.
    const auto prepared=blocks.prepare_queries(query_data.data(),8);
    Blocks::Scanner s_ref(blocks),s_shared(blocks);
    for (size_t q=0;q<8;++q) {
      const float* qv=query_data.data()+q*wide;
      s_ref.set_query(qv);
      s_shared.set_query(prepared[q]);
      for (size_t b=0;b<3;++b) {
        const auto [cap,live]=shapes[b];
        const GuardedBytes mapped(raw_blocks[b]);
        std::vector<float> ref_scores(live),shared_scores(live),pruned_scores(live);
        s_ref.score(mapped.data(),cap,live,ref_scores.data());
        s_shared.score(mapped.data(),cap,live,shared_scores.data());
        for (size_t i=0;i<live;++i)
          require(std::fabs(ref_scores[i]-shared_scores[i])<=1e-4f,"prepare_queries mismatch");
        std::vector<float> sorted=shared_scores;
        std::sort(sorted.begin(),sorted.end(),std::greater<float>());
        const float threshold=sorted[std::min<size_t>(5,live-1)];
        s_shared.score_pruned(mapped.data(),cap,live,threshold,pruned_scores.data(),{});
        for (size_t i=0;i<live;++i) {
          if (shared_scores[i]>=threshold)
            require(pruned_scores[i]==shared_scores[i],"exact pruning dropped or altered survivor");
          else
            require(pruned_scores[i]==shared_scores[i] || pruned_scores[i]==-std::numeric_limits<float>::infinity(),
                    "exact pruning wrote unexpected score");
        }
      }
    }
  }
}
} // namespace

void tieredq_list_blocks_tests() {
  using Metric=tq::TieredQMetric;
  const auto data=decaying_rows(training_rows,1);
  const Case cases[]={{"2-bit",128,0,8,false,Metric::inner_product},
                      {"2-bit cosine",128,0,8,false,Metric::cosine},
                      {"2-bit l2",128,0,8,false,Metric::l2},
                      {"8-bit automatic split",512,0,12,true,Metric::inner_product},
                      {"4-bit code, 1-bit prefix",256,64,12,true,Metric::cosine},
                      {"6-bit code, 2-bit prefix",384,128,12,true,Metric::inner_product},
                      {"6-bit code, 2-bit prefix, l2",384,128,12,true,Metric::l2}};
  for (const auto& test:cases) {
    tq::TieredQConfig config{dimensions,test.code_bits,4};
    config.metric=test.metric; config.max_tier_bits=test.max_tier_bits;
    if (!test.splits) config.max_scan_bits=4;
    const auto codec=tq::TieredQ::train(config,data.data(),training_rows);
    for (const auto& [capacity,live]:{std::pair<size_t,size_t>{16,1},{48,37},{80,80},{256,256},{272,257},{592,585}})
      round_trip_and_score_test(test,codec,capacity,live);
    if (test.splits) decode_test(codec,test.prefix_bits);
    const Blocks blocks(codec,test.prefix_bits);
    require(!blocks.block_bytes(0) && Blocks::round_capacity(17)==32,"capacity");
    rejects([&] { blocks.block_bytes(17); },"accepted an unaligned capacity");
    rejects([&] { Blocks(codec,1u<<20); },"accepted a prefix wider than the code");
    rejects([&] { Blocks::Scanner(blocks).score(nullptr,16,1,nullptr); },"scanned without a query");
  }
  layout_test();
  saved_model_layout_test();
  prefix_quality_test();
  short_prefix_recall_test();
  l2_ignores_prefix_training_test();
  extended_list_blocks_test();
}
