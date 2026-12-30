// TieredQ persistence, independent scoring, SIMD and index behavior.
#include "tieredq/tieredq.h"
#include "tieredq_layout.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <unistd.h>
using namespace tq;
void check(bool ok,const char* message) { if (!ok) throw std::runtime_error(message); }
template<class F> void rejects(F f) { bool rejected=false; try { f(); } catch(const std::exception&) { rejected=true; } check(rejected,"expected rejection"); }
std::vector<uint8_t> read(const std::string& path) { std::ifstream in(path,std::ios::binary); return {std::istreambuf_iterator<char>(in),{}}; }
void write(const std::string& path,const std::vector<uint8_t>& data) { std::ofstream out(path,std::ios::binary); out.write(reinterpret_cast<const char*>(data.data()),data.size()); }
uint64_t checksum(const uint8_t* data,size_t n) {
  uint64_t h=14695981039346656037ULL; for(size_t i=0;i<n;++i) { h^=data[i]; h*=1099511628211ULL; } return h;
}
void u32_at(std::vector<uint8_t>& data,size_t pos,uint32_t v) { for(int i=0;i<4;++i) data.at(pos+i)=uint8_t(v>>(8*i)); }
void fix_model_checksum(std::vector<uint8_t>& data) {
  auto h=checksum(data.data()+80,data.size()-80); for(int i=0;i<8;++i) data[56+i]=uint8_t(h>>(8*i));
}
struct Model {
  std::vector<uint8_t> data; size_t pos=80;
  uint32_t u32() { uint32_t v=0; for(int i=0;i<4;++i) v|=uint32_t(data.at(pos++))<<(8*i); return v; }
  uint64_t u64() { uint64_t lo=u32(); return lo|(uint64_t(u32())<<32); }
  float f32() { return std::bit_cast<float>(u32()); }
  std::vector<float> floats() { auto n=u64(); std::vector<float> v(n); for(auto& x:v) x=f32(); return v; }
  std::vector<float> basis() {
    auto n=u64(); std::vector<float> v(n);
    for(auto& x:v) { const uint16_t bits=uint16_t(data.at(pos)|data.at(pos+1)<<8); pos+=2; x=tieredq_detail::half_decode(bits); }
    return v;
  }
};
// Independent coordinate dot product from the persisted model and the encoded bytes.
std::vector<float> reference(const TieredQ& codec,const std::string& path,const std::vector<uint8_t>& codes,const float* query,size_t n) {
  Model r{read(path)}; unsigned d=r.u32(); r.u32(); unsigned k=r.u32();
  r.u32(); r.u32(); r.u32(); r.u32(); unsigned nt=r.u32();
  std::vector<TieredQTier> tiers;
  for(unsigned i=0;i<nt;++i) tiers.push_back({r.u32(),r.u32(),r.u32(),r.u32(),r.u32()});
  auto centers=r.floats(); auto basis=r.basis(); auto mean=r.floats(),sigma=r.floats();
  std::vector<std::vector<float>> levels; unsigned nl=r.u32(); for(unsigned i=0;i<nl;++i) levels.push_back(r.floats());
  std::vector<double> transformed(sigma.size(),0); for(unsigned i=0;i<d;++i) for(size_t j=0;j<sigma.size();++j) transformed[j]+=query[i]*double(basis[i*sigma.size()+j]);
  std::vector<float> out(n);
  for(size_t i=0;i<n;++i) {
    const uint8_t* doc=codes.data()+i*codec.bytes_per_vector(); auto cid=doc[codec.code_bytes()]; check(cid<k,"centroid out of range");
    double score=0; for(unsigned j=0;j<d;++j) score+=double(query[j])*centers[size_t(cid)*d+j];
    for(size_t j=0;j<sigma.size();++j) score+=transformed[j]*mean[j];
    for(const auto& t:tiers) for(unsigned j=0;j<t.dimensions;++j) {
      unsigned code=0; for(unsigned b=0;b<t.bits;++b) { unsigned offset=t.bit_offset+j*t.bits+b; code|=((doc[offset/8]>>(offset%8))&1)<<b; }
      double s=tieredq_detail::Layout{codec.code_bytes()}.factor(doc);
      score+=s*transformed[t.start+j]*sigma[t.start+j]*levels[t.bits][code];
    }
    double qc=0,cc=0; for(unsigned j=0;j<d;++j) { const double c=centers[size_t(cid)*d+j]; qc+=query[j]*c; cc+=c*c; }
    score+=(cc>0 ? qc/cc : 0)*tieredq_detail::Layout{codec.code_bytes()}.correction(doc);
    out[i]=float(score);
  }
  return out;
}
// Centroid corrections equal c.(x - decode(x)) for each row's persisted centroid c.
void check_corrections(const TieredQ& codec,const std::string& path,const std::vector<uint8_t>& codes,const float* docs,size_t n) {
  std::vector<uint8_t> again(codes.size()); std::vector<float> corrections(n);
  codec.encode(docs,n,again.data(),corrections.data()); check(again==codes,"corrections change codes");
  Model r{read(path)}; unsigned d=r.u32(); r.u32(); r.u32(); r.u32(); r.u32(); r.u32(); r.u32(); unsigned nt=r.u32();
  for(unsigned i=0;i<nt*5;++i) r.u32();
  auto centers=r.floats(); std::vector<float> decoded(n*d); codec.decode(codes.data(),n,decoded.data());
  for(size_t i=0;i<n;++i) {
    const float* c=centers.data()+size_t(codes[i*codec.bytes_per_vector()+codec.code_bytes()])*d;
    double expected=0,magnitude=0;
    for(unsigned j=0;j<d;++j) { expected+=double(c[j])*(docs[i*d+j]-decoded[i*d+j]); magnitude+=std::fabs(double(c[j])*docs[i*d+j]); }
    check(std::fabs(expected-corrections[i])<=1e-3*(1+magnitude),"centroid correction mismatch");
  }
}
std::vector<TieredQHit> ranked_plane_scores(const TieredQ& codec,const std::vector<uint8_t>& codes,
                                           const TieredQQuery& query,TieredQKernel kernel) {
  const size_t count=codes.size()/codec.bytes_per_vector();
  std::vector<uint8_t> planes((count+15)/16*16*codec.bytes_per_vector());
  std::vector<float> scores(count),scalar(count);
  codec.pack(codes.data(),count,planes.data());
  codec.score_planes(planes.data(),count,query,scores.data(),kernel);
  codec.score(codes.data(),count,query,scalar.data(),TieredQKernel::scalar);
  std::vector<TieredQHit> expected;
  for(size_t i=0;i<count;++i) {
    check(std::fabs(scores[i]-scalar[i])<=1e-4f*(1+std::fabs(scalar[i])),"plane coordinate score parity");
    expected.push_back({scores[i],uint32_t(i)});
  }
  std::sort(expected.begin(),expected.end(),[](auto x,auto y){return x.score>y.score || (x.score==y.score && x.id<y.id);});
  return expected;
}
void exercise(unsigned d,unsigned bits,bool rotate,const std::string& prefix) {
  const size_t rows=std::max<size_t>(64,2*d); constexpr size_t n=537; std::mt19937 rng(d+bits); std::normal_distribution<float> normal;
  std::vector<float> sample(rows*d),docs(n*d),q(d);
  for(auto* data:{&sample,&docs,&q}) for(auto& v:*data) v=normal(rng)/std::sqrt(float(d));
  TieredQConfig cfg{d,bits,4,rotate}; auto codec=TieredQ::train(cfg,sample.data(),rows,17);
  uint64_t budget=0; for(auto t:codec.tiers()) budget+=uint64_t(t.dimensions)*t.bits;
  // Fast nibble targets bound padded storage under the 2/4-bit rule (#9), so they may realise up to its padding more.
  unsigned widest=0; for(auto t:codec.tiers()) widest=std::max(widest,t.bits);
  constexpr unsigned rule_padding=2+3;
  // Wide targets trim instead, so their padded nibble storage stays within the budget (#13).
  check(widest<=4 ? budget<=(bits+rule_padding+7)/8*8 : budget<=bits,"allocation exceeds budget");
  check(budget==codec.config().code_bits && codec.code_bytes()==(budget+7)/8,"code size mismatch");
  // At most 520 realised bits fill the padded storage of the 2/4-bit rule (#9): 65 code bytes plus metadata. A bound,
  // not equality: std::normal_distribution differs between libstdc++ and libc++, so the sample lands 512 or 520 bits.
  if(d==512 && bits==512) check(codec.bytes_per_vector()<=70,"payload size regression");
  const auto codes=codec.encode(docs.data(),n); const auto lut=codec.query(q.data()); std::vector<float> scalar(n),simd(n);
  codec.score(codes.data(),n,lut,scalar.data(),TieredQKernel::scalar);
  codec.save(prefix+".codec"); auto loaded=TieredQ::load(prefix+".codec");
  check(loaded.encode(docs.data(),n)==codes,"model reopen changes codes");
  const auto ref=reference(codec,prefix+".codec",codes,q.data(),n);
  check_corrections(codec,prefix+".codec",codes,docs.data(),n);
  for(size_t i=0;i<n;++i) check(std::fabs(ref[i]-scalar[i])<=2e-5f*(1+std::fabs(ref[i])),"scorer differs from coordinate dot");
  for(auto kernel:{TieredQKernel::automatic,TieredQKernel::avx2,TieredQKernel::avx512,TieredQKernel::neon}) {
    if(!TieredQ::kernel_available(kernel)) { rejects([&] { codec.score(codes.data(),n,lut,simd.data(),kernel); }); continue; }
    codec.score(codes.data(),n,lut,simd.data(),kernel); check(simd==scalar,"SIMD scores differ from scalar");
  }
  loaded.score(codes.data(),n,loaded.query(q.data()),simd.data(),TieredQKernel::scalar); check(simd==scalar,"reopened scores differ");
  TieredQIndex index(codec,tq::TieredQIndexMode::full); index.add(docs.data(),3); index.add(docs.data()+3*d,n-3); index.save(prefix+".index");
  auto reopened=TieredQIndex::load(prefix+".index"); auto a=index.search(q.data(),n),b=reopened.search(q.data(),n);
  check(a.size()==n && b.size()==n,"top-k size mismatch");
  const auto expected=ranked_plane_scores(codec,codes,lut,TieredQKernel::automatic);
  for(size_t i=0;i<n;++i) check(a[i].id==b[i].id && a[i].score==b[i].score && a[i].id==expected[i].id,"search parity failure");
  for(auto kernel:{TieredQKernel::scalar,TieredQKernel::neon,TieredQKernel::avx2,TieredQKernel::avx512}) {
    if(!TieredQ::kernel_available(kernel)) continue;
    const auto kernel_expected=ranked_plane_scores(codec,codes,lut,kernel);
    for(size_t k:{1u,17u,100u,537u}) {
      auto hits=reopened.search(q.data(),k,kernel);
      for(size_t i=0;i<hits.size();++i)
        check(hits[i].id==kernel_expected[i].id && hits[i].score==kernel_expected[i].score,"transposed search score parity failure");
    }
  }
  check(index.payload_bytes()==codes.size(),"logical payload accounting changed");
  auto copied=index; auto moved=std::move(copied);
  check(copied.size()==0 && moved.size()==n,"move constructor changes index count");
  copied=std::move(moved);
  check(moved.size()==0 && copied.size()==n,"move assignment changes index count");
  auto moved_hits=copied.search(q.data(),n);
  for(size_t i=0;i<n;++i) check(moved_hits[i].id==expected[i].id && moved_hits[i].score==expected[i].score,"move changes search scores");
  check(index.search(q.data(),0).empty(),"zero top-k failed");
  auto invalid=lut; invalid.offsets[0]=UINT32_MAX; rejects([&]{codec.score(codes.data(),n,invalid,simd.data());});
  auto corrupt=read(prefix+".index"); corrupt.back()^=1; write(prefix+".bad",corrupt); rejects([&]{TieredQIndex::load(prefix+".bad");});
  corrupt=read(prefix+".codec"); corrupt[8]=2; write(prefix+".bad",corrupt); rejects([&]{TieredQ::load(prefix+".bad");});
  corrupt=read(prefix+".codec"); u32_at(corrupt,80+32+12,2); fix_model_checksum(corrupt);
  write(prefix+".bad",corrupt); rejects([&]{TieredQ::load(prefix+".bad");}); // scale group out of range
  corrupt=read(prefix+".codec"); u32_at(corrupt,80+32+16,1); fix_model_checksum(corrupt);
  write(prefix+".bad",corrupt); rejects([&]{TieredQ::load(prefix+".bad");}); // invalid bit offset
  corrupt=read(prefix+".codec"); u32_at(corrupt,80+32+codec.tiers().size()*20,UINT32_MAX);
  fix_model_checksum(corrupt); write(prefix+".bad",corrupt); rejects([&]{TieredQ::load(prefix+".bad");});
  corrupt.resize(79); write(prefix+".bad",corrupt); rejects([&]{TieredQ::load(prefix+".bad");});
  rejects([&]{TieredQ::load(prefix+".index");}); rejects([&]{TieredQIndex::load(prefix+".codec");});
  std::cout<<"PASS D="<<d<<" bits="<<bits<<" rotate="<<rotate<<'\n';
}
// With every coordinate at 2 bits, one 3-bit coordinate would pad the nibble layout past the budget:
// training keeps 2-bit tiers, realises one bit less than requested and records it.
void odd_budget_allocation() {
  constexpr unsigned d=64;
  std::vector<float> sample(2*d*d,0);
  for(unsigned i=0;i<d;++i) { sample[i*d+i]=1; sample[(d+i)*d+i]=-1; }
  auto codec=TieredQ::train(TieredQConfig{d,2*d+1,1,false},sample.data(),2*d);
  uint32_t stored=0; for (const auto& tier:codec.tiers()) { check(tier.bits!=3,"3-bit tier in nibble layout"); stored+=tier.dimensions*tier.bits; }
  check(stored==2*d && codec.config().code_bits==stored,"odd budget not realised as stored bits");
  std::cout<<"PASS odd budget allocation\n";
}
// Full mode packs codes densely, so training for it keeps Lloyd-Max 3-bit tiers and spends every requested bit.
void full_mode_allocation() {
  constexpr unsigned d=64;
  std::vector<float> sample(2*d*d,0);
  for(unsigned i=0;i<d;++i) { sample[i*d+i]=1; sample[(d+i)*d+i]=-1; }
  for (uint32_t code_bits:{3*d,2*d+1}) {
    TieredQConfig config{d,code_bits,1,false}; config.target_mode=tq::TieredQIndexMode::full; config.fine_tiers=false;
    auto codec=TieredQ::train(config,sample.data(),2*d);
    uint32_t stored=0,three=0;
    for (const auto& tier:codec.tiers()) { stored+=tier.dimensions*tier.bits; if (tier.bits==3) three+=tier.dimensions; }
    check(stored==code_bits && codec.config().code_bits==code_bits,"full-mode allocation did not spend the budget");
    check(three==(code_bits==3*d ? d : 1),"full-mode allocation dropped 3-bit tiers");
  }
  std::cout<<"PASS full mode allocation\n";
}
// A diagonal covariance forces uniform tiers and exercises every table half in the exact
// register-permutation path, independently of greedy fitting. A uniform 3-bit fast budget uses the
// additive codebook, whose split nibble layout stores exactly 3 bits per coordinate.
void wide_register_parity(unsigned bits) {
  constexpr unsigned d=64; constexpr size_t n=97;
  std::vector<float> sample(2*d*d,0),docs(n*d),query(d);
  for(unsigned i=0;i<d;++i) { sample[i*d+i]=1; sample[(d+i)*d+i]=-1; }
  std::mt19937 rng(bits); std::normal_distribution<float> normal;
  for(auto& v:docs) v=normal(rng); for(auto& v:query) v=normal(rng);
  auto codec=TieredQ::train(TieredQConfig{d,d*bits,1,false},sample.data(),2*d);
  check(codec.tiers().size()==1 && codec.tiers()[0].bits==bits,"uniform wide allocation failed");
  auto encoded=codec.encode(docs.data(),n);
  if (TieredQ::kernel_available(TieredQKernel::neon)) {
    const auto q=codec.query(query.data());
    for (size_t count:{1u,15u,16u,17u,31u,32u,33u,97u}) {
      std::vector<uint8_t> subset(encoded.begin(),encoded.begin()+count*codec.bytes_per_vector());
      ranked_plane_scores(codec,subset,q,TieredQKernel::neon);
    }
    auto ungrouped=q; ungrouped.scan_groups.clear(); ungrouped.scan_tables.clear();
    ranked_plane_scores(codec,encoded,ungrouped,TieredQKernel::neon);
    auto corrupt=encoded;
    corrupt[codec.code_bytes()]=255;
    std::vector<uint8_t> planes((n+15)/16*16*codec.bytes_per_vector());
    std::vector<float> scores(n);
    codec.pack(corrupt.data(),n,planes.data());
    rejects([&]{codec.score_planes(planes.data(),n,q,scores.data(),TieredQKernel::neon);});
  }
  TieredQIndex index(codec,tq::TieredQIndexMode::full); index.add(docs.data(),n);
  for(auto kernel:{TieredQKernel::scalar,TieredQKernel::neon,TieredQKernel::avx2,TieredQKernel::avx512}) {
    if(!TieredQ::kernel_available(kernel)) continue;
    const auto expected=ranked_plane_scores(codec,encoded,codec.query(query.data()),kernel);
    auto hits=index.search(query.data(),n,kernel);
    for(size_t i=0;i<n;++i) check(hits[i].id==expected[i].id && hits[i].score==expected[i].score,"wide search differs from full plane sort");
  }
  const size_t found=std::min<size_t>(5,n),rows=std::min<size_t>(9,n);
  std::vector<float> batch_scores(rows*found); std::vector<uint32_t> batch_ids(rows*found);
  index.search_batch(docs.data(),rows,found,batch_scores.data(),batch_ids.data());
  for(size_t row=0;row<rows;++row) {
    const auto expected=index.search(docs.data()+row*d,found);
    for(size_t hit=0;hit<found;++hit)
      check(batch_ids[row*found+hit]==expected[hit].id && batch_scores[row*found+hit]==expected[hit].score,"batch search differs");
  }
}
void reject_unsupported_format() {
  constexpr unsigned d=8;
  std::vector<float> sample(2*d*d,0);
  for (unsigned i=0;i<d;++i) { sample[i*d+i]=1; sample[(d+i)*d+i]=-1; }
  const auto codec=TieredQ::train(TieredQConfig{d,2*d,1,false},sample.data(),2*d);
  auto bytes=codec.serialize();
  check(TieredQ::deserialize(bytes).serialize()==bytes,"codec round trip changed bytes");
  for (uint32_t format:{2u,99u}) {
    u32_at(bytes,16,format);
    bool rejected=false;
    try { (void)TieredQ::deserialize(bytes); }
    catch (const std::exception& e) {
      rejected=std::string(e.what()).find("unsupported codec format")!=std::string::npos;
    }
    check(rejected,"unsupported codec format was not diagnosed");
  }
}
void fast_scan_test(unsigned code_bits=384,unsigned max_scan_bits=8) {
  constexpr unsigned d=64; constexpr size_t n=257,k=10;
  std::mt19937 rng(7); std::normal_distribution<float> normal;
  std::vector<float> sample(512*d),docs(n*d),query(d);
  for(auto& v:sample) v=normal(rng); for(auto& v:docs) v=normal(rng); for(auto& v:query) v=normal(rng);
  TieredQConfig config{d,code_bits,16,false,max_scan_bits};
  config.target_mode=tq::TieredQIndexMode::full;
  config.fine_tiers=false;
  auto codec=TieredQ::train(config,sample.data(),512);
  const bool wide=code_bits>4*d;
  TieredQIndex index(codec,tq::TieredQIndexMode::full); index.add(docs.data(),n);
  check(!index.has_fast_scan(),"fast scan unexpectedly present");
  auto fallback=index.search_fast(query.data(),k),exact=index.search(query.data(),k);
  check(fallback.size()==exact.size(),"fast fallback size mismatch");
  for(size_t i=0;i<exact.size();++i)
    check(fallback[i].id==exact[i].id && fallback[i].score==exact[i].score,"fast fallback differs");
  const size_t rows=9,batch_k=5; std::vector<float> batch_scores(rows*batch_k),batch_exact(rows*batch_k);
  std::vector<uint32_t> batch_ids(rows*batch_k),batch_ids_exact(rows*batch_k);
  index.search_batch_fast(docs.data(),rows,batch_k,batch_scores.data(),batch_ids.data());
  index.search_batch(docs.data(),rows,batch_k,batch_exact.data(),batch_ids_exact.data());
  for(size_t i=0;i<rows*batch_k;++i)
    check(batch_ids[i]==batch_ids_exact[i] && batch_scores[i]==batch_exact[i],"fast batch fallback differs");
  index.build_fast_scan();
#if defined(__aarch64__) || defined(_M_ARM64)
  constexpr bool available=true;
#elif (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
  const bool available=__builtin_cpu_supports("avx2") ||
      (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw"));
#else
  constexpr bool available=false;
#endif
  check(index.has_fast_scan()==available,"fast scan availability differs from CPU support");
  if (!available) return;
  auto fast=index.search_fast(query.data(),k); exact=index.search(query.data(),k);
  check(fast.size()==k,"fast scan result size mismatch");
  if (wide) {
    TieredQIndex fast_only(codec,tq::TieredQIndexMode::fast);
    fast_only.add(docs.data(),n);
    const auto served=fast_only.search(query.data(),k);
    check(served.size()==k,"wide fast-only hit count differs");
    std::vector<float> served_scores(rows*batch_k);
    std::vector<uint32_t> served_ids(rows*batch_k);
    fast_only.search_batch(docs.data(),rows,batch_k,served_scores.data(),served_ids.data());
    index.search_batch_fast(docs.data(),rows,batch_k,batch_scores.data(),batch_ids.data());
    for (size_t i=0;i<k;++i)
      check(served[i].id==fast[i].id && served[i].score==fast[i].score,"wide fast-only and cached search differ");
    check(served_scores==batch_scores && served_ids==batch_ids,"wide fast-only and cached batches differ");
  }
  auto check_candidates=[&](const float* q,const auto& hits) {
    if (!wide) return;
    const auto all=index.search(q,index.size());
    std::vector<float> scores(index.size());
    for (const auto& hit:all) scores[hit.id]=hit.score;
    for (const auto& hit:hits)
      check(hit.id<scores.size() && std::fabs(hit.score-scores[hit.id])<=1e-4f*(1+std::fabs(scores[hit.id])),
            "wide candidate differs from full-code rescoring");
  };
  check_candidates(query.data(),fast);
  size_t overlap=0;
  for(size_t i=0;i<fast.size();++i) {
    check(fast[i].id<n && std::isfinite(fast[i].score),"invalid fast scan hit");
    for(size_t j=0;j<exact.size();++j) if(fast[i].id==exact[j].id) { ++overlap; break; }
  }
  check(overlap>=8,"fast scan recall too low");
  index.search_batch_fast(docs.data(),rows,batch_k,batch_scores.data(),batch_ids.data());
  for(size_t row=0;row<rows;++row) {
    auto row_fast=index.search_fast(docs.data()+row*d,batch_k);
    for(size_t i=0;i<batch_k;++i)
      check(batch_ids[row*batch_k+i]==row_fast[i].id && batch_scores[row*batch_k+i]==row_fast[i].score,"fast batch differs from single search");
    check_candidates(docs.data()+row*d,row_fast);
    auto row_exact=index.search(docs.data()+row*d,batch_k);
    size_t row_overlap=0;
    for(size_t i=0;i<batch_k;++i) for(size_t j=0;j<row_exact.size();++j)
      if(batch_ids[row*batch_k+i]==row_exact[j].id) { ++row_overlap; break; }
    check(row_overlap>=4,"fast batch recall too low");
  }
  auto invalid=query; invalid[0]=INFINITY;
  rejects([&]{index.search_fast(invalid.data(),k);});
  rejects([&]{index.search_fast(nullptr,k);});
  auto invalid_batch=docs; invalid_batch[0]=INFINITY;
  rejects([&]{index.search_batch_fast(invalid_batch.data(),rows,batch_k,batch_scores.data(),batch_ids.data());});
  rejects([&]{index.search_batch(invalid_batch.data(),rows,batch_k,batch_scores.data(),batch_ids.data());});
  index.build_fast_scan();
  auto again=index.search_fast(query.data(),k);
  for(size_t i=0;i<k;++i) check(again[i].id==fast[i].id && again[i].score==fast[i].score,"fast rebuild changed results");
  index.add(nullptr,0);
  check(index.has_fast_scan(),"empty add invalidated fast scan");
  index.add(docs.data(),rows);
  check(!index.has_fast_scan(),"append retained stale fast scan");
  const auto appended=index.search_fast(query.data(),k),appended_exact=index.search(query.data(),k);
  for(size_t i=0;i<k;++i)
    check(appended[i].id==appended_exact[i].id && appended[i].score==appended_exact[i].score,"fast fallback after append differs");
  index.search_batch_fast(docs.data(),rows,batch_k,batch_scores.data(),batch_ids.data());
  index.search_batch(docs.data(),rows,batch_k,batch_exact.data(),batch_ids_exact.data());
  for(size_t i=0;i<rows*batch_k;++i)
    check(batch_ids[i]==batch_ids_exact[i] && batch_scores[i]==batch_exact[i],"fast batch fallback after append differs");
  index.build_fast_scan();
  check(index.has_fast_scan(),"fast scan missing after append rebuild");
  const auto rebuilt=index.search_fast(query.data(),index.size());
  check_candidates(query.data(),rebuilt);
  check(rebuilt.size()==index.size(),"rebuilt fast scan omitted appended documents");
  check(std::any_of(rebuilt.begin(),rebuilt.end(),[&](const auto& hit){return hit.id>=n;}),"rebuilt fast scan has no appended hits");
}
void tieredq_model_tests(const std::string& prefix);
void tieredq_decode_tests();
void tieredq_neon_tests();
void tieredq_projection_tests();
void tieredq_lookup_tests();
void tieredq_search_tests();
void tieredq_fast_mode_tests();
void tieredq_additive_tests();
void tieredq_metric_tests();
void tieredq_ivf_tests();
void tieredq_ivf_router_tests();
void tieredq_emeans_tests();
void tieredq_ivf_training_tests();
void tieredq_ivf_tier_tests();
void tieredq_ivf_live_tests();
void tieredq_index_live_tests();
void tieredq_fast_fine_tests();
void tieredq_list_blocks_tests();
void tieredq_defaults_tests();
void tieredq_manifolds_tests();
int main() {
  auto dir=std::filesystem::temp_directory_path()/("tieredq_test_"+std::to_string(getpid())); std::filesystem::create_directory(dir);
  try {
    rejects([]{TieredQConfig{0,512}.validate();}); rejects([]{TieredQConfig{64,513}.validate();});
    rejects([]{TieredQConfig{64,0}.validate();}); rejects([]{TieredQConfig::target_bytes(512,UINT32_MAX);});
    rejects([]{TieredQConfig{512,512,257}.validate();});
    check(TieredQConfig::target_bytes_per_vector(512,64).code_bits==512,"byte factory mismatch");
    auto prefix=(dir/"model").string();
    reject_unsupported_format();
    tieredq_model_tests(prefix);
    tieredq_decode_tests();
    tieredq_neon_tests();
    tieredq_search_tests();
    tieredq_fast_mode_tests();
    tieredq_additive_tests();
    tieredq_metric_tests();
    tieredq_ivf_tests();
    tieredq_ivf_router_tests();
    tieredq_ivf_training_tests();
    tieredq_emeans_tests();
    tieredq_ivf_tier_tests();
    tieredq_ivf_live_tests();
    tieredq_index_live_tests();
    tieredq_fast_fine_tests();
    tieredq_list_blocks_tests();
    tieredq_defaults_tests();
    tieredq_manifolds_tests();
    fast_scan_test();
    fast_scan_test(128,4);
    tieredq_projection_tests();
    tieredq_lookup_tests();
    for (unsigned bits=1;bits<=8;++bits) wide_register_parity(bits);
    odd_budget_allocation();
    full_mode_allocation();
    for(unsigned d:{1u,7u,65u,384u,511u,512u,768u,1024u,1536u}) exercise(d,std::min(257u,d*8),d<=65,prefix);
    for(unsigned bytes:{32u,48u,64u,96u,128u}) exercise(512,bytes*8,bytes==64,prefix);
    exercise(768,512,true,prefix); exercise(768,1024,false,prefix);
    exercise(7,1,true,prefix); exercise(7,56,false,prefix);
    std::vector<float> zeros(8*7,0); auto zero=TieredQ::train(TieredQConfig{7,13,1,false},zeros.data(),8);
    TieredQIndex ties(zero,tq::TieredQIndexMode::full); ties.add(zeros.data(),8); auto tied=ties.search(zeros.data(),3);
    for(size_t i=0;i<tied.size();++i) check(tied[i].id==i && tied[i].score==0,"tie ordering failure");
    auto bad_input=zeros; bad_input[0]=INFINITY; rejects([&]{zero.encode(bad_input.data(),1);});
    rejects([&]{zero.query(bad_input.data());});
    rejects([&]{TieredQ::train(TieredQConfig{7,13,4},zeros.data(),7);});
    std::filesystem::remove_all(dir); std::cout<<"OK\n"; return 0;
  } catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; std::filesystem::remove_all(dir); return 1; }
}
