// FastFine IVF serving with external tiers in stored and input order.
#include <fstream>
#include <iterator>
#include <string>
#include "portable_normal.h"
#include "tieredq/tieredq_rows.h"
#include "tieredq_layout.h"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <unistd.h>
#include <vector>
namespace {
using namespace tq;
void require(bool condition,const char* message) { if (!condition) throw std::runtime_error(message); }
constexpr uint32_t dimensions=48,centroids=8,seed=11;
constexpr size_t rows=2003,queries=6,k=10,candidates=40,nprobe=512;
constexpr uint32_t prefix_bits=48,total_bits=192;

std::vector<float> clustered_rows(size_t count,uint32_t noise_seed) {
  constexpr uint32_t center_seed=5;
  constexpr float decay=4,spread=3;
  std::mt19937 center_random(center_seed),random(noise_seed); PortableNormal normal;
  std::vector<float> centers(centroids*dimensions);
  for (auto& value:centers) value=spread*normal(center_random);
  std::vector<float> data(count*dimensions);
  for (size_t i=0;i<count;++i) for (uint32_t j=0;j<dimensions;++j)
    data[i*dimensions+j]=centers[(i%centroids)*dimensions+j]+normal(random)*std::exp(-decay*float(j)/dimensions);
  return data;
}
TieredQ train(const std::vector<float>& data,uint32_t code_bits,TieredQMetric metric,
              TieredQIndexMode mode=TieredQIndexMode::fast) {
  auto config=TieredQConfig::target_code_bits(dimensions,code_bits);
  config.num_centroids=centroids; config.metric=metric; config.target_mode=mode; config.max_tier_bits=8;
  return TieredQ::train(config,data.data(),rows,seed);
}
TieredQIVFIndex built(const TieredQ& codec,const std::vector<float>& data) {
  TieredQIVFIndex index(codec);
  index.build(data.data(),rows);
  return index;
}

// Narrow and additive models scan lookup rows directly. Wide models rejoin lookup prefixes and fine rows.
void document_rows_test(uint32_t code_bits,TieredQIndexMode mode) {
  const auto data=clustered_rows(rows,seed);
  const auto codec=train(data,code_bits,TieredQMetric::inner_product,mode);
  const auto index=built(codec,data);
  const auto expected=codec.encode(data.data(),rows);
  const auto documents=index.id_documents();
  std::vector<uint8_t> recovered(expected.size());
  index.document_rows(documents.data(),rows,recovered.data());
  const size_t stride=codec.bytes_per_vector(),code_bytes=codec.code_bytes();
  const tq::tieredq_detail::Layout layout{code_bytes};
  double factor_err=0,factor_scale=0,corr_err=0,corr_scale=0;
  for (size_t i=0;i<rows;++i) {
    const uint8_t* a=recovered.data()+i*stride,*b=expected.data()+i*stride;
    require(std::equal(a,a+code_bytes+1,b),"IVF document row codes or centroid differ from the encoded payload");
    factor_err+=std::fabs(layout.factor(a)-layout.factor(b));
    factor_scale+=std::fabs(layout.factor(b));
    corr_err+=std::fabs(layout.correction(a)-layout.correction(b));
    corr_scale+=std::fabs(layout.correction(b));
  }
  require(factor_err<=0.02*factor_scale+1e-2*double(rows) && corr_err<=0.02*corr_scale+1e-2*double(rows),
          "IVF document row compact metadata drifts from the encoded payload");
}

float exact(TieredQMetric metric,const float* q,const float* x) {
  double dot=0,qq=0,xx=0,distance=0;
  for (uint32_t j=0;j<dimensions;++j) {
    dot+=double(q[j])*x[j]; qq+=double(q[j])*q[j]; xx+=double(x[j])*x[j]; distance+=(double(q[j])-x[j])*(q[j]-x[j]);
  }
  if (metric==TieredQMetric::cosine) return float(dot/std::sqrt(qq*xx));
  return float(metric==TieredQMetric::l2 ? -distance : dot);
}
std::vector<std::vector<TieredQHit>> answers(const TieredQIVFIndex& index,const std::vector<float>& probes) {
  std::vector<std::vector<TieredQHit>> out;
  for (size_t q=0;q<queries;++q) out.push_back(index.search(probes.data()+q*dimensions,k,nprobe,{},{},candidates));
  return out;
}
bool same(const std::vector<std::vector<TieredQHit>>& a,const std::vector<std::vector<TieredQHit>>& b) {
  if (a.size()!=b.size()) return false;
  for (size_t q=0;q<a.size();++q) {
    if (a[q].size()!=b[q].size()) return false;
    for (size_t i=0;i<a[q].size();++i) if (a[q][i].id!=b[q][i].id || a[q][i].score!=b[q][i].score) return false;
  }
  return true;
}

// The shared model's prefix has to shortlist about as well as a model trained at the prefix width: its row metadata must
// fit the prefix reconstruction, not the full code (which lost up to 6 points of coverage at the default depth).
void prefix_coverage_test(TieredQMetric metric,uint32_t manifolds) {
  constexpr size_t probes_count=200,shortlist=15;
  constexpr double max_loss=0.02;
  const auto data=clustered_rows(rows,seed),probes=clustered_rows(probes_count,seed+1);
  auto shared_config=TieredQConfig::target_code_bits(dimensions,8*dimensions);
  shared_config.metric=metric; shared_config.manifolds=manifolds;
  auto nested=TieredQIVFIndex::with_external_tier(TieredQ::train(shared_config,data.data(),rows,seed),0,seed,prefix_bits);
  nested.build(data.data(),rows);
  // The nibble cap keeps the standalone model to one pass, as the prefix scan is; wider tiers would rescore.
  constexpr uint32_t nibble_bits=4;
  auto narrow_config=TieredQConfig::target_code_bits(dimensions,prefix_bits);
  narrow_config.num_centroids=centroids; narrow_config.metric=metric; narrow_config.max_tier_bits=nibble_bits;
  narrow_config.max_scan_bits=nibble_bits;
  const auto narrow=built(TieredQ::train(narrow_config,data.data(),rows,seed),data);
  std::vector<float> scores(probes_count*shortlist);
  std::vector<uint32_t> ids(probes_count*shortlist);
  auto coverage=[&] {
    size_t hits=0;
    for (size_t q=0;q<probes_count;++q) {
      std::vector<float> truth(rows);
      for (size_t i=0;i<rows;++i) truth[i]=exact(metric,probes.data()+q*dimensions,data.data()+i*dimensions);
      std::vector<uint32_t> order(rows); std::iota(order.begin(),order.end(),0u);
      std::partial_sort(order.begin(),order.begin()+k,order.end(),[&](uint32_t a,uint32_t b) { return truth[a]>truth[b]; });
      const auto* found=ids.data()+q*shortlist;
      for (size_t i=0;i<k;++i) hits+=std::find(found,found+shortlist,order[i])!=found+shortlist;
    }
    return double(hits)/double(probes_count*k);
  };
  nested.candidates_batch(probes.data(),probes_count,shortlist,nprobe,scores.data(),ids.data());
  const double shared=coverage();
  narrow.search_batch(probes.data(),probes_count,shortlist,nprobe,scores.data(),ids.data());
  const double standalone=coverage();
  std::cout<<"  prefix coverage, "<<manifolds<<" manifolds: shared "<<shared<<", standalone "<<standalone<<'\n';
  require(shared>=standalone-max_loss,"nested prefix shortlists worse than a standalone model of its width");
}

// SQ8 codes of data (per-dimension min/max, 255 steps) with their scales and offsets: decoded = code * scale + offset.
struct SQ8 { std::vector<uint8_t> codes; std::vector<float> scales,offsets; };
SQ8 sq8(const std::vector<float>& data) {
  SQ8 out; out.codes.resize(rows*dimensions); out.scales.resize(dimensions); out.offsets.resize(dimensions);
  for (uint32_t j=0;j<dimensions;++j) {
    float low=data[j],high=data[j];
    for (size_t i=0;i<rows;++i) { low=std::min(low,data[i*dimensions+j]); high=std::max(high,data[i*dimensions+j]); }
    out.scales[j]=std::max(high-low,1e-6f)/255; out.offsets[j]=low+128*out.scales[j];
    for (size_t i=0;i<rows;++i)
      out.codes[i*dimensions+j]=uint8_t(int8_t(std::lround((data[i*dimensions+j]-out.offsets[j])/out.scales[j])));
  }
  return out;
}

template<class F>
void rejects(F action,const char* message) {
  try { action(); } catch (const std::runtime_error&) { return; }
  throw std::runtime_error(message);
}

std::vector<uint8_t> file_bytes(const std::string& path) {
  std::ifstream file(path,std::ios::binary);
  require(bool(file),"cannot open tier file");
  return {std::istreambuf_iterator<char>(file),std::istreambuf_iterator<char>()};
}

void exact_stage_test(TieredQIVFIndex& index,TieredQMetric metric,const std::vector<float>& data,
                      const std::vector<float>& probes,const std::vector<uint32_t>& found) {
  const auto store=sq8(data);
  auto exact_rows=std::make_shared<TieredQSQ8Rows>(std::make_shared<TieredQMemoryRows>(store.codes,dimensions),
                                                   store.scales,store.offsets);
  std::vector<float> decoded(rows*dimensions);
  std::vector<uint32_t> all(rows); std::iota(all.begin(),all.end(),0);
  exact_rows->decode(all.data(),rows,decoded.data());

  rejects([&] { index.attach_exact(exact_rows,0); },"zero finalists accepted");
  index.attach_exact(exact_rows,candidates);
  require(index.has_exact() && index.finals()==candidates,"exact stage not attached");
  for (size_t q=0;q<queries;++q) {
    const float* query=probes.data()+q*dimensions;
    const auto hits=index.search(query,k,nprobe,{},{},candidates);
    std::vector<TieredQHit> scanned;
    for (size_t i=0;i<candidates;++i) {
      const auto id=found[q*candidates+i];
      scanned.emplace_back().id=id;
    }
    for (auto& hit:scanned) hit.score=exact(metric,query,decoded.data()+size_t(hit.id)*dimensions);
    std::stable_sort(scanned.begin(),scanned.end(),[](const TieredQHit& a,const TieredQHit& b) {
      return a.score!=b.score ? a.score>b.score : a.id<b.id;
    });
    require(hits.size()==std::min(k,scanned.size()),"exact stage returned the wrong hit count");
    for (size_t i=0;i<hits.size();++i) {
      require(hits[i].id==scanned[i].id,"exact stage hits differ from the exact ranking of the candidates");
      require(std::abs(hits[i].score-scanned[i].score)<=1e-4f*std::max(1.f,std::abs(scanned[i].score)),
              "exact stage scores differ from the exact metric");
    }
  }
  const auto single=answers(index,probes);
  std::vector<float> scores(queries*k); std::vector<uint32_t> ids(queries*k);
  index.search_batch(probes.data(),queries,k,nprobe,scores.data(),ids.data(),{},{},candidates);
  for (size_t q=0;q<queries;++q) for (size_t i=0;i<single[q].size();++i)
    require(ids[q*k+i]==single[q][i].id && scores[q*k+i]==single[q][i].score,"exact stage batch differs from search");

  index.attach_exact(nullptr,0);
  require(!index.has_exact(),"exact stage still attached");
}

void serving_test(TieredQMetric metric,TieredQTierRows layout,uint32_t manifolds,uint32_t lists) {
  const auto data=clustered_rows(rows,seed),probes=clustered_rows(queries,seed+1);
  const TieredQIVFIndex::RowLoader loader=[&](const uint32_t* ids,size_t count,float* out) {
    for (size_t i=0;i<count;++i) std::copy_n(data.data()+size_t(ids[i])*dimensions,dimensions,out+i*dimensions);
  };
  auto config=TieredQConfig::target_code_bits(dimensions,total_bits);
  config.metric=metric; config.manifolds=manifolds;
  const auto codec=TieredQ::train(config,data.data(),rows,seed);
  const auto unbuilt=[&](uint32_t prefix) {
    return TieredQIVFIndex::with_external_tier(codec,lists,seed,prefix,layout);
  };
  auto index=unbuilt(prefix_bits);
  index.build(loader,rows);
  require(index.codec().manifolds()==manifolds && index.tier_rows()==layout,"unexpected external-tier model");
  const auto path=(std::filesystem::temp_directory_path()/("tieredq_tier_"+std::to_string(getpid()))).string();
  index.write_tier(path,loader);
  index.attach_tier(std::make_shared<TieredQFileRows>(path));
  const auto expected=answers(index,probes);
  for (const auto& hits:expected) require(hits.size()==k,"missing nested hits");
  // Searches over a stored tier keep no id map: the first rescore_batch() still has to build it.
  {
    const auto mapped=index;
    const auto before=mapped.storage_bytes();
    const std::vector<uint8_t> tier_row(mapped.tier_bytes_per_vector());
    const uint32_t id=0; float score; uint32_t ranked;
    mapped.rescore_batch(probes.data(),1,&id,1,tier_row.data(),1,&score,&ranked);
    require(mapped.storage_bytes()-before>=rows*2*sizeof(uint32_t),"stored tier search allocated a document map");
  }

  const auto payload=index.serialize();
  auto loaded=TieredQIVFIndex::deserialize(payload);
  require(loaded.serialize()==payload && loaded.tier_rows()==layout && loaded.tier_path()==path && loaded.has_tier(),"external-tier round trip failed");
  index.save(path+".index");
  require(TieredQIVFIndex::load(path+".index").serialize()==payload,"external-tier file round trip failed");
  // Files of the removed nested class: version, tier layout, then its IVF.
  for (const uint8_t version:{2,3,4}) {
    const std::vector<uint8_t> retired{version,0,0,0,1,0,0,0,9,9,9,9};
    std::ofstream(path+".index",std::ios::binary).write(reinterpret_cast<const char*>(retired.data()),retired.size());
    const auto diagnosed=[&](auto load) {
      try { load(); } catch (const std::runtime_error& error) {
        return std::string(error.what()).find("rebuild the index")!=std::string::npos;
      }
      return false;
    };
    require(diagnosed([&] { TieredQIVFIndex::deserialize(retired); }) &&
            diagnosed([&] { TieredQIVFIndex::load(path+".index"); }),"missing retired nested version diagnostic");
  }
  std::filesystem::remove(path+".index");
  for (auto reads:{TieredQFileReads::cached,TieredQFileReads::direct}) for (size_t depth:{1,8}) {
    loaded.attach_tier(std::make_shared<TieredQFileRows>(path,reads,depth));
    require(same(answers(loaded,probes),expected),"restored file tier differs");
  }
  if (manifolds==1) {
    // Error-path hygiene for concurrent (io_uring) file reads: a truncated file failing mid-batch must cancel/drain
    // every in-flight read cleanly so subsequent concurrent reads on the same thread see no stale CQEs.
    const std::string bad_path=path+".trunc";
    std::filesystem::copy_file(path,bad_path,std::filesystem::copy_options::overwrite_existing);
    TieredQFileRows bad_rows(bad_path,TieredQFileReads::cached,8);
    std::filesystem::resize_file(bad_path,TieredQFileRows::data_alignment+bad_rows.row_bytes());
    std::vector<uint32_t> batch_ids(std::min<size_t>(rows,16));
    std::iota(batch_ids.begin(),batch_ids.end(),0u);
    std::vector<uint8_t> scratch(batch_ids.size()*bad_rows.row_bytes());
    bool threw=false;
    try {
      bad_rows.read(batch_ids.data(),batch_ids.size(),scratch.data());
    } catch (const std::runtime_error&) {
      threw=true;
    }
    std::filesystem::remove(bad_path);
    require(threw,"truncated concurrent file read did not throw");
    // Immediately reuse the same thread's io_uring ring on the valid file and confirm exact bytes.
    TieredQFileRows good_rows(path,TieredQFileReads::cached,8);
    std::vector<uint8_t> expected_bytes(batch_ids.size()*good_rows.row_bytes());
    TieredQFileRows serial_rows(path,TieredQFileReads::cached,1);
    serial_rows.read(batch_ids.data(),batch_ids.size(),expected_bytes.data());
    good_rows.read(batch_ids.data(),batch_ids.size(),scratch.data());
    require(scratch==expected_bytes,"stale CQE or corrupted bytes after concurrent read failure");
  }
  if (manifolds==1) {
    const auto single_path=path+".single";
    auto streamed=unbuilt(prefix_bits);
    streamed.build(loader,rows,single_path);
    require(file_bytes(path)==file_bytes(single_path),"single-pass tier bytes differ");
    streamed.attach_tier(std::make_shared<TieredQFileRows>(single_path));
    require(same(answers(streamed,probes),expected),"single-pass search differs");
    std::filesystem::remove(single_path);
  }
  std::filesystem::remove(path);

  index.attach_tier(index.build_tier(loader));
  require(same(answers(index,probes),expected),"stored memory tier differs");
  const size_t stride=index.tier_bytes_per_vector();
  std::vector<uint8_t> tier(rows*stride);
  index.encode_tier(data.data(),0,rows,tier.data());
  std::vector<float> scores(queries*k),prefix_scores(queries*candidates),rescored(queries*k);
  std::vector<uint32_t> ids(queries*k),found(queries*candidates),ranked(queries*k);
  index.search_batch(probes.data(),queries,k,nprobe,scores.data(),ids.data(),{},{},candidates);
  index.candidates_batch(probes.data(),queries,candidates,nprobe,prefix_scores.data(),found.data());
  std::vector<uint8_t> gathered(found.size()*stride);
  for (size_t i=0;i<found.size();++i) {
    require(found[i]<rows,"invalid prefix candidate");
    std::copy_n(tier.data()+found[i]*stride,stride,gathered.data()+i*stride);
  }
  index.rescore_batch(probes.data(),queries,found.data(),candidates,gathered.data(),k,rescored.data(),ranked.data());
  require(ids==ranked && scores==rescored,"external candidate rescoring differs");
  if (manifolds>1) {
    const auto& model=index.codec();
    const auto first=model.nearest_manifold(data.data()+found.front()*dimensions);
    require(std::any_of(found.begin(),found.end(),[&](uint32_t id) {
      return model.nearest_manifold(data.data()+id*dimensions)!=first;
    }),"candidate batches cover only one manifold");
    std::vector<uint32_t> pool(rows);
    std::vector<float> weights(rows);
    index.candidates_batch(probes.data(),1,rows,nprobe,weights.data(),pool.data());
    std::sort(pool.begin(),pool.end());
    for (size_t i=0;i<rows;++i) require(pool[i]==i,"global scan missed or duplicated a manifold row");
  }
  index.attach_tier(std::make_shared<TieredQMemoryRows>(std::move(tier),stride),TieredQTierOrder::input);
  require(same(answers(index,probes),expected),"input-order memory tier differs");
  exact_stage_test(index,metric,data,probes,found);

  if (metric==TieredQMetric::inner_product && manifolds==1) {
    rejects([&] { index.attach_tier(nullptr); },"null tier accepted");
    rejects([&] { TieredQIVFIndex(codec).tier_bytes_per_vector(); },"an inline index has tier rows");
    auto rebuilt=index;
    rebuilt.build(loader,rows);
    require(!rebuilt.has_tier() && !rebuilt.has_exact() && index.has_tier(),"a rebuild keeps the old tier");
    rejects([&] { rebuilt.search(probes.data(),k,nprobe); },"searched without its tier");
    rejects([&] { index.attach_tier(std::make_shared<TieredQMemoryRows>(std::vector<uint8_t>(rows),1)); },
            "wrong tier width accepted");
    rejects([&] { index.attach_tier(std::make_shared<TieredQMemoryRows>(std::vector<uint8_t>(stride),stride)); },
            "wrong tier count accepted");
    rejects([&] { index.search(probes.data(),k,nprobe,{},{},k-1); },"too few candidates accepted");
    found[0]=rows;
    rejects([&] { index.rescore_batch(probes.data(),1,found.data(),candidates,gathered.data(),k,rescored.data(),ranked.data()); },
            "out-of-range candidate accepted");
    for (auto bits:{total_bits,total_bits+1}) {
      rejects([&] { unbuilt(bits); },"invalid prefix budget accepted");
    }
  }
}
} // namespace

void tieredq_ivf_tier_tests() {
  constexpr uint32_t narrow_bits=48,additive_bits=144,wide_bits=288;
  document_rows_test(narrow_bits,TieredQIndexMode::fast);
  document_rows_test(additive_bits,TieredQIndexMode::fast);
  document_rows_test(wide_bits,TieredQIndexMode::fast);
  document_rows_test(wide_bits,TieredQIndexMode::full);
  for (auto metric:{TieredQMetric::inner_product,TieredQMetric::cosine,TieredQMetric::l2}) {
    for (auto layout:{TieredQTierRows::suffix,TieredQTierRows::prefix_and_suffix})
      serving_test(metric,layout,1,16);
    for (uint32_t lists:{0u,32u}) serving_test(metric,TieredQTierRows::suffix,2,lists);
  }
  for (auto metric:{TieredQMetric::inner_product,TieredQMetric::cosine,TieredQMetric::l2})
    for (uint32_t manifolds:{1u,2u}) prefix_coverage_test(metric,manifolds);
  std::cout<<"nested IVF tests passed\n";
}
