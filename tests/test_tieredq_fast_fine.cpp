// Fast mode with fine tiers (#26): refined prefix books, the automatic policy, model round trips, exact rescoring of
// the scanned prefix candidates at every prefix width, batch/single agreement, rejected targets and indexes, the
// flat and IVF indexes' and fast blocks' agreement, and persistence.
#include "tieredq/tieredq.h"
#include "portable_normal.h"
#include "tieredq_fast_fine.h"
#include "tieredq_train_codebook.h"
#include "tieredq_train_codebook_data.h"
#include "tieredq_lookup_layout.h"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <unistd.h>
#include <vector>
namespace {
void require(bool condition,const char* message) { if (!condition) throw std::runtime_error(message); }

constexpr uint32_t widest_fast_bits=12,dimensions=64,centroids=4;
constexpr size_t rows=2048,queries=16,k=10;
constexpr double score_tolerance=1e-4;

// Every refined level lies inside its prefix level's nearest-level cell, sorted and cell major.
void refined_book_test() {
  for (unsigned width=tq::tieredq_detail::min_fine_prefix_bits;width<=tq::tieredq_detail::widest_code_bits;++width) {
    const auto& prefix=tq::tieredq_detail::gaussian_codebooks()[width];
    for (unsigned fine=1;width+fine<=widest_fast_bits;++fine) {
      const auto book=tq::tieredq_detail::refined_prefix_codebook(prefix,fine);
      require(book.size()==prefix.size()<<fine,"refined book size");
      require(std::is_sorted(book.begin(),book.end()),"refined book is not sorted");
      for (size_t code=0;code<book.size();++code) {
        const size_t cell=code>>fine;
        const double lo=cell ? (prefix[cell-1]+double(prefix[cell]))/2 : -INFINITY;
        const double hi=cell+1<prefix.size() ? (prefix[cell]+double(prefix[cell+1]))/2 : INFINITY;
        require(book[code]>=lo && book[code]<=hi,"refined level leaves its prefix cell");
      }
    }
  }
}

// Rows whose spectrum decays by `decay` per dimension; steep decays allocate codes wider than the prefix.
constexpr double steep_decay=0.9;
std::vector<float> decaying_rows(size_t count,std::mt19937& random,double decay=steep_decay) {
  std::normal_distribution<float> normal;
  std::vector<float> data(count*dimensions);
  for (size_t i=0;i<count;++i) for (uint32_t j=0;j<dimensions;++j) data[i*dimensions+j]=float(normal(random)*std::pow(decay,j));
  return data;
}
tq::TieredQ train(const std::vector<float>& data,uint32_t bits_per_dim,bool fine,
                  tq::TieredQIndexMode target=tq::TieredQIndexMode::fast,tq::TieredQMetric metric=tq::TieredQMetric::inner_product) {
  tq::TieredQConfig config{dimensions,bits_per_dim*dimensions,centroids};
  const uint32_t scan_bits=target==tq::TieredQIndexMode::fast && metric!=tq::TieredQMetric::l2 && bits_per_dim<8 ? bits_per_dim : 0;
  config.max_scan_bits=scan_bits;
  config.max_tier_bits=fine ? 12 : (scan_bits ? scan_bits : 8);
  config.target_mode=target; config.metric=metric;
  // Fine tiers need the 1.5 power's wide top ranks; these rows vary in norm and would default to 0.5 (#76).
  if (metric==tq::TieredQMetric::inner_product) config.allocation_power=1.5;
  return tq::TieredQ::train(config,data.data(),rows);
}
uint32_t widest(const tq::TieredQ& codec) {
  uint32_t out=0;
  for (const auto& t:codec.tiers()) out=std::max(out,t.bits);
  return out;
}

void explicit_prefix_test() {
  const std::vector<tq::TieredQTier> tiers={{0,32,8,0,0},{32,16,6,0,256},{48,16,4,0,352}};
  const auto& books=tq::tieredq_detail::gaussian_codebooks();
  const std::vector<std::vector<float>> levels(books.begin(),books.end());
  const std::vector<float> sigma(dimensions,1.f);
  const auto config=tq::TieredQConfig::target_code_bits(dimensions,416);
  using tq::tieredq_detail::FastFine;
  for (uint32_t target:{dimensions,dimensions*3/2}) {
    const auto widths=FastFine::plan_split_prefix(tiers,levels,sigma,config,false,target);
    require(widths.size()==tiers.size(),"missing explicit prefix plan");
    uint32_t used=0;
    for (size_t i=0;i<tiers.size();++i) {
      const auto width=widths[i];
      require(width==0 || width==1 || width==2 || width==4,"unsupported prefix width");
      require(!width || !i || widths[i-1],"gap in active prefix tiers");
      used+=tiers[i].dimensions*width;
    }
    require(used>0 && used<=target,"explicit prefix outside budget");
    size_t fine_bytes=0;
    FastFine::layout_per_tier(tiers,widths,fine_bytes);
    require(fine_bytes>0,"explicit prefix left no fine bytes");
  }
}

void tiny_wide_test() {
  constexpr uint32_t d=8;
  std::mt19937 random(48);
  std::normal_distribution<float> normal;
  std::vector<float> data(257*d);
  for (auto& value:data) value=normal(random);
  tq::TieredQConfig config{d,48,4};
  config.max_tier_bits=8;
  const auto model=tq::TieredQ::train(config,data.data(),257);
  require(widest(model)>4,
          "tiny wide model skipped the nibble split");
  tq::TieredQIndex index(model,tq::TieredQIndexMode::fast);
  index.add(data.data(),257);
  const auto hits=index.search(data.data(),k);
  require(index.has_fast_scan() && hits.size()==k,"tiny wide search failed");
  const auto path=std::filesystem::temp_directory_path()/("tieredq-tiny-"+std::to_string(getpid()));
  index.save(path.string());
  const auto loaded=tq::TieredQIndex::load(path.string());
  std::filesystem::remove(path);
  const auto again=loaded.search(data.data(),k);
  require(again.size()==k,"tiny wide reload lost hits");
  for (size_t i=0;i<k;++i)
    require(again[i].id==hits[i].id && again[i].score==hits[i].score,"tiny wide reload changed hits");
}

void policy_test() {
  std::mt19937 random(26);
  const auto steep=decaying_rows(rows,random);
  for (uint32_t bits_per_dim=tq::tieredq_detail::min_fine_prefix_bits;bits_per_dim<=tq::tieredq_detail::widest_code_bits;++bits_per_dim) {
    const auto codec=train(steep,bits_per_dim,true);
    require(codec.fast_prefix_bits()==bits_per_dim && widest(codec)>bits_per_dim,"training skipped fine tiers");
    const auto off=train(steep,bits_per_dim,false);
    require(!off.fast_prefix_bits() && widest(off)<=bits_per_dim,"fine tiers switched off were added");
    const auto restored=tq::TieredQ::deserialize(codec.serialize());
    require(restored.fast_prefix_bits()==codec.fast_prefix_bits() && restored.serialize()==codec.serialize(),
            "fine-tier model round trip");
  }
  for (auto target:{tq::TieredQIndexMode::fast,tq::TieredQIndexMode::full}) {
    const auto model=train(steep,6,false,target);
    tq::TieredQIndex index(model,tq::TieredQIndexMode::fast);
    index.add(steep.data(),rows);
    require(!model.fast_prefix_bits() && widest(model)>4 && index.has_fast_scan() && index.search(steep.data(),k).size()==k,
            "wide model without trained fine tiers skipped FastFine");
  }
  const auto exact=train(steep,tq::tieredq_detail::widest_code_bits,true,tq::TieredQIndexMode::full);
  require(exact.fast_prefix_bits()==tq::tieredq_detail::widest_code_bits && widest(exact)>tq::tieredq_detail::widest_code_bits,
          "full-target training skipped fine tiers");
  require(!train(steep,tq::tieredq_detail::widest_code_bits,false,tq::TieredQIndexMode::full).fast_prefix_bits(),
          "full-target fine tiers switched off were added");
  for (auto target:{tq::TieredQIndexMode::fast,tq::TieredQIndexMode::full}) {
    const auto l2=train(steep,tq::tieredq_detail::widest_code_bits,true,target,tq::TieredQMetric::l2);
    require(l2.fast_prefix_bits()==tq::tieredq_detail::widest_code_bits && widest(l2)>tq::tieredq_detail::widest_code_bits,
            "L2 training skipped fine tiers");
    require(!train(steep,tq::tieredq_detail::widest_code_bits,false,target,tq::TieredQMetric::l2).fast_prefix_bits(),
            "L2 fine tiers switched off were added");
  }
}

// IVF over a fine-tier model: probing every list scans and rescores like the flat index, so its hits equal the flat
// index's; single, batched and prepared-weight searches agree, and the index round-trips through bytes and files.
void ivf_test(const tq::TieredQ& codec,const std::vector<float>& data,const std::vector<float>& probe,
              const std::vector<float>& flat_scores,const std::vector<uint32_t>& flat_ids) {
  for (const uint32_t lists:{0u,8u}) {
    tq::TieredQIVFIndex ivf(codec,lists); ivf.build(data.data(),rows);
    std::vector<float> scores(queries*k); std::vector<uint32_t> ids(queries*k);
    ivf.search_batch(probe.data(),queries,k,ivf.lists(),scores.data(),ids.data());
    require(ids==flat_ids && scores==flat_scores,"fine-tier IVF full probe differs from the flat index");
    const auto weights=codec.query_weights(probe.data(),queries);
    std::vector<float> prepared_scores(queries*k); std::vector<uint32_t> prepared_ids(queries*k);
    ivf.search_batch(probe.data(),weights.data(),queries,k,ivf.lists(),prepared_scores.data(),prepared_ids.data());
    for (size_t q=0;q<queries;++q) {
      const auto hits=ivf.search(probe.data()+q*dimensions,k,ivf.lists());
      require(hits.size()==k,"fine-tier IVF single search size");
      for (size_t i=0;i<k;++i) {
        require(hits[i].id==ids[q*k+i] && hits[i].score==scores[q*k+i],"fine-tier IVF single and batch differ");
        require(std::fabs(hits[i].score-prepared_scores[q*k+i])<=score_tolerance*(1+std::fabs(hits[i].score)),
                "fine-tier IVF prepared-weight scores differ");
      }
    }
    std::vector<float> partial_scores(queries*k); std::vector<uint32_t> partial_ids(queries*k);
    ivf.search_batch(probe.data(),queries,k,1,partial_scores.data(),partial_ids.data());
    for (size_t q=0;q<queries;++q) for (size_t i=1;i<k;++i)
      require(partial_scores[q*k+i]<=partial_scores[q*k+i-1],"fine-tier IVF partial probe is not sorted");
    const auto round_trip=tq::TieredQIVFIndex::deserialize(ivf.serialize());
    const auto path=std::filesystem::temp_directory_path()/("tieredq-ivf-fine-"+std::to_string(getpid()));
    ivf.save(path.string());
    const auto loaded=tq::TieredQIVFIndex::load(path.string());
    std::filesystem::remove(path);
    for (const auto* reloaded:{&round_trip,&loaded}) {
      std::vector<float> again_scores(queries*k); std::vector<uint32_t> again_ids(queries*k);
      reloaded->search_batch(probe.data(),queries,k,ivf.lists(),again_scores.data(),again_ids.data());
      require(again_ids==ids && again_scores==scores,"fine-tier IVF changed hits on reload");
    }
  }
}

// prefix_bits sets an inline split, candidates its shortlist: a full shortlist returns the full code's top k at any
// prefix, longer shortlists never lose agreement with it, and the split and its hits survive a reload.
void inline_split_test(uint32_t manifolds) {
  constexpr uint32_t bits_per_dim=8,lists=8;
  std::mt19937 random(54);
  const auto data=decaying_rows(rows,random,0.95),probe=decaying_rows(queries,random,0.95);
  tq::TieredQConfig config{dimensions,bits_per_dim*dimensions,centroids};
  config.manifolds=manifolds; config.allocation_power=1.5;
  const auto codec=tq::TieredQ::train(config,data.data(),rows,0);
  const auto run=[&](const tq::TieredQIVFIndex& index,size_t candidates) {
    std::vector<float> scores(queries*k); std::vector<uint32_t> ids(queries*k);
    index.search_batch(probe.data(),queries,k,index.lists(),scores.data(),ids.data(),{},{},candidates);
    const auto single=index.search(probe.data(),k,index.lists(),{},{},candidates);
    for (size_t i=0;i<k;++i)
      require(single[i].id==ids[i] && std::fabs(single[i].score-scores[i])<=score_tolerance*(1+std::fabs(scores[i])),
              "split IVF single and batch differ");
    return ids;
  };
  std::vector<uint32_t> exact;
  for (const uint32_t prefix_bits:{dimensions,2*dimensions}) {
    tq::TieredQIVFIndex index(codec,lists,0,prefix_bits); index.build(data.data(),rows);
    const auto full=run(index,rows);
    if (exact.empty()) exact=full;
    require(full==exact,"a full shortlist depends on the prefix");
    size_t previous=0;
    for (const size_t candidates:{k,4*k,16*k}) {
      const auto ids=run(index,candidates);
      size_t agree=0;
      for (size_t q=0;q<queries;++q) for (size_t i=q*k;i<(q+1)*k;++i)
        agree+=size_t(std::count(exact.begin()+q*k,exact.begin()+(q+1)*k,ids[i]));
      require(agree>=previous,"a longer shortlist lost neighbours");
      previous=agree;
    }
    require(previous>=queries*k*95/100,"split IVF shortlists miss the full code's neighbours");
    const auto loaded=tq::TieredQIVFIndex::deserialize(index.serialize());
    require(run(loaded,4*k)==run(index,4*k),"custom inline split changed hits on reload");
    bool rejected=false;
    try { (void)run(index,k-1); } catch (const std::exception&) { rejected=true; }
    require(rejected,"fewer candidates than k accepted");
  }
  bool rejected=false;
  try { tq::TieredQIVFIndex index(codec,lists,0,2*bits_per_dim*dimensions); index.build(data.data(),rows); }
  catch (const std::exception&) { rejected=true; }
  require(rejected,"a prefix as wide as the code was accepted");
}

// Split IVF files written before #54 shared the full code's metadata with the prefix scan. Loading refits the prefix
// rows from the stored codes: hits whose candidates cover every row keep their scores, and the upgraded index persists.
// tests/data files hold u64 index bytes, the index, then the old build's ids and scores for these queries.
void legacy_split_test(const std::string& file) {
  constexpr uint32_t file_dimensions=32,query_seed=55;
  constexpr size_t file_rows=128,file_queries=8;
  constexpr double query_decay=0.85;
  std::ifstream in(std::string(TIEREDQ_TEST_DATA)+"/"+file,std::ios::binary);
  uint64_t length=0;
  in.read(reinterpret_cast<char*>(&length),sizeof length);
  require(bool(in),"missing legacy split fixture");
  std::vector<uint8_t> bytes(length);
  std::vector<uint32_t> old_ids(file_queries*k); std::vector<float> old_scores(file_queries*k);
  in.read(reinterpret_cast<char*>(bytes.data()),std::streamsize(length));
  in.read(reinterpret_cast<char*>(old_ids.data()),std::streamsize(old_ids.size()*sizeof(uint32_t)));
  in.read(reinterpret_cast<char*>(old_scores.data()),std::streamsize(old_scores.size()*sizeof(float)));
  require(bool(in),"truncated legacy split fixture");
  std::mt19937 random(query_seed); PortableNormal normal;
  std::vector<float> probe(file_queries*file_dimensions);
  for (size_t i=0;i<probe.size();++i) probe[i]=float(normal(random)*std::pow(query_decay,i%file_dimensions));

  const auto index=tq::TieredQIVFIndex::deserialize(bytes);
  require(index.size()==file_rows,"legacy split index changed its row count");
  const auto check=[&](const tq::TieredQIVFIndex& loaded) {
    std::vector<uint32_t> ids(file_queries*k); std::vector<float> scores(file_queries*k);
    loaded.search_batch(probe.data(),file_queries,k,loaded.lists(),scores.data(),ids.data());
    require(ids==old_ids,"legacy split index changed its hits");
    for (size_t i=0;i<scores.size();++i)
      require(std::fabs(scores[i]-old_scores[i])<=score_tolerance*(1+std::fabs(old_scores[i])),"legacy split index changed its scores");
  };
  check(index);
  const auto upgraded=index.serialize();
  require(upgraded.size()>=bytes.size()+file_rows*tq::tieredq_detail::FastFine::full_metadata_bytes,
          "legacy split index kept the shared metadata");
  const auto reloaded=tq::TieredQIVFIndex::deserialize(upgraded);
  check(reloaded);
  require(reloaded.serialize()==upgraded,"upgraded split index does not round-trip");
}

// Fine-tier fast search of a fast target (per-tier prefix scan) or a full target (nibble prefix scan): batch equals single
// search, rescored scores equal the full-width codes' exact scores, and the index round-trips.
void rescoring_test(uint32_t bits_per_dim,tq::TieredQIndexMode target,tq::TieredQMetric metric=tq::TieredQMetric::inner_product) {
  std::mt19937 random(26);
  const auto data=decaying_rows(rows,random),probe=decaying_rows(queries,random);
  const auto codec=train(data,bits_per_dim,true,target,metric);
  const uint32_t prefix=codec.config().max_scan_bits ? codec.config().max_scan_bits : 8;
  require(codec.fast_prefix_bits()==prefix && widest(codec)>prefix+(metric==tq::TieredQMetric::l2 ? 0u : 2u),
          "fixture allocates no fine tier past its prefix");
  require(codec.config().code_bits<=bits_per_dim*dimensions,"fine-tier model exceeds its code budget");

  tq::TieredQIndex fast(codec),full(codec,tq::TieredQIndexMode::full);
  fast.add(data.data(),rows); full.add(data.data(),rows);
  std::vector<float> batch_scores(queries*k); std::vector<uint32_t> batch_ids(queries*k);
  fast.search_batch(probe.data(),queries,k,batch_scores.data(),batch_ids.data());
  size_t agree=0;
  for (size_t q=0;q<queries;++q) {
    const auto hits=fast.search(probe.data()+q*dimensions,k);
    const auto exact=full.search(probe.data()+q*dimensions,full.size());
    require(hits.size()==k,"fine-tier fast search returned too few hits");
    for (size_t i=0;i<k;++i) {
      require(hits[i].id==batch_ids[q*k+i] && hits[i].score==batch_scores[q*k+i],"fine-tier batch and single search differ");
      if (i) require(hits[i-1].score>=hits[i].score,"fine-tier hits are not sorted");
      // Rescored scores track the full-width codes' exact scores within compact 2B metadata quantization tolerance.
      constexpr double compact_score_tolerance=2e-2;
      const auto match=std::find_if(exact.begin(),exact.end(),[&](const auto& hit){ return hit.id==hits[i].id; });
      require(match!=exact.end() && std::fabs(match->score-hits[i].score)<=compact_score_tolerance*(1+std::fabs(match->score)),
              "fine-tier rescored score differs from the exact score");
      agree+=std::any_of(exact.begin(),exact.begin()+k,[&](const auto& hit){ return hit.id==hits[i].id; });
    }
  }
  constexpr double min_agreement=0.9;
  require(double(agree)/double(queries*k)>=min_agreement,"fine-tier fast top-k strays from the exact top-k");
  require(fast.bytes_per_vector()<=codec.code_bytes()+codec.metadata_bytes_per_vector()+dimensions/2,
          "fine-tier fast storage exceeds its code budget");

  const auto path=std::filesystem::temp_directory_path()/("tieredq-fast-fine-"+std::to_string(getpid()));
  fast.save(path.string());
  const auto loaded=tq::TieredQIndex::load(path.string());
  std::filesystem::remove(path);
  require(loaded.size()==fast.size() && loaded.bytes_per_vector()==fast.bytes_per_vector() &&
          loaded.codec().fast_prefix_bits()==codec.fast_prefix_bits(),"fine-tier index changed shape on reload");
  std::vector<float> loaded_scores(queries*k); std::vector<uint32_t> loaded_ids(queries*k);
  loaded.search_batch(probe.data(),queries,k,loaded_scores.data(),loaded_ids.data());
  require(loaded_ids==batch_ids && loaded_scores==batch_scores,"fine-tier index changed hits on reload");
  // Reloaded fine rows are allocated once, without growth slack, and the scan's prefix view of the model shares its
  // basis and centroids, so neither index holds a second copy of them.
  require(loaded.storage_bytes()<=fast.storage_bytes(),"reloaded fine-tier index allocates more than the built one");
  // An empty index stores no rows, so its storage is the view's own state alone.
  const size_t basis_bytes=size_t(codec.coded_dimensions())*dimensions*sizeof(uint16_t);
  require(tq::TieredQIndex(codec).storage_bytes()<basis_bytes,"fine-tier prefix view copies the model");
  ivf_test(codec,data,probe,batch_scores,batch_ids);
}
// High-bit L2 regression (#80): 8-bit/dim scale selection must stay quantized (not collapse to the smallest scale)
// and yield strictly lower L2 distance RMSE than 6-bit/dim both with and without fine tiers.
void high_bit_l2_monotonicity_test() {
  std::mt19937 random(80);
  const auto data=decaying_rows(rows,random,0.96);
  const auto probe=decaying_rows(queries,random,0.96);
  auto rmse_of=[&](uint32_t bits_per_dim,bool fine) {
    const auto codec=train(data,bits_per_dim,fine,tq::TieredQIndexMode::fast,tq::TieredQMetric::l2);
    std::vector<uint8_t> codes(rows*codec.bytes_per_vector());
    codec.encode(data.data(),rows,codes.data());
    std::vector<float> scores(rows);
    double sum_sq=0;
    for (size_t q=0;q<queries;++q) {
      const float* qv=probe.data()+q*dimensions;
      const auto prepared=codec.query(qv);
      codec.score(codes.data(),rows,prepared,scores.data());
      codec.map_scores(qv,scores.data(),rows);
      for (size_t i=0;i<rows;++i) {
        double d2=0;
        for (uint32_t j=0;j<dimensions;++j) { const double e=double(qv[j])-data[i*dimensions+j]; d2+=e*e; }
        const double err=double(scores[i])-(-d2);
        sum_sq+=err*err;
      }
    }
    return std::sqrt(sum_sq/double(queries*rows));
  };
  for (bool fine:{false,true}) {
    const double rmse6=rmse_of(6,fine),rmse8=rmse_of(8,fine);
    require(rmse8<rmse6,"8-bit/dim L2 distance RMSE regressed above 6-bit/dim (#80)");
  }
}

// Zero-RAM per-tier bit-split (#86): L2 4-bit/dim single- and multi-manifold indexes keep compact storage, agree
// between single/batch/exact search, round-trip through v6 persistence, and recover exact rows in IVF document_rows.
void narrow_split_l2_test() {
  std::mt19937 random(86);
  const auto data=decaying_rows(rows,random,0.93);
  const auto probe=decaying_rows(queries,random,0.93);
  for (uint32_t manifolds:{1u,2u}) {
    tq::TieredQConfig cfg{dimensions,4u*dimensions,centroids};
    cfg.metric=tq::TieredQMetric::l2; cfg.manifolds=manifolds;
    const auto codec=tq::TieredQ::train(cfg,data.data(),rows,0);
    tq::TieredQIndex fast(codec,tq::TieredQIndexMode::fast),full(codec,tq::TieredQIndexMode::full);
    fast.add(data.data(),rows); full.add(data.data(),rows);
    require(fast.bytes_per_vector()<=codec.code_bytes()+codec.metadata_bytes_per_vector()+2,
            "narrow L2 split exceeded zero-RAM storage budget");
    std::vector<float> b_scores(queries*k); std::vector<uint32_t> b_ids(queries*k);
    fast.search_batch(probe.data(),queries,k,b_scores.data(),b_ids.data());
    size_t agree=0;
    for (size_t q=0;q<queries;++q) {
      const auto sh=fast.search(probe.data()+q*dimensions,k);
      const auto eh=full.search(probe.data()+q*dimensions,k);
      require(sh.size()==k,"narrow L2 split returned wrong hit count");
      for (size_t i=0;i<k;++i) {
        require(sh[i].id==b_ids[q*k+i] && std::fabs(sh[i].score-b_scores[q*k+i])<=score_tolerance*(1+std::fabs(sh[i].score)),
                "narrow L2 split single and batch differ");
        if (std::any_of(eh.begin(),eh.end(),[&](const tq::TieredQHit& h) { return h.id==sh[i].id; })) ++agree;
      }
    }
    require(double(agree)/double(queries*k)>=0.95,"narrow L2 split drifted from exact top-k");
    const auto path=std::filesystem::temp_directory_path()/("tieredq-narrow-split-"+std::to_string(getpid())+"-"+std::to_string(manifolds));
    fast.save(path.string());
    const auto loaded=tq::TieredQIndex::load(path.string());
    std::filesystem::remove(path);
    require(loaded.bytes_per_vector()==fast.bytes_per_vector(),"narrow L2 split changed bytes_per_vector on reload");
    std::vector<float> l_scores(queries*k); std::vector<uint32_t> l_ids(queries*k);
    loaded.search_batch(probe.data(),queries,k,l_scores.data(),l_ids.data());
    require(l_ids==b_ids && l_scores==b_scores,"narrow L2 split changed hits on reload");
    if (manifolds==1u) {
      tq::TieredQIVFIndex ivf(codec,4u); ivf.build(data.data(),rows);
      std::vector<uint32_t> docs(16);
      const auto id_docs=ivf.id_documents();
      for (size_t i=0;i<docs.size();++i) docs[i]=id_docs[i];
      std::vector<uint8_t> recovered(docs.size()*codec.bytes_per_vector());
      ivf.document_rows(docs.data(),docs.size(),recovered.data());
      const auto expected=codec.encode(data.data(),docs.size());
      require(recovered==expected,"narrow L2 split IVF document_rows did not match encoded rows");
    }
  }
}

// Regression (#89): automatic bit-split planner must stay monotonic, skip starved splits on <= 4-bit
// flat-spectrum models, relax the cap when wide tiers require a split, scale candidate_depth with (rel, N)
// without inflating low-residual steep scans, and keep fast-scan recall close to full-scan recall on
// 3-bit-dominated 200-D models.
void flat_three_bit_split_regression_test() {
  using tq::tieredq_detail::FastFine;
  const auto& books=tq::tieredq_detail::gaussian_codebooks();
  const std::vector<std::vector<float>> levels(books.begin(),books.end());
  auto is_monotonic=[](const std::vector<uint32_t>& widths) {
    for (size_t i=1;i<widths.size();++i) if (widths[i]>widths[i-1]) return false;
    return true;
  };
  auto check_residual=[&](const std::vector<tq::TieredQTier>& tiers,const std::vector<uint32_t>& widths,
                          const std::vector<float>& sigma) {
    size_t fine_bytes=0;
    const auto layout=FastFine::layout_per_tier(tiers,widths,fine_bytes);
    require(fine_bytes>0,"split left no fine bytes");
    return FastFine::compute_prefix_residual(layout,levels,sigma);
  };

  // Flat 200-D spectra dominated by 3-bit tiers (<= 4 bits everywhere): must use a monotonic 2-bit prefix on the
  // wide 3-bit tier (never starving it to 1 bit or inverting tier widths).
  std::vector<float> flat200(200);
  for (size_t i=0;i<flat200.size();++i) flat200[i]=1.0f-0.001f*float(i);
  {
    const std::vector<tq::TieredQTier> tiers={{0,2,4,0,0},{2,196,3,0,8},{198,2,2,0,596}};
    const auto cfg=tq::TieredQConfig::target_code_bits(200,600);
    const auto widths=FastFine::plan_split_prefix(tiers,levels,flat200,cfg,false);
    require(widths.size()==tiers.size() && is_monotonic(widths) && widths[1]>=2,
            "3-bit-dominated flat <=4-bit model starved its wide 3-bit tier");
    require(check_residual(tiers,widths,flat200)<=tq::tieredq_detail::split_target_residual,
            "600-bit flat split residual exceeded target");
  }
  {
    const std::vector<tq::TieredQTier> tiers={{0,120,3,0,0},{120,80,2,0,360}};
    const auto cfg=tq::TieredQConfig::target_code_bits(200,520);
    const auto widths=FastFine::plan_split_prefix(tiers,levels,flat200,cfg,false);
    require(widths==std::vector<uint32_t>({2,1}) && is_monotonic(widths),
            "520-bit flat 3/2-bit model should split monotonically as {2, 1}");
    require(check_residual(tiers,widths,flat200)<=tq::tieredq_detail::split_max_acceptable_residual,
            "520-bit flat split residual exceeded bound");
  }
  // A flat <=4-bit model that cannot reach acceptable residual under the 2/3 cap (256-D at ~2.03 b/d) must not split.
  {
    std::vector<float> flat256(256);
    for (size_t i=0;i<flat256.size();++i) flat256[i]=1.0f-0.001f*float(i);
    const std::vector<tq::TieredQTier> tiers={{0,8,3,0,0},{8,248,2,0,24}};
    const auto cfg=tq::TieredQConfig::target_code_bits(256,520);
    const auto widths=FastFine::plan_split_prefix(tiers,levels,flat256,cfg,false);
    require(widths.empty(),"high-residual <=4-bit flat model should fall back to 1-pass lookup");
  }
  // At 3.5 b/d (104x4, 96x3), a 2-bit/dim prefix fits cleanly with low residual and should still split.
  {
    const std::vector<tq::TieredQTier> tiers={{0,104,4,0,0},{104,96,3,0,416}};
    const auto cfg=tq::TieredQConfig::target_code_bits(200,704);
    const auto widths=FastFine::plan_split_prefix(tiers,levels,flat200,cfg,false);
    require(widths==std::vector<uint32_t>({2,2}),"3.5 b/d flat model should keep its 2-bit/dim split");
    require(check_residual(tiers,widths,flat200)<=tq::tieredq_detail::split_max_acceptable_residual,
            "3.5 b/d split residual exceeded bound");
  }
  // Same 3-bit-dominated flat spectrum with a 5-bit head tier (needs_lookup = true): cap relaxation prevents 1-bit starvation.
  {
    const std::vector<tq::TieredQTier> tiers={{0,2,5,0,0},{2,196,3,0,10},{198,2,2,0,598}};
    const auto cfg=tq::TieredQConfig::target_code_bits(200,602);
    const auto widths=FastFine::plan_split_prefix(tiers,levels,flat200,cfg,false);
    require(widths.size()==tiers.size() && is_monotonic(widths) && widths[1]>=2,
            "needs_lookup flat model starved its wide 3-bit tier");
    require(check_residual(tiers,widths,flat200)<=tq::tieredq_detail::split_max_acceptable_residual,
            "needs_lookup relaxed split still exceeded residual bound");
  }
  // Wide flat 100-D model (1x7, 98x6, 1x5): must stay monotonic (never {4, 2, 4}).
  {
    std::vector<float> flat100(100);
    for (size_t i=0;i<flat100.size();++i) flat100[i]=1.0f-0.001f*float(i);
    const std::vector<tq::TieredQTier> tiers={{0,1,7,0,0},{1,98,6,0,7},{99,1,5,0,595}};
    const auto cfg=tq::TieredQConfig::target_code_bits(100,600);
    const auto widths=FastFine::plan_split_prefix(tiers,levels,flat100,cfg,false);
    require(widths.size()==tiers.size() && is_monotonic(widths) && widths[1]>=2,
            "wide flat 6-bit model produced a non-monotonic or starved prefix");
    require(check_residual(tiers,widths,flat100)<=tq::tieredq_detail::split_max_acceptable_residual,
            "wide flat 6-bit split residual exceeded bound");
  }
  // Refitted factors count more of the energy outside the prefix the more ranks it leaves out; L2 counts all of it.
  {
    const auto share=[&](uint32_t uncovered,tq::TieredQMetric metric) {
      auto config=tq::TieredQConfig::target_code_bits(16,64);
      config.metric=metric; config.manifolds=1;
      std::vector<float> rows(size_t(1024)*config.dimensions);
      std::mt19937 random(3);
      for (auto& value:rows) value=float(random()%1024)/512.0f-1.0f;
      return FastFine{tq::TieredQ::train(config,rows.data(),1024),{{0,16,4,1,0,3,0},{16,uncovered,4,0,16,4,48}}}
          .uncovered_energy_share();
    };
    using Metric=tq::TieredQMetric;
    require(share(64,Metric::cosine)<0.1,"few uncovered ranks inflated the factor");
    require(share(64,Metric::cosine)<share(256,Metric::cosine),"uncovered share ignored the number of ranks");
    require(share(1024,Metric::inner_product)==tq::tieredq_detail::uncovered_share_max,"uncovered share exceeded its cap");
    require(share(64,Metric::l2)==1.0,"L2 factors dropped the energy outside the prefix");
  }
  // Adaptive candidate_depth: flat at 192 for low-residual steep models, scales smoothly at high residual + large N.
  {
    require(FastFine::candidate_depth_for(10,1'000'000,0.02)==192,"low-residual steep split inflated candidate depth");
    require(FastFine::candidate_depth_for(100,1'000'000,0.02)==400,"low-residual split broke 4k scaling");
    require(FastFine::candidate_depth_for(10,100'000,0.11)==192,"high-residual split inflated 100K candidate depth");
    const size_t depth_1m=FastFine::candidate_depth_for(10,1'000'000,0.11);
    require(depth_1m>=450 && depth_1m<=550,"high-residual 1M candidate depth out of expected range");
    require(FastFine::candidate_depth_for(10,1'000'000,0.11,64)==depth_1m,"low-dimensional prefixes lost candidates");
    require(FastFine::candidate_depth_for(10,1'000'000,0.11,768)==192,"wide prefixes scan more candidates than they need");
    require(FastFine::candidate_depth_for(10,100'000'000,0.11)==tq::tieredq_detail::split_max_auto_candidates,
            "high-residual candidate depth exceeded auto cap");
    require(FastFine::candidate_depth_for(400,100'000'000,0.11)==1600,"large-k candidate depth dropped below 4k");
    require(FastFine::candidate_depth_for(10,50,0.11)==50,"candidate depth exceeded document count");
  }
  // End-to-end 3-bit-dominated 200-D flat-spectrum monotonicity & fast-vs-full recall test (#89):
  // recall@10 must rise strictly with code_bits across the 512-bit / 3-bit boundary (both Cosine and L2),
  // and fast-scan recall at 600 bits must stay close to full-scan recall.
  {
    constexpr uint32_t d=200,c=64;
    constexpr size_t n=20000,train_n=8192,qn=128,topk=10;
    std::mt19937 rng(89);
    std::normal_distribution<float> norm;
    auto make_unit=[&](size_t count) {
      std::vector<float> out(count*d);
      for (size_t i=0;i<count;++i) {
        double s2=0;
        for (uint32_t j=0;j<d;++j) {
          const float v=norm(rng)*(1.0f-0.001f*float(j));
          out[i*d+j]=v;
          s2+=double(v)*v;
        }
        const float inv=float(1.0/std::sqrt(s2));
        for (uint32_t j=0;j<d;++j) out[i*d+j]*=inv;
      }
      return out;
    };
    const auto base=make_unit(n);
    // Construct queries near random base points so exact top-10 neighbors span a smooth recall curve across 1-4 b/d.
    std::vector<float> probe(qn*d);
    for (size_t q=0;q<qn;++q) {
      const float* anchor=base.data()+((q*151)%n)*d;
      double s2=0;
      for (uint32_t j=0;j<d;++j) {
        const float v=anchor[j]+0.85f*norm(rng)/std::sqrt(float(d));
        probe[q*d+j]=v;
        s2+=double(v)*v;
      }
      const float inv=float(1.0/std::sqrt(s2));
      for (uint32_t j=0;j<d;++j) probe[q*d+j]*=inv;
    }
    std::vector<uint32_t> truth(qn*topk);
    for (size_t q=0;q<qn;++q) {
      const float* qv=probe.data()+q*d;
      std::vector<float> s(n);
      std::vector<uint32_t> id(n);
      std::iota(id.begin(),id.end(),0u);
      for (size_t i=0;i<n;++i) s[i]=std::inner_product(qv,qv+d,base.data()+i*d,0.f);
      std::partial_sort(id.begin(),id.begin()+topk,id.end(),[&](uint32_t a,uint32_t b) { return s[a]>s[b]; });
      std::copy_n(id.begin(),topk,truth.data()+q*topk);
    }
    auto recall_of=[&](const std::vector<uint32_t>& ids) {
      size_t hits=0;
      for (size_t q=0;q<qn;++q)
        for (size_t i=0;i<topk;++i)
          hits+=std::count(truth.begin()+q*topk,truth.begin()+(q+1)*topk,ids[q*topk+i]);
      return double(hits)/double(qn*topk);
    };
    auto eval_metric=[&](tq::TieredQMetric metric,const std::vector<uint32_t>& budgets) {
      double prev_recall=-1.0;
      for (uint32_t budget:budgets) {
        auto cfg=tq::TieredQConfig::target_code_bits(d,budget);
        cfg.num_centroids=c;
        cfg.metric=metric;
        cfg.target_mode=tq::TieredQIndexMode::fast;
        cfg.expected_rows=n;
        const auto codec=tq::TieredQ::train(cfg,base.data(),train_n,0);
        tq::TieredQIndex fast(codec,tq::TieredQIndexMode::fast);
        fast.add(base.data(),n);
        std::vector<float> fscores(qn*topk);
        std::vector<uint32_t> fids(qn*topk);
        fast.search_batch(probe.data(),qn,topk,fscores.data(),fids.data());
        const double r_fast=recall_of(fids);
        require(r_fast>prev_recall,"fast-scan recall@10 failed to rise monotonically with bit budget (#89)");
        prev_recall=r_fast;
        if (budget==600u) {
          size_t three_bit_dims=0;
          for (const auto& t:codec.tiers()) if (t.bits==3) three_bit_dims+=t.dimensions;
          require(three_bit_dims>=150,"fixture is not dominated by 3-bit tiers");
          tq::TieredQIndex full(codec,tq::TieredQIndexMode::full);
          full.add(base.data(),n);
          std::vector<float> escores(qn*topk);
          std::vector<uint32_t> eids(qn*topk);
          full.search_batch(probe.data(),qn,topk,escores.data(),eids.data());
          const double r_full=recall_of(eids);
          require(r_fast>=r_full-0.02,"3-bit-dominated fast-scan recall@10 drifted below full scan (#89)");
        }
      }
    };
    eval_metric(tq::TieredQMetric::cosine,{200u,400u,520u,600u,700u,800u});
    eval_metric(tq::TieredQMetric::l2,{400u,600u,800u});
  }
}

// The 32-document decoder writes the bytes of the one-document decoder, and nothing past a row's codes.
void lane_decoding_test() {
  using namespace tq::tieredq_detail;
  if (!fast_rows::lane_decoding_supported()) return;
  constexpr uint32_t pairs=23,byte_bits=8;
  constexpr uint8_t untouched=0xa5;
  std::mt19937 random(97);
  const auto below=[&](uint32_t limit) { return uint32_t(random()%limit); };
  for (const size_t ranks:{size_t(1),size_t(7),size_t(33),size_t(130),size_t(401)}) {
    std::vector<std::vector<uint8_t>> tables(ranks,std::vector<uint8_t>(size_t(1)<<lookup_code_bits));
    fast_rows::LookupProgram program;
    program.contiguous=true;
    uint32_t bits=0;
    for (size_t rank=0;rank<ranks;++rank) {
      const uint32_t width=1+below(lookup_code_bits),low=1+below(width);
      for (auto& code:tables[rank]) code=uint8_t(below(1u<<width));
      const auto add_source=[&](uint32_t field,uint32_t part_shift) {
        program.sources.push_back({below(pairs),below(byte_bits-field+1),(1u<<field)-1,part_shift});
      };
      add_source(low,0);
      if (low<width) add_source(width-low,low);
      program.rank_end.push_back(uint32_t(program.sources.size()));
      program.bit.push_back(bits); program.width.push_back(width); program.code_of.push_back(tables[rank].data());
      bits+=width;
    }
    const size_t code_bytes=(bits+byte_bits-1)/byte_bits,stride=code_bytes+5;
    std::vector<uint8_t> gathered(pairs*fast_rows::decode_lanes),columns;
    for (auto& byte:gathered) byte=uint8_t(random());
    std::vector<uint32_t> packed(ranks);
    for (size_t count=1;count<=fast_rows::decode_lanes;++count) {
      std::vector<uint8_t> expected(count*stride,untouched),actual=expected;
      for (size_t i=0;i<count;++i)
        fast_rows::read_lookup_codes(program,gathered.data()+i,fast_rows::decode_lanes,packed,expected.data()+i*stride);
      fast_rows::read_lookup_code_lanes(program,gathered.data(),fast_rows::decode_lanes,count,columns,actual.data(),stride);
      require(actual==expected,"lane decoding differs from the one-document decoder");
    }
  }
}

// Eight-lane dots keep the exact bits of the one-document dot at every prefix and fine width.
void lane_dots_test() {
  using namespace tq::tieredq_detail;
  constexpr uint32_t byte_bits=8,widest_prefix=8;
  constexpr size_t documents=2*fine_dot_lanes+3;
  std::mt19937 random(98);
  const auto uniform=[&] { return float(random()%20001)/10000.0f-1.0f; };
  std::vector<std::vector<float>> levels(widest_fast_bits+1);
  for (uint32_t bits=1;bits<=widest_fast_bits;++bits) {
    levels[bits].resize(size_t(1)<<bits);
    for (auto& level:levels[bits]) level=uniform();
  }
  const auto data=decaying_rows(rows,random);
  FastFine fine{train(data,4,false)};
  uint32_t ranks=0,prefix_bits=0,fine_bits=0;
  for (uint32_t prefix=0;prefix<=widest_prefix;++prefix)
    for (uint32_t extra=prefix ? 0 : 1;prefix+extra<=widest_fast_bits;++extra) {
      const uint32_t count=1+uint32_t(random()%19);
      fine.tiers.push_back({ranks,count,prefix+extra,prefix,prefix_bits,extra,fine_bits});
      ranks+=count; prefix_bits+=count*prefix; fine_bits+=count*extra;
    }
  const auto bytes_of=[&](uint32_t bits) { return size_t(bits+byte_bits-1)/byte_bits; };
  const size_t prefix_bytes=bytes_of(prefix_bits),fine_bytes=bytes_of(fine_bits);
  std::vector<uint8_t> prefix_rows(documents*prefix_bytes+fine_read_slack),fine_rows(documents*fine_bytes+fine_read_slack);
  for (auto& byte:prefix_rows) byte=uint8_t(random());
  for (auto& byte:fine_rows) byte=uint8_t(random());
  std::vector<float> weights(ranks);
  for (auto& weight:weights) weight=uniform();
  if (!fine_dot_lanes_supported()) return;
  for (size_t first=0;first+fine_dot_lanes<=documents;++first) {
    const uint8_t* prefix_row[fine_dot_lanes]; const uint8_t* fine_row[fine_dot_lanes]; float dots[fine_dot_lanes];
    for (size_t lane=0;lane<fine_dot_lanes;++lane) {
      prefix_row[lane]=prefix_rows.data()+(first+lane)*prefix_bytes;
      fine_row[lane]=fine_rows.data()+(first+lane)*fine_bytes;
    }
    fine_dots(fine.tiers,levels,prefix_row,prefix_bytes,fine_row,fine_bytes,weights.data(),dots);
    for (size_t lane=0;lane<fine_dot_lanes;++lane)
      require(dots[lane]==fine.dot(levels,prefix_row[lane],fine_row[lane],weights.data()),"lane dots change a score");
  }
}
// Uniform 4-bit codes (>= 512 bits): flat TieredQIndex uses 2-pass and round-trips; TieredQIVFIndex uses 1-pass and
// round-trips without mismatching the payload; max_tier_bits alone bounds tier widths even when < max_scan_bits.
void narrow_four_bit_persistence_and_cap_test() {
  constexpr uint32_t wide_d=256;
  constexpr size_t n=2048,nq=16;
  std::mt19937 random(97);
  std::normal_distribution<float> normal;
  std::vector<float> data(n*wide_d),probe(nq*wide_d);
  for (float& v:data) v=normal(random);
  for (float& v:probe) v=normal(random);

  // max_tier_bits = 4 caps tiers to <= 4 even with automatic max_scan_bits (0).
  {
    auto capped=tq::TieredQConfig::target_code_bits(wide_d,wide_d*4);
    capped.num_centroids=4; capped.max_tier_bits=4;
    const auto codec=tq::TieredQ::train(capped,data.data(),n,0);
    require(widest(codec)<=4 && !codec.fast_prefix_bits(),"max_tier_bits=4 did not cap base tiers");
  }

  auto cfg=tq::TieredQConfig::target_code_bits(wide_d,wide_d*4);
  cfg.num_centroids=4; cfg.max_tier_bits=8;
  const auto codec=tq::TieredQ::train(cfg,data.data(),n,0);
  require(widest(codec)<=4,"expected uniform <=4-bit tiers on isotropic data");

  // Flat index: 2-pass split, preserves layout and exact hits across save/load.
  tq::TieredQIndex flat(codec,tq::TieredQIndexMode::fast);
  flat.add(data.data(),n);
  const auto flat_bytes=flat.serialize();
  const auto flat_loaded=tq::TieredQIndex::deserialize(flat_bytes);
  require(flat_loaded.bytes_per_vector()==flat.bytes_per_vector() &&
          flat_loaded.serialize()==flat_bytes,"flat 4-bit layout changed on reload");
  std::vector<float> f_s1(nq*k),f_s2(nq*k); std::vector<uint32_t> f_i1(nq*k),f_i2(nq*k);
  flat.search_batch(probe.data(),nq,k,f_s1.data(),f_i1.data());
  flat_loaded.search_batch(probe.data(),nq,k,f_s2.data(),f_i2.data());
  require(f_i1==f_i2 && f_s1==f_s2,"flat 4-bit reload changed hits");

  // IVF index: 1-pass default (no split), preserves layout and exact hits across save/load.
  tq::TieredQIVFIndex ivf(codec,16,0);
  ivf.build(data.data(),n);
  const auto ivf_bytes=ivf.serialize();
  const auto ivf_loaded=tq::TieredQIVFIndex::deserialize(ivf_bytes);
  require(ivf.prefix_bits()==codec.config().code_bits && ivf_loaded.prefix_bits()==codec.config().code_bits &&
          ivf_loaded.serialize()==ivf_bytes,"IVF 4-bit 1-pass layout changed on reload");
  std::vector<float> i_s1(nq*k),i_s2(nq*k); std::vector<uint32_t> i_i1(nq*k),i_i2(nq*k);
  ivf.search_batch(probe.data(),nq,k,8,i_s1.data(),i_i1.data());
  ivf_loaded.search_batch(probe.data(),nq,k,8,i_s2.data(),i_i2.data());
  require(i_i1==i_i2 && i_s1==i_s2,"IVF 4-bit 1-pass reload changed hits");

  // Explicit split on IVF: 2-pass, preserves layout and exact hits across save/load.
  tq::TieredQIVFIndex ivf_split(codec,16,0,wide_d*2);
  ivf_split.build(data.data(),n);
  const auto ivf_split_bytes=ivf_split.serialize();
  const auto ivf_split_loaded=tq::TieredQIVFIndex::deserialize(ivf_split_bytes);
  require(ivf_split.prefix_bits()<codec.config().code_bits && ivf_split_loaded.prefix_bits()==ivf_split.prefix_bits() &&
          ivf_split_loaded.serialize()==ivf_split_bytes,"IVF 4-bit explicit split layout changed on reload");
  ivf_split.search_batch(probe.data(),nq,k,8,i_s1.data(),i_i1.data());
  ivf_split_loaded.search_batch(probe.data(),nq,k,8,i_s2.data(),i_i2.data());
  require(i_i1==i_i2 && i_s1==i_s2,"IVF 4-bit explicit split reload changed hits");
}
} // namespace

void tieredq_fast_fine_tests() {
  lane_decoding_test();
  lane_dots_test();
  {
    std::mt19937 random(32);
    const auto data=decaying_rows(rows,random),probe=decaying_rows(queries,random);
    const auto codec=train(data,6,false);
    require(widest(codec)>4 && !codec.fast_prefix_bits(),"IVF fixture needs wide codes without trained fine tiers");
    tq::TieredQIndex flat(codec);
    flat.add(data.data(),rows);
    std::vector<float> scores(queries*k);
    std::vector<uint32_t> ids(queries*k);
    flat.search_batch(probe.data(),queries,k,scores.data(),ids.data());
    ivf_test(codec,data,probe,scores,ids);
  }
  explicit_prefix_test();
  refined_book_test();
  for (const char* file:{"ivf-v6-split.bin","ivf-v7-split.bin"}) legacy_split_test(file);
  for (uint32_t manifolds:{1u,2u}) inline_split_test(manifolds);
  policy_test();
  tiny_wide_test();
  for (uint32_t bits_per_dim=tq::tieredq_detail::min_fine_prefix_bits;bits_per_dim<=tq::tieredq_detail::widest_code_bits;++bits_per_dim)
    rescoring_test(bits_per_dim,tq::TieredQIndexMode::fast);
  rescoring_test(tq::tieredq_detail::widest_code_bits,tq::TieredQIndexMode::full);
  rescoring_test(tq::tieredq_detail::widest_code_bits,tq::TieredQIndexMode::fast,tq::TieredQMetric::l2);
  high_bit_l2_monotonicity_test();
  rescoring_test(8,tq::TieredQIndexMode::fast,tq::TieredQMetric::cosine);
  narrow_split_l2_test();
  narrow_four_bit_persistence_and_cap_test();
  flat_three_bit_split_regression_test();
}
