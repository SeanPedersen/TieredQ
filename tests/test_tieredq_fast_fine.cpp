// Fast mode with fine tiers (#26): refined prefix books, the automatic policy, model round trips, exact rescoring of
// the scanned prefix candidates at every prefix width, batch/single agreement, rejected targets and indexes, the
// flat and IVF indexes' and fast blocks' agreement, and persistence.
#include "tieredq/tieredq.h"
#include "tieredq/tieredq_blocks.h"
#include "tieredq_fast_fine.h"
#include "tieredq_train_codebook.h"
#include "tieredq_train_codebook_data.h"
#include "tieredq_lookup_layout.h"
#include <algorithm>
#include <cmath>
#include <filesystem>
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
  if (target==tq::TieredQIndexMode::fast && metric!=tq::TieredQMetric::l2 && bits_per_dim<8) config.max_scan_bits=bits_per_dim;
  config.fine_tiers=fine; config.target_mode=target; config.metric=metric;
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
  config.fine_tiers=false;
  const auto model=tq::TieredQ::train(config,data.data(),257);
  const tq::TieredQFastBlocks blocks(model);
  require(widest(model)>4 && blocks.format()==2 && widest(blocks.codec())<=4 && blocks.fine_bytes()>0,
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
    const tq::TieredQFastBlocks blocks(model);
    require(!model.fast_prefix_bits() && widest(model)>4 && blocks.fine_bytes()>0 && blocks.format()==2,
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

// Fast blocks of a fine-tier model scan its prefix view and rescore like the flat index: split / join round-trip
// encode() rows, and a block scan rescored with score_fine at fine_candidates(k) returns the flat index's hits.
void blocks_test(const tq::TieredQ& codec,const std::vector<float>& data,const std::vector<float>& probe,
                 const std::vector<float>& flat_scores,const std::vector<uint32_t>& flat_ids) {
  const tq::TieredQFastBlocks blocks(codec);
  require(blocks.format()==2 && widest(blocks.codec())<=4 &&
          codec.coded_dimensions()>=blocks.codec().coded_dimensions(),"expected a nibble lookup prefix");
  require(blocks.model().serialize()==codec.serialize() && blocks.fine_bytes()>0 && !blocks.codec().fast_prefix_bits(),
          "fine-tier blocks do not scan a prefix view");
  const size_t model_stride=codec.bytes_per_vector(),stride=blocks.codec().bytes_per_vector(),fine_stride=blocks.fine_bytes();
  std::vector<uint8_t> model_rows(rows*model_stride);
  codec.encode(data.data(),rows,model_rows.data());
  std::vector<uint8_t> prefix_rows(rows*stride),fine_rows(rows*fine_stride+tq::TieredQFastBlocks::fine_read_slack);
  blocks.split(model_rows.data(),rows,prefix_rows.data(),fine_rows.data());
  std::vector<uint8_t> joined(model_rows.size());
  blocks.join(prefix_rows.data(),fine_rows.data(),rows,joined.data());
  require(joined==model_rows,"fine-tier blocks split / join changed rows");

  std::vector<uint8_t> block(blocks.block_bytes(rows));
  blocks.pack(prefix_rows.data(),rows,block.data());
  const size_t depth=tq::TieredQFastBlocks::fine_candidates(k);
  std::vector<float> scanned(rows);
  size_t agree=0;
  for (size_t q=0;q<queries;++q) {
    const auto weights=codec.query_weights(probe.data()+q*dimensions);
    auto scanner=blocks.scanner(weights);
    scanner.score(block.data(),rows,scanned.data());
    std::vector<uint32_t> candidates(rows);
    std::iota(candidates.begin(),candidates.end(),0u);
    std::partial_sort(candidates.begin(),candidates.begin()+depth,candidates.end(),
                      [&](uint32_t a,uint32_t b) { return scanned[a]!=scanned[b] ? scanned[a]>scanned[b] : a<b; });
    candidates.resize(depth);
    std::vector<uint8_t> candidate_rows(depth*stride+tq::TieredQFastBlocks::fine_read_slack);
    blocks.rows(block.data(),rows,candidates.data(),depth,candidate_rows.data());
    std::vector<const uint8_t*> row_of(depth),fine_of(depth);
    for (size_t i=0;i<depth;++i) { row_of[i]=candidate_rows.data()+i*stride; fine_of[i]=fine_rows.data()+candidates[i]*fine_stride; }
    std::vector<float> rescored(depth);
    blocks.score_fine(weights,row_of.data(),fine_of.data(),depth,rescored.data());
    codec.map_scores(probe.data()+q*dimensions,rescored.data(),depth);
    std::vector<size_t> order(depth);
    std::iota(order.begin(),order.end(),size_t(0));
    std::partial_sort(order.begin(),order.begin()+k,order.end(),[&](size_t a,size_t b) {
      return rescored[a]!=rescored[b] ? rescored[a]>rescored[b] : candidates[a]<candidates[b];
    });
    // The flat index prepares its weights through its own projection, so scores agree within float rounding.
    for (size_t i=0;i<k;++i) {
      const auto match=std::find(flat_ids.begin()+q*k,flat_ids.begin()+(q+1)*k,candidates[order[i]]);
      if (match==flat_ids.begin()+(q+1)*k) continue;
      ++agree;
      const float flat=flat_scores[size_t(match-flat_ids.begin())];
      require(std::fabs(rescored[order[i]]-flat)<=score_tolerance*(1+std::fabs(flat)),
              "fine-tier blocks scores differ from the flat index");
    }
  }
  constexpr double min_agreement=0.95;
  require(double(agree)/double(queries*k)>=min_agreement,"fine-tier blocks hits differ from the flat index");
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
  blocks_test(codec,data,probe,batch_scores,batch_ids);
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
    cfg.metric=tq::TieredQMetric::l2; cfg.manifolds=manifolds; cfg.fine_tiers=true;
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
} // namespace

void tieredq_fast_fine_tests() {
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
    blocks_test(codec,data,probe,scores,ids);
  }
  explicit_prefix_test();
  refined_book_test();
  policy_test();
  tiny_wide_test();
  for (uint32_t bits_per_dim=tq::tieredq_detail::min_fine_prefix_bits;bits_per_dim<=tq::tieredq_detail::widest_code_bits;++bits_per_dim)
    rescoring_test(bits_per_dim,tq::TieredQIndexMode::fast);
  rescoring_test(tq::tieredq_detail::widest_code_bits,tq::TieredQIndexMode::full);
  rescoring_test(tq::tieredq_detail::widest_code_bits,tq::TieredQIndexMode::fast,tq::TieredQMetric::l2);
  high_bit_l2_monotonicity_test();
  rescoring_test(8,tq::TieredQIndexMode::fast,tq::TieredQMetric::cosine);
  narrow_split_l2_test();
}
