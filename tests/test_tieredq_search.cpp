// Streaming fast search crosses document/query tiles without changing scores, ties or ownership.
#include "tieredq/tieredq.h"
#include "tieredq_scan_fast_scalar.h"
#include "tieredq_fast_storage.h"
#include "tieredq_train_codebook_data.h"
#include "tieredq_search.h"
#include "tieredq_sq8.h"
#include "ivf_graph_select.h"
#include <limits>
#include <string>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <stdexcept>
#include <vector>
namespace {
void require(bool condition,const char* message) {
  if (!condition) throw std::runtime_error(message);
}
// SIMD selection returns the positions a plain loop finds: tails, ties with the threshold, infinities, sparse and dense hits.
void selection_kernels_test() {
  using namespace tq;
  constexpr float infinity=std::numeric_limits<float>::infinity();
  std::mt19937 random(3);
  for (size_t count:{0u,1u,3u,4u,15u,16u,17u,37u,256u}) {
    std::vector<float> scores(count);
    for (auto& score:scores) score=float(random()%101)-50;
    if (count>2) { scores[0]=infinity; scores[2]=-infinity; }
    for (float threshold:{-infinity,-51.0f,0.0f,45.0f,50.0f,infinity}) {
      std::vector<uint32_t> above,at_most;
      for (size_t i=0;i<count;++i) (scores[i]>threshold ? above : at_most).push_back(uint32_t(i));
      std::vector<uint32_t> found(count+ivf_graph::select_detail::lanes);
      const size_t higher=tieredq_detail::select_above(scores.data(),count,threshold,found.data());
      require(higher==above.size() && std::equal(above.begin(),above.end(),found.begin()),"selection above a threshold differs");
      const size_t lower=ivf_graph::select_detail::positions_at_most(scores.data(),count,threshold,found.data());
      require(lower==at_most.size() && std::equal(at_most.begin(),at_most.end(),found.begin()),"selection up to a threshold differs");
    }
  }
}
// The dispatched SQ8 decoder returns the scalar floats for every code and row tail.
void sq8_decode_test() {
  using namespace tq::tieredq_detail;
  constexpr size_t rows=3;
  for (size_t d:{1u,15u,16u,37u,256u}) {
    SQ8Codec codec;
    std::vector<int8_t> codes(rows*d);
    for (size_t i=0;i<codes.size();++i) codes[i]=int8_t(uint8_t(i*7));
    for (size_t j=0;j<d;++j) { codec.scales.push_back(0.01f*float(j+1)); codec.offsets.push_back(std::sin(float(j))); }
    std::vector<float> decoded(rows*d),expected(rows*d);
    codec.decode(codes.data(),rows,decoded.data());
    sq8_decode_scalar(codes.data(),rows,d,codec.scales.data(),codec.offsets.data(),expected.data());
    require(decoded==expected,"SQ8 decode differs from the scalar decoder");
  }
}
void fast_cache_accounting_test() {
  using namespace tq::tieredq_detail;
  FastScanCache cache;
  cache.lookup=std::make_shared<FastScanLookupCache>();
  const size_t empty_lookup=fast_storage_bytes(cache);
  auto& lookup=*cache.lookup;
  lookup.projection.correction.reserve(101);lookup.groups.reserve(13);
  lookup.levels.resize(2);lookup.levels[1].reserve(17);
  require(fast_storage_bytes(cache)-empty_lookup==lookup.projection.correction.capacity()*sizeof(float)+
      lookup.groups.capacity()*sizeof(FastLookupGroup)+lookup.levels.capacity()*sizeof(std::vector<float>)+
      lookup.levels[1].capacity()*sizeof(float),"fast lookup shared state is unaccounted");
}
void reject_legacy_fast_payloads_test() {
  using namespace tq::tieredq_detail;
  constexpr uint32_t dimensions=8,documents=32;
  std::mt19937 random(7);
  std::normal_distribution<float> normal;
  std::vector<float> rows(documents*dimensions);
  for (auto& value:rows) value=normal(random);
  tq::TieredQConfig config{dimensions,16,4};
  config.fine_tiers=false;
  const auto codec=tq::TieredQ::train(config,rows.data(),documents);
  const auto path=std::filesystem::temp_directory_path()/("tieredq-legacy-codes-"+std::to_string(random()));
  for (uint32_t version:{2u,3u,4u,5u,6u,7u,99u}) {
    Writer writer;
    writer.u32(version);
    writer.u32(0);
    save_file(path.string(),codec.serialize(),writer.data,documents,fast_index_file_kind);
    bool rejected=false;
    try { tq::TieredQIndex::load(path.string()); }
    catch (const std::exception& e) {
      rejected=std::string(e.what()).find("unsupported fast payload version")!=std::string::npos;
    }
    std::filesystem::remove(path);
    require(rejected,"legacy fast payload version did not trigger the unsupported payload error");
  }
}
void streaming_search_test(uint32_t code_bits,uint32_t max_scan_bits,bool fast_mode=false) {
  constexpr uint32_t dimensions=8,centroids=4;
  constexpr size_t training_rows=128,documents=4109,query_count=17;
  std::mt19937 random(17);
  std::normal_distribution<float> normal;
  std::vector<float> training(training_rows*dimensions),rows(documents*dimensions),queries(query_count*dimensions);
  for (auto& value:training) value=normal(random);
  for (auto& value:rows) value=normal(random);
  for (auto& value:queries) value=normal(random);
  std::fill_n(queries.data(),dimensions,0);
  for (size_t row=1;row<documents;row+=2) std::copy_n(rows.data(),dimensions,rows.data()+row*dimensions);
  auto codec=tq::TieredQ::train({dimensions,code_bits,centroids,false,max_scan_bits},training.data(),training_rows);
  tq::TieredQIndex index(std::move(codec),fast_mode ? tq::TieredQIndexMode::fast : tq::TieredQIndexMode::full);
  index.add(rows.data(),documents);
  index.build_fast_scan();
  if (!index.has_fast_scan()) return;
  for (size_t k:{size_t(1),size_t(10),documents+1}) {
    const size_t found=std::min(k,documents);
    std::vector<float> scores(query_count*found);
    std::vector<uint32_t> ids(query_count*found);
    index.search_batch_fast(queries.data(),query_count,k,scores.data(),ids.data());
    for (size_t query=0;query<query_count;++query) {
      const auto hits=index.search_fast(queries.data()+query*dimensions,k);
      for (size_t hit=0;hit<found;++hit) {
        const size_t offset=query*found+hit;
        require(ids[offset]==hits[hit].id && scores[offset]==hits[hit].score,"streamed batch differs from single");
        if (!query) require(ids[offset]==hit,"zero-query ties do not retain lowest ids");
      }
    }
  }
}
} // namespace
void tieredq_search_tests() {
  selection_kernels_test();
  sq8_decode_test();
  fast_cache_accounting_test();
  reject_legacy_fast_payloads_test();
  streaming_search_test(48,8,true);
  streaming_search_test(16,4);
  streaming_search_test(64,8);
  streaming_search_test(16,4,true);
  streaming_search_test(64,8,true);
  streaming_search_test(56,8,true);
}
