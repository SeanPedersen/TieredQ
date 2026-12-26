// Streaming fast search crosses document/query tiles without changing scores, ties or ownership.
#include "tieredq/tieredq.h"
#include "tieredq_scan_fast_scalar.h"
#include "tieredq_fast_storage.h"
#include "tieredq_train_codebook_data.h"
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
  fast_cache_accounting_test();
  reject_legacy_fast_payloads_test();
  streaming_search_test(48,8,true);
  streaming_search_test(16,4);
  streaming_search_test(64,8);
  streaming_search_test(16,4,true);
  streaming_search_test(64,8,true);
  streaming_search_test(56,8,true);
}
