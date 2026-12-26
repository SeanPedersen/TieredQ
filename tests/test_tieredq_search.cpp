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
  const size_t empty=fast_storage_bytes(cache);
  cache.tier_of.reserve(29);cache.level_scale.reserve(7);
  require(fast_storage_bytes(cache)-empty==cache.tier_of.capacity()+cache.level_scale.capacity()*sizeof(float),
          "fast cache geometry is unaccounted");
  cache.lookup=std::make_shared<FastScanLookupCache>();
  const size_t empty_lookup=fast_storage_bytes(cache);
  auto& lookup=*cache.lookup;
  lookup.projection.correction.reserve(101);lookup.groups.reserve(13);
  lookup.levels.resize(2);lookup.levels[1].reserve(17);
  require(fast_storage_bytes(cache)-empty_lookup==lookup.projection.correction.capacity()*sizeof(float)+
      lookup.groups.capacity()*sizeof(FastLookupGroup)+lookup.levels.capacity()*sizeof(std::vector<float>)+
      lookup.levels[1].capacity()*sizeof(float),"fast lookup shared state is unaccounted");
}
std::vector<uint8_t> file_bytes(const std::filesystem::path& path) {
  std::ifstream in(path,std::ios::binary);
  return {std::istreambuf_iterator<char>(in),{}};
}
void reject_legacy_code_payloads_test() {
  using namespace tq::tieredq_detail;
  constexpr uint32_t dimensions=8,documents=32;
  std::mt19937 random(7);
  std::normal_distribution<float> normal;
  std::vector<float> rows(documents*dimensions);
  for (auto& value:rows) value=normal(random);
  tq::TieredQConfig config{dimensions,48,4};
  config.fine_tiers=false;
  const auto codec=tq::TieredQ::train(config,rows.data(),documents);
  const auto path=std::filesystem::temp_directory_path()/("tieredq-legacy-codes-"+std::to_string(random()));
  for (auto kind:{fast_byte_code_kind,fast_packed_code_kind}) {
    Writer writer;
    writer.u32(fast_payload_version);
    writer.u32(kind);
    writer.u32(0);
    save_file(path.string(),codec.serialize(),writer.data,documents,fast_index_file_kind);
    bool rejected=false;
    try { tq::TieredQIndex::load(path.string()); }
    catch (const std::exception& e) {
      rejected=std::string(e.what()).find("unsupported legacy packed/byte fast payload")!=std::string::npos;
    }
    std::filesystem::remove(path);
    require(rejected,"legacy fast code kind did not trigger the unsupported payload error");
  }
}
// Legacy signed int8 levels still load, append and resave unchanged.
void legacy_level_payload_test() {
  using namespace tq::tieredq_detail;
  constexpr size_t dimensions=13,documents=37,training_rows=128,centroids=4;
  constexpr uint32_t bits=5;
#if defined(__aarch64__)
  constexpr int level_max=arm_fast_level_max;
#else
  constexpr int level_max=x86_fast_level_max;
#endif
  std::mt19937 random(11);std::normal_distribution<float> normal;
  std::vector<float> training(training_rows*dimensions),rows(documents*dimensions);
  for (auto* values:{&training,&rows}) for (auto& value:*values) value=normal(random);
  // Legacy payloads belong to Lloyd-Max models, which keep the exact code lookup.
  tq::TieredQConfig config{dimensions,uint32_t(dimensions*bits),centroids,true};
  config.target_mode=tq::TieredQIndexMode::full; config.fine_tiers=false;
  auto codec=tq::TieredQ::train(config,training.data(),training_rows);
  const auto widest=std::max_element(codec.tiers().begin(),codec.tiers().end(),
      [](const auto& a,const auto& b){return a.bits<b.bits;})->bits;
  require(widest>lookup_code_bits && widest<widest_code_bits-1,"legacy level model is not mid-width");
  const auto books=gaussian_codebooks();
  const std::vector<std::vector<float>> levels(books.begin(),books.end());
  const auto encoded=codec.encode(rows.data(),documents);
  const auto cache=build_fast_scan_cache(levels,codec.tiers(),codec.coded_dimensions(),documents,
      codec.bytes_per_vector(),codec.code_bytes(),centroids,level_max,encoded.data());
  const auto directory=std::filesystem::temp_directory_path();
  const auto legacy_path=directory/"tieredq_legacy_levels.tq",resaved_path=directory/"tieredq_legacy_levels_resaved.tq";
  save_file(legacy_path.string(),codec.serialize(),serialize_fast_storage(*cache),documents,fast_index_file_kind);
  auto loaded=tq::TieredQIndex::load(legacy_path.string());
  require(loaded.has_fast_scan() && loaded.search_fast(rows.data(),5).size()==5,"legacy level payload does not search");
  auto check_scores=[&](const auto& reference) {
    const auto prepared=fast_scan_query_scalar(reference,codec,rows.data());
    std::vector<float> expected(reference.count);
    scan_fast_scalar_tile(reference,&prepared,1,0,reference.count,expected.data(),reference.count);
    const auto hits=loaded.search_fast(rows.data(),reference.count);
    for (const auto& hit:hits)
      require(hit.score==expected[hit.id],"legacy level payload changed scores");
  };
  check_scores(*cache);
  loaded.save(resaved_path.string());
  require(file_bytes(resaved_path)==file_bytes(legacy_path),"legacy level payload does not resave unchanged");
  loaded.add(rows.data(),1);
  append_fast_rows(*cache,levels,codec.tiers(),codec.bytes_per_vector(),codec.code_bytes(),centroids,encoded.data(),1);
  check_scores(*cache);
  loaded.save(resaved_path.string());
  const auto file=load_file(resaved_path.string(),fast_index_file_kind);
  Reader reader{file.payload};reader.u32();
  require(reader.u32()==fast_levels_kind && file.rows==documents+1,"appended legacy level payload changed kind");
  for (const auto& path:{legacy_path,resaved_path}) std::filesystem::remove(path);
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
  reject_legacy_code_payloads_test();
  legacy_level_payload_test();
  streaming_search_test(48,8,true);
  streaming_search_test(16,4);
  streaming_search_test(64,8);
  streaming_search_test(16,4,true);
  streaming_search_test(64,8,true);
  streaming_search_test(56,8,true);
}
