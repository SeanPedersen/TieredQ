// Unit tests for unified multi-manifold TieredQ VQ across TieredQ, TieredQIndex, TieredQIVFIndex, and IVFGraphIndex.
#include "tieredq/ivf_graph.h"
#include "tieredq/tieredq.h"
#include "ivf_graph_build.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void require(bool cond, const char* msg) {
  if (!cond) throw std::runtime_error(msg);
}

std::vector<float> make_manifold_data(size_t n, size_t d, size_t manifolds, uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> center_dist(0.0f, 3.0f);
  std::normal_distribution<float> major_dist(0.0f, 1.5f);
  std::normal_distribution<float> minor_dist(0.0f, 0.05f);
  std::vector<float> centers(manifolds * d);
  for (float& v : centers) v = center_dist(rng);

  std::vector<float> out(n * d);
  const size_t span = std::max<size_t>(4, d / manifolds);
  for (size_t i = 0; i < n; ++i) {
    const size_t m = i % manifolds;
    const size_t start = (m * span) % d;
    for (size_t j = 0; j < d; ++j) {
      const bool active = (j >= start && j < start + span);
      out[i * d + j] = centers[m * d + j] + (active ? major_dist(rng) : minor_dist(rng));
    }
  }
  return out;
}

float recall_at_k(const std::vector<float>& data, size_t n, size_t d, const std::vector<float>& queries,
                  size_t nq, tq::TieredQMetric metric, const uint32_t* ids, size_t k) {
  auto exact_score = [&](const float* q, const float* x) {
    if (metric == tq::TieredQMetric::l2) {
      double s = 0.0;
      for (size_t j = 0; j < d; ++j) { const double df = double(q[j]) - x[j]; s -= df * df; }
      return s;
    }
    double dot = 0.0, qn = 0.0, xn = 0.0;
    for (size_t j = 0; j < d; ++j) { dot += double(q[j]) * x[j]; qn += double(q[j]) * q[j]; xn += double(x[j]) * x[j]; }
    if (metric == tq::TieredQMetric::cosine) return dot / (std::sqrt(qn * xn) + 1e-12);
    return dot;
  };
  size_t hits = 0;
  for (size_t q = 0; q < nq; ++q) {
    std::vector<std::pair<double, uint32_t>> gt(n);
    for (size_t i = 0; i < n; ++i) gt[i] = {exact_score(queries.data() + q * d, data.data() + i * d), uint32_t(i)};
    std::partial_sort(gt.begin(), gt.begin() + k, gt.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    for (size_t i = 0; i < k; ++i) {
      for (size_t j = 0; j < k; ++j) {
        if (ids[q * k + i] == gt[j].second) { ++hits; break; }
      }
    }
  }
  return float(hits) / float(nq * k);
}

void test_metric_end_to_end(tq::TieredQMetric metric) {
  constexpr size_t n = 1024, d = 32, nq = 16, k = 10;
  const auto data = make_manifold_data(n, d, 4, 17);
  const auto queries = make_manifold_data(nq, d, 4, 19);

  tq::TieredQConfig cfg;
  cfg.dimensions = uint32_t(d);
  cfg.code_bits = uint32_t(d * 2);
  cfg.metric = metric;
  cfg.fine_tiers = false;
  cfg.manifolds = 4;

  const auto codec = tq::TieredQ::train(cfg, data.data(), n, 42);
  require(codec.manifolds() >= 2 && codec.manifolds() <= 4, "expected multi-manifold codec");
  require(codec.config().num_centroids <= 256, "total centroids must fit in uint8");

  // 1. Standalone VQ codec: encode, decode, query, score, serialize/deserialize
  const auto encoded = codec.encode(data.data(), n);
  require(encoded.size() == n * codec.bytes_per_vector(), "encoded byte length mismatch");
  std::vector<float> decoded(n * d);
  codec.decode(encoded.data(), n, decoded.data());
  for (float v : decoded) require(std::isfinite(v), "nonfinite decoded value");

  const auto codec_bytes = codec.serialize();
  const auto restored_codec = tq::TieredQ::deserialize(codec_bytes);
  require(restored_codec.manifolds() == codec.manifolds(), "restored manifold count mismatch");
  require(restored_codec.code_bytes() == codec.code_bytes(), "restored code_bytes mismatch");

  const auto q0 = codec.query(queries.data());
  const auto q0_r = restored_codec.query(queries.data());
  std::vector<float> s0(n), s0_r(n);
  codec.score(encoded.data(), n, q0, s0.data());
  restored_codec.score(encoded.data(), n, q0_r, s0_r.data());
  for (size_t i = 0; i < n; ++i)
    require(std::fabs(s0[i] - s0_r[i]) <= 1e-5f * (1.0f + std::fabs(s0[i])), "codec score roundtrip mismatch");

  // 2. Flat TieredQIndex (fast mode, incremental add, save/load)
  tq::TieredQIndex flat(codec, tq::TieredQIndexMode::fast);
  flat.add(data.data(), n / 2);
  flat.add(data.data() + (n / 2) * d, n - n / 2);
  require(flat.size() == n, "flat multi-manifold size mismatch");
  require(flat.storage_bytes() > 0, "flat storage_bytes must be positive");
  std::vector<float> flat_scores(nq * k);
  std::vector<uint32_t> flat_ids(nq * k);
  flat.search_batch(queries.data(), nq, k, flat_scores.data(), flat_ids.data());
  const float r_flat = recall_at_k(data, n, d, queries, nq, metric, flat_ids.data(), k);
  require(r_flat >= 0.70f, "flat multi-manifold recall too low");

  const auto tmp_dir = std::filesystem::temp_directory_path();
  const std::string flat_path = (tmp_dir / ("tq_mm_flat_" + std::to_string(int(metric)) + ".tq")).string();
  flat.save(flat_path);
  const auto loaded_flat = tq::TieredQIndex::load(flat_path);
  std::remove(flat_path.c_str());
  std::vector<float> lf_scores(nq * k);
  std::vector<uint32_t> lf_ids(nq * k);
  loaded_flat.search_batch(queries.data(), nq, k, lf_scores.data(), lf_ids.data());
  require(lf_ids == flat_ids, "flat multi-manifold save/load id mismatch");

  // 3. TieredQIVFIndex with lists == 0 (implicit centroid) and lists == 32 (flat global IVF lists)
  for (uint32_t lists : {0u, 32u}) {
    tq::TieredQIVFIndex ivf(codec, lists, 7);
    ivf.build(data.data(), n);
    require(ivf.size() == n, "ivf multi-manifold size mismatch");
    require(ivf.storage_bytes() > 0, "ivf storage_bytes must be positive");
    const size_t np = std::min<size_t>(ivf.lists(), 16);
    std::vector<float> ivf_scores(nq * k);
    std::vector<uint32_t> ivf_ids(nq * k);
    ivf.search_batch(queries.data(), nq, k, np, ivf_scores.data(), ivf_ids.data());
    const float r_ivf = recall_at_k(data, n, d, queries, nq, metric, ivf_ids.data(), k);
    require(r_ivf >= 0.55f, "ivf multi-manifold recall too low");

    const auto single = ivf.search(queries.data(), k, np);
    require(single.size() == k, "single ivf hit count mismatch");
    for (size_t i = 0; i < k; ++i) require(single[i].id == ivf_ids[i], "single vs batch ivf mismatch");

    const auto ser = ivf.serialize();
    const auto deser = tq::TieredQIVFIndex::deserialize(ser);
    std::vector<float> ds_scores(nq * k);
    std::vector<uint32_t> ds_ids(nq * k);
    deser.search_batch(queries.data(), nq, k, np, ds_scores.data(), ds_ids.data());
    require(ds_ids == ivf_ids, "ivf multi-manifold deserialize id mismatch");

    const std::string ivf_path = (tmp_dir / ("tq_mm_ivf_" + std::to_string(int(metric)) + "_" + std::to_string(lists) + ".tq")).string();
    ivf.save(ivf_path);
    const auto loaded_ivf = tq::TieredQIVFIndex::load(ivf_path);
    std::remove(ivf_path.c_str());
    std::vector<float> li_scores(nq * k);
    std::vector<uint32_t> li_ids(nq * k);
    loaded_ivf.search_batch(queries.data(), nq, k, np, li_scores.data(), li_ids.data());
    require(li_ids == ivf_ids, "ivf multi-manifold load id mismatch");
  }
}

void test_auto_selector_and_ivf_graph() {
  // Small isotropic Gaussian sample: automatic selector must stay M == 1.
  constexpr size_t d = 32;
  std::mt19937 rng(123);
  std::normal_distribution<float> nd;
  std::vector<float> iso(4096 * d);
  for (float& v : iso) v = nd(rng);
  tq::TieredQConfig iso_cfg;
  iso_cfg.dimensions = uint32_t(d);
  iso_cfg.code_bits = uint32_t(d * 2);
  iso_cfg.metric = tq::TieredQMetric::l2;
  iso_cfg.manifolds = 0;
  iso_cfg.expected_rows = 100000;
  const auto iso_model = tq::TieredQ::train(iso_cfg, iso.data(), 4096, 42);
  require(iso_model.manifolds() == 1, "automatic selector should keep M=1 on isotropic Gaussian");

  // High-dimensional isotropic Gaussian (d large relative to per-manifold rows): the held-out gate must not
  // overfit sample covariance noise like the old in-sample gate did on GloVe (#85).
  {
    constexpr size_t hd = 160, hn = 4096;
    std::vector<float> iso_hi(hn * hd);
    for (float& v : iso_hi) v = nd(rng);
    tq::TieredQConfig hi_cfg;
    hi_cfg.dimensions = uint32_t(hd);
    hi_cfg.code_bits = uint32_t(hd * 2);
    hi_cfg.metric = tq::TieredQMetric::cosine;
    hi_cfg.manifolds = 0;
    hi_cfg.expected_rows = 1000000;
    const auto hi_model = tq::TieredQ::train(hi_cfg, iso_hi.data(), hn, 42);
    require(hi_model.manifolds() == 1, "automatic selector should keep M=1 on high-d isotropic Gaussian");
  }

  // Strong multi-manifold sample with large expected_rows: automatic selector must activate M > 1.
  const auto structured = make_manifold_data(4096, d, 4, 31);
  tq::TieredQConfig st_cfg = iso_cfg;
  st_cfg.expected_rows = 100000;
  const auto st_model = tq::TieredQ::train(st_cfg, structured.data(), 4096, 42);
  require(st_model.manifolds() > 1, "automatic selector should activate M>1 on strong multi-manifold data");

  // Same structured data under tiny expected_rows: below min_auto_rows stays at M == 1.
  tq::TieredQConfig small_cfg = iso_cfg;
  small_cfg.expected_rows = 4096;
  const auto small_model = tq::TieredQ::train(small_cfg, structured.data(), 4096, 42);
  require(small_model.manifolds() == 1, "automatic selector should keep M=1 when expected_rows is small");

  // IVFGraphIndex with final_stage == tieredq (verifies compact 2B metadata + v5 roundtrip + search).
  tq::IVFGraphConfig gcfg;
  gcfg.dimensions = uint32_t(d);
  gcfg.coarse_lists = 16;
  gcfg.fine_per_coarse = 4;
  gcfg.final_stage = tq::IVFGraphFinal::tieredq;
  gcfg.final_code_bits = uint32_t(d * 2);
  gcfg.final_metric = tq::TieredQMetric::l2;
  gcfg.graph_k = 8;
  const auto graph = tq::IVFGraphIndex::build(gcfg, structured.data(), 1024);
  const auto gser = graph.serialize();
  const auto grest = tq::IVFGraphIndex::deserialize(gser);
  std::vector<float> sc1(10), sc2(10);
  std::vector<uint32_t> id1(10), id2(10);
  const auto sp = graph.search_params(1.0);
  graph.search(structured.data(), 1, 10, sp, sc1.data(), id1.data());
  grest.search(structured.data(), 1, 10, sp, sc2.data(), id2.data());
  require(id1 == id2, "IVFGraphIndex compact 2B tieredq serialize/deserialize mismatch");
}

// IVFGraph keeps one manifold, which its batched query projection needs, even where the automatic selector splits.
void test_ivf_graph_single_manifold() {
  constexpr size_t n = 32768, d = 32;  // the selector's minimum row count
  const auto data = make_manifold_data(n, d, 4, 31);
  tq::TieredQConfig automatic;
  automatic.dimensions = uint32_t(d);
  automatic.code_bits = uint32_t(d * 2);
  automatic.metric = tq::TieredQMetric::l2;
  automatic.manifolds = 0;
  require(tq::TieredQ::train(automatic, data.data(), n, 42).manifolds() > 1, "test data must activate the selector");

  tq::IVFGraphIndex::State state;
  state.config.dimensions = uint32_t(d);
  state.config.final_stage = tq::IVFGraphFinal::tieredq;
  state.config.final_code_bits = automatic.code_bits;
  state.config.final_metric = automatic.metric;
  state.rows = n;
  state.ids.resize(n);
  std::iota(state.ids.begin(), state.ids.end(), 0u);
  tq::ivf_graph::encode_final(state, data.data());
  require(state.tq_codec->manifolds() == 1, "IVFGraph final codec must use one manifold");
}

#if defined(__linux__)
size_t read_rss_anon_bytes() {
  std::ifstream in("/proc/self/status");
  std::string line;
  while (std::getline(in, line)) {
    if (line.rfind("RssAnon:", 0) == 0) {
      std::istringstream ss(line.substr(8));
      size_t kb = 0;
      ss >> kb;
      return kb * 1024;
    }
  }
  return 0;
}

void test_load_rss_trimmed() {
  // Verify streaming load + release_freed_heap keeps loaded RSS near actual storage (no full-bucket heap leak).
  constexpr size_t n = 32768, d = 64;
  const auto data = make_manifold_data(n, d, 4, 71);
  tq::TieredQConfig cfg;
  cfg.dimensions = uint32_t(d);
  cfg.code_bits = uint32_t(d * 2);
  cfg.metric = tq::TieredQMetric::l2;
  cfg.fine_tiers = false;
  cfg.manifolds = 4;

  const auto tmp_dir = std::filesystem::temp_directory_path();
  const std::string flat_path = (tmp_dir / "tq_mm_rss_flat.tq").string();
  const std::string ivf_path = (tmp_dir / "tq_mm_rss_ivf.tq").string();
  {
    const auto codec = tq::TieredQ::train(cfg, data.data(), 4096, 7);
    tq::TieredQIndex flat(codec, tq::TieredQIndexMode::fast);
    flat.add(data.data(), n);
    flat.save(flat_path);
    tq::TieredQIVFIndex ivf(codec, 32, 7);
    ivf.build(data.data(), n);
    ivf.save(ivf_path);
  }
  const size_t flat_before = read_rss_anon_bytes();
  {
    const auto loaded = tq::TieredQIndex::load(flat_path);
    const size_t after = read_rss_anon_bytes();
    const size_t expected = loaded.storage_bytes() + loaded.codec().memory_bytes();
    const size_t growth = after > flat_before ? after - flat_before : 0;
    require(growth <= expected + (size_t(4) << 20), "flat multi-manifold load kept excessive freed heap");
  }
  const size_t ivf_before = read_rss_anon_bytes();
  {
    const auto loaded = tq::TieredQIVFIndex::load(ivf_path);
    const size_t after = read_rss_anon_bytes();
    const size_t expected = loaded.storage_bytes();
    const size_t growth = after > ivf_before ? after - ivf_before : 0;
    require(growth <= expected + (size_t(4) << 20), "IVF multi-manifold load kept excessive freed heap");
  }
  std::remove(flat_path.c_str());
  std::remove(ivf_path.c_str());
}
#endif
}  // namespace

void tieredq_manifolds_tests() {
  test_metric_end_to_end(tq::TieredQMetric::inner_product);
  test_metric_end_to_end(tq::TieredQMetric::cosine);
  test_metric_end_to_end(tq::TieredQMetric::l2);
  test_auto_selector_and_ivf_graph();
  test_ivf_graph_single_manifold();
#if defined(__linux__)
  test_load_rss_trimmed();
#endif
}
