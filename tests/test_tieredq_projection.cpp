// Compare regenerated lookup projections with the previous materialized coefficients, including SIMD tails.
// Weights stay bit-identical; centroid outputs are folded dot products checked within FP32 tolerance.
#include "tieredq_query_projection_x86.h"
#include "tieredq_centroid_dots.h"
#include <cmath>
#include <stdexcept>

// Compare panel projection with rounded row-major coefficients.
void check_basis_panels(size_t dimensions,size_t weights,const std::vector<float>& basis,
    const std::vector<float>& sigma,const std::vector<float>& mean,const std::vector<float>& centers,
    const std::vector<float>& norms,const std::vector<float>& query) {
  using namespace tq::tieredq_detail;
  std::vector<uint16_t> half(basis.size());
  std::vector<float> rounded(basis.size());
  for (size_t i=0;i<basis.size();++i) { half[i]=half_encode(basis[i]); rounded[i]=half_decode(half[i]); }
  const auto panels=basis_panels_from_rows(half,dimensions,weights);
  if (basis_rows_from_panels(panels,dimensions,weights)!=half || !basis_panel_padding_zero(panels,dimensions,weights))
    throw std::runtime_error("basis panels do not round-trip");
  const FastQueryBasis binary16{panels,sigma,centers,norms,dimensions};
  const auto half_map=build_fast_query_projection(dimensions,binary16,mean);
  // Every query tile height and every ISA keeps each query's weights; unfolded panels match the codec's rounding.
  constexpr size_t batch=11;
  std::vector<float> queries(batch*dimensions),unfolded(batch*weights);
  for (size_t i=0;i<queries.size();++i) queries[i]=std::cos(float(3*i+1));
  const auto tiles=project_fast_queries(half_map,queries.data(),batch,binary16);
  project_basis_panels({panels.data(),dimensions,weights,nullptr,queries.data(),dimensions,unfolded.data(),weights},batch);
  std::vector<float> folded(weights);
  for (size_t row=0;row<batch;++row) {
    const float* x=queries.data()+row*dimensions;
    if (tiles[row]!=project_fast_query(half_map,x,binary16)) throw std::runtime_error("query tile changes binary16 weights");
    std::vector<float> plain(weights,0);
    for (size_t i=0;i<dimensions;++i) for (size_t r=0;r<weights;++r) plain[r]=plain[r]+x[i]*rounded[i*weights+r];
    if (!std::equal(plain.begin(),plain.end(),unfolded.begin()+row*weights)) throw std::runtime_error("unfolded panel projection differs");
    project_queries_scalar({panels.data(),dimensions,weights,sigma.data(),x,dimensions,folded.data(),weights},1);
    if (!std::equal(folded.begin(),folded.end(),tiles[row].begin())) throw std::runtime_error("scalar panel projection differs");
  }
  std::vector<float> decoded(basis.size());
  half_decode_row(half.data(),decoded.data(),half.size());
  if (decoded!=rounded) throw std::runtime_error("binary16 row decode differs");
}

// Every batch height returns the bits of the plain ascending-dimension sum, including centroid and dimension tails.
void check_centroid_dots() {
  constexpr size_t tallest=tq::tieredq_detail::centroid_query_lanes;
  for (size_t dimensions:{1u,3u,4u,37u,64u}) for (size_t centroids:{1u,15u,16u,19u,48u}) {
    std::vector<float> centers(centroids*dimensions),queries(tallest*dimensions);
    for (size_t i=0;i<centers.size();++i) centers[i]=std::sin(float(7*i+1));
    for (size_t i=0;i<queries.size();++i) queries[i]=std::cos(float(3*i+1));
    for (size_t rows=1;rows<=tallest;++rows) {
      size_t emitted=0;
      tq::tieredq_detail::for_each_centroid_dot(queries.data(),rows,centers.data(),centroids,dimensions,
          [&](size_t id,size_t row,float dot) {
        float expected=0;
        for (size_t i=0;i<dimensions;++i) expected+=queries[row*dimensions+i]*centers[id*dimensions+i];
        if (dot!=expected) throw std::runtime_error("centroid dot depends on the query batch");
        ++emitted;
      });
      if (emitted!=rows*centroids) throw std::runtime_error("centroid dots are incomplete");
    }
  }
}

void tieredq_projection_tests() {
  using namespace tq::tieredq_detail;
  check_centroid_dots();
  constexpr size_t dimensions=37,centroids=19;
  for (size_t weights:{1u,7u,8u,15u,16u,17u,40u,918u}) {
    std::vector<float> basis(dimensions*weights),sigma(weights),mean(weights),centers(dimensions*centroids),norms(centroids),query(dimensions);
    for (size_t i=0;i<basis.size();++i) basis[i]=std::sin(float(i));
    for (size_t i=0;i<weights;++i) { sigma[i]=std::cos(float(i));mean[i]=std::sin(float(i+1)); }
    for (size_t i=0;i<centers.size();++i) centers[i]=std::cos(float(i));
    for (size_t i=0;i<centroids;++i) norms[i]=float(i);
    for (size_t i=0;i<dimensions;++i) query[i]=std::sin(float(i+3));
    std::vector<uint16_t> half(basis.size());
    for (size_t i=0;i<basis.size();++i) {
      half[i]=half_encode(basis[i]);
      basis[i]=half_decode(half[i]);
    }
    const auto panels=basis_panels_from_rows(half,dimensions,weights);
    const FastQueryBasis source{panels,sigma,centers,norms,dimensions};
    const auto map=build_fast_query_projection(dimensions,source,mean);
    if (map.allocated_bytes()!=dimensions*sizeof(float))
      throw std::runtime_error("compact projection retains per-centroid panels");
    std::vector<float> expected(weights+2*centroids,0),term_magnitude(expected.size(),0);
    for (size_t i=0;i<dimensions;++i) {
      float correction=0;
      for (size_t rank=0;rank<weights;++rank) correction+=basis[i*weights+rank]*mean[rank];
      for (size_t rank=0;rank<weights;++rank) expected[rank]+=query[i]*(basis[i*weights+rank]*sigma[rank]);
      for (size_t cid=0;cid<centroids;++cid) {
        const float shifted=query[i]*(centers[cid*dimensions+i]+correction);
        const float norm=2*norms[cid];
        const float scaled=query[i]*(norm>0 ? centers[cid*dimensions+i]/norm : 0);
        expected[weights+cid]+=shifted; term_magnitude[weights+cid]+=std::fabs(shifted);
        expected[weights+centroids+cid]+=scaled; term_magnitude[weights+centroids+cid]+=std::fabs(scaled);
      }
    }
    const auto actual_query=project_fast_query(map,query.data(),source);
    if (!std::equal(actual_query.begin(),actual_query.begin()+weights,expected.begin()))
      throw std::runtime_error("compact projection changes materialized FP32 weight results");
    // Centroid outputs are folded dot products: equal up to FP32 reassociation of a d-term sum.
    constexpr float reassociation_tolerance=1e-5f;
    for (size_t col=weights;col<expected.size();++col)
      if (std::fabs(actual_query[col]-expected[col])>reassociation_tolerance*(term_magnitude[col]+1e-30f))
        throw std::runtime_error("folded centroid projection differs");
    for (size_t length:{size_t(1),size_t(15),size_t(16),size_t(33),dimensions}) {
      double reference=0,magnitude=0;
      for (size_t i=0;i<length;++i) { reference+=double(query[i])*centers[i]; magnitude+=std::fabs(double(query[i])*centers[i]); }
      auto close=[&](float value) { return std::fabs(value-reference)<=1e-6*(magnitude+1); };
      if (!close(fast_query_dot(query.data(),centers.data(),length))) throw std::runtime_error("centroid dot product differs");
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
      if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && !close(fast_query_dot_avx2(query.data(),centers.data(),length)))
        throw std::runtime_error("AVX2 centroid dot product differs");
      if (__builtin_cpu_supports("avx512f") && !close(fast_query_dot_avx512(query.data(),centers.data(),length)))
        throw std::runtime_error("AVX512 centroid dot product differs");
#endif
    }
    check_basis_panels(dimensions,weights,basis,sigma,mean,centers,norms,query);
  }
}
