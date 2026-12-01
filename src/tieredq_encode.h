// encoding: fused FP32 assignment/projection, coarse-to-fine scale search and ordered quantization, projected FP64
// correction.
#pragma once
#include "tieredq_layout.h"
#include "tieredq_lookup_layout.h"
#include "tieredq_profile.h"
#include "tieredq_encode_grid.h"
#include "tieredq_encode_float.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <mutex>
#include <vector>

namespace tq::tieredq_detail {
struct EncodingModel {
  size_t dimensions;
  const std::vector<float>& centroids;
  const std::vector<float>& mean;
  const std::vector<float>& sigma;
  const std::vector<std::vector<float>>& levels;
  const std::vector<TieredQTier>& tiers;
  // Scale search reads every stride-th rank of each tier (TieredQConfig::scale_search_stride); 1 reads all ranks.
  size_t scale_search_stride = 1;
};
struct EncoderState {
  const TieredQPanels& fused_panels;
  const std::vector<double>& centroid_projections;
  const std::vector<double>& half_norms;
  size_t projection_stride() const { return centroid_projections.size()/half_norms.size(); }
};
// Owned encoder-only state derived from an immutable model; serving never reads it.
struct EncoderData {
  TieredQPanels fused_panels;
  std::vector<double> centroid_projections, half_norms;
  EncoderState view() const { return {fused_panels,centroid_projections,half_norms}; }
  size_t bytes() const {
    return fused_panels.data.capacity()*sizeof(float)+(centroid_projections.capacity()+half_norms.capacity())*sizeof(double);
  }
};
// Builds EncoderData on first use and keeps it; copies of one model share the instance.
class LazyEncoder {
 public:
  template<class Build> const EncoderData& get(Build build) {
    std::call_once(once_,[&] { data_=build(); ready_.store(true,std::memory_order_release); });
    return data_;
  }
  size_t bytes() const { return sizeof(*this)+(ready_.load(std::memory_order_acquire) ? data_.bytes() : 0); }
 private:
  std::once_flag once_;
  std::atomic<bool> ready_{false};
  EncoderData data_;
};
// The ranks a strided scale search reads, as a compact model: every stride-th rank of each tier, at least one per tier,
// so every bit width keeps a say in the scale. Empty for stride 1.
struct ScaleSearchSample {
  std::vector<size_t> ranks;
  std::vector<TieredQTier> tiers;
  std::vector<float> sigma;
  std::vector<double> v, z;
  ScaleSearchSample(const EncodingModel& model) {
    if (model.scale_search_stride<=1) return;
    for (const auto& tier:model.tiers) {
      auto sampled=tier; sampled.start=uint32_t(ranks.size()); sampled.dimensions=0;
      for (size_t j=0;j<tier.dimensions;j+=model.scale_search_stride) {
        ranks.push_back(tier.start+j); sigma.push_back(model.sigma[tier.start+j]); ++sampled.dimensions;
      }
      tiers.push_back(sampled);
    }
    v.resize(ranks.size()); z.resize(ranks.size());
  }
  bool empty() const { return ranks.empty(); }
};
struct EncodingWorkspace {
  std::vector<double> v, z, chosen;
  std::vector<uint32_t> chosen_codes;
  std::array<std::vector<double>,widest_fine_code_bits+1> thresholds;
  std::array<std::array<double,16>,5> small_levels{};
  ScaleSearchSample sample;
  explicit EncodingWorkspace(const EncodingModel& model)
      : v(model.sigma.size()), z(v.size()), chosen(v.size()), chosen_codes(v.size()), sample(model) {
    for (size_t b=1;b<model.levels.size();++b) {
      const auto& levels=model.levels[b];
      if (b<small_levels.size()) std::copy(levels.begin(),levels.end(),small_levels[b].begin());
      for (size_t i=0;i+1<levels.size();++i)
        thresholds[b].push_back((double(levels[i])+levels[i+1])/2);
    }
  }
};
// Model and workspace views of the sampled ranks, shaped like EncodingModel and EncodingWorkspace for the grid kernels.
struct SampledModel {
  const std::vector<TieredQTier>& tiers; const std::vector<float>& sigma; const std::vector<std::vector<float>>& levels;
};
struct SampledWork {
  const std::vector<double>& v; const std::vector<double>& z;
  const std::array<std::vector<double>,widest_fine_code_bits+1>& thresholds;
  const std::array<std::array<double,16>,5>& small_levels;
};
// Coarse-to-fine search over the fixed grid: every coarse_grid_stride-th point plus the last, then the points within
// fine_grid_radius of the coarse winner (14 of 49 scores). On DBpedia-OpenAI-100k and landmark-nomic-760k it matched
// the exhaustive search's recall@10 within 0.1 pt and built 1.4-2.4x faster (#69).
constexpr size_t coarse_grid_stride=7,fine_grid_radius=3;
static_assert((scale_grid_points-1)/coarse_grid_stride+2<=scale_grid_lanes,"coarse grid fits one batch");
static_assert(2*fine_grid_radius<=scale_grid_lanes,"fine grid fits one batch");
struct GridChoice { double energy=-INFINITY, dot=0; size_t point=0; };
// Scores grid points points[0, count) and keeps the highest energy; ties keep the lower point.
template<class Model,class Work>
void score_grid_points(const Model& model,const Work& work,TieredQKernel kernel,
                       const std::array<size_t,scale_grid_lanes>& points,size_t count,GridChoice& choice) {
  std::array<double,scale_grid_lanes> scales{},dots{},norms{};
  for (size_t i=0;i<scale_grid_lanes;++i) scales[i]=scale_grid()[points[std::min(i,count-1)]];
  scale_grid_terms(model,work,dots.data(),norms.data(),kernel,scales.data(),count);
  for (size_t i=0;i<count;++i) {
    const double energy=dots[i]*dots[i]/std::max(norms[i],1e-30);
    if (energy>choice.energy || (energy==choice.energy && points[i]<choice.point))
      choice={energy,dots[i],points[i]};
  }
}
template<class Model,class Work>
GridChoice coarse_to_fine_grid(const Model& model,const Work& work,TieredQKernel kernel) {
  GridChoice choice;
  std::array<size_t,scale_grid_lanes> points{};
  size_t count=0;
  for (size_t point=0;point<scale_grid_points;point+=coarse_grid_stride) points[count++]=point;
  if (points[count-1]!=scale_grid_points-1) points[count++]=scale_grid_points-1;
  score_grid_points(model,work,kernel,points,count,choice);
  const size_t center=choice.point;
  count=0;
  for (size_t offset=1;offset<=fine_grid_radius;++offset) {
    if (center>=offset) points[count++]=center-offset;
    if (center+offset<scale_grid_points) points[count++]=center+offset;
  }
  if (count) score_grid_points(model,work,kernel,points,count,choice);
  return choice;
}
inline double scale_grid_search(const EncodingModel& model,double rms,EncodingWorkspace& work,
                              TieredQKernel kernel=TieredQKernel::automatic) {
  for (auto& value:work.z) value/=rms;
  auto& sample=work.sample;
  for (size_t i=0;i<sample.ranks.size();++i) { sample.v[i]=work.v[sample.ranks[i]]; sample.z[i]=work.z[sample.ranks[i]]; }
  const GridChoice choice=sample.empty() ? coarse_to_fine_grid(model,work,kernel)
      : coarse_to_fine_grid(SampledModel{sample.tiers,sample.sigma,model.levels},
                            SampledWork{sample.v,sample.z,work.thresholds,work.small_levels},kernel);
  const double scale=scale_grid()[choice.point];
  double dot=0;
  for (const auto& tier:model.tiers) for (size_t j=0;j<tier.dimensions;++j) {
    const size_t r=tier.start+j;
    const unsigned code=quantize_code(work.z[r]*scale,work.thresholds[tier.bits]);
    work.chosen_codes[r]=code; work.chosen[r]=double(model.levels[tier.bits][code])*model.sigma[r];
    dot+=work.v[r]*work.chosen[r];
  }
  // A sampled search scored only part of the row; the stored factor needs the dot over every rank.
  return sample.empty() ? choice.dot : dot;
}
inline void quantize_row(const EncodingModel& model,const Layout& layout,const double* projection,
                             size_t cid,uint8_t* doc,EncodingWorkspace& work,TieredQKernel kernel) {
  const size_t m=model.sigma.size();
  double square=0,numerator=0;
  for (size_t r=0;r<m;++r) {
    work.v[r]=projection[r]-model.mean[r];
    work.z[r]=work.v[r]/model.sigma[r];
    square+=work.z[r]*work.z[r]; numerator+=work.v[r]*work.v[r];
  }
  const double rms=std::sqrt(square/m)+1e-30;
  const double best_dot=scale_grid_search(model,rms,work,kernel);
  std::fill_n(doc,layout.code_bytes+layout.metadata_bytes(),0); doc[layout.centroid_offset()]=uint8_t(cid);
  for (const auto& tier:model.tiers) for (size_t j=0;j<tier.dimensions;++j)
    write_code(doc,tier.bit_offset+j*tier.bits,tier.bits,work.chosen_codes[tier.start+j]);
  layout.store_half(doc,layout.factor_offset(),std::fabs(best_dot)>1e-12 ? numerator/best_dot : 0);
  const double factor=layout.factor(doc);
  for (size_t r=0;r<m;++r) work.chosen[r]=model.mean[r]+factor*work.chosen[r];
}
inline void encode_block(const EncodingModel& model,const EncoderState& encoder,const Layout& layout,const float* rows,size_t count,
                            uint8_t* output,float* corrections,TieredQKernel kernel=TieredQKernel::automatic, StageProfile* sink=nullptr) {
  StageProfile profile("tieredq_encode_worker_seconds",sink);
  const size_t d=model.dimensions,m=model.sigma.size(),stride=layout.code_bytes+layout.metadata_bytes();
  const size_t projection_stride=encoder.projection_stride(),fused_stride=encoder.fused_panels.padded_columns();
  std::vector<float> fused(count*fused_stride);
  std::vector<double> projected(m);
  profile.mark("workspace");
  float_matrix(rows,count,d,encoder.fused_panels,fused.data(),fused_stride,kernel);
  std::vector<double> dots(fused.begin(),fused.end());
  // Finite FP32 inputs can overflow a dot product; retain the FP64 range on that rare block.
  if (!std::all_of(dots.begin(),dots.end(),[](double value) { return std::isfinite(value); })) {
    const std::vector<double> input(rows,rows+count*d);
    ordered_matrix(input.data(),count,encoder.fused_panels,dots.data(),kernel);
  }
  profile.mark("assignment_projection");
  EncodingWorkspace work(model);
  for (size_t i=0;i<count;++i) {
    size_t cid=0; double best=INFINITY;
    for (size_t c=0;c<encoder.half_norms.size();++c) {
      const double distance=encoder.half_norms[c]-dots[i*fused_stride+m+c];
      if (distance<best) { best=distance; cid=c; }
    }
    const double* shift=encoder.centroid_projections.data()+cid*projection_stride;
    for (size_t r=0;r<m;++r) projected[r]=double(dots[i*fused_stride+r])-shift[r];
    uint8_t* doc=output+i*stride;
    quantize_row(model,layout,projected.data(),cid,doc,work,kernel);
    const float* center=model.centroids.data()+cid*d;
    double exact=0,decoded=0;
    for (size_t j=0;j<d;++j) exact+=(double(rows[i*d+j])-center[j])*center[j];
    for (size_t r=0;r<m;++r) decoded+=work.chosen[r]*shift[r];
    layout.store_half(doc,layout.correction_offset(),exact-decoded);
    if (corrections) corrections[i]=layout.correction(doc);
  }
  profile.mark("quantization_correction");
}
} // namespace tq::tieredq_detail
