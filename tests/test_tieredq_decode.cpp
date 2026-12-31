// TieredQ::decode against an independent FP64 decoder read from the serialized model, across metrics, rates, fine tiers
// and local manifolds; batch and thread invariance; and score-equivalent rows against score().
#include "portable_normal.h"
#include "tieredq/tieredq.h"
#include "tieredq_io.h"
#include "tieredq_layout.h"
#include "tieredq_metric.h"
#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
using namespace tq;
constexpr uint32_t dimensions=96,centroids=8;
constexpr size_t train_rows=2048,rows=333,queries=8;
// Inverting the L2 lift amplifies FP32 rounding by the lift's condition number.
constexpr double default_tolerance=5e-6,l2_tolerance=1e-4;
double tolerance(const TieredQ& codec) { return codec.config().metric==TieredQMetric::l2 ? l2_tolerance : default_tolerance; }
void require(bool condition,const std::string& message) { if (!condition) throw std::runtime_error(message); }

// Four offset groups with decaying spectra, on different axes per group unless steep.
constexpr double decay=0.93,steep_decay=0.8;  // steep spectra allocate codes wider than 8 bits
std::vector<float> make_rows(size_t count,uint32_t seed,double axis_decay=decay) {
  constexpr size_t groups=4;
  std::mt19937 centers_random(5),random(seed);
  PortableNormal normal;
  std::vector<float> centers(groups*dimensions),data(count*dimensions);
  for (float& v:centers) v=2*normal(centers_random);
  for (size_t i=0;i<count;++i) for (uint32_t j=0;j<dimensions;++j) {
    const size_t group=i%groups,axis=axis_decay==steep_decay ? j : (j+group*dimensions/groups)%dimensions;
    data[i*dimensions+j]=centers[group*dimensions+j]+float(3*std::pow(axis_decay,axis))*normal(random);
  }
  return data;
}

// Textbook decoder: every array comes from the persisted model and every sum is FP64 in input order.
class ReferenceDecoder {
 public:
  explicit ReferenceDecoder(const TieredQ& codec): codec_(codec),metric_(codec.config().metric) {
    const auto bytes=codec.serialize();
    tieredq_detail::Reader r{bytes};
    for (int i=0;i<4;++i) r.u32();
    const auto format=r.u32();
    require(format==TieredQ::model_format || format==TieredQ::metric_model_format,"unexpected basis format");
    r.u32(); r.u32();
    const uint32_t tiers=r.u32();
    for (uint32_t i=0;i<tiers*5;++i) r.u32();
    centroids_=r.floats(); basis_=r.halves(); mean_=r.floats(); sigma_=r.floats();
    levels_.resize(r.u32());
    for (auto& table:levels_) table=r.floats();
    if (metric_!=TieredQMetric::l2) return;
    if (codec.fast_prefix_bits()) r.u32();
    r.u32();
    scale_=r.floats().at(0);
    const auto lower=r.floats();
    const size_t d=codec.model_dimensions();
    std::vector<float> base(d*d,0);
    for (size_t i=0,at=0;i<d;++i) for (size_t j=0;j<=i;++j) base[i*d+j]=lower[at++];
    inverse_=tieredq_detail::l2_query_map(base,d);
  }
  // Returns the row followed by its L2 offset (0 for other metrics).
  std::vector<double> decode(const uint8_t* code,const uint8_t* metadata,uint32_t centroid,bool corrected) const {
    const size_t d=codec_.model_dimensions(),m=codec_.coded_dimensions(),out_d=codec_.config().dimensions;
    const tieredq_detail::Layout layout{0};
    std::vector<double> projected(m),row(d);
    for (const auto& t:codec_.tiers()) for (uint32_t j=0;j<t.dimensions;++j) {
      const size_t r=t.start+j;
      const float level=levels_[t.bits][tieredq_detail::read_wide_code(code,t.bit_offset+j*t.bits,t.bits)];
      projected[r]=mean_[r]+double(layout.factor(metadata))*sigma_[r]*level;
    }
    const float* c=centroids_.data()+centroid*d;
    double norm=0;
    for (size_t j=0;j<d;++j) norm+=double(c[j])*c[j];
    const double weight=corrected && norm>0 ? 1+layout.correction(metadata)/norm : 1;
    for (size_t j=0;j<d;++j) {
      double residual=0;
      for (size_t r=0;r<m;++r) residual+=double(tieredq_detail::half_decode(basis_[j*m+r]))*projected[r];
      row[j]=weight*c[j]+residual;
    }
    if (metric_!=TieredQMetric::l2) { row.push_back(0); return row; }
    std::vector<double> out(d);
    for (size_t j=0;j<d;++j) {
      for (size_t k=0;k<d;++k) out[j]+=row[k]*inverse_[j*d+k];
      out[j]*=scale_;
    }
    out[out_d]*=scale_;
    return out;
  }

 private:
  const TieredQ& codec_;
  TieredQMetric metric_;
  std::vector<float> centroids_,mean_,sigma_,inverse_;
  std::vector<uint16_t> basis_;
  std::vector<std::vector<float>> levels_;
  double scale_=1;
};

struct Decoded { std::vector<float> rows,offsets; };
Decoded decode(const TieredQ& codec,const uint8_t* codes,size_t count,TieredQReconstruction mode) {
  Decoded out{std::vector<float>(count*dimensions),std::vector<float>(count)};
  codec.decode(codes,count,out.rows.data(),mode,out.offsets.data());
  return out;
}

void matches_reference(const TieredQ& codec,const std::vector<uint8_t>& codes,const std::string& label) {
  std::vector<ReferenceDecoder> references;
  for (size_t m=0;m<codec.manifolds();++m) references.emplace_back(codec.manifold(m));
  for (auto mode:{TieredQReconstruction::codes,TieredQReconstruction::score_equivalent}) {
    const auto actual=decode(codec,codes.data(),rows,mode);
    for (size_t i=0;i<rows;++i) {
      const uint8_t* code=codes.data()+i*codec.bytes_per_vector();
      const uint8_t* metadata=code+codec.code_bytes();
      const auto expected=references[codec.manifold_of_centroid(*metadata)].decode(
        code,metadata,codec.local_centroid(*metadata),mode==TieredQReconstruction::score_equivalent);
      double error=0,energy=0;
      for (size_t j=0;j<dimensions;++j) {
        const double diff=actual.rows[i*dimensions+j]-expected[j];
        error+=diff*diff; energy+=expected[j]*expected[j];
      }
      require(std::sqrt(error)<=tolerance(codec)*std::sqrt(energy),label+": decode differs from the FP64 reference");
      require(std::fabs(actual.offsets[i]-expected[dimensions])<=tolerance(codec)*(1+energy),label+": offset differs from the FP64 reference");
    }
  }
}

// Default arguments keep the plain semantics; rows decode to the same bits alone, in short batches, on one thread and
// inside a caller's parallel region.
void batch_invariance(const TieredQ& codec,const std::vector<uint8_t>& codes,const std::string& label) {
  const size_t stride=codec.bytes_per_vector();
  const auto expected=decode(codec,codes.data(),rows,TieredQReconstruction::codes);
  std::vector<float> plain(rows*dimensions);
  codec.decode(codes.data(),rows,plain.data());
  require(plain==expected.rows,label+": default decode differs from codes mode");
  for (size_t count:{size_t(1),size_t(7),size_t(129)}) {
    const auto part=decode(codec,codes.data()+3*stride,count,TieredQReconstruction::codes);
    require(std::equal(part.rows.begin(),part.rows.end(),expected.rows.begin()+3*dimensions),label+": decode depends on the batch");
    require(std::equal(part.offsets.begin(),part.offsets.end(),expected.offsets.begin()+3),label+": offsets depend on the batch");
  }
  const size_t threads=tq::get_num_threads();
  tq::set_num_threads(1);
  const auto single=decode(codec,codes.data(),rows,TieredQReconstruction::codes);
  tq::set_num_threads(threads);
  require(single.rows==expected.rows,label+": decode depends on the thread count");
  std::vector<float> nested(rows*dimensions);
  std::thread t0([&] { for (size_t i=0;i<rows/2;++i) codec.decode(codes.data()+i*stride,1,nested.data()+i*dimensions); });
  std::thread t1([&] { for (size_t i=rows/2;i<rows;++i) codec.decode(codes.data()+i*stride,1,nested.data()+i*dimensions); });
  t0.join(); t1.join();
  require(nested==expected.rows,label+": decode differs across concurrent threads");
}

void matches_scores(const TieredQ& codec,const std::vector<uint8_t>& codes,const std::string& label) {
  const auto decoded=decode(codec,codes.data(),rows,TieredQReconstruction::score_equivalent);
  const auto probes=make_rows(queries,29);
  const auto metric=codec.config().metric;
  std::vector<float> scores(rows);
  for (size_t q=0;q<queries;++q) {
    const float* query=probes.data()+q*dimensions;
    codec.score(codes.data(),rows,codec.query(query),scores.data());
    codec.map_scores(query,scores.data(),rows);
    double square=0;
    for (size_t j=0;j<dimensions;++j) square+=double(query[j])*query[j];
    for (size_t i=0;i<rows;++i) {
      double dot=0,row_square=0;
      for (size_t j=0;j<dimensions;++j) {
        const double v=decoded.rows[i*dimensions+j];
        dot+=v*query[j]; row_square+=v*v;
      }
      const double expected=metric==TieredQMetric::l2 ? 2*(dot+decoded.offsets[i])-square
                          : metric==TieredQMetric::cosine ? dot/std::sqrt(square) : dot;
      const double magnitude=metric==TieredQMetric::cosine ? 1 : square+row_square;
      require(std::fabs(expected-scores[i])<=tolerance(codec)*magnitude,label+": score-equivalent row differs from score()");
    }
  }
}

TieredQ train(TieredQMetric metric,uint32_t bits_per_dim,uint32_t manifolds,bool fine) {
  const auto sample=make_rows(train_rows,11,fine ? steep_decay : decay);
  auto config=TieredQConfig::target_code_bits(dimensions,dimensions*bits_per_dim);
  config.num_centroids=centroids*manifolds; config.metric=metric; config.manifolds=manifolds;
  config.target_mode=TieredQIndexMode::full; config.max_tier_bits=fine ? 12 : 8;
  config.allocation_power=1.5;
  return TieredQ::train(config,sample.data(),train_rows,3);
}
void exercise(TieredQMetric metric,uint32_t bits_per_dim,uint32_t manifolds,bool fine) {
  const char* names[]={"ip","cosine","l2"};
  const std::string label=std::string(names[int(metric)])+" "+std::to_string(bits_per_dim)+" bits, "+
                          std::to_string(manifolds)+" manifolds"+(fine ? ", fine" : "");
  const auto codec=train(metric,bits_per_dim,manifolds,fine);
  require(manifolds==1 || codec.manifolds()>1,label+": expected local manifolds");
  if (fine) {
    uint32_t widest=0;
    for (const auto& t:codec.tiers()) widest=std::max(widest,t.bits);
    require(widest>8,label+": expected fine tiers");
  }
  const auto codes=codec.encode(make_rows(rows,17,fine ? steep_decay : decay).data(),rows);
  matches_reference(codec,codes,label);
  batch_invariance(codec,codes,label);
  matches_scores(codec,codes,label);
}
void rejects_invalid_input() {
  for (uint32_t manifolds:{1u,4u}) {
    const auto codec=train(TieredQMetric::inner_product,1,manifolds,false);
    std::vector<float> out(dimensions);
    auto rejected=[&](const uint8_t* codes,float* rows_out) {
      try { codec.decode(codes,1,rows_out); } catch (const std::runtime_error&) { return true; }
      return false;
    };
    auto code=codec.encode(make_rows(1,17).data(),1);
    require(rejected(nullptr,out.data()) && rejected(code.data(),nullptr),"null decoding buffer accepted");
    code[codec.code_bytes()]=255;
    require(rejected(code.data(),out.data()),"invalid centroid id accepted");
    codec.decode(nullptr,0,nullptr);
  }
}
} // namespace

void tieredq_decode_tests() {
  for (auto metric:{TieredQMetric::inner_product,TieredQMetric::cosine,TieredQMetric::l2}) {
    for (uint32_t bits:{1u,2u,4u}) for (uint32_t manifolds:{1u,4u}) exercise(metric,bits,manifolds,false);
    exercise(metric,6,1,true);
  }
  rejects_invalid_input();
}
