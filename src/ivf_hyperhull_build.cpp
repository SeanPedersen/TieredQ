// IVFHyperHullIndex::build: PCA, projection, coarse and fine e-means in PCA space, cell layout, bit-plane codes of
// fine centroids and row residuals, the final store and the optional graph (model: ivf_hyperhull.h, layout:
// ivf_hyperhull_state.h). Holds the projected rows (rows x pca_dims float32) for the whole build.
#include "ivf_hyperhull_engine.h"
#include "ivf_hyperhull_state.h"
#include "tieredq_blas_threads.h"
#include "tieredq_ivf_assign.h"
#include "tieredq_layout.h"
#include "tieredq_train_emeans.h"
#include "tieredq_train_linalg.h"
#include "training_rng.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <omp.h>
#include <stdexcept>
#include <string>

extern "C" {
void ssyrk_(const char*, const char*, const int*, const int*, const float*, const float*, const int*, const float*,
            float*, const int*);
void dsyevr_(const char*, const char*, const char*, const int*, double*, const int*, const double*, const double*,
             const int*, const int*, const double*, int*, double*, double*, const int*, int*, double*, const int*,
             int*, const int*, int*);
}

namespace tq {
namespace hyperhull {
namespace {
namespace tqd = tieredq_detail;
using State = IVFHyperHullIndex::State;
using Clock = std::chrono::steady_clock;
constexpr float fine_span = 2.55f;    // Gaussian clip of fine centroid codes, in standard deviations
constexpr float sketch_span = 2.40f;  // Gaussian clip of residual sketch codes
constexpr float code_levels = 15.0f;
constexpr float sq8_levels = 255.0f;
constexpr size_t project_chunk = 8192;

double seconds_since(Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); }

// Eigenvectors of the sample's top pca_dims scatter directions as basis rows (pca_dims x dims; rows past the input
// width stay zero), with mean and basis_offset = basis mean.
void train_pca(State& s, const float* rows, size_t count) {
  const size_t dims = s.dimensions(), pca = s.pca_dims, kept = std::min(pca, dims);
  auto picked = tqd::TrainingRng(s.config.seed).choice(count, std::min<size_t>(count, s.config.pca_sample));
  std::sort(picked.begin(), picked.end());
  const size_t n = picked.size();
  std::vector<double> mean(dims, 0.0);
  for (const size_t r : picked)
    for (size_t d = 0; d < dims; ++d) mean[d] += rows[r * dims + d];
  s.mean.resize(dims);
  for (size_t d = 0; d < dims; ++d) s.mean[d] = float(mean[d] / double(n));
  std::vector<float> sample(n * dims);
#pragma omp parallel for schedule(static)
  for (size_t i = 0; i < n; ++i)
    for (size_t d = 0; d < dims; ++d) sample[i * dims + d] = rows[picked[i] * dims + d] - s.mean[d];

  std::vector<double> scatter(dims * dims);
  {
    std::vector<float> scatter32(dims * dims, 0.0f);
    const tqd::BlasThreads threads;
    const char lower = 'L', normal = 'N';
    const int di = int(dims), ni = int(n);
    const float one = 1.0f, zero = 0.0f;
    ssyrk_(&lower, &normal, &di, &ni, &one, sample.data(), &di, &zero, scatter32.data(), &di);
    std::copy(scatter32.begin(), scatter32.end(), scatter.begin());
  }
  sample = {};
  const char vectors = 'V', by_index = 'I', lower = 'L';
  const int di = int(dims), il = int(dims - kept + 1), iu = int(dims);
  const double none = 0.0;
  int found = 0, info = 0, lwork = -1, liwork = -1, iwork_query = 0;
  double work_query = 0;
  std::vector<double> values(dims), eigen(dims * kept);
  std::vector<int> support(2 * kept);
  dsyevr_(&vectors, &by_index, &lower, &di, scatter.data(), &di, &none, &none, &il, &iu, &none, &found, values.data(),
          eigen.data(), &di, support.data(), &work_query, &lwork, &iwork_query, &liwork, &info);
  lwork = int(work_query);
  liwork = iwork_query;
  std::vector<double> work(size_t(std::max(lwork, 1)));
  std::vector<int> iwork(size_t(std::max(liwork, 1)));
  dsyevr_(&vectors, &by_index, &lower, &di, scatter.data(), &di, &none, &none, &il, &iu, &none, &found, values.data(),
          eigen.data(), &di, support.data(), work.data(), &lwork, iwork.data(), &liwork, &info);
  if (info != 0 || size_t(found) != kept) throw std::runtime_error("IVFHyperHullIndex: PCA eigensolver failed");
  s.basis.assign(pca * dims, 0.0f);
  s.basis_offset.assign(pca, 0.0f);
  for (size_t p = 0; p < kept; ++p) {
    const double* column = eigen.data() + (kept - 1 - p) * dims;  // ascending eigenvalues: largest last
    double offset = 0;
    for (size_t d = 0; d < dims; ++d) {
      s.basis[p * dims + d] = float(column[d]);
      offset += column[d] * s.mean[d];
    }
    s.basis_offset[p] = float(offset);
  }
}

// z = basis (x - mean) of every row, and the energy outside the PCA subspace.
void project_rows(const State& s, const float* rows, size_t count, std::vector<float>& z,
                  std::vector<float>& outside2) {
  const size_t dims = s.dimensions(), pca = s.pca_dims;
  z.resize(count * pca);
  outside2.resize(count);
  std::vector<float> slab(std::min(count, project_chunk) * dims);
  const tqd::BlasThreads threads;
  for (size_t first = 0; first < count; first += project_chunk) {
    const size_t n = std::min(project_chunk, count - first);
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
      float norm2 = 0;
      for (size_t d = 0; d < dims; ++d) {
        const float c = rows[(first + i) * dims + d] - s.mean[d];
        slab[i * dims + d] = c;
        norm2 += c * c;
      }
      outside2[first + i] = norm2;
    }
    const char transpose = 'T', normal = 'N';
    const int m = int(pca), cols = int(n), k = int(dims);
    const float one = 1.0f, zero = 0.0f;
    tqd::TrainingLinalg::get().gemm(&transpose, &normal, &m, &cols, &k, &one, s.basis.data(), &k, slab.data(), &k,
                                    &zero, z.data() + first * pca, &m);
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
      float inside = 0;
      for (size_t p = 0; p < pca; ++p) inside += z[(first + i) * pca + p] * z[(first + i) * pca + p];
      outside2[first + i] = std::max(outside2[first + i] - inside, 0.0f);
    }
  }
}

// Coarse e-means on a seeded sample of z; returns every row's list and the centroids (lists x pca_dims).
std::vector<uint32_t> train_coarse(const State& s, const float* z, size_t count, std::vector<float>& centroids) {
  const size_t pca = s.pca_dims;
  const size_t sample = std::min(count, s.lists * size_t(s.config.sample_rows_per_list));
  auto picked = tqd::TrainingRng(s.config.seed).choice(count, sample);
  std::sort(picked.begin(), picked.end());
  const tqd::TrainingRowSource source = [&](const uint32_t* positions, size_t n, float* out) {
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) std::copy_n(z + picked[positions[i]] * pca, pca, out + i * pca);
  };
  TieredQCoarseTraining training;
  training.assignment_supers = 0;
  training.sample_rows_per_list = s.config.sample_rows_per_list;
  training.emeans_epochs = s.config.coarse_epochs;
  const auto coarse = tqd::train_coarse_rows(source, sample, pca, s.lists, s.config.seed, training);
  centroids = coarse.centroids();
  std::vector<uint32_t> assignment(count);
  tqd::BlasAssigner(coarse).assign(z, count, assignment.data());
  return assignment;
}

struct FinePartition {
  std::vector<float> centroids;   // fines x pca_dims, cell f = list * m + i (unused cells copy a trained one)
  std::vector<uint32_t> cell;     // row -> cell
  std::vector<uint32_t> members;  // cell -> rows
};

// Fine e-means inside every list (one list per thread).
FinePartition train_fine(const State& s, const float* z, size_t count, const std::vector<uint32_t>& list_of,
                         const std::vector<float>& coarse) {
  const size_t pca = s.pca_dims, m = s.fine_per_coarse, lists = s.lists;
  std::vector<size_t> list_begin(lists + 1, 0);
  for (const uint32_t l : list_of) ++list_begin[l + 1];
  std::partial_sum(list_begin.begin(), list_begin.end(), list_begin.begin());
  std::vector<uint32_t> by_list(count);
  {
    std::vector<size_t> cursor(list_begin.begin(), list_begin.end() - 1);
    for (size_t r = 0; r < count; ++r) by_list[cursor[list_of[r]]++] = uint32_t(r);
  }
  FinePartition part{std::vector<float>(lists * m * pca), std::vector<uint32_t>(count), {}};
  const tqd::BlasThreads single_blas(1);
#pragma omp parallel
  {
    omp_set_num_threads(1);  // the trainer's own parallel regions run on this thread
#pragma omp for schedule(dynamic, 1)
    for (size_t list = 0; list < lists; ++list) {
      const size_t first = list_begin[list], n = list_begin[list + 1] - first;
      std::vector<float> rows(n * pca), centroids;
      for (size_t i = 0; i < n; ++i) std::copy_n(z + size_t(by_list[first + i]) * pca, pca, rows.data() + i * pca);
      const size_t trained = std::clamp<size_t>(n, 1, m);
      std::vector<uint32_t> labels(n, 0);
      if (n >= 2 && trained >= 2) {
        centroids = tqd::train_emeans(rows.data(), n, pca, trained, s.config.seed + list, s.config.fine_epochs);
        std::vector<float> half_norms(trained);
        for (size_t c = 0; c < trained; ++c)
          half_norms[c] = 0.5f * std::inner_product(centroids.begin() + std::ptrdiff_t(c * pca),
                                                    centroids.begin() + std::ptrdiff_t((c + 1) * pca),
                                                    centroids.begin() + std::ptrdiff_t(c * pca), 0.0f);
        tqd::nearest_centroids(centroids.data(), half_norms.data(), trained, pca, rows.data(), n, labels.data());
      } else if (n > 0) {
        centroids.assign(pca, 0.0f);
        for (size_t i = 0; i < n; ++i)
          for (size_t d = 0; d < pca; ++d) centroids[d] += rows[i * pca + d] / float(n);
      } else {
        centroids.assign(coarse.begin() + std::ptrdiff_t(list * pca), coarse.begin() + std::ptrdiff_t((list + 1) * pca));
      }
      for (size_t i = 0; i < m; ++i)
        std::copy_n(centroids.data() + (i % trained) * pca, pca, part.centroids.data() + (list * m + i) * pca);
      for (size_t i = 0; i < n; ++i) part.cell[by_list[first + i]] = uint32_t(list * m + labels[i]);
    }
  }
  return part;
}

// Per-dimension grid lo + step * code (16 levels) covering mean +- span standard deviations.
void gaussian_grid(const std::vector<double>& sum, const std::vector<double>& sum2, double count, float span,
                   std::vector<float>& lo, std::vector<float>& step) {
  lo.resize(sum.size());
  step.resize(sum.size());
  for (size_t d = 0; d < sum.size(); ++d) {
    const double mean = sum[d] / std::max(count, 1.0);
    const double sd = std::sqrt(std::max(sum2[d] / std::max(count, 1.0) - mean * mean, 0.0)) + 1e-12;
    lo[d] = float(mean - span * sd);
    step[d] = float(2.0 * span * sd / code_levels);
  }
}

uint8_t code4(float value, float lo, float step) {
  return uint8_t(std::clamp(std::rint((value - lo) / step), 0.0f, code_levels));
}

// Bit-plane split of pca_dims 4-bit codes into the MSB plane and the suffix (ivf_hyperhull_state.h).
void pack_bitplane(const uint8_t* codes, size_t pca, uint8_t* hi, uint8_t* suffix) {
  for (size_t j = 0; j < plane_bytes; ++j) {
    uint8_t msb = 0, lsb = 0;
    for (size_t part = 0; part < 4; ++part) {
      const uint8_t c = codes[part * plane_bytes + j];
      msb |= uint8_t((c >> 2) << (2 * part));
      lsb |= uint8_t((c & 3) << (2 * part));
    }
    hi[j] = msb;
    suffix[j] = lsb;
  }
  for (size_t b = 0; b < suffix_blocks(pca); ++b)
    for (size_t j = 0; j < block_dims / 2; ++j) {
      const size_t d = plane_dims + b * block_dims + j;
      suffix[plane_bytes + b * block_dims / 2 + j] = uint8_t(codes[d] | (codes[d + block_dims / 2] << 4));
    }
}

// Visit order of points (count x dims): a greedy nearest-neighbour chain from the point farthest from their mean;
// skipped points go last. Points close in space become neighbours in memory.
std::vector<uint32_t> chain_order(const float* points, size_t count, size_t dims, const std::vector<bool>& skip) {
  std::vector<float> mean(dims, 0.0f);
  size_t live = 0;
  for (size_t i = 0; i < count; ++i) {
    if (skip[i]) continue;
    ++live;
    for (size_t d = 0; d < dims; ++d) mean[d] += points[i * dims + d];
  }
  for (auto& v : mean) v /= float(std::max<size_t>(live, 1));
  auto dist = [&](const float* a, const float* b) {
    float sum = 0;
    for (size_t d = 0; d < dims; ++d) sum += (a[d] - b[d]) * (a[d] - b[d]);
    return sum;
  };
  std::vector<uint32_t> order;
  std::vector<bool> used(skip);
  size_t current = count;
  float farthest = -1;
  for (size_t i = 0; i < count; ++i)
    if (!skip[i] && dist(points + i * dims, mean.data()) > farthest) farthest = dist(points + i * dims, mean.data()), current = i;
  while (current < count) {
    order.push_back(uint32_t(current));
    used[current] = true;
    size_t next = count;
    float nearest = std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < count; ++i)
      if (!used[i] && dist(points + i * dims, points + current * dims) < nearest)
        nearest = dist(points + i * dims, points + current * dims), next = i;
    current = next;
  }
  for (size_t i = 0; i < count; ++i)
    if (skip[i]) order.push_back(uint32_t(i));
  return order;
}

// Quantizes fine centroids (by cell) and lays cells out by position; returns cell -> position and the dequantized
// centroids by position.
std::vector<uint32_t> layout_cells(State& s, const FinePartition& part, const std::vector<float>& coarse,
                                   std::vector<float>& decoded) {
  const size_t pca = s.pca_dims, m = s.fine_per_coarse, fines = s.fines(), lists = s.lists;
  std::vector<uint32_t> cell_rows(fines, 0);
  for (const uint32_t c : part.cell) ++cell_rows[c];
  std::vector<double> sum(pca, 0.0), sum2(pca, 0.0);
  size_t used = 0;
  for (size_t f = 0; f < fines; ++f) {
    if (!cell_rows[f]) continue;
    ++used;
    for (size_t d = 0; d < pca; ++d) {
      const double v = part.centroids[f * pca + d];
      sum[d] += v;
      sum2[d] += v * v;
    }
  }
  gaussian_grid(sum, sum2, double(used), fine_span, s.fine_lo, s.fine_step);
  std::vector<uint8_t> codes(fines * pca);
  std::vector<float> by_cell(fines * pca);
#pragma omp parallel for schedule(static)
  for (size_t f = 0; f < fines; ++f)
    for (size_t d = 0; d < pca; ++d) {
      const uint8_t c = code4(part.centroids[f * pca + d], s.fine_lo[d], s.fine_step[d]);
      codes[f * pca + d] = c;
      by_cell[f * pca + d] = s.fine_lo[d] + s.fine_step[d] * float(c);
    }

  // coarse lists into slots, each list's cells into positions slot * m + i, both along chains
  std::vector<bool> empty_list(lists);
  for (size_t l = 0; l < lists; ++l) {
    size_t rows = 0;
    for (size_t i = 0; i < m; ++i) rows += cell_rows[l * m + i];
    empty_list[l] = rows == 0;
  }
  std::vector<float> coarse_head(lists * s.coarse_dims);
  for (size_t l = 0; l < lists; ++l)
    std::copy_n(coarse.data() + l * pca, s.coarse_dims, coarse_head.data() + l * s.coarse_dims);
  const auto slot_list = chain_order(coarse_head.data(), lists, s.coarse_dims, empty_list);
  s.coarse.resize(lists * s.coarse_dims);
  s.coarse_norm.resize(lists);
  std::vector<uint32_t> position(fines);
#pragma omp parallel for schedule(dynamic, 16)
  for (size_t slot = 0; slot < lists; ++slot) {
    const size_t list = slot_list[slot];
    const float* head = coarse_head.data() + list * s.coarse_dims;
    std::copy_n(head, s.coarse_dims, s.coarse.data() + slot * s.coarse_dims);
    s.coarse_norm[slot] = std::inner_product(head, head + s.coarse_dims, head, 0.0f);
    std::vector<bool> empty(m);
    for (size_t i = 0; i < m; ++i) empty[i] = cell_rows[list * m + i] == 0;
    const auto order = chain_order(by_cell.data() + list * m * pca, m, pca, empty);
    for (size_t i = 0; i < m; ++i) position[list * m + order[i]] = uint32_t(slot * m + i);
  }

  const size_t suffix = suffix_bytes(pca);
  s.fine_hi.resize(fines * plane_bytes);
  s.fine_suffix.resize(fines * suffix);
  s.fine_bias.resize(fines);
  s.fine_hi_bias.resize(fines);
  decoded.resize(fines * pca);
  s.record_offsets.assign(fines + 1, 0);
#pragma omp parallel for schedule(static)
  for (size_t f = 0; f < fines; ++f) {
    const size_t pos = position[f];
    const uint8_t* c = codes.data() + f * pca;
    pack_bitplane(c, pca, s.fine_hi.data() + pos * plane_bytes, s.fine_suffix.data() + pos * suffix);
    std::copy_n(by_cell.data() + f * pca, pca, decoded.data() + pos * pca);
    float bias = 0, hi_bias = 0;
    for (size_t d = 0; d < pca; ++d) bias += by_cell[f * pca + d] * by_cell[f * pca + d];
    for (size_t d = 0; d < plane_dims; ++d) {
      const float v = s.fine_lo[d] + s.fine_step[d] * (1.5f + 4.0f * float(c[d] >> 2));
      hi_bias += v * v;
    }
    const float empty = std::numeric_limits<float>::infinity();
    s.fine_bias[pos] = cell_rows[f] ? bias : empty;
    s.fine_hi_bias[pos] = cell_rows[f] ? hi_bias : empty;
    s.record_offsets[pos + 1] = cell_rows[f];
  }
  std::partial_sum(s.record_offsets.begin(), s.record_offsets.end(), s.record_offsets.begin());
  return position;
}

// Records grouped by position (input order inside a cell); residual sketches with their score terms.
void encode_records(State& s, const float* z, const std::vector<float>& outside2, const FinePartition& part,
                    const std::vector<uint32_t>& position, const std::vector<float>& decoded) {
  const size_t pca = s.pca_dims, n = s.rows;
  s.ids.resize(n);
  s.record_cell.resize(n);
  {
    std::vector<uint32_t> cursor(s.record_offsets.begin(), s.record_offsets.end() - 1);
    for (size_t r = 0; r < n; ++r) {
      const uint32_t pos = position[part.cell[r]], rec = cursor[pos]++;
      s.ids[rec] = uint32_t(r);
      s.record_cell[rec] = pos;
    }
  }
  std::vector<double> sum(pca, 0.0), sum2(pca, 0.0);
#pragma omp parallel
  {
    std::vector<double> local(pca, 0.0), local2(pca, 0.0);
#pragma omp for schedule(static)
    for (size_t rec = 0; rec < n; ++rec) {
      const float* zr = z + size_t(s.ids[rec]) * pca;
      const float* c = decoded.data() + size_t(s.record_cell[rec]) * pca;
      for (size_t d = 0; d < pca; ++d) {
        const double v = zr[d] - c[d];
        local[d] += v;
        local2[d] += v * v;
      }
    }
#pragma omp critical
    for (size_t d = 0; d < pca; ++d) sum[d] += local[d], sum2[d] += local2[d];
  }
  gaussian_grid(sum, sum2, double(n), sketch_span, s.sketch_lo, s.sketch_step);

  const size_t suffix = suffix_bytes(pca);
  s.sketch_hi.resize(n * plane_bytes);
  s.sketch_suffix.resize(n * suffix);
  s.sketch_hi_terms.resize(2 * n);
  s.sketch_full_terms.resize(2 * n);
#pragma omp parallel
  {
    std::vector<uint8_t> codes(pca);
#pragma omp for schedule(static)
    for (size_t rec = 0; rec < n; ++rec) {
      const size_t row = s.ids[rec];
      const float* zr = z + row * pca;
      const float* c = decoded.data() + size_t(s.record_cell[rec]) * pca;
      float norm2 = 0, cross = 0, hi_term = 0, tail2 = 0;
      for (size_t d = 0; d < pca; ++d) {
        codes[d] = code4(zr[d] - c[d], s.sketch_lo[d], s.sketch_step[d]);
        const float e = s.sketch_lo[d] + s.sketch_step[d] * float(codes[d]);
        norm2 += e * e;
        cross += c[d] * e;
        if (d >= plane_dims) tail2 += e * e;
      }
      for (size_t d = 0; d < plane_dims; ++d) {
        const float v = s.sketch_lo[d] + s.sketch_step[d] * (1.5f + 4.0f * float(codes[d] >> 2));
        hi_term += v * v + 2.0f * c[d] * v;
      }
      pack_bitplane(codes.data(), pca, s.sketch_hi.data() + rec * plane_bytes, s.sketch_suffix.data() + rec * suffix);
      const float outside = outside2[row], hi_outside = outside + tail2;
      s.sketch_full_terms[2 * rec] = norm2 + 2.0f * cross + outside;
      s.sketch_full_terms[2 * rec + 1] = std::sqrt(outside);
      s.sketch_hi_terms[2 * rec] = hi_term + hi_outside;
      s.sketch_hi_terms[2 * rec + 1] = std::sqrt(hi_outside);
    }
  }
}

// SQ8 (per-dimension min/max) or FP16 rows in record order.
void encode_final(State& s, const float* rows) {
  const size_t dims = s.dimensions(), n = s.rows;
  if (s.config.final_stage == IVFHyperHullFinal::fp16) {
    s.fp16.resize(n * dims);
#pragma omp parallel for schedule(static)
    for (size_t rec = 0; rec < n; ++rec)
      for (size_t d = 0; d < dims; ++d) s.fp16[rec * dims + d] = tqd::half_encode(rows[size_t(s.ids[rec]) * dims + d]);
    return;
  }
  std::vector<float> lo(dims, std::numeric_limits<float>::infinity()), hi(dims, -std::numeric_limits<float>::infinity());
  for (size_t r = 0; r < n; ++r)
    for (size_t d = 0; d < dims; ++d) lo[d] = std::min(lo[d], rows[r * dims + d]), hi[d] = std::max(hi[d], rows[r * dims + d]);
  s.sq8_lo = lo;
  s.sq8_step.resize(dims);
  for (size_t d = 0; d < dims; ++d) s.sq8_step[d] = (hi[d] - lo[d]) / sq8_levels;
  s.sq8.resize(n * dims);
#pragma omp parallel for schedule(static)
  for (size_t rec = 0; rec < n; ++rec)
    for (size_t d = 0; d < dims; ++d) {
      const float step = s.sq8_step[d], x = rows[size_t(s.ids[rec]) * dims + d];
      s.sq8[rec * dims + d] = step > 0 ? uint8_t(std::clamp(std::rint((x - lo[d]) / step), 0.0f, sq8_levels)) : 0;
    }
}
}  // namespace

std::unique_ptr<State> build_state(const IVFHyperHullConfig& config, const float* rows, size_t count) {
  config.validate();
  if (!rows || count == 0) throw std::invalid_argument("IVFHyperHullIndex: build needs rows");
  if (count >= (size_t{1} << 31)) throw std::invalid_argument("IVFHyperHullIndex: at most 2^31 - 1 rows");
  auto s = std::make_unique<State>();
  s->config = config;
  s->rows = count;
  s->lists = config.coarse_lists ? config.coarse_lists : IVFHyperHullConfig::automatic_lists(count);
  if (s->lists > count) throw std::invalid_argument("IVFHyperHullIndex: coarse_lists exceeds the row count");
  s->config.coarse_lists = uint32_t(s->lists);
  s->fine_per_coarse = config.fine_per_coarse;
  s->pca_dims = config.resolved_pca_dims();
  s->config.pca_dims = uint32_t(s->pca_dims);
  s->coarse_dims = config.coarse_dims;

  auto start = Clock::now();
  train_pca(*s, rows, count);
  s->stats.pca_s = seconds_since(start);
  start = Clock::now();
  std::vector<float> z, outside2;
  project_rows(*s, rows, count, z, outside2);
  s->stats.project_s = seconds_since(start);
  start = Clock::now();
  std::vector<float> coarse;
  const auto list_of = train_coarse(*s, z.data(), count, coarse);
  s->stats.coarse_s = seconds_since(start);
  start = Clock::now();
  const auto part = train_fine(*s, z.data(), count, list_of, coarse);
  s->stats.fine_s = seconds_since(start);
  start = Clock::now();
  std::vector<float> decoded;
  const auto position = layout_cells(*s, part, coarse, decoded);
  encode_records(*s, z.data(), outside2, part, position, decoded);
  encode_final(*s, rows);
  s->stats.encode_s = seconds_since(start);
  if (config.graph_k > 0) {
    start = Clock::now();
    const auto params = config.graph_search.value_or(IVFHyperHullConfig::automatic_graph_search(uint32_t(s->lists)));
    build_graph(*s, rows, z.data(), outside2.data(), params);
    s->stats.graph_s = seconds_since(start);
  }
  return s;
}
}  // namespace hyperhull

uint32_t IVFHyperHullConfig::automatic_lists(size_t rows) {
  constexpr uint32_t min_lists = 16;
  const double root = std::sqrt(double(rows));
  uint32_t lists = min_lists;
  while (double(lists) * std::sqrt(2.0) < root) lists *= 2;  // nearest power of two on a log scale
  return uint32_t(std::min<size_t>(lists, std::max<size_t>(rows, 1)));
}

uint32_t IVFHyperHullConfig::resolved_pca_dims() const {
  if (pca_dims) return pca_dims;
  constexpr uint32_t max_auto = 256, min_dims = uint32_t(hyperhull::plane_dims), align = uint32_t(hyperhull::block_dims);
  return std::clamp((dimensions + align - 1) / align * align, min_dims, max_auto);
}

IVFHyperHullSearch IVFHyperHullConfig::automatic_graph_search(uint32_t lists) {
  // DBpedia/SIFT/GloVe graph builds of the prototype: 32/64/24/180 at 256 lists, 48-64/96-128/32-40/250-350 at 1024
  IVFHyperHullSearch p;
  p.shortlist = std::max<uint32_t>(4, uint32_t(std::lround(2.0 * std::sqrt(double(lists)))));
  p.fine_cells = 2 * p.shortlist;
  p.rerank = 16 + p.shortlist / 4;
  p.refine = uint32_t(std::lround(5.5 * p.shortlist));
  p.hops = 0;
  return p;
}

void IVFHyperHullConfig::validate() const {
  auto fail = [](const char* message) { throw std::invalid_argument(std::string("IVFHyperHullConfig: ") + message); };
  if (dimensions == 0) fail("dimensions must be positive");
  const uint32_t pca = resolved_pca_dims();
  if (pca < hyperhull::plane_dims || pca % hyperhull::block_dims) fail("pca_dims must be a multiple of 64, >= 128");
  if (coarse_dims == 0 || coarse_dims > pca) fail("coarse_dims must be in [1, pca_dims]");
  if (fine_per_coarse == 0) fail("fine_per_coarse must be positive");
  if (!(gamma >= 0.0f) || !std::isfinite(gamma)) fail("gamma must be finite and non-negative");
  if (pca_sample == 0 || sample_rows_per_list == 0) fail("sample sizes must be positive");
  if (!(coarse_epochs > 0) || !(fine_epochs > 0)) fail("epochs must be positive");
  if (final_stage != IVFHyperHullFinal::sq8 && final_stage != IVFHyperHullFinal::fp16) fail("unknown final stage");
}
}  // namespace tq
