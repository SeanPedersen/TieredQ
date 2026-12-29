// Native BLAS/LAPACK kernels and thread pool: every instruction set the host supports, checked against plain-loop
// references and factorization identities, with an idle pool and with the pool held by another caller.
#include "tieredq_linalg_isa.h"
#include "tieredq_linalg_native.h"
#include "tieredq_parallel.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#if defined(__unix__) || defined(__APPLE__)
#include <csignal>
#include <sys/wait.h>
#include <unistd.h>
#define TQ_TEST_FORK 1
#endif

using namespace tq::tieredq_detail;

namespace {

void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error(what);
}

template <class Real>
std::vector<Real> random_values(size_t count, uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<Real> values(count);
  for (auto& v : values) v = Real(double(rng()) / double(std::mt19937::max()) * 2.0 - 1.0);
  return values;
}

// Keeps the pool busy from another thread for the lifetime of the object, so parallel loops fall back to inline runs.
class HeldPool {
 public:
  HeldPool() : holder_([this] {
    ThreadPool::instance().run(2, [&](size_t worker, size_t) {
      if (worker == 0) held_ = true;
      while (!release_) std::this_thread::yield();
    });
  }) {
    while (!held_) std::this_thread::yield();
  }
  ~HeldPool() {
    release_ = true;
    holder_.join();
  }
 private:
  std::atomic<bool> held_{false}, release_{false};
  std::thread holder_;
};

void gemm(char ta, char tb, int m, int n, int k, float alpha, const float* a, int lda, const float* b, int ldb,
          float beta, float* c, int ldc) {
  native_sgemm(&ta, &tb, &m, &n, &k, &alpha, a, &lda, b, &ldb, &beta, c, &ldc);
}
void gemm(char ta, char tb, int m, int n, int k, double alpha, const double* a, int lda, const double* b, int ldb,
          double beta, double* c, int ldc) {
  native_dgemm(&ta, &tb, &m, &n, &k, &alpha, a, &lda, b, &ldb, &beta, c, &ldc);
}
void syrk(char uplo, char trans, int n, int k, float alpha, const float* a, int lda, float beta, float* c, int ldc) {
  native_ssyrk(&uplo, &trans, &n, &k, &alpha, a, &lda, &beta, c, &ldc);
}
void syrk(char uplo, char trans, int n, int k, double alpha, const double* a, int lda, double beta, double* c,
          int ldc) {
  native_dsyrk(&uplo, &trans, &n, &k, &alpha, a, &lda, &beta, c, &ldc);
}

// Inputs are bounded by 1, so a k-term sum has forward error below about k * eps * k.
template <class Real>
double sum_tolerance(size_t k) {
  return 4.0 * double(std::numeric_limits<Real>::epsilon()) * double(k + 4) * std::sqrt(double(k + 4));
}

template <class Real>
void gemm_matches_reference() {
  struct Shape { int m, n, k; };
  // Edges of the register tiles (4-32 rows, 4-8 columns), GEMV and small-n paths, cache blocks and parallel splits.
  const Shape shapes[] = {{1, 1, 1},   {7, 1, 9},    {33, 1, 257}, {5, 2, 3},    {31, 5, 17},   {32, 6, 16},
                          {33, 7, 31}, {17, 8, 64},  {15, 9, 5},   {64, 12, 33}, {129, 13, 40}, {97, 50, 193},
                          {3, 257, 8}, {130, 3, 260}, {200, 90, 70}, {40, 515, 20}};
  constexpr int pad = 3;
  const Real guard = Real(12345);
  for (const auto [m, n, k] : shapes)
    for (char ta : {'N', 'T'})
      for (char tb : {'N', 'T'}) {
        const int lda = (ta == 'N' ? m : k) + pad, ldb = (tb == 'N' ? k : n) + pad, ldc = m + pad;
        const auto a = random_values<Real>(size_t(lda) * (ta == 'N' ? k : m), 1);
        const auto b = random_values<Real>(size_t(ldb) * (tb == 'N' ? n : k), 2);
        const auto initial = random_values<Real>(size_t(ldc) * n, 3);
        std::vector<double> products(size_t(m) * n);
        for (int j = 0; j < n; ++j)
          for (int i = 0; i < m; ++i)
            for (int p = 0; p < k; ++p)
              products[i + size_t(j) * m] += double(ta == 'N' ? a[i + size_t(p) * lda] : a[p + size_t(i) * lda]) *
                                             double(tb == 'N' ? b[p + size_t(j) * ldb] : b[j + size_t(p) * ldb]);
        for (Real alpha : {Real(1), Real(-0.75), Real(0)})
          for (Real beta : {Real(0), Real(1), Real(0.5)}) {
            auto c = initial;
            for (int j = 0; j < n; ++j) {
              std::fill_n(c.data() + size_t(j) * ldc + m, pad, guard);
              // beta = 0 must overwrite the output without reading it.
              if (beta == Real(0)) std::fill_n(c.data() + size_t(j) * ldc, m, std::numeric_limits<Real>::quiet_NaN());
            }
            gemm(ta, tb, m, n, k, alpha, a.data(), lda, b.data(), ldb, beta, c.data(), ldc);
            const std::string where = std::string("gemm ") + ta + tb + " " + std::to_string(m) + "x" +
                                      std::to_string(n) + "x" + std::to_string(k);
            for (int j = 0; j < n; ++j) {
              for (int i = 0; i < m; ++i) {
                const size_t at = i + size_t(j) * ldc;
                const double kept = beta == Real(0) ? 0.0 : double(beta) * double(initial[at]);
                const double expected = kept + double(alpha) * products[i + size_t(j) * m];
                require(std::abs(double(c[at]) - expected) <= sum_tolerance<Real>(size_t(k)), where);
              }
              for (int i = m; i < ldc; ++i) require(c[i + size_t(j) * ldc] == guard, where + " wrote padding");
            }
          }
      }
}

template <class Real>
void syrk_matches_gemm() {
  constexpr int k = 37;
  for (int n : {1, 7, 128, 131, 300})
    for (char uplo : {'L', 'U'})
      for (char trans : {'N', 'T'})
        for (Real beta : {Real(0), Real(0.5)}) {
          const int lda = (trans == 'N' ? n : k) + 2, ldc = n + 1;
          const auto a = random_values<Real>(size_t(lda) * (trans == 'N' ? k : n), 4);
          const auto initial = random_values<Real>(size_t(ldc) * n, 5);
          auto expected = initial, actual = initial;
          gemm(trans, trans == 'N' ? 'T' : 'N', n, n, k, Real(0.5), a.data(), lda, a.data(), lda, beta,
               expected.data(), ldc);
          syrk(uplo, trans, n, k, Real(0.5), a.data(), lda, beta, actual.data(), ldc);
          for (int j = 0; j < n; ++j)
            for (int i = 0; i < ldc; ++i) {
              const size_t at = i + size_t(j) * ldc;
              const bool updated = i < n && (uplo == 'L' ? i >= j : i <= j);
              if (updated) require(std::abs(double(actual[at]) - double(expected[at])) <= sum_tolerance<Real>(k), "syrk");
              else require(actual[at] == initial[at], "syrk wrote outside its triangle");
            }
        }
}

void fused_kernels_match_reference() {
  for (size_t m : {1, 31, 129, 300})
    for (size_t n : {1, 5, 6, 7, 9, 130})
      for (size_t k : {1, 15, 64, 261}) {
        const size_t lda = k + 3, ldb = k + 1, ldc = m + 2;
        const auto a = random_values<float>(m * lda, 6), b = random_values<float>(n * ldb, 7);
        const auto bias = random_values<float>(m, 8);
        std::vector<uint32_t> best(n);
        native_sgemm_tn_argmax(m, n, k, a.data(), lda, b.data(), ldb, bias.data(), best.data());

        std::mt19937 rng(9);
        std::vector<int8_t> codes(m * lda);
        for (auto& code : codes) code = int8_t(int(rng() % 256) - 128);
        const auto offsets = random_values<float>(k, 10);
        std::vector<float> scales(k, 1.0f / 128), out(ldc * n, std::numeric_limits<float>::quiet_NaN());
        native_sgemm_sq8_tn(m, n, k, codes.data(), lda, scales.data(), offsets.data(), b.data(), ldb, out.data(), ldc);

        const double tolerance = sum_tolerance<float>(k);
        for (size_t j = 0; j < n; ++j) {
          double top = -std::numeric_limits<double>::infinity(), chosen = top;
          require(best[j] < m, "argmax id range");
          for (size_t i = 0; i < m; ++i) {
            double dot = 0, decoded = 0;
            for (size_t p = 0; p < k; ++p) {
              dot += double(a[i * lda + p]) * b[j * ldb + p];
              decoded += (double(codes[i * lda + p]) * scales[p] + offsets[p]) * b[j * ldb + p];
            }
            top = std::max(top, dot - bias[i]);
            if (i == best[j]) chosen = dot - bias[i];
            require(std::abs(out[i + j * ldc] - decoded) <= 2 * tolerance, "sq8 gemm");
          }
          require(top - chosen <= 2 * tolerance, "argmax score");
        }
      }
  // Ties keep the lowest id, also across tile borders.
  const std::vector<float> same(300 * 4, 1.0f), bias(300, 0.0f);
  uint32_t best = 1;
  native_sgemm_tn_argmax(300, 1, 4, same.data(), 4, same.data(), 4, bias.data(), &best);
  require(best == 0, "argmax tie");
}

void triangular_and_qr_identities() {
  for (int n : {1, 2, 9, 40, 131}) {
    const int lda = n + 2;
    const auto g = random_values<double>(size_t(n) * n, 11);
    std::vector<double> spd(size_t(lda) * n);
    gemm('N', 'T', n, n, n, 1.0, g.data(), n, g.data(), n, 0.0, spd.data(), lda);
    for (int i = 0; i < n; ++i) spd[i + size_t(i) * lda] += n;
    for (char uplo : {'L', 'U'}) {
      auto factor = spd;
      int info = -1;
      native_dpotrf(&uplo, &n, factor.data(), &lda, &info);
      require(info == 0, "cholesky info");
      auto inverse = factor;
      const char diag = 'N';
      native_dtrtri(&uplo, &diag, &n, inverse.data(), &lda, &info);
      require(info == 0, "triangular inverse info");
      const auto in_triangle = [&](int i, int j) { return uplo == 'L' ? i >= j : i <= j; };
      const auto at = [&](const std::vector<double>& x, int i, int j) {
        return in_triangle(i, j) ? x[i + size_t(j) * lda] : 0.0;
      };
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) {
          double product = 0, identity = 0;
          for (int p = 0; p < n; ++p) {
            product += uplo == 'L' ? at(factor, i, p) * at(factor, j, p) : at(factor, p, i) * at(factor, p, j);
            identity += at(factor, i, p) * at(inverse, p, j);
          }
          require(std::abs(product - spd[i + size_t(j) * lda]) <= 1e-12 * n, "cholesky reconstruction");
          require(std::abs(identity - (i == j)) <= 1e-12, "triangular inverse");
        }
    }
    auto indefinite = spd;
    indefinite[size_t(n - 1) * (lda + 1)] = -1;
    int info = 0;
    const char lower = 'L';
    native_dpotrf(&lower, &n, indefinite.data(), &lda, &info);
    require(info == n, "cholesky rejects an indefinite matrix");
  }
  struct Shape { int m, n; };
  for (const auto [m, n] : {Shape{1, 1}, Shape{9, 4}, Shape{40, 40}, Shape{200, 65}}) {
    const int lda = m + 1;
    const auto a = random_values<double>(size_t(lda) * n, 12);
    auto q = a;
    std::vector<double> tau(n), work(n), r(size_t(n) * n);
    int info = -1;
    const int lwork = n;
    native_dgeqrf(&m, &n, q.data(), &lda, tau.data(), work.data(), &lwork, &info);
    require(info == 0, "qr info");
    for (int j = 0; j < n; ++j) std::copy_n(q.data() + size_t(j) * lda, j + 1, r.data() + size_t(j) * n);
    native_dorgqr(&m, &n, &n, q.data(), &lda, tau.data(), work.data(), &lwork, &info);
    require(info == 0, "generate q info");
    std::vector<double> gram(size_t(n) * n), product(size_t(m) * n);
    gemm('T', 'N', n, n, m, 1.0, q.data(), lda, q.data(), lda, 0.0, gram.data(), n);
    gemm('N', 'N', m, n, n, 1.0, q.data(), lda, r.data(), n, 0.0, product.data(), m);
    for (int j = 0; j < n; ++j) {
      for (int i = 0; i < n; ++i) require(std::abs(gram[i + size_t(j) * n] - (i == j)) <= 1e-13, "q orthogonality");
      for (int i = 0; i < m; ++i)
        require(std::abs(product[i + size_t(j) * m] - a[i + size_t(j) * lda]) <= 1e-13 * n, "qr reconstruction");
    }
  }
}

enum class Spectrum { dense, decaying, low_rank, repeated, identity, zero, tridiagonal_clusters };
constexpr Spectrum spectra[] = {Spectrum::dense,    Spectrum::decaying, Spectrum::low_rank,
                                Spectrum::repeated, Spectrum::identity, Spectrum::zero,
                                Spectrum::tridiagonal_clusters};

std::vector<double> symmetric_matrix(int n, Spectrum spectrum) {
  std::vector<double> a(size_t(n) * n);
  if (spectrum == Spectrum::zero) return a;
  if (spectrum == Spectrum::tridiagonal_clusters) {
    // Wilkinson matrix: pairs of eigenvalues that agree to many digits.
    for (int i = 0; i < n; ++i) {
      a[i + size_t(i) * n] = std::abs(i - (n - 1) / 2.0);
      if (i + 1 < n) a[i + 1 + size_t(i) * n] = a[i + size_t(i + 1) * n] = 1;
    }
    return a;
  }
  const auto g = random_values<double>(size_t(n) * n, 13);
  if (spectrum == Spectrum::dense) {
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i) a[i + size_t(j) * n] = g[i + size_t(j) * n] + g[j + size_t(i) * n];
    return a;
  }
  auto scaled = g;
  for (int j = 0; j < n; ++j) {
    double weight = 1;
    if (spectrum == Spectrum::decaying) weight = std::pow(10.0, -6.0 * j / n);
    if (spectrum == Spectrum::low_rank) weight = j < std::max(1, n / 8) ? 1 : 0;
    if (spectrum == Spectrum::repeated || spectrum == Spectrum::identity) weight = 0;
    for (int i = 0; i < n; ++i) scaled[i + size_t(j) * n] *= weight;
  }
  gemm('N', 'T', n, n, n, 1.0, scaled.data(), n, scaled.data(), n, 0.0, a.data(), n);
  if (spectrum == Spectrum::repeated) {
    // Identity plus rank one: n - 1 equal eigenvalues.
    for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) a[i + size_t(j) * n] = g[i] * g[j];
  }
  if (spectrum == Spectrum::repeated || spectrum == Spectrum::identity)
    for (int i = 0; i < n; ++i) a[i + size_t(i) * n] += 1;
  return a;
}

template <class Real, class Syev>
void eigen_identities(Syev syev, int n, Spectrum spectrum, char uplo, double tolerance) {
  const auto wide = symmetric_matrix(n, spectrum);
  const std::vector<Real> a(wide.begin(), wide.end());
  const int lda = n + 1;
  std::vector<Real> vectors(size_t(lda) * n, std::numeric_limits<Real>::quiet_NaN());  // unused triangle is not read
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i)
      if (uplo == 'L' ? i >= j : i <= j) vectors[i + size_t(j) * lda] = a[i + size_t(j) * n];
  auto values_input = vectors;
  std::vector<Real> values(n), values_only(n), work(1);
  int iwork = 0, info = -1;
  const int one = 1;
  const char with_vectors = 'V', without = 'N';
  syev(&with_vectors, &uplo, &n, vectors.data(), &lda, values.data(), work.data(), &one, &iwork, &one, &info);
  const std::string where = "eigen n=" + std::to_string(n) + " spectrum=" + std::to_string(int(spectrum));
  require(info == 0, where + " info");
  double scale = 0;
  for (Real x : a) scale += double(x) * double(x);
  scale = std::max(std::sqrt(scale), std::numeric_limits<double>::min());

  std::vector<Real> gram(size_t(n) * n), residual(size_t(n) * n);
  gemm('T', 'N', n, n, n, Real(1), vectors.data(), lda, vectors.data(), lda, Real(0), gram.data(), n);
  gemm('N', 'N', n, n, n, Real(1), a.data(), n, vectors.data(), lda, Real(0), residual.data(), n);
  double orthogonality = 0, error = 0;
  for (int j = 0; j < n; ++j) {
    require(j == 0 || values[j - 1] <= values[j], where + " order");
    for (int i = 0; i < n; ++i) {
      const double gap = std::abs(double(gram[i + size_t(j) * n]) - (i == j));
      const double miss = std::abs(double(residual[i + size_t(j) * n]) -
                                   double(values[j]) * double(vectors[i + size_t(j) * lda])) / scale;
      require(std::isfinite(gap) && std::isfinite(miss), where + " finite");
      orthogonality = std::max(orthogonality, gap);
      error = std::max(error, miss);
    }
  }
  require(orthogonality <= tolerance, where + " orthogonality " + std::to_string(orthogonality / tolerance));
  require(error <= tolerance, where + " residual " + std::to_string(error / tolerance));
  syev(&without, &uplo, &n, values_input.data(), &lda, values_only.data(), work.data(), &one, &iwork, &one, &info);
  require(info == 0, where + " values-only info");
  for (int j = 0; j < n; ++j)
    require(std::abs(double(values[j]) - double(values_only[j])) <= tolerance * scale, where + " values-only");
}

void eigensolvers_satisfy_identities(std::initializer_list<int> sizes) {
  for (int n : sizes)
    for (auto spectrum : spectra)
      for (char uplo : {'L', 'U'}) {
        eigen_identities<double>(native_dsyevd, n, spectrum, uplo, 1e-13);
        eigen_identities<float>(native_ssyevd, n, spectrum, uplo, 2e-5);
      }
}

void eigen_range_matches_full() {
  const int n = 150, ldz = n + 2, first = 101, last = n, one = 1, kept = last - first + 1;
  const auto a = symmetric_matrix(n, Spectrum::decaying);
  auto full = a, input = a;
  std::vector<double> all(n), top(n), z(size_t(ldz) * kept), work(1);
  int iwork = 0, info = -1, found = 0;
  std::vector<int> support(2 * n);
  const double unused = 0;
  const char vectors = 'V', range = 'I', lower = 'L';
  native_dsyevd(&vectors, &lower, &n, full.data(), &n, all.data(), work.data(), &one, &iwork, &one, &info);
  native_dsyevr(&vectors, &range, &lower, &n, input.data(), &n, &unused, &unused, &first, &last, &unused, &found,
                top.data(), z.data(), &ldz, support.data(), work.data(), &one, &iwork, &one, &info);
  require(info == 0 && found == kept, "eigen range count");
  for (int j = 0; j < kept; ++j) {
    require(std::abs(top[j] - all[first - 1 + j]) <= 1e-13 * all[n - 1], "eigen range values");
    double dot = 0;
    for (int i = 0; i < n; ++i) dot += z[i + size_t(j) * ldz] * full[i + size_t(first - 1 + j) * n];
    require(std::abs(std::abs(dot) - 1) <= 1e-9, "eigen range vectors");
  }
}

// Regression: parallel symv split columns by worker id, so a pool held by another caller dropped most of the matrix.
void results_do_not_depend_on_a_busy_pool() {
  const int n = 384, one = 1;
  const char vectors = 'V', lower = 'L';
  const auto a = symmetric_matrix(n, Spectrum::decaying);
  const auto solve = [&](auto syev, auto matrix) {
    auto values = matrix, work = matrix;
    values.resize(n);
    int iwork = 0, info = -1;
    syev(&vectors, &lower, &n, matrix.data(), &n, values.data(), work.data(), &one, &iwork, &one, &info);
    require(info == 0, "busy pool info");
    return std::pair(values, matrix);
  };
  const std::vector<float> narrow(a.begin(), a.end());
  const auto idle64 = solve(native_dsyevd, a);
  const auto idle32 = solve(native_ssyevd, narrow);
  const HeldPool held;
  require(solve(native_dsyevd, a) == idle64, "busy pool changed the float64 eigensystem");
  require(solve(native_ssyevd, narrow) == idle32, "busy pool changed the float32 eigensystem");
}

void loops_cover_every_item_under_contention() {
  constexpr size_t callers = 4, rounds = 200, items = 1000;
  std::vector<std::thread> threads;
  std::atomic<size_t> failures{0};
  for (size_t caller = 0; caller < callers; ++caller)
    threads.emplace_back([&] {
      for (size_t round = 0; round < rounds; ++round) {
        std::vector<uint8_t> hits(items);
        if (round % 3 == 0) parallel_for(items, [&](size_t i) { ++hits[i]; });
        if (round % 3 == 1) parallel_for_dynamic(items, 7, [&](size_t i) { ++hits[i]; });
        if (round % 3 == 2) parallel_for_chunks(items, [&](size_t b, size_t e, size_t) { while (b < e) ++hits[b++]; });
        if (std::count(hits.begin(), hits.end(), 1) != std::ptrdiff_t(items)) ++failures;
      }
    });
  for (auto& thread : threads) thread.join();
  require(failures == 0, "parallel loop coverage");
  bool caught = false;
  try {
    parallel_for(items, [](size_t i) { if (i + 1 == items) throw std::runtime_error("expected"); });
  } catch (const std::runtime_error&) { caught = true; }
  require(caught, "worker exception reaches the caller");
}

// Regression: a forked child inherited a pool without threads and waited forever.
void pool_works_after_fork() {
#ifdef TQ_TEST_FORK
  constexpr size_t items = 1000;
  constexpr unsigned child_timeout_seconds = 20;
  const auto sums_correctly = [] {
    std::atomic<size_t> sum{0};
    parallel_for(items, [&](size_t i) { sum += i; });
    return sum == items * (items - 1) / 2;
  };
  const auto fork_and_check = [&](const char* what) {
    const pid_t child = fork();
    require(child >= 0, "fork");
    if (child == 0) {
      alarm(child_timeout_seconds);
      _exit(sums_correctly() && sums_correctly() ? 0 : 1);
    }
    int status = 0;
    require(waitpid(child, &status, 0) == child, "waitpid");
    require(WIFEXITED(status) && WEXITSTATUS(status) == 0, what);
  };
  require(sums_correctly(), "pool before fork");
  fork_and_check("idle pool in a forked child");
  const HeldPool held;  // locks held by other parent threads must not leak into the child either
  fork_and_check("busy pool in a forked child");
#endif
}

const char* name(LinalgIsa isa) {
  switch (isa) {
    case LinalgIsa::scalar: return "scalar";
    case LinalgIsa::neon: return "neon";
    case LinalgIsa::avx2: return "avx2";
    case LinalgIsa::avx512: return "avx512";
  }
  return "?";
}

}  // namespace

int main() {
  try {
    set_max_threads(4);
    pool_works_after_fork();
    loops_cover_every_item_under_contention();
    for (auto isa : {LinalgIsa::scalar, LinalgIsa::neon, LinalgIsa::avx2, LinalgIsa::avx512}) {
      linalg_isa_limit() = isa;
      if (!linalg_isa_enabled(isa) || (isa == LinalgIsa::neon && detected_linalg_isa() != LinalgIsa::neon)) {
        std::cout << "linalg " << name(isa) << ": not supported by this host\n";
        continue;
      }
      try {
        for (size_t threads : {size_t(1), size_t(4)}) {
          set_max_threads(threads);
          gemm_matches_reference<float>();
          gemm_matches_reference<double>();
          syrk_matches_gemm<float>();
          syrk_matches_gemm<double>();
          fused_kernels_match_reference();
          eigensolvers_satisfy_identities({1, 2, 3, 31, 32, 33, 34, 65, 100, 200, 300});
        }
        triangular_and_qr_identities();
        eigen_range_matches_full();
        results_do_not_depend_on_a_busy_pool();
      } catch (const std::exception& error) {
        throw std::runtime_error(std::string(name(isa)) + ": " + error.what());
      }
      std::cout << "linalg " << name(isa) << ": ok\n";
    }
  } catch (const std::exception& error) {
    std::cerr << "FAILED: " << error.what() << std::endl;
    return 1;
  }
  return 0;
}
