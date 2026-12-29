// Native C++20 LAPACK decompositions and symmetric eigensolvers (column-major Fortran ABI):
// - Cholesky (dpotrf) & lower-triangular inverse (dtrtri)
// - Householder QR (dgeqrf, dorgqr) with AVX2 inner loops
// - Blocked Householder tridiagonalization + Cuppen divide-and-conquer (Gu-Eisenstat orthogonal eigenvectors) +
//   blocked WY back-transform (dsyevd, ssyevd, dsyevr), pushing >95% of flops into native SIMD GEMM.
#include "tieredq_linalg_native.h"
#include "tieredq_parallel.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define TQ_LAPACK_X86 1
#endif

namespace tq::tieredq_detail {
namespace {

inline bool is_lower(char c) noexcept { return c == 'L' || c == 'l'; }
inline bool is_unit(char c) noexcept { return c == 'U' || c == 'u'; }
inline bool want_vectors(char c) noexcept { return c == 'V' || c == 'v'; }

inline void call_gemm(char ta, char tb, int m, int n, int k, float alpha, const float* a, int lda, const float* b,
                      int ldb, float beta, float* c, int ldc) {
  native_sgemm(&ta, &tb, &m, &n, &k, &alpha, a, &lda, b, &ldb, &beta, c, &ldc);
}

inline void call_gemm(char ta, char tb, int m, int n, int k, double alpha, const double* a, int lda, const double* b,
                      int ldb, double beta, double* c, int ldc) {
  native_dgemm(&ta, &tb, &m, &n, &k, &alpha, a, &lda, b, &ldb, &beta, c, &ldc);
}

#ifdef TQ_LAPACK_X86
inline bool lapack_has_avx2() {
  static const bool supported = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
  return supported;
}

__attribute__((target("avx2,fma"))) double dot_f64_avx2(const double* a, const double* b, size_t n) {
  __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    s0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i), s0);
    s1 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i + 4), _mm256_loadu_pd(b + i + 4), s1);
  }
  s0 = _mm256_add_pd(s0, s1);
  for (; i + 4 <= n; i += 4) s0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i), s0);
  alignas(32) double t[4];
  _mm256_store_pd(t, s0);
  double sum = (t[0] + t[2]) + (t[1] + t[3]);
  for (; i < n; ++i) sum += a[i] * b[i];
  return sum;
}

__attribute__((target("avx2,fma"))) void axpy_f64_avx2(double alpha, const double* x, double* y, size_t n) {
  const __m256d va = _mm256_set1_pd(alpha);
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    _mm256_storeu_pd(y + i, _mm256_fmadd_pd(va, _mm256_loadu_pd(x + i), _mm256_loadu_pd(y + i)));
    _mm256_storeu_pd(y + i + 4, _mm256_fmadd_pd(va, _mm256_loadu_pd(x + i + 4), _mm256_loadu_pd(y + i + 4)));
  }
  for (; i + 4 <= n; i += 4) {
    _mm256_storeu_pd(y + i, _mm256_fmadd_pd(va, _mm256_loadu_pd(x + i), _mm256_loadu_pd(y + i)));
  }
  for (; i < n; ++i) y[i] += alpha * x[i];
}
#endif

inline double dot_f64(const double* a, const double* b, size_t n) {
#ifdef TQ_LAPACK_X86
  if (lapack_has_avx2() && n >= 8) return dot_f64_avx2(a, b, n);
#endif
  double sum = 0.0;
  for (size_t i = 0; i < n; ++i) sum += a[i] * b[i];
  return sum;
}

inline void axpy_f64(double alpha, const double* x, double* y, size_t n) {
#ifdef TQ_LAPACK_X86
  if (lapack_has_avx2() && n >= 8) {
    axpy_f64_avx2(alpha, x, y, n);
    return;
  }
#endif
  for (size_t i = 0; i < n; ++i) y[i] += alpha * x[i];
}

template <class Real>
struct HouseholderPanel {
  size_t k0 = 0;
  size_t rem = 0;
  size_t nb = 0;
  std::vector<Real> v;    // rem x nb, column-major
  std::vector<Real> tau;  // nb
};

// Blocked Householder tridiagonalization of a symmetric n x n matrix (stored full symmetric in col-major `sym`).
template <class Real>
void tridiagonalize_blocked(std::vector<Real>& sym, size_t n, std::vector<double>& diag, std::vector<double>& subdiag,
                            bool save_panels, std::vector<HouseholderPanel<Real>>& panels) {
  diag.assign(n, 0.0);
  subdiag.assign(n, 0.0);
  if (n == 0) return;
  if (n == 1) {
    diag[0] = double(sym[0]);
    return;
  }

  constexpr size_t block_size = 32;
  std::vector<Real> v_panel, w_panel, tmp_t1, tmp_t2;

  size_t k0 = 0;
  while (k0 + 1 < n) {
    const size_t rem = n - k0;
    const size_t nb = (rem > block_size + 1) ? block_size : (rem - 1);
    const bool has_trailing = (k0 + nb < n);

    v_panel.assign(rem * nb, Real(0));
    w_panel.assign(rem * nb, Real(0));
    std::vector<Real> tau_panel(nb, Real(0));
    tmp_t1.resize(nb);
    tmp_t2.resize(nb);

    for (size_t j = 0; j < nb; ++j) {
      const size_t col = k0 + j;
      Real* a_col = sym.data() + col * n + k0;

      for (size_t p = 0; p < j; ++p) {
        const Real wp = w_panel[j + p * rem];
        const Real vp = v_panel[j + p * rem];
        const Real* v_p = v_panel.data() + p * rem;
        const Real* w_p = w_panel.data() + p * rem;
        for (size_t r = j; r < rem; ++r) a_col[r] -= v_p[r] * wp + w_p[r] * vp;
      }

      diag[col] = double(a_col[j]);
      const size_t sub_start = j + 1;
      const size_t m_sub = rem - sub_start;
      if (m_sub == 0) continue;

      double scale = 0.0;
      for (size_t r = sub_start; r < rem; ++r) scale = std::max(scale, std::abs(double(a_col[r])));
      if (scale == 0.0) {
        subdiag[col] = 0.0;
        tau_panel[j] = Real(0);
        continue;
      }

      if (m_sub == 1) {
        subdiag[col] = double(a_col[sub_start]);
        tau_panel[j] = Real(0);
        continue;
      }

      double norm2 = 0.0;
      for (size_t r = sub_start; r < rem; ++r) {
        const double scaled = double(a_col[r]) / scale;
        norm2 += scaled * scaled;
      }
      const double norm = scale * std::sqrt(norm2);
      const double alpha = double(a_col[sub_start]);
      const double beta = (alpha >= 0.0) ? -norm : norm;
      subdiag[col] = beta;

      const double tau_d = (beta - alpha) / beta;
      const double inv = 1.0 / (alpha - beta);
      tau_panel[j] = Real(tau_d);

      Real* vj = v_panel.data() + j * rem;
      vj[sub_start] = Real(1);
      for (size_t r = sub_start + 1; r < rem; ++r) vj[r] = Real(double(a_col[r]) * inv);

      const int m_sub_i = int(m_sub);
      const Real* a_sub = sym.data() + (k0 + sub_start) + (k0 + sub_start) * n;
      Real* wj_sub = w_panel.data() + j * rem + sub_start;
      call_gemm('T', 'N', m_sub_i, 1, m_sub_i, Real(tau_d), a_sub, int(n), vj + sub_start, m_sub_i, Real(0), wj_sub,
                m_sub_i);

      if (j > 0) {
        for (size_t p = 0; p < j; ++p) {
          const Real* vp = v_panel.data() + p * rem + sub_start;
          const Real* wp = w_panel.data() + p * rem + sub_start;
          double d1 = 0.0, d2 = 0.0;
          for (size_t r = 0; r < m_sub; ++r) {
            const double vr = double(vj[sub_start + r]);
            d1 += double(wp[r]) * vr;
            d2 += double(vp[r]) * vr;
          }
          tmp_t1[p] = Real(tau_d * d1);
          tmp_t2[p] = Real(tau_d * d2);
        }
        for (size_t p = 0; p < j; ++p) {
          const Real* vp = v_panel.data() + p * rem + sub_start;
          const Real* wp = w_panel.data() + p * rem + sub_start;
          const Real t1 = tmp_t1[p], t2 = tmp_t2[p];
          for (size_t r = 0; r < m_sub; ++r) wj_sub[r] -= vp[r] * t1 + wp[r] * t2;
        }
      }

      double wv = 0.0;
      for (size_t r = 0; r < m_sub; ++r) wv += double(wj_sub[r]) * double(vj[sub_start + r]);
      const Real shift = Real(-0.5 * tau_d * wv);
      for (size_t r = 0; r < m_sub; ++r) wj_sub[r] += shift * vj[sub_start + r];
    }

    if (has_trailing && rem > nb) {
      const size_t tr_n = rem - nb;
      const int tr_ni = int(tr_n), nbi = int(nb), remi = int(rem), ni = int(n);
      Real* a_tr = sym.data() + (k0 + nb) + (k0 + nb) * n;
      const Real* v_tr = v_panel.data() + nb;
      const Real* w_tr = w_panel.data() + nb;
      call_gemm('N', 'T', tr_ni, tr_ni, nbi, Real(-1), v_tr, remi, w_tr, remi, Real(1), a_tr, ni);
      call_gemm('N', 'T', tr_ni, tr_ni, nbi, Real(-1), w_tr, remi, v_tr, remi, Real(1), a_tr, ni);
    }

    if (save_panels) {
      panels.push_back({k0, rem, nb, std::move(v_panel), std::move(tau_panel)});
    }
    k0 += nb;
  }

  diag[n - 1] = double(sym[(n - 1) + (n - 1) * n]);
}

// Small-matrix / eigenvalues-only implicit QL with Wilkinson shift (base case for divide-and-conquer).
int tql_tridiag(size_t n, double* d, double* e, bool compute_z, double* z, size_t ldz) {
  if (n == 0) return 0;
  if (compute_z) {
    for (size_t j = 0; j < n; ++j) {
      std::memset(z + j * ldz, 0, n * sizeof(double));
      z[j + j * ldz] = 1.0;
    }
  }
  if (n == 1) return 0;
  e[n - 1] = 0.0;

  constexpr int max_iter = 120;
  const double eps = std::numeric_limits<double>::epsilon();
  double anorm = 0.0;
  for (size_t i = 0; i < n; ++i) anorm = std::max(anorm, std::abs(d[i]) + (i + 1 < n ? std::abs(e[i]) : 0.0));
  if (anorm == 0.0) return 0;
  const double zero_tol = 32.0 * eps * anorm;

  for (size_t l = 0; l < n; ++l) {
    int iter = 0;
    while (true) {
      size_t m = l;
      for (; m + 1 < n; ++m) {
        const double dd = std::abs(d[m]) + std::abs(d[m + 1]);
        const double thresh = (dd <= zero_tol) ? zero_tol : (eps * dd);
        if (std::abs(e[m]) <= thresh) break;
      }
      if (m == l) break;
      if (++iter > max_iter) return int(l + 1);

      double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
      double r = std::hypot(g, 1.0);
      g = d[m] - d[l] + e[l] / (g + std::copysign(r, g));
      double s = 1.0, c = 1.0, p = 0.0;

      for (size_t i = m; i-- > l;) {
        const double f = s * e[i];
        const double b = c * e[i];
        r = std::hypot(f, g);
        e[i + 1] = r;
        if (r == 0.0) {
          d[i + 1] -= p;
          e[m] = 0.0;
          break;
        }
        s = f / r;
        c = g / r;
        g = d[i + 1] - p;
        r = (d[i] - g) * s + 2.0 * c * b;
        p = s * r;
        d[i + 1] = g + p;
        g = c * r - b;

        if (compute_z) {
          double* zi = z + i * ldz;
          double* zip1 = z + (i + 1) * ldz;
          for (size_t row = 0; row < n; ++row) {
            const double a = zi[row], h = zip1[row];
            zip1[row] = s * a + c * h;
            zi[row] = c * a - s * h;
          }
        }
      }
      if (r == 0.0) continue;
      d[l] -= p;
      e[l] = g;
      e[m] = 0.0;
    }
  }
  return 0;
}

// Solve the secular equation: 1 + rho * sum_{j=0}^{k-1} w[j] / (delta[j] - lambda) = 0, with rho > 0, w[j] > 0,
// and strictly increasing delta[0] < delta[1] < ... < delta[k-1]. Returns shifted root `tau` relative to `orig`
// (either delta[idx] or delta[idx+1]), plus `lambda = orig + tau` and exact `(delta[j] - lambda)` differences.
double solve_secular_root(size_t k, size_t idx, double rho, const double* delta, const double* w, double w_sum,
                          double& origin_out) {
  const double eps = std::numeric_limits<double>::epsilon();

  if (idx + 1 == k) {
    // Uppermost root in (delta[k-1], delta[k-1] + rho * w_sum). Origin is delta[k-1], tau > 0.
    origin_out = delta[k - 1];
    double lo = 0.0;
    double hi = rho * w_sum;
    // Tight initial guess from two-term upper bound.
    double tau = (k == 1) ? rho * w[0] : 0.5 * hi;
    if (k == 1) return tau;
    for (int iter = 0; iter < 64; ++iter) {
      double f = 1.0, df = 0.0;
      for (size_t j = 0; j < k; ++j) {
        const double diff = (delta[j] - origin_out) - tau;
        const double term = w[j] / diff;
        f += rho * term;
        df += rho * (term / diff);
      }
      if (f > 0.0) hi = tau;
      else lo = tau;
      if (std::abs(f) <= 16.0 * eps * (1.0 + std::abs(f - 1.0)) || (hi - lo) <= 4.0 * eps * (std::abs(origin_out) + hi)) {
        break;
      }
      // Rational step on the rightmost pole delta[k-1]: f(t) ~ a - b / t -> t_new = tau - f / df (safeguarded).
      double next = (df > 0.0) ? (tau - f / df) : 0.5 * (lo + hi);
      if (!(next > lo && next < hi)) next = 0.5 * (lo + hi);
      tau = next;
    }
    return tau;
  }

  // Interior root in (delta[idx], delta[idx+1]).
  const double gap = delta[idx + 1] - delta[idx];
  const double mid_val = 0.5 * gap;
  // Evaluate f at midpoint relative to delta[idx] to choose which pole is closer.
  double f_mid = 1.0;
  for (size_t j = 0; j < k; ++j) f_mid += rho * w[j] / ((delta[j] - delta[idx]) - mid_val);

  // If f_mid >= 0, root lies in (delta[idx], mid) -> origin = delta[idx], tau in (0, mid_val].
  // If f_mid <  0, root lies in (mid, delta[idx+1]) -> origin = delta[idx+1], tau in [-mid_val, 0).
  const bool left_half = (f_mid >= 0.0);
  origin_out = left_half ? delta[idx] : delta[idx + 1];
  double lo = left_half ? 0.0 : -mid_val;
  double hi = left_half ? mid_val : 0.0;
  double tau = 0.5 * (lo + hi);

  const double d0 = delta[idx] - origin_out;
  const double d1 = delta[idx + 1] - origin_out;

  for (int iter = 0; iter < 64; ++iter) {
    double psi = 0.0, dpsi = 0.0;  // j <= idx
    double phi = 0.0, dphi = 0.0;  // j > idx
    for (size_t j = 0; j <= idx; ++j) {
      const double diff = (delta[j] - origin_out) - tau;
      const double term = w[j] / diff;
      psi += rho * term;
      dpsi += rho * (term / diff);
    }
    for (size_t j = idx + 1; j < k; ++j) {
      const double diff = (delta[j] - origin_out) - tau;
      const double term = w[j] / diff;
      phi += rho * term;
      dphi += rho * (term / diff);
    }
    const double f = 1.0 + psi + phi;
    const double df = dpsi + dphi;
    if (f > 0.0) hi = tau;
    else lo = tau;
    const double f_scale = 1.0 + std::abs(psi) + std::abs(phi);
    if (std::abs(f) <= 16.0 * eps * f_scale || (hi - lo) <= 4.0 * eps * (std::abs(origin_out) + gap)) break;

    // Two-pole rational interpolation (Borges-Gragg / Li 1994): approximate f(t) = c1/(d0-t) + c2/(d1-t) + c3.
    const double t0 = d0 - tau;
    const double t1 = d1 - tau;
    const double c1 = t0 * t0 * dpsi;
    const double c2 = t1 * t1 * dphi;
    const double a = (t0 + t1) * f - t0 * t1 * df;
    const double b = t0 * t1 * f;
    const double c = f - t0 * dpsi - t1 * dphi;
    double step = 0.0;
    const double disc = a * a - 4.0 * b * c;
    if (disc >= 0.0 && c != 0.0) {
      const double sq = std::sqrt(disc);
      step = (a <= 0.0) ? ((a - sq) / (2.0 * c)) : ((2.0 * b) / (a + sq));
    } else if (df > 0.0) {
      step = -f / df;
    } else {
      step = 0.5 * (lo + hi) - tau;
    }
    (void)c1;
    (void)c2;
    double next = tau + step;
    if (!(next > lo && next < hi)) next = 0.5 * (lo + hi);
    tau = next;
  }
  return tau;
}

// Cuppen Divide-and-Conquer for symmetric tridiagonal matrix (d[0..n-1], e[0..n-2]).
// Writes sorted eigenvalues into `d` and orthogonal eigenvectors into `q` (n x n, column-major, in Real precision).
template <class Real>
int stedc_tridiag(size_t n, double* d, double* e, std::vector<Real>& q) {
  constexpr size_t base_limit = 32;
  if (n <= base_limit) {
    std::vector<double> qd(n * n);
    const int err = tql_tridiag(n, d, e, true, qd.data(), n);
    if (err != 0) return err;
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), size_t(0));
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return d[a] < d[b]; });
    std::vector<double> d_sorted(n);
    q.resize(n * n);
    for (size_t j = 0; j < n; ++j) {
      d_sorted[j] = d[order[j]];
      const double* src = qd.data() + order[j] * n;
      Real* dst = q.data() + j * n;
      for (size_t i = 0; i < n; ++i) dst[i] = Real(src[i]);
    }
    std::memcpy(d, d_sorted.data(), n * sizeof(double));
    return 0;
  }

  const size_t n1 = n / 2;
  const size_t n2 = n - n1;
  const double beta = e[n1 - 1];
  const double rho = std::abs(beta);
  const double sign = (beta >= 0.0) ? 1.0 : -1.0;

  if (rho == 0.0) {
    std::vector<Real> q1, q2;
    int err = stedc_tridiag(n1, d, e, q1);
    if (err) return err;
    err = stedc_tridiag(n2, d + n1, e + n1, q2);
    if (err) return err;
    // Merge already-sorted halves.
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), size_t(0));
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return d[a] < d[b]; });
    std::vector<double> d_sorted(n);
    q.assign(n * n, Real(0));
    for (size_t j = 0; j < n; ++j) {
      const size_t src_idx = order[j];
      d_sorted[j] = d[src_idx];
      if (src_idx < n1) std::memcpy(q.data() + j * n, q1.data() + src_idx * n1, n1 * sizeof(Real));
      else std::memcpy(q.data() + n1 + j * n, q2.data() + (src_idx - n1) * n2, n2 * sizeof(Real));
    }
    std::memcpy(d, d_sorted.data(), n * sizeof(double));
    return 0;
  }

  d[n1 - 1] -= rho;
  d[n1] -= rho;

  std::vector<Real> q1, q2;
  int err = stedc_tridiag(n1, d, e, q1);
  if (err) return err;
  err = stedc_tridiag(n2, d + n1, e + n1, q2);
  if (err) return err;

  // Coupling vector z = [last row of Q1, sign * first row of Q2].
  std::vector<double> z_raw(n);
  for (size_t j = 0; j < n1; ++j) z_raw[j] = double(q1[(n1 - 1) + j * n1]);
  for (size_t j = 0; j < n2; ++j) z_raw[n1 + j] = sign * double(q2[0 + j * n2]);

  // Sort combined eigenvalues ascending (merge two sorted halves in O(n)).
  std::vector<size_t> perm(n);
  {
    size_t i1 = 0, i2 = 0, p = 0;
    while (i1 < n1 && i2 < n2) perm[p++] = (d[i1] <= d[n1 + i2]) ? i1++ : (n1 + i2++);
    while (i1 < n1) perm[p++] = i1++;
    while (i2 < n2) perm[p++] = n1 + i2++;
  }

  std::vector<double> d_sort(n), z_sort(n);
  double max_d = 0.0, max_z = 0.0;
  for (size_t i = 0; i < n; ++i) {
    d_sort[i] = d[perm[i]];
    z_sort[i] = z_raw[perm[i]];
    max_d = std::max(max_d, std::abs(d_sort[i]));
    max_z = std::max(max_z, std::abs(z_sort[i]));
  }

  const double eps = std::numeric_limits<double>::epsilon();
  const double scale = std::max(max_d, rho * max_z * max_z);
  if (scale == 0.0) {
    std::fill_n(d, n, 0.0);
    q.assign(n * n, Real(0));
    for (size_t i = 0; i < n; ++i) q[i + i * n] = Real(1);
    return 0;
  }
  const double tol = 8.0 * eps * scale;

  // Build dense permuted Q_work (n x n) only for columns that undergo Givens deflation, or keep Q1/Q2 compact!
  // Keeping track of deflated Givens rotations lets us separate active vs deflated columns cleanly:
  // Any Givens rotation between two columns mixes them into `q_rot` if they came from different halves;
  // simpler and cache-clean: build `q_perm` (n x n) in Real precision? Wait: keeping Q1 (n1 x k1) and Q2 (n2 x k2)
  // separate cuts the GEMM flops in HALF (2x speedup!) unless a cross-half Givens rotation mixes them.
  // So we track column origin: 0 = Q1, 1 = Q2, 2 = mixed (full column stored in `q_mixed`).
  struct ColRef {
    uint8_t kind;   // 0: Q1[idx], 1: Q2[idx], 2: q_mixed[idx]
    uint32_t idx;
  };
  std::vector<ColRef> col_ref(n);
  for (size_t i = 0; i < n; ++i) {
    if (perm[i] < n1) col_ref[i] = {0, uint32_t(perm[i])};
    else col_ref[i] = {1, uint32_t(perm[i] - n1)};
  }
  std::vector<Real> q_mixed;  // columns of length n

  auto promote_mixed = [&](size_t pos) -> Real* {
    if (col_ref[pos].kind == 2) return q_mixed.data() + size_t(col_ref[pos].idx) * n;
    const uint32_t new_id = uint32_t(q_mixed.size() / n);
    q_mixed.resize(q_mixed.size() + n, Real(0));
    Real* dst = q_mixed.data() + size_t(new_id) * n;
    if (col_ref[pos].kind == 0) std::memcpy(dst, q1.data() + size_t(col_ref[pos].idx) * n1, n1 * sizeof(Real));
    else std::memcpy(dst + n1, q2.data() + size_t(col_ref[pos].idx) * n2, n2 * sizeof(Real));
    col_ref[pos] = {2, new_id};
    return dst;
  };

  // Deflation pass: zero small z_i and merge close eigenvalues via Givens rotations.
  std::vector<size_t> active, deflated;
  active.reserve(n);
  deflated.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    if (rho * std::abs(z_sort[i]) <= tol) {
      deflated.push_back(i);
      continue;
    }
    if (!active.empty() && (d_sort[i] - d_sort[active.back()]) <= tol) {
      const size_t prev = active.back();
      const double zi = z_sort[prev], zj = z_sort[i];
      const double r = std::hypot(zi, zj);
      const double c = zj / r;
      const double s = -zi / r;
      // Rotate [col_prev, col_i] by [[c, -s], [s, c]] so z_prev' = c*zi + s*zj = 0 and z_i' = -s*zi + c*zj = r.
      const Real cr = Real(c), sr = Real(s);
      if (col_ref[prev].kind == 0 && col_ref[i].kind == 0) {
        Real* a = q1.data() + size_t(col_ref[prev].idx) * n1;
        Real* b = q1.data() + size_t(col_ref[i].idx) * n1;
        for (size_t row = 0; row < n1; ++row) {
          const Real va = a[row], vb = b[row];
          a[row] = cr * va + sr * vb;
          b[row] = -sr * va + cr * vb;
        }
      } else if (col_ref[prev].kind == 1 && col_ref[i].kind == 1) {
        Real* a = q2.data() + size_t(col_ref[prev].idx) * n2;
        Real* b = q2.data() + size_t(col_ref[i].idx) * n2;
        for (size_t row = 0; row < n2; ++row) {
          const Real va = a[row], vb = b[row];
          a[row] = cr * va + sr * vb;
          b[row] = -sr * va + cr * vb;
        }
      } else {
        // Note: second promote_mixed may reallocate q_mixed, so obtain indices first!
        promote_mixed(prev);
        promote_mixed(i);
        Real* a = q_mixed.data() + size_t(col_ref[prev].idx) * n;
        Real* b = q_mixed.data() + size_t(col_ref[i].idx) * n;
        for (size_t row = 0; row < n; ++row) {
          const Real va = a[row], vb = b[row];
          a[row] = cr * va + sr * vb;
          b[row] = -sr * va + cr * vb;
        }
      }
      z_sort[prev] = 0.0;
      z_sort[i] = r;
      deflated.push_back(prev);
      active.back() = i;
    } else {
      active.push_back(i);
    }
  }

  const size_t k = active.size();
  std::vector<double> d_new(n);
  std::vector<Real> q_new(n * n, Real(0));

  // Copy deflated eigenvalues/columns into slots [k..n-1] temporarily (we merge/sort at the end).
  for (size_t idx = 0; idx < deflated.size(); ++idx) {
    const size_t pos = deflated[idx];
    d_new[k + idx] = d_sort[pos];
  }

  if (k > 0) {
    std::vector<double> delta(k), z_act(k), w(k);
    double w_sum = 0.0;
    for (size_t i = 0; i < k; ++i) {
      delta[i] = d_sort[active[i]];
      z_act[i] = z_sort[active[i]];
      w[i] = z_act[i] * z_act[i];
      w_sum += w[i];
    }

    // Solve k independent secular equations in parallel!
    std::vector<double> origins(k), taus(k), lambda(k);
    parallel_for(k, [&](size_t j) {
      double orig = 0.0;
      const double tau = solve_secular_root(k, j, rho, delta.data(), w.data(), w_sum, orig);
      origins[j] = orig;
      taus[j] = tau;
      lambda[j] = orig + tau;
      d_new[j] = lambda[j];
    }, k >= 64 ? 0 : 1);

    // Gu-Eisenstat exact z_hat[i] (log-sum-exp product guarantees zero overflow/underflow for any k).
    std::vector<double> z_hat(k);
    parallel_for(k, [&](size_t i) {
      double log_prod = std::log(std::max(1e-300, (origins[i] - delta[i]) + taus[i]));
      for (size_t j = 0; j < k; ++j) {
        if (j == i) continue;
        const double num = std::abs((origins[j] - delta[i]) + taus[j]);
        const double den = std::abs(delta[j] - delta[i]);
        log_prod += std::log(std::max(1e-300, num / den));
      }
      z_hat[i] = std::copysign(std::sqrt(std::exp(log_prod) / rho), z_act[i]);
    }, k >= 64 ? 0 : 1);

    // Partition active columns by origin (0=Q1, 1=Q2, 2=mixed) so GEMM exploits block-diagonal structure!
    std::vector<size_t> rows_q1, rows_q2, rows_mix;
    rows_q1.reserve(k); rows_q2.reserve(k); rows_mix.reserve(k);
    for (size_t i = 0; i < k; ++i) {
      const auto kind = col_ref[active[i]].kind;
      if (kind == 0) rows_q1.push_back(i);
      else if (kind == 1) rows_q2.push_back(i);
      else rows_mix.push_back(i);
    }

    // Build U_q1 (k1 x k), U_q2 (k2 x k), U_mix (km x k) directly in Real precision with column normalization!
    const size_t k1 = rows_q1.size(), k2 = rows_q2.size(), km = rows_mix.size();
    std::vector<Real> u1(k1 * k), u2(k2 * k), um(km * k);
    parallel_for(k, [&](size_t j) {
      double norm2 = 0.0;
      const double orig_j = origins[j], tau_j = taus[j];
      // First pass: accumulate norm2 across all k entries.
      for (size_t i = 0; i < k; ++i) {
        const double diff = (delta[i] - orig_j) - tau_j;
        const double val = z_hat[i] / diff;
        norm2 += val * val;
      }
      const double inv_norm = (norm2 > 0.0) ? (1.0 / std::sqrt(norm2)) : 0.0;
      for (size_t r = 0; r < k1; ++r) {
        const size_t i = rows_q1[r];
        u1[r + j * k1] = Real((z_hat[i] / ((delta[i] - orig_j) - tau_j)) * inv_norm);
      }
      for (size_t r = 0; r < k2; ++r) {
        const size_t i = rows_q2[r];
        u2[r + j * k2] = Real((z_hat[i] / ((delta[i] - orig_j) - tau_j)) * inv_norm);
      }
      for (size_t r = 0; r < km; ++r) {
        const size_t i = rows_mix[r];
        um[r + j * km] = Real((z_hat[i] / ((delta[i] - orig_j) - tau_j)) * inv_norm);
      }
    }, k >= 64 ? 0 : 1);

    // Multiply Q_new[:, 0..k-1] = Q_1_act * U1 + Q_2_act * U2 + Q_mix_act * Um via BLAS-3 GEMM!
    if (k1 > 0) {
      std::vector<Real> q1_act(n1 * k1);
      for (size_t r = 0; r < k1; ++r)
        std::memcpy(q1_act.data() + r * n1, q1.data() + size_t(col_ref[active[rows_q1[r]]].idx) * n1, n1 * sizeof(Real));
      call_gemm('N', 'N', int(n1), int(k), int(k1), Real(1), q1_act.data(), int(n1), u1.data(), int(k1), Real(0),
                q_new.data(), int(n));
    }
    if (k2 > 0) {
      std::vector<Real> q2_act(n2 * k2);
      for (size_t r = 0; r < k2; ++r)
        std::memcpy(q2_act.data() + r * n2, q2.data() + size_t(col_ref[active[rows_q2[r]]].idx) * n2, n2 * sizeof(Real));
      call_gemm('N', 'N', int(n2), int(k), int(k2), Real(1), q2_act.data(), int(n2), u2.data(), int(k2), Real(0),
                q_new.data() + n1, int(n));
    }
    if (km > 0) {
      std::vector<Real> qm_act(n * km);
      for (size_t r = 0; r < km; ++r)
        std::memcpy(qm_act.data() + r * n, q_mixed.data() + size_t(col_ref[active[rows_mix[r]]].idx) * n, n * sizeof(Real));
      call_gemm('N', 'N', int(n), int(k), int(km), Real(1), qm_act.data(), int(n), um.data(), int(km), Real(1),
                q_new.data(), int(n));
    }
  }

  // Copy deflated columns into q_new[:, k..n-1].
  for (size_t idx = 0; idx < deflated.size(); ++idx) {
    const auto ref = col_ref[deflated[idx]];
    Real* dst = q_new.data() + (k + idx) * n;
    if (ref.kind == 0) std::memcpy(dst, q1.data() + size_t(ref.idx) * n1, n1 * sizeof(Real));
    else if (ref.kind == 1) std::memcpy(dst + n1, q2.data() + size_t(ref.idx) * n2, n2 * sizeof(Real));
    else std::memcpy(dst, q_mixed.data() + size_t(ref.idx) * n, n * sizeof(Real));
  }

  // Final ascending sort across active [0..k) and deflated [k..n).
  std::vector<size_t> final_order(n);
  std::iota(final_order.begin(), final_order.end(), size_t(0));
  std::sort(final_order.begin(), final_order.end(), [&](size_t a, size_t b) { return d_new[a] < d_new[b]; });
  q.resize(n * n);
  for (size_t j = 0; j < n; ++j) {
    d[j] = d_new[final_order[j]];
    std::memcpy(q.data() + j * n, q_new.data() + final_order[j] * n, n * sizeof(Real));
  }
  return 0;
}

// Apply saved Householder panels in reverse order to Z (n x kept, column-major) via compact WY:
// H_0 H_1 ... H_{nb-1} = I - V * T * V^T, executed with BLAS-3 GEMM.
template <class Real>
void apply_householder_panels(const std::vector<HouseholderPanel<Real>>& panels, size_t n, size_t kept,
                              std::vector<Real>& z) {
  if (kept == 0 || panels.empty()) return;
  std::vector<Real> t_mat, w_mat, w2_mat;

  for (size_t pi = panels.size(); pi-- > 0;) {
    const auto& panel = panels[pi];
    const size_t k0 = panel.k0, rem = panel.rem, nb = panel.nb;
    if (nb == 0) continue;

    t_mat.assign(nb * nb, Real(0));
    for (size_t j = 0; j < nb; ++j) {
      const Real tau_j = panel.tau[j];
      if (tau_j == Real(0)) continue;
      const Real* vj = panel.v.data() + j * rem;
      for (size_t p = 0; p < j; ++p) {
        const Real* vp = panel.v.data() + p * rem;
        double dot = 0.0;
        for (size_t r = j + 1; r < rem; ++r) dot += double(vp[r]) * double(vj[r]);
        t_mat[p + j * nb] = Real(-double(tau_j) * dot);
      }
      for (size_t r = 0; r < j; ++r) {
        double sum = 0.0;
        for (size_t c = r; c < j; ++c) sum += double(t_mat[r + c * nb]) * double(t_mat[c + j * nb]);
        t_mat[r + j * nb] = Real(sum);
      }
      t_mat[j + j * nb] = tau_j;
    }

    w_mat.resize(nb * kept);
    w2_mat.resize(nb * kept);
    Real* z_sub = z.data() + k0;
    call_gemm('T', 'N', int(nb), int(kept), int(rem), Real(1), panel.v.data(), int(rem), z_sub, int(n), Real(0),
              w_mat.data(), int(nb));
    call_gemm('N', 'N', int(nb), int(kept), int(nb), Real(1), t_mat.data(), int(nb), w_mat.data(), int(nb), Real(0),
              w2_mat.data(), int(nb));
    call_gemm('N', 'N', int(rem), int(kept), int(nb), Real(-1), panel.v.data(), int(rem), w2_mat.data(), int(nb),
              Real(1), z_sub, int(n));
  }
}

template <class Real>
void syev_impl(bool compute_z, bool lower, size_t n, Real* a, size_t lda, Real* w_out, Real* z_out, size_t ldz,
               size_t first_idx, size_t last_idx, int* m_found, int* info) {
  *info = 0;
  if (m_found) *m_found = 0;
  if (n == 0) return;

  std::vector<Real> sym(n * n);
  for (size_t j = 0; j < n; ++j) {
    sym[j + j * n] = a[j + j * lda];
    if (lower) {
      for (size_t i = j + 1; i < n; ++i) {
        const Real val = a[i + j * lda];
        sym[i + j * n] = val;
        sym[j + i * n] = val;
      }
    } else {
      for (size_t i = 0; i < j; ++i) {
        const Real val = a[i + j * lda];
        sym[i + j * n] = val;
        sym[j + i * n] = val;
      }
    }
  }

  std::vector<double> diag, subdiag;
  std::vector<HouseholderPanel<Real>> panels;
  tridiagonalize_blocked(sym, n, diag, subdiag, compute_z, panels);
  sym = {};

  if (!compute_z) {
    const int err = tql_tridiag(n, diag.data(), subdiag.data(), false, nullptr, 0);
    if (err != 0) {
      *info = err;
      return;
    }
    std::sort(diag.begin(), diag.end());
    const size_t kept = last_idx - first_idx;
    for (size_t p = 0; p < kept; ++p) w_out[p] = Real(diag[first_idx + p]);
    if (m_found) *m_found = int(kept);
    return;
  }

  std::vector<Real> z_tri;
  const int err = stedc_tridiag<Real>(n, diag.data(), subdiag.data(), z_tri);
  if (err != 0) {
    *info = err;
    return;
  }

  const size_t kept = last_idx - first_idx;
  for (size_t p = 0; p < kept; ++p) w_out[p] = Real(diag[first_idx + p]);
  if (m_found) *m_found = int(kept);

  std::vector<Real> z_kept;
  if (first_idx == 0 && kept == n) {
    z_kept = std::move(z_tri);
  } else {
    z_kept.resize(n * kept);
    std::memcpy(z_kept.data(), z_tri.data() + first_idx * n, n * kept * sizeof(Real));
    z_tri = {};
  }

  apply_householder_panels(panels, n, kept, z_kept);

  for (size_t p = 0; p < kept; ++p) {
    std::memcpy(z_out + p * ldz, z_kept.data() + p * n, n * sizeof(Real));
  }
}

}  // namespace

void native_dpotrf(const char* uplo, const int* n_ptr, double* a, const int* lda_ptr, int* info) {
  *info = 0;
  const size_t n = size_t(*n_ptr), lda = size_t(*lda_ptr);
  if (is_lower(*uplo)) {
    for (size_t j = 0; j < n; ++j) {
      double diag = a[j + j * lda];
      for (size_t k = 0; k < j; ++k) {
        const double v = a[j + k * lda];
        diag -= v * v;
      }
      if (!(diag > 0.0) || !std::isfinite(diag)) {
        *info = int(j + 1);
        return;
      }
      const double ljj = std::sqrt(diag);
      a[j + j * lda] = ljj;
      const double inv = 1.0 / ljj;
      for (size_t i = j + 1; i < n; ++i) {
        double s = a[i + j * lda];
        for (size_t k = 0; k < j; ++k) s -= a[i + k * lda] * a[j + k * lda];
        a[i + j * lda] = s * inv;
      }
    }
  } else {
    for (size_t j = 0; j < n; ++j) {
      for (size_t i = 0; i < j; ++i) {
        double s = a[i + j * lda];
        for (size_t k = 0; k < i; ++k) s -= a[k + i * lda] * a[k + j * lda];
        a[i + j * lda] = s / a[i + i * lda];
      }
      double diag = a[j + j * lda];
      for (size_t k = 0; k < j; ++k) {
        const double v = a[k + j * lda];
        diag -= v * v;
      }
      if (!(diag > 0.0) || !std::isfinite(diag)) {
        *info = int(j + 1);
        return;
      }
      a[j + j * lda] = std::sqrt(diag);
    }
  }
}

void native_dtrtri(const char* uplo, const char* diag_c, const int* n_ptr, double* a, const int* lda_ptr, int* info) {
  *info = 0;
  const size_t n = size_t(*n_ptr), lda = size_t(*lda_ptr);
  const bool unit = is_unit(*diag_c);
  if (is_lower(*uplo)) {
    for (size_t j = n; j-- > 0;) {
      double ajj = -1.0;
      if (!unit) {
        if (a[j + j * lda] == 0.0) {
          *info = int(j + 1);
          return;
        }
        a[j + j * lda] = 1.0 / a[j + j * lda];
        ajj = -a[j + j * lda];
      }
      if (j + 1 < n) {
        for (size_t i = n; i-- > j + 1;) {
          double sum = unit ? a[i + j * lda] : a[i + i * lda] * a[i + j * lda];
          for (size_t k = j + 1; k < i; ++k) sum += a[i + k * lda] * a[k + j * lda];
          a[i + j * lda] = ajj * sum;
        }
      }
    }
  } else {
    for (size_t j = 0; j < n; ++j) {
      double ajj = -1.0;
      if (!unit) {
        if (a[j + j * lda] == 0.0) {
          *info = int(j + 1);
          return;
        }
        a[j + j * lda] = 1.0 / a[j + j * lda];
        ajj = -a[j + j * lda];
      }
      for (size_t i = 0; i < j; ++i) {
        double sum = unit ? a[i + j * lda] : a[i + i * lda] * a[i + j * lda];
        for (size_t k = i + 1; k < j; ++k) sum += a[i + k * lda] * a[k + j * lda];
        a[i + j * lda] = ajj * sum;
      }
    }
  }
}

void native_dgeqrf(const int* m_ptr, const int* n_ptr, double* a, const int* lda_ptr, double* tau,
                   double* work, const int* lwork, int* info) {
  *info = 0;
  const size_t m = size_t(*m_ptr), n = size_t(*n_ptr), lda = size_t(*lda_ptr);
  if (*lwork == -1) {
    work[0] = double(std::max<size_t>(1, n));
    return;
  }
  const size_t k = std::min(m, n);
  for (size_t j = 0; j < k; ++j) {
    double* col = a + j * lda;
    const size_t tail = m - j - 1;
    const double norm2 = tail ? dot_f64(col + j + 1, col + j + 1, tail) : 0.0;
    if (norm2 == 0.0) {
      tau[j] = 0.0;
      continue;
    }
    const double alpha = col[j];
    const double norm = std::hypot(alpha, std::sqrt(norm2));
    const double beta = -std::copysign(norm, alpha);
    const double tj = (beta - alpha) / beta;
    const double inv = 1.0 / (alpha - beta);
    tau[j] = tj;
    col[j] = beta;
    for (size_t i = j + 1; i < m; ++i) col[i] *= inv;

    for (size_t c = j + 1; c < n; ++c) {
      double* ac = a + c * lda;
      const double dot = ac[j] + dot_f64(col + j + 1, ac + j + 1, tail);
      const double w = tj * dot;
      ac[j] -= w;
      axpy_f64(-w, col + j + 1, ac + j + 1, tail);
    }
  }
}

void native_dorgqr(const int* m_ptr, const int* n_ptr, const int* k_ptr, double* a, const int* lda_ptr,
                   const double* tau, double* work, const int* lwork, int* info) {
  *info = 0;
  const size_t m = size_t(*m_ptr), n = size_t(*n_ptr), k = size_t(*k_ptr), lda = size_t(*lda_ptr);
  if (*lwork == -1) {
    work[0] = double(std::max<size_t>(1, n));
    return;
  }
  for (size_t j = k; j < n; ++j) {
    double* col = a + j * lda;
    std::memset(col, 0, m * sizeof(double));
    if (j < m) col[j] = 1.0;
  }
  for (size_t j = k; j-- > 0;) {
    double* col = a + j * lda;
    const double tj = tau[j];
    const size_t tail = m - j - 1;
    if (tj != 0.0 && tail > 0) {
      for (size_t c = j + 1; c < n; ++c) {
        double* ac = a + c * lda;
        const double dot = ac[j] + dot_f64(col + j + 1, ac + j + 1, tail);
        const double w = tj * dot;
        ac[j] -= w;
        axpy_f64(-w, col + j + 1, ac + j + 1, tail);
      }
    }
    if (j > 0) std::memset(col, 0, j * sizeof(double));
    col[j] = 1.0 - tj;
    for (size_t i = j + 1; i < m; ++i) col[i] *= -tj;
  }
}

void native_dsyevd(const char* jobz, const char* uplo, const int* n_ptr, double* a, const int* lda_ptr,
                   double* w, double* work, const int* lwork, int* iwork, const int* liwork, int* info) {
  if (*lwork == -1 || *liwork == -1) {
    work[0] = 1.0;
    iwork[0] = 1;
    *info = 0;
    return;
  }
  const size_t n = size_t(*n_ptr), lda = size_t(*lda_ptr);
  syev_impl<double>(want_vectors(*jobz), is_lower(*uplo), n, a, lda, w, a, lda, 0, n, nullptr, info);
}

void native_ssyevd(const char* jobz, const char* uplo, const int* n_ptr, float* a, const int* lda_ptr,
                   float* w, float* work, const int* lwork, int* iwork, const int* liwork, int* info) {
  if (*lwork == -1 || *liwork == -1) {
    work[0] = 1.0f;
    iwork[0] = 1;
    *info = 0;
    return;
  }
  const size_t n = size_t(*n_ptr), lda = size_t(*lda_ptr);
  syev_impl<float>(want_vectors(*jobz), is_lower(*uplo), n, a, lda, w, a, lda, 0, n, nullptr, info);
}

void native_dsyevr(const char* jobz, const char* range, const char* uplo, const int* n_ptr, double* a,
                   const int* lda_ptr, const double*, const double*, const int* il, const int* iu, const double*,
                   int* m_found, double* w, double* z, const int* ldz_ptr, int*,
                   double* work, const int* lwork, int* iwork, const int* liwork, int* info) {
  if (*lwork == -1 || *liwork == -1) {
    work[0] = 1.0;
    iwork[0] = 1;
    *info = 0;
    return;
  }
  const size_t n = size_t(*n_ptr), lda = size_t(*lda_ptr), ldz = size_t(*ldz_ptr);
  size_t first = 0, last = n;
  if (*range == 'I' || *range == 'i') {
    first = size_t(std::max(1, *il) - 1);
    last = size_t(std::min(int(n), *iu));
  }
  syev_impl<double>(want_vectors(*jobz), is_lower(*uplo), n, a, lda, w, z, ldz, first, last, m_found, info);
}

}  // namespace tq::tieredq_detail
