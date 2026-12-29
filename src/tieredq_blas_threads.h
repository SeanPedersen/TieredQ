// Thread-cap hints for linear algebra calls. With the native C++20 backend, GEMM automatically runs single-threaded
// inside parallel regions and follows TieredQ's thread pool outside them, with zero global BLAS state.
#pragma once
#include <algorithm>
#include <cstdlib>
#include <limits>
#include "tieredq_parallel.h"

namespace tq::tieredq_detail {
inline int& blas_thread_cap() {
  static thread_local int cap=0;
  return cap;
}
class BlasThreadCap {
 public:
  explicit BlasThreadCap(int cap): previous_(blas_thread_cap()) { if (cap>0) blas_thread_cap()=cap; }
  ~BlasThreadCap() { blas_thread_cap()=previous_; }
  BlasThreadCap(const BlasThreadCap&)=delete;
  BlasThreadCap& operator=(const BlasThreadCap&)=delete;
 private:
  int previous_;
};

inline int default_blas_threads() {
  if (in_parallel()) return 1;
  if (blas_thread_cap()>0) return blas_thread_cap();
  return int(max_threads());
}

inline int query_blas_threads() {
  return in_parallel() ? 1 : std::max(1,std::min(default_blas_threads(),int(max_threads())));
}

// Preserved as a zero-cost RAII scope marker for callers that run GEMMs inside parallel regions.
class BlasThreads {
 public:
  explicit BlasThreads(int=0) noexcept {}
  BlasThreads(const BlasThreads&)=delete;
  BlasThreads& operator=(const BlasThreads&)=delete;
  static bool can_limit() noexcept { return true; }
};
} // namespace tq::tieredq_detail
