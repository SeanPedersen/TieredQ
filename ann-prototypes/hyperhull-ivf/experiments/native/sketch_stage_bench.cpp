// Pass-1 sketch stage breakdown (P0 of the scaling plan): where do ~18 cycles per sketched row go?
// Mimics Router::finish_query's bit-plane pass 1 for one query: candidate rows from F selected fine cells (address
// order) -> U2Weights128 4-row scan with prefetch + aux shuffles -> select_smallest(n_cand -> refine).
// Build: g++ -O3 -march=native -std=c++20 -I../../native/cpp sketch_stage_bench.cpp -o /path/sketch_stage_bench
// Run:   sketch_stage_bench [n_rows=1000000] [cells=1200] [rows_per_cell=41] [refine=260]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>
#include <sys/mman.h>

#include "kernels.hpp"
#include "select.hpp"

using namespace hh;
using Clock = std::chrono::steady_clock;
constexpr size_t kHiBytes = 32, kGroup = 4;
static const size_t kAhead = std::getenv("HH_AHEAD") ? std::strtoul(std::getenv("HH_AHEAD"), nullptr, 10) : 16;

static double ns_since(Clock::time_point t) { return std::chrono::duration<double, std::nano>(Clock::now() - t).count(); }

int main(int argc, char** argv) {
    const size_t n_rows = argc > 1 ? std::strtoul(argv[1], nullptr, 10) : 1'000'000;
    const size_t cells = argc > 2 ? std::strtoul(argv[2], nullptr, 10) : 1200;
    const size_t per_cell = argc > 3 ? std::strtoul(argv[3], nullptr, 10) : 41;
    const size_t refine = argc > 4 ? std::strtoul(argv[4], nullptr, 10) : 260;
    const size_t n_cells_total = n_rows / per_cell;
    std::mt19937_64 rng(1);
    // HH_HUGE=1: back the code arrays with 2 MB transparent huge pages (madvise before first touch)
    const bool huge = std::getenv("HH_HUGE") && std::getenv("HH_HUGE")[0] == '1';
    auto alloc = [huge](size_t bytes) {
        const size_t align = size_t{2} << 20, size = (bytes + align - 1) / align * align;
        void* ptr = std::aligned_alloc(align, size);
        if (huge) madvise(ptr, size, MADV_HUGEPAGE);
        return ptr;
    };
    struct Span8 { uint8_t* p; size_t n; uint8_t* data() const { return p; } uint8_t* begin() const { return p; } uint8_t* end() const { return p + n; } };
    struct SpanF { float* p; size_t n; float* data() const { return p; } float* begin() const { return p; } float* end() const { return p + n; } };
    Span8 hi{static_cast<uint8_t*>(alloc(n_rows * kHiBytes)), n_rows * kHiBytes};
    for (auto& b : hi) b = static_cast<uint8_t>(rng());
    SpanF aux{static_cast<float*>(alloc(n_rows * 2 * sizeof(float))), n_rows * 2};
    for (auto& a : aux) a = static_cast<float>(rng() % 1000) / 100.0f;
    std::vector<int8_t> w(128);
    for (auto& x : w) x = static_cast<int8_t>(rng() % 64);
    const U2Weights128 uw(w.data());

    const int reps = 200;
    double t_list = 0, t_scan = 0, t_select = 0, t_kernel_only = 0;
    std::vector<uint32_t> cand, sel;
    std::vector<int32_t> idots;
    std::vector<float> scores;
    SelectScratch ss;
    int64_t sink = 0;
    for (int r = 0; r < reps; ++r) {
        std::vector<uint32_t> chosen(cells);
        for (auto& c : chosen) c = static_cast<uint32_t>(rng() % n_cells_total);
        std::sort(chosen.begin(), chosen.end());
        auto t0 = Clock::now();
        cand.clear();
        for (uint32_t c : chosen) {
            const size_t at = cand.size();
            cand.resize(at + per_cell);
            std::iota(cand.begin() + static_cast<std::ptrdiff_t>(at), cand.end(), static_cast<uint32_t>(c * per_cell));
        }
        const size_t n = cand.size();
        idots.resize(n);
        scores.resize(n);
        t_list += ns_since(t0);

        t0 = Clock::now();
        auto hi_of = [&](size_t i) { return hi.data() + static_cast<size_t>(cand[i]) * kHiBytes; };
        auto aux_of = [&](size_t i) { return aux.data() + static_cast<size_t>(cand[i]) * 2; };
        for (size_t i = 0; i < n; i += kGroup) {
            if (i + kAhead < n) {
                _mm_prefetch(reinterpret_cast<const char*>(hi_of(i + kAhead)), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(hi_of(i + kAhead + 2)), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(aux_of(i + kAhead)), _MM_HINT_T0);
            }
            const __m128i idot = uw(hi_of(i), hi_of(i + 1), hi_of(i + 2), hi_of(i + 3));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(idots.data() + i), idot);
            const __m128 a01 = _mm_loadh_pi(_mm_loadl_pi(_mm_setzero_ps(), reinterpret_cast<const __m64*>(aux_of(i))),
                                            reinterpret_cast<const __m64*>(aux_of(i + 1)));
            const __m128 a23 = _mm_loadh_pi(_mm_loadl_pi(_mm_setzero_ps(), reinterpret_cast<const __m64*>(aux_of(i + 2))),
                                            reinterpret_cast<const __m64*>(aux_of(i + 3)));
            const __m128 bias = _mm_shuffle_ps(a01, a23, _MM_SHUFFLE(2, 0, 2, 0));
            const __m128 res = _mm_shuffle_ps(a01, a23, _MM_SHUFFLE(3, 1, 3, 1));
            _mm_storeu_ps(scores.data() + i, _mm_fnmadd_ps(_mm_set1_ps(0.3f), res,
                                                           _mm_fmadd_ps(_mm_set1_ps(-8.f), _mm_cvtepi32_ps(idot), bias)));
        }
        t_scan += ns_since(t0);

        // same rows again, now cache-hot: kernel + epilogue cost without memory stalls
        t0 = Clock::now();
        for (size_t i = 0; i < n; i += kGroup) {
            const __m128i idot = uw(hi_of(i), hi_of(i + 1), hi_of(i + 2), hi_of(i + 3));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(idots.data() + i), idot);
        }
        t_kernel_only += ns_since(t0);

        t0 = Clock::now();
        select_smallest(scores.data(), nullptr, n, refine, sel, ss);
        t_select += ns_since(t0);
        sink += sel.size() + idots[n / 2];
    }
    const double rows = static_cast<double>(cells * per_cell) * reps;
    std::printf("huge=%d n_rows=%zu cells=%zu x %zu rows (%zu/query) refine=%zu\n", int(huge), n_rows, cells, per_cell, cells * per_cell, refine);
    std::printf("  ns/row: cand list %.2f | scan (cold, prefetch) %.2f | kernel only (hot) %.2f | select %.2f | total %.2f\n",
                t_list / rows, t_scan / rows, t_kernel_only / rows, t_select / rows, (t_list + t_scan + t_select) / rows);
    std::printf("  us/query: %.1f   (sink %lld)\n", (t_list + t_scan + t_select) / reps / 1e3, static_cast<long long>(sink));
}
