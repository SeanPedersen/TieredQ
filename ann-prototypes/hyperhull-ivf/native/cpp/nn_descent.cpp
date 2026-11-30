// NN-descent k-NN graph refinement (see nn_descent.hpp).
#include "nn_descent.hpp"

#include <algorithm>
#include <atomic>
#include <limits>
#include <numeric>
#include <vector>

#include <immintrin.h>
#include <omp.h>

#include "kernels.hpp"

namespace hh {
namespace {

constexpr uint32_t kNone = UINT32_MAX;
constexpr float kFar = std::numeric_limits<float>::infinity();
constexpr size_t kLockStripes = size_t{1} << 16;
constexpr size_t kRowsPerTask = 256;

uint32_t mix_priority(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return static_cast<uint32_t>(x ^ (x >> 31));
}

class StripedLocks {
   public:
    StripedLocks() : flags_(kLockStripes) {}
    void lock(size_t row) {
        std::atomic_flag& f = flags_[row & (kLockStripes - 1)];
        while (f.test_and_set(std::memory_order_acquire))
            while (f.test(std::memory_order_relaxed)) _mm_pause();
    }
    void unlock(size_t row) { flags_[row & (kLockStripes - 1)].clear(std::memory_order_release); }

   private:
    std::vector<std::atomic_flag> flags_;
};

// Unsorted bounded max-heaps (k slots per row; the worst slot is replaced) with a lock-free reject bound.
class NeighbourHeaps {
   public:
    NeighbourHeaps(size_t n, size_t k) : k_(k), ids_(n * k, kNone), dist_(n * k, kFar), fresh_(n * k, 0), bound_(n, kFar) {}

    float bound(size_t row) const { return std::atomic_ref<const float>(bound_[row]).load(std::memory_order_relaxed); }

    // Caller holds the row lock. Returns true if `id` entered the heap.
    bool push_locked(size_t row, float d, uint32_t id) {
        if (d >= bound_[row]) return false;
        uint32_t* ids = ids_.data() + row * k_;
        float* dist = dist_.data() + row * k_;
        size_t worst = 0;
        for (size_t j = 0; j < k_; ++j) {
            if (ids[j] == id) return false;
            if (dist[j] > dist[worst]) worst = j;
        }
        ids[worst] = id;
        dist[worst] = d;
        fresh_[row * k_ + worst] = 1;
        float top = dist[0];
        for (size_t j = 1; j < k_; ++j) top = std::max(top, dist[j]);
        std::atomic_ref<float>(bound_[row]).store(top, std::memory_order_relaxed);
        return true;
    }

    uint32_t* ids(size_t row) { return ids_.data() + row * k_; }
    float* dist(size_t row) { return dist_.data() + row * k_; }
    uint8_t* fresh(size_t row) { return fresh_.data() + row * k_; }
    size_t k() const { return k_; }

   private:
    size_t k_;
    std::vector<uint32_t> ids_;
    std::vector<float> dist_;
    std::vector<uint8_t> fresh_;  // 1 = new (not yet joined)
    std::vector<float> bound_;    // worst distance per row
};

// Per row, the `cap` candidates of lowest hashed priority (an unbiased sample independent of thread timing).
class CandidateLists {
   public:
    CandidateLists(size_t n, size_t cap) : cap_(cap), ids_(n * cap), prio_(n * cap), count_(n, 0) {}

    void clear() { std::fill(count_.begin(), count_.end(), 0u); }

    // Caller holds the row lock.
    void offer_locked(size_t row, uint32_t id, uint32_t priority) {
        uint32_t* ids = ids_.data() + row * cap_;
        uint32_t* prio = prio_.data() + row * cap_;
        uint32_t& count = count_[row];
        for (uint32_t j = 0; j < count; ++j)
            if (ids[j] == id) return;
        if (count < cap_) {
            ids[count] = id;
            prio[count++] = priority;
            return;
        }
        const size_t worst = static_cast<size_t>(std::max_element(prio, prio + cap_) - prio);
        if (priority >= prio[worst]) return;
        ids[worst] = id;
        prio[worst] = priority;
    }

    const uint32_t* ids(size_t row) const { return ids_.data() + row * cap_; }
    uint32_t count(size_t row) const { return count_[row]; }
    bool contains(size_t row, uint32_t id) const {
        const uint32_t* list = ids(row);
        return std::find(list, list + count_[row], id) != list + count_[row];
    }

   private:
    size_t cap_;
    std::vector<uint32_t> ids_, prio_, count_;
};

class Descent {
   public:
    Descent(const DescentSpace& space, const DescentParams& p)
        : s_(space), p_(p), heaps_(space.n_rows, p.k), fresh_cand_(space.n_rows, p.max_candidates),
          old_cand_(space.n_rows, p.max_candidates), resid2_(space.n_rows, 0.0f) {
        if (s_.resid != nullptr)
            for (size_t r = 0; r < s_.n_rows; ++r) resid2_[r] = s_.resid[r] * s_.resid[r];
    }

    void seed(const uint32_t* init, size_t init_k) {
        const auto n = static_cast<int64_t>(s_.n_rows);
#pragma omp parallel for schedule(dynamic, kRowsPerTask)
        for (int64_t r = 0; r < n; ++r) {
            const auto row = static_cast<size_t>(r);
            for (size_t j = 0; j < init_k; ++j) {
                const uint32_t v = init[row * init_k + j];
                if (v == kNone || v == row) continue;
                heaps_.push_locked(row, distance(row, v), v);  // each row seeds only its own heap
            }
        }
    }

    // Returns the heap updates of one iteration.
    size_t iterate(size_t iteration) {
        collect_candidates(iteration);
        retire_forwarded();
        return local_join();
    }

    std::vector<uint32_t> sorted_neighbours() {
        const size_t n = s_.n_rows, k = p_.k;
        std::vector<uint32_t> out(n * k, kNone);
        std::vector<std::pair<float, uint32_t>> row_items;
#pragma omp parallel for schedule(static) private(row_items)
        for (int64_t r = 0; r < static_cast<int64_t>(n); ++r) {
            const auto row = static_cast<size_t>(r);
            row_items.clear();
            for (size_t j = 0; j < k; ++j)
                if (heaps_.ids(row)[j] != kNone) row_items.emplace_back(heaps_.dist(row)[j], heaps_.ids(row)[j]);
            std::sort(row_items.begin(), row_items.end());
            for (size_t j = 0; j < row_items.size(); ++j) out[row * k + j] = row_items[j].second;
        }
        return out;
    }

   private:
    float distance(size_t u, size_t v) const {
        const float exact = l2sq(s_.z + u * s_.dims, s_.z + v * s_.dims, s_.dims);
        if (s_.resid == nullptr) return exact;
        return exact + resid2_[u] + resid2_[v] - 2.0f * s_.gamma * s_.resid[u] * s_.resid[v];
    }

    void offer_candidate(CandidateLists& lists, size_t row, uint32_t id, uint32_t priority) {
        locks_.lock(row);
        lists.offer_locked(row, id, priority);
        locks_.unlock(row);
    }

    // Forward (own heap) and reverse (rows listing r) neighbours, split by their new/old flag.
    void collect_candidates(size_t iteration) {
        fresh_cand_.clear();
        old_cand_.clear();
        const uint64_t salt = p_.seed ^ (static_cast<uint64_t>(iteration) << 48);
        const auto n = static_cast<int64_t>(s_.n_rows);
#pragma omp parallel for schedule(dynamic, kRowsPerTask)
        for (int64_t r = 0; r < n; ++r) {
            const auto row = static_cast<uint32_t>(r);
            const uint32_t* ids = heaps_.ids(row);
            const uint8_t* fresh = heaps_.fresh(row);
            for (size_t j = 0; j < p_.k; ++j) {
                const uint32_t v = ids[j];
                if (v == kNone) continue;
                CandidateLists& lists = fresh[j] ? fresh_cand_ : old_cand_;
                const uint32_t priority = mix_priority(salt ^ (static_cast<uint64_t>(row) << 24) ^ v);
                offer_candidate(lists, row, v, priority);
                offer_candidate(lists, v, row, priority);
            }
        }
    }

    // New neighbours that were forwarded this round have been joined: mark them old.
    void retire_forwarded() {
        const auto n = static_cast<int64_t>(s_.n_rows);
#pragma omp parallel for schedule(static)
        for (int64_t r = 0; r < n; ++r) {
            const auto row = static_cast<size_t>(r);
            const uint32_t* ids = heaps_.ids(row);
            uint8_t* fresh = heaps_.fresh(row);
            for (size_t j = 0; j < p_.k; ++j)
                if (fresh[j] && fresh_cand_.contains(row, ids[j])) fresh[j] = 0;
        }
    }

    bool offer_neighbour(size_t row, float d, uint32_t id) {
        if (d >= heaps_.bound(row)) return false;
        locks_.lock(row);
        const bool entered = heaps_.push_locked(row, d, id);
        locks_.unlock(row);
        return entered;
    }

    size_t local_join() {
        size_t updates = 0;
        const auto n = static_cast<int64_t>(s_.n_rows);
#pragma omp parallel for schedule(dynamic, kRowsPerTask) reduction(+ : updates)
        for (int64_t r = 0; r < n; ++r) {
            const auto row = static_cast<size_t>(r);
            const uint32_t* fresh = fresh_cand_.ids(row);
            const uint32_t* old = old_cand_.ids(row);
            const uint32_t n_fresh = fresh_cand_.count(row), n_old = old_cand_.count(row);
            for (uint32_t i = 0; i < n_fresh; ++i) {
                const uint32_t u = fresh[i];
                for (uint32_t j = i + 1; j < n_fresh; ++j) updates += join(u, fresh[j]);
                for (uint32_t j = 0; j < n_old; ++j)
                    if (old[j] != u) updates += join(u, old[j]);
            }
        }
        return updates;
    }

    size_t join(uint32_t u, uint32_t v) {
        const float d = distance(u, v);
        return static_cast<size_t>(offer_neighbour(u, d, v)) + static_cast<size_t>(offer_neighbour(v, d, u));
    }

    const DescentSpace& s_;
    const DescentParams& p_;
    NeighbourHeaps heaps_;
    CandidateLists fresh_cand_, old_cand_;
    std::vector<float> resid2_;
    StripedLocks locks_;
};

}  // namespace

std::vector<uint32_t> nn_descent(const DescentSpace& space, const uint32_t* init, size_t init_k,
                                 const DescentParams& params, DescentStats* stats) {
    Descent descent(space, params);
    descent.seed(init, init_k);
    const auto stop_below = static_cast<size_t>(params.delta * static_cast<float>(space.n_rows * params.k));
    for (size_t it = 0; it < params.max_iters; ++it) {
        const size_t updates = descent.iterate(it);
        if (stats) {
            stats->iterations = it + 1;
            stats->updates.push_back(updates);
        }
        if (updates <= stop_below) break;
    }
    return descent.sorted_neighbours();
}

}  // namespace hh
