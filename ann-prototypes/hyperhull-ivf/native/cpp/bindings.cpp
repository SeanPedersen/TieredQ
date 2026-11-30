// nanobind bindings: HullRouter keeps references to the numpy arrays it views (no copies).
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/unique_ptr.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>

#include "builder.hpp"
#include "cell_graph.hpp"
#include "nn_descent.hpp"
#include "kernels.hpp"
#include "partition.hpp"
#include "router.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace {

template <typename T, typename Dim>
using Array = nb::ndarray<const T, Dim, nb::c_contig, nb::device::cpu>;
using F1 = Array<float, nb::ndim<1>>;
using F2 = Array<float, nb::ndim<2>>;
using Any2 = nb::ndarray<nb::ro, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using U2 = Array<uint8_t, nb::ndim<2>>;
using I1 = Array<int64_t, nb::ndim<1>>;
using U32_2 = Array<uint32_t, nb::ndim<2>>;

template <typename T>
nb::ndarray<nb::numpy, T, nb::ndim<1>> owned_1d(const std::vector<T>& values) {
    auto* data = new T[values.size()];
    std::copy(values.begin(), values.end(), data);
    nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<T*>(p); });
    return nb::ndarray<nb::numpy, T, nb::ndim<1>>(data, {values.size()}, owner);
}

template <typename T>
nb::ndarray<nb::numpy, T, nb::ndim<2>> owned_2d(T* data, size_t rows, size_t cols) {
    nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<T*>(p); });
    return nb::ndarray<nb::numpy, T, nb::ndim<2>>(data, {rows, cols}, owner);
}

void expect(bool ok, const std::string& what) {
    if (!ok) throw std::invalid_argument("HullRouter: " + what);
}

class PyRouter {
   public:
    using Shape3 = std::tuple<size_t, size_t, size_t>;
    PyRouter(F1 mean, F2 proj, F1 proj_offset, F2 coarse_z, U2 fine_codes, F1 fine_lo, F1 fine_step, F1 fine_bias,
             U2 sketch_codes, F1 sketch_lo, F1 sketch_step, F1 sketch_bias, F1 sketch_resid, Any2 vectors, I1 ids,
             I1 coarse_offsets, I1 fine_offsets, size_t fine_per_coarse, float gamma, size_t prefix_dims,
             size_t fine_used_dims, Shape3 fine_shape, Shape3 sketch_shape, bool residual_sketch,
             std::optional<F1> fine_rank_bias, bool bitplane)
        : arrays_(mean, proj, proj_offset, coarse_z, fine_codes, fine_lo, fine_step, fine_bias, sketch_codes,
                  sketch_lo, sketch_step, sketch_bias, sketch_resid, vectors, ids, coarse_offsets, fine_offsets),
          fine_rank_bias_(fine_rank_bias),
          router_(make_view(fine_per_coarse, gamma, prefix_dims, fine_used_dims, fine_shape, sketch_shape,
                            residual_sketch, bitplane)) {}

    // Zero-copy constructor owning a C++ FastBuild directly (avoids duplicating 896 MB vectors in Python).
    PyRouter(std::shared_ptr<hh::FastBuild> owned, float gamma, bool bitplane, bool residual_sketch)
        : owned_(std::move(owned)),
          dim_(owned_->dim),
          n_vectors_(owned_->n_rows),
          router_(make_owned_view(*owned_, gamma, bitplane, residual_sketch)) {
        // Router has copied fine/sketch codes into its bitplane arrays; release raw input code buffers immediately.
        owned_->fine_codes.clear(); owned_->fine_codes.shrink_to_fit();
        owned_->sketch_codes.clear(); owned_->sketch_codes.shrink_to_fit();
    }

    hh::Router& native_router() { return router_; }
    void release_z() {
        if (owned_) {
            owned_->z_ordered.clear();
            owned_->z_ordered.shrink_to_fit();
            owned_->centered_norm2.clear();
            owned_->centered_norm2.shrink_to_fit();
        }
    }

    std::tuple<nb::ndarray<nb::numpy, float, nb::ndim<2>>, nb::ndarray<nb::numpy, int64_t, nb::ndim<2>>,
               nb::ndarray<nb::numpy, uint32_t, nb::ndim<2>>>
    search(F2 queries, size_t k, size_t shortlist, size_t fine_cells, size_t rerank, size_t refine, size_t gap, size_t hops,
           size_t expand_from, size_t expand_k, size_t expand_exact, size_t n_threads) const {
        expect(queries.shape(1) == dim_, "query dim mismatch");
        const size_t nq = queries.shape(0);
        auto* dist = new float[nq * k];
        auto* ids = new int64_t[nq * k];
        constexpr size_t stat_cols = sizeof(hh::QueryStats) / sizeof(uint32_t);
        auto* stats = new uint32_t[nq * stat_cols];
        const hh::SearchParams params{k, shortlist, fine_cells, rerank, refine, gap, hops, expand_from, expand_k, expand_exact};
        {
            nb::gil_scoped_release release;
            router_.search_batch(queries.data(), nq, params, n_threads, dist, ids, reinterpret_cast<hh::QueryStats*>(stats));
        }
        return {owned_2d(dist, nq, k), owned_2d(ids, nq, k), owned_2d(stats, nq, stat_cols)};
    }

    void build_graph(size_t k, size_t shortlist, size_t fine_cells, size_t rerank, size_t refine, bool reverse_edges,
                     size_t refine_fanout, size_t n_threads, std::optional<F2> z, std::optional<F1> resid) {
        if (z.has_value() || resid.has_value()) {
            expect(z.has_value() && resid.has_value(), "both z and resid must be provided");
            expect(z->shape(0) == n_vectors_ && resid->shape(0) == n_vectors_, "z/resid row mismatch");
        }
        nb::gil_scoped_release release;
        if (z.has_value())
            router_.build_graph_from_z(k, {k, shortlist, fine_cells, rerank, refine}, z->data(), resid->data(), n_threads, reverse_edges);
        else
            router_.build_graph(k, {k, shortlist, fine_cells, rerank, refine}, n_threads, reverse_edges);
        if (refine_fanout > 0) router_.refine_graph(refine_fanout, n_threads);
    }

    void set_graph(U32_2 graph) {
        expect(graph.shape(0) == n_vectors_, "graph rows must equal the vector count");
        nb::gil_scoped_release release;
        router_.set_graph(graph.data(), graph.shape(1));
    }

    // stored row → original id (graph rows are stored rows)
    nb::ndarray<nb::numpy, int64_t, nb::ndim<1>> stored_ids() const {
        const int64_t* src = owned_ ? owned_->ids.data() : std::get<14>(arrays_).data();
        return owned_1d(std::vector<int64_t>(src, src + n_vectors_));
    }

    nb::ndarray<nb::numpy, uint32_t, nb::ndim<2>> graph() const {
        const size_t k = router_.graph_k(), n = k ? router_.graph().size() / k : 0;
        auto* copy = new uint32_t[n * k];
        std::copy(router_.graph().begin(), router_.graph().end(), copy);
        return owned_2d(copy, n, k);
    }

   private:
    static hh::IndexView make_owned_view(const hh::FastBuild& b, float gamma, bool bitplane, bool residual_sketch) {
        return {b.n_rows,
                b.dim,
                b.pca_dims,
                b.coarse_dims,
                b.pca_dims,
                4,
                b.n_coarse,
                b.fine_per_coarse,
                b.mean.data(),
                b.proj.data(),
                b.proj_offset.data(),
                b.coarse_z.data(),
                b.fine_codes.data(),
                b.fine_lo.data(),
                b.fine_step.data(),
                b.fine_bias.data(),
                b.sketch_codes.data(),
                b.sketch_lo.data(),
                b.sketch_step.data(),
                b.sketch_bias.data(),
                b.sketch_resid.data(),
                b.is_f16 ? nullptr : b.vectors_f32.data(),
                b.ids.data(),
                b.coarse_offsets.data(),
                b.fine_offsets.data(),
                gamma,
                bitplane ? 0 : size_t{128},
                0,
                b.is_f16 ? b.vectors_f16.data() : nullptr,
                0, 0, 0, 0, 0, 0,
                residual_sketch,
                b.fine_rank_bias.data(),
                bitplane};
    }

    hh::IndexView make_view(size_t m, float gamma, size_t prefix_dims, size_t fine_used_dims,
                            Shape3 fine_shape, Shape3 sketch_shape, bool residual_sketch, bool bitplane) {
        const auto& [mean, proj, proj_offset, coarse_z, fine_codes, fine_lo, fine_step, fine_bias, sketch_codes,
                     sketch_lo, sketch_step, sketch_bias, sketch_resid, vectors, ids, coarse_offsets,
                     fine_offsets] = arrays_;
        const size_t n = vectors.shape(0), pca = proj.shape(0), n_coarse = coarse_z.shape(0);
        const auto [fn4, fn2, fn1] = fine_shape;
        const auto [sn4, sn2, sn1] = sketch_shape;
        const bool tiered_fine = (fn4 + fn2 + fn1) > 0;
        const bool tiered_sketch = (sn4 + sn2 + sn1) > 0;
        const size_t fine_dims = tiered_fine ? (fn4 + fn2 + fn1) : 2 * fine_codes.shape(1);
        dim_ = vectors.shape(1);
        n_vectors_ = n;
        expect(proj.shape(1) == dim_ && mean.shape(0) == dim_ && proj_offset.shape(0) == pca, "projection shape");
        expect(fine_codes.shape(0) == n_coarse * m && fine_lo.shape(0) == fine_dims && fine_step.shape(0) == fine_dims,
               "fine_codes shape");
        if (tiered_fine) expect(fine_codes.shape(1) == fn4 / 2 + fn2 / 4 + fn1 / 8, "tiered fine_codes width");
        size_t sketch_bits = 0;
        if (tiered_sketch) {
            const size_t sdims = sn4 + sn2 + sn1;
            expect(sketch_codes.shape(0) == n && sketch_codes.shape(1) == sn4 / 2 + sn2 / 4 + sn1 / 8, "tiered sketch_codes shape");
            expect(sketch_lo.shape(0) == sdims && sketch_step.shape(0) == sdims, "tiered sketch_lo/step shape");
        } else {
            sketch_bits = 8 * sketch_codes.shape(1) / pca;
            expect(sketch_codes.shape(0) == n && sketch_codes.shape(1) * 8 == pca * sketch_bits, "sketch_codes shape");
        }
        expect(fine_bias.shape(0) == n_coarse * m && sketch_bias.shape(0) == n && sketch_resid.shape(0) == n,
               "bias shape");
        if (fine_rank_bias_.has_value()) expect(fine_rank_bias_->shape(0) == n_coarse * m, "fine_rank_bias shape");
        expect(ids.shape(0) == n && coarse_offsets.shape(0) == n_coarse + 1 &&
                   fine_offsets.shape(0) == n_coarse * m + 1,
               "offsets shape");
        const auto dt = vectors.dtype();
        const bool is_f32 = dt.code == static_cast<uint8_t>(nb::dlpack::dtype_code::Float) && dt.bits == 32;
        const bool is_f16 = dt.code == static_cast<uint8_t>(nb::dlpack::dtype_code::Float) && dt.bits == 16;
        expect(is_f32 || is_f16, "vectors must be float32 or float16");
        return {n,
                dim_,
                pca,
                coarse_z.shape(1),
                fine_dims,
                sketch_bits,
                n_coarse,
                m,
                mean.data(),
                proj.data(),
                proj_offset.data(),
                coarse_z.data(),
                fine_codes.data(),
                fine_lo.data(),
                fine_step.data(),
                fine_bias.data(),
                sketch_codes.data(),
                sketch_lo.data(),
                sketch_step.data(),
                sketch_bias.data(),
                sketch_resid.data(),
                is_f32 ? static_cast<const float*>(vectors.data()) : nullptr,
                ids.data(),
                coarse_offsets.data(),
                fine_offsets.data(),
                gamma,
                prefix_dims,
                fine_used_dims,
                is_f16 ? static_cast<const uint16_t*>(vectors.data()) : nullptr,
                fn4,
                fn2,
                fn1,
                sn4,
                sn2,
                sn1,
                residual_sketch,
                fine_rank_bias_.has_value() ? fine_rank_bias_->data() : nullptr,
                bitplane};
    }

    std::tuple<F1, F2, F1, F2, U2, F1, F1, F1, U2, F1, F1, F1, F1, Any2, I1, I1, I1> arrays_;
    std::optional<F1> fine_rank_bias_;
    std::shared_ptr<hh::FastBuild> owned_;
    size_t dim_ = 0, n_vectors_ = 0;
    hh::Router router_;
};

// OpenMP thread budget of TieredQ's training for one call (restored afterwards)
class OmpThreads {
   public:
    explicit OmpThreads(size_t threads) : previous_(omp_get_max_threads()) {
        if (threads) omp_set_num_threads(static_cast<int>(threads));
    }
    ~OmpThreads() { omp_set_num_threads(previous_); }
    OmpThreads(const OmpThreads&) = delete;
    OmpThreads& operator=(const OmpThreads&) = delete;

   private:
    int previous_;
};

class PyPartition {
   public:
    PyPartition(F2 rows, size_t coarse_lists, size_t fine_per_coarse, double coarse_epochs, uint32_t sample_rows_per_list,
                double fine_epochs, uint64_t seed, size_t n_threads)
        : partition_(build(rows, {coarse_lists, fine_per_coarse, coarse_epochs, sample_rows_per_list, fine_epochs, seed},
                           n_threads)) {}

    auto order() const { return owned_1d(partition_.order); }
    auto coarse_offsets() const { return owned_1d(partition_.coarse_offsets); }
    auto fine_offsets() const { return owned_1d(partition_.fine_offsets); }
    auto coarse_centroids() const { return centroid_matrix(partition_.coarse_centroids); }
    auto fine_centroids() const { return centroid_matrix(partition_.fine_centroids); }
    nb::dict build_stats() const {
        nb::dict out;
        out["coarse_s"] = partition_.stats.coarse_s;
        out["fine_s"] = partition_.stats.fine_s;
        return out;
    }

   private:
    static hh::Partition build(F2 rows, const hh::PartitionConfig& config, size_t n_threads) {
        nb::gil_scoped_release release;
        const OmpThreads threads(n_threads);
        return hh::Partition(rows.data(), rows.shape(0), rows.shape(1), config);
    }

    nb::ndarray<nb::numpy, float, nb::ndim<2>> centroid_matrix(const std::vector<float>& values) const {
        auto* data = new float[values.size()];
        std::copy(values.begin(), values.end(), data);
        return owned_2d(data, values.size() / partition_.dim(), partition_.dim());
    }

    hh::Partition partition_;
};

}  // namespace

NB_MODULE(_hyperhull, m) {
    m.attr("SIMD_LEVEL") = hh::kSimdLevel;
    nb::class_<PyRouter>(m, "HullRouter")
        .def(nb::init<F1, F2, F1, F2, U2, F1, F1, F1, U2, F1, F1, F1, F1, Any2, I1, I1, I1, size_t, float, size_t, size_t,
                      PyRouter::Shape3, PyRouter::Shape3, bool, std::optional<F1>, bool>(),
             "mean"_a, "proj"_a, "proj_offset"_a, "coarse_z"_a, "fine_codes"_a, "fine_lo"_a, "fine_step"_a,
             "fine_bias"_a, "sketch_codes"_a, "sketch_lo"_a, "sketch_step"_a, "sketch_bias"_a, "sketch_resid"_a,
             "vectors"_a, "ids"_a, "coarse_offsets"_a, "fine_offsets"_a, "fine_per_coarse"_a, "gamma"_a,
             "prefix_dims"_a = 0, "fine_used_dims"_a = 0,
             "fine_shape"_a = PyRouter::Shape3{0, 0, 0}, "sketch_shape"_a = PyRouter::Shape3{0, 0, 0},
             "residual_sketch"_a = false, "fine_rank_bias"_a = nb::none(), "bitplane"_a = false)
        .def("search", &PyRouter::search, "queries"_a, "k"_a = 10, "shortlist"_a, "fine_cells"_a, "rerank"_a,
             "refine"_a = 0, "gap"_a = 0, "hops"_a = 0, "expand_from"_a = 0, "expand_k"_a = 0, "expand_exact"_a = 0,
             "n_threads"_a = 1,
             "Returns (distances, ids, stats) per query; stats columns: sketched, reranked, expanded, ns per stage "
             "(project, coarse, fine, sketch, refine, rerank, expand). One thread = one query stream. "
             "hops > 0 expands the results along the k-NN graph (see build_graph).")
        .def("build_graph", &PyRouter::build_graph, "k"_a = 16, "shortlist"_a = 64, "fine_cells"_a = 128, "rerank"_a = 60,
             "refine"_a = 400, "reverse_edges"_a = true, "refine_fanout"_a = 0, "n_threads"_a = 32,
             "z"_a = nb::none(), "resid"_a = nb::none(),
             "k-NN graph by self-search with the given params (+ reverse edges, + optional NN-descent round).")
        .def("set_graph", &PyRouter::set_graph, "graph"_a,
             "Adopt an external k-NN graph: n_vectors × k neighbour rows (stored-row space, uint32).")
        .def("graph", &PyRouter::graph, "Copy of the k-NN graph (rows × k neighbour rows in index order).")
        .def("stored_ids", &PyRouter::stored_ids, "Original id of every stored row (the graph's row space).");

    m.def(
        "build_router",
        [](Any2 rows, size_t coarse_lists, size_t fine_per_coarse, size_t pca_dims, size_t coarse_dims,
           size_t pca_sample, double coarse_epochs, uint32_t sample_rows_per_list, double fine_epochs,
           float gamma, float beta, bool residual, bool bitplane, size_t graph_k, size_t graph_shortlist,
           size_t graph_fine_cells, size_t graph_rerank, size_t graph_refine, bool graph_reverse, std::optional<bool> graph_reproject, std::optional<bool> stream_z,
           const std::string& graph_method, size_t graph_coarse_probe, size_t graph_pool_cells,
           size_t graph_candidates, size_t graph_descent_k, size_t graph_descent_candidates,
           size_t graph_descent_iters, float graph_descent_delta, uint64_t seed, size_t n_threads) {
            expect(graph_method == "search" || graph_method == "cells" || graph_method == "descent",
                   "graph_method must be search, cells or descent");
            const auto dt = rows.dtype();
            const bool is_f32 = dt.code == static_cast<uint8_t>(nb::dlpack::dtype_code::Float) && dt.bits == 32;
            const bool is_f16 = dt.code == static_cast<uint8_t>(nb::dlpack::dtype_code::Float) && dt.bits == 16;
            expect(is_f32 || is_f16, "build_router: rows must be float32 or float16");
            const size_t n = rows.shape(0), d = rows.shape(1);
            hh::BuildConfig cfg;
            cfg.coarse_lists = coarse_lists;
            cfg.fine_per_coarse = fine_per_coarse;
            cfg.pca_dims = pca_dims;
            cfg.coarse_dims = coarse_dims;
            cfg.pca_sample = pca_sample;
            cfg.coarse_epochs = coarse_epochs;
            cfg.sample_rows_per_list = sample_rows_per_list;
            cfg.fine_epochs = fine_epochs;
            cfg.beta = beta;
            cfg.residual = residual;
            cfg.seed = seed;
            // re-projecting a row costs dim·pca_dims FLOPs: negligible at 128-d, +55% graph time at 1536-d
            const bool cheap_projection = d <= 2 * pca_dims;
            const bool reproject = graph_method == "search" && graph_reproject.value_or(cheap_projection);
            const bool z_unused = graph_k == 0 || reproject;
            cfg.stream_z = stream_z.value_or(cheap_projection && z_unused);
            expect(!cfg.stream_z || z_unused, "build_router: stream_z needs graph_k=0 or graph_reproject");
            double ctor_s = 0.0, graph_s = 0.0, graph_cand_s = 0.0;
            size_t descent_iters = 0;
            std::shared_ptr<hh::FastBuild> built;
            std::unique_ptr<PyRouter> router;
            {
                nb::gil_scoped_release release;
                const OmpThreads threads(n_threads);
                built = std::make_shared<hh::FastBuild>(
                    is_f32 ? static_cast<const float*>(rows.data()) : nullptr,
                    is_f16 ? static_cast<const uint16_t*>(rows.data()) : nullptr, n, d, cfg);
                // z (n × pca_dims fp32) is the largest build buffer; free it before the router constructor when
                // nothing reads it (no graph, or a graph that re-projects its rows block by block)
                if (z_unused) {
                    built->z_ordered.clear(); built->z_ordered.shrink_to_fit();
                    built->centered_norm2.clear(); built->centered_norm2.shrink_to_fit();
                }
                const auto tc = std::chrono::steady_clock::now();
                router = std::make_unique<PyRouter>(built, gamma, bitplane, residual);
                ctor_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tc).count();
                if (graph_k > 0) {
                    const auto tg = std::chrono::steady_clock::now();
                    const size_t g_thr = n_threads ? n_threads : static_cast<size_t>(omp_get_max_threads());
                    const hh::SearchParams graph_params{graph_k, graph_shortlist, graph_fine_cells, graph_rerank,
                                                        graph_refine};
                    if (reproject) {
                        router->native_router().build_graph(graph_k, graph_params, g_thr, graph_reverse);
                    } else if (graph_method == "search") {
                        router->native_router().build_graph_from_z(
                            graph_k, {graph_k, graph_shortlist, graph_fine_cells, graph_rerank, graph_refine},
                            built->z_ordered.data(), built->sketch_resid.data(), g_thr, graph_reverse);
                    } else {
                        const bool descent = graph_method == "descent";
                        const size_t n_cand = std::max(descent ? graph_descent_k : graph_candidates, graph_k);
                        const hh::CellGraphInput input{built->n_rows, built->pca_dims, built->coarse_dims,
                                                       built->n_coarse, built->fine_per_coarse,
                                                       built->z_ordered.data(), built->centered_norm2.data(),
                                                       built->sketch_resid.data(), built->coarse_z.data(),
                                                       built->coarse_offsets.data(), built->fine_offsets.data()};
                        auto candidates = hh::cell_graph_candidates(input, {graph_coarse_probe, graph_pool_cells, n_cand, gamma});
                        graph_cand_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tg).count();
                        if (descent) {
                            const bool exact_space = built->pca_dims == built->dim;
                            const hh::DescentSpace space{built->n_rows, built->pca_dims, built->z_ordered.data(),
                                                         exact_space ? nullptr : built->sketch_resid.data(), gamma};
                            hh::DescentStats dstats;
                            candidates = hh::nn_descent(space, candidates.data(), n_cand,
                                                        {n_cand, graph_descent_candidates, graph_descent_iters,
                                                         graph_descent_delta, seed},
                                                        &dstats);
                            descent_iters = dstats.iterations;
                        }
                        router->release_z();
                        router->native_router().build_graph_from_candidates(graph_k, candidates.data(), n_cand, g_thr,
                                                                            graph_reverse);
                    }
                    graph_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tg).count();
                }
                router->release_z();
            }
            nb::dict stats;
            stats["pca_s"] = built->stats.pca_s;
            stats["project_s"] = built->stats.project_s;
            stats["coarse_s"] = built->stats.coarse_s;
            stats["fine_s"] = built->stats.fine_s;
            stats["reorder_s"] = built->stats.reorder_s;
            stats["quantize_s"] = built->stats.quantize_s;
            stats["ctor_s"] = ctor_s;
            stats["graph_s"] = graph_s;
            stats["graph_cand_s"] = graph_cand_s;
            stats["graph_descent_iters"] = descent_iters;
            stats["total_s"] = built->stats.pca_s + built->stats.project_s + built->stats.coarse_s +
                               built->stats.fine_s + built->stats.reorder_s + built->stats.quantize_s + ctor_s + graph_s;
            return std::make_tuple(std::move(router), stats);
        },
        "rows"_a, "coarse_lists"_a = 1024, "fine_per_coarse"_a = 32, "pca_dims"_a = 256, "coarse_dims"_a = 64,
        "pca_sample"_a = 32768, "coarse_epochs"_a = 2.5, "sample_rows_per_list"_a = 256, "fine_epochs"_a = 2.5,
        "gamma"_a = 0.5f, "beta"_a = 0.0f, "residual"_a = true, "bitplane"_a = true,
        "graph_k"_a = 16, "graph_shortlist"_a = 64, "graph_fine_cells"_a = 128, "graph_rerank"_a = 40,
        "graph_refine"_a = 350, "graph_reverse"_a = true, "graph_reproject"_a = nb::none(), "stream_z"_a = nb::none(),
        "graph_method"_a = "search", "graph_coarse_probe"_a = 8, "graph_pool_cells"_a = 48, "graph_candidates"_a = 32,
        "graph_descent_k"_a = 24, "graph_descent_candidates"_a = 24, "graph_descent_iters"_a = 10,
        "graph_descent_delta"_a = 0.001f,
        "seed"_a = 42, "n_threads"_a = 0,
        "All-C++ streaming PCA-first builder + k-NN graph; returns (HullRouter, stats). graph_method: 'search' = router "
        "self-search per vector (graph_shortlist / graph_fine_cells / graph_rerank / graph_refine), 'cells' = cell-batched "
        "candidates (graph_coarse_probe / graph_pool_cells / graph_candidates, see cell_graph.hpp), 'descent' = cell "
        "candidates as the seed of NN-descent (graph_descent_*, see nn_descent.hpp); all end in exact rerank + reverse edges.");

    nb::class_<PyPartition>(m, "Partition",
                            "Two-level partition trained with TieredQ e-means: coarse lists as TieredQIVFFlatIndex trains them, "
                            "fine cells inside each list (one list per thread); rows laid out coarse-major, fine-minor.")
        .def(nb::init<F2, size_t, size_t, double, uint32_t, double, uint64_t, size_t>(), "rows"_a, "coarse_lists"_a = 1024,
             "fine_per_coarse"_a = 32, "coarse_epochs"_a = 2.5, "sample_rows_per_list"_a = 256, "fine_epochs"_a = 2.5,
             "seed"_a = 42, "n_threads"_a = 0, "n_threads 0 keeps the OpenMP default.")
        .def_prop_ro("order", &PyPartition::order, nb::rv_policy::take_ownership, "Stored position → original row (int64).")
        .def_prop_ro("coarse_offsets", &PyPartition::coarse_offsets, nb::rv_policy::take_ownership)
        .def_prop_ro("fine_offsets", &PyPartition::fine_offsets, nb::rv_policy::take_ownership)
        .def_prop_ro("coarse_centroids", &PyPartition::coarse_centroids, nb::rv_policy::take_ownership)
        .def_prop_ro("fine_centroids", &PyPartition::fine_centroids, nb::rv_policy::take_ownership,
                     "coarse_lists · fine_per_coarse rows; empty slots repeat a sibling (or the coarse) centroid.")
        .def_prop_ro("build_stats", &PyPartition::build_stats, nb::rv_policy::take_ownership, "Wall seconds: coarse_s (training + assignment), fine_s.");
}
