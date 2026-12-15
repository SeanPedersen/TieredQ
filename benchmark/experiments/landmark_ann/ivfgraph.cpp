#include "tieredq/ivf_graph.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <omp.h>

extern "C" int openblas_get_num_threads();
extern "C" char* openblas_get_config();

using Clock = std::chrono::steady_clock;

template<typename T>
auto load(const char* path) {
    std::ifstream input(path, std::ios::binary);
    std::array<uint32_t, 2> shape;
    input.read(reinterpret_cast<char*>(shape.data()), sizeof(shape));
    if (!input) {
        throw std::runtime_error(path);
    }
    std::vector<T> rows(size_t(shape[0]) * shape[1]);
    input.read(reinterpret_cast<char*>(rows.data()), rows.size() * sizeof(T));
    if (!input) {
        throw std::runtime_error(path);
    }
    return std::pair(std::move(rows), shape);
}

double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

int main(int argc, char** argv) {
    if (argc != 2) throw std::invalid_argument("expected sq8, graphless, or fp16");
    const std::string mode(argv[1]);
    if (mode != "sq8" && mode != "graphless" && mode != "fp16")
        throw std::invalid_argument("unrecognized IVFGraph variant");
    omp_set_dynamic(0);
    omp_set_num_threads(8);
    int workers = 0;
#pragma omp parallel
    {
#pragma omp single
        workers = omp_get_num_threads();
    }
    const int blas_workers = openblas_get_num_threads();
    const char* configured_blas = std::getenv("TIEREDQ_BLAS_THREADS");
    const char* alternate_blas = std::getenv("TIEREDQ_BLAS");
    std::cout << "OpenMP workers=" << workers << " OpenBLAS workers=" << blas_workers
              << " TieredQ BLAS cap=" << (configured_blas ? configured_blas : "unset")
              << " [" << openblas_get_config() << "]" << std::endl;
    if (workers != 8 || blas_workers != 8 || !configured_blas || std::string(configured_blas) != "8" ||
        (alternate_blas && *alternate_blas)) {
        std::cerr << "Run the benchmark with eight OpenMP and linked OpenBLAS threads" << std::endl;
        return 2;
    }
    const auto [vectors, shape] = load<float>("landmark_base.bin");
    const auto [queries, query_shape] = load<float>("landmark_q.bin");
    const auto [gt, gt_shape] = load<uint32_t>("landmark_gt.bin");
    constexpr size_t k = 10;
    constexpr size_t single_queries = 200;
    if (shape[1] != query_shape[1] || query_shape[0] != gt_shape[0] || gt_shape[1] != k) {
        return 2;
    }
    std::vector<uint32_t> ids(query_shape[0] * k);
    std::vector<float> scores(ids.size());
    const uint32_t degree = mode == "graphless" ? 0U : 24U;
    const auto efforts = mode == "fp16" ? std::vector<double>{1.0}
                                         : std::vector<double>{0.8, 0.85, 0.9, 1.0, 1.7, 2.0};
    tq::IVFGraphConfig config;
    config.dimensions = shape[1];
    config.graph_k = degree;
    if (mode == "fp16") config.final_stage = tq::IVFGraphFinal::fp16;
    omp_set_num_threads(8);
    const auto start = Clock::now();
    auto index = tq::IVFGraphIndex::build(config, vectors.data(), shape[0]);
    const auto build_time = seconds(start);
    std::cout << "degree=" << degree << " Build=" << build_time << "s size="
              << index.storage_bytes() << " B (" << index.storage_bytes() / (1024.0 * 1024)
              << " MiB, " << index.storage_bytes() / double(shape[0]) << " B/vec)" << std::endl;
    const auto stats = index.build_stats();
    std::cout << "pca=" << stats.pca_s << " project=" << stats.project_s << " coarse=" << stats.coarse_s
              << " fine=" << stats.fine_s << " encode=" << stats.encode_s << " graph=" << stats.graph_s << std::endl;
    for (double effort : efforts) {
        const auto params = index.search_params(effort);
        omp_set_num_threads(8);
        index.search(queries.data(), 64, k, params, scores.data(), ids.data());
        double fastest = 1e9;
        for (int repeat = 0; repeat < 3; ++repeat) {
            const auto started = Clock::now();
            index.search(queries.data(), query_shape[0], k, params, scores.data(), ids.data());
            fastest = std::min(fastest, seconds(started));
        }
        size_t hits = 0;
        for (size_t q = 0; q < query_shape[0]; ++q) {
            const auto begin = ids.begin() + q * k;
            const auto end = begin + k;
            for (size_t n = 0; n < k; ++n) {
                hits += std::find(begin, end, gt[q * k + n]) != end;
            }
        }
        omp_set_num_threads(1);
        const auto search_started = Clock::now();
        for (size_t q = 0; q < single_queries; ++q) {
            index.search(queries.data() + q * shape[1], 1, k, params, scores.data(), ids.data());
        }
        std::cout << "degree=" << degree << " effort=" << effort << " R@10="
                  << std::fixed << std::setprecision(4) << hits / double(gt.size())
                  << " QPS=" << std::setprecision(1) << query_shape[0] / fastest
                  << " latency=" << std::setprecision(4) << seconds(search_started) * 1000 / single_queries
                  << "ms" << std::endl;
    }
}
