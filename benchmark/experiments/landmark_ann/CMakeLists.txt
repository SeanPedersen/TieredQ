cmake_minimum_required(VERSION 3.18)
project(LandmarkPiPNN LANGUAGES CXX)

find_package(absl CONFIG REQUIRED)
find_package(hwy CONFIG REQUIRED)
find_package(Threads REQUIRED)

set(PIPNN_SOURCE_DIR "" CACHE PATH "Patched PiPNN checkout")
set(PARLAY_INCLUDE_DIR "${PIPNN_SOURCE_DIR}/parlaylib/include" CACHE PATH "ParlayLib headers")
set(EIGEN_INCLUDE_DIR "" CACHE PATH "Eigen headers")
if(NOT EXISTS "${PIPNN_SOURCE_DIR}/algorithms/bench/neighborsTime.C" OR
   NOT EXISTS "${PARLAY_INCLUDE_DIR}/parlay/parallel.h" OR
   NOT EXISTS "${EIGEN_INCLUDE_DIR}/Eigen/Core")
  message(FATAL_ERROR "Set PIPNN_SOURCE_DIR, PARLAY_INCLUDE_DIR and EIGEN_INCLUDE_DIR")
endif()

add_executable(pipnn "${PIPNN_SOURCE_DIR}/algorithms/bench/neighborsTime.C")
target_compile_features(pipnn PRIVATE cxx_std_17)
target_compile_definitions(pipnn PRIVATE USE_DATATYPE_FLOAT_T USE_DISTANCE_EUCLIDEAN)
target_compile_options(pipnn PRIVATE -march=native -ffast-math)
target_include_directories(pipnn PRIVATE "${PIPNN_SOURCE_DIR}/algorithms"
  "${PIPNN_SOURCE_DIR}/external/Parallel-KMeans/seeding" "${PARLAY_INCLUDE_DIR}" "${EIGEN_INCLUDE_DIR}")
target_precompile_headers(pipnn PRIVATE "${PIPNN_SOURCE_DIR}/algorithms/PipNN/neighbors.h")
target_link_libraries(pipnn PRIVATE Threads::Threads absl::synchronization absl::flat_hash_set absl::span
  hwy::hwy hwy::hwy_contrib)
