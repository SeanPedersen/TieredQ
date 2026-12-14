cmake_minimum_required(VERSION 3.18)
project(TieredQCompactMetadata LANGUAGES CXX)

get_filename_component(TIEREDQ_SOURCE_ROOT "../../.." ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
if(TieredQ_DIR)
  # Installed Linux builds may export the optional io_uring target.
  find_package(PkgConfig QUIET)
  if(PkgConfig_FOUND)
    pkg_check_modules(LIBURING QUIET IMPORTED_TARGET liburing)
  endif()
  find_package(TieredQ 0.2 CONFIG REQUIRED)
else()
  add_subdirectory("${TIEREDQ_SOURCE_ROOT}" tieredq)
endif()
find_package(OpenMP REQUIRED)

add_library(compact_metadata SHARED native.cpp)
target_include_directories(compact_metadata PRIVATE "${TIEREDQ_SOURCE_ROOT}/src")
target_link_libraries(compact_metadata PRIVATE TieredQ::TieredQ OpenMP::OpenMP_CXX)
