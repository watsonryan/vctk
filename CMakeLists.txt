## @file CMakeLists.txt
# @brief Build the C++23 numerical library, its optional tools and the installed package.
# @author Watson
cmake_minimum_required(VERSION 3.25)
project(vctk VERSION 0.3.1 DESCRIPTION "Variational Bayesian clustering" LANGUAGES CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(CheckCXXSourceCompiles)

option(VCTK_BUILD_TESTS "Build unit, regression and installed-package tests" ${PROJECT_IS_TOP_LEVEL})
option(VCTK_BUILD_EXAMPLES "Build research, VDP and merge examples" OFF)
option(VCTK_BUILD_BENCHMARKS "Build the VDP and diagonal Gaussian benchmarks" OFF)
option(VCTK_BUILD_DOCS "Provide the vctk_docs target" OFF)
option(VCTK_USE_OPENMP "Use OpenMP for parallel kernels, requiring its C++ runtime" OFF)
option(VCTK_WARNINGS_AS_ERRORS "Treat warnings in VCTK targets as errors" OFF)
option(VCTK_ENABLE_SANITIZERS "Instrument VCTK and its consumers with ASan and UBSan" OFF)

# Scope the language standard to the probe and VCTK's targets. Some compilers
# accept -std=c++23 with a standard library that still lacks std::expected.
block()
  set(CMAKE_CXX_STANDARD 23)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
  check_cxx_source_compiles([=[
    #include <expected>
    int main() {
      constexpr std::expected<int, int> result{1};
      static_assert(result.value() == 1);
    }
  ]=] VCTK_HAS_EXPECTED)
  if(NOT VCTK_HAS_EXPECTED)
    message(FATAL_ERROR "VCTK requires a C++23 compiler and standard library with std::expected")
  endif()
endblock()

include(cmake/Dependencies.cmake)

## @brief Apply consistent floating-point and diagnostic settings to local targets.
function(vctk_project_options target)
  set_target_properties(${target} PROPERTIES
    CXX_EXTENSIONS OFF CXX_STANDARD_REQUIRED ON CXX_SCAN_FOR_MODULES OFF
    COMPILE_WARNING_AS_ERROR "${VCTK_WARNINGS_AS_ERRORS}")
  if(MSVC)
    target_compile_options(${target} PRIVATE /W4 /fp:strict)
  elseif(CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -fno-fast-math -ffp-contract=off)
  endif()
endfunction()

add_library(vctk STATIC
  src/cluster.cpp src/comutils.cpp src/distributions.cpp src/fit.cpp src/historical.cpp
  src/merge.cpp src/model.cpp src/online.cpp src/probutils.cpp src/vctk_c.cpp)
# Match the archived Apple Clang expression-level contraction only in the
# private replay kernels. All other sources retain the strict FP settings.
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  set_source_files_properties(src/historical.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=on")
endif()
add_library(vctk::vctk ALIAS vctk)
vctk_project_options(vctk)
set_target_properties(vctk PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_features(vctk PUBLIC cxx_std_23)
target_include_directories(vctk PUBLIC
  "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
  "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
target_link_libraries(vctk PUBLIC Eigen3::Eigen)

if(VCTK_USE_OPENMP)
  # Homebrew installs libomp outside the default AppleClang search paths.
  if(APPLE AND NOT OpenMP_ROOT AND NOT DEFINED ENV{OpenMP_ROOT})
    foreach(prefix IN ITEMS /opt/homebrew/opt/libomp /usr/local/opt/libomp)
      if(EXISTS "${prefix}/include/omp.h")
        set(OpenMP_ROOT "${prefix}")
        break()
      endif()
    endforeach()
  endif()
  find_package(OpenMP REQUIRED COMPONENTS CXX)
  target_link_libraries(vctk PRIVATE OpenMP::OpenMP_CXX)
  # VCTK owns the parallel loops. Avoid nested parallel Eigen products.
  target_compile_definitions(vctk PUBLIC VCTK_HAS_OPENMP=1 PRIVATE EIGEN_DONT_PARALLELIZE)
endif()
message(STATUS "VCTK OpenMP kernels: ${VCTK_USE_OPENMP}")

if(VCTK_ENABLE_SANITIZERS)
  if(NOT CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
    message(FATAL_ERROR "VCTK_ENABLE_SANITIZERS requires GCC or Clang")
  endif()
  # Match template instrumentation across the archive boundary and link runtimes.
  target_compile_options(vctk PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer
                                     -fno-sanitize-recover=undefined)
  target_link_options(vctk PUBLIC -fsanitize=address,undefined)
endif()

if(VCTK_BUILD_TESTS)
  enable_testing()
  find_package(Threads REQUIRED)

  ## @brief Register one focused suite, keeping its assertions active in Release.
  function(vctk_test name source)
    set(target vctk_${name}_test)
    add_executable(${target} test/test_${source}.cpp)
    vctk_project_options(${target})
    target_link_libraries(${target} PRIVATE vctk::vctk Threads::Threads)
    if(MSVC)
      target_compile_options(${target} PRIVATE /UNDEBUG)
    else()
      target_compile_options(${target} PRIVATE -UNDEBUG)
    endif()
    add_test(NAME ${name}_sanity COMMAND ${target})
    set_tests_properties(${name}_sanity PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=2" TIMEOUT 60)
  endfunction()

  foreach(suite IN ITEMS comutils probutils distributions merge regression model fit historical online uncertainty)
    vctk_test(${suite} ${suite})
  endforeach()
  vctk_test(algorithms vctk)
  vctk_test(c_api vctk_c)
  set_tests_properties(regression_sanity PROPERTIES TIMEOUT 15)
endif()

if(VCTK_BUILD_EXAMPLES)
  add_executable(vctk_research_example examples/research_example.cpp)
  vctk_project_options(vctk_research_example)
  target_link_libraries(vctk_research_example PRIVATE vctk::vctk)
  if(VCTK_BUILD_TESTS)
    add_test(NAME research_example COMMAND vctk_research_example)
    set_tests_properties(research_example PROPERTIES TIMEOUT 15)
  endif()
  foreach(example IN ITEMS vdp merge_proof)
    add_executable(vctk_${example}_example examples/${example}_example.cpp)
    vctk_project_options(vctk_${example}_example)
    target_link_libraries(vctk_${example}_example PRIVATE vctk::vctk spdlog::spdlog_header_only fmt::fmt-header-only)
  endforeach()
endif()

if(VCTK_BUILD_BENCHMARKS)
  add_executable(vctk_bench_dgmm bench/dgmm_benchmark.cpp)
  vctk_project_options(vctk_bench_dgmm)
  target_link_libraries(vctk_bench_dgmm PRIVATE vctk::vctk)

  add_executable(vctk_bench_vdp bench/vdp_benchmark.cpp)
  vctk_project_options(vctk_bench_vdp)
  target_link_libraries(vctk_bench_vdp PRIVATE vctk::vctk spdlog::spdlog_header_only fmt::fmt-header-only CLI11::CLI11)
endif()

if(VCTK_BUILD_DOCS)
  find_package(Doxygen REQUIRED)
  file(GENERATE OUTPUT "${PROJECT_BINARY_DIR}/vctk.doxy" CONTENT
"@INCLUDE = \"${PROJECT_SOURCE_DIR}/Doxyfile\"
OUTPUT_DIRECTORY = \"${PROJECT_BINARY_DIR}/doxygen\"
PROJECT_NUMBER = ${PROJECT_VERSION}
")
  add_custom_target(vctk_docs
    COMMAND Doxygen::doxygen "${PROJECT_BINARY_DIR}/vctk.doxy"
    COMMAND "${CMAKE_COMMAND}" -E copy_directory "${PROJECT_SOURCE_DIR}/docs/measurements"
            "${PROJECT_BINARY_DIR}/doxygen/html/measurements"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${PROJECT_BINARY_DIR}/doxygen/html/examples"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${PROJECT_SOURCE_DIR}/examples/research_example.cpp"
            "${PROJECT_BINARY_DIR}/doxygen/html/examples/"
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}" VERBATIM)
endif()

include(cmake/Python.cmake)

if(VCTK_BUILD_TESTS)
  add_test(NAME installed_consumer COMMAND "${CMAKE_COMMAND}"
    "-Dbuild=${PROJECT_BINARY_DIR}" "-Dconfig=$<CONFIG>" "-Dgenerator=${CMAKE_GENERATOR}"
    "-Dcompiler=${CMAKE_CXX_COMPILER}" "-Dtoolchain=${CMAKE_TOOLCHAIN_FILE}"
    "-Deigen_dir=${Eigen3_DIR}" "-Deigen_source=${vctk_eigen_source}"
    "-Dopenmp_root=${OpenMP_ROOT}" "-Dlibdir=${CMAKE_INSTALL_LIBDIR}"
    "-Dpython=${Python_EXECUTABLE}" "-Dpython_dir=${vctk_python_dir}"
    -P "${PROJECT_SOURCE_DIR}/test/consumer/check.cmake")
  set_tests_properties(installed_consumer PROPERTIES LABELS "integration;package" TIMEOUT 180)
endif()

set(vctk_config_dir "${CMAKE_INSTALL_LIBDIR}/cmake/vctk")
install(TARGETS vctk EXPORT vctkTargets ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
install(DIRECTORY include/ DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
        FILES_MATCHING PATTERN "*.hpp" PATTERN "*.h")
install(FILES LICENSE DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/vctk")
install(EXPORT vctkTargets NAMESPACE vctk:: DESTINATION "${vctk_config_dir}")
configure_package_config_file(cmake/vctkConfig.cmake.in
  "${PROJECT_BINARY_DIR}/vctkConfig.cmake" INSTALL_DESTINATION "${vctk_config_dir}")
write_basic_package_version_file("${PROJECT_BINARY_DIR}/vctkConfigVersion.cmake"
  VERSION ${PROJECT_VERSION} COMPATIBILITY SameMinorVersion)
install(FILES "${PROJECT_BINARY_DIR}/vctkConfig.cmake" "${PROJECT_BINARY_DIR}/vctkConfigVersion.cmake"
        DESTINATION "${vctk_config_dir}")
