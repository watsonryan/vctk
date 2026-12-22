## @file Dependencies.cmake
# @brief Resolve Eigen for the library and load tool headers only for enabled executables.
# @author Watson
set(VCTK_DEPENDENCIES SYSTEM CACHE STRING "Use installed packages (SYSTEM) or pinned Git checkouts (FETCH)")
set_property(CACHE VCTK_DEPENDENCIES PROPERTY STRINGS SYSTEM FETCH)
set(VCTK_DEPENDENCY_DIR "" CACHE PATH "Offline tree containing eigen3-src and any requested tool sources")

if(NOT VCTK_DEPENDENCIES MATCHES "^(SYSTEM|FETCH)$")
  message(FATAL_ERROR "VCTK_DEPENDENCIES must be SYSTEM or FETCH")
endif()

## @brief Use only the public headers of a dependency, without its tests or install rules.
function(vctk_headers name target header repository revision)
  if(VCTK_DEPENDENCY_DIR)
    set(source "${VCTK_DEPENDENCY_DIR}/${name}-src")
  else()
    include(FetchContent)
    FetchContent_Declare(${name} GIT_REPOSITORY "${repository}" GIT_TAG "${revision}"
      GIT_SUBMODULES "" SOURCE_SUBDIR "vctk-header-only")
    FetchContent_MakeAvailable(${name})
    set(source "${${name}_SOURCE_DIR}")
  endif()
  if(name STREQUAL "eigen3")
    set(vctk_eigen_source "${source}" PARENT_SCOPE)
    set(headers "${source}")
  else()
    set(headers "${source}/include")
  endif()
  if(NOT EXISTS "${headers}/${header}")
    message(FATAL_ERROR "Missing ${name} header ${headers}/${header}")
  endif()
  add_library(${target} INTERFACE IMPORTED)
  target_include_directories(${target} INTERFACE "${headers}")
endfunction()

if(VCTK_DEPENDENCY_DIR OR VCTK_DEPENDENCIES STREQUAL "FETCH")
  # Eigen 3.4.0, fmt 11.2.0, spdlog 1.15.3 and CLI11 2.4.2.
  vctk_headers(eigen3 Eigen3::Eigen Eigen/Core
    https://gitlab.com/libeigen/eigen.git 3147391d946bb4b6c68edd901f2add6ac1f31f8c)
  set(vctk_eigen_version 3.4)
  if(VCTK_BUILD_EXAMPLES OR VCTK_BUILD_BENCHMARKS)
    vctk_headers(fmt fmt::fmt-header-only fmt/format.h
      https://github.com/fmtlib/fmt.git 40626af88bd7df9a5fb80be7b25ac85b122d6c21)
    target_compile_definitions(fmt::fmt-header-only INTERFACE FMT_HEADER_ONLY)
    vctk_headers(spdlog spdlog::spdlog_header_only spdlog/spdlog.h
      https://github.com/gabime/spdlog.git 6fa36017cfd5731d617e1a934f0e5ea9c4445b13)
    target_compile_definitions(spdlog::spdlog_header_only INTERFACE SPDLOG_FMT_EXTERNAL)
    target_link_libraries(spdlog::spdlog_header_only INTERFACE fmt::fmt-header-only)
  endif()
  if(VCTK_BUILD_BENCHMARKS)
    vctk_headers(cli11 CLI11::CLI11 CLI/CLI.hpp
      https://github.com/CLIUtils/CLI11.git 6c7b07a878ad834957b98d0f9ce1dbe0cb204fc9)
  endif()
else()
  find_package(Eigen3 CONFIG REQUIRED)
  if(Eigen3_VERSION VERSION_LESS 3.4)
    message(FATAL_ERROR "VCTK requires Eigen 3.4 or newer")
  endif()
  set(vctk_eigen_version "${Eigen3_VERSION}")
  if(VCTK_BUILD_EXAMPLES OR VCTK_BUILD_BENCHMARKS)
    find_package(fmt CONFIG REQUIRED)
    find_package(spdlog CONFIG REQUIRED)
  endif()
  if(VCTK_BUILD_BENCHMARKS)
    find_package(CLI11 CONFIG REQUIRED)
  endif()
endif()
