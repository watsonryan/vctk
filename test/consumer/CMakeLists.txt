## @file CMakeLists.txt
# @brief Exercise the public package without inheriting any build-tree targets or flags.
# @author Watson
cmake_minimum_required(VERSION 3.25)
project(vctk_consumer LANGUAGES C CXX)
# Reject callers built for the removed output-parameter interface.
set(install_config "${vctk_DIR}")
foreach(old_version IN ITEMS 0.1 0.2)
  find_package(vctk ${old_version} CONFIG QUIET PATHS "${install_config}" NO_DEFAULT_PATH)
  if(vctk_FOUND)
    message(FATAL_ERROR "Package advertises compatibility with the removed C++ interface")
  endif()
endforeach()
set(vctk_DIR "${install_config}")
find_package(vctk 0.3 CONFIG REQUIRED NO_DEFAULT_PATH)
enable_testing()

add_executable(c_client client.c)
target_compile_features(c_client PRIVATE c_std_99)
target_link_libraries(c_client PRIVATE vctk::vctk)
add_test(NAME c_client COMMAND c_client)

add_executable(cxx_client client.cpp)
target_link_libraries(cxx_client PRIVATE vctk::vctk)
add_test(NAME cxx_client COMMAND cxx_client)
