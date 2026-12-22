## @file CMakeLists.txt
# @brief Exercise the public package without inheriting any build-tree targets or flags.
# @author Watson
cmake_minimum_required(VERSION 3.25)
project(vctk_consumer LANGUAGES C CXX)
# Exercise the version request used by existing 0.1 consumers.
find_package(vctk 0.1 CONFIG REQUIRED NO_DEFAULT_PATH)
enable_testing()

add_executable(c_client client.c)
target_compile_features(c_client PRIVATE c_std_99)
target_link_libraries(c_client PRIVATE vctk::vctk)
add_test(NAME c_client COMMAND c_client)

add_executable(cxx_client client.cpp)
target_link_libraries(cxx_client PRIVATE vctk::vctk)
add_test(NAME cxx_client COMMAND cxx_client)
