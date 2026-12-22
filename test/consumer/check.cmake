## @file check.cmake
# @brief Install, relocate, and exercise the archive from a separate C and C++ build.
# @author Watson
cmake_minimum_required(VERSION 3.25)
set(root "${build}/consumer")
set(options "")
if(config)
  set(options --config "${config}")
endif()
# A fresh prefix prevents stale package files masking a missing install rule.
file(MAKE_DIRECTORY "${root}")
string(RANDOM LENGTH 12 run)
set(stage "${root}/install-${run}")
execute_process(COMMAND "${CMAKE_COMMAND}" --install "${build}" --prefix "${stage}" ${options}
                COMMAND_ERROR_IS_FATAL ANY)
set(prefix "${root}/relocated-${run}")
file(RENAME "${stage}" "${prefix}")
set(hints "")
if(eigen_source)
  list(APPEND hints "-DEigen3_SOURCE_DIR=${eigen_source}")
elseif(eigen_dir)
  list(APPEND hints "-DEigen3_DIR=${eigen_dir}")
endif()
if(openmp_root)
  list(APPEND hints "-DOpenMP_ROOT=${openmp_root}")
endif()
if(toolchain)
  list(APPEND hints "-DCMAKE_TOOLCHAIN_FILE=${toolchain}")
endif()
execute_process(COMMAND "${CMAKE_COMMAND}" --fresh -G "${generator}"
  -S "${CMAKE_CURRENT_LIST_DIR}" -B "${root}/build"
  "-DCMAKE_CXX_COMPILER=${compiler}" "-DCMAKE_BUILD_TYPE=${config}"
  "-Dvctk_DIR=${prefix}/${libdir}/cmake/vctk" ${hints} COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${CMAKE_COMMAND}" --build "${root}/build" ${options}
                COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${CMAKE_CTEST_COMMAND}" --test-dir "${root}/build" --output-on-failure
                --no-tests=error -C "${config}" COMMAND_ERROR_IS_FATAL ANY)
if(python_dir)
  execute_process(COMMAND "${python}" -B "${CMAKE_CURRENT_LIST_DIR}/../test_python.py"
                  "${prefix}/${python_dir}" COMMAND_ERROR_IS_FATAL ANY)
endif()
file(REMOVE_RECURSE "${prefix}")
