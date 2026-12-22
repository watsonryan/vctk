## @file Python.cmake
# @brief Build an optional Python extension against a locally installed interpreter and pybind11.
# @author Watson
option(VCTK_BUILD_PYTHON "Build the Python and NumPy interface" OFF)
if(NOT VCTK_BUILD_PYTHON)
  return()
endif()

find_package(Python 3.9 REQUIRED COMPONENTS Interpreter Development.Module NumPy)
# Accept both a CMake installation and a wheel in the selected interpreter.
set(PYBIND11_FINDPYTHON ON)
if(NOT pybind11_DIR)
  execute_process(COMMAND "${Python_EXECUTABLE}" -B -m pybind11 --cmakedir
                  OUTPUT_VARIABLE pybind11_hint OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
endif()
find_package(pybind11 2.11 CONFIG REQUIRED HINTS "${pybind11_hint}")

pybind11_add_module(vctk_python MODULE NO_EXTRAS adapters/python/module.cpp)
vctk_project_options(vctk_python)
target_link_libraries(vctk_python PRIVATE vctk::vctk)
target_compile_definitions(vctk_python PRIVATE VCTK_VERSION="${PROJECT_VERSION}")
set_target_properties(vctk_python PROPERTIES
  OUTPUT_NAME vctk LIBRARY_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/python")
set(vctk_python_dir "${CMAKE_INSTALL_LIBDIR}/python${Python_VERSION_MAJOR}.${Python_VERSION_MINOR}/site-packages")
install(TARGETS vctk_python LIBRARY DESTINATION "${vctk_python_dir}" COMPONENT python)

if(VCTK_BUILD_TESTS)
  add_test(NAME python_sanity COMMAND "${Python_EXECUTABLE}" -B
           "${PROJECT_SOURCE_DIR}/test/test_python.py" "$<TARGET_FILE_DIR:vctk_python>")
  set_tests_properties(python_sanity PROPERTIES LABELS "integration;python" TIMEOUT 60)
endif()
