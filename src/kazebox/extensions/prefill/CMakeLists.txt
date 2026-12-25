cmake_minimum_required(VERSION 3.27)
project(kazebox_prefill LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Python 3.12 COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT COMMAND_ERROR_IS_FATAL ANY)
find_package(nanobind CONFIG REQUIRED)
execute_process(COMMAND "${Python_EXECUTABLE}" -m mlx --cmake-dir
  OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE MLX_ROOT COMMAND_ERROR_IS_FATAL ANY)
find_package(MLX CONFIG REQUIRED)

# The left-hand cooperative tensor in PV needs the Metal 26.2 operand layout.
# This matches the minimum macOS version of the pinned libmlx.
mlx_build_metallib(
  TARGET kazebox_prefill_metallib
  TITLE kazebox_prefill
  SOURCES ${CMAKE_CURRENT_LIST_DIR}/w4.metal ${CMAKE_CURRENT_LIST_DIR}/paged.metal
          ${CMAKE_CURRENT_LIST_DIR}/batch.metal
  INCLUDE_DIRS ${MLX_INCLUDE_DIRS}
  DEPLOYMENT_TARGET 26.2
  OUTPUT_DIRECTORY ${CMAKE_LIBRARY_OUTPUT_DIRECTORY})

nanobind_add_module(_prefill NB_STATIC NB_DOMAIN mlx prefill.cpp batch.cpp rows.cpp)
target_link_libraries(_prefill PRIVATE mlx)
add_dependencies(_prefill kazebox_prefill_metallib)
