cmake_minimum_required(VERSION 3.28)

option(GLIMMERENGINE_CPU_ONLY "Build CPU-only libraries and tests without CUDA" OFF)
option(GLIMMERENGINE_SMOKE_ONLY "Build core + cache + kernels + text + model + smoke/kernel tests only" OFF)
option(GLIMMERENGINE_BUILD_TESTS "Build glimmerengine tests" OFF)
option(GLIMMERENGINE_BUILD_BENCH "Build glimmerengine-bench" ON)

if(NOT GLIMMERENGINE_CPU_ONLY)
  # glimmerengine targets NVIDIA Blackwell sm_120a (RTX 5090 / RTX PRO 6000) and sm_121a (DGX Spark).
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(_glimmer_default_arch 120a)
    find_program(_glimmer_nvidia_smi nvidia-smi)
    if(_glimmer_nvidia_smi)
      execute_process(
        COMMAND "${_glimmer_nvidia_smi}" --query-gpu=compute_cap --format=csv,noheader
        OUTPUT_VARIABLE _glimmer_gpu_cap
        RESULT_VARIABLE _glimmer_smi_rc
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
      )
      if(_glimmer_smi_rc EQUAL 0)
        string(REGEX REPLACE "\n.*" "" _glimmer_gpu_cap "${_glimmer_gpu_cap}")
        string(STRIP "${_glimmer_gpu_cap}" _glimmer_gpu_cap)
        if(_glimmer_gpu_cap STREQUAL "12.1")
          set(_glimmer_default_arch 121a)
        elseif(_glimmer_gpu_cap STREQUAL "12.0")
          set(_glimmer_default_arch 120a)
        endif()
      endif()
    endif()
    set(CMAKE_CUDA_ARCHITECTURES "${_glimmer_default_arch}" CACHE STRING "CUDA architectures to build")
  endif()
  foreach(_arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
    if(NOT _arch STREQUAL "120a" AND NOT _arch STREQUAL "121a")
      message(FATAL_ERROR
        "glimmerengine supports only CMAKE_CUDA_ARCHITECTURES in {120a, 121a}; got "
        "'${CMAKE_CUDA_ARCHITECTURES}'")
    endif()
  endforeach()
  project(glimmerengine LANGUAGES C CXX CUDA)
else()
  project(glimmerengine LANGUAGES C CXX)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT GLIMMERENGINE_CPU_ONLY)
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
endif()
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(CMAKE_GENERATOR MATCHES "Ninja")
  set_property(GLOBAL PROPERTY JOB_POOLS glimmerengine_link=1)
  set(CMAKE_JOB_POOL_LINK glimmerengine_link)
endif()

include(cmake/Dependencies.cmake)

add_subdirectory(src)
if(NOT GLIMMERENGINE_CPU_ONLY)
  add_subdirectory(apps)
endif()
if(GLIMMERENGINE_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
