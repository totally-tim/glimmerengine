if(NOT GLIMMERENGINE_CPU_ONLY)
  find_package(CUDAToolkit REQUIRED)
endif()
find_package(Threads REQUIRED)

# Repository-pinned header dependencies. No configure-time downloads.
add_library(glimmerengine::json INTERFACE IMPORTED GLOBAL)
target_include_directories(glimmerengine::json INTERFACE ${PROJECT_SOURCE_DIR}/third_party)

add_library(glimmerengine::httplib INTERFACE IMPORTED GLOBAL)
target_include_directories(glimmerengine::httplib INTERFACE
  ${PROJECT_SOURCE_DIR}/third_party/cpp-httplib)

add_subdirectory(third_party/spdlog EXCLUDE_FROM_ALL)

function(glimmerengine_internal_includes target)
  target_include_directories(${target} PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/third_party)
endfunction()

function(glimmerengine_cuda_target target)
  set_target_properties(${target} PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RESOLVE_DEVICE_SYMBOLS OFF)
  target_compile_options(${target} PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo --expt-relaxed-constexpr>)
endfunction()

set(GLIMMERENGINE_ORACLE_FLAGS -fno-fast-math -ffp-contract=off)
