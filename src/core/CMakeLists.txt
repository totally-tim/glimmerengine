add_library(glimmerengine_core STATIC
  arena.cu
  decode_graph.cpp
  device.cu
  dtype.cpp
  host_memory.cpp
  safetensors.cpp
  tensor.cpp
)
glimmerengine_cuda_target(glimmerengine_core)
glimmerengine_internal_includes(glimmerengine_core)
target_include_directories(glimmerengine_core PUBLIC ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(glimmerengine_core PUBLIC CUDA::cudart Threads::Threads glimmerengine::json spdlog::spdlog)
