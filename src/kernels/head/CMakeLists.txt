add_library(glimmerengine_kernels_head STATIC
  sampling.cu
  speculative_round.cu
)
glimmerengine_internal_includes(glimmerengine_kernels_head)
glimmerengine_cuda_target(glimmerengine_kernels_head)
target_link_libraries(glimmerengine_kernels_head PUBLIC
  glimmerengine_core
  CUDA::cudart
)
