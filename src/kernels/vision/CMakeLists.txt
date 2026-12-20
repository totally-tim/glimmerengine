add_library(glimmerengine_kernels_vision STATIC
  mxfp8_vision.cu
  vision.cu
)
glimmerengine_internal_includes(glimmerengine_kernels_vision)
glimmerengine_cuda_target(glimmerengine_kernels_vision)
target_link_libraries(glimmerengine_kernels_vision PUBLIC
  glimmerengine_core
  glimmerengine_kernels_nvfp4
  CUDA::cudart
)
