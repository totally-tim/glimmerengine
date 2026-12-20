add_library(glimmerengine_kernels_dflash STATIC
  dflash.cu
)
glimmerengine_internal_includes(glimmerengine_kernels_dflash)
glimmerengine_cuda_target(glimmerengine_kernels_dflash)
target_link_libraries(glimmerengine_kernels_dflash PUBLIC
  glimmerengine_core
  glimmerengine_kernels_nvfp4
  CUDA::cudart
)
