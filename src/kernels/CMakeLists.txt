add_subdirectory(nvfp4)
add_subdirectory(attention)
add_subdirectory(dflash)
add_subdirectory(vision)
add_subdirectory(head)

add_library(glimmerengine_kernels INTERFACE)
target_link_libraries(glimmerengine_kernels INTERFACE
  glimmerengine_kernels_nvfp4
  glimmerengine_kernels_attention
  glimmerengine_kernels_dflash
  glimmerengine_kernels_vision
  glimmerengine_kernels_head
)
