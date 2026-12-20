add_library(glimmerengine_engine STATIC
  engine.cpp
)
target_include_directories(glimmerengine_engine PUBLIC
  ${PROJECT_SOURCE_DIR}/src
  ${PROJECT_SOURCE_DIR}/include
)
target_link_libraries(glimmerengine_engine PUBLIC
  glimmerengine_core
  glimmerengine_cache
  glimmerengine_text
  glimmerengine_kernels
  glimmerengine_model
  spdlog::spdlog
  CUDA::cudart
)
