add_library(glimmerengine_model STATIC
  config.cpp
  weights.cpp
  state.cpp
  workspace.cpp
  forward.cpp
  dflash_runner.cpp
  vision_encoder.cpp
)
target_include_directories(glimmerengine_model PUBLIC
  ${PROJECT_SOURCE_DIR}/src
  ${PROJECT_SOURCE_DIR}/include
)
target_link_libraries(glimmerengine_model PUBLIC
  glimmerengine_core
  glimmerengine_cache
  glimmerengine_text
  glimmerengine_kernels
  glimmerengine::json
  spdlog::spdlog
  CUDA::cudart
)
