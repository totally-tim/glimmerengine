add_executable(glimmerengine-smoke smoke.cpp)
target_link_libraries(glimmerengine-smoke PRIVATE
  glimmerengine_model
  glimmerengine_text
  glimmerengine::json
  spdlog::spdlog
  CUDA::cudart
)

if(NOT GLIMMERENGINE_SMOKE_ONLY)
  add_executable(glimmerengine-serve serve.cpp)
  target_link_libraries(glimmerengine-serve PRIVATE
    glimmerengine_serve
    spdlog::spdlog
  )

  if(GLIMMERENGINE_BUILD_BENCH)
    add_executable(glimmerengine-bench bench.cpp)
    target_link_libraries(glimmerengine-bench PRIVATE
      glimmerengine_engine
      glimmerengine::json
      spdlog::spdlog
      CUDA::cudart
    )
  endif()
endif()
