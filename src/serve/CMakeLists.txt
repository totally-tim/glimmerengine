add_library(glimmerengine_serve STATIC
  server.cpp
)
target_include_directories(glimmerengine_serve PUBLIC
  ${PROJECT_SOURCE_DIR}/src
  ${PROJECT_SOURCE_DIR}/include
)
target_link_libraries(glimmerengine_serve PUBLIC
  glimmerengine_engine
  glimmerengine::httplib
  glimmerengine::json
  spdlog::spdlog
  Threads::Threads
)
