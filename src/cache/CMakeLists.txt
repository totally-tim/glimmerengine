add_library(glimmerengine_cache STATIC
  kv_allocator.cpp
  swa_pool_allocator.cpp
  radix_tree.cpp
  scheduler.cpp
)
glimmerengine_internal_includes(glimmerengine_cache)
target_include_directories(glimmerengine_cache PUBLIC
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src)
