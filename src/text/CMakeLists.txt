add_library(glimmerengine_unicode STATIC
  unicode.cpp
  ${PROJECT_SOURCE_DIR}/third_party/utf8proc/utf8proc.c
)
glimmerengine_internal_includes(glimmerengine_unicode)
target_compile_definitions(glimmerengine_unicode PUBLIC UTF8PROC_STATIC)

add_library(glimmerengine_text STATIC
  tokenizer.cpp
  chat_template.cpp
  prompt_layout.cpp
  tool_call_parser.cpp
  structured_output.cpp
  output_session.cpp
  prompt_lookup.cpp
  image_processor.cpp
  frontend.cpp
)
glimmerengine_internal_includes(glimmerengine_text)
target_include_directories(glimmerengine_text PUBLIC
  ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/third_party)
target_link_libraries(glimmerengine_text PUBLIC glimmerengine_unicode glimmerengine::json ${CMAKE_DL_LIBS})
