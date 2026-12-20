// Exact C++20 implementation of Muse Glimmer 1.5 chat_template.jinja.
#pragma once

#include "glimmerengine/types.h"
#include "text/image_processor.h"
#include "text/tokenizer.h"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace glimmerengine::text {

struct ChatEncodeOptions {
    std::optional<ReasoningEffort> reasoning_effort;
    ResponseFormat response_format;
    std::vector<std::string> tool_jsons;
    std::optional<std::string> current_date;
    bool add_generation_prompt = true;
};

struct EncodedImagePlacement {
    ProcessedImage image;
    std::int32_t token_offset = 0;  // index of first <|patch|> token in token_ids
    std::int32_t token_count  = 0;  // num_image_tokens()
};

struct EncodedChat {
    std::vector<TokenId> token_ids;
    std::vector<EncodedImagePlacement> images;
    std::uint32_t image_tokens = 0;
    std::string rendered;
    bool starts_in_reasoning = false;
};

void check_preparation_control(const PreparationControl& control, std::string_view stage);

// Render chat prompt text matching HuggingFace Muse-Glimmer-1.5-30B-NVFP4/chat_template.jinja
// byte-for-byte (with single "<|patch|>" placeholders before multimodal expansion).
[[nodiscard]] std::string render_glimmer_chat_template(
    const std::vector<ChatMessage>& messages, const ChatEncodeOptions& options = {});

// Render, expand images (<|patch|> * num_image_tokens), and tokenize into exact token IDs.
[[nodiscard]] EncodedChat encode_glimmer_chat(const Tokenizer& tokenizer,
                                              const std::vector<ChatMessage>& messages,
                                              const ChatEncodeOptions& options   = {},
                                              const PreparationControl& control  = {});

}  // namespace glimmerengine::text
