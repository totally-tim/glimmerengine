// Text frontend facade for Muse Glimmer 1.5 (HF ByteLevel BPE + chat_template.jinja +
// ViT-G/14 image processor + ATEM multi-recipient streaming output + thinking-safe JSON schema).
#pragma once

#include "text/chat_template.h"
#include "text/image_memory.h"
#include "text/image_processor.h"
#include "text/output_session.h"
#include "text/structured_output.h"
#include "text/tokenizer.h"
#include "text/tool_call_parser.h"

#include <glimmerengine/types.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace glimmerengine::text {

struct FrontendOptions {
    std::uint32_t max_context = 1048576;
};

struct PreparedImage {
    ProcessedImage image;
    std::int32_t token_offset = 0;  // start offset of <|patch|> run in token_ids
    std::int32_t token_count  = 0;  // number of <|patch|> tokens
};

struct PreparedText {
    ImageMemory image_memory;
    std::string rendered;
    std::vector<TokenId> token_ids;
    std::vector<PreparedImage> images;
    std::uint32_t image_tokens = 0;
    bool starts_in_reasoning   = false;
    std::shared_ptr<const ToolCallOutputContract> tool_call_output;
    bool allow_prefix_reuse = true;
    PromptPreparationStats stats;

    [[nodiscard]] std::span<const PreparedImage> image_sources() const noexcept {
        return images.empty() ? replay_ : images;
    }
    [[nodiscard]] bool has_vision() const noexcept { return !image_sources().empty(); }
    void release_patches() noexcept;
    void release_images() noexcept;

private:
    std::vector<PreparedImage> replay_;
};

class Frontend {
public:
    static Frontend load(const std::filesystem::path& model_dir, FrontendOptions options = {});

    Frontend()                           = default;
    Frontend(const Frontend&)            = default;
    Frontend& operator=(const Frontend&) = default;
    Frontend(Frontend&&) noexcept        = default;
    Frontend& operator=(Frontend&&) noexcept = default;
    ~Frontend()                          = default;

    [[nodiscard]] PreparedText prepare(PromptInput input,
                                       const PreparationControl& control = {}) const;
    [[nodiscard]] PreparedText prepare_tokens(std::span<const TokenId> token_ids,
                                              bool allow_prefix_reuse = true) const;
    [[nodiscard]] std::uint32_t count_tokens(PromptInput input,
                                             const PreparationControl& control = {}) const;

    [[nodiscard]] const Tokenizer& tokenizer() const noexcept { return *tokenizer_; }
    [[nodiscard]] std::shared_ptr<const Tokenizer> shared_tokenizer() const noexcept {
        return tokenizer_;
    }
    [[nodiscard]] std::shared_ptr<const VocabIndex> vocab_index() const noexcept {
        return vocab_index_;
    }

private:
    std::shared_ptr<const Tokenizer> tokenizer_;
    std::shared_ptr<const VocabIndex> vocab_index_;
    FrontendOptions options_;
};

}  // namespace glimmerengine::text
