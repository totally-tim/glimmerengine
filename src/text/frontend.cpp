// Text frontend facade for Muse Glimmer 1.5.
#include "text/frontend.h"

#include "core/model_dims.h"

#include <chrono>
#include <utility>

namespace glimmerengine::text {

void PreparedText::release_patches() noexcept {
    if (images.empty()) return;
    replay_.clear();
    replay_.reserve(images.size());
    for (auto& pi : images) {
        pi.image.patches_bf16.clear();
        pi.image.patches_bf16.shrink_to_fit();
        replay_.push_back(std::move(pi));
    }
    images.clear();
    images.shrink_to_fit();
}

void PreparedText::release_images() noexcept {
    images.clear();
    images.shrink_to_fit();
    replay_.clear();
    replay_.shrink_to_fit();
}

Frontend Frontend::load(const std::filesystem::path& model_dir, FrontendOptions options) {
    Frontend f;
    f.options_   = options;
    f.tokenizer_ = std::make_shared<Tokenizer>(Tokenizer::load(model_dir));
    const std::array<TokenId, 2> eos = {dims::kTokEot, dims::kTokEos};
    f.vocab_index_ = VocabIndex::build(f.tokenizer_, eos);
    return f;
}

PreparedText Frontend::prepare(PromptInput input, const PreparationControl& control) const {
    const auto t0 = std::chrono::steady_clock::now();

    ChatEncodeOptions opts;
    opts.reasoning_effort = input.options.reasoning_effort;
    opts.response_format  = input.options.response_format;
    opts.tool_jsons       = input.options.tool_jsons;
    opts.current_date     = input.options.current_date;

    EncodedChat encoded = encode_glimmer_chat(*tokenizer_, input.messages, opts, control);

    if (encoded.token_ids.size() > options_.max_context) {
        throw RequestError(RequestErrorKind::ContextLengthExceeded,
                           "prompt length " + std::to_string(encoded.token_ids.size()) +
                               " exceeds max_context " + std::to_string(options_.max_context));
    }

    PreparedText out;
    out.rendered     = std::move(encoded.rendered);
    out.token_ids    = std::move(encoded.token_ids);
    out.image_tokens = encoded.image_tokens;
    out.images.reserve(encoded.images.size());
    for (auto& p : encoded.images) {
        PreparedImage pi;
        pi.image        = std::move(p.image);
        pi.token_offset = p.token_offset;
        pi.token_count  = p.token_count;
        out.images.push_back(std::move(pi));
    }
    if (!input.options.tool_jsons.empty()) {
        out.tool_call_output = ToolCallOutputContract::from_tool_jsons(input.options.tool_jsons);
    }

    const auto t1        = std::chrono::steady_clock::now();
    out.stats.seconds    = std::chrono::duration<double>(t1 - t0).count();
    out.stats.render_seconds = out.stats.seconds;
    return out;
}

PreparedText Frontend::prepare_tokens(std::span<const TokenId> token_ids,
                                      bool allow_prefix_reuse) const {
    if (token_ids.size() > options_.max_context) {
        throw RequestError(RequestErrorKind::ContextLengthExceeded,
                           "prompt token count exceeds max_context");
    }
    PreparedText out;
    out.token_ids.assign(token_ids.begin(), token_ids.end());
    out.allow_prefix_reuse = allow_prefix_reuse;
    return out;
}

std::uint32_t Frontend::count_tokens(PromptInput input, const PreparationControl& control) const {
    return static_cast<std::uint32_t>(prepare(std::move(input), control).token_ids.size());
}

}  // namespace glimmerengine::text
