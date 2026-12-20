// Byte-level BPE tokenizer for Muse Glimmer 1.5 (HF tokenizer.json + o200k-style pre-tokenizer).
// Adapted from qwengine-dual-sparks and chonkengine-dual-sparks. See NOTICE.
#pragma once

#include <glimmerengine/types.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace glimmerengine::text {

struct DecodedToken {
    std::string bytes;
    bool special = false;
};

struct DecodedTokenView {
    std::string_view bytes;
    bool special = false;
};

struct AddedToken {
    int id = -1;
    std::string content;
    bool single_word = false;
    bool lstrip      = false;
    bool rstrip      = false;
    bool normalized  = false;
    bool special     = false;
};

struct EncodeOptions {
    bool parse_added_tokens = true;
    std::size_t max_tokens  = 0;
};

class Tokenizer {
public:
    // Load tokenizer.json (and optional tokenizer_config.json) from a model directory or file path.
    [[nodiscard]] static Tokenizer load(const std::filesystem::path& model_dir_or_file);
    [[nodiscard]] static Tokenizer from_json_strings(std::string_view tokenizer_json,
                                                     std::string_view tokenizer_config_json = {});

    Tokenizer(const Tokenizer&)            = default;
    Tokenizer& operator=(const Tokenizer&) = default;
    Tokenizer(Tokenizer&&) noexcept        = default;
    Tokenizer& operator=(Tokenizer&&) noexcept = default;
    ~Tokenizer()                           = default;

    // Encode text into token IDs. When parse_special=true, registered special tokens (e.g.
    // "<|start|>", "<|message|>", "<|eot|>") are matched greedily before BPE splitting.
    // Does NOT automatically prepend BOS; chat_template emits <|begin_of_text|> explicitly.
    [[nodiscard]] std::vector<TokenId> encode(std::string_view text,
                                              bool parse_special = true) const;
    [[nodiscard]] std::vector<TokenId> encode(std::string_view text,
                                              const EncodeOptions& options) const {
        auto ids = encode(text, options.parse_added_tokens);
        if (options.max_tokens > 0 && ids.size() > options.max_tokens) {
            ids.resize(options.max_tokens);
        }
        return ids;
    }

    // Decode token IDs back to raw UTF-8 bytes.
    [[nodiscard]] std::string decode(std::span<const TokenId> ids,
                                     bool skip_special_tokens = false) const;

    [[nodiscard]] std::string decode_token(TokenId id, bool skip_special_tokens = false) const;

    [[nodiscard]] const DecodedToken& token_info(TokenId id) const;
    [[nodiscard]] bool is_valid_token(TokenId id) const noexcept {
        return id >= 0 && static_cast<std::size_t>(id) < id_to_decoded_.size() &&
               !id_to_token_[static_cast<std::size_t>(id)].empty();
    }
    [[nodiscard]] DecodedTokenView decoded_token(TokenId id) const noexcept {
        if (id < 0 || static_cast<std::size_t>(id) >= id_to_decoded_.size()) {
            return DecodedTokenView{};
        }
        const auto& t = id_to_decoded_[static_cast<std::size_t>(id)];
        return DecodedTokenView{t.bytes, t.special};
    }
    [[nodiscard]] bool is_special_token(TokenId id) const noexcept;
    [[nodiscard]] std::int32_t token_to_id(std::string_view token) const noexcept;
    [[nodiscard]] std::size_t vocab_size() const noexcept { return id_to_decoded_.size(); }
    [[nodiscard]] std::span<const DecodedToken> decoded_tokens() const noexcept {
        return id_to_decoded_;
    }

    // Incremental UTF-8 safe streaming decoder.
    struct StreamDecoder {
        std::string pending;
        std::string push(const Tokenizer& tok, TokenId id, bool skip_special_tokens = false);
        std::string flush();
    };

private:
    Tokenizer() = default;

    void encode_plain(std::string_view segment, std::vector<TokenId>& out) const;
    void encode_piece_bpe(std::string_view raw_piece, std::vector<TokenId>& out) const;

    // ByteLevel mapping: byte 0..255 <-> GPT-2 unicode codepoint string.
    std::vector<std::string> id_to_token_;
    std::vector<DecodedToken> id_to_decoded_;
    std::unordered_map<std::string, int> token_to_id_;
    std::unordered_map<std::uint64_t, std::uint32_t> merge_ranks_;
    std::unordered_map<std::string, int> special_to_id_;
    // Length-sorted special token list (longest first) + first-char quick filter.
    std::vector<std::pair<std::string, int>> special_tokens_;
    std::array<bool, 256> special_first_byte_{};
    bool ignore_merges_ = true;
    bool normalize_nfc_ = false;
};

}  // namespace glimmerengine::text
