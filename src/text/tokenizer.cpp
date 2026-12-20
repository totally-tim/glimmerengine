// Byte-level BPE tokenizer for Muse Glimmer 1.5 (HF tokenizer.json + o200k-style pre-tokenizer).
// Adapted from qwengine-dual-sparks and chonkengine-dual-sparks. See NOTICE.
#include "text/tokenizer.h"

#include "text/unicode.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace glimmerengine::text {
namespace {

using Json    = nlohmann::json;
namespace uni = glimmerengine::text::unicode_internal;

// GPT-2 ByteLevel byte -> Unicode codepoint table (exact HuggingFace ByteLevel mapping).
struct ByteLevelTables {
    std::array<std::string, 256> byte_to_utf8;
    std::unordered_map<std::int32_t, std::uint8_t> cp_to_byte;

    ByteLevelTables() {
        std::array<bool, 256> direct{};
        for (int b = 33; b <= 126; ++b) direct[static_cast<std::size_t>(b)] = true;
        for (int b = 161; b <= 172; ++b) direct[static_cast<std::size_t>(b)] = true;
        for (int b = 174; b <= 255; ++b) direct[static_cast<std::size_t>(b)] = true;

        int next_cp = 256;
        for (int b = 0; b < 256; ++b) {
            const std::int32_t cp = direct[static_cast<std::size_t>(b)] ? b : next_cp++;
            byte_to_utf8[static_cast<std::size_t>(b)] = uni::codepoint_to_utf8(cp);
            cp_to_byte.emplace(cp, static_cast<std::uint8_t>(b));
        }
    }
};

const ByteLevelTables& byte_level_tables() {
    static const ByteLevelTables kTables;
    return kTables;
}

std::string encode_byte_level(std::string_view raw) {
    const auto& tbl = byte_level_tables();
    std::string out;
    out.reserve(raw.size() * 2);
    for (unsigned char b : raw) {
        out.append(tbl.byte_to_utf8[b]);
    }
    return out;
}

std::string decode_byte_level(std::string_view bpe_token) {
    const auto& tbl = byte_level_tables();
    std::string out;
    out.reserve(bpe_token.size());
    for (std::size_t off = 0; off < bpe_token.size();) {
        const uni::CodepointSpan sp = uni::utf8_codepoint_at(bpe_token, off, "byte_level");
        const auto it               = tbl.cp_to_byte.find(sp.value);
        if (it != tbl.cp_to_byte.end()) {
            out.push_back(static_cast<char>(it->second));
        } else {
            out.append(bpe_token.substr(sp.offset, sp.length));
        }
        off += sp.length;
    }
    return out;
}

inline std::uint64_t pack_pair(std::int32_t a, std::int32_t b) noexcept {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(a)) << 32) |
           static_cast<std::uint64_t>(static_cast<std::uint32_t>(b));
}

std::string read_file_bytes(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("failed to open tokenizer file: " + path.string());
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

struct PieceSpan {
    std::size_t begin = 0;
    std::size_t end   = 0;
};

// Exact hand-coded Unicode scanner for Muse Glimmer 1.5 pre-tokenizer regex:
//   1. [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
//   2. [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
//   3. \p{N}{1,3}
//   4.  ?[^\s\p{L}\p{N}]+[\r\n/]*
//   5. \s*[\r\n]+
//   6. \s+(?!\S)
//   7. \s+
std::vector<PieceSpan> split_muse_glimmer(std::string_view text) {
    std::vector<PieceSpan> pieces;
    if (text.empty()) return pieces;

    struct CpInfo {
        std::int32_t cp   = 0;
        std::size_t off   = 0;
        std::size_t len   = 0;
        std::uint8_t flag = 0;
    };

    std::vector<CpInfo> cps;
    cps.reserve(text.size());
    for (std::size_t off = 0; off < text.size();) {
        const auto lead = static_cast<unsigned char>(text[off]);
        if (lead < 0x80u) {
            cps.push_back(CpInfo{static_cast<std::int32_t>(lead), off, 1u,
                                 uni::tekken_flags(static_cast<std::int32_t>(lead))});
            ++off;
            continue;
        }
        try {
            const uni::CodepointSpan sp = uni::utf8_codepoint_at(text, off, "glimmer_tok");
            cps.push_back(CpInfo{sp.value, sp.offset, sp.length, uni::tekken_flags(sp.value)});
            off += sp.length;
        } catch (...) {
            cps.push_back(CpInfo{-1, off, 1u, uni::kTkNone});
            ++off;
        }
    }

    const std::size_t n = cps.size();
    const auto is_prefix = [&](std::size_t idx) noexcept -> bool {
        const auto& c = cps[idx];
        return c.cp != '\r' && c.cp != '\n' && ((c.flag & (uni::kTkLetter | uni::kTkNumber)) == 0);
    };
    const auto is_u = [&](std::size_t idx) noexcept -> bool {
        return (cps[idx].flag & uni::kTkUpper) != 0;
    };
    const auto is_l = [&](std::size_t idx) noexcept -> bool {
        return (cps[idx].flag & uni::kTkLower) != 0;
    };
    const auto is_num = [&](std::size_t idx) noexcept -> bool {
        return (cps[idx].flag & uni::kTkNumber) != 0;
    };
    const auto is_ws = [&](std::size_t idx) noexcept -> bool {
        return (cps[idx].flag & uni::kTkSpace) != 0;
    };
    const auto is_punct_other = [&](std::size_t idx) noexcept -> bool {
        return (cps[idx].flag & (uni::kTkSpace | uni::kTkLetter | uni::kTkNumber)) == 0;
    };
    const auto is_nl = [&](std::size_t idx) noexcept -> bool {
        return cps[idx].cp == '\r' || cps[idx].cp == '\n';
    };
    const auto ascii_lower = [](std::int32_t cp) noexcept -> int {
        return (cp >= 'A' && cp <= 'Z') ? (cp + ('a' - 'A')) : cp;
    };

    // Optional English contraction suffix: (?i:'s|'t|'re|'ve|'m|'ll|'d)?
    const auto match_contraction = [&](std::size_t pos) noexcept -> std::size_t {
        if (pos + 1 >= n || cps[pos].cp != '\'') return pos;
        const int c1 = ascii_lower(cps[pos + 1].cp);
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
            return pos + 2;
        }
        if (pos + 2 < n) {
            const int c2 = ascii_lower(cps[pos + 2].cp);
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') ||
                (c1 == 'l' && c2 == 'l')) {
                return pos + 3;
            }
        }
        return pos;
    };

    const auto match_u_star_l_plus = [&](std::size_t start) noexcept -> std::size_t {
        std::size_t u_end = start;
        while (u_end < n && is_u(u_end)) ++u_end;
        for (std::size_t j = u_end;; --j) {
            if (j < n && is_l(j)) {
                std::size_t end = j + 1;
                while (end < n && is_l(end)) ++end;
                return match_contraction(end);
            }
            if (j == start) break;
        }
        return 0;
    };

    const auto match_u_plus_l_star = [&](std::size_t start) noexcept -> std::size_t {
        if (start >= n || !is_u(start)) return 0;
        std::size_t end = start + 1;
        while (end < n && is_u(end)) ++end;
        while (end < n && is_l(end)) ++end;
        return match_contraction(end);
    };

    pieces.reserve(n / 3 + 4);
    for (std::size_t i = 0; i < n;) {
        std::size_t end = 0;

        // Branch 1: [^\r\n\p{L}\p{N}]? U* L+ (?i:'s|'t|'re|'ve|'m|'ll|'d)?
        if (is_prefix(i)) {
            end = match_u_star_l_plus(i + 1);
        }
        if (end == 0) {
            end = match_u_star_l_plus(i);
        }

        // Branch 2: [^\r\n\p{L}\p{N}]? U+ L* (?i:'s|'t|'re|'ve|'m|'ll|'d)?
        if (end == 0) {
            if (is_prefix(i)) {
                end = match_u_plus_l_star(i + 1);
            }
            if (end == 0) {
                end = match_u_plus_l_star(i);
            }
        }

        // Branch 3: \p{N}{1,3}
        if (end == 0 && is_num(i)) {
            end = i + 1;
            if (end < n && is_num(end)) ++end;
            if (end < n && is_num(end)) ++end;
        }

        // Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n/]*
        if (end == 0) {
            std::size_t p = i;
            if (cps[p].cp == ' ' && p + 1 < n && is_punct_other(p + 1)) {
                ++p;
            }
            if (is_punct_other(p)) {
                ++p;
                while (p < n && is_punct_other(p)) ++p;
                while (p < n && (is_nl(p) || cps[p].cp == '/')) ++p;
                end = p;
            }
        }

        // Branch 5: \s*[\r\n]+
        if (end == 0 && is_ws(i)) {
            std::size_t p        = i;
            std::size_t last_nl  = 0;
            bool saw_nl          = false;
            while (p < n && is_ws(p)) {
                if (is_nl(p)) {
                    saw_nl  = true;
                    last_nl = p + 1;
                }
                ++p;
            }
            if (saw_nl) {
                end = last_nl;
            }
        }

        // Branch 6: \s+(?!\S)  and  Branch 7: \s+
        if (end == 0 && is_ws(i)) {
            std::size_t p = i;
            while (p < n && is_ws(p)) ++p;
            if (p < n && p > i + 1) {
                // \s+(?!\S) backtracks by 1 whitespace char so the trailing space attaches to the next token.
                end = p - 1;
            } else {
                end = p;
            }
        }

        if (end <= i) {
            end = i + 1;
        }
        const std::size_t byte_begin = cps[i].off;
        const std::size_t byte_end   = cps[end - 1].off + cps[end - 1].len;
        pieces.push_back(PieceSpan{byte_begin, byte_end});
        i = end;
    }

    return pieces;
}

std::size_t complete_utf8_prefix_len(std::string_view s) noexcept {
    const std::size_t n = s.size();
    if (n == 0) return 0;
    // Scan backward up to 3 bytes from the end to see if a multi-byte UTF-8 sequence is incomplete.
    std::size_t i = n;
    while (i > 0 && (n - i) < 4) {
        --i;
        const unsigned char b = static_cast<unsigned char>(s[i]);
        if ((b & 0xC0u) != 0x80u) {
            std::size_t expected = 1;
            if ((b & 0x80u) == 0x00u)      expected = 1;
            else if ((b & 0xE0u) == 0xC0u) expected = 2;
            else if ((b & 0xF0u) == 0xE0u) expected = 3;
            else if ((b & 0xF8u) == 0xF0u) expected = 4;
            else return n;  // invalid lead byte: emit as-is
            if (n - i < expected) return i;
            return n;
        }
    }
    return n;
}

}  // namespace

Tokenizer Tokenizer::load(const std::filesystem::path& model_dir_or_file) {
    std::filesystem::path tok_path = model_dir_or_file;
    std::filesystem::path cfg_path;
    if (std::filesystem::is_directory(model_dir_or_file)) {
        tok_path = model_dir_or_file / "tokenizer.json";
        const auto candidate = model_dir_or_file / "tokenizer_config.json";
        if (std::filesystem::is_regular_file(candidate)) cfg_path = candidate;
    }
    const std::string tok_json = read_file_bytes(tok_path);
    const std::string cfg_json = cfg_path.empty() ? std::string{} : read_file_bytes(cfg_path);
    return from_json_strings(tok_json, cfg_json);
}

Tokenizer Tokenizer::from_json_strings(std::string_view tokenizer_json,
                                       std::string_view /*tokenizer_config_json*/) {
    Json root;
    try {
        root = Json::parse(tokenizer_json);
    } catch (const Json::exception& e) {
        throw std::invalid_argument(std::string("malformed tokenizer.json: ") + e.what());
    }
    if (!root.is_object() || !root.contains("model") || !root["model"].is_object()) {
        throw std::invalid_argument("tokenizer.json missing model object");
    }
    const Json& model = root["model"];
    if (model.value("type", std::string{}) != "BPE") {
        throw std::invalid_argument("tokenizer.json: expected model.type == BPE");
    }

    Tokenizer tok;
    tok.ignore_merges_ = model.value("ignore_merges", true);
    if (root.contains("normalizer") && root["normalizer"].is_object()) {
        if (root["normalizer"].value("type", std::string{}) == "NFC") {
            tok.normalize_nfc_ = true;
        }
    }

    const Json& vocab = model.at("vocab");
    if (!vocab.is_object() || vocab.empty()) {
        throw std::invalid_argument("tokenizer.json: missing/empty model.vocab");
    }

    int max_id = -1;
    for (const auto& [k, v] : vocab.items()) {
        const int id = v.get<int>();
        if (id > max_id) max_id = id;
    }
    if (root.contains("added_tokens") && root["added_tokens"].is_array()) {
        for (const auto& item : root["added_tokens"]) {
            const int id = item.at("id").get<int>();
            if (id > max_id) max_id = id;
        }
    }
    if (max_id < 0) {
        throw std::invalid_argument("tokenizer.json: empty vocabulary");
    }

    const std::size_t vocab_len = static_cast<std::size_t>(max_id + 1);
    tok.id_to_token_.resize(vocab_len);
    tok.id_to_decoded_.resize(vocab_len);
    tok.token_to_id_.reserve(vocab_len * 2);

    for (const auto& [piece, v] : vocab.items()) {
        const int id = v.get<int>();
        if (id < 0) throw std::invalid_argument("tokenizer.json: negative vocab id");
        tok.id_to_token_[static_cast<std::size_t>(id)] = piece;
        tok.id_to_decoded_[static_cast<std::size_t>(id)] =
            DecodedToken{decode_byte_level(piece), false};
        tok.token_to_id_.emplace(piece, id);
    }

    if (root.contains("added_tokens") && root["added_tokens"].is_array()) {
        for (const auto& item : root["added_tokens"]) {
            const int id              = item.at("id").get<int>();
            const std::string content = item.at("content").get<std::string>();
            const bool special        = item.value("special", true);
            tok.id_to_token_[static_cast<std::size_t>(id)]   = content;
            tok.id_to_decoded_[static_cast<std::size_t>(id)] = DecodedToken{content, special};
            tok.special_to_id_[content]                      = id;
            tok.special_tokens_.emplace_back(content, id);
            if (!content.empty()) {
                tok.special_first_byte_[static_cast<unsigned char>(content[0])] = true;
            }
        }
    }
    // Sort special tokens longest-first for greedy matching.
    std::sort(tok.special_tokens_.begin(), tok.special_tokens_.end(),
              [](const auto& a, const auto& b) {
                  if (a.first.size() != b.first.size()) return a.first.size() > b.first.size();
                  return a.first < b.first;
              });

    const Json& merges = model.at("merges");
    if (!merges.is_array()) {
        throw std::invalid_argument("tokenizer.json: model.merges must be array");
    }
    tok.merge_ranks_.reserve(merges.size() * 2);
    std::uint32_t rank = 0;
    for (const auto& entry : merges) {
        std::string a;
        std::string b;
        if (entry.is_array() && entry.size() == 2) {
            a = entry[0].get<std::string>();
            b = entry[1].get<std::string>();
        } else if (entry.is_string()) {
            const std::string s = entry.get<std::string>();
            const auto sp       = s.find(' ');
            if (sp == std::string::npos) {
                throw std::invalid_argument("tokenizer.json: malformed string merge entry");
            }
            a = s.substr(0, sp);
            b = s.substr(sp + 1);
        } else {
            throw std::invalid_argument("tokenizer.json: unsupported merge entry type");
        }
        const auto ita = tok.token_to_id_.find(a);
        const auto itb = tok.token_to_id_.find(b);
        if (ita != tok.token_to_id_.end() && itb != tok.token_to_id_.end()) {
            tok.merge_ranks_.emplace(pack_pair(ita->second, itb->second), rank);
        }
        ++rank;
    }

    return tok;
}

void Tokenizer::encode_piece_bpe(std::string_view raw_piece, std::vector<TokenId>& out) const {
    if (raw_piece.empty()) return;
    const std::string encoded = encode_byte_level(raw_piece);

    if (ignore_merges_) {
        if (const auto it = token_to_id_.find(encoded); it != token_to_id_.end()) {
            out.push_back(it->second);
            return;
        }
    }

    // Split encoded byte-level string into initial single-byte-level symbols (each UTF-8 codepoint).
    struct Node {
        int id     = -1;
        int prev   = -1;
        int next   = -1;
        bool alive = true;
    };

    const auto& tbl = byte_level_tables();
    std::vector<Node> nodes;
    nodes.reserve(raw_piece.size());
    for (std::size_t i = 0; i < raw_piece.size(); ++i) {
        const std::string& sym = tbl.byte_to_utf8[static_cast<unsigned char>(raw_piece[i])];
        const auto it          = token_to_id_.find(sym);
        if (it == token_to_id_.end()) {
            throw std::runtime_error("tokenizer: missing single-byte symbol in vocab");
        }
        Node node;
        node.id   = it->second;
        node.prev = static_cast<int>(i) - 1;
        node.next = (i + 1 < raw_piece.size()) ? static_cast<int>(i + 1) : -1;
        nodes.push_back(node);
    }

    if (nodes.size() == 1) {
        out.push_back(nodes[0].id);
        return;
    }

    // Standard BPE merge loop (fast for short pieces; pieces are typically 1..16 bytes).
    while (true) {
        std::uint32_t best_rank = std::numeric_limits<std::uint32_t>::max();
        int best_left           = -1;
        for (int idx = 0; idx >= 0; idx = nodes[static_cast<std::size_t>(idx)].next) {
            const int nxt = nodes[static_cast<std::size_t>(idx)].next;
            if (nxt < 0) break;
            const auto it = merge_ranks_.find(
                pack_pair(nodes[static_cast<std::size_t>(idx)].id,
                          nodes[static_cast<std::size_t>(nxt)].id));
            if (it != merge_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_left = idx;
            }
        }
        if (best_left < 0) break;

        // Merge all non-overlapping occurrences of the winning pair left-to-right (exact HF BPE semantics).
        const int pair_a = nodes[static_cast<std::size_t>(best_left)].id;
        const int pair_b = nodes[static_cast<std::size_t>(nodes[static_cast<std::size_t>(best_left)].next)].id;
        const std::string merged_str =
            id_to_token_[static_cast<std::size_t>(pair_a)] +
            id_to_token_[static_cast<std::size_t>(pair_b)];
        const auto mit = token_to_id_.find(merged_str);
        if (mit == token_to_id_.end()) break;
        const int merged_id = mit->second;

        for (int idx = best_left; idx >= 0;) {
            auto& cur     = nodes[static_cast<std::size_t>(idx)];
            const int nxt = cur.next;
            if (nxt >= 0 && cur.id == pair_a && nodes[static_cast<std::size_t>(nxt)].id == pair_b) {
                auto& rnode = nodes[static_cast<std::size_t>(nxt)];
                cur.id      = merged_id;
                cur.next    = rnode.next;
                rnode.alive = false;
                if (rnode.next >= 0) {
                    nodes[static_cast<std::size_t>(rnode.next)].prev = idx;
                }
            }
            idx = cur.next;
        }
    }

    for (int idx = 0; idx >= 0; idx = nodes[static_cast<std::size_t>(idx)].next) {
        if (nodes[static_cast<std::size_t>(idx)].alive) {
            out.push_back(nodes[static_cast<std::size_t>(idx)].id);
        }
    }
}

void Tokenizer::encode_plain(std::string_view segment, std::vector<TokenId>& out) const {
    if (segment.empty()) return;
    std::string normalized;
    if (normalize_nfc_) {
        normalized = uni::normalize_nfc(segment);
        segment    = normalized;
    }
    const auto spans = split_muse_glimmer(segment);
    for (const auto& sp : spans) {
        encode_piece_bpe(segment.substr(sp.begin, sp.end - sp.begin), out);
    }
}

std::vector<TokenId> Tokenizer::encode(std::string_view text, bool parse_special) const {
    std::vector<TokenId> out;
    if (text.empty()) return out;
    out.reserve(text.size() / 3 + 8);

    if (!parse_special || special_tokens_.empty()) {
        encode_plain(text, out);
        return out;
    }

    std::size_t plain_start = 0;
    for (std::size_t i = 0; i < text.size();) {
        const unsigned char ch = static_cast<unsigned char>(text[i]);
        if (special_first_byte_[ch]) {
            int matched_id         = -1;
            std::size_t matched_ln = 0;
            for (const auto& [st, sid] : special_tokens_) {
                if (text.size() - i >= st.size() &&
                    text.compare(i, st.size(), st) == 0) {
                    matched_id = sid;
                    matched_ln = st.size();
                    break;
                }
            }
            if (matched_id >= 0) {
                if (i > plain_start) {
                    encode_plain(text.substr(plain_start, i - plain_start), out);
                }
                out.push_back(matched_id);
                i += matched_ln;
                plain_start = i;
                continue;
            }
        }
        ++i;
    }
    if (plain_start < text.size()) {
        encode_plain(text.substr(plain_start), out);
    }
    return out;
}

std::string Tokenizer::decode(std::span<const TokenId> ids, bool skip_special_tokens) const {
    std::string out;
    out.reserve(ids.size() * 4);
    for (const TokenId id : ids) {
        if (id < 0 || static_cast<std::size_t>(id) >= id_to_decoded_.size()) continue;
        const auto& info = id_to_decoded_[static_cast<std::size_t>(id)];
        if (skip_special_tokens && info.special) continue;
        out.append(info.bytes);
    }
    return out;
}

std::string Tokenizer::decode_token(TokenId id, bool skip_special_tokens) const {
    if (id < 0 || static_cast<std::size_t>(id) >= id_to_decoded_.size()) return {};
    const auto& info = id_to_decoded_[static_cast<std::size_t>(id)];
    if (skip_special_tokens && info.special) return {};
    return info.bytes;
}

const DecodedToken& Tokenizer::token_info(TokenId id) const {
    if (id < 0 || static_cast<std::size_t>(id) >= id_to_decoded_.size()) {
        throw std::out_of_range("tokenizer: token id out of range");
    }
    return id_to_decoded_[static_cast<std::size_t>(id)];
}

bool Tokenizer::is_special_token(TokenId id) const noexcept {
    if (id < 0 || static_cast<std::size_t>(id) >= id_to_decoded_.size()) return false;
    return id_to_decoded_[static_cast<std::size_t>(id)].special;
}

std::int32_t Tokenizer::token_to_id(std::string_view token) const noexcept {
    if (const auto it = special_to_id_.find(std::string(token)); it != special_to_id_.end()) {
        return it->second;
    }
    if (const auto it = token_to_id_.find(std::string(token)); it != token_to_id_.end()) {
        return it->second;
    }
    return -1;
}

std::string Tokenizer::StreamDecoder::push(const Tokenizer& tok, TokenId id,
                                           bool skip_special_tokens) {
    pending.append(tok.decode_token(id, skip_special_tokens));
    const std::size_t ready = complete_utf8_prefix_len(pending);
    if (ready == 0) return {};
    std::string out = pending.substr(0, ready);
    pending.erase(0, ready);
    return out;
}

std::string Tokenizer::StreamDecoder::flush() {
    std::string out = std::move(pending);
    pending.clear();
    return out;
}

}  // namespace glimmerengine::text
