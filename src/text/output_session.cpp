// Streaming multi-recipient output session for Muse Glimmer 1.5.
#include "text/output_session.h"

#include "core/model_dims.h"

#include <algorithm>
#include <cctype>
#include <string>
#include <string_view>

namespace glimmerengine::text {
namespace {

bool is_non_tool_recipient(std::string_view r) noexcept {
    return r.empty() || r == "self" || r == "user" || r == "commentary";
}

std::string trim_ascii(std::string_view s) {
    std::size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    std::size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return std::string(s.substr(a, b - a));
}

}  // namespace

OutputSession::OutputSession(const Tokenizer& tokenizer, const StopPolicy& stop_policy,
                             const OutputOptions& output_options,
                             std::shared_ptr<const ToolCallOutputContract> tool_contract)
    : tokenizer_(tokenizer),
      stop_policy_(stop_policy),
      output_options_(output_options),
      tool_contract_(std::move(tool_contract)) {
    if (output_options_.raw) {
        state_     = State::InBody;
        recipient_ = "user";
    }
}

bool OutputSession::is_stop_token(TokenId id) const noexcept {
    if (stop_policy_.include_model_defaults) {
        if (id == dims::kTokEot || id == dims::kTokEos) return true;
    }
    for (const TokenId sid : stop_policy_.token_ids) {
        if (id == sid) return true;
    }
    return false;
}

void OutputSession::finalize_recipient_from_header() {
    const std::string h = trim_ascii(header_buf_);
    header_buf_.clear();
    recipient_.clear();
    const auto pos = h.find("to=");
    if (pos != std::string::npos) {
        std::size_t end = pos + 3;
        while (end < h.size() && !std::isspace(static_cast<unsigned char>(h[end])) &&
               h[end] != '<') {
            ++end;
        }
        recipient_ = h.substr(pos + 3, end - (pos + 3));
    } else {
        recipient_ = "user";
    }
    state_ = State::InBody;
}

void OutputSession::flush_tool_body() {
    if (tool_buf_.empty()) return;
    const auto parsed = parse_atem_tool_calls(tool_buf_, tool_contract_.get());
    tool_diag_.marker_seen = tool_diag_.marker_seen || parsed.diagnostics.marker_seen;
    tool_diag_.structured_call_count += parsed.diagnostics.structured_call_count;
    if (parsed.diagnostics.fallback_reason != ToolCallParseFallbackReason::None &&
        tool_diag_.fallback_reason == ToolCallParseFallbackReason::None) {
        tool_diag_.fallback_reason = parsed.diagnostics.fallback_reason;
    }
    for (const auto& call : parsed.calls) {
        tool_calls_.push_back(call);
    }
    tool_buf_.clear();
}

bool OutputSession::check_stop_strings(OutputChannel ch, std::string& accum, OutputSink* /*sink*/) {
    for (const auto& ss : stop_policy_.strings) {
        if (ss.text.empty() || ss.channel != ch) continue;
        const auto pos = accum.find(ss.text);
        if (pos != std::string::npos) {
            if (!ss.include_in_output) {
                accum.resize(pos);
            } else {
                accum.resize(pos + ss.text.size());
            }
            matched_stop_string_ = ss.text;
            stop_reason_         = FinishReason::StopString;
            stopped_             = true;
            return true;
        }
    }
    return false;
}

void OutputSession::emit_body_text(std::string_view text, OutputSink* sink) {
    if (text.empty()) return;
    if (!is_non_tool_recipient(recipient_)) {
        tool_buf_.append(text);
        return;
    }
    const OutputChannel ch =
        (recipient_ == "self") ? OutputChannel::Reasoning : OutputChannel::Content;
    std::string& accum = (ch == OutputChannel::Reasoning) ? reasoning_ : content_;
    const std::size_t before = accum.size();
    accum.append(text);
    const bool hit_stop = check_stop_strings(ch, accum, sink);
    if (sink && accum.size() > before) {
        sink->publish(OutputDelta{ch, accum.substr(before)});
    }
    (void)hit_stop;
}

bool OutputSession::push_token(TokenId id, OutputSink* sink) {
    if (stopped_) return true;

    if (is_stop_token(id)) {
        if (state_ == State::InBody && !is_non_tool_recipient(recipient_)) {
            flush_tool_body();
        }
        if (stop_policy_.publish_stop_token && output_options_.raw) {
            emit_body_text(tokenizer_.decode_token(id, false), sink);
        }
        stop_reason_ = FinishReason::StopToken;
        stopped_     = true;
        return true;
    }

    if (output_options_.raw) {
        const std::string chunk =
            decoder_.push(tokenizer_, id, !output_options_.preserve_special_tokens);
        emit_body_text(chunk, sink);
        return stopped_;
    }

    // Channel control tokens in structured Muse Glimmer 1.5 mode.
    if (id == dims::kTokMessage) {
        const std::string flushed = decoder_.flush();
        if (state_ == State::ExpectHeader) {
            header_buf_.append(flushed);
            finalize_recipient_from_header();
        } else if (state_ == State::AfterEom) {
            header_buf_.append(flushed);
            finalize_recipient_from_header();
        }
        return false;
    }

    if (id == dims::kTokEom) {
        const std::string flushed = decoder_.flush();
        if (state_ == State::InBody) {
            emit_body_text(flushed, sink);
            if (!is_non_tool_recipient(recipient_)) {
                flush_tool_body();
            }
        }
        header_buf_.clear();
        recipient_.clear();
        state_ = State::AfterEom;
        return false;
    }

    if (id == dims::kTokStart) {
        (void)decoder_.flush();
        header_buf_.clear();
        state_ = State::ExpectHeader;
        return false;
    }

    if (tokenizer_.is_special_token(id) && !output_options_.preserve_special_tokens) {
        return false;
    }

    const std::string piece = decoder_.push(tokenizer_, id, false);

    if (state_ == State::ExpectHeader || state_ == State::AfterEom) {
        header_buf_.append(piece);
        // Handle unframed prose gracefully: if header exceeds 128 bytes without <|message|> and
        // does not begin with "to=" or "assistant", treat it as plain user content.
        const std::string trimmed = trim_ascii(header_buf_);
        const bool could_be_header =
            trimmed.empty() ||
            trimmed.rfind("to=", 0) == 0 ||
            std::string_view("to=").rfind(trimmed, 0) == 0 ||
            trimmed.rfind("assistant", 0) == 0 ||
            std::string_view("assistant").rfind(trimmed, 0) == 0;
        if (!could_be_header || header_buf_.size() > 128) {
            recipient_ = "user";
            state_     = State::InBody;
            const std::string spilled = std::move(header_buf_);
            header_buf_.clear();
            emit_body_text(spilled, sink);
        }
        return stopped_;
    }

    // State::InBody
    if (recipient_ == "self") {
        ++reasoning_tokens_;
    }
    emit_body_text(piece, sink);
    return stopped_;
}

OutputSessionResult OutputSession::finish(FinishReason default_reason, OutputSink* sink) {
    const std::string tail = decoder_.flush();
    if (!tail.empty()) {
        if (state_ == State::InBody) {
            emit_body_text(tail, sink);
        } else if (state_ == State::ExpectHeader) {
            header_buf_.append(tail);
        }
    }
    if (state_ == State::InBody && !is_non_tool_recipient(recipient_)) {
        flush_tool_body();
    } else if (state_ == State::ExpectHeader && !header_buf_.empty()) {
        // Truncated header without <|message|>: preserve as content rather than dropping silently.
        recipient_ = "user";
        state_     = State::InBody;
        const std::string spilled = std::move(header_buf_);
        header_buf_.clear();
        emit_body_text(spilled, sink);
    }

    OutputSessionResult res;
    res.content             = std::move(content_);
    res.reasoning           = std::move(reasoning_);
    res.tool_calls          = std::move(tool_calls_);
    res.tool_call_parse     = tool_diag_;
    res.reasoning_tokens    = reasoning_tokens_;
    res.finish_reason       = stopped_ ? stop_reason_ : default_reason;
    res.matched_stop_string = matched_stop_string_;
    return res;
}

}  // namespace glimmerengine::text
