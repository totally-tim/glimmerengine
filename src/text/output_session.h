// Streaming multi-recipient output session for Muse Glimmer 1.5.
// Parses:
//   [ to=<recipient><|message|> ] <body> ( <|eom|> <|start|>assistant ... )* <|eot|>
// Routing:
//   to=self        -> OutputChannel::Reasoning
//   to=commentary  -> OutputChannel::Content
//   to=user        -> OutputChannel::Content
//   to=<tool_name> -> buffered ATEM <atem:function_calls> tool calls
#pragma once

#include <glimmerengine/types.h>
#include "text/tokenizer.h"
#include "text/tool_call_parser.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace glimmerengine::text {

struct OutputSessionResult {
    std::string content;
    std::string reasoning;
    std::vector<GeneratedToolCall> tool_calls;
    ToolCallParseDiagnostics tool_call_parse;
    std::uint32_t reasoning_tokens = 0;
    FinishReason finish_reason     = FinishReason::None;
    std::optional<std::string> matched_stop_string;
};

class OutputSession {
public:
    OutputSession(const Tokenizer& tokenizer, const StopPolicy& stop_policy,
                  const OutputOptions& output_options,
                  std::shared_ptr<const ToolCallOutputContract> tool_contract = nullptr);

    // Process one generated token. Emits streaming deltas to `sink` (if non-null).
    // Returns true if generation should stop (stop token or stop string hit).
    bool push_token(TokenId id, OutputSink* sink = nullptr);

    // Finalize stream (flushes pending UTF-8 / partial markers / tool calls) and return result.
    OutputSessionResult finish(FinishReason default_reason, OutputSink* sink = nullptr);

    // Current channel state for structured-output grammar gating.
    [[nodiscard]] bool in_user_content_channel() const noexcept {
        return state_ == State::InBody && (recipient_ == "user" || recipient_.empty());
    }
    [[nodiscard]] bool in_reasoning_channel() const noexcept {
        return state_ == State::InBody && recipient_ == "self";
    }
    [[nodiscard]] std::uint32_t reasoning_tokens() const noexcept { return reasoning_tokens_; }

private:
    enum class State : std::uint8_t {
        ExpectHeader,  // after <|start|>assistant (or <|eom|><|start|>assistant), awaiting " to=...<|message|>"
        InBody,        // streaming body for current recipient_
        AfterEom,      // saw <|eom|>, waiting for <|start|>assistant
    };

    bool is_stop_token(TokenId id) const noexcept;
    void emit_body_text(std::string_view text, OutputSink* sink);
    bool check_stop_strings(OutputChannel ch, std::string& accum, OutputSink* sink);
    void flush_tool_body();
    void finalize_recipient_from_header();

    const Tokenizer& tokenizer_;
    StopPolicy stop_policy_;
    OutputOptions output_options_;
    std::shared_ptr<const ToolCallOutputContract> tool_contract_;
    Tokenizer::StreamDecoder decoder_;

    State state_ = State::ExpectHeader;
    std::string header_buf_;
    std::string recipient_;   // "self", "commentary", "user", or tool name
    std::string tool_buf_;    // buffered ATEM payload when recipient_ is a tool

    std::string content_;
    std::string reasoning_;
    std::vector<GeneratedToolCall> tool_calls_;
    ToolCallParseDiagnostics tool_diag_;
    std::uint32_t reasoning_tokens_ = 0;
    bool stopped_                   = false;
    FinishReason stop_reason_       = FinishReason::None;
    std::optional<std::string> matched_stop_string_;
};

}  // namespace glimmerengine::text
