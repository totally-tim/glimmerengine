// Adapted for glimmerengine from chonkengine-dual-sparks/include/chonkengine/types.h. See NOTICE.
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace glimmerengine {

using TokenId = std::int32_t;

// Global NoPE layer KV cache storage (13 layers; the 39 SWA-2048 layers stay BF16):
//   Nvfp4 (default, QAT-native unit global scale 1.0): 3,744 B/tok (3.66 GiB / 1M ctx)
//   Fp8   (E4M3 per head):                             6,656 B/tok (6.50 GiB / 1M ctx)
//   BF16  (exact reference):                          13,312 B/tok (13.00 GiB / 1M ctx)
enum class KvCacheStorage : std::uint8_t {
    Nvfp4,
    Fp8,
    BF16,
};

[[nodiscard]] constexpr std::string_view kv_cache_storage_name(KvCacheStorage storage) noexcept {
    switch (storage) {
    case KvCacheStorage::Nvfp4: return "nvfp4";
    case KvCacheStorage::Fp8:   return "fp8";
    case KvCacheStorage::BF16:  return "bf16";
    }
    return {};
}

enum class SpeculativeBackend : std::uint8_t {
    None,
    DFlash2,
    Lookup,
    Auto,
};

[[nodiscard]] constexpr std::string_view speculative_backend_name(SpeculativeBackend b) noexcept {
    switch (b) {
    case SpeculativeBackend::None:    return "none";
    case SpeculativeBackend::DFlash2: return "dflash2";
    case SpeculativeBackend::Lookup:  return "lookup";
    case SpeculativeBackend::Auto:    return "auto";
    }
    return {};
}

struct SpeculativeOptions {
    SpeculativeBackend backend      = SpeculativeBackend::Auto;
    std::uint32_t max_dflash_drafts = 0;   // 0 => default 15 (full DFlash-2 block)
    std::uint32_t max_lookup_drafts = 0;   // 0 => default up to 112 (draft-free lookup rounds)
    bool enable_verify_tree         = true;
    bool enable_lookup_rounds       = true;
    std::uint32_t draft_vocab_size  = 0;   // 0 => full 202048 vocab; >0 => lossless hot-vocab drafter head
};

struct EngineOptions {
    std::filesystem::path model_dir;
    std::filesystem::path dflash_dir;  // optional; auto-discovered if sibling *-assistant exists
    int device                         = 0;
    std::uint32_t max_context          = 1048576;
    std::uint32_t max_pending_requests = 32;
    std::uint32_t pending_timeout_ms   = 60000;
    std::uint32_t prefill_chunk        = 2048;
    KvCacheStorage kv_cache            = KvCacheStorage::Nvfp4;
    SpeculativeOptions speculative;
    bool use_cuda_graph                = true;
    int read_threads                   = 8;

    // Precision policy (QAT-faithful defaults):
    //   - MLP weights & activations: NVFP4 W4A4 (dynamic per-token scale matching QAT training;
    //     set use_static_mlp_scales=true to use ModelOpt calibrated input_scale instead)
    //   - Attention projections & lm_head: W4A16 NVFP4 (BF16 activations)
    //   - Optional KL-gated FP8 activation path for prefill attention projections only
    bool use_static_mlp_scales         = false;
    bool fp8_attn_prefill              = false;

    // Continuous batching, paged global KV cache, and SWA-2048 prefix checkpoint pool.
    std::uint32_t max_running_requests = 16;
    std::uint32_t checkpoint_interval  = 2048;
    std::uint32_t kv_cache_pages       = 0;  // 0 = auto-size from free VRAM
    std::uint32_t swa_checkpoint_slots = 0;  // 0 = auto-size from free VRAM
    bool enable_vision                 = true;

    std::optional<std::uint64_t> seed;
};

enum class SamplingMode : std::uint8_t {
    Thinking,
    NonThinking,
};

struct SamplingPreset {
    float temperature       = 1.0F;
    std::int32_t top_k      = 64;
    float top_p             = 0.95F;
    float min_p             = 0.0F;
    float presence_penalty  = 0.0F;
    float frequency_penalty = 0.0F;
};

struct ModelSamplingDefaults {
    SamplingPreset thinking;
    SamplingPreset non_thinking;

    [[nodiscard]] constexpr const SamplingPreset& for_mode(SamplingMode mode) const noexcept {
        return mode == SamplingMode::Thinking ? thinking : non_thinking;
    }
};

// Muse Glimmer 1.5 recommended defaults (model card: temperature=1.0, top_p=0.95, top_k=64).
inline constexpr ModelSamplingDefaults kMuseGlimmerSamplingDefaults{
    SamplingPreset{1.0F, 64, 0.95F, 0.0F, 0.0F, 0.0F},
    SamplingPreset{1.0F, 64, 0.95F, 0.0F, 0.0F, 0.0F},
};

struct SamplingOverrides {
    std::optional<float> temperature;
    std::optional<std::int32_t> top_k;
    std::optional<float> top_p;
    std::optional<float> min_p;
    std::optional<float> presence_penalty;
    std::optional<float> frequency_penalty;
    std::optional<float> repetition_penalty;
    std::optional<std::uint64_t> seed;
};

struct ResolvedSamplingParameters {
    float temperature        = 1.0F;
    std::int32_t top_k       = 64;
    float top_p              = 0.95F;
    float min_p              = 0.0F;
    float presence_penalty   = 0.0F;
    float frequency_penalty  = 0.0F;
    std::uint64_t seed       = 0;
    float repetition_penalty = 1.0F;
    bool replay_seed         = false;
};

enum class OutputChannel : std::uint8_t {
    Content,
    Reasoning,
};

struct StopString {
    std::string text;
    OutputChannel channel  = OutputChannel::Content;
    bool include_in_output = false;
};

struct StopPolicy {
    std::vector<TokenId> token_ids;
    std::vector<StopString> strings;
    bool include_model_defaults = true;
    bool publish_stop_token     = false;
};

struct ThinkingControlOptions {
    std::optional<std::uint32_t> budget;
};

enum class ResponseFormatType : std::uint8_t {
    Text,
    JsonObject,
    JsonSchema,
};

struct ResponseFormat {
    ResponseFormatType type = ResponseFormatType::Text;
    std::string name;
    std::string schema_json;
    bool strict = true;

    [[nodiscard]] bool is_constrained() const noexcept {
        return type != ResponseFormatType::Text;
    }
};

struct ExecutionOptions {
    SamplingOverrides sampling;
    std::uint32_t requested_output_tokens = 0;
    bool allow_prefix_reuse               = true;
    ThinkingControlOptions thinking;
    ResponseFormat response_format;
};

struct TokenFilter {
    std::vector<TokenId> ids;
    bool exclude = false;
    bool operator==(const TokenFilter&) const = default;
};

struct OutputOptions {
    bool raw                           = false;
    bool preserve_special_tokens       = false;
    bool require_tool_call             = false;
    std::string forced_tool_name;
    std::uint32_t tool_name_max_length = 128;
};

struct RequestOptions {
    ExecutionOptions execution;
    StopPolicy stop;
    OutputOptions output;
};

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

struct GeneratedToolCall {
    std::string name;
    std::string arguments_json;
};

enum class ToolCallParseFallbackReason : std::uint8_t {
    None,
    MalformedStructure,
    DuplicateParameter,
    InvalidToolName,
    UndeclaredTool,
    TrailingContent,
};

[[nodiscard]] inline constexpr const char*
tool_call_parse_fallback_reason_name(ToolCallParseFallbackReason reason) noexcept {
    switch (reason) {
    case ToolCallParseFallbackReason::None:               return "none";
    case ToolCallParseFallbackReason::MalformedStructure: return "malformed_structure";
    case ToolCallParseFallbackReason::DuplicateParameter: return "duplicate_parameter";
    case ToolCallParseFallbackReason::InvalidToolName:    return "invalid_tool_name";
    case ToolCallParseFallbackReason::UndeclaredTool:     return "undeclared_tool";
    case ToolCallParseFallbackReason::TrailingContent:    return "trailing_content";
    }
    return "malformed_structure";
}

struct ToolCallParseDiagnostics {
    bool marker_seen                            = false;
    std::uint32_t structured_call_count         = 0;
    std::uint32_t empty_arguments_omitted       = 0;
    std::uint32_t schema_mismatch_arguments     = 0;
    ToolCallParseFallbackReason fallback_reason = ToolCallParseFallbackReason::None;

    [[nodiscard]] friend constexpr bool
    operator==(const ToolCallParseDiagnostics&, const ToolCallParseDiagnostics&) noexcept = default;
};

enum class ChatRole : std::uint8_t {
    System,
    Developer,
    User,
    Assistant,
    Tool,
};

struct MessagePart {
    enum class Kind : std::uint8_t {
        Text,
        ImageUrl,
    };
    Kind kind = Kind::Text;
    std::string text;
    std::string image_url;
};

struct ChatMessage {
    ChatRole role = ChatRole::User;
    std::string name;  // optional tool name for role=Tool
    std::string content;
    std::vector<MessagePart> parts;
    std::string reasoning_content;
    std::vector<ToolCall> tool_calls;
    std::string tool_call_id;
};

// Muse Glimmer 1.5 accepts low (8), medium (32), high (256), xhigh (512; default).
enum class ReasoningEffort : std::uint8_t {
    Low,
    Medium,
    High,
    XHigh,
};

[[nodiscard]] constexpr std::string_view reasoning_effort_name(ReasoningEffort effort) noexcept {
    switch (effort) {
    case ReasoningEffort::Low:    return "low";
    case ReasoningEffort::Medium: return "medium";
    case ReasoningEffort::High:   return "high";
    case ReasoningEffort::XHigh:  return "xhigh";
    }
    return "xhigh";
}

[[nodiscard]] constexpr std::int32_t reasoning_strength_value(ReasoningEffort effort) noexcept {
    switch (effort) {
    case ReasoningEffort::Low:    return 8;
    case ReasoningEffort::Medium: return 32;
    case ReasoningEffort::High:   return 256;
    case ReasoningEffort::XHigh:  return 512;
    }
    return 512;
}

[[nodiscard]] constexpr std::optional<ReasoningEffort>
parse_reasoning_effort(std::string_view name) noexcept {
    if (name == "low" || name == "minimal" || name == "none" || name == "off") {
        return ReasoningEffort::Low;
    }
    if (name == "medium") return ReasoningEffort::Medium;
    if (name == "high")   return ReasoningEffort::High;
    if (name == "xhigh" || name == "max") return ReasoningEffort::XHigh;
    return std::nullopt;
}

struct PromptOptions {
    std::optional<ReasoningEffort> reasoning_effort;
    ResponseFormat response_format;
    std::vector<std::string> tool_jsons;
    std::optional<std::string> current_date;  // optional YYYY-MM-DD override for deterministic tests
};

struct PromptInput {
    std::vector<ChatMessage> messages;
    PromptOptions options;
};

enum class RequestErrorKind : std::uint8_t {
    InvalidRequest,
    ContextLengthExceeded,
    ThinkingBudgetCapacityInsufficient,
    Overloaded,
    QueueTimeout,
    Cancelled,
    Unavailable,
};

class RequestError final : public std::invalid_argument {
public:
    RequestError(RequestErrorKind kind, std::string message)
        : std::invalid_argument(std::move(message)), kind_(kind) {}

    [[nodiscard]] RequestErrorKind kind() const noexcept { return kind_; }

private:
    RequestErrorKind kind_;
};

struct PromptSummary {
    bool starts_in_reasoning    = false;
    std::uint32_t prompt_tokens = 0;
    std::uint32_t image_tokens  = 0;
};

struct PromptPreparationStats {
    double seconds          = 0.0;
    double render_seconds   = 0.0;
    double tokenize_seconds = 0.0;
};

enum class FinishReason : std::uint8_t {
    None,
    OutputLimit,
    ContextCapacity,
    StopToken,
    StopString,
    Cancelled,
};

struct OutputDelta {
    OutputChannel channel = OutputChannel::Content;
    std::string text;
};

struct GenerationStart {
    PromptSummary prompt;
    std::uint32_t reused_prompt_tokens = 0;
};

struct PromptProgress {
    std::uint32_t total_prompt_tokens     = 0;
    std::uint32_t reused_prompt_tokens    = 0;
    std::uint32_t processed_prompt_tokens = 0;
    std::uint64_t elapsed_ns              = 0;
};

struct GenerationTimingObservation {
    std::uint32_t generated_tokens      = 0;
    std::uint64_t prompt_elapsed_ns     = 0;
    std::uint64_t generation_elapsed_ns = 0;
};

class OutputSink {
public:
    virtual ~OutputSink()                                   = default;
    virtual void start(GenerationStart start)               = 0;
    virtual void progress(PromptProgress progress)          = 0;
    virtual void timing(GenerationTimingObservation timing) = 0;
    virtual void publish(OutputDelta delta)                 = 0;
};

enum class OutputConsumerMode : std::uint8_t {
    Aggregate,
    Streaming,
};

struct GenerationObservationOptions {
    bool phase_timings   = false;
    bool live_timings    = false;
    bool prompt_progress = false;
};

class CancellationView {
public:
    CancellationView() = default;
    explicit CancellationView(std::function<bool()> requested) : requested_(std::move(requested)) {}

    [[nodiscard]] bool requested() const { return requested_ && requested_(); }

private:
    std::function<bool()> requested_;
};

struct PreparationControl {
    std::chrono::steady_clock::time_point deadline;
    CancellationView cancellation;
};

struct GenerationTimings {
    double prepare_seconds         = 0.0;
    double first_token_seconds     = 0.0;
    double prefill_seconds         = 0.0;
    double decode_seconds          = 0.0;
    double prompt_wall_seconds     = 0.0;
    double generation_wall_seconds = 0.0;
    double total_seconds           = 0.0;
};

struct SpeculativeStats {
    SpeculativeBackend backend     = SpeculativeBackend::None;
    std::uint64_t rounds           = 0;
    std::uint64_t dflash_rounds    = 0;
    std::uint64_t lookup_rounds    = 0;
    std::uint64_t tree_rounds      = 0;
    std::uint64_t drafted_tokens   = 0;
    std::uint64_t accepted_tokens  = 0;
    std::uint64_t dflash_drafted   = 0;
    std::uint64_t dflash_accepted  = 0;
    std::uint64_t lookup_drafted   = 0;
    std::uint64_t lookup_accepted  = 0;
    std::uint64_t plain_steps      = 0;
    std::vector<std::uint64_t> accepted_per_position;
};

struct ThinkingBudgetStats {
    std::optional<std::uint32_t> configured_budget;
    std::uint32_t model_thinking_tokens = 0;
    std::uint32_t injected_tokens       = 0;
    bool applied                        = false;
};

struct GenerationResult {
    PromptSummary prompt;
    std::vector<TokenId> generated_token_ids;
    std::string content;
    std::string reasoning;
    std::vector<GeneratedToolCall> tool_calls;
    ToolCallParseDiagnostics tool_call_parse;
    std::uint32_t reasoning_tokens = 0;
    FinishReason finish_reason     = FinishReason::None;
    std::optional<std::string> matched_stop_string;
    std::uint32_t reused_prompt_tokens = 0;
    GenerationTimings timings;
    SpeculativeStats speculative;
    ThinkingBudgetStats thinking;
};

struct MemorySummary {
    int device                       = 0;
    std::uint32_t max_context        = 0;
    KvCacheStorage kv_cache          = KvCacheStorage::Nvfp4;
    std::size_t device_total_bytes   = 0;
    std::size_t device_free_at_start = 0;
    std::size_t target_weight_bytes  = 0;
    std::size_t dflash_weight_bytes  = 0;
    std::size_t vision_weight_bytes  = 0;
    std::size_t kv_pool_bytes        = 0;
    std::size_t swa_pool_bytes       = 0;
    std::size_t workspace_bytes      = 0;
    std::size_t host_pinned_bytes    = 0;
    std::uint32_t swa_slots          = 0;
    std::uint32_t swa_occupied       = 0;
};

struct RuntimeStats {
    std::uint64_t requests                  = 0;
    std::uint64_t computed_prefill_tokens   = 0;
    std::uint64_t reused_prompt_tokens      = 0;
    std::uint64_t committed_decode_tokens   = 0;
    std::uint64_t decode_steps              = 0;
    double prefill_seconds                  = 0.0;
    double decode_seconds                   = 0.0;
    std::uint64_t dflash_rounds             = 0;
    std::uint64_t dflash_drafted_tokens     = 0;
    std::uint64_t dflash_accepted_tokens    = 0;
    std::uint64_t lookup_rounds             = 0;
    std::uint64_t lookup_drafted_tokens     = 0;
    std::uint64_t lookup_accepted_tokens    = 0;
    double accepted_tokens_per_round_dflash = 0.0;
    double accepted_tokens_per_round_lookup = 0.0;
    std::uint64_t snapshot_restores         = 0;
    std::uint32_t waiting_requests          = 0;
    bool active_request                     = false;
    std::uint32_t running_requests          = 0;
    std::uint32_t max_running_requests      = 1;
    std::uint64_t used_kv_tokens            = 0;
    std::uint64_t max_kv_tokens             = 0;
    std::uint64_t evicted_tokens_total      = 0;
    std::uint64_t used_swa_slots            = 0;
    std::uint64_t max_swa_slots             = 0;
    double kv_cache_memory_gb               = 0.0;
    double cache_hit_rate                   = 0.0;
    std::uint64_t preemptions_total         = 0;
    std::uint64_t cancelled_requests        = 0;
    std::uint64_t total_prompt_tokens       = 0;
};

class StartupError final : public std::runtime_error {
public:
    explicit StartupError(std::string message, int exit_code = 2)
        : std::runtime_error(std::move(message)), exit_code_(exit_code) {}

    [[nodiscard]] int exit_code() const noexcept { return exit_code_; }

private:
    int exit_code_;
};

struct LoadSummary {
    std::string architecture;
    std::string model_name;
    std::filesystem::path model_dir;
    double load_seconds                = 0.0;
    std::uint64_t bytes_read           = 0;
    std::uint64_t host_to_device_bytes = 0;
};

}  // namespace glimmerengine
