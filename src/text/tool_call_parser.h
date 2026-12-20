// ATEM tool-call contract and parser for Muse Glimmer 1.5 (<atem:function_calls> blocks).
#pragma once

#include <glimmerengine/types.h>

#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace glimmerengine::text {

struct ToolCallOutputContract {
    std::vector<std::string> declared_names;
    std::unordered_set<std::string> declared_set;
    bool forward_unknown_tools = false;

    [[nodiscard]] static std::shared_ptr<const ToolCallOutputContract>
    from_tool_jsons(std::span<const std::string> tool_jsons);

    [[nodiscard]] std::string normalize_name(std::string_view emitted) const;
};

struct AtemParseResult {
    std::vector<GeneratedToolCall> calls;
    ToolCallParseDiagnostics diagnostics;
};

// Parse one or more <atem:invoke ...> blocks inside an ATEM tool channel body.
[[nodiscard]] AtemParseResult parse_atem_tool_calls(
    std::string_view body, const ToolCallOutputContract* contract = nullptr);

}  // namespace glimmerengine::text
