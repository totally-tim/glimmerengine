// ATEM tool-call contract and parser for Muse Glimmer 1.5 (<atem:function_calls> blocks).
#include "text/tool_call_parser.h"

#include <nlohmann/json.hpp>

#include <string>
#include <string_view>
#include <vector>

namespace glimmerengine::text {
namespace {

using Json = nlohmann::json;

// Decode an XML attribute value (minimal entity unescaping matching chat_template esc_attr).
std::string unescape_xml_attr(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (std::size_t i = 0; i < s.size();) {
        if (s[i] == '&') {
            if (s.compare(i, 5, "&amp;") == 0)       { out.push_back('&'); i += 5; continue; }
            if (s.compare(i, 6, "&quot;") == 0)      { out.push_back('"'); i += 6; continue; }
            if (s.compare(i, 5, "&#39;") == 0)       { out.push_back('\''); i += 5; continue; }
            if (s.compare(i, 4, "&lt;") == 0)        { out.push_back('<'); i += 4; continue; }
            if (s.compare(i, 4, "&gt;") == 0)        { out.push_back('>'); i += 4; continue; }
        }
        out.push_back(s[i++]);
    }
    return out;
}

// Parse name="..." attribute from inside an opening tag slice `<tag ...>`.
std::optional<std::string> extract_name_attr(std::string_view tag) {
    std::size_t pos = 0;
    while ((pos = tag.find("name=\"", pos)) != std::string_view::npos) {
        if (pos > 0) {
            const char prev = tag[pos - 1];
            if (prev != ' ' && prev != '\t' && prev != '\n' && prev != '\r') {
                pos += 6;
                continue;
            }
        }
        const std::size_t val_start = pos + 6;
        const std::size_t val_end   = tag.find('"', val_start);
        if (val_end == std::string_view::npos) return std::nullopt;
        return unescape_xml_attr(tag.substr(val_start, val_end - val_start));
    }
    return std::nullopt;
}

Json decode_atem_param_value(std::string_view raw) {
    try {
        return Json::parse(raw);
    } catch (const Json::exception&) {
        return Json(std::string(raw));
    }
}

}  // namespace

std::shared_ptr<const ToolCallOutputContract>
ToolCallOutputContract::from_tool_jsons(std::span<const std::string> tool_jsons) {
    auto contract = std::make_shared<ToolCallOutputContract>();
    for (const auto& tj : tool_jsons) {
        try {
            const Json tool = Json::parse(tj);
            if (tool.contains("type") && tool["type"].is_string() && tool["type"] == "namespace") {
                const std::string ns = tool.value("name", std::string{});
                if (tool.contains("tools") && tool["tools"].is_array()) {
                    for (const auto& m : tool["tools"]) {
                        const Json& mfn    = m.contains("function") ? m["function"] : m;
                        const std::string n = ns + "." + mfn.value("name", std::string{});
                        if (contract->declared_set.insert(n).second) {
                            contract->declared_names.push_back(n);
                        }
                    }
                }
            } else {
                const Json& fn     = tool.contains("function") ? tool["function"] : tool;
                const std::string n = fn.value("name", std::string{});
                if (!n.empty() && contract->declared_set.insert(n).second) {
                    contract->declared_names.push_back(n);
                }
            }
        } catch (const Json::exception&) {
            // Validated earlier in chat_template.
        }
    }
    return contract;
}

std::string ToolCallOutputContract::normalize_name(std::string_view emitted) const {
    const std::string s(emitted);
    if (declared_set.empty() || declared_set.contains(s)) return s;
    const auto dot = s.find('.');
    if (dot == std::string::npos) return s;
    // Strip doubled namespace foo.foo -> foo.
    const std::string_view head(s.data(), dot);
    const std::string_view tail(s.data() + dot + 1, s.size() - dot - 1);
    if (head == tail && declared_set.contains(std::string(head))) {
        return std::string(head);
    }
    // Unique leaf match.
    const auto last_dot         = s.rfind('.');
    const std::string_view leaf = std::string_view(s).substr(last_dot + 1);
    std::string unique_match;
    int matches = 0;
    for (const auto& name : declared_names) {
        const auto ndot         = name.rfind('.');
        const std::string_view nleaf =
            (ndot == std::string::npos) ? std::string_view(name) : std::string_view(name).substr(ndot + 1);
        if (nleaf == leaf) {
            unique_match = name;
            ++matches;
        }
    }
    return (matches == 1) ? unique_match : s;
}

AtemParseResult parse_atem_tool_calls(std::string_view body,
                                      const ToolCallOutputContract* contract) {
    AtemParseResult res;
    constexpr std::string_view kInvokeOpen  = "<atem:invoke";
    constexpr std::string_view kInvokeClose = "</atem:invoke>";
    constexpr std::string_view kParamOpen   = "<atem:parameter";
    constexpr std::string_view kParamClose  = "</atem:parameter>";

    if (body.find("<atem:function_calls>") != std::string_view::npos ||
        body.find(kInvokeOpen) != std::string_view::npos) {
        res.diagnostics.marker_seen = true;
    }

    std::size_t pos = 0;
    while ((pos = body.find(kInvokeOpen, pos)) != std::string_view::npos) {
        const std::size_t tag_end = body.find('>', pos + kInvokeOpen.size());
        if (tag_end == std::string_view::npos) {
            res.diagnostics.fallback_reason = ToolCallParseFallbackReason::MalformedStructure;
            break;
        }
        const auto name_opt = extract_name_attr(body.substr(pos, tag_end - pos + 1));
        const std::size_t close_pos = body.find(kInvokeClose, tag_end + 1);
        if (!name_opt || name_opt->empty() || close_pos == std::string_view::npos) {
            res.diagnostics.fallback_reason = ToolCallParseFallbackReason::MalformedStructure;
            break;
        }

        std::string name = *name_opt;
        if (contract) {
            name = contract->normalize_name(name);
            if (!contract->declared_set.empty() && !contract->declared_set.contains(name) &&
                !contract->forward_unknown_tools) {
                res.diagnostics.fallback_reason = ToolCallParseFallbackReason::UndeclaredTool;
                pos                             = close_pos + kInvokeClose.size();
                continue;
            }
        }

        const std::string_view inner = body.substr(tag_end + 1, close_pos - (tag_end + 1));
        Json args                    = Json::object();
        std::size_t ppos             = 0;
        while ((ppos = inner.find(kParamOpen, ppos)) != std::string_view::npos) {
            const std::size_t ptag_end = inner.find('>', ppos + kParamOpen.size());
            if (ptag_end == std::string_view::npos) break;
            const auto key_opt = extract_name_attr(inner.substr(ppos, ptag_end - ppos + 1));
            const std::size_t pclose = inner.find(kParamClose, ptag_end + 1);
            if (!key_opt || pclose == std::string_view::npos) break;
            const std::string_view raw_val = inner.substr(ptag_end + 1, pclose - (ptag_end + 1));
            args[*key_opt]                 = decode_atem_param_value(raw_val);
            ppos                           = pclose + kParamClose.size();
        }

        GeneratedToolCall call;
        call.name           = std::move(name);
        call.arguments_json = args.dump(-1, ' ', false, Json::error_handler_t::replace);
        res.calls.push_back(std::move(call));
        ++res.diagnostics.structured_call_count;
        pos = close_pos + kInvokeClose.size();
    }

    return res;
}

}  // namespace glimmerengine::text
