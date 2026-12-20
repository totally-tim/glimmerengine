// Exact C++20 implementation of Muse Glimmer 1.5 chat_template.jinja.
#include "text/chat_template.h"

#include "core/model_dims.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace glimmerengine::text {
namespace {

using Json = nlohmann::json;

// Exact Python json.dumps(obj, ensure_ascii=False) formatting (", " and ": ") matching Jinja | tojson.
void dump_python_json_impl(const Json& v, std::string& out) {
    if (v.is_null()) {
        out.append("null");
    } else if (v.is_boolean()) {
        out.append(v.get<bool>() ? "true" : "false");
    } else if (v.is_number_integer() || v.is_number_unsigned() || v.is_number_float()) {
        out.append(v.dump());
    } else if (v.is_string()) {
        out.append(v.dump(-1, ' ', false, Json::error_handler_t::replace));
    } else if (v.is_array()) {
        out.push_back('[');
        for (std::size_t i = 0; i < v.size(); ++i) {
            if (i > 0) out.append(", ");
            dump_python_json_impl(v[i], out);
        }
        out.push_back(']');
    } else if (v.is_object()) {
        out.push_back('{');
        bool first = true;
        for (auto it = v.begin(); it != v.end(); ++it) {
            if (!first) out.append(", ");
            first = false;
            out.append(Json(it.key()).dump(-1, ' ', false, Json::error_handler_t::replace));
            out.append(": ");
            dump_python_json_impl(it.value(), out);
        }
        out.push_back('}');
    }
}

std::string dump_python_json(const Json& v) {
    std::string out;
    dump_python_json_impl(v, out);
    return out;
}

std::string replace_all(std::string s, std::string_view from, std::string_view to) {
    if (from.empty()) return s;
    std::size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
    return s;
}

// Jinja macro esc(value): break "<|", "<image>", "<video>" in user-supplied text.
std::string esc_text(std::string_view value) {
    std::string s(value);
    s = replace_all(std::move(s), "<|", "< |");
    s = replace_all(std::move(s), "<image>", "< image>");
    s = replace_all(std::move(s), "<video>", "< video>");
    return s;
}

std::string esc_header(std::string_view value) {
    std::string s = esc_text(value);
    s             = replace_all(std::move(s), "\r", " ");
    s             = replace_all(std::move(s), "\n", " ");
    return s;
}

std::string esc_attr(std::string_view value) {
    std::string s = esc_header(value);
    s             = replace_all(std::move(s), "&", "&amp;");
    s             = replace_all(std::move(s), "\"", "&quot;");
    s             = replace_all(std::move(s), "'", "&#39;");
    s             = replace_all(std::move(s), "<", "&lt;");
    s             = replace_all(std::move(s), ">", "&gt;");
    return s;
}

std::string to_lower_ascii(std::string_view s) {
    std::string out(s);
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return out;
}

std::string utc_today_ymd() {
    const std::time_t now = std::time(nullptr);
    std::tm tm_utc{};
    gmtime_r(&now, &tm_utc);
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02d",
                  tm_utc.tm_year + 1900, tm_utc.tm_mon + 1, tm_utc.tm_mday);
    return std::string(buf);
}

std::string render_content_str(const ChatMessage& msg) {
    if (!msg.parts.empty()) {
        std::string out;
        for (const auto& part : msg.parts) {
            if (part.kind == MessagePart::Kind::ImageUrl) {
                out.append("<|patch|>");
            } else {
                out.append(esc_text(part.text));
            }
        }
        return out;
    }
    return esc_text(msg.content);
}

std::string render_atem_call(const ToolCall& tc) {
    Json args = Json::object();
    if (!tc.arguments_json.empty()) {
        try {
            args = Json::parse(tc.arguments_json);
        } catch (const Json::exception&) {
            throw RequestError(RequestErrorKind::InvalidRequest,
                               "tool_call arguments must be a valid JSON object");
        }
        if (!args.is_object()) {
            throw RequestError(RequestErrorKind::InvalidRequest,
                               "tool_call arguments must be a JSON object");
        }
    }
    std::string out;
    out.append("<atem:function_calls>\n<atem:invoke name=\"");
    out.append(esc_attr(tc.name));
    out.append("\">\n");
    for (auto it = args.begin(); it != args.end(); ++it) {
        out.append("<atem:parameter name=\"");
        out.append(esc_attr(it.key()));
        out.append("\">");
        const Json& v = it.value();
        if (v.is_boolean()) {
            out.append(v.get<bool>() ? "true" : "false");
        } else if (v.is_null()) {
            out.append("null");
        } else if (v.is_object() || v.is_array()) {
            out.append(esc_text(dump_python_json(v)));
        } else if (v.is_string()) {
            out.append(esc_text(v.get<std::string>()));
        } else {
            out.append(esc_text(v.dump()));
        }
        out.append("</atem:parameter>\n");
    }
    out.append("</atem:invoke>\n</atem:function_calls>");
    return out;
}

std::string fn_line(const std::string& name, const Json& fn, bool deferred) {
    std::string desc;
    if (fn.contains("description") && fn["description"].is_string()) {
        desc = fn["description"].get<std::string>();
    }
    if (deferred) {
        const std::string d =
            (desc.empty() ? std::string{} : desc + " ") + "[deferred: use tool_search to load full schema]";
        return "\n{\"name\": " + esc_text(dump_python_json(Json(name))) +
               ", \"description\": " + esc_text(dump_python_json(Json(d))) +
               ", \"defer_loading\": true}";
    }
    Json p = Json::object();
    if (fn.contains("parameters") && fn["parameters"].is_object()) {
        p = fn["parameters"];
    }
    std::string p_str;
    if (p.empty()) {
        p_str = "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}";
    } else if (!p.contains("additionalProperties")) {
        std::string dumped = dump_python_json(p);
        if (!dumped.empty() && dumped.back() == '}') dumped.pop_back();
        p_str = dumped + ", \"additionalProperties\": false}";
    } else {
        p_str = dump_python_json(p);
    }
    return "\n{\"name\": " + esc_text(dump_python_json(Json(name))) +
           ", \"description\": " + esc_text(dump_python_json(Json(desc))) +
           ", \"parameters\": " + esc_text(p_str) + "}";
}

std::string render_tool_defs(const std::vector<Json>& parsed_tools) {
    std::string out;
    out.append("In this environment you have access to a set of tools you can use to answer the user's question.\n\n");
    out.append("You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n");
    out.append("<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n");
    out.append("String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n");
    out.append("Here are the functions available in JSONSchema format:\n");

    std::string meta;
    std::string fns;
    bool loose = false;

    for (const Json& tool : parsed_tools) {
        if (tool.contains("type") && tool["type"].is_string() && tool["type"] == "namespace") {
            const bool ns_deferred = tool.value("defer_loading", false);
            std::string ns_desc    = tool.contains("description") && tool["description"].is_string()
                                         ? tool["description"].get<std::string>()
                                         : std::string{};
            if (ns_deferred) {
                ns_desc = (ns_desc.empty() ? std::string{} : ns_desc + " ") +
                          "[deferred: use tool_search to discover functions]";
            }
            const std::string ns_name = tool.value("name", std::string{});
            meta += "\n{\"name\": " + esc_text(dump_python_json(Json(ns_name))) +
                    ", \"description\": " + esc_text(dump_python_json(Json(ns_desc))) +
                    (ns_deferred ? ", \"has_deferred_functions\": true}" : "}");
            if (tool.contains("tools") && tool["tools"].is_array()) {
                for (const Json& m : tool["tools"]) {
                    const Json& mfn = m.contains("function") ? m["function"] : m;
                    const bool def  = ns_deferred || mfn.value("defer_loading", false);
                    fns += fn_line(ns_name + "." + mfn.value("name", std::string{}), mfn, def);
                }
            }
        } else {
            const Json& fn = tool.contains("function") ? tool["function"] : tool;
            if (!loose) {
                meta += "\n{\"name\": \"\", \"description\": \"\"}";
                loose = true;
            }
            fns += fn_line(fn.value("name", std::string{}), fn, fn.value("defer_loading", false));
        }
    }

    out.append("// Tool metadata");
    out.append(meta);
    out.append("\n// Function schemas");
    out.append(fns);
    out.append("\n\n");
    out.append("Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n");
    out.append("(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n");
    out.append("to=example_tool_name_1.example_function_name_1\n\n");
    out.append("<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n");
    out.append("<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n");
    out.append("</atem:invoke>\n</atem:function_calls>\n\n");
    out.append("to=example_tool_name_2.example_function_name_2\n\n");
    out.append("<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n");
    out.append("<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n");
    out.append("<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n");
    out.append("</atem:invoke>\n</atem:function_calls>\n\n");
    out.append("Tool Use Constraints:\n");
    out.append("You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.");
    return out;
}

std::string render_valid_recipients(const std::vector<Json>& parsed_tools) {
    std::vector<std::string> recipients;
    std::string out;
    out.append("Use the appropriate recipient for each message:\n\n");
    recipients.push_back("\"self\"");
    out.append("- \"self\": private reasoning and tool planning.\n");
    recipients.push_back("\"commentary\"");
    out.append("- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n");

    if (!parsed_tools.empty()) {
        std::set<std::string> names;
        std::string first_fn;
        for (const Json& tool : parsed_tools) {
            if (tool.contains("type") && tool["type"].is_string() && tool["type"] == "namespace") {
                names.insert(tool.value("name", std::string{}) + ".*");
            } else if (first_fn.empty()) {
                const Json& fn = tool.contains("function") ? tool["function"] : tool;
                first_fn       = fn.value("name", std::string{});
                names.insert("[func_name] (e.g., " + first_fn + ")");
            }
        }
        for (const auto& name : names) {
            recipients.push_back("\"" + esc_header(name) + "\"");
        }
        out.append("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }
    recipients.push_back("\"user\"");
    out.append("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n");
    out.append("\n# Valid recipients: ");
    for (std::size_t i = 0; i < recipients.size(); ++i) {
        if (i > 0) out.append(", ");
        out.append(recipients[i]);
    }
    out.push_back('.');
    return out;
}

std::string resolve_tool_name(const ChatMessage& msg, const std::vector<ChatMessage>& all_messages) {
    if (!msg.name.empty()) return msg.name;
    if (!msg.tool_call_id.empty()) {
        for (const auto& m : all_messages) {
            for (const auto& tc : m.tool_calls) {
                if (tc.id == msg.tool_call_id && !tc.name.empty()) {
                    return tc.name;
                }
            }
        }
        return msg.tool_call_id;
    }
    throw RequestError(RequestErrorKind::InvalidRequest,
                       "tool message has no name and no matching tool_call_id");
}

}  // namespace

void check_preparation_control(const PreparationControl& control, std::string_view stage) {
    if (control.cancellation.requested()) {
        throw RequestError(RequestErrorKind::Cancelled,
                           "request cancelled during " + std::string(stage));
    }
    if (control.deadline != std::chrono::steady_clock::time_point{} &&
        std::chrono::steady_clock::now() >= control.deadline) {
        throw RequestError(RequestErrorKind::QueueTimeout,
                           "request deadline exceeded during " + std::string(stage));
    }
}

std::string render_glimmer_chat_template(const std::vector<ChatMessage>& messages,
                                         const ChatEncodeOptions& options) {
    std::vector<Json> parsed_tools;
    parsed_tools.reserve(options.tool_jsons.size());
    for (const auto& tj : options.tool_jsons) {
        try {
            parsed_tools.push_back(Json::parse(tj));
        } catch (const Json::exception& e) {
            throw RequestError(RequestErrorKind::InvalidRequest,
                               std::string("malformed tool JSON: ") + e.what());
        }
    }

    const ReasoningEffort effort = options.reasoning_effort.value_or(ReasoningEffort::XHigh);
    const std::string today      = options.current_date.value_or(utc_today_ymd());

    std::string instructions;
    std::size_t rest_begin = 0;
    if (!messages.empty() &&
        (messages[0].role == ChatRole::System || messages[0].role == ChatRole::Developer)) {
        instructions = render_content_str(messages[0]);
        instructions = replace_all(std::move(instructions), "Reasoning effort", "Reasoning strength");
        instructions = replace_all(std::move(instructions), "Reasoning Effort", "Reasoning Strength");
        instructions = replace_all(std::move(instructions), "reasoning effort", "reasoning strength");
        instructions = replace_all(std::move(instructions), "REASONING EFFORT", "REASONING STRENGTH");
        rest_begin   = 1;
    }

    std::vector<std::string> sys_parts;
    sys_parts.push_back("You are an open source large language model trained by Meta Superintelligence Labs");
    sys_parts.push_back("Knowledge cutoff: 2026-02-28.");
    if (!today.empty()) {
        sys_parts.push_back("Current date: " + today + ".");
    }
    if (!instructions.empty()) {
        sys_parts.push_back(instructions);
    }
    if (!parsed_tools.empty()) {
        sys_parts.push_back(render_tool_defs(parsed_tools));
    }
    if (options.response_format.type == ResponseFormatType::JsonSchema &&
        !options.response_format.schema_json.empty()) {
        try {
            const Json schema = Json::parse(options.response_format.schema_json);
            if (schema.is_object()) {
                sys_parts.push_back(
                    "In your final response to the user's latest message the output must adhere to the following json schema: " +
                    esc_text(dump_python_json(schema)));
            }
        } catch (const Json::exception&) {
            // Schema validation occurs in structured_output.
        }
    }
    if (to_lower_ascii(instructions).find("reasoning strength:") == std::string::npos) {
        sys_parts.push_back("Reasoning strength: " +
                            std::to_string(reasoning_strength_value(effort)) + ".");
    }
    sys_parts.push_back(render_valid_recipients(parsed_tools));

    std::string out;
    out.reserve(4096);
    out.append("<|begin_of_text|><|start|>system<|message|>");
    for (std::size_t i = 0; i < sys_parts.size(); ++i) {
        if (i > 0) out.append("\n\n");
        out.append(sys_parts[i]);
    }
    out.append("<|eot|>");

    for (std::size_t idx = rest_begin; idx < messages.size(); ++idx) {
        const auto& msg      = messages[idx];
        const bool is_last   = (idx + 1 == messages.size());
        const bool same_next = (!is_last && messages[idx + 1].role == msg.role);
        const char* end_tok  = same_next ? "<|eom|>" : "<|eot|>";

        switch (msg.role) {
        case ChatRole::System:
            out.append("<|start|>system<|message|>");
            out.append(render_content_str(msg));
            out.append("<|eot|>");
            break;
        case ChatRole::Developer:
            out.append("<|start|>developer<|message|>");
            out.append(render_content_str(msg));
            out.append("<|eot|>");
            break;
        case ChatRole::User:
            out.append("<|start|>user<|message|>");
            out.append(render_content_str(msg));
            out.append("<|eot|>");
            break;
        case ChatRole::Tool: {
            const std::string tname = resolve_tool_name(msg, messages);
            out.append("<|start|>tool ");
            out.append(esc_header(tname));
            out.append("<|message|><tool_output name=\"");
            out.append(esc_attr(tname));
            out.append("\">\n");
            out.append(render_content_str(msg));
            out.append("\n</tool_output><|eot|>");
            break;
        }
        case ChatRole::Assistant: {
            if (!msg.reasoning_content.empty()) {
                out.append("<|start|>assistant to=self<|message|>");
                out.append(esc_text(msg.reasoning_content));
                out.append("<|eom|>");
            }
            const std::string body = render_content_str(msg);
            if (!msg.tool_calls.empty()) {
                if (!body.empty()) {
                    out.append("<|start|>assistant to=commentary<|message|>");
                    out.append(body);
                    out.append("<|eom|>");
                }
                for (std::size_t ti = 0; ti < msg.tool_calls.size(); ++ti) {
                    const auto& tc = msg.tool_calls[ti];
                    out.append("<|start|>assistant to=");
                    out.append(esc_header(tc.name));
                    out.append("<|message|>");
                    out.append(render_atem_call(tc));
                    out.append((ti + 1 == msg.tool_calls.size()) ? end_tok : "<|eom|>");
                }
            } else if (!body.empty() || msg.reasoning_content.empty()) {
                out.append("<|start|>assistant to=user<|message|>");
                out.append(body);
                out.append("<|eot|>");
            }
            break;
        }
        }
    }

    if (options.add_generation_prompt) {
        out.append("<|start|>assistant");
    }
    return out;
}

EncodedChat encode_glimmer_chat(const Tokenizer& tokenizer,
                                const std::vector<ChatMessage>& messages,
                                const ChatEncodeOptions& options,
                                const PreparationControl& control) {
    check_preparation_control(control, "render");
    EncodedChat encoded;
    encoded.rendered = render_glimmer_chat_template(messages, options);

    // Collect and process all image URLs in message order.
    std::vector<ProcessedImage> processed_images;
    for (const auto& msg : messages) {
        for (const auto& part : msg.parts) {
            if (part.kind == MessagePart::Kind::ImageUrl) {
                check_preparation_control(control, "image");
                processed_images.push_back(process_image_url(part.image_url));
            }
        }
    }

    check_preparation_control(control, "tokenize");
    const std::vector<TokenId> raw_ids = tokenizer.encode(encoded.rendered, /*parse_special=*/true);

    if (processed_images.empty()) {
        encoded.token_ids = std::move(raw_ids);
        return encoded;
    }

    // Expand each <|patch|> placeholder token (200092) into num_image_tokens() copies.
    encoded.token_ids.reserve(raw_ids.size() + processed_images.size() * 1024u);
    std::size_t img_idx = 0;
    for (const TokenId id : raw_ids) {
        if (id == dims::kTokPatch && img_idx < processed_images.size()) {
            const auto& img      = processed_images[img_idx];
            const auto n_tokens  = img.num_image_tokens();
            const auto start_off = static_cast<std::int32_t>(encoded.token_ids.size());
            encoded.token_ids.insert(encoded.token_ids.end(),
                                     static_cast<std::size_t>(n_tokens), dims::kTokPatch);
            EncodedImagePlacement placement;
            placement.image        = std::move(processed_images[img_idx]);
            placement.token_offset = start_off;
            placement.token_count  = n_tokens;
            encoded.images.push_back(std::move(placement));
            encoded.image_tokens += static_cast<std::uint32_t>(n_tokens);
            ++img_idx;
        } else {
            encoded.token_ids.push_back(id);
        }
    }
    if (img_idx != processed_images.size()) {
        throw RequestError(RequestErrorKind::InvalidRequest,
                           "Muse Glimmer image placeholder count mismatch");
    }
    return encoded;
}

}  // namespace glimmerengine::text
