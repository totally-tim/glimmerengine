#include "serve/server.h"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <locale>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace glimmerengine::serve {
namespace {

using json = nlohmann::json;

std::int64_t unix_now() {
    return std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

double sanitize(double v) noexcept { return std::isfinite(v) ? v : 0.0; }

void write_error(httplib::Response& res, int status, std::string_view type,
                 std::string_view message) {
    res.status = status;
    res.set_content(
        json{{"error", {{"type", type}, {"message", message}, {"code", status}}}}.dump(),
        "application/json");
}

std::string finish_reason_openai(FinishReason r, bool has_tool_calls) {
    if (has_tool_calls) return "tool_calls";
    switch (r) {
    case FinishReason::OutputLimit:
    case FinishReason::ContextCapacity: return "length";
    case FinishReason::StopToken:
    case FinishReason::StopString:      return "stop";
    case FinishReason::Cancelled:       return "cancelled";
    case FinishReason::None:            return "stop";
    }
    return "stop";
}

ChatRole parse_role(std::string_view r) {
    if (r == "system") return ChatRole::System;
    if (r == "developer") return ChatRole::Developer;
    if (r == "user") return ChatRole::User;
    if (r == "assistant") return ChatRole::Assistant;
    if (r == "tool") return ChatRole::Tool;
    throw RequestError(RequestErrorKind::InvalidRequest,
                       "unsupported message role: " + std::string(r));
}

struct ParsedChatRequest {
    PromptInput prompt;
    RequestOptions req_opts;
    bool stream = false;
    bool include_usage = false;
};

ParsedChatRequest parse_chat_request(const json& body, std::uint32_t default_max_tokens) {
    if (!body.is_object() || !body.contains("messages") || !body["messages"].is_array()) {
        throw RequestError(RequestErrorKind::InvalidRequest, "missing 'messages' array");
    }

    ParsedChatRequest out;
    out.stream = body.value("stream", false);
    if (body.contains("stream_options") && body["stream_options"].is_object()) {
        out.include_usage = body["stream_options"].value("include_usage", false);
    }

    // Parse messages (including multimodal content arrays and tool calls)
    for (const auto& jm : body["messages"]) {
        ChatMessage m;
        m.role = parse_role(jm.value("role", "user"));
        if (jm.contains("name") && jm["name"].is_string()) m.name = jm["name"].get<std::string>();
        if (jm.contains("tool_call_id") && jm["tool_call_id"].is_string()) {
            m.tool_call_id = jm["tool_call_id"].get<std::string>();
        }
        if (jm.contains("reasoning_content") && jm["reasoning_content"].is_string()) {
            m.reasoning_content = jm["reasoning_content"].get<std::string>();
        }
        if (jm.contains("content")) {
            const auto& c = jm["content"];
            if (c.is_string()) {
                m.content = c.get<std::string>();
            } else if (c.is_array()) {
                for (const auto& p : c) {
                    if (!p.is_object()) continue;
                    const std::string ptype = p.value("type", "");
                    if (ptype == "text" && p.contains("text") && p["text"].is_string()) {
                        MessagePart mp;
                        mp.kind = MessagePart::Kind::Text;
                        mp.text = p["text"].get<std::string>();
                        m.parts.push_back(std::move(mp));
                    } else if (ptype == "image_url" && p.contains("image_url")) {
                        MessagePart mp;
                        mp.kind = MessagePart::Kind::ImageUrl;
                        if (p["image_url"].is_string()) {
                            mp.image_url = p["image_url"].get<std::string>();
                        } else if (p["image_url"].is_object() && p["image_url"].contains("url")) {
                            mp.image_url = p["image_url"]["url"].get<std::string>();
                        }
                        m.parts.push_back(std::move(mp));
                    }
                }
            }
        }
        if (jm.contains("tool_calls") && jm["tool_calls"].is_array()) {
            for (const auto& tc : jm["tool_calls"]) {
                ToolCall call;
                call.id = tc.value("id", "");
                if (tc.contains("function") && tc["function"].is_object()) {
                    call.name = tc["function"].value("name", "");
                    if (tc["function"].contains("arguments")) {
                        const auto& a = tc["function"]["arguments"];
                        call.arguments_json = a.is_string() ? a.get<std::string>() : a.dump();
                    }
                }
                m.tool_calls.push_back(std::move(call));
            }
        }
        out.prompt.messages.push_back(std::move(m));
    }

    // Reasoning effort
    if (body.contains("reasoning_effort") && body["reasoning_effort"].is_string()) {
        if (auto eff = parse_reasoning_effort(body["reasoning_effort"].get<std::string>())) {
            out.prompt.options.reasoning_effort = *eff;
        }
    }

    // Tools
    if (body.contains("tools") && body["tools"].is_array()) {
        for (const auto& t : body["tools"]) {
            out.prompt.options.tool_jsons.push_back(t.dump());
        }
    }
    if (body.contains("tool_choice")) {
        const auto& tc = body["tool_choice"];
        if (tc.is_string() && tc.get<std::string>() == "required") {
            out.req_opts.output.require_tool_call = true;
        } else if (tc.is_object() && tc.contains("function") && tc["function"].is_object()) {
            out.req_opts.output.require_tool_call = true;
            out.req_opts.output.forced_tool_name  = tc["function"].value("name", "");
        }
    }

    // Response format (json_object / json_schema)
    if (body.contains("response_format") && body["response_format"].is_object()) {
        const auto& rf        = body["response_format"];
        const std::string rft = rf.value("type", "text");
        if (rft == "json_object") {
            out.req_opts.execution.response_format.type = ResponseFormatType::JsonObject;
        } else if (rft == "json_schema" && rf.contains("json_schema") && rf["json_schema"].is_object()) {
            out.req_opts.execution.response_format.type = ResponseFormatType::JsonSchema;
            out.req_opts.execution.response_format.name = rf["json_schema"].value("name", "");
            if (rf["json_schema"].contains("schema")) {
                out.req_opts.execution.response_format.schema_json =
                    rf["json_schema"]["schema"].dump();
            }
            out.req_opts.execution.response_format.strict = rf["json_schema"].value("strict", true);
        }
        out.prompt.options.response_format = out.req_opts.execution.response_format;
    }

    // Sampling & limits
    auto& s = out.req_opts.execution.sampling;
    if (body.contains("temperature") && body["temperature"].is_number()) {
        s.temperature = body["temperature"].get<float>();
    }
    if (body.contains("top_p") && body["top_p"].is_number()) {
        s.top_p = body["top_p"].get<float>();
    }
    if (body.contains("top_k") && body["top_k"].is_number_integer()) {
        s.top_k = body["top_k"].get<std::int32_t>();
    }
    if (body.contains("min_p") && body["min_p"].is_number()) {
        s.min_p = body["min_p"].get<float>();
    }
    if (body.contains("presence_penalty") && body["presence_penalty"].is_number()) {
        s.presence_penalty = body["presence_penalty"].get<float>();
    }
    if (body.contains("frequency_penalty") && body["frequency_penalty"].is_number()) {
        s.frequency_penalty = body["frequency_penalty"].get<float>();
    }
    if (body.contains("repetition_penalty") && body["repetition_penalty"].is_number()) {
        s.repetition_penalty = body["repetition_penalty"].get<float>();
    }
    if (body.contains("seed") && body["seed"].is_number_integer()) {
        s.seed = body["seed"].get<std::uint64_t>();
    }

    std::uint32_t max_tok = default_max_tokens;
    if (body.contains("max_completion_tokens") && body["max_completion_tokens"].is_number_integer()) {
        max_tok = std::max<std::int64_t>(1, body["max_completion_tokens"].get<std::int64_t>());
    } else if (body.contains("max_tokens") && body["max_tokens"].is_number_integer()) {
        max_tok = std::max<std::int64_t>(1, body["max_tokens"].get<std::int64_t>());
    }
    out.req_opts.execution.requested_output_tokens = max_tok;

    if (body.contains("stop")) {
        if (body["stop"].is_string()) {
            out.req_opts.stop.strings.push_back({body["stop"].get<std::string>()});
        } else if (body["stop"].is_array()) {
            for (const auto& sv : body["stop"]) {
                if (sv.is_string()) out.req_opts.stop.strings.push_back({sv.get<std::string>()});
            }
        }
    }

    return out;
}

}  // namespace

HttpServer::HttpServer(Engine& engine, ServerOptions opts)
    : engine_(engine), opts_(std::move(opts)) {
    server_.set_tcp_nodelay(true);
    server_.set_payload_max_length(opts_.max_request_bytes);
    register_routes();
}

HttpServer::~HttpServer() { stop(); }

void HttpServer::register_routes() {
    if (opts_.enable_cors) {
        server_.set_default_headers({
            {"Access-Control-Allow-Origin", "*"},
            {"Access-Control-Allow-Headers", "Authorization, Content-Type"},
            {"Access-Control-Allow-Methods", "GET, POST, OPTIONS"},
        });
        server_.Options(R"(.*)", [](const httplib::Request&, httplib::Response& res) {
            res.status = 204;
        });
    }

    server_.set_pre_routing_handler([this](const httplib::Request& req, httplib::Response& res) {
        if (opts_.api_key.empty() || req.method == "OPTIONS" ||
            req.path == "/health" || req.path == "/metrics" ||
            req.path == "/get_server_info" || req.path == "/get_model_info" ||
            req.path == "/get_load") {
            return httplib::Server::HandlerResponse::Unhandled;
        }
        const std::string auth = req.get_header_value("Authorization");
        if (auth != "Bearer " + opts_.api_key) {
            write_error(res, 401, "invalid_request_error", "invalid API key");
            return httplib::Server::HandlerResponse::Handled;
        }
        return httplib::Server::HandlerResponse::Unhandled;
    });

    server_.Get("/health", [this](const httplib::Request& q, httplib::Response& r) { handle_health(q, r); });
    server_.Get("/metrics", [this](const httplib::Request& q, httplib::Response& r) { handle_metrics(q, r); });
    server_.Get("/get_server_info", [this](const httplib::Request& q, httplib::Response& r) { handle_server_info(q, r); });
    server_.Get("/get_model_info", [this](const httplib::Request& q, httplib::Response& r) { handle_model_info(q, r); });
    server_.Get("/get_load", [this](const httplib::Request& q, httplib::Response& r) { handle_get_load(q, r); });
    server_.Get("/v1/models", [this](const httplib::Request& q, httplib::Response& r) { handle_models(q, r); });
    server_.Post("/tokenize", [this](const httplib::Request& q, httplib::Response& r) { handle_tokenize(q, r); });
    server_.Post("/v1/tokenize", [this](const httplib::Request& q, httplib::Response& r) { handle_tokenize(q, r); });
    server_.Post("/v1/chat/completions", [this](const httplib::Request& q, httplib::Response& r) { handle_chat_completions(q, r); });
}

void HttpServer::handle_health(const httplib::Request&, httplib::Response& res) {
    const bool ok = engine_.is_available();
    res.status    = ok ? 200 : 503;
    res.set_content(json{{"status", ok ? "ok" : "unavailable"}}.dump(), "application/json");
}

void HttpServer::handle_models(const httplib::Request&, httplib::Response& res) {
    const auto now = unix_now();
    res.set_content(
        json{{"object", "list"},
             {"data",
              json::array({{{"id", opts_.model_id},
                            {"object", "model"},
                            {"created", now},
                            {"owned_by", "glimmerengine"},
                            {"max_model_len", engine_.options().max_context}}})}}
            .dump(),
        "application/json");
}

void HttpServer::handle_server_info(const httplib::Request&, httplib::Response& res) {
    const auto s = engine_.runtime_stats();
    res.set_content(
        json{{"served_model_name", opts_.model_id},
             {"model_path", engine_.options().model_dir.string()},
             {"context_length", engine_.options().max_context},
             {"max_running_requests", s.max_running_requests},
             {"max_queued_requests", engine_.options().max_pending_requests},
             {"max_total_num_tokens", s.max_kv_tokens},
             {"chunked_prefill_size", engine_.options().prefill_chunk},
             {"tp_size", 1},
             {"kv_cache_storage", kv_cache_storage_name(engine_.options().kv_cache)},
             {"enable_session_radix_cache", true},
             {"reasoning_parser", "muse_glimmer"},
             {"tool_call_parser", "atem"},
             {"version", "glimmerengine-sm120a"}}
            .dump(),
        "application/json");
}

void HttpServer::handle_model_info(const httplib::Request&, httplib::Response& res) {
    res.set_content(
        json{{"served_model_name", opts_.model_id},
             {"model_path", engine_.options().model_dir.string()},
             {"is_generation", true}}
            .dump(),
        "application/json");
}

void HttpServer::handle_get_load(const httplib::Request&, httplib::Response& res) {
    const auto s = engine_.runtime_stats();
    const double tok_usage =
        s.max_kv_tokens > 0 ? double(s.used_kv_tokens) / double(s.max_kv_tokens) : 0.0;
    res.set_content(
        json{{"num_reqs", s.running_requests + s.waiting_requests},
             {"num_waiting_reqs", s.waiting_requests},
             {"token_usage", sanitize(tok_usage)}}
            .dump(),
        "application/json");
}

void HttpServer::handle_metrics(const httplib::Request&, httplib::Response& res) {
    const auto s = engine_.runtime_stats();
    const std::uint64_t spec_calls = s.dflash_rounds + s.lookup_rounds;
    const std::uint64_t spec_draft = s.dflash_drafted_tokens + s.lookup_drafted_tokens;
    const std::uint64_t spec_acc   = s.dflash_accepted_tokens + s.lookup_accepted_tokens;
    const double accept_len = spec_calls > 0 ? (1.0 + double(spec_acc) / double(spec_calls)) : 1.0;
    const double accept_rate = spec_draft > 0 ? (double(spec_acc) / double(spec_draft)) : 0.0;
    const double tok_usage =
        s.max_kv_tokens > 0 ? double(s.used_kv_tokens) / double(s.max_kv_tokens) : 0.0;
    const double hit_rate =
        s.total_prompt_tokens > 0 ? double(s.reused_prompt_tokens) / double(s.total_prompt_tokens) : 0.0;

    const std::string lbl = "{model_name=\"" + opts_.model_id + "\"}";
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(10);
    auto u64 = [&](std::string_view n, std::string_view t, std::uint64_t v) {
        out << "# TYPE " << n << ' ' << t << '\n' << n << lbl << ' ' << v << '\n';
    };
    auto f64 = [&](std::string_view n, std::string_view t, double v) {
        out << "# TYPE " << n << ' ' << t << '\n' << n << lbl << ' ' << sanitize(v) << '\n';
    };

    // SGLang-compatible Prometheus gauges/counters
    u64("sglang:generation_tokens_total", "counter", s.committed_decode_tokens);
    u64("sglang:spec_verify_calls_total", "counter", spec_calls);
    f64("sglang:spec_accept_length", "gauge", accept_len);
    f64("sglang:spec_accept_rate", "gauge", accept_rate);
    u64("sglang:num_requests_total", "counter", s.requests);
    u64("sglang:num_running_reqs", "gauge", s.running_requests);
    u64("sglang:num_queue_reqs", "gauge", s.waiting_requests);
    u64("sglang:num_used_tokens", "gauge", s.used_kv_tokens);
    u64("sglang:max_total_num_tokens", "gauge", s.max_kv_tokens);
    f64("sglang:token_usage", "gauge", tok_usage);
    u64("sglang:cached_tokens_total", "counter", s.reused_prompt_tokens);
    f64("sglang:cache_hit_rate", "gauge", hit_rate);
    f64("sglang:kv_cache_memory_usage_gb", "gauge", s.kv_cache_memory_gb);
    u64("sglang:preemptions_total", "counter", s.preemptions_total);

    // Native glimmerengine counters
    u64("glimmerengine_dflash_rounds_total", "counter", s.dflash_rounds);
    u64("glimmerengine_dflash_accepted_tokens_total", "counter", s.dflash_accepted_tokens);
    u64("glimmerengine_lookup_rounds_total", "counter", s.lookup_rounds);
    u64("glimmerengine_snapshot_restores_total", "counter", s.snapshot_restores);
    f64("glimmerengine_prefill_seconds_total", "counter", s.prefill_seconds);
    f64("glimmerengine_decode_seconds_total", "counter", s.decode_seconds);

    res.status = 200;
    res.set_content(out.str(), "text/plain; version=0.0.4; charset=utf-8");
}

void HttpServer::handle_tokenize(const httplib::Request& req, httplib::Response& res) {
    try {
        const auto body = json::parse(req.body);
        if (body.contains("messages") && body["messages"].is_array()) {
            auto parsed = parse_chat_request(body, opts_.default_max_tokens);
            const auto n = engine_.count_tokens(std::move(parsed.prompt));
            res.set_content(json{{"count", n}}.dump(), "application/json");
            return;
        }
        PromptInput pi;
        ChatMessage m;
        m.role    = ChatRole::User;
        m.content = body.value("text", body.value("prompt", ""));
        pi.messages.push_back(std::move(m));
        const auto n = engine_.count_tokens(std::move(pi));
        res.set_content(json{{"count", n}}.dump(), "application/json");
    } catch (const std::exception& e) {
        write_error(res, 400, "invalid_request_error", e.what());
    }
}

void HttpServer::handle_chat_completions(const httplib::Request& req, httplib::Response& res) {
    const std::uint64_t rid = ++req_counter_;
    const std::string cid   = "chatcmpl-" + std::to_string(rid);
    const auto created      = unix_now();

    try {
        const auto body = json::parse(req.body);
        auto parsed     = parse_chat_request(body, opts_.default_max_tokens);
        auto prepared   = engine_.prepare(std::move(parsed.prompt));

        if (!parsed.stream) {
            auto result = engine_.generate(std::move(prepared), std::move(parsed.req_opts));
            json msg{{"role", "assistant"}, {"content", result.content}};
            if (!result.reasoning.empty()) msg["reasoning_content"] = result.reasoning;
            if (!result.tool_calls.empty()) {
                json tcs = json::array();
                for (std::size_t i = 0; i < result.tool_calls.size(); ++i) {
                    tcs.push_back({
                        {"id", "call_" + std::to_string(rid) + "_" + std::to_string(i)},
                        {"type", "function"},
                        {"function",
                         {{"name", result.tool_calls[i].name},
                          {"arguments", result.tool_calls[i].arguments_json}}},
                    });
                }
                msg["tool_calls"] = std::move(tcs);
                if (result.content.empty()) msg["content"] = nullptr;
            }
            const json resp{
                {"id", cid},
                {"object", "chat.completion"},
                {"created", created},
                {"model", opts_.model_id},
                {"choices",
                 json::array({{{"index", 0},
                               {"message", std::move(msg)},
                               {"finish_reason",
                                finish_reason_openai(result.finish_reason,
                                                     !result.tool_calls.empty())}}})},
                {"usage",
                 {{"prompt_tokens", result.prompt.prompt_tokens},
                  {"completion_tokens", result.generated_token_ids.size()},
                  {"total_tokens", result.prompt.prompt_tokens + result.generated_token_ids.size()},
                  {"prompt_tokens_details", {{"cached_tokens", result.reused_prompt_tokens}}},
                  {"completion_tokens_details", {{"reasoning_tokens", result.reasoning_tokens}}}}},
            };
            res.set_content(resp.dump(), "application/json");
            return;
        }

        // Streaming SSE response
        auto handle = std::make_shared<GenerationHandle>(
            engine_.submit(std::move(prepared), std::move(parsed.req_opts),
                           OutputConsumerMode::Streaming));
        const bool include_usage = parsed.include_usage;
        const std::string model_id = opts_.model_id;

        res.set_chunked_content_provider(
            "text/event-stream; charset=utf-8",
            [handle, cid, created, model_id, rid, include_usage](std::size_t,
                                                                 httplib::DataSink& dsink) {
                class SseSink final : public OutputSink {
                public:
                    SseSink(httplib::DataSink& ds, const std::string& cid, std::int64_t created,
                            const std::string& model, GenerationHandle& h)
                        : ds_(ds), cid_(cid), created_(created), model_(model), h_(h) {}
                    void start(GenerationStart) override {
                        send_delta(json{{"role", "assistant"}, {"content", ""}});
                    }
                    void progress(PromptProgress) override {}
                    void timing(GenerationTimingObservation) override {}
                    void publish(OutputDelta d) override {
                        if (d.text.empty()) return;
                        if (d.channel == OutputChannel::Reasoning) {
                            send_delta(json{{"reasoning_content", d.text}});
                        } else {
                            send_delta(json{{"content", d.text}});
                        }
                    }
                    void send_delta(json delta, json finish = nullptr) {
                        const std::string chunk =
                            "data: " +
                            json{{"id", cid_},
                                 {"object", "chat.completion.chunk"},
                                 {"created", created_},
                                 {"model", model_},
                                 {"choices",
                                  json::array({{{"index", 0},
                                                {"delta", std::move(delta)},
                                                {"finish_reason", std::move(finish)}}})}}
                                .dump() +
                            "\n\n";
                        if (!ds_.write(chunk.data(), chunk.size())) {
                            h_.cancel();
                        }
                    }

                private:
                    httplib::DataSink& ds_;
                    std::string cid_;
                    std::int64_t created_;
                    std::string model_;
                    GenerationHandle& h_;
                };

                try {
                    SseSink sink(dsink, cid, created, model_id, *handle);
                    auto result = handle->wait(&sink);

                    if (!result.tool_calls.empty()) {
                        json tcs = json::array();
                        for (std::size_t i = 0; i < result.tool_calls.size(); ++i) {
                            tcs.push_back({
                                {"index", i},
                                {"id", "call_" + std::to_string(rid) + "_" + std::to_string(i)},
                                {"type", "function"},
                                {"function",
                                 {{"name", result.tool_calls[i].name},
                                  {"arguments", result.tool_calls[i].arguments_json}}},
                            });
                        }
                        sink.send_delta(json{{"tool_calls", std::move(tcs)}});
                    }
                    sink.send_delta(json::object(),
                                    finish_reason_openai(result.finish_reason,
                                                         !result.tool_calls.empty()));
                    if (include_usage) {
                        const std::string uchunk =
                            "data: " +
                            json{{"id", cid},
                                 {"object", "chat.completion.chunk"},
                                 {"created", created},
                                 {"model", model_id},
                                 {"choices", json::array()},
                                 {"usage",
                                  {{"prompt_tokens", result.prompt.prompt_tokens},
                                   {"completion_tokens", result.generated_token_ids.size()},
                                   {"total_tokens", result.prompt.prompt_tokens +
                                                        result.generated_token_ids.size()}}}}
                                .dump() +
                            "\n\n";
                        dsink.write(uchunk.data(), uchunk.size());
                    }
                    const std::string done_s = "data: [DONE]\n\n";
                    dsink.write(done_s.data(), done_s.size());
                } catch (...) {
                    handle->cancel();
                }
                dsink.done();
                return false;
            });
    } catch (const RequestError& e) {
        int st = 400;
        if (e.kind() == RequestErrorKind::Overloaded) st = 429;
        else if (e.kind() == RequestErrorKind::Unavailable) st = 503;
        write_error(res, st, "invalid_request_error", e.what());
    } catch (const std::exception& e) {
        write_error(res, 500, "internal_error", e.what());
    }
}

bool HttpServer::bind() { return server_.bind_to_port(opts_.host, opts_.port); }

bool HttpServer::listen() {
    spdlog::info("glimmerengine serving '{}' on http://{}:{}/v1",
                 opts_.model_id, opts_.host, opts_.port);
    return server_.listen_after_bind();
}

void HttpServer::stop() { server_.stop(); }

}  // namespace glimmerengine::serve
