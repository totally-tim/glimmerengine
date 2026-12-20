#pragma once

// OpenAI-compatible & SGLang-compatible HTTP server for Muse Glimmer 1.5.
// Endpoints:
//   POST /v1/chat/completions  (streaming SSE & non-streaming, vision data: URLs, tools,
//                               reasoning_effort, response_format json_object/json_schema)
//   GET  /v1/models, /v1/models/:id
//   POST /tokenize, /v1/tokenize
//   GET  /health, /metrics (SGLang + native Prometheus), /get_server_info, /get_model_info, /get_load

#include <glimmerengine/engine.h>

#include <httplib.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>

namespace glimmerengine::serve {

struct ServerOptions {
    std::string host                = "0.0.0.0";
    int port                        = 8000;
    std::string model_id            = "meta-models/Muse-Glimmer-1.5-30B-NVFP4";
    std::string api_key;
    std::uint32_t default_max_tokens = 2048;
    std::size_t max_request_bytes    = 64u << 20;  // 64 MiB for high-res base64 images
    bool enable_cors                 = true;
};

class HttpServer {
public:
    HttpServer(Engine& engine, ServerOptions opts);
    ~HttpServer();

    bool bind();
    bool listen();
    void stop();

private:
    void register_routes();
    void handle_health(const httplib::Request& req, httplib::Response& res);
    void handle_metrics(const httplib::Request& req, httplib::Response& res);
    void handle_server_info(const httplib::Request& req, httplib::Response& res);
    void handle_model_info(const httplib::Request& req, httplib::Response& res);
    void handle_get_load(const httplib::Request& req, httplib::Response& res);
    void handle_models(const httplib::Request& req, httplib::Response& res);
    void handle_tokenize(const httplib::Request& req, httplib::Response& res);
    void handle_chat_completions(const httplib::Request& req, httplib::Response& res);

    Engine& engine_;
    ServerOptions opts_;
    httplib::Server server_;
    std::atomic<std::uint64_t> req_counter_{0};
};

}  // namespace glimmerengine::serve
