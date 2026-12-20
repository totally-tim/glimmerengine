// glimmerengine-serve: OpenAI-compatible & SGLang-compatible HTTP server for Muse Glimmer 1.5.

#include "serve/server.h"

#include <spdlog/spdlog.h>

#include <csignal>
#include <iostream>
#include <string>

namespace {
glimmerengine::serve::HttpServer* g_server = nullptr;
void handle_signal(int) {
    if (g_server) g_server->stop();
}
}  // namespace

int main(int argc, char** argv) {
    glimmerengine::EngineOptions eopts;
    glimmerengine::serve::ServerOptions sopts;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
            return argv[++i];
        };
        if (a == "--model") eopts.model_dir = next();
        else if (a == "--dflash") eopts.dflash_dir = next();
        else if (a == "--host") sopts.host = next();
        else if (a == "--port") sopts.port = std::stoi(next());
        else if (a == "--model-id") sopts.model_id = next();
        else if (a == "--api-key") sopts.api_key = next();
        else if (a == "--max-context") eopts.max_context = std::stoul(next());
        else if (a == "--max-running") eopts.max_running_requests = std::stoul(next());
        else if (a == "--prefill-chunk") eopts.prefill_chunk = std::stoul(next());
        else if (a == "--kv") {
            const std::string v = next();
            if (v == "bf16") eopts.kv_cache = glimmerengine::KvCacheStorage::BF16;
            else if (v == "fp8") eopts.kv_cache = glimmerengine::KvCacheStorage::Fp8;
            else eopts.kv_cache = glimmerengine::KvCacheStorage::Nvfp4;
        } else if (a == "--spec") {
            const std::string v = next();
            if (v == "none") eopts.speculative.backend = glimmerengine::SpeculativeBackend::None;
            else if (v == "lookup") eopts.speculative.backend = glimmerengine::SpeculativeBackend::Lookup;
            else if (v == "dflash2") eopts.speculative.backend = glimmerengine::SpeculativeBackend::DFlash2;
            else eopts.speculative.backend = glimmerengine::SpeculativeBackend::Auto;
        } else if (a == "--no-tree") eopts.speculative.enable_verify_tree = false;
        else if (a == "--no-lookup") eopts.speculative.enable_lookup_rounds = false;
        else if (a == "--no-graph") eopts.use_cuda_graph = false;
        else if (a == "--no-vision") eopts.enable_vision = false;
        else if (a == "--static-mlp") eopts.use_static_mlp_scales = true;
    }

    if (eopts.model_dir.empty()) {
        std::cerr << "Usage: glimmerengine-serve --model <dir> [--dflash <dir>] [--port 8000] "
                     "[--kv nvfp4|fp8|bf16] [--spec auto|dflash2|lookup|none] [--max-running 16]\n";
        return 1;
    }

    try {
        glimmerengine::Engine engine(std::move(eopts));
        auto ls = engine.load_summary();
        auto ms = engine.memory_summary();
        spdlog::info("Loaded {} ({:.2f}s): target={:.2f} GiB, dflash={:.2f} GiB, vision={:.2f} GiB, "
                     "kv={:.2f} GiB, swa={:.2f} GiB",
                     ls.model_name, ls.load_seconds,
                     double(ms.target_weight_bytes) / double(1ull << 30),
                     double(ms.dflash_weight_bytes) / double(1ull << 30),
                     double(ms.vision_weight_bytes) / double(1ull << 30),
                     double(ms.kv_pool_bytes) / double(1ull << 30),
                     double(ms.swa_pool_bytes) / double(1ull << 30));

        glimmerengine::serve::HttpServer server(engine, std::move(sopts));
        g_server = &server;
        std::signal(SIGINT, handle_signal);
        std::signal(SIGTERM, handle_signal);
        if (!server.bind()) {
            spdlog::error("Failed to bind server");
            return 2;
        }
        server.listen();
        g_server = nullptr;
    } catch (const std::exception& e) {
        spdlog::error("Fatal: {}", e.what());
        return 1;
    }
    return 0;
}
