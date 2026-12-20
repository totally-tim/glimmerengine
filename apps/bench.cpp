// glimmerengine-bench: throughput, latency, concurrency, long-context & prefix-cache benchmark.

#include <glimmerengine/engine.h>

#include <nlohmann/json.hpp>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

#include <chrono>
#include <future>
#include <iostream>
#include <string>
#include <vector>

using namespace glimmerengine;

int main(int argc, char** argv) {
    spdlog::set_default_logger(spdlog::stderr_color_mt("glimmerengine-bench"));
    EngineOptions opts;
    std::uint32_t gen_tokens   = 256;
    std::uint32_t concurrency  = 1;
    std::uint32_t repeat_words = 0;  // synthetic prompt padding for long-context sweeps
    float temperature          = 0.0f;
    std::string prompt_text    = "Write a clean C++20 implementation of an LRU cache with O(1) get and put, "
                                 "including detailed edge case handling and a brief complexity analysis.";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
            return argv[++i];
        };
        if (a == "--model") opts.model_dir = next();
        else if (a == "--dflash") opts.dflash_dir = next();
        else if (a == "--gen") gen_tokens = std::stoul(next());
        else if (a == "--concurrency") concurrency = std::stoul(next());
        else if (a == "--repeat-words") repeat_words = std::stoul(next());
        else if (a == "--temp") temperature = std::stof(next());
        else if (a == "--prompt") prompt_text = next();
        else if (a == "--max-context") opts.max_context = std::stoul(next());
        else if (a == "--kv") {
            const std::string v = next();
            if (v == "bf16") opts.kv_cache = KvCacheStorage::BF16;
            else if (v == "fp8") opts.kv_cache = KvCacheStorage::Fp8;
            else opts.kv_cache = KvCacheStorage::Nvfp4;
        } else if (a == "--spec") {
            const std::string v = next();
            if (v == "none") opts.speculative.backend = SpeculativeBackend::None;
            else if (v == "lookup") opts.speculative.backend = SpeculativeBackend::Lookup;
            else if (v == "dflash2") opts.speculative.backend = SpeculativeBackend::DFlash2;
            else opts.speculative.backend = SpeculativeBackend::Auto;
        } else if (a == "--no-tree") opts.speculative.enable_verify_tree = false;
        else if (a == "--no-lookup") opts.speculative.enable_lookup_rounds = false;
        else if (a == "--no-graph") opts.use_cuda_graph = false;
        else if (a == "--no-vision") opts.enable_vision = false;
        else if (a == "--static-mlp") opts.use_static_mlp_scales = true;
    }

    if (opts.model_dir.empty()) {
        std::cerr << "Usage: glimmerengine-bench --model <dir> [--gen 256] [--concurrency 1] "
                     "[--kv nvfp4|fp8|bf16] [--spec auto|dflash2|lookup|none] [--temp 0.0]\n";
        return 1;
    }

    opts.max_running_requests = std::max<std::uint32_t>(concurrency, 1u);
    Engine engine(std::move(opts));

    std::string full_prompt = prompt_text;
    if (repeat_words > 0) {
        std::string pad;
        pad.reserve(repeat_words * 6);
        for (std::uint32_t i = 0; i < repeat_words; ++i) {
            pad += "word" + std::to_string(i % 997) + " ";
        }
        full_prompt = pad + "\n\nNow answer concisely: " + prompt_text;
    }

    // Warmup 1 short generation
    {
        PromptInput wp;
        wp.messages.push_back({ChatRole::User, "", "Hi", {}, "", {}, ""});
        wp.options.reasoning_effort = ReasoningEffort::Low;
        RequestOptions ro;
        ro.execution.requested_output_tokens = 16;
        ro.execution.sampling.temperature    = 0.0f;
        ro.execution.allow_prefix_reuse      = false;
        (void)engine.generate(engine.prepare(std::move(wp)), ro);
    }

    std::vector<std::future<GenerationResult>> futs;
    futs.reserve(concurrency);
    const auto t0 = std::chrono::steady_clock::now();
    for (std::uint32_t c = 0; c < concurrency; ++c) {
        futs.push_back(std::async(std::launch::async, [&, c]() {
            PromptInput pi;
            std::string p = full_prompt;
            if (concurrency > 1) p = "[Session " + std::to_string(c) + "] " + p;
            pi.messages.push_back({ChatRole::User, "", p, {}, "", {}, ""});
            pi.options.reasoning_effort = ReasoningEffort::Low;
            RequestOptions ro;
            ro.execution.requested_output_tokens = gen_tokens;
            ro.execution.sampling.temperature    = temperature;
            ro.execution.sampling.seed           = 1000ull + c;
            ro.execution.allow_prefix_reuse      = false;
            return engine.generate(engine.prepare(std::move(pi)), ro);
        }));
    }

    std::uint64_t total_prompt = 0, total_gen = 0;
    std::uint64_t total_df_rounds = 0, total_df_acc = 0, total_tree_rounds = 0;
    std::uint64_t total_lk_rounds = 0, total_lk_acc = 0;
    double sum_ttft = 0.0, sum_prefill = 0.0, sum_decode = 0.0, max_decode = 0.0;
    for (auto& f : futs) {
        auto r = f.get();
        total_prompt += r.prompt.prompt_tokens;
        total_gen += r.generated_token_ids.size();
        total_df_rounds += r.speculative.dflash_rounds;
        total_df_acc += r.speculative.dflash_accepted;
        total_tree_rounds += r.speculative.tree_rounds;
        total_lk_rounds += r.speculative.lookup_rounds;
        total_lk_acc += r.speculative.lookup_accepted;
        sum_ttft += r.timings.first_token_seconds;
        sum_prefill += r.timings.prefill_seconds;
        sum_decode += r.timings.decode_seconds;
        max_decode = std::max(max_decode, r.timings.decode_seconds);
    }
    const auto t1     = std::chrono::steady_clock::now();
    const double wall = std::chrono::duration<double>(t1 - t0).count();
    const auto rt     = engine.runtime_stats();

    const nlohmann::json summary{
        {"concurrency", concurrency},
        {"prompt_tokens_total", total_prompt},
        {"generated_tokens_total", total_gen},
        {"wall_seconds", wall},
        {"e2e_aggregate_tok_s", wall > 0 ? double(total_gen) / wall : 0.0},
        {"decode_aggregate_tok_s", max_decode > 0 ? double(total_gen) / max_decode : 0.0},
        {"per_req_decode_tok_s", sum_decode > 0 ? double(total_gen) / sum_decode : 0.0},
        {"avg_ttft_ms", (sum_ttft / double(concurrency)) * 1e3},
        {"prefill_tok_s", sum_prefill > 0 ? double(total_prompt) / sum_prefill : 0.0},
        {"dflash_rounds", total_df_rounds},
        {"dflash_tree_rounds", total_tree_rounds},
        {"dflash_mean_accept_len",
         total_df_rounds > 0 ? (1.0 + double(total_df_acc) / double(total_df_rounds)) : 1.0},
        {"lookup_rounds", total_lk_rounds},
        {"lookup_mean_accept_len",
         total_lk_rounds > 0 ? (1.0 + double(total_lk_acc) / double(total_lk_rounds)) : 1.0},
        {"max_kv_tokens", rt.max_kv_tokens},
        {"kv_cache_memory_gb", rt.kv_cache_memory_gb},
    };
    std::cout << summary.dump(2) << "\n";
    return 0;
}
