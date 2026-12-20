// glimmerengine-smoke: standalone model-level verification & parity tool (no HTTP server required).
// Supports:
//   --model <dir>          Path to Muse-Glimmer-1.5-30B-NVFP4 checkpoint
//   --dflash <dir>         Optional DFlash-2 assistant directory
//   --prompt <text>        User prompt text (chat-templated unless --raw-tokens)
//   --raw-tokens <csv>     Comma-separated raw token IDs (for exact HF parity comparison)
//   --gen <N>              Number of greedy tokens to generate (default 32)
//   --kv <nvfp4|fp8|bf16>  Global KV storage (default nvfp4)
//   --static-mlp           Use static ModelOpt input_scale for MLP W4A4 (default dynamic QAT)
//   --no-dflash            Disable DFlash-2 check
//   --no-graph             Disable CUDA Graph capture
//   --dump-logits <path>   Dump last prompt token's FP32 logits [202048] to binary file
//   --dump-layer <L> <p>   Stop after layer L and dump last token's hidden BF16->FP32 [6656]
//   --image <path>         Encode image through ViT-G/14 and optionally dump vision embeds

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/dflash/dflash.h"
#include "kernels/head/head.h"
#include "model/config.h"
#include "model/dflash_runner.h"
#include "model/forward.h"
#include "model/state.h"
#include "model/vision_encoder.h"
#include "model/weights.h"
#include "model/workspace.h"
#include "text/frontend.h"

#include <spdlog/spdlog.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace glimmerengine;

namespace {

std::vector<TokenId> parse_csv_tokens(const std::string& s) {
    std::vector<TokenId> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::stoi(item));
    }
    return out;
}

KvCacheStorage parse_kv(const std::string& s) {
    if (s == "bf16") return KvCacheStorage::BF16;
    if (s == "fp8") return KvCacheStorage::Fp8;
    return KvCacheStorage::Nvfp4;
}

}  // namespace

int main(int argc, char** argv) {
    std::filesystem::path model_dir;
    std::filesystem::path dflash_dir;
    std::string prompt_text = "What is 17 * 23? Answer briefly.";
    std::string raw_tokens_csv;
    std::string dump_logits_path;
    std::string dump_layer_path;
    std::string image_path;
    std::string dump_vision_path;
    std::int32_t dump_layer = -1;
    std::int32_t gen_tokens = 32;
    KvCacheStorage kv_mode  = KvCacheStorage::Nvfp4;
    bool static_mlp         = false;
    bool enable_dflash      = true;
    bool use_graph          = true;
    bool check_tree         = false;
    bool check_batch_parity = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
            return argv[++i];
        };
        if (a == "--model") model_dir = next();
        else if (a == "--dflash") dflash_dir = next();
        else if (a == "--prompt") prompt_text = next();
        else if (a == "--raw-tokens") raw_tokens_csv = next();
        else if (a == "--gen") gen_tokens = std::stoi(next());
        else if (a == "--kv") kv_mode = parse_kv(next());
        else if (a == "--static-mlp") static_mlp = true;
        else if (a == "--no-dflash") enable_dflash = false;
        else if (a == "--no-graph") use_graph = false;
        else if (a == "--tree") check_tree = true;
        else if (a == "--check-batch-parity") check_batch_parity = true;
        else if (a == "--dump-logits") dump_logits_path = next();
        else if (a == "--dump-layer") {
            dump_layer      = std::stoi(next());
            dump_layer_path = next();
        } else if (a == "--image") image_path = next();
        else if (a == "--dump-vision") dump_vision_path = next();
    }

    if (model_dir.empty()) {
        std::cerr << "Usage: glimmerengine-smoke --model <dir> [--dflash <dir>] [--prompt <text>] "
                     "[--raw-tokens 1,2,3] [--gen 32] [--kv nvfp4|fp8|bf16] [--dump-logits <bin>]\n";
        return 1;
    }

    CUDA_CHECK(cudaSetDevice(0));
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    auto cfg      = model::ModelConfig::load(model_dir, dflash_dir);
    auto frontend = text::Frontend::load(model_dir);

    const bool load_vis = !image_path.empty() && cfg.vision.present;
    const bool load_df  = enable_dflash && cfg.dflash.present;
    auto weights        = model::LoadedWeights::load(cfg, load_vis, load_df, 8, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // Optional standalone vision encoder test & dump.
    if (load_vis && weights.vision.loaded) {
        std::ifstream f(image_path, std::ios::binary);
        std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(f)),
                                        std::istreambuf_iterator<char>());
        auto img = text::process_image_bytes(bytes.data(), bytes.size());
        model::VisionEncoder venc(cfg.vision, weights.vision);
        const auto vt0 = std::chrono::steady_clock::now();
        auto vbuf      = venc.encode_image(img, stream);
        const auto vt1 = std::chrono::steady_clock::now();
        spdlog::info("ViT-G/14 encoded {}x{} -> {} tokens in {:.2f} ms",
                     img.grid_w * 14, img.grid_h * 14, img.num_image_tokens(),
                     std::chrono::duration<double, std::milli>(vt1 - vt0).count());
        if (!dump_vision_path.empty()) {
            const std::size_t elems = vbuf.bytes / sizeof(__nv_bfloat16);
            std::vector<__nv_bfloat16> hbf(elems);
            vbuf.copy_to_host(hbf.data(), vbuf.bytes);
            std::vector<float> hf(elems);
            for (std::size_t k = 0; k < elems; ++k) hf[k] = __bfloat162float(hbf[k]);
            std::ofstream out(dump_vision_path, std::ios::binary);
            out.write(reinterpret_cast<const char*>(hf.data()), hf.size() * sizeof(float));
            spdlog::info("Dumped {} FP32 vision embedding values to {}", elems, dump_vision_path);
        }
        if (gen_tokens == 0 && dump_logits_path.empty() && dump_layer < 0) return 0;
    }

    // Prepare prompt token IDs.
    std::vector<TokenId> prompt_ids;
    if (!raw_tokens_csv.empty()) {
        prompt_ids = parse_csv_tokens(raw_tokens_csv);
    } else {
        PromptInput pi;
        ChatMessage m;
        m.role    = ChatRole::User;
        m.content = prompt_text;
        pi.messages.push_back(std::move(m));
        pi.options.reasoning_effort = ReasoningEffort::Low;
        auto prep                   = frontend.prepare(std::move(pi));
        prompt_ids                  = std::move(prep.token_ids);
    }
    const std::int32_t P = static_cast<std::int32_t>(prompt_ids.size());
    spdlog::info("Prompt length: {} tokens (first={}, last={})", P, prompt_ids.front(), prompt_ids.back());

    // Allocate compact state & workspace for smoke run.
    EngineOptions eopts;
    eopts.max_running_requests = 1;
    eopts.max_context          = std::max<std::uint32_t>(8192, P + gen_tokens + 256);
    eopts.kv_cache             = kv_mode;
    eopts.swa_checkpoint_slots = 0;

    std::size_t free_vram = 0, total_vram = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
    const std::int32_t max_t = std::max<std::int32_t>(2048, P);
    const std::size_t ws_b   = model::ModelWorkspace::required_bytes(max_t, 32, load_df);
    auto sizing              = model::compute_pool_sizing(eopts, load_df, free_vram, ws_b);
    auto state               = model::ModelState::allocate(sizing, kv_mode, load_df);
    auto ws                  = model::ModelWorkspace::allocate(max_t, 32, load_df);

    // Identity page table for slot 0.
    std::vector<std::int32_t> pages(sizing.max_pages_per_slot);
    for (std::size_t i = 0; i < pages.size(); ++i) pages[i] = static_cast<std::int32_t>(i);
    state.set_slot_pages(0, 0, pages, stream);
    state.zero_active_swa_slot(0, stream);
    state.zero_active_dflash_slot(0, stream);

    model::TargetRunner target(cfg.text, weights.target, use_graph);
    std::unique_ptr<model::DflashRunner> dflash;
    if (load_df) {
        dflash = std::make_unique<model::DflashRunner>(cfg.text, cfg.dflash, weights.target,
                                                       weights.dflash, use_graph);
    }

    // Run prefill on prompt_ids.
    std::vector<std::int32_t> pos(P), slots(P, 0);
    for (std::int32_t i = 0; i < P; ++i) pos[i] = i;
    CUDA_CHECK(cudaMemcpyAsync(ws.token_ids, prompt_ids.data(), P * 4, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(ws.positions, pos.data(), P * 4, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(ws.seq_slots, slots.data(), P * 4, cudaMemcpyHostToDevice, stream));

    model::TargetForwardOptions fopts;
    fopts.use_static_mlp_scales = static_mlp;
    fopts.capture_dflash_taps   = load_df;
    fopts.compute_logits        = (dump_layer < 0);
    fopts.num_logit_rows        = 1;
    fopts.stop_after_layer      = dump_layer;

    const auto pt0 = std::chrono::steady_clock::now();
    target.forward_causal(state, ws, P, P, fopts, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto pt1 = std::chrono::steady_clock::now();
    spdlog::info("Prefill {} tokens in {:.2f} ms ({:.1f} tok/s)", P,
                 std::chrono::duration<double, std::milli>(pt1 - pt0).count(),
                 double(P) / std::chrono::duration<double>(pt1 - pt0).count());

    if (dump_layer >= 0) {
        std::vector<__nv_bfloat16> hbf(dims::kHidden);
        CUDA_CHECK(cudaMemcpy(hbf.data(),
                              ws.hidden + static_cast<std::size_t>(P - 1) * dims::kHidden,
                              dims::kHidden * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        std::vector<float> hf(dims::kHidden);
        for (int i = 0; i < dims::kHidden; ++i) hf[i] = __bfloat162float(hbf[i]);
        std::ofstream out(dump_layer_path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(hf.data()), hf.size() * sizeof(float));
        spdlog::info("Dumped layer {} hidden state [6656] to {}", dump_layer, dump_layer_path);
        return 0;
    }

    // Read final prompt token logits & print top-5.
    std::vector<float> hlogits(dims::kVocab);
    CUDA_CHECK(cudaMemcpy(hlogits.data(), ws.logits, dims::kVocab * sizeof(float), cudaMemcpyDeviceToHost));
    if (!dump_logits_path.empty()) {
        std::ofstream out(dump_logits_path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(hlogits.data()), hlogits.size() * sizeof(float));
        spdlog::info("Dumped FP32 logits [202048] to {}", dump_logits_path);
    }

    std::vector<int> top5(5, 0);
    for (int k = 0; k < 5; ++k) {
        int best = -1;
        for (int v = 0; v < dims::kVocab; ++v) {
            bool used = false;
            for (int j = 0; j < k; ++j) if (top5[j] == v) used = true;
            if (!used && (best < 0 || hlogits[v] > hlogits[best])) best = v;
        }
        top5[k] = best;
    }
    spdlog::info("Prompt top-5 logits:");
    for (int k = 0; k < 5; ++k) {
        const TokenId tid = top5[k];
        spdlog::info("  #{}: id={} logit={:.4f} text={:?}",
                     k + 1, tid, hlogits[tid], frontend.tokenizer().decode(std::span<const TokenId>(&tid, 1), true));
    }

    if (gen_tokens <= 0) return 0;

    // -------------------------------------------------------------------------
    // Run 1: Plain greedy decode (`gen_tokens`)
    // -------------------------------------------------------------------------
    std::vector<TokenId> greedy_plain;
    greedy_plain.push_back(top5[0]);

    kernels::SamplingConfig gcfg{};
    gcfg.temperature = 0.0f;
    CUDA_CHECK(cudaMemcpyAsync(ws.sampling_cfgs, &gcfg, sizeof(gcfg), cudaMemcpyHostToDevice, stream));

    const auto dt0 = std::chrono::steady_clock::now();
    for (std::int32_t step = 1; step < gen_tokens; ++step) {
        const std::int32_t tok  = greedy_plain.back();
        const std::int32_t cpos = P + step - 1;
        const std::int32_t sl   = 0;
        CUDA_CHECK(cudaMemcpyAsync(ws.token_ids, &tok, 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(ws.positions, &cpos, 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(ws.seq_slots, &sl, 4, cudaMemcpyHostToDevice, stream));

        model::TargetForwardOptions dopts;
        dopts.use_static_mlp_scales = static_mlp;
        dopts.capture_dflash_taps   = false;
        dopts.compute_logits        = true;
        target.forward_causal(state, ws, 1, cpos + 1, dopts, stream);
        kernels::sample_tokens(ws.logits, 1, dims::kVocab, dims::kVocab,
                               ws.sampling_cfgs, false, ws.positions,
                               kernels::kSamplePurposeDecode, ws.sampled_out,
                               ws.sampling_ws, ws.sampling_ws_bytes, stream, false);
        std::int32_t nt = 0;
        CUDA_CHECK(cudaMemcpyAsync(&nt, ws.sampled_out, 4, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        greedy_plain.push_back(nt);
    }
    const auto dt1    = std::chrono::steady_clock::now();
    const double dsec = std::chrono::duration<double>(dt1 - dt0).count();
    spdlog::info("Plain greedy decode: {} tokens in {:.2f} ms ({:.1f} tok/s)",
                 gen_tokens - 1, dsec * 1e3, double(gen_tokens - 1) / dsec);
    std::cout << "\n[Plain Greedy Output]\n"
              << frontend.tokenizer().decode(greedy_plain, true) << "\n\n";

    // -------------------------------------------------------------------------
    // Run 2: DFlash-2 greedy speculative decode & 100% bit-exact token parity check
    // -------------------------------------------------------------------------
    if (dflash) {
        state.zero_active_swa_slot(0, stream);
        state.zero_active_dflash_slot(0, stream);

        // Re-prefill with DFlash-2 context ingestion
        CUDA_CHECK(cudaMemcpyAsync(ws.token_ids, prompt_ids.data(), P * 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(ws.positions, pos.data(), P * 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(ws.seq_slots, slots.data(), P * 4, cudaMemcpyHostToDevice, stream));
        fopts.capture_dflash_taps = true;
        target.forward_causal(state, ws, P, P, fopts, stream);
        dflash->ingest_context(state, ws, 0, ws.positions, P, stream);

        std::vector<TokenId> greedy_df;
        greedy_df.push_back(top5[0]);

        auto* dslot = state.slot_spec(0);
        std::int32_t rounds = 0, total_acc = 0, total_drafted = 0;
        const auto st0 = std::chrono::steady_clock::now();

        while (static_cast<std::int32_t>(greedy_df.size()) < gen_tokens) {
            const std::int32_t rem = gen_tokens - static_cast<std::int32_t>(greedy_df.size());
            const std::int32_t k   = std::min<std::int32_t>(dims::kDflashDraftSlots, std::max(1, rem - 1));
            const std::int32_t bp  = P + static_cast<std::int32_t>(greedy_df.size()) - 1;

            model::DeviceSpecSlotState hslot{};
            hslot.anchor     = greedy_df.back();
            hslot.length     = bp;
            hslot.base_pos   = bp;
            hslot.extent     = k;
            hslot.draft_kind = 0;
            CUDA_CHECK(cudaMemcpyAsync(dslot, &hslot, offsetof(model::DeviceSpecSlotState, drafts),
                                       cudaMemcpyHostToDevice, stream));

            if (check_tree && k == dims::kDflashDraftSlots) {
                dflash->propose_tree(state, ws, 0, &dslot->anchor, &dslot->base_pos,
                                     dims::kDflashBlockSize, 1.0f, &dslot->tree, stream);
                constexpr std::int32_t M = dims::kDflashBlockSize;
                kernels::dflash_prepare_tree_verify_inputs(&dslot->tree, M, ws.token_ids,
                                                           ws.positions, stream);

                model::TargetForwardOptions topts;
                topts.use_static_mlp_scales = static_mlp;
                topts.capture_dflash_taps   = true;
                topts.compute_logits        = true;
                target.forward_tree(state, ws, &dslot->tree, M, bp + M, topts, stream);

                kernels::speculative_verify_tree(
                    ws.logits, dims::kVocab, dims::kVocab, &dslot->tree, ws.sampling_cfgs,
                    &dslot->length, &dslot->anchor, dslot->licensed_tokens, &dslot->licensed_count,
                    &dslot->accepted, &dslot->tree_commit, ws.sampling_ws, ws.sampling_ws_bytes,
                    stream);
                target.commit_tree_kv(state, ws, &dslot->tree_commit, stream);

                __nv_bfloat16* gbuf = ws.df_taps + std::size_t(16) * dims::kDflashFcInCols;
                kernels::dflash_gather_tree_taps(ws.df_taps, &dslot->tree_commit, gbuf, ws.positions, stream);

                kernels::SpecTreeCommit hc{};
                CUDA_CHECK(cudaMemcpyAsync(&hc, &dslot->tree_commit, sizeof(hc),
                                           cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));

                if (hc.count > 0) {
                    dflash->ingest_context(state, ws, 0, ws.positions, hc.count, stream, gbuf);
                }

                for (int i = 0; i < hc.count && static_cast<int>(greedy_df.size()) < gen_tokens; ++i) {
                    greedy_df.push_back(hc.committed_tokens[i]);
                }
                ++rounds;
                total_drafted += k;
                total_acc += (hc.count - 1);
            } else {
                dflash->propose_chain(state, ws, 0, &dslot->anchor, &dslot->base_pos,
                                      0.0f, 42ull, rounds, dslot->drafts, nullptr, stream);
                const std::int32_t T = k + 1;
                kernels::dflash_prepare_chain_verify_inputs(
                    &dslot->anchor, &dslot->base_pos, dslot->drafts, k, 0,
                    ws.token_ids, ws.positions, ws.seq_slots, stream);

                model::TargetForwardOptions vopts;
                vopts.use_static_mlp_scales = static_mlp;
                vopts.capture_dflash_taps   = true;
                vopts.compute_logits        = true;
                vopts.num_logit_rows        = T;
                target.forward_causal(state, ws, T, bp + T, vopts, stream);

                kernels::speculative_verify_chain(
                    ws.logits, dims::kVocab, dims::kVocab, dslot->drafts, &dslot->extent, k,
                    ws.sampling_cfgs, &dslot->length, &dslot->anchor, dslot->licensed_tokens,
                    &dslot->licensed_count, &dslot->accepted, ws.sampling_ws,
                    ws.sampling_ws_bytes, stream);

                std::int32_t lic_n = 0;
                std::int32_t out_toks[dims::kDflashBlockSize]{};
                CUDA_CHECK(cudaMemcpyAsync(&lic_n, &dslot->licensed_count, 4, cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(out_toks, dslot->licensed_tokens, sizeof(out_toks), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));

                if (lic_n > 0) {
                    dflash->ingest_context(state, ws, 0, ws.positions, lic_n, stream);
                }

                for (int i = 0; i < lic_n && static_cast<int>(greedy_df.size()) < gen_tokens; ++i) {
                    greedy_df.push_back(out_toks[i]);
                }
                ++rounds;
                total_drafted += k;
                total_acc += (lic_n - 1);
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto st1    = std::chrono::steady_clock::now();
        const double ssec = std::chrono::duration<double>(st1 - st0).count();

        int diffs = 0;
        int first_diff = -1;
        for (std::size_t i = 0; i < std::min(greedy_plain.size(), greedy_df.size()); ++i) {
            if (greedy_plain[i] != greedy_df[i]) {
                if (first_diff < 0) first_diff = static_cast<int>(i);
                ++diffs;
            }
        }
        spdlog::info("DFlash-2 {} greedy decode: {} tokens in {:.2f} ms ({:.1f} tok/s), "
                     "mean accept len={:.2f} ({}/{} over {} rounds), parity diffs={}",
                     check_tree ? "TREE" : "CHAIN",
                     gen_tokens - 1, ssec * 1e3, double(gen_tokens - 1) / ssec,
                     rounds > 0 ? (1.0 + double(total_acc) / double(rounds)) : 1.0,
                     total_acc, total_drafted, rounds, diffs);
        if (diffs > 0) {
            const TokenId pt = greedy_plain[first_diff];
            const TokenId dt = greedy_df[first_diff];
            spdlog::error("GREEDY PARITY MISMATCH! Plain vs DFlash-2 differed on {} tokens (first at idx={}: plain={} {:?} vs df={} {:?})",
                          diffs, first_diff, pt,
                          frontend.tokenizer().decode(std::span<const TokenId>(&pt, 1), true),
                          dt, frontend.tokenizer().decode(std::span<const TokenId>(&dt, 1), true));
            if (check_batch_parity) {
                // Compare exact logits at `first_diff` for T=1 sequential vs T=16 batched!
                const int target_step = first_diff;
                auto run_until = [&](bool batched_tail) -> std::vector<float> {
                    state.zero_active_swa_slot(0, stream);
                    CUDA_CHECK(cudaMemcpyAsync(ws.token_ids, prompt_ids.data(), P * 4, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(ws.positions, pos.data(), P * 4, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(ws.seq_slots, slots.data(), P * 4, cudaMemcpyHostToDevice, stream));
                    model::TargetForwardOptions o;
                    o.use_static_mlp_scales = static_mlp;
                    o.compute_logits        = false;
                    target.forward_causal(state, ws, P, P, o, stream);

                    const int split_at = batched_tail ? std::max(0, target_step - 16) : target_step;
                    for (int s = 0; s < split_at; ++s) {
                        const std::int32_t tk = greedy_plain[s], cp = P + s, sl = 0;
                        CUDA_CHECK(cudaMemcpyAsync(ws.token_ids, &tk, 4, cudaMemcpyHostToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(ws.positions, &cp, 4, cudaMemcpyHostToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(ws.seq_slots, &sl, 4, cudaMemcpyHostToDevice, stream));
                        o.compute_logits = (s == target_step - 1);
                        target.forward_causal(state, ws, 1, cp + 1, o, stream);
                    }
                    const int tail = target_step - split_at;
                    if (tail > 0) {
                        std::vector<std::int32_t> tids(tail), tpos(tail), tsl(tail, 0);
                        for (int j = 0; j < tail; ++j) {
                            tids[j] = greedy_plain[split_at + j];
                            tpos[j] = P + split_at + j;
                        }
                        CUDA_CHECK(cudaMemcpyAsync(ws.token_ids, tids.data(), tail * 4, cudaMemcpyHostToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(ws.positions, tpos.data(), tail * 4, cudaMemcpyHostToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(ws.seq_slots, tsl.data(), tail * 4, cudaMemcpyHostToDevice, stream));
                        o.compute_logits = true;
                        o.num_logit_rows = 1;
                        target.forward_causal(state, ws, tail, P + target_step, o, stream);
                    }
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    std::vector<float> lg(dims::kVocab);
                    CUDA_CHECK(cudaMemcpy(lg.data(), ws.logits, dims::kVocab * 4, cudaMemcpyDeviceToHost));
                    return lg;
                };
                // Also run pure T=1 all the way to target_step (last step computes logits).
                auto run_t1 = [&]() -> std::vector<float> {
                    state.zero_active_swa_slot(0, stream);
                    CUDA_CHECK(cudaMemcpyAsync(ws.token_ids, prompt_ids.data(), P * 4, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(ws.positions, pos.data(), P * 4, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(ws.seq_slots, slots.data(), P * 4, cudaMemcpyHostToDevice, stream));
                    model::TargetForwardOptions o;
                    o.use_static_mlp_scales = static_mlp;
                    o.compute_logits        = false;
                    target.forward_causal(state, ws, P, P, o, stream);
                    for (int s = 0; s < target_step; ++s) {
                        const std::int32_t tk = greedy_plain[s], cp = P + s, sl = 0;
                        CUDA_CHECK(cudaMemcpyAsync(ws.token_ids, &tk, 4, cudaMemcpyHostToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(ws.positions, &cp, 4, cudaMemcpyHostToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(ws.seq_slots, &sl, 4, cudaMemcpyHostToDevice, stream));
                        o.compute_logits = (s == target_step - 1);
                        o.num_logit_rows = 1;
                        target.forward_causal(state, ws, 1, cp + 1, o, stream);
                    }
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    std::vector<float> lg(dims::kVocab);
                    CUDA_CHECK(cudaMemcpy(lg.data(), ws.logits, dims::kVocab * 4, cudaMemcpyDeviceToHost));
                    return lg;
                };
                auto l1  = run_t1();
                auto l16 = run_until(true);
                double max_abs = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
                for (int v = 0; v < dims::kVocab; ++v) {
                    max_abs = std::max(max_abs, std::fabs(double(l1[v]) - double(l16[v])));
                    dot += double(l1[v]) * double(l16[v]);
                    na += double(l1[v]) * double(l1[v]);
                    nb += double(l16[v]) * double(l16[v]);
                }
                const double cos = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
                spdlog::info("T=1 vs T=16 logit diff at step {}: cos={:.8f}, max_abs={:.6f}, "
                             "l1[plain]={:.5f}, l1[df]={:.5f}, l16[plain]={:.5f}, l16[df]={:.5f}",
                             target_step, cos, max_abs, l1[pt], l1[dt], l16[pt], l16[dt]);
            }
            return 2;
        }
    }

    cudaStreamDestroy(stream);
    return 0;
}
