// Single-GPU continuous-batching Muse Glimmer 1.5 30B NVFP4 Engine.
// Integrates:
//   - TinyLFU Radix prefix cache + 78 MiB SWA-2048 & 40 MiB DFlash-2 tip snapshots
//   - Chunked prefill + on-demand ViT-G/14 image encoding
//   - B=1 lossless DFlash-2 chain/16-node tree speculation + draft-free PromptLookup rounds
//   - B>1 continuous-batching concurrent decode with per-request SamplingConfig & JSON-Schema FSM
//   - Multi-recipient streaming OutputSession (to=self reasoning, to=user/commentary, ATEM tools)

#include <glimmerengine/engine.h>

#include "cache/kv_allocator.h"
#include "cache/radix_tree.h"
#include "cache/scheduler.h"
#include "cache/swa_pool_allocator.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/attention/attention.h"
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
#include "text/output_session.h"
#include "text/prompt_lookup.h"
#include "text/structured_output.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>

namespace glimmerengine {

// =============================================================================
// PreparedPrompt
// =============================================================================
struct PreparedPrompt::State {
    text::PreparedText text;
    PromptSummary summary;
};

PreparedPrompt::PreparedPrompt()                                 = default;
PreparedPrompt::PreparedPrompt(const PreparedPrompt&)            = default;
PreparedPrompt& PreparedPrompt::operator=(const PreparedPrompt&) = default;
PreparedPrompt::PreparedPrompt(PreparedPrompt&&) noexcept        = default;
PreparedPrompt& PreparedPrompt::operator=(PreparedPrompt&&) noexcept = default;
PreparedPrompt::~PreparedPrompt()                                = default;

const PromptSummary& PreparedPrompt::summary() const noexcept {
    static const PromptSummary kEmpty{};
    return state_ ? state_->summary : kEmpty;
}

const PromptPreparationStats& PreparedPrompt::stats() const noexcept {
    static const PromptPreparationStats kEmpty{};
    return state_ ? state_->text.stats : kEmpty;
}

// =============================================================================
// GenerationHandle
// =============================================================================
struct GenerationHandle::State {
    std::mutex mu;
    std::condition_variable cv;
    std::atomic<bool> cancelled{false};
    bool started   = false;
    bool completed = false;
    GenerationStart start_info;
    std::deque<OutputDelta> deltas;
    std::optional<PromptProgress> last_progress;
    std::optional<GenerationTimingObservation> last_timing;
    GenerationResult result;
    std::exception_ptr error;
    std::uint64_t sched_req_id = 0;
    std::weak_ptr<Engine::Impl> engine;

    void push_start(const GenerationStart& s) {
        {
            std::lock_guard lock(mu);
            start_info = s;
            started    = true;
        }
        cv.notify_all();
    }

    void push_delta(OutputDelta d) {
        {
            std::lock_guard lock(mu);
            deltas.push_back(std::move(d));
        }
        cv.notify_all();
    }

    void finish_ok(GenerationResult r) {
        {
            std::lock_guard lock(mu);
            result    = std::move(r);
            completed = true;
        }
        cv.notify_all();
    }

    void finish_error(std::exception_ptr ep) {
        {
            std::lock_guard lock(mu);
            error     = std::move(ep);
            completed = true;
        }
        cv.notify_all();
    }
};

GenerationHandle::GenerationHandle() = default;
GenerationHandle::GenerationHandle(GenerationHandle&&) noexcept = default;
GenerationHandle& GenerationHandle::operator=(GenerationHandle&&) noexcept = default;
GenerationHandle::~GenerationHandle() { cancel(); }

// =============================================================================
// Engine::Impl
// =============================================================================
class Engine::Impl : public std::enable_shared_from_this<Engine::Impl> {
public:
    explicit Impl(EngineOptions opts) : opts_(std::move(opts)) {
        if (opts_.model_dir.empty()) {
            throw StartupError("EngineOptions::model_dir is required");
        }
        CUDA_CHECK(cudaSetDevice(opts_.device));
        CUDA_CHECK(cudaMemGetInfo(&free_at_start_, &total_device_bytes_));

        cfg_      = model::ModelConfig::load(opts_.model_dir, opts_.dflash_dir);
        frontend_ = text::Frontend::load(opts_.model_dir, {opts_.max_context});

        const bool want_dflash =
            (opts_.speculative.backend == SpeculativeBackend::Auto ||
             opts_.speculative.backend == SpeculativeBackend::DFlash2) &&
            cfg_.dflash.present;
        const bool want_vision = opts_.enable_vision && cfg_.vision.present;

        CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));

        weights_ = model::LoadedWeights::load(cfg_, want_vision, want_dflash,
                                              opts_.read_threads, stream_);
        CUDA_CHECK(cudaStreamSynchronize(stream_));

        std::size_t free_after_weights = 0, total_vram = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_after_weights, &total_vram));

        const std::int32_t max_toks = std::max<std::int32_t>(
            64, static_cast<std::int32_t>(opts_.prefill_chunk));
        const std::size_t ws_bytes = model::ModelWorkspace::required_bytes(
            max_toks, dims::kMaxRunning, weights_.dflash.loaded);

        const model::PoolSizing sizing = model::compute_pool_sizing(
            opts_, weights_.dflash.loaded, free_after_weights, ws_bytes);

        state_     = model::ModelState::allocate(sizing, opts_.kv_cache, weights_.dflash.loaded);
        workspace_ = model::ModelWorkspace::allocate(max_toks, dims::kMaxRunning,
                                                     weights_.dflash.loaded);

        target_runner_ = std::make_unique<model::TargetRunner>(
            cfg_.text, weights_.target, opts_.use_cuda_graph);
        if (weights_.dflash.loaded) {
            dflash_runner_ = std::make_unique<model::DflashRunner>(
                cfg_.text, cfg_.dflash, weights_.target, weights_.dflash, opts_.use_cuda_graph);
        }
        if (weights_.vision.loaded) {
            vision_encoder_ = std::make_unique<model::VisionEncoder>(
                cfg_.vision, weights_.vision);
        }

        // Initialize Radix prefix cache + allocators + Scheduler.
        kv_alloc_    = std::make_unique<cache::KvBlockAllocator>(sizing.global_kv_pages);
        active_pool_ = std::make_unique<cache::ActiveSlotPool>(sizing.max_running_slots);
        swa_pool_    = std::make_unique<cache::SwaCheckpointPool>(sizing.swa_ckpt_slots);
        dflash_tips_ = std::make_unique<cache::DFlashTipCache>(sizing.dflash_ckpt_slots);
        radix_       = std::make_unique<cache::RadixTree>(*kv_alloc_, *swa_pool_, dflash_tips_.get());

        cache::SchedulerConfig scfg;
        scfg.max_running        = sizing.max_running_slots;
        scfg.max_pending        = static_cast<int>(opts_.max_pending_requests);
        scfg.prefill_chunk_size = max_toks;
        scfg.checkpoint_interval = std::max<int>(64, static_cast<int>(opts_.checkpoint_interval));
        scfg.default_spec_width = weights_.dflash.loaded ? dims::kDflashBlockSize : 1;
        scfg.max_context        = opts_.max_context;
        scheduler_ = std::make_unique<cache::Scheduler>(
            scfg, *kv_alloc_, *active_pool_, *swa_pool_, *dflash_tips_, *radix_);

        load_summary_.architecture         = cfg_.architecture;
        load_summary_.model_name           = cfg_.model_name;
        load_summary_.model_dir            = cfg_.model_dir;
        load_summary_.load_seconds         = weights_.load_seconds;
        load_summary_.bytes_read           = weights_.bytes_read;
        load_summary_.host_to_device_bytes = weights_.target_bytes + weights_.dflash_bytes +
                                             weights_.vision_bytes;

        worker_ = std::thread([this] { worker_loop(); });
    }

    ~Impl() {
        request_stop();
        if (worker_.joinable()) worker_.join();
        if (stream_ != nullptr) {
            cudaStreamDestroy(stream_);
            stream_ = nullptr;
        }
    }

    PreparedPrompt prepare(PromptInput input, const PreparationControl& control) const {
        auto st     = std::make_shared<PreparedPrompt::State>();
        st->text    = frontend_.prepare(std::move(input), control);
        st->summary.starts_in_reasoning = st->text.starts_in_reasoning;
        st->summary.prompt_tokens       = static_cast<std::uint32_t>(st->text.token_ids.size());
        st->summary.image_tokens        = st->text.image_tokens;
        PreparedPrompt out;
        out.state_ = std::move(st);
        return out;
    }

    PreparedPrompt prepare_tokens(std::span<const TokenId> token_ids,
                                  bool allow_prefix_reuse) const {
        auto st                         = std::make_shared<PreparedPrompt::State>();
        st->text                        = frontend_.prepare_tokens(token_ids, allow_prefix_reuse);
        st->summary.starts_in_reasoning = st->text.starts_in_reasoning;
        st->summary.prompt_tokens       = static_cast<std::uint32_t>(st->text.token_ids.size());
        PreparedPrompt out;
        out.state_ = std::move(st);
        return out;
    }

    std::uint32_t count_tokens(PromptInput input, const PreparationControl& control) const {
        return frontend_.count_tokens(std::move(input), control);
    }

    ModelSamplingDefaults sampling_defaults() const { return kMuseGlimmerSamplingDefaults; }

    GenerationHandle submit(PreparedPrompt prompt, RequestOptions options,
                            OutputConsumerMode /*consumer_mode*/,
                            GenerationObservationOptions /*observation*/,
                            std::chrono::steady_clock::time_point /*pending_deadline*/) {
        if (!prompt.valid() || prompt.state_->text.token_ids.empty()) {
            throw RequestError(RequestErrorKind::InvalidRequest, "empty prompt");
        }
        if (stopping_.load() || failed_.load()) {
            throw RequestError(RequestErrorKind::Unavailable, "engine is shutting down");
        }

        auto hstate   = std::make_shared<GenerationHandle::State>();
        hstate->engine = weak_from_this();

        PendingJob job;
        job.prompt_state = prompt.state_;
        job.options      = std::move(options);
        job.handle       = hstate;
        job.submit_time  = std::chrono::steady_clock::now();

        {
            std::lock_guard lock(queue_mu_);
            if (incoming_.size() >= opts_.max_pending_requests) {
                throw RequestError(RequestErrorKind::Overloaded, "request queue is full");
            }
            incoming_.push_back(std::move(job));
        }
        queue_cv_.notify_one();

        GenerationHandle h;
        h.state_ = std::move(hstate);
        return h;
    }

    void cancel_by_sched_id(std::uint64_t sched_id) {
        if (sched_id == 0) return;
        std::lock_guard lock(queue_mu_);
        pending_cancels_.push_back(sched_id);
        queue_cv_.notify_one();
    }

    void request_stop() {
        stopping_.store(true);
        queue_cv_.notify_all();
    }

    const EngineOptions& options() const noexcept { return opts_; }
    LoadSummary load_summary() const { return load_summary_; }

    MemorySummary memory_summary() const {
        MemorySummary m;
        m.device               = opts_.device;
        m.max_context          = opts_.max_context;
        m.kv_cache             = opts_.kv_cache;
        m.device_total_bytes   = total_device_bytes_;
        m.device_free_at_start = free_at_start_;
        m.target_weight_bytes  = weights_.target_bytes;
        m.dflash_weight_bytes  = weights_.dflash_bytes;
        m.vision_weight_bytes  = weights_.vision_bytes;
        m.kv_pool_bytes        = state_.sizing.global_kv_bytes;
        m.swa_pool_bytes       = state_.sizing.swa_pool_bytes + state_.sizing.dflash_pool_bytes;
        m.workspace_bytes      = workspace_.total_bytes;
        m.swa_slots            = static_cast<std::uint32_t>(state_.sizing.swa_ckpt_slots);
        std::lock_guard lock(stats_mu_);
        m.swa_occupied = static_cast<std::uint32_t>(stats_.used_swa_slots);
        return m;
    }

    RuntimeStats runtime_stats() const {
        std::lock_guard lock(stats_mu_);
        return stats_;
    }

    bool is_available() const noexcept { return !stopping_.load() && !failed_.load(); }
    bool has_failed() const noexcept { return failed_.load(); }

private:
    struct PendingJob {
        std::shared_ptr<PreparedPrompt::State> prompt_state;
        RequestOptions options;
        std::shared_ptr<GenerationHandle::State> handle;
        std::chrono::steady_clock::time_point submit_time;
    };

    struct ActiveRequestContext {
        std::uint64_t sched_id = 0;
        std::shared_ptr<PreparedPrompt::State> prompt_state;
        RequestOptions options;
        ResolvedSamplingParameters sampling;
        std::shared_ptr<GenerationHandle::State> handle;
        std::unique_ptr<text::OutputSession> output_session;
        std::optional<text::StructuredOutputMatcher> grammar;
        text::PromptLookup lookup;
        std::vector<TokenId> generated_tokens;
        std::vector<DeviceBuffer> encoded_images;  // GPU BF16 embeddings per image
        bool images_encoded = false;
        bool started_notified = false;
        std::uint32_t reused_prompt_tokens = 0;
        std::uint32_t draw_counter = 0;

        std::chrono::steady_clock::time_point submit_time;
        std::chrono::steady_clock::time_point prefill_start;
        std::chrono::steady_clock::time_point first_token_time;
        double prefill_seconds = 0.0;
        double decode_seconds  = 0.0;
        SpeculativeStats spec_stats;
    };

    // Bridge OutputSink writing directly into GenerationHandle::State for live SSE streaming.
    class HandleSink final : public OutputSink {
    public:
        explicit HandleSink(GenerationHandle::State& st) : st_(st) {}
        void start(GenerationStart s) override { st_.push_start(s); }
        void progress(PromptProgress) override {}
        void timing(GenerationTimingObservation) override {}
        void publish(OutputDelta d) override { st_.push_delta(std::move(d)); }

    private:
        GenerationHandle::State& st_;
    };

    ResolvedSamplingParameters resolve_sampling(const SamplingOverrides& ov) const {
        const auto& def = kMuseGlimmerSamplingDefaults.thinking;
        ResolvedSamplingParameters p;
        p.temperature        = ov.temperature.value_or(def.temperature);
        p.top_k              = ov.top_k.value_or(def.top_k);
        p.top_p              = ov.top_p.value_or(def.top_p);
        p.min_p              = ov.min_p.value_or(def.min_p);
        p.presence_penalty   = ov.presence_penalty.value_or(def.presence_penalty);
        p.frequency_penalty  = ov.frequency_penalty.value_or(def.frequency_penalty);
        p.repetition_penalty = ov.repetition_penalty.value_or(1.0f);
        p.seed               = ov.seed.value_or(opts_.seed.value_or(42ull));
        return p;
    }

    kernels::SamplingConfig to_device_sampling(const ResolvedSamplingParameters& s,
                                               std::int32_t slot) const {
        kernels::SamplingConfig c;
        c.temperature        = s.temperature;
        c.top_k              = s.top_k;
        c.top_p              = s.top_p;
        c.min_p              = s.min_p;
        c.presence_penalty   = s.presence_penalty;
        c.frequency_penalty  = s.frequency_penalty;
        c.repetition_penalty = s.repetition_penalty;
        c.seed               = s.seed;
        c.token_counts       = state_.slot_token_counts(slot);
        c.replay_seed        = s.replay_seed;
        return c;
    }

    void execute_checkpoint_ops(const std::vector<cache::StepPlan::CheckpointOp>& ops) {
        for (const auto& op : ops) {
            const bool to_ckpt = (op.type == cache::StepPlan::CheckpointOp::Save);
            if (op.ckpt_slot >= 0) {
                kernels::swa_checkpoint_copy(state_.swa_active, op.active_slot,
                                             state_.swa_ckpt, op.ckpt_slot, to_ckpt, stream_);
                if (!to_ckpt) {
                    std::lock_guard lock(stats_mu_);
                    ++stats_.snapshot_restores;
                }
            }
            if (weights_.dflash.loaded && op.dflash_tip_slot >= 0) {
                if (to_ckpt) {
                    kernels::dflash_kv_copy_slot(state_.dflash_active, op.active_slot,
                                                 state_.dflash_ckpt, op.dflash_tip_slot, stream_);
                } else {
                    kernels::dflash_kv_copy_slot(state_.dflash_ckpt, op.dflash_tip_slot,
                                                 state_.dflash_active, op.active_slot, stream_);
                }
            }
        }
    }

    // Encode all images for a request once before its prefill chunks run.
    void ensure_images_encoded(ActiveRequestContext& ctx) {
        if (ctx.images_encoded) return;
        ctx.images_encoded = true;
        const auto imgs    = ctx.prompt_state->text.image_sources();
        if (imgs.empty()) return;
        if (!vision_encoder_) {
            throw RequestError(RequestErrorKind::InvalidRequest,
                               "vision input provided but vision encoder is disabled");
        }
        ctx.encoded_images.reserve(imgs.size());
        for (const auto& pi : imgs) {
            ctx.encoded_images.push_back(vision_encoder_->encode_image(pi.image, stream_));
        }
    }

    // Gather vision embeddings covering [chunk_start .. chunk_start + chunk_len) if any images
    // overlap this prefill chunk.
    struct ChunkVisionSlice {
        DeviceBuffer buf;
        const __nv_bfloat16* ptr = nullptr;
        std::int32_t num_tokens  = 0;
    };

    ChunkVisionSlice build_chunk_vision_slice(ActiveRequestContext& ctx,
                                              std::uint32_t chunk_start,
                                              std::uint32_t chunk_len) {
        ChunkVisionSlice out;
        const auto imgs = ctx.prompt_state->text.image_sources();
        if (imgs.empty()) return out;
        ensure_images_encoded(ctx);

        const std::int32_t c_lo = static_cast<std::int32_t>(chunk_start);
        const std::int32_t c_hi = c_lo + static_cast<std::int32_t>(chunk_len);

        struct CopySpan {
            const __nv_bfloat16* src;
            std::int32_t count;
        };
        std::vector<CopySpan> spans;
        std::int32_t total_vis = 0;

        for (std::size_t i = 0; i < imgs.size(); ++i) {
            const std::int32_t i_lo = imgs[i].token_offset;
            const std::int32_t i_hi = i_lo + imgs[i].token_count;
            const std::int32_t o_lo = std::max(c_lo, i_lo);
            const std::int32_t o_hi = std::min(c_hi, i_hi);
            if (o_lo >= o_hi) continue;
            const std::int32_t local_off = o_lo - i_lo;
            const std::int32_t count     = o_hi - o_lo;
            const auto* base = static_cast<const __nv_bfloat16*>(ctx.encoded_images[i].p);
            spans.push_back({base + static_cast<std::size_t>(local_off) * dims::kHidden, count});
            total_vis += count;
        }
        if (total_vis == 0) return out;
        if (spans.size() == 1) {
            out.ptr        = spans[0].src;
            out.num_tokens = spans[0].count;
            return out;
        }
        out.buf = DeviceBuffer(static_cast<std::size_t>(total_vis) * dims::kHidden *
                               sizeof(__nv_bfloat16));
        auto* dst = static_cast<__nv_bfloat16*>(out.buf.p);
        std::int32_t off = 0;
        for (const auto& sp : spans) {
            CUDA_CHECK(cudaMemcpyAsync(
                dst + static_cast<std::size_t>(off) * dims::kHidden, sp.src,
                static_cast<std::size_t>(sp.count) * dims::kHidden * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, stream_));
            off += sp.count;
        }
        out.ptr        = dst;
        out.num_tokens = total_vis;
        return out;
    }

    cache::PrefillChunkResult run_prefill_chunk(const cache::StepPlan::PrefillChunkPlan& plan) {
        cache::PrefillChunkResult res;
        res.request_id = plan.request_id;
        auto it = active_reqs_.find(plan.request_id);
        if (it == active_reqs_.end()) return res;
        ActiveRequestContext& ctx = *it->second;

        const auto t0 = std::chrono::steady_clock::now();
        if (!ctx.started_notified) {
            ctx.started_notified     = true;
            ctx.reused_prompt_tokens = plan.start_pos;
            ctx.prefill_start        = t0;
            GenerationStart gs;
            gs.prompt               = ctx.prompt_state->summary;
            gs.reused_prompt_tokens = plan.start_pos;
            ctx.handle->push_start(gs);
        }

        if (plan.reset_active_slot) {
            state_.zero_active_swa_slot(plan.active_slot, stream_);
            state_.zero_active_dflash_slot(plan.active_slot, stream_);
            state_.clear_slot_token_counts(plan.active_slot, stream_);
        }
        if (!plan.block_table_delta.empty()) {
            state_.set_slot_pages(plan.active_slot, plan.block_table_offset,
                                  plan.block_table_delta, stream_);
        }

        const std::int32_t T = static_cast<std::int32_t>(plan.tokens.size());
        std::vector<std::int32_t> host_pos(T);
        std::vector<std::int32_t> host_slots(T, plan.active_slot);
        for (std::int32_t i = 0; i < T; ++i) {
            host_pos[i] = static_cast<std::int32_t>(plan.start_pos) + i;
        }

        CUDA_CHECK(cudaMemcpyAsync(workspace_.token_ids, plan.tokens.data(),
                                   T * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(workspace_.positions, host_pos.data(),
                                   T * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(workspace_.seq_slots, host_slots.data(),
                                   T * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream_));

        auto vis_slice = build_chunk_vision_slice(ctx, plan.start_pos, T);

        // Only capture DFlash-2 taps for chunks within the last 2048 tokens of the prompt!
        const std::int32_t prompt_total = static_cast<std::int32_t>(ctx.prompt_state->text.token_ids.size());
        const bool need_dflash_taps =
            weights_.dflash.loaded && plan.enable_dflash &&
            (static_cast<std::int32_t>(plan.start_pos) + T + dims::kDflashWindow >= prompt_total);

        model::TargetForwardOptions fopts;
        fopts.use_static_mlp_scales = opts_.use_static_mlp_scales;
        fopts.capture_dflash_taps   = need_dflash_taps;
        fopts.compute_logits        = plan.is_final_chunk;
        fopts.num_logit_rows        = 1;
        fopts.vision_embeds         = vis_slice.ptr;
        fopts.num_vision_tokens     = vis_slice.num_tokens;

        const std::int32_t max_kv = static_cast<std::int32_t>(plan.start_pos) + T;
        target_runner_->forward_causal(state_, workspace_, T, max_kv, fopts, stream_);

        if (need_dflash_taps && dflash_runner_) {
            dflash_runner_->ingest_context(state_, workspace_, plan.active_slot,
                                           workspace_.positions, T, stream_);
        }

        if (plan.is_final_chunk) {
            kernels::SamplingConfig scfg = to_device_sampling(ctx.sampling, plan.active_slot);
            CUDA_CHECK(cudaMemcpyAsync(workspace_.sampling_cfgs, &scfg, sizeof(scfg),
                                       cudaMemcpyHostToDevice, stream_));
            const std::int32_t last_pos = max_kv - 1;
            CUDA_CHECK(cudaMemcpyAsync(workspace_.positions, &last_pos, sizeof(last_pos),
                                       cudaMemcpyHostToDevice, stream_));

            const std::uint32_t* mask_ptr = nullptr;
            if (ctx.grammar && ctx.output_session->in_user_content_channel() &&
                ctx.grammar->needs_token_mask()) {
                std::vector<std::uint32_t> hmask(workspace_.mask_stride_words, 0u);
                ctx.grammar->fill_token_mask(hmask.data(), hmask.size());
                CUDA_CHECK(cudaMemcpyAsync(workspace_.logit_masks, hmask.data(),
                                           hmask.size() * sizeof(std::uint32_t),
                                           cudaMemcpyHostToDevice, stream_));
                mask_ptr = workspace_.logit_masks;
            }

            kernels::sample_tokens(workspace_.logits, 1, dims::kVocab, dims::kVocab,
                                   workspace_.sampling_cfgs, false, workspace_.positions,
                                   kernels::kSamplePurposePrefill, workspace_.sampled_out,
                                   workspace_.sampling_ws, workspace_.sampling_ws_bytes,
                                   stream_, true, mask_ptr, nullptr, workspace_.mask_stride_words);

            std::int32_t first_tok = 0;
            CUDA_CHECK(cudaMemcpyAsync(&first_tok, workspace_.sampled_out, sizeof(first_tok),
                                       cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaStreamSynchronize(stream_));

            const auto t1 = std::chrono::steady_clock::now();
            ctx.prefill_seconds += std::chrono::duration<double>(t1 - t0).count();
            ctx.first_token_time = t1;

            // Feed first generated token through OutputSession & grammar.
            ctx.generated_tokens.push_back(first_tok);
            HandleSink sink(*ctx.handle);
            const bool stopped = ctx.output_session->push_token(first_tok, &sink);
            if (ctx.grammar && ctx.output_session->in_user_content_channel()) {
                ctx.grammar->advance_token(first_tok);
            }

            res.first_generated_token = first_tok;
            if (stopped || ctx.generated_tokens.size() >= ctx.options.execution.requested_output_tokens) {
                res.finished      = true;
                res.finish_reason = stopped ? FinishReason::StopToken : FinishReason::OutputLimit;
            }
        } else {
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            const auto t1 = std::chrono::steady_clock::now();
            ctx.prefill_seconds += std::chrono::duration<double>(t1 - t0).count();
        }

        {
            std::lock_guard lock(stats_mu_);
            stats_.computed_prefill_tokens += T;
            if (plan.is_final_chunk) {
                stats_.reused_prompt_tokens += ctx.reused_prompt_tokens;
                stats_.total_prompt_tokens += ctx.prompt_state->summary.prompt_tokens;
                stats_.committed_decode_tokens += 1;
            }
            stats_.prefill_seconds += std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t0).count();
        }

        return res;
    }

    // Single-sequence speculative decode (DFlash-2 chain / 16-node tree / PromptLookup) OR plain decode.
    void run_decode_single(const cache::StepPlan::DecodeEntry& entry,
                           std::vector<cache::DecodeStepResult>& results) {
        auto it = active_reqs_.find(entry.request_id);
        if (it == active_reqs_.end()) return;
        ActiveRequestContext& ctx = *it->second;
        const auto t0             = std::chrono::steady_clock::now();

        if (!entry.kv_pages_delta.empty()) {
            state_.set_slot_pages(entry.active_slot, entry.block_table_offset,
                                  entry.kv_pages_delta, stream_);
        }

        const bool grammar_constrain =
            ctx.grammar && ctx.output_session->in_user_content_channel() &&
            ctx.grammar->needs_token_mask();

        const std::uint32_t max_out = ctx.options.execution.requested_output_tokens;
        const std::uint32_t rem_out =
            (ctx.generated_tokens.size() < max_out)
                ? static_cast<std::uint32_t>(max_out - ctx.generated_tokens.size())
                : 0u;
        const std::uint32_t rem_ctx =
            (entry.pos + 1 < opts_.max_context) ? (opts_.max_context - entry.pos - 1) : 0u;
        const std::int32_t max_drafts_allowed = static_cast<std::int32_t>(
            std::min<std::uint32_t>({static_cast<std::uint32_t>(dims::kDflashDraftSlots),
                                     rem_out > 0 ? rem_out - 1 : 0u,
                                     rem_ctx}));

        const bool spec_enabled =
            (opts_.speculative.backend != SpeculativeBackend::None) && !grammar_constrain &&
            max_drafts_allowed >= 1;

        std::vector<TokenId> newly_accepted;
        bool used_dflash = false;
        bool used_lookup = false;
        bool used_tree   = false;
        std::int32_t drafted_k = 0;

        if (!spec_enabled) {
            // Plain 1-token CUDA-graphed decode step.
            const std::int32_t tok = entry.last_token;
            const std::int32_t pos = static_cast<std::int32_t>(entry.pos);
            CUDA_CHECK(cudaMemcpyAsync(workspace_.token_ids, &tok, 4, cudaMemcpyHostToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(workspace_.positions, &pos, 4, cudaMemcpyHostToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(workspace_.seq_slots, &entry.active_slot, 4,
                                       cudaMemcpyHostToDevice, stream_));

            model::TargetForwardOptions fopts;
            fopts.use_static_mlp_scales = opts_.use_static_mlp_scales;
            fopts.capture_dflash_taps   = weights_.dflash.loaded && entry.enable_dflash;
            fopts.compute_logits        = true;
            fopts.num_logit_rows        = 1;

            target_runner_->forward_causal(state_, workspace_, 1, pos + 1, fopts, stream_);

            if (fopts.capture_dflash_taps && dflash_runner_) {
                dflash_runner_->ingest_context(state_, workspace_, entry.active_slot,
                                               workspace_.positions, 1, stream_);
            }

            kernels::SamplingConfig scfg = to_device_sampling(ctx.sampling, entry.active_slot);
            CUDA_CHECK(cudaMemcpyAsync(workspace_.sampling_cfgs, &scfg, sizeof(scfg),
                                       cudaMemcpyHostToDevice, stream_));

            const std::uint32_t* mask_ptr = nullptr;
            if (grammar_constrain) {
                std::vector<std::uint32_t> hmask(workspace_.mask_stride_words, 0u);
                ctx.grammar->fill_token_mask(hmask.data(), hmask.size());
                CUDA_CHECK(cudaMemcpyAsync(workspace_.logit_masks, hmask.data(),
                                           hmask.size() * sizeof(std::uint32_t),
                                           cudaMemcpyHostToDevice, stream_));
                mask_ptr = workspace_.logit_masks;
            }

            kernels::sample_tokens(workspace_.logits, 1, dims::kVocab, dims::kVocab,
                                   workspace_.sampling_cfgs, false, workspace_.positions,
                                   kernels::kSamplePurposeDecode, workspace_.sampled_out,
                                   workspace_.sampling_ws, workspace_.sampling_ws_bytes,
                                   stream_, true, mask_ptr, nullptr, workspace_.mask_stride_words);

            std::int32_t next_tok = 0;
            CUDA_CHECK(cudaMemcpyAsync(&next_tok, workspace_.sampled_out, 4,
                                       cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            newly_accepted.push_back(next_tok);
            ctx.spec_stats.plain_steps += 1;
        } else {
            // Check draft-free PromptLookup first if enabled.
            std::vector<TokenId> lookup_buf(max_drafts_allowed);
            std::uint32_t lookup_n = 0;
            const auto history     = scheduler_->decode_context(entry);
            if (opts_.speculative.enable_lookup_rounds && !history.empty()) {
                lookup_n = ctx.lookup.propose(history, lookup_buf);
            }
            const bool run_lookup_only =
                (opts_.speculative.backend == SpeculativeBackend::Lookup && lookup_n > 0) ||
                (opts_.speculative.enable_lookup_rounds && lookup_n >= 4 && ctx.lookup.confident()) ||
                (!weights_.dflash.loaded && lookup_n > 0);

            auto* dslot = state_.slot_spec(entry.active_slot);
            model::DeviceSpecSlotState hslot{};
            hslot.anchor   = entry.last_token;
            hslot.length   = static_cast<std::int32_t>(entry.pos);
            hslot.base_pos = static_cast<std::int32_t>(entry.pos);

            const bool use_dflash_tree =
                !run_lookup_only && weights_.dflash.loaded && entry.enable_dflash &&
                opts_.speculative.enable_verify_tree && max_drafts_allowed == dims::kDflashDraftSlots &&
                !(ctx.sampling.temperature > 0.0f);  // greedy 16-node best-first tree!

            if (use_dflash_tree) {
                used_dflash = true;
                used_tree   = true;
                drafted_k   = dims::kDflashDraftSlots;

                CUDA_CHECK(cudaMemcpyAsync(dslot, &hslot, offsetof(model::DeviceSpecSlotState, drafts),
                                           cudaMemcpyHostToDevice, stream_));
                dflash_runner_->propose_tree(state_, workspace_, entry.active_slot,
                                             &dslot->anchor, &dslot->base_pos,
                                             dims::kDflashBlockSize, 1.0f, &dslot->tree, stream_);

                // Zero mid-round sync: populate token_ids & positions directly on GPU!
                constexpr std::int32_t M = dims::kDflashBlockSize;
                kernels::dflash_prepare_tree_verify_inputs(&dslot->tree, M, workspace_.token_ids,
                                                           workspace_.positions, stream_);

                model::TargetForwardOptions fopts;
                fopts.use_static_mlp_scales = opts_.use_static_mlp_scales;
                fopts.capture_dflash_taps   = true;
                fopts.compute_logits        = true;
                target_runner_->forward_tree(state_, workspace_, &dslot->tree, M,
                                             static_cast<std::int32_t>(entry.pos) + M, fopts, stream_);

                kernels::SamplingConfig scfg = to_device_sampling(ctx.sampling, entry.active_slot);
                CUDA_CHECK(cudaMemcpyAsync(workspace_.sampling_cfgs, &scfg, sizeof(scfg),
                                           cudaMemcpyHostToDevice, stream_));

                kernels::speculative_verify_tree(
                    workspace_.logits, dims::kVocab, dims::kVocab, &dslot->tree,
                    workspace_.sampling_cfgs, &dslot->length, &dslot->anchor,
                    dslot->licensed_tokens, &dslot->licensed_count, &dslot->accepted,
                    &dslot->tree_commit, workspace_.sampling_ws, workspace_.sampling_ws_bytes,
                    stream_);

                // Commit accepted tree path K/V across all 52 layers + gather accepted taps on GPU!
                target_runner_->commit_tree_kv(state_, workspace_, &dslot->tree_commit, stream_);
                __nv_bfloat16* gathered =
                    workspace_.df_taps + static_cast<std::size_t>(16) * dims::kDflashFcInCols;
                kernels::dflash_gather_tree_taps(workspace_.df_taps, &dslot->tree_commit,
                                                 gathered, workspace_.positions, stream_);

                // Single sync per round to read committed tokens & count!
                kernels::SpecTreeCommit hcommit{};
                CUDA_CHECK(cudaMemcpyAsync(&hcommit, &dslot->tree_commit, sizeof(hcommit),
                                           cudaMemcpyDeviceToHost, stream_));
                CUDA_CHECK(cudaStreamSynchronize(stream_));

                // Launch async context KV ingest directly from `gathered` (overlaps next round!).
                if (hcommit.count > 0) {
                    dflash_runner_->ingest_context(state_, workspace_, entry.active_slot,
                                                   workspace_.positions, hcommit.count, stream_,
                                                   gathered);
                }

                for (std::int32_t i = 0; i < hcommit.count; ++i) {
                    newly_accepted.push_back(hcommit.committed_tokens[i]);
                }
            } else {
                // Linear chain verification (either draft-free PromptLookup OR DFlash-2 chain
                // with full lossless T >= 0 coupled rejection sampling!).
                std::int32_t k = 0;
                if (run_lookup_only) {
                    used_lookup      = true;
                    k                = static_cast<std::int32_t>(lookup_n);
                    hslot.extent     = k;
                    hslot.draft_kind = 0;  // one-hot
                    for (std::int32_t i = 0; i < k; ++i) hslot.drafts[i] = lookup_buf[i];
                    CUDA_CHECK(cudaMemcpyAsync(dslot, &hslot,
                                               offsetof(model::DeviceSpecSlotState, draft_dists),
                                               cudaMemcpyHostToDevice, stream_));
                } else if (weights_.dflash.loaded && entry.enable_dflash) {
                    used_dflash = true;
                    const std::uint32_t cfg_k = opts_.speculative.max_dflash_drafts > 0
                                                    ? opts_.speculative.max_dflash_drafts
                                                    : static_cast<std::uint32_t>(dims::kDflashDraftSlots);
                    k                = std::min<std::int32_t>(max_drafts_allowed, static_cast<std::int32_t>(cfg_k));
                    hslot.extent     = k;
                    hslot.draft_kind = (ctx.sampling.temperature > 0.0f) ? 1 : 0;
                    CUDA_CHECK(cudaMemcpyAsync(dslot, &hslot,
                                               offsetof(model::DeviceSpecSlotState, drafts),
                                               cudaMemcpyHostToDevice, stream_));
                    dflash_runner_->propose_chain(
                        state_, workspace_, entry.active_slot, &dslot->anchor, &dslot->base_pos,
                        ctx.sampling.temperature, ctx.sampling.seed, ++ctx.draw_counter,
                        dslot->drafts, dslot->draft_dists, stream_);
                } else {
                    // No drafter available and no lookup match -> single-token step.
                    k = 0;
                }

                if (k == 0) {
                    const std::int32_t tok = entry.last_token;
                    const std::int32_t pos = static_cast<std::int32_t>(entry.pos);
                    CUDA_CHECK(cudaMemcpyAsync(workspace_.token_ids, &tok, 4, cudaMemcpyHostToDevice, stream_));
                    CUDA_CHECK(cudaMemcpyAsync(workspace_.positions, &pos, 4, cudaMemcpyHostToDevice, stream_));
                    CUDA_CHECK(cudaMemcpyAsync(workspace_.seq_slots, &entry.active_slot, 4,
                                               cudaMemcpyHostToDevice, stream_));
                    model::TargetForwardOptions fopts;
                    fopts.use_static_mlp_scales = opts_.use_static_mlp_scales;
                    fopts.capture_dflash_taps   = weights_.dflash.loaded && entry.enable_dflash;
                    fopts.compute_logits        = true;
                    target_runner_->forward_causal(state_, workspace_, 1, pos + 1, fopts, stream_);
                    kernels::SamplingConfig scfg = to_device_sampling(ctx.sampling, entry.active_slot);
                    CUDA_CHECK(cudaMemcpyAsync(workspace_.sampling_cfgs, &scfg, sizeof(scfg),
                                               cudaMemcpyHostToDevice, stream_));
                    kernels::sample_tokens(workspace_.logits, 1, dims::kVocab, dims::kVocab,
                                           workspace_.sampling_cfgs, false, workspace_.positions,
                                           kernels::kSamplePurposeDecode, workspace_.sampled_out,
                                           workspace_.sampling_ws, workspace_.sampling_ws_bytes,
                                           stream_, true);
                    std::int32_t next_tok = 0;
                    CUDA_CHECK(cudaMemcpyAsync(&next_tok, workspace_.sampled_out, 4,
                                               cudaMemcpyDeviceToHost, stream_));
                    CUDA_CHECK(cudaStreamSynchronize(stream_));
                    newly_accepted.push_back(next_tok);
                    ctx.spec_stats.plain_steps += 1;
                } else {
                    drafted_k            = k;
                    const std::int32_t T = k + 1;
                    // Zero mid-round sync: assemble [anchor, drafts[0..k-1]] directly on GPU!
                    kernels::dflash_prepare_chain_verify_inputs(
                        &dslot->anchor, &dslot->base_pos, dslot->drafts, k, entry.active_slot,
                        workspace_.token_ids, workspace_.positions, workspace_.seq_slots, stream_);

                    model::TargetForwardOptions fopts;
                    fopts.use_static_mlp_scales = opts_.use_static_mlp_scales;
                    fopts.capture_dflash_taps   = weights_.dflash.loaded && entry.enable_dflash;
                    fopts.compute_logits        = true;
                    fopts.num_logit_rows        = T;

                    target_runner_->forward_causal(state_, workspace_, T,
                                                   static_cast<std::int32_t>(entry.pos) + T,
                                                   fopts, stream_);

                    kernels::SamplingConfig scfg = to_device_sampling(ctx.sampling, entry.active_slot);
                    CUDA_CHECK(cudaMemcpyAsync(workspace_.sampling_cfgs, &scfg, sizeof(scfg),
                                               cudaMemcpyHostToDevice, stream_));

                    kernels::speculative_verify_chain(
                        workspace_.logits, dims::kVocab, dims::kVocab,
                        dslot->drafts, &dslot->extent, k, workspace_.sampling_cfgs,
                        &dslot->length, &dslot->anchor, dslot->licensed_tokens,
                        &dslot->licensed_count, &dslot->accepted,
                        workspace_.sampling_ws, workspace_.sampling_ws_bytes, stream_,
                        used_dflash ? dslot->draft_dists : nullptr, &dslot->draft_kind);

                    // Single sync per round!
                    std::int32_t licensed_n = 0;
                    std::int32_t out_toks[dims::kDflashBlockSize]{};
                    CUDA_CHECK(cudaMemcpyAsync(&licensed_n, &dslot->licensed_count, 4,
                                               cudaMemcpyDeviceToHost, stream_));
                    CUDA_CHECK(cudaMemcpyAsync(out_toks, dslot->licensed_tokens,
                                               sizeof(out_toks), cudaMemcpyDeviceToHost, stream_));
                    CUDA_CHECK(cudaStreamSynchronize(stream_));

                    // Async ingest of committed tokens' taps into DFlash-2 context KV (no extra sync!).
                    if (fopts.capture_dflash_taps && dflash_runner_ && licensed_n > 0) {
                        dflash_runner_->ingest_context(state_, workspace_, entry.active_slot,
                                                       workspace_.positions, licensed_n, stream_);
                    }

                    for (std::int32_t i = 0; i < licensed_n; ++i) newly_accepted.push_back(out_toks[i]);
                }
            }
        }

        if (opts_.speculative.enable_lookup_rounds && !newly_accepted.empty()) {
            ctx.lookup.observe(newly_accepted);
        }

        // Update speculative counters.
        if (drafted_k > 0) {
            const std::uint64_t acc = newly_accepted.empty() ? 0u : (newly_accepted.size() - 1);
            ctx.spec_stats.rounds += 1;
            ctx.spec_stats.drafted_tokens += drafted_k;
            ctx.spec_stats.accepted_tokens += acc;
            if (used_dflash) {
                ctx.spec_stats.dflash_rounds += 1;
                ctx.spec_stats.dflash_drafted += drafted_k;
                ctx.spec_stats.dflash_accepted += acc;
                if (used_tree) ctx.spec_stats.tree_rounds += 1;
            } else if (used_lookup) {
                ctx.spec_stats.lookup_rounds += 1;
                ctx.spec_stats.lookup_drafted += drafted_k;
                ctx.spec_stats.lookup_accepted += acc;
            }
            std::lock_guard lock(stats_mu_);
            if (used_dflash) {
                stats_.dflash_rounds += 1;
                stats_.dflash_drafted_tokens += drafted_k;
                stats_.dflash_accepted_tokens += acc;
                stats_.accepted_tokens_per_round_dflash =
                    double(stats_.dflash_accepted_tokens) / double(stats_.dflash_rounds);
            } else if (used_lookup) {
                stats_.lookup_rounds += 1;
                stats_.lookup_drafted_tokens += drafted_k;
                stats_.lookup_accepted_tokens += acc;
                stats_.accepted_tokens_per_round_lookup =
                    double(stats_.lookup_accepted_tokens) / double(stats_.lookup_rounds);
            }
        }

        // Stream accepted tokens through OutputSession, halting cleanly on stop/limit!
        cache::DecodeStepResult res;
        res.request_id = entry.request_id;
        HandleSink sink(*ctx.handle);
        for (TokenId tok : newly_accepted) {
            ctx.generated_tokens.push_back(tok);
            res.accepted_tokens.push_back(tok);
            const bool stopped = ctx.output_session->push_token(tok, &sink);
            if (ctx.grammar && ctx.output_session->in_user_content_channel()) {
                ctx.grammar->advance_token(tok);
            }
            if (stopped) {
                res.finished      = true;
                res.finish_reason = FinishReason::StopToken;
                break;
            }
            if (ctx.generated_tokens.size() >= max_out) {
                res.finished      = true;
                res.finish_reason = FinishReason::OutputLimit;
                break;
            }
        }

        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        ctx.decode_seconds += dt;
        {
            std::lock_guard lock(stats_mu_);
            stats_.committed_decode_tokens += res.accepted_tokens.size();
            stats_.decode_steps += 1;
            stats_.decode_seconds += dt;
        }
        results.push_back(std::move(res));
    }

    // Multi-session continuous-batching decode step (B > 1).
    void run_decode_batch(const std::vector<cache::StepPlan::DecodeEntry>& entries,
                          std::vector<cache::DecodeStepResult>& results) {
        const std::int32_t B = static_cast<std::int32_t>(entries.size());
        const auto t0        = std::chrono::steady_clock::now();

        std::vector<std::int32_t> h_ids(B), h_pos(B), h_slots(B), h_mask_idx(B, -1);
        std::vector<kernels::SamplingConfig> h_cfgs(B);
        std::vector<std::uint32_t> h_masks;
        std::int32_t num_masks = 0;
        std::int32_t max_kv    = 1;

        for (std::int32_t i = 0; i < B; ++i) {
            const auto& e = entries[i];
            if (!e.kv_pages_delta.empty()) {
                state_.set_slot_pages(e.active_slot, e.block_table_offset, e.kv_pages_delta, stream_);
            }
            h_ids[i]   = e.last_token;
            h_pos[i]   = static_cast<std::int32_t>(e.pos);
            h_slots[i] = e.active_slot;
            max_kv     = std::max(max_kv, h_pos[i] + 1);

            auto& ctx = *active_reqs_.at(e.request_id);
            h_cfgs[i] = to_device_sampling(ctx.sampling, e.active_slot);
            if (ctx.grammar && ctx.output_session->in_user_content_channel() &&
                ctx.grammar->needs_token_mask()) {
                h_mask_idx[i] = num_masks++;
                const std::size_t off = h_masks.size();
                h_masks.resize(off + workspace_.mask_stride_words, 0u);
                ctx.grammar->fill_token_mask(h_masks.data() + off, workspace_.mask_stride_words);
            }
        }

        CUDA_CHECK(cudaMemcpyAsync(workspace_.token_ids, h_ids.data(), B * 4,
                                   cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(workspace_.positions, h_pos.data(), B * 4,
                                   cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(workspace_.seq_slots, h_slots.data(), B * 4,
                                   cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(workspace_.sampling_cfgs, h_cfgs.data(),
                                   B * sizeof(kernels::SamplingConfig),
                                   cudaMemcpyHostToDevice, stream_));

        const std::uint32_t* mask_ptr     = nullptr;
        const std::int32_t* mask_idx_ptr  = nullptr;
        if (num_masks > 0) {
            CUDA_CHECK(cudaMemcpyAsync(workspace_.logit_masks, h_masks.data(),
                                       h_masks.size() * sizeof(std::uint32_t),
                                       cudaMemcpyHostToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(workspace_.mask_row_idx, h_mask_idx.data(), B * 4,
                                       cudaMemcpyHostToDevice, stream_));
            mask_ptr     = workspace_.logit_masks;
            mask_idx_ptr = workspace_.mask_row_idx;
        }

        model::TargetForwardOptions fopts;
        fopts.use_static_mlp_scales = opts_.use_static_mlp_scales;
        fopts.capture_dflash_taps   = weights_.dflash.loaded;
        fopts.compute_logits        = true;
        fopts.num_logit_rows        = B;

        target_runner_->forward_causal(state_, workspace_, B, max_kv, fopts, stream_);

        kernels::sample_tokens(workspace_.logits, B, dims::kVocab, dims::kVocab,
                               workspace_.sampling_cfgs, true, workspace_.positions,
                               kernels::kSamplePurposeDecode, workspace_.sampled_out,
                               workspace_.sampling_ws, workspace_.sampling_ws_bytes, stream_,
                               true, mask_ptr, mask_idx_ptr, workspace_.mask_stride_words);

        std::vector<std::int32_t> h_out(B);
        CUDA_CHECK(cudaMemcpyAsync(h_out.data(), workspace_.sampled_out, B * 4,
                                   cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));

        // Keep per-slot DFlash-2 rings fresh if any request later drops back to B == 1.
        if (fopts.capture_dflash_taps && dflash_runner_) {
            for (std::int32_t i = 0; i < B; ++i) {
                if (!entries[i].enable_dflash) continue;
                // Copy row i's tap into row 0? Simpler: call ingest_context on pointer offset!
                // (Wait: ingest_context uses ws.df_taps directly — swap/copy 66 KB D2D for B<=16.)
                if (i > 0) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        workspace_.df_taps,
                        workspace_.df_taps + static_cast<std::size_t>(i) * dims::kDflashFcInCols,
                        dims::kDflashFcInCols * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, stream_));
                }
                dflash_runner_->ingest_context(state_, workspace_, entries[i].active_slot,
                                               workspace_.positions + i, 1, stream_);
            }
            CUDA_CHECK(cudaStreamSynchronize(stream_));
        }

        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        for (std::int32_t i = 0; i < B; ++i) {
            auto& ctx = *active_reqs_.at(entries[i].request_id);
            ctx.decode_seconds += dt;
            ctx.spec_stats.plain_steps += 1;

            const TokenId tok = h_out[i];
            ctx.generated_tokens.push_back(tok);
            HandleSink sink(*ctx.handle);
            const bool stopped = ctx.output_session->push_token(tok, &sink);
            if (ctx.grammar && ctx.output_session->in_user_content_channel()) {
                ctx.grammar->advance_token(tok);
            }

            cache::DecodeStepResult res;
            res.request_id = entries[i].request_id;
            res.accepted_tokens.push_back(tok);
            if (stopped) {
                res.finished      = true;
                res.finish_reason = FinishReason::StopToken;
            } else if (ctx.generated_tokens.size() >= ctx.options.execution.requested_output_tokens) {
                res.finished      = true;
                res.finish_reason = FinishReason::OutputLimit;
            }
            results.push_back(std::move(res));
        }

        std::lock_guard lock(stats_mu_);
        stats_.committed_decode_tokens += B;
        stats_.decode_steps += 1;
        stats_.decode_seconds += dt;
    }

    void drain_completed() {
        const auto done = scheduler_->take_completed();
        const auto now  = std::chrono::steady_clock::now();
        for (const auto& info : done) {
            auto it = active_reqs_.find(info.request_id);
            if (it == active_reqs_.end()) continue;
            auto ctx = std::move(it->second);
            active_reqs_.erase(it);

            HandleSink sink(*ctx->handle);
            auto out_res = ctx->output_session->finish(info.finish_reason, &sink);

            GenerationResult gr;
            gr.prompt              = ctx->prompt_state->summary;
            gr.generated_token_ids = std::move(ctx->generated_tokens);
            gr.content             = std::move(out_res.content);
            gr.reasoning           = std::move(out_res.reasoning);
            gr.tool_calls          = std::move(out_res.tool_calls);
            gr.tool_call_parse     = out_res.tool_call_parse;
            gr.reasoning_tokens    = out_res.reasoning_tokens;
            gr.finish_reason       = out_res.finish_reason;
            gr.matched_stop_string = std::move(out_res.matched_stop_string);
            gr.reused_prompt_tokens = ctx->reused_prompt_tokens;
            gr.speculative          = ctx->spec_stats;
            gr.speculative.backend =
                weights_.dflash.loaded ? SpeculativeBackend::DFlash2 : opts_.speculative.backend;

            gr.timings.prepare_seconds         = ctx->prompt_state->text.stats.seconds;
            gr.timings.prefill_seconds         = ctx->prefill_seconds;
            gr.timings.decode_seconds          = ctx->decode_seconds;
            gr.timings.prompt_wall_seconds     = ctx->prefill_seconds;
            gr.timings.generation_wall_seconds = ctx->decode_seconds;
            gr.timings.total_seconds =
                std::chrono::duration<double>(now - ctx->submit_time).count();
            if (ctx->first_token_time.time_since_epoch().count() > 0) {
                gr.timings.first_token_seconds =
                    std::chrono::duration<double>(ctx->first_token_time - ctx->submit_time).count();
            }

            ctx->handle->finish_ok(std::move(gr));
            {
                std::lock_guard lock(stats_mu_);
                stats_.requests += 1;
            }
        }
    }

    void update_live_stats() {
        std::lock_guard lock(stats_mu_);
        const auto m                = scheduler_->metrics();
        stats_.waiting_requests     = static_cast<std::uint32_t>(m.waiting_requests);
        stats_.running_requests     = static_cast<std::uint32_t>(m.prefilling_requests + m.decoding_requests);
        stats_.active_request       = stats_.running_requests > 0;
        stats_.max_running_requests = static_cast<std::uint32_t>(state_.sizing.max_running_slots);
        stats_.used_kv_tokens       = static_cast<std::uint64_t>(kv_alloc_->used_pages()) * kernels::kKvPageSize;
        stats_.max_kv_tokens        = static_cast<std::uint64_t>(kv_alloc_->capacity_pages()) * kernels::kKvPageSize;
        stats_.used_swa_slots       = swa_pool_->used_slots();
        stats_.max_swa_slots        = swa_pool_->capacity();
        stats_.kv_cache_memory_gb   = double(state_.sizing.global_kv_bytes + state_.sizing.swa_pool_bytes) /
                                      double(1ull << 30);
        stats_.preemptions_total    = m.preemptions_total;
        stats_.cancelled_requests   = m.cancelled_requests;
    }

    void worker_loop() {
        try {
            CUDA_CHECK(cudaSetDevice(opts_.device));
            for (;;) {
                // 1. Drain incoming requests & cancellations
                {
                    std::unique_lock lock(queue_mu_);
                    if (incoming_.empty() && pending_cancels_.empty() && scheduler_->empty()) {
                        if (stopping_.load()) break;
                        queue_cv_.wait_for(lock, std::chrono::milliseconds(5));
                    }
                    for (auto cid : pending_cancels_) scheduler_->cancel_request(cid);
                    pending_cancels_.clear();

                    while (!incoming_.empty()) {
                        PendingJob job = std::move(incoming_.front());
                        incoming_.pop_front();
                        lock.unlock();

                        try {
                            auto ctx = std::make_unique<ActiveRequestContext>();
                            ctx->prompt_state = std::move(job.prompt_state);
                            ctx->options      = std::move(job.options);
                            ctx->handle       = std::move(job.handle);
                            ctx->submit_time  = job.submit_time;
                            ctx->sampling     = resolve_sampling(ctx->options.execution.sampling);

                            const std::uint32_t max_new =
                                ctx->options.execution.requested_output_tokens > 0
                                    ? ctx->options.execution.requested_output_tokens
                                    : 2048u;
                            ctx->options.execution.requested_output_tokens = max_new;

                            ctx->output_session = std::make_unique<text::OutputSession>(
                                frontend_.tokenizer(), ctx->options.stop, ctx->options.output,
                                ctx->prompt_state->text.tool_call_output);

                            if (ctx->options.execution.response_format.is_constrained()) {
                                auto schema = text::CompiledSchema::from_response_format(
                                    ctx->options.execution.response_format);
                                ctx->grammar.emplace(frontend_.vocab_index(), std::move(schema),
                                                     /*starts_in_reasoning=*/false, false);
                            }

                            cache::RequestSpec spec;
                            spec.prompt_tokens      = ctx->prompt_state->text.token_ids;
                            spec.max_new_tokens     = max_new;
                            spec.sampling           = ctx->sampling;
                            spec.allow_prefix_reuse = ctx->options.execution.allow_prefix_reuse &&
                                                      ctx->prompt_state->text.allow_prefix_reuse &&
                                                      !ctx->prompt_state->text.has_vision();
                            spec.enable_dflash      = weights_.dflash.loaded &&
                                                      opts_.speculative.backend != SpeculativeBackend::None;
                            spec.has_vision         = ctx->prompt_state->text.has_vision();
                            spec.stop_tokens        = cfg_.text.eos_token_ids;
                            for (auto st : ctx->options.stop.token_ids) spec.stop_tokens.push_back(st);

                            const std::uint64_t sid = scheduler_->submit_request(std::move(spec));
                            ctx->sched_id             = sid;
                            ctx->handle->sched_req_id = sid;
                            active_reqs_.emplace(sid, std::move(ctx));
                        } catch (...) {
                            job.handle->finish_error(std::current_exception());
                        }
                        lock.lock();
                    }
                }

                if (stopping_.load() && scheduler_->empty()) break;

                // Check handle-level cancellations.
                for (auto& [sid, ctx] : active_reqs_) {
                    if (ctx->handle->cancelled.load()) scheduler_->cancel_request(sid);
                }

                // 2. Plan & execute next scheduler step
                cache::StepPlan plan = scheduler_->next_step();
                if (!plan.pre_ops.empty()) execute_checkpoint_ops(plan.pre_ops);

                if (plan.kind == cache::StepPlan::Kind::PrefillChunk) {
                    auto res = run_prefill_chunk(plan.prefill);
                    scheduler_->finish_prefill_chunk(res);
                } else if (plan.kind == cache::StepPlan::Kind::PrefillBatch) {
                    std::vector<cache::PrefillChunkResult> batch_res;
                    batch_res.reserve(plan.prefill_batch.size());
                    for (const auto& p : plan.prefill_batch) {
                        batch_res.push_back(run_prefill_chunk(p));
                    }
                    scheduler_->finish_prefill_batch(batch_res);
                } else if (plan.kind == cache::StepPlan::Kind::DecodeBatch) {
                    std::vector<cache::DecodeStepResult> dec_res;
                    dec_res.reserve(plan.decode_entries.size());
                    if (plan.decode_entries.size() == 1) {
                        run_decode_single(plan.decode_entries[0], dec_res);
                    } else if (!plan.decode_entries.empty()) {
                        run_decode_batch(plan.decode_entries, dec_res);
                    }
                    auto gen_end_ops = scheduler_->finish_decode_step(dec_res);
                    if (!gen_end_ops.empty()) {
                        execute_checkpoint_ops(gen_end_ops);
                        CUDA_CHECK(cudaStreamSynchronize(stream_));
                    }
                }

                if (!plan.post_ops.empty()) {
                    execute_checkpoint_ops(plan.post_ops);
                    CUDA_CHECK(cudaStreamSynchronize(stream_));
                }

                drain_completed();
                update_live_stats();
            }
        } catch (const std::exception& e) {
            spdlog::error("Engine worker fatal error: {}", e.what());
            failed_.store(true);
            auto ep = std::current_exception();
            for (auto& [_, ctx] : active_reqs_) ctx->handle->finish_error(ep);
            active_reqs_.clear();
        }
    }

    EngineOptions opts_;
    model::ModelConfig cfg_;
    text::Frontend frontend_;
    model::LoadedWeights weights_;
    model::ModelState state_;
    model::ModelWorkspace workspace_;
    std::unique_ptr<model::TargetRunner> target_runner_;
    std::unique_ptr<model::DflashRunner> dflash_runner_;
    std::unique_ptr<model::VisionEncoder> vision_encoder_;

    std::unique_ptr<cache::KvBlockAllocator> kv_alloc_;
    std::unique_ptr<cache::ActiveSlotPool> active_pool_;
    std::unique_ptr<cache::SwaCheckpointPool> swa_pool_;
    std::unique_ptr<cache::DFlashTipCache> dflash_tips_;
    std::unique_ptr<cache::RadixTree> radix_;
    std::unique_ptr<cache::Scheduler> scheduler_;

    cudaStream_t stream_              = nullptr;
    std::size_t total_device_bytes_   = 0;
    std::size_t free_at_start_        = 0;
    LoadSummary load_summary_;

    std::mutex queue_mu_;
    std::condition_variable queue_cv_;
    std::deque<PendingJob> incoming_;
    std::vector<std::uint64_t> pending_cancels_;
    std::unordered_map<std::uint64_t, std::unique_ptr<ActiveRequestContext>> active_reqs_;

    mutable std::mutex stats_mu_;
    RuntimeStats stats_;

    std::atomic<bool> stopping_{false};
    std::atomic<bool> failed_{false};
    std::thread worker_;
};

// =============================================================================
// GenerationHandle methods
// =============================================================================
void GenerationHandle::cancel() noexcept {
    if (!state_) return;
    state_->cancelled.store(true);
    if (auto eng = state_->engine.lock()) {
        eng->cancel_by_sched_id(state_->sched_req_id);
    }
    state_->cv.notify_all();
}

GenerationResult GenerationHandle::wait(OutputSink* sink) {
    if (!state_) throw std::logic_error("GenerationHandle::wait on empty handle");
    bool delivered_start = false;
    for (;;) {
        std::deque<OutputDelta> batch;
        bool need_start = false;
        GenerationStart start_copy;
        bool done = false;
        std::exception_ptr err;
        {
            std::unique_lock lock(state_->mu);
            state_->cv.wait(lock, [&] {
                return state_->completed || !state_->deltas.empty() ||
                       (state_->started && !delivered_start);
            });
            if (state_->started && !delivered_start) {
                need_start      = true;
                start_copy      = state_->start_info;
                delivered_start = true;
            }
            batch.swap(state_->deltas);
            done = state_->completed;
            err  = state_->error;
        }
        if (sink != nullptr) {
            if (need_start) sink->start(start_copy);
            for (auto& d : batch) sink->publish(std::move(d));
        }
        if (done) {
            if (err) std::rethrow_exception(err);
            return std::move(state_->result);
        }
    }
}

// =============================================================================
// Engine public methods
// =============================================================================
Engine::Engine(EngineOptions options) : impl_(std::make_shared<Impl>(std::move(options))) {}
Engine::Engine(Engine&&) noexcept            = default;
Engine& Engine::operator=(Engine&&) noexcept = default;
Engine::~Engine()                            = default;

PreparedPrompt Engine::prepare(PromptInput input, const PreparationControl& control) const {
    return impl_->prepare(std::move(input), control);
}
PreparedPrompt Engine::prepare_tokens(std::span<const TokenId> token_ids,
                                      bool allow_prefix_reuse) const {
    return impl_->prepare_tokens(token_ids, allow_prefix_reuse);
}
std::uint32_t Engine::count_tokens(PromptInput input, const PreparationControl& control) const {
    return impl_->count_tokens(std::move(input), control);
}
ModelSamplingDefaults Engine::sampling_defaults() const { return impl_->sampling_defaults(); }

GenerationHandle Engine::submit(PreparedPrompt prompt, RequestOptions options,
                                OutputConsumerMode consumer_mode,
                                GenerationObservationOptions observation,
                                std::chrono::steady_clock::time_point pending_deadline) {
    return impl_->submit(std::move(prompt), std::move(options), consumer_mode, observation,
                         pending_deadline);
}

GenerationResult Engine::generate(PreparedPrompt prompt, RequestOptions options, OutputSink* sink,
                                  const CancellationView& cancellation) {
    auto handle = submit(std::move(prompt), std::move(options),
                         sink ? OutputConsumerMode::Streaming : OutputConsumerMode::Aggregate);
    (void)cancellation;
    return handle.wait(sink);
}

const EngineOptions& Engine::options() const { return impl_->options(); }
LoadSummary Engine::load_summary() const { return impl_->load_summary(); }
MemorySummary Engine::memory_summary() const { return impl_->memory_summary(); }
RuntimeStats Engine::runtime_stats() const { return impl_->runtime_stats(); }
bool Engine::is_available() const { return impl_->is_available(); }
bool Engine::has_failed() const { return impl_->has_failed(); }
void Engine::request_stop() { impl_->request_stop(); }
void Engine::reset_memory_peaks() noexcept {}
void Engine::note_prepare_begin() const noexcept {}
void Engine::note_prepare_end() const noexcept {}

}  // namespace glimmerengine
