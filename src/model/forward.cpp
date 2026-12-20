#include "model/forward.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/attention/attention.h"
#include "kernels/dflash/dflash.h"
#include "kernels/nvfp4/nvfp4.h"

#include <algorithm>
#include <stdexcept>

namespace glimmerengine::model {
namespace {

// Returns DFlash-2 tap index 0..4 if layer is in {1, 13, 25, 37, 49}, else -1.
constexpr std::int32_t dflash_tap_index(std::int32_t layer) noexcept {
    for (std::int32_t i = 0; i < dims::kDflashLayers; ++i) {
        if (dims::kDflashTapLayers[i] == layer) return i;
    }
    return -1;
}

// Bucket max_kv_len to power-of-two upper bounds for CUDA graph reuse (Split-KV split count
// only depends on max_kv_len coarsely, and attention bounds every token cleanly by positions[t]).
std::int32_t kv_len_bucket(std::int32_t max_kv_len) noexcept {
    if (max_kv_len <= 2048) return 2048;
    if (max_kv_len <= 8192) return 8192;
    if (max_kv_len <= 32768) return 32768;
    if (max_kv_len <= 131072) return 131072;
    if (max_kv_len <= 524288) return 524288;
    return dims::kMaxPos;
}

}  // namespace

TargetRunner::TargetRunner(const TextConfig& cfg, const TargetWeights& weights, bool use_cuda_graph)
    : cfg_(cfg), w_(weights), use_cuda_graph_(use_cuda_graph) {}

void TargetRunner::clear_graphs() noexcept { graphs_.clear(); }

void TargetRunner::run_causal_eager(ModelState& state, ModelWorkspace& ws,
                                    std::int32_t T, std::int32_t max_kv_len,
                                    const TargetForwardOptions& opts, cudaStream_t stream) {
    // 1. NVFP4 Embed lookup + weightless RMSNorm (eps=1e-5)
    kernels::embed_nvfp4_lookup_norm(ws.token_ids, w_.embed_tokens, ws.hidden, T,
                                     cfg_.rms_norm_eps, cfg_.normalize_tok_embeddings, stream);

    if (opts.vision_embeds != nullptr && opts.num_vision_tokens > 0) {
        kernels::scatter_vision_embeds(ws.token_ids, cfg_.image_token_id, opts.vision_embeds,
                                       opts.num_vision_tokens, ws.hidden, T, dims::kHidden, stream);
    }

    const std::int32_t end_layer = (opts.stop_after_layer >= 0 && opts.stop_after_layer < dims::kLayers)
                                       ? (opts.stop_after_layer + 1)
                                       : dims::kLayers;

    // 2. 52 Muse Glimmer 1.5 Transformer layers
    for (std::int32_t l = 0; l < end_layer; ++l) {
        const auto& lw = w_.layers[l];

        // DFlash-2 tap capture BEFORE entering layers {1, 13, 25, 37, 49}.
        if (opts.capture_dflash_taps && ws.df_taps != nullptr) {
            const std::int32_t tap = dflash_tap_index(l);
            if (tap >= 0) {
                kernels::dflash_capture_tap(ws.hidden, ws.df_taps, T, tap, stream);
            }
        }

        // 2a. Pre-attention RMSNorm (1 + w, eps=1e-5)
        kernels::rmsnorm_bf16(ws.hidden, lw.input_layernorm_w, ws.normed, T, dims::kHidden,
                              cfg_.rms_norm_eps, w_.per_layer_norms_are_offset, stream);

        // 2b. Q/K/V/Gate W4A16 NVFP4 projection + weightless QK RMSNorm + NeoX RoPE (SWA only)
        const bool is_swa = dims::is_swa_layer(l);
        if (lw.qkvg_is_fused) {
            kernels::nvfp4_linear_w4a16(ws.normed, lw.qkvg_fused, ws.qkvg, T, stream);
            kernels::qkvg_split_qk_norm_rope(ws.qkvg, ws.positions, ws.q, ws.k, ws.v, ws.gate,
                                             T, is_swa, cfg_.rope_theta, cfg_.rms_norm_eps, stream);
        } else {
            kernels::nvfp4_linear_w4a16(ws.normed, lw.q_proj, ws.q, T, stream);
            kernels::nvfp4_linear_w4a16(ws.normed, lw.k_proj, ws.k, T, stream);
            kernels::nvfp4_linear_w4a16(ws.normed, lw.v_proj, ws.v, T, stream);
            kernels::nvfp4_linear_w4a16(ws.normed, lw.gate_proj, ws.gate, T, stream);
            kernels::qk_norm_rope_inplace(ws.q, ws.k, ws.positions, T, is_swa, cfg_.rope_theta,
                                          cfg_.rms_norm_eps, stream);
        }

        // 2c. KV append + Attention (fused with output * sigmoid(gate))
        if (is_swa) {
            const std::int32_t swa_l = dims::swa_layer_index(l);
            kernels::swa_kv_append(ws.k, ws.v, ws.positions, ws.seq_slots,
                                   state.swa_active, swa_l, T, stream);
            kernels::swa_attention_forward(ws.q, ws.gate, ws.positions, ws.seq_slots,
                                           state.swa_active, swa_l, T, cfg_.attn_scale,
                                           ws.attn_out, stream);
        } else {
            const std::int32_t glob_l = dims::global_layer_index(l);
            kernels::global_kv_append(ws.k, ws.v, ws.positions, ws.seq_slots,
                                      state.block_tables, state.block_table_stride,
                                      state.global_kv, glob_l, T, stream);
            kernels::global_attention_forward(ws.q, ws.gate, ws.positions, ws.seq_slots,
                                              state.block_tables, state.block_table_stride,
                                              state.global_kv, glob_l, T, max_kv_len,
                                              cfg_.attn_scale, ws.attn_split, ws.attn_out, stream);
        }

        // 2d. o_proj (W4A16 NVFP4) + post_attention_layernorm (eps=1e-8, 1+w) + residual add
        kernels::nvfp4_linear_w4a16(ws.attn_out, lw.o_proj, ws.proj_out, T, stream);
        kernels::post_rmsnorm_residual_add(ws.proj_out, lw.post_attention_layernorm_w,
                                           ws.hidden, T, dims::kHidden, cfg_.post_norm_eps, stream);

        // 2e. Pre-FFN RMSNorm (1 + w, eps=1e-5) + W4A4 NVFP4 activation quant (QAT-native dynamic)
        const float gu_static_scale = opts.use_static_mlp_scales
                                          ? (lw.gate_up_is_fused ? lw.gate_up_fused.input_scale
                                                                 : lw.mlp_gate_proj.input_scale)
                                          : 0.0f;
        kernels::Nvfp4Activation act = ws.act_nvfp4;
        act.static_scale_2           = gu_static_scale;
        if (w_.per_layer_norms_are_offset) {
            kernels::rmsnorm_offset_quantize_nvfp4(ws.hidden, lw.pre_feedforward_layernorm_w,
                                                   act, T, dims::kHidden, cfg_.rms_norm_eps,
                                                   gu_static_scale, stream);
        } else {
            kernels::rmsnorm_bf16(ws.hidden, lw.pre_feedforward_layernorm_w, ws.normed, T,
                                  dims::kHidden, cfg_.rms_norm_eps, false, stream);
            kernels::nvfp4_quantize_activations(ws.normed, act, T, dims::kHidden,
                                                gu_static_scale, stream);
        }

        // 2f. MLP gate_up (W4A4 NVFP4) -> SwiGLU + NVFP4 quant -> down_proj (W4A4 NVFP4)
        const float dn_static_scale = opts.use_static_mlp_scales ? lw.mlp_down_proj.input_scale : 0.0f;
        kernels::Nvfp4Activation down_act = ws.act_nvfp4;
        down_act.static_scale_2           = dn_static_scale;

        if (lw.gate_up_is_fused) {
            kernels::nvfp4_linear_w4a4(act, lw.gate_up_fused, ws.gate_up, T, stream);
            kernels::swiglu_and_quantize_nvfp4(ws.gate_up, down_act, T, dims::kInter,
                                               dn_static_scale, stream);
        } else {
            __nv_bfloat16* g_buf = ws.gate_up;
            __nv_bfloat16* u_buf = ws.gate_up + static_cast<std::size_t>(T) * dims::kInter;
            kernels::nvfp4_linear_w4a4(act, lw.mlp_gate_proj, g_buf, T, stream);
            kernels::nvfp4_linear_w4a4(act, lw.mlp_up_proj, u_buf, T, stream);
            kernels::swiglu_split_and_quantize_nvfp4(g_buf, u_buf, down_act, T, dims::kInter,
                                                     dn_static_scale, stream);
        }

        kernels::nvfp4_linear_w4a4(down_act, lw.mlp_down_proj, ws.proj_out, T, stream);

        // 2g. post_feedforward_layernorm (eps=1e-8, 1+w) + residual add
        kernels::post_rmsnorm_residual_add(ws.proj_out, lw.post_feedforward_layernorm_w,
                                           ws.hidden, T, dims::kHidden, cfg_.post_norm_eps, stream);
    }

    if (opts.stop_after_layer >= 0 || !opts.compute_logits) return;

    // 3. Final direct RMSNorm (NO +1 offset!) + W4A16 NVFP4 lm_head (output_multiplier + softcap 20)
    const std::int32_t logit_rows =
        (opts.num_logit_rows > 0 && opts.num_logit_rows < T) ? opts.num_logit_rows : T;
    const std::int32_t start_row = T - logit_rows;
    const __nv_bfloat16* h_tail  = ws.hidden + static_cast<std::size_t>(start_row) * dims::kHidden;

    kernels::rmsnorm_bf16(h_tail, w_.final_norm_w, ws.normed, logit_rows, dims::kHidden,
                          cfg_.rms_norm_eps, /*unit_offset=*/false, stream);
    kernels::nvfp4_lm_head(ws.normed, w_.lm_head, ws.logits, logit_rows,
                           cfg_.output_multiplier, cfg_.final_logit_softcapping, stream);
}

void TargetRunner::run_tree_eager(ModelState& state, ModelWorkspace& ws,
                                  const kernels::SpecTreeDesc* tree_dev,
                                  std::int32_t M, std::int32_t max_kv_len,
                                  const TargetForwardOptions& opts, cudaStream_t stream) {
    // Expects ws.token_ids[0..M) and ws.positions[0..M) already populated from tree_dev.
    kernels::embed_nvfp4_lookup_norm(ws.token_ids, w_.embed_tokens, ws.hidden, M,
                                     cfg_.rms_norm_eps, cfg_.normalize_tok_embeddings, stream);

    for (std::int32_t l = 0; l < dims::kLayers; ++l) {
        const auto& lw = w_.layers[l];

        if (opts.capture_dflash_taps && ws.df_taps != nullptr) {
            const std::int32_t tap = dflash_tap_index(l);
            if (tap >= 0) {
                kernels::dflash_capture_tap(ws.hidden, ws.df_taps, M, tap, stream);
            }
        }

        kernels::rmsnorm_bf16(ws.hidden, lw.input_layernorm_w, ws.normed, M, dims::kHidden,
                              cfg_.rms_norm_eps, w_.per_layer_norms_are_offset, stream);

        __nv_bfloat16* tk = ws.layer_tree_k(l);
        __nv_bfloat16* tv = ws.layer_tree_v(l);
        const bool is_swa = dims::is_swa_layer(l);

        if (lw.qkvg_is_fused) {
            kernels::nvfp4_linear_w4a16(ws.normed, lw.qkvg_fused, ws.qkvg, M, stream);
            kernels::qkvg_split_qk_norm_rope(ws.qkvg, ws.positions, ws.q, tk, tv, ws.gate,
                                             M, is_swa, cfg_.rope_theta, cfg_.rms_norm_eps, stream);
        } else {
            kernels::nvfp4_linear_w4a16(ws.normed, lw.q_proj, ws.q, M, stream);
            kernels::nvfp4_linear_w4a16(ws.normed, lw.k_proj, tk, M, stream);
            kernels::nvfp4_linear_w4a16(ws.normed, lw.v_proj, tv, M, stream);
            kernels::nvfp4_linear_w4a16(ws.normed, lw.gate_proj, ws.gate, M, stream);
            kernels::qk_norm_rope_inplace(ws.q, tk, ws.positions, M, is_swa, cfg_.rope_theta,
                                          cfg_.rms_norm_eps, stream);
        }

        if (is_swa) {
            kernels::swa_attention_tree_forward(ws.q, ws.gate, tk, tv, tree_dev,
                                                state.swa_active, dims::swa_layer_index(l), M,
                                                cfg_.attn_scale, ws.attn_out, stream);
        } else {
            kernels::global_attention_tree_forward(ws.q, ws.gate, tk, tv, tree_dev,
                                                   state.block_tables, state.block_table_stride,
                                                   state.global_kv, dims::global_layer_index(l),
                                                   M, max_kv_len, cfg_.attn_scale, ws.attn_split,
                                                   ws.attn_out, stream);
        }

        kernels::nvfp4_linear_w4a16(ws.attn_out, lw.o_proj, ws.proj_out, M, stream);
        kernels::post_rmsnorm_residual_add(ws.proj_out, lw.post_attention_layernorm_w,
                                           ws.hidden, M, dims::kHidden, cfg_.post_norm_eps, stream);

        const float gu_static = opts.use_static_mlp_scales
                                    ? (lw.gate_up_is_fused ? lw.gate_up_fused.input_scale
                                                           : lw.mlp_gate_proj.input_scale)
                                    : 0.0f;
        kernels::Nvfp4Activation act = ws.act_nvfp4;
        act.static_scale_2           = gu_static;
        kernels::rmsnorm_offset_quantize_nvfp4(ws.hidden, lw.pre_feedforward_layernorm_w,
                                               act, M, dims::kHidden, cfg_.rms_norm_eps,
                                               gu_static, stream);

        const float dn_static             = opts.use_static_mlp_scales ? lw.mlp_down_proj.input_scale : 0.0f;
        kernels::Nvfp4Activation down_act = ws.act_nvfp4;
        down_act.static_scale_2           = dn_static;

        if (lw.gate_up_is_fused) {
            kernels::nvfp4_linear_w4a4(act, lw.gate_up_fused, ws.gate_up, M, stream);
            kernels::swiglu_and_quantize_nvfp4(ws.gate_up, down_act, M, dims::kInter,
                                               dn_static, stream);
        } else {
            __nv_bfloat16* g_buf = ws.gate_up;
            __nv_bfloat16* u_buf = ws.gate_up + static_cast<std::size_t>(M) * dims::kInter;
            kernels::nvfp4_linear_w4a4(act, lw.mlp_gate_proj, g_buf, M, stream);
            kernels::nvfp4_linear_w4a4(act, lw.mlp_up_proj, u_buf, M, stream);
            kernels::swiglu_split_and_quantize_nvfp4(g_buf, u_buf, down_act, M, dims::kInter,
                                                     dn_static, stream);
        }
        kernels::nvfp4_linear_w4a4(down_act, lw.mlp_down_proj, ws.proj_out, M, stream);
        kernels::post_rmsnorm_residual_add(ws.proj_out, lw.post_feedforward_layernorm_w,
                                           ws.hidden, M, dims::kHidden, cfg_.post_norm_eps, stream);
    }

    if (!opts.compute_logits) return;
    kernels::rmsnorm_bf16(ws.hidden, w_.final_norm_w, ws.normed, M, dims::kHidden,
                          cfg_.rms_norm_eps, false, stream);
    kernels::nvfp4_lm_head(ws.normed, w_.lm_head, ws.logits, M,
                           cfg_.output_multiplier, cfg_.final_logit_softcapping, stream);
}

void TargetRunner::forward_causal(ModelState& state, ModelWorkspace& ws,
                                  std::int32_t T, std::int32_t max_kv_len,
                                  const TargetForwardOptions& opts, cudaStream_t stream) {
    const bool graph_eligible = use_cuda_graph_ && T <= 16 && opts.compute_logits &&
                                (opts.num_logit_rows == 0 || opts.num_logit_rows == T) &&
                                opts.vision_embeds == nullptr && opts.stop_after_layer < 0;
    if (!graph_eligible) {
        run_causal_eager(state, ws, T, max_kv_len, opts, stream);
        return;
    }

    const std::int32_t bucket = kv_len_bucket(max_kv_len);
    const GraphKey key{T, bucket, opts.capture_dflash_taps, opts.use_static_mlp_scales, false, nullptr};
    auto it = graphs_.find(key);
    if (it == graphs_.end()) {
        DecodeGraphDefinition def;
        def.capture(stream, [&] { run_causal_eager(state, ws, T, bucket, opts, stream); });
        DecodeGraphExecutable exec;
        exec.instantiate(def);
        exec.upload(stream);
        it = graphs_.emplace(key, std::move(exec)).first;
    }
    it->second.launch(stream);
}

void TargetRunner::forward_tree(ModelState& state, ModelWorkspace& ws,
                                const kernels::SpecTreeDesc* tree_dev,
                                std::int32_t M, std::int32_t max_kv_len,
                                const TargetForwardOptions& opts, cudaStream_t stream) {
    const bool graph_eligible = use_cuda_graph_ && M == dims::kDflashBlockSize &&
                                opts.compute_logits && tree_dev != nullptr;
    if (!graph_eligible) {
        run_tree_eager(state, ws, tree_dev, M, max_kv_len, opts, stream);
        return;
    }
    const std::int32_t bucket = kv_len_bucket(max_kv_len);
    const GraphKey key{M, bucket, opts.capture_dflash_taps, opts.use_static_mlp_scales, true, tree_dev};
    auto it = graphs_.find(key);
    if (it == graphs_.end()) {
        DecodeGraphDefinition def;
        def.capture(stream, [&] { run_tree_eager(state, ws, tree_dev, M, bucket, opts, stream); });
        DecodeGraphExecutable exec;
        exec.instantiate(def);
        exec.upload(stream);
        it = graphs_.emplace(key, std::move(exec)).first;
    }
    it->second.launch(stream);
}

void TargetRunner::commit_tree_kv(ModelState& state, const ModelWorkspace& ws,
                                  const kernels::SpecTreeCommit* commit_dev, cudaStream_t stream) {
    for (std::int32_t l = 0; l < dims::kLayers; ++l) {
        if (dims::is_swa_layer(l)) {
            kernels::swa_kv_tree_commit(ws.layer_tree_k(l), ws.layer_tree_v(l), commit_dev,
                                        state.swa_active, dims::swa_layer_index(l), stream);
        } else {
            kernels::global_kv_tree_commit(ws.layer_tree_k(l), ws.layer_tree_v(l), commit_dev,
                                           state.block_tables, state.block_table_stride,
                                           state.global_kv, dims::global_layer_index(l), stream);
        }
    }
}

}  // namespace glimmerengine::model
