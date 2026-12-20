#include "model/dflash_runner.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/dflash/dflash.h"
#include "kernels/nvfp4/nvfp4.h"

#include <stdexcept>

namespace glimmerengine::model {

DflashRunner::DflashRunner(const TextConfig& target_cfg, const DflashConfig& dflash_cfg,
                           const TargetWeights& target_w, const DflashWeights& dflash_w,
                           bool use_cuda_graph)
    : target_cfg_(target_cfg),
      cfg_(dflash_cfg),
      tw_(target_w),
      dw_(dflash_w),
      use_cuda_graph_(use_cuda_graph) {}

void DflashRunner::ingest_context(ModelState& state, ModelWorkspace& ws, std::int32_t active_slot,
                                  const std::int32_t* positions_dev, std::int32_t N,
                                  cudaStream_t stream, const __nv_bfloat16* taps_override) {
    if (!dw_.loaded || N <= 0) return;

    // 1. fc [6656, 33280] W4A16 NVFP4 -> hidden_norm (plain RMSNorm, eps=1e-5)
    const __nv_bfloat16* taps = taps_override ? taps_override : ws.df_taps;
    kernels::nvfp4_linear_w4a16(taps, dw_.fc, ws.df_ctx_hidden, N, stream);
    kernels::rmsnorm_bf16(ws.df_ctx_hidden, dw_.hidden_norm_w, ws.df_ctx_hidden, N,
                          dims::kDflashHidden, cfg_.rms_norm_eps, /*unit_offset=*/false, stream);

    // 2. For each of the 5 DFlash layers: K/V proj only (skip Q!) -> learned k_norm + NeoX RoPE -> ring
    for (std::int32_t l = 0; l < dims::kDflashLayers; ++l) {
        const auto& lw = dw_.layers[l];
        kernels::nvfp4_linear_w4a16(ws.df_ctx_hidden, lw.k_proj, ws.df_ctx_k, N, stream);
        kernels::nvfp4_linear_w4a16(ws.df_ctx_hidden, lw.v_proj, ws.df_ctx_v, N, stream);
        kernels::dflash_context_kv_store(ws.df_ctx_k, ws.df_ctx_v, lw.k_norm_w, positions_dev,
                                         active_slot, state.dflash_active, l, N,
                                         cfg_.rope_theta, cfg_.rms_norm_eps, stream);
    }
}

void DflashRunner::run_backbone_and_lattice(ModelState& state, ModelWorkspace& ws,
                                            std::int32_t active_slot,
                                            const std::int32_t* anchor_dev,
                                            const std::int32_t* base_pos_dev,
                                            cudaStream_t stream) {
    if (!use_cuda_graph_) {
        run_backbone_and_lattice_eager(state, ws, active_slot, anchor_dev, base_pos_dev, stream);
        return;
    }
    const GraphKey key{active_slot, anchor_dev, base_pos_dev};
    auto it = backbone_graphs_.find(key);
    if (it == backbone_graphs_.end()) {
        DecodeGraphDefinition def;
        def.capture(stream, [&] {
            run_backbone_and_lattice_eager(state, ws, active_slot, anchor_dev, base_pos_dev, stream);
        });
        DecodeGraphExecutable exec;
        exec.instantiate(def);
        exec.upload(stream);
        it = backbone_graphs_.emplace(key, std::move(exec)).first;
    }
    it->second.launch(stream);
}

void DflashRunner::run_backbone_and_lattice_eager(ModelState& state, ModelWorkspace& ws,
                                                  std::int32_t active_slot,
                                                  const std::int32_t* anchor_dev,
                                                  const std::int32_t* base_pos_dev,
                                                  cudaStream_t stream) {
    const std::int32_t B     = cfg_.block_size;     // 16
    const std::int32_t slots = B - 1;               // 15
    constexpr std::int32_t D = dims::kDflashHidden; // 6656

    // 1. Prepare [anchor, mask, ..., mask] and [pos0, pos0+1, ..., pos0+15] on device.
    kernels::dflash_prepare_block_inputs(anchor_dev, base_pos_dev, cfg_.mask_token_id, B,
                                         ws.df_blk_ids, ws.df_blk_pos, stream);

    // 2. Shared target embed_tokens lookup (raw embeddings, NO embed_norm per SGLang DFlash2).
    kernels::embed_nvfp4_lookup_norm(ws.df_blk_ids, tw_.embed_tokens, ws.df_blk_residual, B,
                                     cfg_.rms_norm_eps, /*normalize=*/false, stream);

    // 3. 5 DFlash-2 layers (exact SGLang DFlashDecoderLayer order):
    //    pre-attn RMSNorm -> attention_conv.prepare -> QKV -> QK-norm+RoPE -> symmetric SWA-2048
    //    attn -> o_proj -> attention_conv.finish -> residual_add + post_attention_layernorm
    //    -> mlp_conv.prepare -> gate_up -> SwiGLU -> down_proj -> mlp_conv.finish -> residual_add
    kernels::rmsnorm_bf16(ws.df_blk_residual, dw_.layers[0].input_layernorm_w, ws.df_blk_hidden,
                          B, D, cfg_.rms_norm_eps, false, stream);

    for (std::int32_t l = 0; l < dims::kDflashLayers; ++l) {
        const auto& lw = dw_.layers[l];

        // Attention conv prepare: proj[16, 1664] = hidden[16, 6656] @ kernel_projection^T
        kernels::bf16_linear_small_t(ws.df_blk_hidden, lw.attention_conv.kernel_projection,
                                     ws.df_blk_proj, B, dims::kDflashConvProjRows, D, stream);
        kernels::dflash_grouped_conv(ws.df_blk_hidden, ws.df_blk_proj,
                                     lw.attention_conv.base_kernel,  // side 0: [2, 6656]
                                     ws.df_blk_conv, B, B, /*side=*/0, stream);

        // Self-attention (W4A16 NVFP4 QKV, learned QK-norm, NeoX RoPE, symmetric SWA-2048)
        if (lw.qkv_is_fused) {
            kernels::nvfp4_linear_w4a16(ws.df_blk_conv, lw.qkv_fused, ws.df_blk_qkv, B, stream);
            kernels::dflash_qkv_split_qknorm_rope(ws.df_blk_qkv, lw.q_norm_w, lw.k_norm_w,
                                                  ws.df_blk_pos, ws.df_blk_q, ws.df_blk_k,
                                                  ws.df_blk_v, B, cfg_.rope_theta,
                                                  cfg_.rms_norm_eps, stream);
        } else {
            kernels::nvfp4_linear_w4a16(ws.df_blk_conv, lw.q_proj, ws.df_blk_q, B, stream);
            kernels::nvfp4_linear_w4a16(ws.df_blk_conv, lw.k_proj, ws.df_blk_k, B, stream);
            kernels::nvfp4_linear_w4a16(ws.df_blk_conv, lw.v_proj, ws.df_blk_v, B, stream);
            kernels::dflash_qknorm_rope_inplace(ws.df_blk_q, ws.df_blk_k, lw.q_norm_w, lw.k_norm_w,
                                                ws.df_blk_pos, B, cfg_.rope_theta,
                                                cfg_.rms_norm_eps, stream);
        }

        kernels::dflash_block_attention(ws.df_blk_q, ws.df_blk_k, ws.df_blk_v, base_pos_dev,
                                        active_slot, state.dflash_active, l, B, ws.df_blk_attn,
                                        stream);
        kernels::nvfp4_linear_w4a16(ws.df_blk_attn, lw.o_proj, ws.df_blk_conv, B, stream);

        // Attention conv finish (side 1 offset = 2 * D BF16) + residual add + post_attn_layernorm
        kernels::dflash_grouped_conv(ws.df_blk_conv, ws.df_blk_proj,
                                     lw.attention_conv.base_kernel + 2 * D,
                                     ws.df_blk_hidden, B, B, /*side=*/1, stream);
        kernels::dflash_residual_add_rmsnorm(ws.df_blk_hidden, ws.df_blk_residual,
                                             lw.post_attention_layernorm_w, ws.df_blk_hidden,
                                             B, D, cfg_.rms_norm_eps, stream);

        // MLP conv prepare
        kernels::bf16_linear_small_t(ws.df_blk_hidden, lw.mlp_conv.kernel_projection,
                                     ws.df_blk_proj, B, dims::kDflashConvProjRows, D, stream);
        kernels::dflash_grouped_conv(ws.df_blk_hidden, ws.df_blk_proj,
                                     lw.mlp_conv.base_kernel,
                                     ws.df_blk_conv, B, B, /*side=*/0, stream);

        // MLP (W4A16 NVFP4 gate_up -> BF16 SwiGLU -> W4A16 NVFP4 down_proj)
        if (lw.gate_up_is_fused) {
            kernels::nvfp4_linear_w4a16(ws.df_blk_conv, lw.gate_up_fused, ws.df_blk_gate_up, B, stream);
            kernels::swiglu_bf16(ws.df_blk_gate_up, ws.df_blk_mlp_mid, B, dims::kDflashInter, stream);
        } else {
            __nv_bfloat16* g_buf = ws.df_blk_gate_up;
            __nv_bfloat16* u_buf = ws.df_blk_gate_up + static_cast<std::size_t>(B) * dims::kDflashInter;
            kernels::nvfp4_linear_w4a16(ws.df_blk_conv, lw.mlp_gate_proj, g_buf, B, stream);
            kernels::nvfp4_linear_w4a16(ws.df_blk_conv, lw.mlp_up_proj, u_buf, B, stream);
            kernels::swiglu_split_bf16(g_buf, u_buf, ws.df_blk_mlp_mid, B, dims::kDflashInter, stream);
        }
        kernels::nvfp4_linear_w4a16(ws.df_blk_mlp_mid, lw.mlp_down_proj, ws.df_blk_conv, B, stream);

        // MLP conv finish + residual add + next layer input_layernorm (or final norm)
        kernels::dflash_grouped_conv(ws.df_blk_conv, ws.df_blk_proj,
                                     lw.mlp_conv.base_kernel + 2 * D,
                                     ws.df_blk_hidden, B, B, /*side=*/1, stream);
        const __nv_bfloat16* next_norm =
            (l + 1 < dims::kDflashLayers) ? dw_.layers[l + 1].input_layernorm_w : dw_.norm_w;
        kernels::dflash_residual_add_rmsnorm(ws.df_blk_hidden, ws.df_blk_residual, next_norm,
                                             ws.df_blk_hidden, B, D, cfg_.rms_norm_eps, stream);
    }

    // 4. Proposal rows are block_hidden[1..15] (15 slots!).
    const __nv_bfloat16* pred_hidden = ws.df_blk_hidden + D;

    // 5. Shared target lm_head (or lossless hot-vocab subset) -> top-16 unary candidates.
    //    Per SGLang parse_dflash_draft_config, DFlash-2 uses draft_config.output_multiplier (default 1.0)
    //    and draft_config.final_logit_softcapping (default None), NOT the target's 0.196 / 20.0.
    if (tw_.hot_vocab_size > 0 && tw_.hot_lm_head.codes != nullptr) {
        kernels::nvfp4_lm_head(pred_hidden, tw_.hot_lm_head, ws.logits, slots,
                               cfg_.output_multiplier, cfg_.final_logit_softcapping,
                               stream);
        kernels::dflash_topk_candidates(ws.logits, slots, tw_.hot_vocab_size, tw_.hot_token_ids,
                                        ws.df_cand_ids, ws.df_unary_logits, stream);
    } else {
        kernels::nvfp4_lm_head(pred_hidden, tw_.lm_head, ws.logits, slots,
                               cfg_.output_multiplier, cfg_.final_logit_softcapping,
                               stream);
        kernels::dflash_topk_candidates(ws.logits, slots, dims::kVocab, nullptr,
                                        ws.df_cand_ids, ws.df_unary_logits, stream);
    }

    // 6. CandidateSelector: hidden_projection [256, 6656] + lattice scoring [15, 16, 16].
    kernels::bf16_linear_small_t(pred_hidden, dw_.hidden_projection, ws.df_sel_proj_h,
                                 slots, dims::kDflashSelectorRank, D, stream);
    kernels::dflash_selector_score_lattice(dw_.pred_codebook, dw_.succ_codebook, ws.df_sel_proj_h,
                                           ws.df_cand_ids, ws.df_unary_logits, anchor_dev,
                                           ws.df_lattice_scores, slots, stream);
}

void DflashRunner::propose_chain(ModelState& state, ModelWorkspace& ws, std::int32_t active_slot,
                                 const std::int32_t* anchor_dev, const std::int32_t* base_pos_dev,
                                 float temperature, std::uint64_t seed, std::uint32_t draw_id,
                                 std::int32_t* draft_tokens_out,
                                 kernels::DraftDistribution* dists_out, cudaStream_t stream) {
    run_backbone_and_lattice(state, ws, active_slot, anchor_dev, base_pos_dev, stream);
    const std::int32_t slots = cfg_.block_size - 1;
    kernels::dflash_selector_walk_chain(ws.df_cand_ids, ws.df_lattice_scores, temperature, seed,
                                        base_pos_dev, draw_id, draft_tokens_out, dists_out,
                                        slots, stream);
}

void DflashRunner::propose_tree(ModelState& state, ModelWorkspace& ws, std::int32_t active_slot,
                                const std::int32_t* anchor_dev, const std::int32_t* base_pos_dev,
                                std::int32_t max_nodes, float branch_temperature,
                                kernels::SpecTreeDesc* tree_out, cudaStream_t stream) {
    run_backbone_and_lattice(state, ws, active_slot, anchor_dev, base_pos_dev, stream);
    kernels::dflash_selector_build_tree(ws.df_cand_ids, ws.df_lattice_scores, anchor_dev,
                                        base_pos_dev, active_slot, max_nodes, branch_temperature,
                                        tree_out, stream);
}

}  // namespace glimmerengine::model
