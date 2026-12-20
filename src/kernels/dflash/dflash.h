#pragma once

// Muse Glimmer 1.5 DFlash-2 Drafter kernels:
//   - Target feature capture tap at entering layers {1, 13, 25, 37, 49} -> [T, 33280]
//   - Context KV ring write (5 layers, SWA-2048 cyclic BF16, Hkv=8, D=128, NeoX RoPE)
//   - Dynamic 2-tap grouped depthwise convolution (group_size=16, 416 groups, B=16)
//   - Non-causal symmetric SWA-2048 GQA attention (Hq=32, Hkv=8, D=128, scale=1/sqrt(128))
//   - CandidateSelector lattice scoring [15, 16, 16] + exact chain walk / 15-node tree builder

#include "core/model_dims.h"
#include "kernels/common/spec_tree.h"
#include "kernels/head/head.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace glimmerengine::kernels {

// 5-layer SWA-2048 cyclic BF16 KV cache for DFlash-2 active slots.
// Layout: [slot][5][2048][8][128] BF16 for K and V (40 MiB/slot total).
struct DflashKvPoolView {
    std::int32_t max_slots = 0;
    __nv_bfloat16* k_ring  = nullptr;
    __nv_bfloat16* v_ring  = nullptr;
};

// Copy entering hidden state [T, 6656] into packed tap slice `tap_idx` (0..4) of
// `tap_out` [T, 5 * 6656].
void dflash_capture_tap(const __nv_bfloat16* hidden, __nv_bfloat16* tap_out,
                        std::int32_t T, std::int32_t tap_idx, cudaStream_t stream);

// Split DFlash-2 QKV [T, 6144] (Q: 32*128, K: 8*128, V: 8*128), apply learned-weight
// per-head RMSNorm (eps=1e-5) to Q and K, and NeoX RoPE (theta=500000).
void dflash_qkv_split_qknorm_rope(const __nv_bfloat16* qkv,
                                  const __nv_bfloat16* q_norm_w,
                                  const __nv_bfloat16* k_norm_w,
                                  const std::int32_t* positions,
                                  __nv_bfloat16* q_out,
                                  __nv_bfloat16* k_out,
                                  __nv_bfloat16* v_out,
                                  std::int32_t T, float rope_theta, float rms_eps,
                                  cudaStream_t stream);

// Apply per-head learned k_norm + NeoX RoPE to context K [T, 8, 128] and scatter (K, V)
// into DFlash-2 SWA-2048 cyclic ring for layer `dflash_layer` (0..4) at `positions[0..T-1]`.
void dflash_context_kv_store(const __nv_bfloat16* k_raw, const __nv_bfloat16* v_raw,
                             const __nv_bfloat16* k_norm_w,
                             const std::int32_t* positions,
                             std::int32_t active_slot,
                             const DflashKvPoolView& pool,
                             std::int32_t dflash_layer,
                             std::int32_t T, float rope_theta, float rms_eps,
                             cudaStream_t stream);

// BF16 dense linear y[T, N] = x[T, K] @ W[N, K]^T (used for conv kernel_projection [1664, 6656]
// and candidate_selector hidden_projection [256, 6656]; small T = 16).
void bf16_linear_small_t(const __nv_bfloat16* x, const __nv_bfloat16* w,
                         __nv_bfloat16* out, std::int32_t T, std::int32_t N, std::int32_t K,
                         cudaStream_t stream);

// Grouped dynamic 2-tap depthwise conv across a block of `block_size` (16) tokens:
//   proj[T, 1664] is reshaped [T, 2(side), 2(tap), 416(groups)]
//   base[2, 6656] is base_kernel[side, :, :]
//   out[i, c] = (base[0, c] + proj[i, side, 0, g]) * x[i, c]
//             + ((i % block_size) >= 1 ? (base[1, c] + proj[i, side, 1, g]) * x[i-1, c] : 0)
void dflash_grouped_conv(const __nv_bfloat16* x,
                         const __nv_bfloat16* proj,
                         const __nv_bfloat16* base_side,
                         __nv_bfloat16* out,
                         std::int32_t T, std::int32_t block_size, std::int32_t side,
                         cudaStream_t stream);

// Fused DFlash residual add + plain RMSNorm:
//   residual[t, d] += sublayer_out[t, d];
//   out[t, d] = rmsnorm(residual[t, d], eps) * w[d];
void dflash_residual_add_rmsnorm(const __nv_bfloat16* sublayer_out,
                                 __nv_bfloat16* residual,
                                 const __nv_bfloat16* w,
                                 __nv_bfloat16* out,
                                 std::int32_t T, std::int32_t D, float eps,
                                 cudaStream_t stream);

// Non-causal symmetric SWA-2048 attention for one DFlash-2 block of B=16 tokens:
//   Each block token i (position pos0 + i) attends to:
//     1. Cached context tokens in `pool` at positions [max(0, pos0 + i - 2047) .. ctx_len)
//        (where ctx_len == pos0, i.e., all committed context strictly before the anchor), AND
//     2. All B=16 block tokens' own K/V (`block_k`, `block_v`, non-causal bidirectional!).
//   Uses Hq=32, Hkv=8 (GQA=4), head_dim=128, scale = 1/sqrt(128).
void dflash_block_attention(const __nv_bfloat16* block_q,
                            const __nv_bfloat16* block_k,
                            const __nv_bfloat16* block_v,
                            const std::int32_t* base_pos_dev,
                            std::int32_t active_slot,
                            const DflashKvPoolView& pool,
                            std::int32_t dflash_layer,
                            std::int32_t block_size,
                            __nv_bfloat16* out,
                            cudaStream_t stream);

// Extract exact top-K (K=16) (candidate_id, unary_logit) per slot from FP32 logits [slots, V].
// If `hot_token_ids` is non-null, maps local index r -> hot_token_ids[r].
void dflash_topk_candidates(const float* logits, std::int32_t slots, std::int32_t V,
                            const std::int32_t* hot_token_ids,
                            std::int32_t* candidate_ids_out,   // [slots, 16]
                            float* unary_logits_out,           // [slots, 16]
                            cudaStream_t stream);

// Score the DFlash-2 CandidateSelector transition lattice [slots=15, K=16, K=16]:
//   score[e, p, c] = unary_logits[e, c]
//                  + dot(pred_codebook[pred[e, p]] * proj_h[e], succ_codebook[cand[e, c]])
//   where pred[0, p] = *anchor_token_dev, pred[e, p] = candidate_ids[e-1, p] (e >= 1).
void dflash_selector_score_lattice(const __nv_bfloat16* pred_codebook,   // [V, 256]
                                   const __nv_bfloat16* succ_codebook,   // [V, 256]
                                   const __nv_bfloat16* proj_h,          // [slots, 256]
                                   const std::int32_t* candidate_ids,    // [slots, 16]
                                   const float* unary_logits,            // [slots, 16]
                                   const std::int32_t* anchor_token_dev, // [1]
                                   float* scores_out,                    // [slots, 16, 16]
                                   std::int32_t slots,
                                   cudaStream_t stream);

// Walk a single chain of `slots` (15) tokens from `scores [slots, 16, 16]`.
//   - temperature <= 0 (greedy): argmax walk; sets dists_out[e].n = 0 (one-hot)
//   - temperature > 0: softmax(scores / temperature) walk with SplitMix64 counter RNG;
//     populates `dists_out[0..slots)` directly for lossless speculative rejection sampling.
void dflash_selector_walk_chain(const std::int32_t* candidate_ids,  // [slots, 16]
                                const float* scores,                // [slots, 16, 16]
                                float temperature,
                                std::uint64_t seed,
                                const std::int32_t* base_pos_dev,
                                std::uint32_t draw_id,
                                std::int32_t* draft_tokens_out,     // [slots]
                                DraftDistribution* dists_out,       // [slots] (nullable)
                                std::int32_t slots,
                                cudaStream_t stream);

// Build a best-first 16-node `SpecTreeDesc` (node 0 = anchor, nodes 1..15 = highest-probability
// continuations across the DFlash-2 lattice). Ideal for lossless greedy / low-T verification where
// branching at uncertain positions boosts mean accepted tokens per step.
void dflash_selector_build_tree(const std::int32_t* candidate_ids,  // [slots, 16]
                                const float* scores,                // [slots, 16, 16]
                                const std::int32_t* anchor_token_dev,
                                const std::int32_t* base_pos_dev,
                                std::int32_t active_slot,
                                std::int32_t max_nodes,             // <= 16
                                float branch_temperature,           // e.g. 1.0f for log-prob scoring
                                SpecTreeDesc* tree_out,
                                cudaStream_t stream);

// Copy 5-layer DFlash SWA-2048 ring (40 MiB) between two slots (e.g., radix tip snapshot).
void dflash_kv_copy_slot(const DflashKvPoolView& src_pool, std::int32_t src_slot,
                         const DflashKvPoolView& dst_pool, std::int32_t dst_slot,
                         cudaStream_t stream);

// In-place learned QK RMSNorm + NeoX RoPE when q_proj / k_proj are unfused.
void dflash_qknorm_rope_inplace(__nv_bfloat16* q, __nv_bfloat16* k,
                                const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
                                const std::int32_t* positions, std::int32_t T,
                                float rope_theta, float rms_eps, cudaStream_t stream);

// Build DFlash-2 block inputs [anchor, mask, ..., mask] and [pos0, pos0+1, ...] on device.
void dflash_prepare_block_inputs(const std::int32_t* anchor_dev, const std::int32_t* base_pos_dev,
                                 std::int32_t mask_token_id, std::int32_t block_size,
                                 std::int32_t* ids_out, std::int32_t* pos_out,
                                 cudaStream_t stream);

// Assemble chain target-verify inputs [anchor, drafts[0..k-1]] and [pos0..pos0+k] on device (0 sync!).
void dflash_prepare_chain_verify_inputs(const std::int32_t* anchor_dev,
                                        const std::int32_t* base_pos_dev,
                                        const std::int32_t* drafts_dev,
                                        std::int32_t k, std::int32_t active_slot,
                                        std::int32_t* ids_out, std::int32_t* pos_out,
                                        std::int32_t* slots_out, cudaStream_t stream);

// Assemble tree target-verify inputs from `tree_dev` directly on device (0 sync!).
void dflash_prepare_tree_verify_inputs(const SpecTreeDesc* tree_dev, std::int32_t max_nodes,
                                       std::int32_t* ids_out, std::int32_t* pos_out,
                                       cudaStream_t stream);

// Gather accepted tree nodes' captured taps into contiguous rows before context KV ingestion.
void dflash_gather_tree_taps(const __nv_bfloat16* all_taps, const SpecTreeCommit* commit_dev,
                             __nv_bfloat16* out_taps, std::int32_t* out_positions,
                             cudaStream_t stream);

}  // namespace glimmerengine::kernels
