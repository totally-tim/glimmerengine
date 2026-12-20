#pragma once

// Muse Glimmer 1.5 Attention & KV Cache kernels:
//   - Weightless QK RMSNorm (eps=1e-5) + NeoX RoPE (39 SWA layers, theta=500000) / NoPE (13 global)
//   - 39 SWA-2048 cyclic BF16 KV rings (78 MiB/slot) + snapshot save/restore for radix prefix hits
//   - 13 Global paged KV pools (64-tok pages): QAT-native unit-scale NVFP4, FP8, or BF16
//   - Causal prefill, batched decode/verify, and 16-node DFlash-2 tree-masked attention + commit

#include "core/model_dims.h"
#include "glimmerengine/types.h"
#include "kernels/common/spec_tree.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace glimmerengine::kernels {

inline constexpr std::int32_t kKvPageSize  = 64;
inline constexpr std::int32_t kKvPageShift = 6;
inline constexpr std::int32_t kKvPageMask  = 63;

// Unified view of the 13-layer paged global KV pool (exactly one representation active).
struct GlobalKvPoolView {
    KvCacheStorage storage = KvCacheStorage::Nvfp4;
    std::int32_t num_pages = 0;

    // Nvfp4: [num_pages][13][64][2][64] codes + [num_pages][13][64][2][8] E4M3 scales
    std::uint8_t* k_codes  = nullptr;
    std::uint8_t* v_codes  = nullptr;
    std::uint8_t* k_scales = nullptr;
    std::uint8_t* v_scales = nullptr;

    // Fp8: [num_pages][13][64][2][128] E4M3
    std::uint8_t* k_fp8 = nullptr;
    std::uint8_t* v_fp8 = nullptr;

    // BF16: [num_pages][13][64][2][128] BF16
    __nv_bfloat16* k_bf16 = nullptr;
    __nv_bfloat16* v_bf16 = nullptr;
};

// Unified view of the 39-layer SWA-2048 cyclic BF16 KV pool for active slots.
// Layout: [slot][39][2048][2][128] BF16.
struct SwaKvPoolView {
    std::int32_t max_slots = 0;
    __nv_bfloat16* k_ring  = nullptr;
    __nv_bfloat16* v_ring  = nullptr;
};

// Split-KV scratch workspace for decode/verify attention.
struct AttnSplitWorkspace {
    float* partial_acc = nullptr;  // [max_q_rows * max_splits * 128]
    float* partial_m   = nullptr;  // [max_q_rows * max_splits]
    float* partial_l   = nullptr;  // [max_q_rows * max_splits]
    std::int32_t max_splits = 32;
};

// Extract Q[T, 32, 128], K[T, 2, 128], V[T, 2, 128], Gate[T, 32, 128] from fused qkvg[T, 8704],
// apply weightless QK RMSNorm (eps=1e-5) and (if apply_rope) NeoX RoPE (theta=500000) using
// per-token `positions[T]`.
void qkvg_split_qk_norm_rope(const __nv_bfloat16* qkvg, const std::int32_t* positions,
                             __nv_bfloat16* q_out, __nv_bfloat16* k_out,
                             __nv_bfloat16* v_out, __nv_bfloat16* gate_out,
                             std::int32_t T, bool apply_rope, float rope_theta, float rms_eps,
                             cudaStream_t stream);

// In-place weightless QK RMSNorm + NeoX RoPE when q/k/v/gate are unfused.
void qk_norm_rope_inplace(__nv_bfloat16* q, __nv_bfloat16* k,
                          const std::int32_t* positions, std::int32_t T,
                          bool apply_rope, float rope_theta, float rms_eps,
                          cudaStream_t stream);

// Append K/V rows [T, 2, 128] into SWA cyclic ring for active `slot` and `swa_layer` (0..38)
// at positions `positions[0..T-1]`.
void swa_kv_append(const __nv_bfloat16* k, const __nv_bfloat16* v,
                   const std::int32_t* positions, const std::int32_t* active_slots,
                   const SwaKvPoolView& pool, std::int32_t swa_layer,
                   std::int32_t T, cudaStream_t stream);

// Append K/V rows [T, 2, 128] into paged Global KV pool for `global_layer` (0..12)
// at per-token `positions[t]` using per-token `slot_ids[t]` indexing `block_tables[slot * stride + page]`.
void global_kv_append(const __nv_bfloat16* k, const __nv_bfloat16* v,
                      const std::int32_t* positions, const std::int32_t* active_slots,
                      const std::int32_t* block_tables, std::int32_t block_table_stride,
                      const GlobalKvPoolView& pool, std::int32_t global_layer,
                      std::int32_t T, cudaStream_t stream);

// Commit accepted path of a speculative tree from temporary BF16 `tree_k`/`tree_v` [M, 2, 128]
// into SWA ring or Global KV pool.
void swa_kv_tree_commit(const __nv_bfloat16* tree_k, const __nv_bfloat16* tree_v,
                        const SpecTreeCommit* commit_dev, const SwaKvPoolView& pool,
                        std::int32_t swa_layer, cudaStream_t stream);

void global_kv_tree_commit(const __nv_bfloat16* tree_k, const __nv_bfloat16* tree_v,
                           const SpecTreeCommit* commit_dev,
                           const std::int32_t* block_tables, std::int32_t block_table_stride,
                           const GlobalKvPoolView& pool, std::int32_t global_layer,
                           cudaStream_t stream);

// Copy full 39-layer SWA-2048 ring (78 MiB) between active slot and radix checkpoint slot.
void swa_checkpoint_copy(const SwaKvPoolView& active_pool, std::int32_t active_slot,
                         const SwaKvPoolView& ckpt_pool, std::int32_t ckpt_slot,
                         bool active_to_ckpt, cudaStream_t stream);

// SWA-2048 Causal Attention (prefill or batched decode/verify; all tokens already appended to SWA ring).
// Computes gated output in-place: out[t, h, d] = attn(q[t], swa_ring) * sigmoid(gate[t, h, d]).
// `seq_slots[t]` gives active slot of token t, `positions[t]` gives its causal position.
void swa_attention_forward(const __nv_bfloat16* q, const __nv_bfloat16* gate,
                           const std::int32_t* positions, const std::int32_t* seq_slots,
                           const SwaKvPoolView& pool, std::int32_t swa_layer,
                           std::int32_t T, float attn_scale,
                           __nv_bfloat16* out, cudaStream_t stream);

// SWA-2048 Tree-Masked Verify Attention for M <= 16 nodes of a single sequence.
// Attends to committed SWA ring positions [max(0, node_pos - 2047) .. pos0) PLUS ancestor nodes
// in `tree_k`/`tree_v` according to `tree->ancestor_mask[u]`. Fuses output * sigmoid(gate).
void swa_attention_tree_forward(const __nv_bfloat16* q, const __nv_bfloat16* gate,
                                const __nv_bfloat16* tree_k, const __nv_bfloat16* tree_v,
                                const SpecTreeDesc* tree_dev, const SwaKvPoolView& pool,
                                std::int32_t swa_layer, std::int32_t M, float attn_scale,
                                __nv_bfloat16* out, cudaStream_t stream);

// Global Paged Causal Attention (supports NVFP4, FP8, and BF16 KV pools up to 1M tokens).
// Uses Split-KV for small T (<= 64) and tiled online softmax for prefill (T > 64).
// Fuses output * sigmoid(gate).
void global_attention_forward(const __nv_bfloat16* q, const __nv_bfloat16* gate,
                              const std::int32_t* positions, const std::int32_t* seq_slots,
                              const std::int32_t* block_tables, std::int32_t block_table_stride,
                              const GlobalKvPoolView& pool, std::int32_t global_layer,
                              std::int32_t T, std::int32_t max_kv_len, float attn_scale,
                              const AttnSplitWorkspace& ws, __nv_bfloat16* out,
                              cudaStream_t stream);

// Global Paged Tree-Masked Verify Attention for M <= 16 nodes of a single sequence.
// Attends to committed global KV [0 .. pos0) via Split-KV PLUS ancestor nodes in `tree_k`/`tree_v`.
void global_attention_tree_forward(const __nv_bfloat16* q, const __nv_bfloat16* gate,
                                   const __nv_bfloat16* tree_k, const __nv_bfloat16* tree_v,
                                   const SpecTreeDesc* tree_dev,
                                   const std::int32_t* block_tables, std::int32_t block_table_stride,
                                   const GlobalKvPoolView& pool, std::int32_t global_layer,
                                   std::int32_t M, std::int32_t max_kv_len, float attn_scale,
                                   const AttnSplitWorkspace& ws, __nv_bfloat16* out,
                                   cudaStream_t stream);

}  // namespace glimmerengine::kernels
