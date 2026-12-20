#pragma once

// Muse Glimmer 1.5 Perception Encoder (ViT-G/14) kernels for Blackwell sm_120a:
//   - 50-layer ViT (d=1536, ff=8960, H=16, D=96, window=448px=32x32 patches)
//   - 250 MXFP8 linear layers (attn.{q,k,v,proj}, mlp.fc2) + 50 W4A16_NVFP4 layers (mlp.fc1)
//   - Bilinear 32x32 position embedding lookup (use_ij_pos_encoding=true)
//   - LayerNorm (eps=1e-5), 2D NeoX RoPE on (w+1, h+1) (theta=10000), windowed & full bidirectional
//     attention, exact GELU, 2x2 channel-major pixel_shuffle, BF16 adapter & projection,
//     and weightless perception_emb_norm.

#include "core/model_dims.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace glimmerengine::kernels {

struct Mxfp8Matrix {
    const std::uint8_t* codes  = nullptr;  // [N, K] FP8 E4M3FN
    const std::uint8_t* scales = nullptr;  // [N, K/32] UE8M0
    const __nv_bfloat16* bias  = nullptr;  // [N] optional BF16 bias
    std::int32_t N             = 0;
    std::int32_t K             = 0;
};

[[nodiscard]] std::size_t mxfp8_linear_workspace_bytes(std::int32_t K, std::int32_t max_tokens);

// Blackwell sm_120a MXFP8 linear: out[T, N] = x[T, K] @ W[N, K]^T (+ optional bias, + optional residual).
void mxfp8_linear_bf16(const __nv_bfloat16* x, const Mxfp8Matrix& w, __nv_bfloat16* out,
                       std::int32_t T, void* workspace, std::size_t workspace_bytes,
                       cudaStream_t stream, bool add_to_out = false);

// BF16 tiled MMA / GEMM linear for Vision patch_embedding (K=1176, N=1536),
// adapter fc1 (K=6144, N=4096), fc2 (K=4096, N=4096), and vision_projection (K=4096, N=6656).
void vision_bf16_linear(const __nv_bfloat16* x, const __nv_bfloat16* w,
                        const __nv_bfloat16* bias, __nv_bfloat16* out,
                        std::int32_t T, std::int32_t N, std::int32_t K, cudaStream_t stream);

// Add bilinearly resampled 32x32 position embeddings (use_ij_pos_encoding=true) in-place:
//   hidden[idx, d] += sum_{c=0..3} weights[c, idx] * pos_table[indices[c, idx], d].
void vision_add_bilinear_pos_embed(__nv_bfloat16* hidden,
                                   const __nv_bfloat16* pos_table,   // [1024, 1536]
                                   const std::int32_t* indices,      // [4, N]
                                   const float* weights,             // [4, N]
                                   std::int32_t N, std::int32_t D, cudaStream_t stream);

// Standard LayerNorm (mean + variance, eps=1e-5, weight + bias).
void vision_layernorm(const __nv_bfloat16* x, const __nv_bfloat16* weight,
                      const __nv_bfloat16* bias, __nv_bfloat16* out,
                      std::int32_t N, std::int32_t D, float eps, cudaStream_t stream);

// Gather rows: dst[i, :] = src[perm[i], :] (used for window_index and its inverse).
void vision_gather_rows(const __nv_bfloat16* src, const std::int32_t* perm,
                        __nv_bfloat16* dst, std::int32_t N, std::int32_t D, cudaStream_t stream);

// Split packed QKV [N, 3 * 1536] -> Q, K, V [N, 16, 96] and apply 2D NeoX RoPE to Q and K
// using precomputed `cos_table[N, 48]` and `sin_table[N, 48]` (replicated across [0..47] & [48..95]).
void vision_qkv_split_rope2d(const __nv_bfloat16* qkv,
                             const float* cos_48, const float* sin_48,
                             __nv_bfloat16* q_out, __nv_bfloat16* k_out, __nv_bfloat16* v_out,
                             std::int32_t N, cudaStream_t stream);

// Bidirectional variable-length multi-head attention across segments defined by
// `cu_seqlens[0..num_segs]` (used for both 32x32 window attention and full image attention).
// Q, K, V, out: [N, 16, 96] BF16; scale = 1 / sqrt(96).
void vision_varlen_attention(const __nv_bfloat16* q, const __nv_bfloat16* k,
                             const __nv_bfloat16* v, const std::int32_t* cu_seqlens,
                             std::int32_t num_segs, std::int32_t total_tokens,
                             __nv_bfloat16* out, cudaStream_t stream);

// Exact Gaussian Error Linear Unit (erf-based GELU, matching PyTorch nn.GELU(approximate='none')):
//   y = 0.5 * x * (1 + erf(x * 0.7071067811865475)).
void vision_gelu_inplace(__nv_bfloat16* x, std::int64_t count, cudaStream_t stream);

// Residual add in-place: dst[i] += src[i].
void vision_residual_add(__nv_bfloat16* dst, const __nv_bfloat16* src,
                         std::int64_t count, cudaStream_t stream);

// 2x2 channel-major pixel_shuffle for a single image of patch grid (H, W) (both even):
//   Input:  [H * W, 1536]
//   Output: [(H/2) * (W/2), 6144], where for output token (oh, ow) and channel d in 0..1535,
//   the 4 contiguous elements at [d*4 + 0..3] are patches (2*oh, 2*ow), (2*oh, 2*ow+1),
//   (2*oh+1, 2*ow), (2*oh+1, 2*ow+1) — matching SGLang's merged.permute(0, 2, 1).
void vision_pixel_shuffle_2x2(const __nv_bfloat16* in, __nv_bfloat16* out,
                              std::int32_t H, std::int32_t W, std::int32_t D,
                              cudaStream_t stream);

}  // namespace glimmerengine::kernels
