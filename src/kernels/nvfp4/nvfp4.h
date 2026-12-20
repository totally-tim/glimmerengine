#pragma once

// Blackwell sm_120a NVFP4 dense linear (W4A16 + W4A4 MMA) and Muse Glimmer elementwise/norm kernels.
// Direct ModelOpt safetensors layout:
//   codes:          uint8_t [N, K/2]   row-major packed E2M1 nibbles (lo = even col, hi = odd col)
//   scales:         uint8_t [N, K/16]  row-major FP8 E4M3FN group-16 scales
//   weight_scale_2: float              per-tensor global scale (amax / 2688.0), so
//                                      w_real = E2M1(code) * E4M3(scale) * weight_scale_2.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace glimmerengine::kernels {

struct Nvfp4Matrix {
    const std::uint8_t* codes  = nullptr;  // [N, K/2]
    const std::uint8_t* scales = nullptr;  // [N, K/16]
    float weight_scale_2       = 1.0f;     // amax / 2688.0 (ModelOpt weight_scale_2)
    float input_scale          = 0.0f;     // optional static ModelOpt input_scale (>0 if calibrated)
    std::int32_t N             = 0;        // output rows (multiple of 64; padded to 128 for MMA)
    std::int32_t K             = 0;        // input cols  (multiple of 64)
};

// Dynamic or static NVFP4-quantized activation matrix [T, K].
struct Nvfp4Activation {
    std::uint8_t* codes  = nullptr;  // [T_pad, K/2]
    std::uint8_t* scales = nullptr;  // [T_pad, K/16]
    float* act_scale_2   = nullptr;  // [T] per-token amax / 2688.0 (or nullptr if static_scale_2 > 0)
    float static_scale_2 = 0.0f;
};

// -----------------------------------------------------------------------------
// Dense NVFP4 Linear Projections
// -----------------------------------------------------------------------------

// W4A16 NVFP4 linear: out[T, N] = x[T, K] @ W[N, K]^T (+ optional BF16 bias[N]).
// Dispatches:
//   T == 1    : high-BW Blackwell GEMV (cvt.rn.f16x2.e2m1x2 + L2 evict_first)
//   2..32     : weight-once multi-token small-T kernel (ideal for DFlash-2 T=16 verify & B<=32)
//   T > 32    : tiled BF16 Tensor Core W4A16 MMA (BM=64, BN=128, BK=64)
void nvfp4_linear_w4a16(const __nv_bfloat16* x, const Nvfp4Matrix& w, __nv_bfloat16* out,
                        std::int32_t T, cudaStream_t stream,
                        const __nv_bfloat16* bias = nullptr,
                        bool accumulate = false);

// W4A16 NVFP4 linear producing FP32 logits [T, N] with optional fused output_multiplier & softcap:
//   if softcap > 0: y = softcap * tanh((logit_scale * dot) / softcap)
// Used for lm_head (full 202048 vocab or lossless hot-vocab draft subset).
void nvfp4_lm_head(const __nv_bfloat16* x, const Nvfp4Matrix& w, float* logits_out,
                   std::int32_t T, float logit_scale, float softcap, cudaStream_t stream);

// Quantize BF16 activations x[T, K] into NVFP4 codes + E4M3 group-16 scales.
//   - If static_input_scale <= 0: dynamic per-token scale (exact Muse Glimmer QAT recipe):
//       act_scale_2[t] = clamp(row_amax, min=1e-12) / 2688.0f
//   - If static_input_scale > 0: calibrated static ModelOpt input_scale.
void nvfp4_quantize_activations(const __nv_bfloat16* x, Nvfp4Activation out,
                                std::int32_t T, std::int32_t K,
                                float static_input_scale, cudaStream_t stream);

// W4A4 NVFP4 linear using Blackwell native mma.sync.aligned.kind::mxf4nvf4.m16n8k64 Tensor Cores:
//   out[T, N] = (A_nvfp4 @ W_nvfp4^T) * (act_scale_2[t] * weight_scale_2).
// Automatically selects T=1..8 W4A16-on-quantized or native W4A4 MMA for T >= 16.
void nvfp4_linear_w4a4(const Nvfp4Activation& a, const Nvfp4Matrix& w, __nv_bfloat16* out,
                       std::int32_t T, cudaStream_t stream);

// Fused W4A4 Gate+Up SwiGLU -> quantized NVFP4 activation ready for down_proj:
//   gate_up[T, 2*inter] -> silu(gate) * up -> quantized Nvfp4Activation down_act[T, inter].
void swiglu_and_quantize_nvfp4(const __nv_bfloat16* gate_up, Nvfp4Activation down_act,
                               std::int32_t T, std::int32_t inter,
                               float static_input_scale, cudaStream_t stream);

// Split-buffer variant when gate_proj and up_proj are unfused: gate[T, inter], up[T, inter].
void swiglu_split_and_quantize_nvfp4(const __nv_bfloat16* gate, const __nv_bfloat16* up,
                                     Nvfp4Activation down_act, std::int32_t T, std::int32_t inter,
                                     float static_input_scale, cudaStream_t stream);

// Plain BF16 SwiGLU: out[T, inter] = silu(gate_up[:, 0..inter)) * gate_up[:, inter..2*inter).
void swiglu_bf16(const __nv_bfloat16* gate_up, __nv_bfloat16* out,
                 std::int32_t T, std::int32_t inter, cudaStream_t stream);

void swiglu_split_bf16(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out,
                       std::int32_t T, std::int32_t inter, cudaStream_t stream);

// -----------------------------------------------------------------------------
// Muse Glimmer 1.5 Norms, Embeddings, Residual & Gated Attention Helpers
// -----------------------------------------------------------------------------

// NVFP4 embedding lookup + weightless RMSNorm (eps=1e-5, normalize_tok_embeddings=true).
void embed_nvfp4_lookup_norm(const std::int32_t* token_ids, const Nvfp4Matrix& embed,
                             __nv_bfloat16* out, std::int32_t T, float eps,
                             bool normalize, cudaStream_t stream);

// RMSNorm:
//   unit_offset = true  : out = rmsnorm(x, eps) * (1.0 + w)   (all 4 per-layer norms)
//   unit_offset = false : out = rmsnorm(x, eps) * w           (final norm, DFlash-2 norms)
//   w == nullptr        : out = rmsnorm(x, eps)               (weightless embed / perception norm)
void rmsnorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out,
                  std::int32_t T, std::int32_t D, float eps, bool unit_offset,
                  cudaStream_t stream);

// Fused pre-FFN (1 + w) RMSNorm + dynamic/static NVFP4 activation quantization (saves 1 DRAM pass).
void rmsnorm_offset_quantize_nvfp4(const __nv_bfloat16* x, const __nv_bfloat16* w,
                                   Nvfp4Activation out, std::int32_t T, std::int32_t D,
                                   float eps, float static_input_scale, cudaStream_t stream);

// Fused post-sublayer (1 + w) RMSNorm (eps=1e-8) + residual add:
//   residual[t, d] += rmsnorm(sublayer_out[t, d], eps=1e-8) * (1.0 + w[d]).
void post_rmsnorm_residual_add(const __nv_bfloat16* sublayer_out, const __nv_bfloat16* w,
                               __nv_bfloat16* residual, std::int32_t T, std::int32_t D,
                               float post_eps, cudaStream_t stream);

// Fused gated-attention output multiply: attn_out[t, d] = attn_out[t, d] * sigmoid(gate[t, d]).
void gated_attn_sigmoid_mul(__nv_bfloat16* attn_out, const __nv_bfloat16* gate,
                            std::int32_t T, std::int32_t D, cudaStream_t stream);

// Scatter vision embeddings into hidden states at positions matching token_ids == patch_token_id.
void scatter_vision_embeds(const std::int32_t* token_ids, std::int32_t patch_token_id,
                           const __nv_bfloat16* vision_embeds, std::int32_t num_vision_tokens,
                           __nv_bfloat16* hidden, std::int32_t T, std::int32_t D,
                           cudaStream_t stream);

}  // namespace glimmerengine::kernels
