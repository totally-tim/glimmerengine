// Muse Glimmer 1.5 elementwise, norm, embedding, SwiGLU, and dynamic NVFP4 quantization kernels.
#include "kernels/nvfp4/nvfp4.h"

#include "kernels/common/memory.cuh"
#include "kernels/common/nvfp4_codec.cuh"
#include "kernels/common/warp.cuh"

#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>

namespace glimmerengine::kernels {
namespace {

constexpr int kVecThreads = 256;
constexpr int kVecWarps   = kVecThreads / 32;

__device__ __forceinline__ float block_reduce_sum(float v, float* smem) {
    v = warp_reduce_sum(v);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float s = (lane < kVecWarps) ? smem[lane] : 0.0f;
    if (warp == 0) {
        s = warp_reduce_sum(s);
        if (lane == 0) smem[0] = s;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float block_reduce_max(float v, float* smem) {
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float m = (lane < kVecWarps) ? smem[lane] : 0.0f;
    if (warp == 0) {
        for (int off = 16; off > 0; off >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
        }
        if (lane == 0) smem[0] = m;
    }
    __syncthreads();
    return smem[0];
}

// =============================================================================
// 1. On-the-fly NVFP4 Embedding Lookup + Weightless RMSNorm (eps=1e-5)
// =============================================================================
__global__ __launch_bounds__(kVecThreads) void embed_nvfp4_lookup_norm_kernel(
    const std::int32_t* __restrict__ token_ids,
    const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales,
    float weight_scale_2,
    __nv_bfloat16* __restrict__ out,
    std::int32_t D,
    float eps,
    bool normalize) {
    __shared__ float smem[kVecWarps];
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const std::int64_t tok = static_cast<std::int64_t>(token_ids[t]);

    const std::int64_t code_stride  = D >> 1;
    const std::int64_t scale_stride = D >> 4;
    const int n_groups              = D >> 4;

    const std::uint8_t* cp = codes + tok * code_stride;
    const std::uint8_t* sp = scales + tok * scale_stride;
    __nv_bfloat16* dst     = out + static_cast<std::int64_t>(t) * D;

    float sum_sq = 0.0f;
    // Pass 1: dequantize into BF16 (and accumulate sum of squares if normalizing).
    for (int g = tid; g < n_groups; g += kVecThreads) {
        const uint2 wc   = load_vec<uint2>(cp + g * 8);
        const float sc   = decode_e4m3_f32(sp[g]) * weight_scale_2;
        const std::uint32_t ww[2] = {wc.x, wc.y};
        std::uint32_t b32[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const std::uint8_t wb = static_cast<std::uint8_t>((ww[i >> 2] >> (8 * (i & 3))) & 0xFFu);
            const float2 wf       = decode_nvfp4_e2m1x2_f32(wb);
            const float v0        = wf.x * sc;
            const float v1        = wf.y * sc;
            const __nv_bfloat162 bv = __floats2bfloat162_rn(v0, v1);
            b32[i]                = *reinterpret_cast<const std::uint32_t*>(&bv);
            if (normalize) {
                const float2 rb = __bfloat1622float2(bv);
                sum_sq          = fmaf(rb.x, rb.x, sum_sq);
                sum_sq          = fmaf(rb.y, rb.y, sum_sq);
            }
        }
        store_vec<uint4>(dst + g * 16, make_uint4(b32[0], b32[1], b32[2], b32[3]));
        store_vec<uint4>(dst + g * 16 + 8, make_uint4(b32[4], b32[5], b32[6], b32[7]));
    }

    if (!normalize) return;
    const float total_sq = block_reduce_sum(sum_sq, smem);
    const float rstd     = rsqrtf(total_sq / static_cast<float>(D) + eps);

    for (int i = tid; i < D / 2; i += kVecThreads) {
        auto* p        = reinterpret_cast<__nv_bfloat162*>(dst) + i;
        const float2 v = __bfloat1622float2(*p);
        *p             = __floats2bfloat162_rn(v.x * rstd, v.y * rstd);
    }
}

// =============================================================================
// 2. RMSNorm (plain / offset / weightless)
// =============================================================================
template <bool HasWeight, bool UnitOffset>
__global__ __launch_bounds__(kVecThreads) void rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    std::int32_t D,
    float eps) {
    __shared__ float smem[kVecWarps];
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const __nv_bfloat16* xp = x + static_cast<std::int64_t>(t) * D;
    __nv_bfloat16* op       = out + static_cast<std::int64_t>(t) * D;

    float sum_sq = 0.0f;
    for (int i = tid; i < D / 2; i += kVecThreads) {
        const float2 v = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(xp)[i]);
        sum_sq         = fmaf(v.x, v.x, sum_sq);
        sum_sq         = fmaf(v.y, v.y, sum_sq);
    }
    const float rstd = rsqrtf(block_reduce_sum(sum_sq, smem) / static_cast<float>(D) + eps);

    for (int i = tid; i < D / 2; i += kVecThreads) {
        const float2 v = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(xp)[i]);
        float y0       = v.x * rstd;
        float y1       = v.y * rstd;
        if constexpr (HasWeight) {
            const float2 wf = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(w)[i]);
            if constexpr (UnitOffset) {
                y0 *= (1.0f + wf.x);
                y1 *= (1.0f + wf.y);
            } else {
                y0 *= wf.x;
                y1 *= wf.y;
            }
        }
        reinterpret_cast<__nv_bfloat162*>(op)[i] = __floats2bfloat162_rn(y0, y1);
    }
}

// =============================================================================
// 3. Fused Post-Norm (1 + w, eps=1e-8) + Residual Add
// =============================================================================
__global__ __launch_bounds__(kVecThreads) void post_rmsnorm_residual_add_kernel(
    const __nv_bfloat16* __restrict__ sub_out,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ residual,
    std::int32_t D,
    float post_eps) {
    __shared__ float smem[kVecWarps];
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const __nv_bfloat16* sp = sub_out + static_cast<std::int64_t>(t) * D;
    __nv_bfloat16* rp       = residual + static_cast<std::int64_t>(t) * D;

    float sum_sq = 0.0f;
    for (int i = tid; i < D / 2; i += kVecThreads) {
        const float2 v = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(sp)[i]);
        sum_sq         = fmaf(v.x, v.x, sum_sq);
        sum_sq         = fmaf(v.y, v.y, sum_sq);
    }
    const float rstd = rsqrtf(block_reduce_sum(sum_sq, smem) / static_cast<float>(D) + post_eps);

    for (int i = tid; i < D / 2; i += kVecThreads) {
        const float2 v  = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(sp)[i]);
        const float2 wf = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(w)[i]);
        const float2 r  = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(rp)[i]);
        const float y0  = r.x + (v.x * rstd) * (1.0f + wf.x);
        const float y1  = r.y + (v.y * rstd) * (1.0f + wf.y);
        reinterpret_cast<__nv_bfloat162*>(rp)[i] = __floats2bfloat162_rn(y0, y1);
    }
}

// =============================================================================
// 4. Standalone & Fused NVFP4 Dynamic/Static Activation Quantizers
// =============================================================================
__global__ __launch_bounds__(kVecThreads) void nvfp4_quantize_activations_kernel(
    const __nv_bfloat16* __restrict__ x,
    std::uint8_t* __restrict__ codes,
    std::uint8_t* __restrict__ scales,
    float* __restrict__ act_scale_2,
    std::int32_t K,
    float static_input_scale) {
    __shared__ float smem[kVecWarps];
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const __nv_bfloat16* xp = x + static_cast<std::int64_t>(t) * K;
    const int n_groups      = K >> 4;

    float inv_scale_2 = 0.0f;
    if (static_input_scale > 0.0f) {
        inv_scale_2 = 1.0f / static_input_scale;
        if (tid == 0 && act_scale_2) act_scale_2[t] = static_input_scale;
    } else {
        float max_abs = 0.0f;
        for (int i = tid; i < K / 2; i += kVecThreads) {
            const float2 v = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(xp)[i]);
            max_abs        = fmaxf(max_abs, fmaxf(fabsf(v.x), fabsf(v.y)));
        }
        const float row_amax = fmaxf(block_reduce_max(max_abs, smem), 1e-12f);
        const float scale_2  = row_amax * (1.0f / 2688.0f);
        inv_scale_2          = 2688.0f / row_amax;
        if (tid == 0 && act_scale_2) act_scale_2[t] = scale_2;
    }

    std::uint8_t* cp = codes + static_cast<std::int64_t>(t) * (K >> 1);
    std::uint8_t* sp = scales + static_cast<std::int64_t>(t) * n_groups;

    for (int g = tid; g < n_groups; g += kVecThreads) {
        const uint4 x_lo = load_vec<uint4>(xp + g * 16);
        const uint4 x_hi = load_vec<uint4>(xp + g * 16 + 8);
        const std::uint32_t xb[8] = {
            x_lo.x, x_lo.y, x_lo.z, x_lo.w, x_hi.x, x_hi.y, x_hi.z, x_hi.w,
        };
        float2 vals[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) vals[i] = bf16x2_to_float2(xb[i]);
        const auto q = quantize_nvfp4_group16(vals, inv_scale_2);
        store_vec<uint2>(cp + g * 8, make_uint2(q.codes_lo, q.codes_hi));
        sp[g] = q.scale;
    }
}

__global__ __launch_bounds__(kVecThreads) void rmsnorm_offset_quantize_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    std::uint8_t* __restrict__ codes,
    std::uint8_t* __restrict__ scales,
    float* __restrict__ act_scale_2,
    std::int32_t D,
    float eps,
    float static_input_scale) {
    __shared__ float smem[kVecWarps];
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const __nv_bfloat16* xp = x + static_cast<std::int64_t>(t) * D;
    const int n_groups      = D >> 4;

    // Pass 1: compute RMS rstd.
    float sum_sq = 0.0f;
    for (int i = tid; i < D / 2; i += kVecThreads) {
        const float2 v = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(xp)[i]);
        sum_sq         = fmaf(v.x, v.x, sum_sq);
        sum_sq         = fmaf(v.y, v.y, sum_sq);
    }
    const float rstd = rsqrtf(block_reduce_sum(sum_sq, smem) / static_cast<float>(D) + eps);

    // Pass 2: compute dynamic row_amax after (1 + w) RMSNorm if needed.
    float inv_scale_2 = 0.0f;
    if (static_input_scale > 0.0f) {
        inv_scale_2 = 1.0f / static_input_scale;
        if (tid == 0 && act_scale_2) act_scale_2[t] = static_input_scale;
    } else {
        float max_abs = 0.0f;
        for (int i = tid; i < D / 2; i += kVecThreads) {
            const float2 v  = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(xp)[i]);
            const float2 wf = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(w)[i]);
            const float y0  = (v.x * rstd) * (1.0f + wf.x);
            const float y1  = (v.y * rstd) * (1.0f + wf.y);
            max_abs         = fmaxf(max_abs, fmaxf(fabsf(y0), fabsf(y1)));
        }
        const float row_amax = fmaxf(block_reduce_max(max_abs, smem), 1e-12f);
        const float scale_2  = row_amax * (1.0f / 2688.0f);
        inv_scale_2          = 2688.0f / row_amax;
        if (tid == 0 && act_scale_2) act_scale_2[t] = scale_2;
    }

    // Pass 3: quantize 16-element groups directly into NVFP4 codes + E4M3 scales.
    std::uint8_t* cp = codes + static_cast<std::int64_t>(t) * (D >> 1);
    std::uint8_t* sp = scales + static_cast<std::int64_t>(t) * n_groups;
    for (int g = tid; g < n_groups; g += kVecThreads) {
        const uint4 x_lo = load_vec<uint4>(xp + g * 16);
        const uint4 x_hi = load_vec<uint4>(xp + g * 16 + 8);
        const uint4 w_lo = load_vec<uint4>(w + g * 16);
        const uint4 w_hi = load_vec<uint4>(w + g * 16 + 8);
        const std::uint32_t xb[8] = {x_lo.x, x_lo.y, x_lo.z, x_lo.w, x_hi.x, x_hi.y, x_hi.z, x_hi.w};
        const std::uint32_t wb[8] = {w_lo.x, w_lo.y, w_lo.z, w_lo.w, w_hi.x, w_hi.y, w_hi.z, w_hi.w};
        float2 vals[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float2 xf = bf16x2_to_float2(xb[i]);
            const float2 wf = bf16x2_to_float2(wb[i]);
            vals[i].x       = (xf.x * rstd) * (1.0f + wf.x);
            vals[i].y       = (xf.y * rstd) * (1.0f + wf.y);
        }
        const auto q = quantize_nvfp4_group16(vals, inv_scale_2);
        store_vec<uint2>(cp + g * 8, make_uint2(q.codes_lo, q.codes_hi));
        sp[g] = q.scale;
    }
}

// =============================================================================
// 5. SwiGLU (plain BF16 and fused SwiGLU -> dynamic/static NVFP4 quantization)
// =============================================================================
__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__global__ __launch_bounds__(kVecThreads) void swiglu_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ out,
    std::int32_t T,
    std::int32_t inter) {
    const std::int64_t total = static_cast<std::int64_t>(T) * (inter / 2);
    const std::int64_t idx   = static_cast<std::int64_t>(blockIdx.x) * kVecThreads + threadIdx.x;
    if (idx >= total) return;
    const int t = static_cast<int>(idx / (inter / 2));
    const int c = static_cast<int>(idx % (inter / 2));
    const __nv_bfloat16* row = gate_up + static_cast<std::int64_t>(t) * (2 * inter);
    const float2 g = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(row)[c]);
    const float2 u = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(row + inter)[c]);
    reinterpret_cast<__nv_bfloat162*>(out + static_cast<std::int64_t>(t) * inter)[c] =
        __floats2bfloat162_rn(silu_f32(g.x) * u.x, silu_f32(g.y) * u.y);
}

// Fast single-pass SMEM SwiGLU + dynamic/static NVFP4 quantization (for inter <= 20480,
// e.g. Muse Glimmer 1.5 inter=19968 -> 39.9 KiB BF16 SMEM, reads gate_up ONCE and runs silu ONCE!).
__global__ __launch_bounds__(kVecThreads, 2) void swiglu_and_quantize_nvfp4_smem_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    std::uint8_t* __restrict__ codes,
    std::uint8_t* __restrict__ scales,
    float* __restrict__ act_scale_2,
    std::int32_t inter,
    float static_input_scale) {
    __shared__ float smem_red[kVecWarps];
    __shared__ __align__(16) __nv_bfloat16 s_y[20480];

    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const __nv_bfloat16* gp = gate_up + static_cast<std::int64_t>(t) * (2 * inter);
    const __nv_bfloat16* up = gp + inter;
    const int n_groups      = inter >> 4;
    const int n_vec8        = inter >> 3;

    // Pass 1: vectorized uint4 load of gate + up -> silu(g)*u -> s_y + row_amax.
    float max_abs = 0.0f;
    for (int v = tid; v < n_vec8; v += kVecThreads) {
        const uint4 gv = load_vec<uint4>(gp + v * 8);
        const uint4 uv = load_vec<uint4>(up + v * 8);
        const std::uint32_t gb[4] = {gv.x, gv.y, gv.z, gv.w};
        const std::uint32_t ub[4] = {uv.x, uv.y, uv.z, uv.w};
        std::uint32_t yb[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 gf = bf16x2_to_float2(gb[i]);
            const float2 uf = bf16x2_to_float2(ub[i]);
            const float y0  = (gf.x / (1.0f + __expf(-gf.x))) * uf.x;
            const float y1  = (gf.y / (1.0f + __expf(-gf.y))) * uf.y;
            max_abs         = fmaxf(max_abs, fmaxf(fabsf(y0), fabsf(y1)));
            const __nv_bfloat162 b = __floats2bfloat162_rn(y0, y1);
            yb[i]                  = *reinterpret_cast<const std::uint32_t*>(&b);
        }
        store_vec<uint4>(s_y + v * 8, make_uint4(yb[0], yb[1], yb[2], yb[3]));
    }

    float inv_scale_2 = 0.0f;
    if (static_input_scale > 0.0f) {
        inv_scale_2 = 1.0f / static_input_scale;
        if (tid == 0 && act_scale_2) act_scale_2[t] = static_input_scale;
        __syncthreads();
    } else {
        const float row_amax = fmaxf(block_reduce_max(max_abs, smem_red), 1e-12f);
        const float scale_2  = row_amax * (1.0f / 2688.0f);
        inv_scale_2          = 2688.0f / row_amax;
        if (tid == 0 && act_scale_2) act_scale_2[t] = scale_2;
    }

    // Pass 2: quantize straight from s_y in SMEM (zero DRAM re-reads, zero expf!).
    std::uint8_t* cp = codes + static_cast<std::int64_t>(t) * (inter >> 1);
    std::uint8_t* sp = scales + static_cast<std::int64_t>(t) * n_groups;
    for (int g = tid; g < n_groups; g += kVecThreads) {
        const uint4 y_lo = load_vec<uint4>(s_y + g * 16);
        const uint4 y_hi = load_vec<uint4>(s_y + g * 16 + 8);
        const std::uint32_t yb[8] = {y_lo.x, y_lo.y, y_lo.z, y_lo.w, y_hi.x, y_hi.y, y_hi.z, y_hi.w};
        float2 vals[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) vals[i] = bf16x2_to_float2(yb[i]);
        const auto q = quantize_nvfp4_group16(vals, inv_scale_2);
        store_vec<uint2>(cp + g * 8, make_uint2(q.codes_lo, q.codes_hi));
        sp[g] = q.scale;
    }
}

__global__ __launch_bounds__(kVecThreads) void swiglu_and_quantize_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    std::uint8_t* __restrict__ codes,
    std::uint8_t* __restrict__ scales,
    float* __restrict__ act_scale_2,
    std::int32_t inter,
    float static_input_scale) {
    __shared__ float smem[kVecWarps];
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const __nv_bfloat16* gp = gate_up + static_cast<std::int64_t>(t) * (2 * inter);
    const __nv_bfloat16* up = gp + inter;
    const int n_groups      = inter >> 4;

    float inv_scale_2 = 0.0f;
    if (static_input_scale > 0.0f) {
        inv_scale_2 = 1.0f / static_input_scale;
        if (tid == 0 && act_scale_2) act_scale_2[t] = static_input_scale;
    } else {
        float max_abs = 0.0f;
        for (int i = tid; i < inter / 2; i += kVecThreads) {
            const float2 g = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(gp)[i]);
            const float2 u = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(up)[i]);
            const float y0 = silu_f32(g.x) * u.x;
            const float y1 = silu_f32(g.y) * u.y;
            max_abs        = fmaxf(max_abs, fmaxf(fabsf(y0), fabsf(y1)));
        }
        const float row_amax = fmaxf(block_reduce_max(max_abs, smem), 1e-12f);
        const float scale_2  = row_amax * (1.0f / 2688.0f);
        inv_scale_2          = 2688.0f / row_amax;
        if (tid == 0 && act_scale_2) act_scale_2[t] = scale_2;
    }

    std::uint8_t* cp = codes + static_cast<std::int64_t>(t) * (inter >> 1);
    std::uint8_t* sp = scales + static_cast<std::int64_t>(t) * n_groups;
    for (int g = tid; g < n_groups; g += kVecThreads) {
        const uint4 g_lo = load_vec<uint4>(gp + g * 16);
        const uint4 g_hi = load_vec<uint4>(gp + g * 16 + 8);
        const uint4 u_lo = load_vec<uint4>(up + g * 16);
        const uint4 u_hi = load_vec<uint4>(up + g * 16 + 8);
        const std::uint32_t gb[8] = {g_lo.x, g_lo.y, g_lo.z, g_lo.w, g_hi.x, g_hi.y, g_hi.z, g_hi.w};
        const std::uint32_t ub[8] = {u_lo.x, u_lo.y, u_lo.z, u_lo.w, u_hi.x, u_hi.y, u_hi.z, u_hi.w};
        float2 vals[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float2 gf = bf16x2_to_float2(gb[i]);
            const float2 uf = bf16x2_to_float2(ub[i]);
            vals[i].x       = silu_f32(gf.x) * uf.x;
            vals[i].y       = silu_f32(gf.y) * uf.y;
        }
        const auto q = quantize_nvfp4_group16(vals, inv_scale_2);
        store_vec<uint2>(cp + g * 8, make_uint2(q.codes_lo, q.codes_hi));
        sp[g] = q.scale;
    }
}

__global__ __launch_bounds__(kVecThreads) void swiglu_split_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    std::int64_t total_pairs) {
    const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * kVecThreads + threadIdx.x;
    if (idx >= total_pairs) return;
    const float2 g = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(gate)[idx]);
    const float2 u = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(up)[idx]);
    reinterpret_cast<__nv_bfloat162*>(out)[idx] =
        __floats2bfloat162_rn(silu_f32(g.x) * u.x, silu_f32(g.y) * u.y);
}

__global__ __launch_bounds__(kVecThreads) void swiglu_split_and_quantize_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    std::uint8_t* __restrict__ codes,
    std::uint8_t* __restrict__ scales,
    float* __restrict__ act_scale_2,
    std::int32_t inter,
    float static_input_scale) {
    __shared__ float smem[kVecWarps];
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const __nv_bfloat16* gp = gate + static_cast<std::int64_t>(t) * inter;
    const __nv_bfloat16* up_p = up + static_cast<std::int64_t>(t) * inter;
    const int n_groups = inter >> 4;

    float inv_scale_2 = 0.0f;
    if (static_input_scale > 0.0f) {
        inv_scale_2 = 1.0f / static_input_scale;
        if (tid == 0 && act_scale_2) act_scale_2[t] = static_input_scale;
    } else {
        float max_abs = 0.0f;
        for (int i = tid; i < inter / 2; i += kVecThreads) {
            const float2 g = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(gp)[i]);
            const float2 u = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(up_p)[i]);
            max_abs = fmaxf(max_abs, fmaxf(fabsf(silu_f32(g.x) * u.x), fabsf(silu_f32(g.y) * u.y)));
        }
        const float row_amax = fmaxf(block_reduce_max(max_abs, smem), 1e-12f);
        const float scale_2  = row_amax * (1.0f / 2688.0f);
        inv_scale_2          = 2688.0f / row_amax;
        if (tid == 0 && act_scale_2) act_scale_2[t] = scale_2;
    }

    std::uint8_t* cp = codes + static_cast<std::int64_t>(t) * (inter >> 1);
    std::uint8_t* sp = scales + static_cast<std::int64_t>(t) * n_groups;
    for (int g = tid; g < n_groups; g += kVecThreads) {
        const uint4 g_lo = load_vec<uint4>(gp + g * 16);
        const uint4 g_hi = load_vec<uint4>(gp + g * 16 + 8);
        const uint4 u_lo = load_vec<uint4>(up_p + g * 16);
        const uint4 u_hi = load_vec<uint4>(up_p + g * 16 + 8);
        const std::uint32_t gb[8] = {g_lo.x, g_lo.y, g_lo.z, g_lo.w, g_hi.x, g_hi.y, g_hi.z, g_hi.w};
        const std::uint32_t ub[8] = {u_lo.x, u_lo.y, u_lo.z, u_lo.w, u_hi.x, u_hi.y, u_hi.z, u_hi.w};
        float2 vals[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float2 gf = bf16x2_to_float2(gb[i]);
            const float2 uf = bf16x2_to_float2(ub[i]);
            vals[i].x       = silu_f32(gf.x) * uf.x;
            vals[i].y       = silu_f32(gf.y) * uf.y;
        }
        const auto q = quantize_nvfp4_group16(vals, inv_scale_2);
        store_vec<uint2>(cp + g * 8, make_uint2(q.codes_lo, q.codes_hi));
        sp[g] = q.scale;
    }
}

// =============================================================================
// 6. Gated Attention Sigmoid Multiply & Vision Embed Scatter
// =============================================================================
__global__ __launch_bounds__(kVecThreads) void gated_attn_sigmoid_mul_kernel(
    __nv_bfloat16* __restrict__ attn_out,
    const __nv_bfloat16* __restrict__ gate,
    std::int64_t pairs) {
    const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * kVecThreads + threadIdx.x;
    if (idx >= pairs) return;
    auto* ap       = reinterpret_cast<__nv_bfloat162*>(attn_out) + idx;
    const float2 a = __bfloat1622float2(*ap);
    const float2 g = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(gate)[idx]);
    const float s0 = 1.0f / (1.0f + expf(-g.x));
    const float s1 = 1.0f / (1.0f + expf(-g.y));
    *ap            = __floats2bfloat162_rn(a.x * s0, a.y * s1);
}

__global__ __launch_bounds__(kVecThreads) void scatter_vision_embeds_kernel(
    const std::int32_t* __restrict__ token_ids,
    std::int32_t patch_token_id,
    const __nv_bfloat16* __restrict__ vision_embeds,
    std::int32_t num_vision_tokens,
    __nv_bfloat16* __restrict__ hidden,
    std::int32_t T,
    std::int32_t D) {
    // One block per prompt token; count preceding patch tokens via small scan (T <= prefill_chunk).
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (t >= T || token_ids[t] != patch_token_id) return;

    __shared__ int s_vidx;
    if (tid == 0) {
        int count = 0;
        for (int i = 0; i < t; ++i) {
            if (token_ids[i] == patch_token_id) ++count;
        }
        s_vidx = count;
    }
    __syncthreads();
    const int vidx = s_vidx;
    if (vidx >= num_vision_tokens) return;

    const __nv_bfloat16* src = vision_embeds + static_cast<std::int64_t>(vidx) * D;
    __nv_bfloat16* dst       = hidden + static_cast<std::int64_t>(t) * D;
    for (int i = tid; i < D / 8; i += kVecThreads) {
        store_vec<uint4>(dst + i * 8, load_vec<uint4>(src + i * 8));
    }
}

}  // namespace

void embed_nvfp4_lookup_norm(const std::int32_t* token_ids, const Nvfp4Matrix& embed,
                             __nv_bfloat16* out, std::int32_t T, float eps,
                             bool normalize, cudaStream_t stream) {
    if (T <= 0) return;
    embed_nvfp4_lookup_norm_kernel<<<T, kVecThreads, 0, stream>>>(
        token_ids, embed.codes, embed.scales, embed.weight_scale_2, out, embed.K, eps, normalize);
}

void rmsnorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out,
                  std::int32_t T, std::int32_t D, float eps, bool unit_offset,
                  cudaStream_t stream) {
    if (T <= 0) return;
    if (w == nullptr) {
        rmsnorm_bf16_kernel<false, false><<<T, kVecThreads, 0, stream>>>(x, nullptr, out, D, eps);
    } else if (unit_offset) {
        rmsnorm_bf16_kernel<true, true><<<T, kVecThreads, 0, stream>>>(x, w, out, D, eps);
    } else {
        rmsnorm_bf16_kernel<true, false><<<T, kVecThreads, 0, stream>>>(x, w, out, D, eps);
    }
}

void nvfp4_quantize_activations(const __nv_bfloat16* x, Nvfp4Activation out,
                                std::int32_t T, std::int32_t K,
                                float static_input_scale, cudaStream_t stream) {
    if (T <= 0) return;
    nvfp4_quantize_activations_kernel<<<T, kVecThreads, 0, stream>>>(
        x, out.codes, out.scales, out.act_scale_2, K, static_input_scale);
}

void rmsnorm_offset_quantize_nvfp4(const __nv_bfloat16* x, const __nv_bfloat16* w,
                                   Nvfp4Activation out, std::int32_t T, std::int32_t D,
                                   float eps, float static_input_scale, cudaStream_t stream) {
    if (T <= 0) return;
    rmsnorm_offset_quantize_nvfp4_kernel<<<T, kVecThreads, 0, stream>>>(
        x, w, out.codes, out.scales, out.act_scale_2, D, eps, static_input_scale);
}

void post_rmsnorm_residual_add(const __nv_bfloat16* sublayer_out, const __nv_bfloat16* w,
                               __nv_bfloat16* residual, std::int32_t T, std::int32_t D,
                               float post_eps, cudaStream_t stream) {
    if (T <= 0) return;
    post_rmsnorm_residual_add_kernel<<<T, kVecThreads, 0, stream>>>(
        sublayer_out, w, residual, D, post_eps);
}

void swiglu_bf16(const __nv_bfloat16* gate_up, __nv_bfloat16* out,
                 std::int32_t T, std::int32_t inter, cudaStream_t stream) {
    if (T <= 0) return;
    const std::int64_t pairs = static_cast<std::int64_t>(T) * (inter / 2);
    const int blocks         = static_cast<int>((pairs + kVecThreads - 1) / kVecThreads);
    swiglu_bf16_kernel<<<blocks, kVecThreads, 0, stream>>>(gate_up, out, T, inter);
}

void swiglu_split_bf16(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out,
                       std::int32_t T, std::int32_t inter, cudaStream_t stream) {
    if (T <= 0) return;
    const std::int64_t pairs = static_cast<std::int64_t>(T) * (inter / 2);
    const int blocks         = static_cast<int>((pairs + kVecThreads - 1) / kVecThreads);
    swiglu_split_bf16_kernel<<<blocks, kVecThreads, 0, stream>>>(gate, up, out, pairs);
}

void swiglu_and_quantize_nvfp4(const __nv_bfloat16* gate_up, Nvfp4Activation down_act,
                               std::int32_t T, std::int32_t inter,
                               float static_input_scale, cudaStream_t stream) {
    if (T <= 0) return;
    if (inter <= 20480 && (inter & 15) == 0) {
        swiglu_and_quantize_nvfp4_smem_kernel<<<T, kVecThreads, 0, stream>>>(
            gate_up, down_act.codes, down_act.scales, down_act.act_scale_2, inter, static_input_scale);
    } else {
        swiglu_and_quantize_nvfp4_kernel<<<T, kVecThreads, 0, stream>>>(
            gate_up, down_act.codes, down_act.scales, down_act.act_scale_2, inter, static_input_scale);
    }
}

void swiglu_split_and_quantize_nvfp4(const __nv_bfloat16* gate, const __nv_bfloat16* up,
                                     Nvfp4Activation down_act, std::int32_t T, std::int32_t inter,
                                     float static_input_scale, cudaStream_t stream) {
    if (T <= 0) return;
    swiglu_split_and_quantize_nvfp4_kernel<<<T, kVecThreads, 0, stream>>>(
        gate, up, down_act.codes, down_act.scales, down_act.act_scale_2, inter, static_input_scale);
}

void gated_attn_sigmoid_mul(__nv_bfloat16* attn_out, const __nv_bfloat16* gate,
                            std::int32_t T, std::int32_t D, cudaStream_t stream) {
    if (T <= 0) return;
    const std::int64_t pairs = static_cast<std::int64_t>(T) * (D / 2);
    const int blocks         = static_cast<int>((pairs + kVecThreads - 1) / kVecThreads);
    gated_attn_sigmoid_mul_kernel<<<blocks, kVecThreads, 0, stream>>>(attn_out, gate, pairs);
}

void scatter_vision_embeds(const std::int32_t* token_ids, std::int32_t patch_token_id,
                           const __nv_bfloat16* vision_embeds, std::int32_t num_vision_tokens,
                           __nv_bfloat16* hidden, std::int32_t T, std::int32_t D,
                           cudaStream_t stream) {
    if (T <= 0 || num_vision_tokens <= 0) return;
    scatter_vision_embeds_kernel<<<T, kVecThreads, 0, stream>>>(
        token_ids, patch_token_id, vision_embeds, num_vision_tokens, hidden, T, D);
}

}  // namespace glimmerengine::kernels
