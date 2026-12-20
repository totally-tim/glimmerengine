// Muse Glimmer 1.5 DFlash-2 Drafter CUDA kernels for Blackwell sm_120a.

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/common/l2.cuh"
#include "kernels/common/math.cuh"
#include "kernels/common/math.h"
#include "kernels/common/score_id_order.cuh"
#include "kernels/common/warp.cuh"
#include "kernels/dflash/dflash.h"

#include <cuda_bf16.h>
#include <math_constants.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace glimmerengine::kernels {
namespace {

inline constexpr int kDflashK = dims::kDflashSelectorTopK;  // 16

__device__ __forceinline__ unsigned long long dflash_splitmix64(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

__device__ __forceinline__ float dflash_uniform(std::uint64_t seed, std::int32_t pos,
                                                std::uint32_t draw_id, std::uint32_t slot) {
    unsigned long long key = seed;
    key = dflash_splitmix64(key ^ (static_cast<unsigned long long>(static_cast<std::uint32_t>(pos)) *
                                   0xD1B54A32D192ED03ull));
    key = dflash_splitmix64(key ^ (static_cast<unsigned long long>(draw_id) << 16) ^
                            (static_cast<unsigned long long>(slot) * 0x2545F4914F6CDD1Dull));
    const unsigned int bits = static_cast<unsigned int>(key >> 40);
    return static_cast<float>(bits) * (1.0f / 16777216.0f);
}

// -----------------------------------------------------------------------------
// 1. Target hidden state capture tap -> [T, 5 * 6656]
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void dflash_capture_tap_kernel(
    const __nv_bfloat16* __restrict__ hidden, __nv_bfloat16* __restrict__ tap_out,
    std::int32_t T, std::int32_t tap_idx) {
    constexpr std::int32_t kVecs = dims::kHidden / 8;  // 832 uint4 per token
    const std::int32_t t = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t v = static_cast<std::int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= T || v >= kVecs) return;

    const auto* src = reinterpret_cast<const uint4*>(
        hidden + static_cast<std::int64_t>(t) * dims::kHidden);
    auto* dst = reinterpret_cast<uint4*>(
        tap_out + static_cast<std::int64_t>(t) * dims::kDflashFcInCols +
        static_cast<std::int64_t>(tap_idx) * dims::kHidden);
    dst[v] = src[v];
}

// -----------------------------------------------------------------------------
// 2. DFlash QKV split + learned per-head RMSNorm (Q, K) + NeoX RoPE
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(32) void dflash_qkv_split_qknorm_rope_kernel(
    const __nv_bfloat16* __restrict__ qkv, const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w, const std::int32_t* __restrict__ positions,
    __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out, std::int32_t T, float rope_theta, float rms_eps) {
    constexpr int kQHeads  = dims::kDflashQHeads;   // 32
    constexpr int kKvHeads = dims::kDflashKvHeads;  // 8
    constexpr int kD       = dims::kDflashHeadDim;  // 128
    constexpr int kQkvCols = (kQHeads + 2 * kKvHeads) * kD;  // 6144

    const int head_slot = static_cast<int>(blockIdx.x);  // 0..47
    const int t         = static_cast<int>(blockIdx.y);
    const int lane      = static_cast<int>(threadIdx.x);
    if (t >= T) return;

    const __nv_bfloat16* row = qkv + static_cast<std::int64_t>(t) * kQkvCols;

    if (head_slot >= kQHeads + kKvHeads) {
        // V head copy (no norm, no RoPE).
        const int vh = head_slot - (kQHeads + kKvHeads);
        const __nv_bfloat16* src = row + (kQHeads + kKvHeads + vh) * kD;
        __nv_bfloat16* dst       = v_out + (static_cast<std::int64_t>(t) * kKvHeads + vh) * kD;
        // 32 lanes * 4 BF16 = 128 elements (uint2 per lane).
        reinterpret_cast<uint2*>(dst)[lane] = reinterpret_cast<const uint2*>(src)[lane];
        return;
    }

    const bool is_q = (head_slot < kQHeads);
    const int h     = is_q ? head_slot : (head_slot - kQHeads);
    const __nv_bfloat16* src = row + head_slot * kD;
    const __nv_bfloat16* nw  = is_q ? q_norm_w : k_norm_w;
    __nv_bfloat16* dst = is_q
        ? (q_out + (static_cast<std::int64_t>(t) * kQHeads + h) * kD)
        : (k_out + (static_cast<std::int64_t>(t) * kKvHeads + h) * kD);

    // NeoX half-split pairs: lane owns (i0 = lane, i0+64) and (i1 = lane+32, i1+64).
    const int i0 = lane;
    const int i1 = lane + 32;
    const float a0 = __bfloat162float(src[i0]);
    const float b0 = __bfloat162float(src[i0 + 64]);
    const float a1 = __bfloat162float(src[i1]);
    const float b1 = __bfloat162float(src[i1 + 64]);

    float ss = a0 * a0 + b0 * b0 + a1 * a1 + b1 * b1;
    ss       = warp_sum(ss);
    const float inv_rms = rsqrtf(ss * (1.0f / static_cast<float>(kD)) + rms_eps);

    const float na0 = a0 * inv_rms * __bfloat162float(nw[i0]);
    const float nb0 = b0 * inv_rms * __bfloat162float(nw[i0 + 64]);
    const float na1 = a1 * inv_rms * __bfloat162float(nw[i1]);
    const float nb1 = b1 * inv_rms * __bfloat162float(nw[i1 + 64]);

    const float pos = static_cast<float>(positions[t]);
    const float f0  = pos * powf(rope_theta, -2.0f * static_cast<float>(i0) / static_cast<float>(kD));
    const float f1  = pos * powf(rope_theta, -2.0f * static_cast<float>(i1) / static_cast<float>(kD));
    float s0, c0, s1, c1;
    __sincosf(f0, &s0, &c0);
    __sincosf(f1, &s1, &c1);

    dst[i0]      = __float2bfloat16(na0 * c0 - nb0 * s0);
    dst[i0 + 64] = __float2bfloat16(nb0 * c0 + na0 * s0);
    dst[i1]      = __float2bfloat16(na1 * c1 - nb1 * s1);
    dst[i1 + 64] = __float2bfloat16(nb1 * c1 + na1 * s1);
}

// -----------------------------------------------------------------------------
// 3. DFlash Context KV store: per-head learned k_norm + NeoX RoPE -> cyclic SWA ring
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(32) void dflash_context_kv_store_kernel(
    const __nv_bfloat16* __restrict__ k_raw, const __nv_bfloat16* __restrict__ v_raw,
    const __nv_bfloat16* __restrict__ k_norm_w, const std::int32_t* __restrict__ positions,
    std::int32_t active_slot, DflashKvPoolView pool, std::int32_t dflash_layer,
    std::int32_t T, float rope_theta, float rms_eps) {
    constexpr int kKvHeads = dims::kDflashKvHeads;  // 8
    constexpr int kD       = dims::kDflashHeadDim;  // 128
    constexpr int kWin     = dims::kDflashWindow;   // 2048

    const int h    = static_cast<int>(blockIdx.x);
    const int t    = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    if (t >= T || h >= kKvHeads) return;

    const std::int32_t pos = positions[t];
    if (pos < 0) return;
    const std::int32_t ring_pos = pos & (kWin - 1);

    const std::int64_t kv_base =
        (((static_cast<std::int64_t>(active_slot) * dims::kDflashLayers + dflash_layer) * kWin +
          ring_pos) * kKvHeads + h) * kD;

    // Copy V directly (32 lanes * 4 BF16 = 128).
    const __nv_bfloat16* v_src = v_raw + (static_cast<std::int64_t>(t) * kKvHeads + h) * kD;
    reinterpret_cast<uint2*>(pool.v_ring + kv_base)[lane] =
        reinterpret_cast<const uint2*>(v_src)[lane];

    // Normalize K + NeoX RoPE -> k_ring.
    const __nv_bfloat16* k_src = k_raw + (static_cast<std::int64_t>(t) * kKvHeads + h) * kD;
    const int i0 = lane;
    const int i1 = lane + 32;
    const float a0 = __bfloat162float(k_src[i0]);
    const float b0 = __bfloat162float(k_src[i0 + 64]);
    const float a1 = __bfloat162float(k_src[i1]);
    const float b1 = __bfloat162float(k_src[i1 + 64]);

    float ss = a0 * a0 + b0 * b0 + a1 * a1 + b1 * b1;
    ss       = warp_sum(ss);
    const float inv_rms = rsqrtf(ss * (1.0f / static_cast<float>(kD)) + rms_eps);

    const float na0 = a0 * inv_rms * __bfloat162float(k_norm_w[i0]);
    const float nb0 = b0 * inv_rms * __bfloat162float(k_norm_w[i0 + 64]);
    const float na1 = a1 * inv_rms * __bfloat162float(k_norm_w[i1]);
    const float nb1 = b1 * inv_rms * __bfloat162float(k_norm_w[i1 + 64]);

    const float fpos = static_cast<float>(pos);
    const float f0   = fpos * powf(rope_theta, -2.0f * static_cast<float>(i0) / static_cast<float>(kD));
    const float f1   = fpos * powf(rope_theta, -2.0f * static_cast<float>(i1) / static_cast<float>(kD));
    float s0, c0, s1, c1;
    __sincosf(f0, &s0, &c0);
    __sincosf(f1, &s1, &c1);

    __nv_bfloat16* k_dst = pool.k_ring + kv_base;
    k_dst[i0]      = __float2bfloat16(na0 * c0 - nb0 * s0);
    k_dst[i0 + 64] = __float2bfloat16(nb0 * c0 + na0 * s0);
    k_dst[i1]      = __float2bfloat16(na1 * c1 - nb1 * s1);
    k_dst[i1 + 64] = __float2bfloat16(nb1 * c1 + na1 * s1);
}

// -----------------------------------------------------------------------------
// 4. Weight-once BF16 small-T linear (conv kernel_projection & selector hidden_projection)
// -----------------------------------------------------------------------------
template <int MaxT, int RowWarps, int KSplit>
__global__ __launch_bounds__(RowWarps * KSplit * 32) void bf16_linear_small_t_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out, std::int32_t T, std::int32_t N, std::int32_t K) {
    const int warp     = static_cast<int>(threadIdx.x) >> 5;
    const int lane     = static_cast<int>(threadIdx.x) & 31;
    const int row_warp = warp / KSplit;
    const int k_slice  = warp % KSplit;
    const int row      = static_cast<int>(blockIdx.x) * RowWarps + row_warp;
    if (row >= N) return;

    float acc[MaxT];
#pragma unroll
    for (int t = 0; t < MaxT; ++t) acc[t] = 0.0f;

    const std::int32_t k_vecs = K >> 3;  // uint4 = 8 BF16 elements
    const auto* w_row = reinterpret_cast<const uint4*>(w + static_cast<std::int64_t>(row) * K);

    for (std::int32_t kv = k_slice * 32 + lane; kv < k_vecs; kv += KSplit * 32) {
        const uint4 wv = w_row[kv];
        const auto* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 wf[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(wp[j]);

#pragma unroll
        for (int t = 0; t < MaxT; ++t) {
            if (t < T) {
                const uint4 xv = reinterpret_cast<const uint4*>(
                    x + static_cast<std::int64_t>(t) * K)[kv];
                const auto* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 xf = __bfloat1622float2(xp[j]);
                    acc[t] = fmaf(xf.x, wf[j].x, fmaf(xf.y, wf[j].y, acc[t]));
                }
            }
        }
    }

    if constexpr (KSplit == 1) {
#pragma unroll
        for (int t = 0; t < MaxT; ++t) {
            if (t < T) {
                const float s = warp_sum(acc[t]);
                if (lane == 0) out[static_cast<std::int64_t>(t) * N + row] = __float2bfloat16(s);
            }
        }
    } else {
        __shared__ float smem[RowWarps][KSplit][MaxT];
#pragma unroll
        for (int t = 0; t < MaxT; ++t) {
            if (t < T) {
                const float s = warp_sum(acc[t]);
                if (lane == 0) smem[row_warp][k_slice][t] = s;
            }
        }
        __syncthreads();
        if (k_slice == 0 && lane < T) {
            float total = smem[row_warp][0][lane];
#pragma unroll
            for (int ks = 1; ks < KSplit; ++ks) total += smem[row_warp][ks][lane];
            out[static_cast<std::int64_t>(lane) * N + row] = __float2bfloat16(total);
        }
    }
}

// -----------------------------------------------------------------------------
// 5. Dynamic 2-tap grouped depthwise convolution (group_size = 16, 416 groups)
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void dflash_grouped_conv_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ proj,
    const __nv_bfloat16* __restrict__ base_side, __nv_bfloat16* __restrict__ out,
    std::int32_t T, std::int32_t block_size, std::int32_t side) {
    constexpr std::int32_t kD         = dims::kDflashHidden;      // 6656
    constexpr std::int32_t kGroups    = dims::kDflashConvGroups;  // 416
    constexpr std::int32_t kProjCols  = dims::kDflashConvProjRows;  // 1664 = 2 * 2 * 416

    const std::int32_t t = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t c = static_cast<std::int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= T || c >= kD) return;

    const std::int32_t g = c >> 4;  // / 16
    const std::int32_t p = (block_size & (block_size - 1)) == 0 ? (t & (block_size - 1))
                                                                : (t % block_size);

    const __nv_bfloat16* proj_row = proj + static_cast<std::int64_t>(t) * kProjCols +
                                    static_cast<std::int64_t>(side) * (2 * kGroups);
    const float d0 = __bfloat162float(proj_row[g]);
    const float d1 = __bfloat162float(proj_row[kGroups + g]);

    const float c0 = __bfloat162float(base_side[c]) + d0;
    float y        = c0 * __bfloat162float(x[static_cast<std::int64_t>(t) * kD + c]);

    if (p >= 1) {
        const float c1 = __bfloat162float(base_side[kD + c]) + d1;
        y = fmaf(c1, __bfloat162float(x[static_cast<std::int64_t>(t - 1) * kD + c]), y);
    }
    out[static_cast<std::int64_t>(t) * kD + c] = __float2bfloat16(y);
}

// -----------------------------------------------------------------------------
// 6. Fused residual add + plain RMSNorm
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void dflash_residual_add_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ sublayer_out, __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ out,
    std::int32_t T, std::int32_t D, float eps) {
    const std::int32_t t = static_cast<std::int32_t>(blockIdx.x);
    if (t >= T) return;

    const std::int32_t tid   = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t vecs  = D >> 3;
    const auto* sub_v        = reinterpret_cast<const uint4*>(sublayer_out + static_cast<std::int64_t>(t) * D);
    auto* res_v              = reinterpret_cast<uint4*>(residual + static_cast<std::int64_t>(t) * D);
    const auto* w_v          = reinterpret_cast<const uint4*>(w);
    auto* out_v              = reinterpret_cast<uint4*>(out + static_cast<std::int64_t>(t) * D);

    float ss = 0.0f;
    for (std::int32_t i = tid; i < vecs; i += blockDim.x) {
        const uint4 sv = sub_v[i];
        uint4 rv       = res_v[i];
        const auto* sp = reinterpret_cast<const __nv_bfloat162*>(&sv);
        auto* rp       = reinterpret_cast<__nv_bfloat162*>(&rv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 sf = __bfloat1622float2(sp[j]);
            const float2 rf = __bfloat1622float2(rp[j]);
            const float x0  = rf.x + sf.x;
            const float x1  = rf.y + sf.y;
            rp[j]           = __floats2bfloat162_rn(x0, x1);
            const float2 r2 = __bfloat1622float2(rp[j]);
            ss += r2.x * r2.x + r2.y * r2.y;
        }
        res_v[i] = rv;
    }

    __shared__ float warp_ss[8];
    ss = warp_sum(ss);
    if ((tid & 31) == 0) warp_ss[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? warp_ss[tid] : 0.0f;
        v       = warp_sum(v);
        if (tid == 0) warp_ss[0] = rsqrtf(v / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_rms = warp_ss[0];

    for (std::int32_t i = tid; i < vecs; i += blockDim.x) {
        const uint4 rv = res_v[i];
        const uint4 wv = w_v[i];
        uint4 ov;
        const auto* rp = reinterpret_cast<const __nv_bfloat162*>(&rv);
        const auto* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        auto* op       = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 rf = __bfloat1622float2(rp[j]);
            const float2 wf = __bfloat1622float2(wp[j]);
            op[j]           = __floats2bfloat162_rn(rf.x * inv_rms * wf.x, rf.y * inv_rms * wf.y);
        }
        out_v[i] = ov;
    }
}

// -----------------------------------------------------------------------------
// 7. Non-causal symmetric SWA-2048 DFlash-2 block attention (Hq=32, Hkv=8, GQA=4, D=128)
//    1 CTA = (kv_head, token_in_block), 4 warps = 4 Q heads sharing one KV head.
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(128) void dflash_block_attention_kernel(
    const __nv_bfloat16* __restrict__ block_q, const __nv_bfloat16* __restrict__ block_k,
    const __nv_bfloat16* __restrict__ block_v, const std::int32_t* __restrict__ base_pos_dev,
    std::int32_t active_slot, DflashKvPoolView pool, std::int32_t dflash_layer,
    std::int32_t block_size, __nv_bfloat16* __restrict__ out) {
    constexpr int kGqa     = dims::kDflashQHeads / dims::kDflashKvHeads;  // 4
    constexpr int kKvHeads = dims::kDflashKvHeads;  // 8
    constexpr int kD       = dims::kDflashHeadDim;  // 128
    constexpr int kWin     = dims::kDflashWindow;   // 2048
    constexpr float kScale = 0.08838834764831845f;  // 1 / sqrt(128)

    const int kv_h   = static_cast<int>(blockIdx.x);  // 0..7
    const int tok_i  = static_cast<int>(blockIdx.y);  // 0..block_size-1
    const int warp   = static_cast<int>(threadIdx.x) >> 5;  // 0..3
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int q_h    = kv_h * kGqa + warp;
    if (tok_i >= block_size) return;

    const std::int32_t pos0   = *base_pos_dev;
    const std::int32_t q_pos  = pos0 + tok_i;
    const std::int32_t ctx_lo = max(0, q_pos - (kWin - 1));
    const std::int32_t ctx_hi = pos0;  // strictly before block anchor

    // Load Q[tok_i, q_h, 0..127] into registers (4 floats per lane, contiguous lane*4..+3).
    const __nv_bfloat16* q_ptr = block_q + (static_cast<std::int64_t>(tok_i) * dims::kDflashQHeads + q_h) * kD;
    const uint2 q_raw          = reinterpret_cast<const uint2*>(q_ptr)[lane];
    const auto* qp             = reinterpret_cast<const __nv_bfloat162*>(&q_raw);
    const float2 q01           = __bfloat1622float2(qp[0]);
    const float2 q23           = __bfloat1622float2(qp[1]);
    const float qf[4]          = {q01.x * kScale, q01.y * kScale, q23.x * kScale, q23.y * kScale};

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m      = -CUDART_INF_F;
    float l      = 0.0f;

    const std::int64_t layer_ring_base =
        (static_cast<std::int64_t>(active_slot) * dims::kDflashLayers + dflash_layer) * kWin;

    // Shared memory staging: 16 KV vectors at a time so all 4 warps share 1 global load.
    constexpr int kTile = 16;
    __shared__ __nv_bfloat16 sK[kTile][kD];
    __shared__ __nv_bfloat16 sV[kTile][kD];
    const int tid = static_cast<int>(threadIdx.x);  // 0..127

    auto attend_tile = [&](int count) {
#pragma unroll
        for (int j = 0; j < kTile; ++j) {
            if (j >= count) break;
            const uint2 kv_raw = reinterpret_cast<const uint2*>(sK[j])[lane];
            const auto* kp     = reinterpret_cast<const __nv_bfloat162*>(&kv_raw);
            const float2 k01   = __bfloat1622float2(kp[0]);
            const float2 k23   = __bfloat1622float2(kp[1]);
            float score = qf[0] * k01.x + qf[1] * k01.y + qf[2] * k23.x + qf[3] * k23.y;
            score       = warp_sum(score);

            const float m_new = fmaxf(m, score);
            const float alpha = __expf(m - m_new);
            const float p     = __expf(score - m_new);
            m                 = m_new;
            l                 = l * alpha + p;

            const uint2 vv_raw = reinterpret_cast<const uint2*>(sV[j])[lane];
            const auto* vp     = reinterpret_cast<const __nv_bfloat162*>(&vv_raw);
            const float2 v01   = __bfloat1622float2(vp[0]);
            const float2 v23   = __bfloat1622float2(vp[1]);
            acc[0] = fmaf(p, v01.x, acc[0] * alpha);
            acc[1] = fmaf(p, v01.y, acc[1] * alpha);
            acc[2] = fmaf(p, v23.x, acc[2] * alpha);
            acc[3] = fmaf(p, v23.y, acc[3] * alpha);
        }
    };

    // 1. Attend to cached context tokens [ctx_lo, ctx_hi).
    for (std::int32_t k0 = ctx_lo; k0 < ctx_hi; k0 += kTile) {
        const int count = min(kTile, ctx_hi - k0);
        // 128 threads load `count * 128` BF16 = `count * 16` uint4 = `count` iterations of 16 threads
        // -> each thread copies 2 uint4s (16 BF16) per 16-entry tile.
        for (int idx = tid; idx < count * (kD / 8); idx += 128) {
            const int j        = idx >> 4;   // / 16
            const int u4       = idx & 15;   // 0..15 (16 * 8 = 128 BF16)
            const int ring_pos = (k0 + j) & (kWin - 1);
            const std::int64_t off = ((layer_ring_base + ring_pos) * kKvHeads + kv_h) * kD;
            reinterpret_cast<uint4*>(sK[j])[u4] =
                reinterpret_cast<const uint4*>(pool.k_ring + off)[u4];
            reinterpret_cast<uint4*>(sV[j])[u4] =
                reinterpret_cast<const uint4*>(pool.v_ring + off)[u4];
        }
        __syncthreads();
        attend_tile(count);
        __syncthreads();
    }

    // 2. Attend bidirectionally to ALL `block_size` (<= 16) block tokens' own K/V.
    for (int idx = tid; idx < block_size * (kD / 8); idx += 128) {
        const int j  = idx >> 4;
        const int u4 = idx & 15;
        const std::int64_t off = (static_cast<std::int64_t>(j) * kKvHeads + kv_h) * kD;
        reinterpret_cast<uint4*>(sK[j])[u4] = reinterpret_cast<const uint4*>(block_k + off)[u4];
        reinterpret_cast<uint4*>(sV[j])[u4] = reinterpret_cast<const uint4*>(block_v + off)[u4];
    }
    __syncthreads();
    attend_tile(block_size);

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    __nv_bfloat16* out_ptr =
        out + (static_cast<std::int64_t>(tok_i) * dims::kDflashQHeads + q_h) * kD;
    uint2 out_raw;
    auto* op = reinterpret_cast<__nv_bfloat162*>(&out_raw);
    op[0]    = __floats2bfloat162_rn(acc[0] * inv_l, acc[1] * inv_l);
    op[1]    = __floats2bfloat162_rn(acc[2] * inv_l, acc[3] * inv_l);
    reinterpret_cast<uint2*>(out_ptr)[lane] = out_raw;
}

// -----------------------------------------------------------------------------
// 8. Exact Top-16 candidate extraction for DFlash-2 unary logits [slots, V]
// -----------------------------------------------------------------------------
__device__ __forceinline__ unsigned long long warp_sort32_desc(unsigned long long v, int lane) {
#pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        const bool asc = ((lane & size) != 0);
#pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const unsigned long long o = __shfl_xor_sync(0xffffffffu, v, stride);
            const bool lo_lane         = ((lane & stride) == 0);
            const bool take_max        = (lo_lane != asc);
            v                          = take_max ? (v > o ? v : o) : (v < o ? v : o);
        }
    }
    return v;
}

__device__ __forceinline__ unsigned long long warp_merge32_desc(unsigned long long a,
                                                                unsigned long long b, int lane) {
    b = __shfl_xor_sync(0xffffffffu, b, 31);
    a = (a > b) ? a : b;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        const unsigned long long o = __shfl_xor_sync(0xffffffffu, a, d);
        if ((a < o) != ((lane & d) != 0)) a = o;
    }
    return a;
}

__global__ __launch_bounds__(256) void dflash_topk_candidates_kernel(
    const float* __restrict__ logits, std::int32_t V,
    const std::int32_t* __restrict__ hot_token_ids,
    std::int32_t* __restrict__ candidate_ids_out, float* __restrict__ unary_logits_out) {
    const int slot = static_cast<int>(blockIdx.x);
    const int warp = static_cast<int>(threadIdx.x) >> 5;  // 0..7
    const int lane = static_cast<int>(threadIdx.x) & 31;

    const float* row          = logits + static_cast<std::int64_t>(slot) * V;
    unsigned long long top16  = 0ull;
    unsigned long long thresh = 0ull;

    for (int base = warp * 32; base < V; base += 256) {
        const int v            = base + lane;
        unsigned long long key = 0ull;
        if (v < V) {
            const float x = row[v];
            if (!::isnan(x)) {
                const std::int32_t gid = hot_token_ids ? hot_token_ids[v] : v;
                key = score_id_order_key(x, gid);
            }
        }
        if (__any_sync(0xffffffffu, key > thresh)) {
            const unsigned long long sorted = warp_sort32_desc(key, lane);
            top16  = warp_merge32_desc(top16, sorted, lane);
            thresh = __shfl_sync(0xffffffffu, top16, kDflashK - 1);
        }
    }

    __shared__ unsigned long long smem[8][kDflashK];
    if (lane < kDflashK) smem[warp][lane] = top16;
    __syncthreads();

    if (warp == 0) {
        unsigned long long merged = (lane < kDflashK) ? smem[0][lane] : 0ull;
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            const unsigned long long cand = (lane < kDflashK) ? smem[w][lane] : 0ull;
            merged = warp_merge32_desc(merged, cand, lane);
        }
        if (lane < kDflashK) {
            candidate_ids_out[slot * kDflashK + lane] = id_from_order_key(merged);
            unary_logits_out[slot * kDflashK + lane]  = score_from_order_key(merged);
        }
    }
}

// -----------------------------------------------------------------------------
// 9. CandidateSelector lattice scoring [slots, 16, 16]
//    grid = (16 pred, slots), block = 256 (8 warps; each warp scores 2 candidates)
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void dflash_selector_score_lattice_kernel(
    const __nv_bfloat16* __restrict__ pred_codebook,
    const __nv_bfloat16* __restrict__ succ_codebook,
    const __nv_bfloat16* __restrict__ proj_h,
    const std::int32_t* __restrict__ candidate_ids,
    const float* __restrict__ unary_logits,
    const std::int32_t* __restrict__ anchor_token_dev,
    float* __restrict__ scores_out) {
    constexpr int kRank = dims::kDflashSelectorRank;  // 256
    const int p         = static_cast<int>(blockIdx.x);  // 0..15 predecessor index
    const int e         = static_cast<int>(blockIdx.y);  // 0..slots-1
    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;  // 0..7
    const int lane      = tid & 31;

    const std::int32_t pred_tok =
        (e == 0) ? *anchor_token_dev : candidate_ids[(e - 1) * kDflashK + p];

    // Stage pred_codebook[pred_tok] * proj_h[e] into SMEM (256 floats, 1 per thread).
    __shared__ float s_pred_h[kRank];
    s_pred_h[tid] = __bfloat162float(pred_codebook[static_cast<std::int64_t>(pred_tok) * kRank + tid]) *
                    __bfloat162float(proj_h[static_cast<std::int64_t>(e) * kRank + tid]);
    __syncthreads();

    // Each warp computes dot products for 2 candidates: c = warp*2 and warp*2 + 1.
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        const int c = warp * 2 + sub;
        const std::int32_t cand_tok = candidate_ids[e * kDflashK + c];
        const __nv_bfloat16* succ   = succ_codebook + static_cast<std::int64_t>(cand_tok) * kRank;

        float dot = 0.0f;
#pragma unroll
        for (int k = lane; k < kRank; k += 32) {
            dot = fmaf(s_pred_h[k], __bfloat162float(succ[k]), dot);
        }
        dot = warp_sum(dot);
        if (lane == 0) {
            scores_out[(e * kDflashK + p) * kDflashK + c] =
                unary_logits[e * kDflashK + c] + dot;
        }
    }
}

// -----------------------------------------------------------------------------
// 10. CandidateSelector chain walk (greedy or temperature-sampled with q_probs)
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(32) void dflash_selector_walk_chain_kernel(
    const std::int32_t* __restrict__ candidate_ids, const float* __restrict__ scores,
    float temperature, std::uint64_t seed, const std::int32_t* __restrict__ base_pos_dev,
    std::uint32_t draw_id, std::int32_t* __restrict__ draft_tokens_out,
    DraftDistribution* __restrict__ dists_out, std::int32_t slots) {
    if (threadIdx.x != 0) return;

    const bool greedy     = !(temperature > 0.0f);
    const std::int32_t p0 = *base_pos_dev;
    int pred_idx          = 0;

    for (int e = 0; e < slots; ++e) {
        const float* row         = scores + (e * kDflashK + pred_idx) * kDflashK;
        const std::int32_t* cids = candidate_ids + e * kDflashK;

        int chosen = 0;
        if (greedy) {
            float best = row[0];
            for (int c = 1; c < kDflashK; ++c) {
                if (row[c] > best) {
                    best   = row[c];
                    chosen = c;
                }
            }
            if (dists_out != nullptr) dists_out[e].n = 0;
        } else {
            float max_s = row[0];
            for (int c = 1; c < kDflashK; ++c) max_s = fmaxf(max_s, row[c]);
            float probs[kDflashK];
            float sum = 0.0f;
            for (int c = 0; c < kDflashK; ++c) {
                probs[c] = expf((row[c] - max_s) / temperature);
                sum += probs[c];
            }
            const float inv = 1.0f / sum;
            for (int c = 0; c < kDflashK; ++c) probs[c] *= inv;
            if (dists_out != nullptr) {
                dists_out[e].n = kDflashK;
                for (int c = 0; c < kDflashK; ++c) {
                    dists_out[e].ids[c]   = cids[c];
                    dists_out[e].probs[c] = probs[c];
                }
            }
            const float u = dflash_uniform(seed, p0 + e + 1, draw_id, static_cast<std::uint32_t>(e));
            float cdf     = 0.0f;
            chosen        = kDflashK - 1;
            for (int c = 0; c < kDflashK; ++c) {
                cdf += probs[c];
                if (u < cdf) {
                    chosen = c;
                    break;
                }
            }
        }
        draft_tokens_out[e] = cids[chosen];
        pred_idx            = chosen;
    }
}

// -----------------------------------------------------------------------------
// 11. Best-first 16-node SpecTreeDesc builder over the DFlash-2 lattice
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(32) void dflash_selector_build_tree_kernel(
    const std::int32_t* __restrict__ candidate_ids, const float* __restrict__ scores,
    const std::int32_t* __restrict__ anchor_token_dev,
    const std::int32_t* __restrict__ base_pos_dev, std::int32_t active_slot,
    std::int32_t max_nodes, float branch_temperature, SpecTreeDesc* __restrict__ tree_out) {
    if (threadIdx.x != 0) return;

    const int limit       = min(max(1, max_nodes), kSpecTreeMaxNodes);
    const std::int32_t p0 = *base_pos_dev;
    const float inv_t     = (branch_temperature > 0.0f) ? (1.0f / branch_temperature) : 1.0f;

    // Precompute log-softmax over K=16 transitions for each (e, p) on the fly when expanding.
    SpecTreeDesc& tree = *tree_out;
    tree               = SpecTreeDesc{};
    tree.num_nodes     = 1;
    tree.max_depth     = 0;
    tree.active_slot   = active_slot;
    tree.pos0          = p0;
    tree.tokens[0]     = *anchor_token_dev;
    tree.parent[0]     = -1;
    tree.depth[0]      = 0;
    tree.ancestor_mask[0] = 1u;
    tree.dist_slot[0]     = 0;

    float node_logp[kSpecTreeMaxNodes];
    int node_cand_idx[kSpecTreeMaxNodes];
    std::uint16_t expanded_mask[kSpecTreeMaxNodes];
    node_logp[0]     = 0.0f;
    node_cand_idx[0] = 0;
    expanded_mask[0] = 0u;

    // Cache log-softmax probabilities of already-created nodes' outgoing edges.
    float out_logp[kSpecTreeMaxNodes][kDflashK];
    auto fill_out_logp = [&](int node_idx) {
        const int e = tree.depth[node_idx];  // edge slot 0..14
        if (e >= dims::kDflashDraftSlots) return;
        const int p      = (e == 0) ? 0 : node_cand_idx[node_idx];
        const float* row = scores + (e * kDflashK + p) * kDflashK;
        float max_s      = row[0];
        for (int c = 1; c < kDflashK; ++c) max_s = fmaxf(max_s, row[c]);
        float z = 0.0f;
        for (int c = 0; c < kDflashK; ++c) z += expf((row[c] - max_s) * inv_t);
        const float lse = max_s + logf(z) / inv_t;
        for (int c = 0; c < kDflashK; ++c) {
            out_logp[node_idx][c] = (row[c] - lse) * inv_t;
        }
    };
    fill_out_logp(0);

    // Best-first expansion: pick highest cumulative log-prob unexpanded edge (u, c).
    while (tree.num_nodes < limit) {
        int best_u   = -1;
        int best_c   = -1;
        float best_s = -CUDART_INF_F;
        for (int u = 0; u < tree.num_nodes; ++u) {
            const int e = tree.depth[u];
            if (e >= dims::kDflashDraftSlots) continue;
            for (int c = 0; c < kDflashK; ++c) {
                if ((expanded_mask[u] >> c) & 1u) continue;
                const float s = node_logp[u] + out_logp[u][c];
                if (s > best_s) {
                    best_s = s;
                    best_u = u;
                    best_c = c;
                }
            }
        }
        if (best_u < 0) break;
        expanded_mask[best_u] |= static_cast<std::uint16_t>(1u << best_c);

        const int nu       = tree.num_nodes++;
        const int d        = tree.depth[best_u] + 1;
        tree.tokens[nu]    = candidate_ids[(d - 1) * kDflashK + best_c];
        tree.parent[nu]    = best_u;
        tree.depth[nu]     = d;
        if (d > tree.max_depth) tree.max_depth = d;
        const int ci = tree.num_children[best_u];
        if (ci < kSpecTreeMaxChildren) {
            tree.children[best_u][ci]            = nu;
            tree.child_is_point_mass[best_u][ci] = 1;
            tree.num_children[best_u]            = ci + 1;
        }
        tree.ancestor_mask[nu] = tree.ancestor_mask[best_u] | (1u << static_cast<unsigned>(nu));
        tree.dist_slot[nu]     = static_cast<std::int8_t>(d);

        node_logp[nu]     = best_s;
        node_cand_idx[nu] = best_c;
        expanded_mask[nu] = 0u;
        fill_out_logp(nu);
    }
}

__global__ __launch_bounds__(32) void dflash_qknorm_rope_inplace_kernel(
    __nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ q_norm_w, const __nv_bfloat16* __restrict__ k_norm_w,
    const std::int32_t* __restrict__ positions, std::int32_t T, float rope_theta, float rms_eps) {
    constexpr int kQHeads  = dims::kDflashQHeads;   // 32
    constexpr int kKvHeads = dims::kDflashKvHeads;  // 8
    constexpr int kD       = dims::kDflashHeadDim;  // 128

    const int head_slot = static_cast<int>(blockIdx.x);  // 0..39
    const int t         = static_cast<int>(blockIdx.y);
    const int lane      = static_cast<int>(threadIdx.x);
    if (t >= T) return;

    const bool is_q = (head_slot < kQHeads);
    const int h     = is_q ? head_slot : (head_slot - kQHeads);
    __nv_bfloat16* vec = is_q
        ? (q + (static_cast<std::int64_t>(t) * kQHeads + h) * kD)
        : (k + (static_cast<std::int64_t>(t) * kKvHeads + h) * kD);
    const __nv_bfloat16* nw = is_q ? q_norm_w : k_norm_w;

    const int i0 = lane;
    const int i1 = lane + 32;
    const float a0 = __bfloat162float(vec[i0]);
    const float b0 = __bfloat162float(vec[i0 + 64]);
    const float a1 = __bfloat162float(vec[i1]);
    const float b1 = __bfloat162float(vec[i1 + 64]);

    const float ss      = warp_sum(a0 * a0 + b0 * b0 + a1 * a1 + b1 * b1);
    const float inv_rms = rsqrtf(ss * (1.0f / static_cast<float>(kD)) + rms_eps);
    const float na0     = a0 * inv_rms * __bfloat162float(nw[i0]);
    const float nb0     = b0 * inv_rms * __bfloat162float(nw[i0 + 64]);
    const float na1     = a1 * inv_rms * __bfloat162float(nw[i1]);
    const float nb1     = b1 * inv_rms * __bfloat162float(nw[i1 + 64]);

    const float pos = static_cast<float>(positions[t]);
    const float f0  = pos * powf(rope_theta, -2.0f * static_cast<float>(i0) / static_cast<float>(kD));
    const float f1  = pos * powf(rope_theta, -2.0f * static_cast<float>(i1) / static_cast<float>(kD));
    float s0, c0, s1, c1;
    __sincosf(f0, &s0, &c0);
    __sincosf(f1, &s1, &c1);

    vec[i0]      = __float2bfloat16(na0 * c0 - nb0 * s0);
    vec[i0 + 64] = __float2bfloat16(nb0 * c0 + na0 * s0);
    vec[i1]      = __float2bfloat16(na1 * c1 - nb1 * s1);
    vec[i1 + 64] = __float2bfloat16(nb1 * c1 + na1 * s1);
}

__global__ __launch_bounds__(32) void dflash_prepare_block_inputs_kernel(
    const std::int32_t* __restrict__ anchor_dev, const std::int32_t* __restrict__ base_pos_dev,
    std::int32_t mask_token_id, std::int32_t block_size,
    std::int32_t* __restrict__ ids_out, std::int32_t* __restrict__ pos_out) {
    const int i = static_cast<int>(threadIdx.x);
    if (i >= block_size) return;
    ids_out[i] = (i == 0) ? *anchor_dev : mask_token_id;
    pos_out[i] = *base_pos_dev + i;
}

__global__ __launch_bounds__(32) void dflash_prepare_chain_verify_inputs_kernel(
    const std::int32_t* __restrict__ anchor_dev, const std::int32_t* __restrict__ base_pos_dev,
    const std::int32_t* __restrict__ drafts_dev, std::int32_t k, std::int32_t active_slot,
    std::int32_t* __restrict__ ids_out, std::int32_t* __restrict__ pos_out,
    std::int32_t* __restrict__ slots_out) {
    const int i = static_cast<int>(threadIdx.x);
    if (i > k) return;
    ids_out[i]   = (i == 0) ? *anchor_dev : drafts_dev[i - 1];
    pos_out[i]   = *base_pos_dev + i;
    slots_out[i] = active_slot;
}

__global__ __launch_bounds__(32) void dflash_prepare_tree_verify_inputs_kernel(
    const SpecTreeDesc* __restrict__ tree, std::int32_t max_nodes,
    std::int32_t* __restrict__ ids_out, std::int32_t* __restrict__ pos_out) {
    const int i = static_cast<int>(threadIdx.x);
    if (i >= max_nodes) return;
    const int n = tree->num_nodes;
    if (i < n) {
        ids_out[i] = tree->tokens[i];
        pos_out[i] = tree->pos0 + tree->depth[i];
    } else {
        ids_out[i] = tree->tokens[0];
        pos_out[i] = tree->pos0;
    }
}

__global__ __launch_bounds__(256) void dflash_gather_tree_taps_kernel(
    const __nv_bfloat16* __restrict__ all_taps, const SpecTreeCommit* __restrict__ commit,
    __nv_bfloat16* __restrict__ out_taps, std::int32_t* __restrict__ out_positions) {
    constexpr std::int32_t kVecs = dims::kDflashFcInCols / 8;
    const int step = static_cast<int>(blockIdx.y);
    if (step >= commit->count) return;
    const int node = commit->path_nodes[step];
    const int v    = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (v == 0 && out_positions != nullptr) {
        out_positions[step] = commit->pos0 + step;
    }
    if (v >= kVecs) return;
    const auto* src = reinterpret_cast<const uint4*>(
        all_taps + static_cast<std::int64_t>(node) * dims::kDflashFcInCols);
    auto* dst = reinterpret_cast<uint4*>(
        out_taps + static_cast<std::int64_t>(step) * dims::kDflashFcInCols);
    dst[v] = src[v];
}

}  // namespace

void dflash_capture_tap(const __nv_bfloat16* hidden, __nv_bfloat16* tap_out,
                        std::int32_t T, std::int32_t tap_idx, cudaStream_t stream) {
    if (T <= 0) return;
    constexpr std::int32_t kVecs = dims::kHidden / 8;
    const dim3 grid(static_cast<unsigned>(div_up(kVecs, 256)), static_cast<unsigned>(T));
    dflash_capture_tap_kernel<<<grid, 256, 0, stream>>>(hidden, tap_out, T, tap_idx);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_qkv_split_qknorm_rope(const __nv_bfloat16* qkv, const __nv_bfloat16* q_norm_w,
                                  const __nv_bfloat16* k_norm_w, const std::int32_t* positions,
                                  __nv_bfloat16* q_out, __nv_bfloat16* k_out,
                                  __nv_bfloat16* v_out, std::int32_t T, float rope_theta,
                                  float rms_eps, cudaStream_t stream) {
    if (T <= 0) return;
    const dim3 grid(dims::kDflashQHeads + 2 * dims::kDflashKvHeads, static_cast<unsigned>(T));
    dflash_qkv_split_qknorm_rope_kernel<<<grid, 32, 0, stream>>>(
        qkv, q_norm_w, k_norm_w, positions, q_out, k_out, v_out, T, rope_theta, rms_eps);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_context_kv_store(const __nv_bfloat16* k_raw, const __nv_bfloat16* v_raw,
                             const __nv_bfloat16* k_norm_w, const std::int32_t* positions,
                             std::int32_t active_slot, const DflashKvPoolView& pool,
                             std::int32_t dflash_layer, std::int32_t T, float rope_theta,
                             float rms_eps, cudaStream_t stream) {
    if (T <= 0) return;
    const dim3 grid(dims::kDflashKvHeads, static_cast<unsigned>(T));
    dflash_context_kv_store_kernel<<<grid, 32, 0, stream>>>(
        k_raw, v_raw, k_norm_w, positions, active_slot, pool, dflash_layer, T, rope_theta, rms_eps);
    CUDA_CHECK(cudaGetLastError());
}

void bf16_linear_small_t(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out,
                         std::int32_t T, std::int32_t N, std::int32_t K, cudaStream_t stream) {
    if (T <= 0 || N <= 0) return;
    if ((K & 7) != 0) throw std::invalid_argument("bf16_linear_small_t: K must be multiple of 8");
    for (std::int32_t off = 0; off < T; off += 16) {
        const std::int32_t chunk = (T - off < 16) ? (T - off) : 16;
        const __nv_bfloat16* xp  = x + static_cast<std::int64_t>(off) * K;
        __nv_bfloat16* op        = out + static_cast<std::int64_t>(off) * N;
        if (chunk == 1) {
            const int blocks = div_up(N, 4);
            bf16_linear_small_t_kernel<1, 4, 2><<<blocks, 256, 0, stream>>>(xp, w, op, 1, N, K);
        } else if (chunk <= 4) {
            const int blocks = div_up(N, 4);
            bf16_linear_small_t_kernel<4, 4, 2><<<blocks, 256, 0, stream>>>(xp, w, op, chunk, N, K);
        } else if (chunk <= 8) {
            const int blocks = div_up(N, 4);
            bf16_linear_small_t_kernel<8, 4, 2><<<blocks, 256, 0, stream>>>(xp, w, op, chunk, N, K);
        } else {
            const int blocks = div_up(N, 4);
            bf16_linear_small_t_kernel<16, 4, 2><<<blocks, 256, 0, stream>>>(xp, w, op, chunk, N, K);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

void dflash_grouped_conv(const __nv_bfloat16* x, const __nv_bfloat16* proj,
                         const __nv_bfloat16* base_side, __nv_bfloat16* out,
                         std::int32_t T, std::int32_t block_size, std::int32_t side,
                         cudaStream_t stream) {
    if (T <= 0) return;
    const dim3 grid(static_cast<unsigned>(div_up(dims::kDflashHidden, 256)),
                    static_cast<unsigned>(T));
    dflash_grouped_conv_kernel<<<grid, 256, 0, stream>>>(
        x, proj, base_side, out, T, block_size, side);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_residual_add_rmsnorm(const __nv_bfloat16* sublayer_out, __nv_bfloat16* residual,
                                 const __nv_bfloat16* w, __nv_bfloat16* out,
                                 std::int32_t T, std::int32_t D, float eps, cudaStream_t stream) {
    if (T <= 0) return;
    dflash_residual_add_rmsnorm_kernel<<<static_cast<unsigned>(T), 256, 0, stream>>>(
        sublayer_out, residual, w, out, T, D, eps);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_block_attention(const __nv_bfloat16* block_q, const __nv_bfloat16* block_k,
                            const __nv_bfloat16* block_v, const std::int32_t* base_pos_dev,
                            std::int32_t active_slot, const DflashKvPoolView& pool,
                            std::int32_t dflash_layer, std::int32_t block_size,
                            __nv_bfloat16* out, cudaStream_t stream) {
    if (block_size <= 0) return;
    const dim3 grid(dims::kDflashKvHeads, static_cast<unsigned>(block_size));
    dflash_block_attention_kernel<<<grid, 128, 0, stream>>>(
        block_q, block_k, block_v, base_pos_dev, active_slot, pool, dflash_layer, block_size, out);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_topk_candidates(const float* logits, std::int32_t slots, std::int32_t V,
                            const std::int32_t* hot_token_ids,
                            std::int32_t* candidate_ids_out, float* unary_logits_out,
                            cudaStream_t stream) {
    if (slots <= 0) return;
    dflash_topk_candidates_kernel<<<static_cast<unsigned>(slots), 256, 0, stream>>>(
        logits, V, hot_token_ids, candidate_ids_out, unary_logits_out);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_selector_score_lattice(const __nv_bfloat16* pred_codebook,
                                   const __nv_bfloat16* succ_codebook,
                                   const __nv_bfloat16* proj_h,
                                   const std::int32_t* candidate_ids,
                                   const float* unary_logits,
                                   const std::int32_t* anchor_token_dev,
                                   float* scores_out, std::int32_t slots, cudaStream_t stream) {
    if (slots <= 0) return;
    const dim3 grid(kDflashK, static_cast<unsigned>(slots));
    dflash_selector_score_lattice_kernel<<<grid, 256, 0, stream>>>(
        pred_codebook, succ_codebook, proj_h, candidate_ids, unary_logits, anchor_token_dev,
        scores_out);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_selector_walk_chain(const std::int32_t* candidate_ids, const float* scores,
                                float temperature, std::uint64_t seed,
                                const std::int32_t* base_pos_dev, std::uint32_t draw_id,
                                std::int32_t* draft_tokens_out, DraftDistribution* dists_out,
                                std::int32_t slots, cudaStream_t stream) {
    if (slots <= 0) return;
    dflash_selector_walk_chain_kernel<<<1, 32, 0, stream>>>(
        candidate_ids, scores, temperature, seed, base_pos_dev, draw_id,
        draft_tokens_out, dists_out, slots);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_selector_build_tree(const std::int32_t* candidate_ids, const float* scores,
                                const std::int32_t* anchor_token_dev,
                                const std::int32_t* base_pos_dev, std::int32_t active_slot,
                                std::int32_t max_nodes, float branch_temperature,
                                SpecTreeDesc* tree_out, cudaStream_t stream) {
    dflash_selector_build_tree_kernel<<<1, 32, 0, stream>>>(
        candidate_ids, scores, anchor_token_dev, base_pos_dev, active_slot, max_nodes,
        branch_temperature, tree_out);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_kv_copy_slot(const DflashKvPoolView& src_pool, std::int32_t src_slot,
                         const DflashKvPoolView& dst_pool, std::int32_t dst_slot,
                         cudaStream_t stream) {
    constexpr std::size_t kRingElems =
        std::size_t(dims::kDflashLayers) * dims::kDflashWindow * dims::kDflashKvHeads *
        dims::kDflashHeadDim;
    const std::size_t bytes = kRingElems * sizeof(__nv_bfloat16);
    CUDA_CHECK(cudaMemcpyAsync(dst_pool.k_ring + static_cast<std::size_t>(dst_slot) * kRingElems,
                               src_pool.k_ring + static_cast<std::size_t>(src_slot) * kRingElems,
                               bytes, cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(dst_pool.v_ring + static_cast<std::size_t>(dst_slot) * kRingElems,
                               src_pool.v_ring + static_cast<std::size_t>(src_slot) * kRingElems,
                               bytes, cudaMemcpyDeviceToDevice, stream));
}

void dflash_qknorm_rope_inplace(__nv_bfloat16* q, __nv_bfloat16* k,
                                const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
                                const std::int32_t* positions, std::int32_t T,
                                float rope_theta, float rms_eps, cudaStream_t stream) {
    if (T <= 0) return;
    const dim3 grid(dims::kDflashQHeads + dims::kDflashKvHeads, static_cast<unsigned>(T));
    dflash_qknorm_rope_inplace_kernel<<<grid, 32, 0, stream>>>(
        q, k, q_norm_w, k_norm_w, positions, T, rope_theta, rms_eps);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_prepare_block_inputs(const std::int32_t* anchor_dev, const std::int32_t* base_pos_dev,
                                 std::int32_t mask_token_id, std::int32_t block_size,
                                 std::int32_t* ids_out, std::int32_t* pos_out,
                                 cudaStream_t stream) {
    dflash_prepare_block_inputs_kernel<<<1, 32, 0, stream>>>(
        anchor_dev, base_pos_dev, mask_token_id, block_size, ids_out, pos_out);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_prepare_chain_verify_inputs(const std::int32_t* anchor_dev,
                                        const std::int32_t* base_pos_dev,
                                        const std::int32_t* drafts_dev,
                                        std::int32_t k, std::int32_t active_slot,
                                        std::int32_t* ids_out, std::int32_t* pos_out,
                                        std::int32_t* slots_out, cudaStream_t stream) {
    dflash_prepare_chain_verify_inputs_kernel<<<1, 32, 0, stream>>>(
        anchor_dev, base_pos_dev, drafts_dev, k, active_slot, ids_out, pos_out, slots_out);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_prepare_tree_verify_inputs(const SpecTreeDesc* tree_dev, std::int32_t max_nodes,
                                       std::int32_t* ids_out, std::int32_t* pos_out,
                                       cudaStream_t stream) {
    dflash_prepare_tree_verify_inputs_kernel<<<1, 32, 0, stream>>>(
        tree_dev, max_nodes, ids_out, pos_out);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_gather_tree_taps(const __nv_bfloat16* all_taps, const SpecTreeCommit* commit_dev,
                             __nv_bfloat16* out_taps, std::int32_t* out_positions,
                             cudaStream_t stream) {
    constexpr std::int32_t kVecs = dims::kDflashFcInCols / 8;
    const dim3 grid(static_cast<unsigned>(div_up(kVecs, 256)), kSpecTreeMaxDepth);
    dflash_gather_tree_taps_kernel<<<grid, 256, 0, stream>>>(
        all_taps, commit_dev, out_taps, out_positions);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace glimmerengine::kernels
