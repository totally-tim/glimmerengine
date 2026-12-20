// Blackwell sm_120a NVFP4 dense linear kernels (W4A16 GEMV / Small-T / BF16-MMA + W4A4 mxf4nvf4 MMA).
// Adapted from cinference/src/ops/linear/nvfp4/* for direct ModelOpt HF safetensors layouts. See NOTICE.
#include "kernels/nvfp4/nvfp4.h"

#include "kernels/common/l2.cuh"
#include "kernels/common/memory.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/nvfp4_codec.cuh"
#include "kernels/common/warp.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace glimmerengine::kernels {
namespace {

// Streaming (L2 evict-first) 8-byte load for once-read weight codes.
__device__ __forceinline__ uint2 ld_weight_u64(const void* ptr) {
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ std::uint32_t ld_weight_u32(const void* ptr) {
    unsigned v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ std::uint8_t ld_weight_u8(const std::uint8_t* ptr) {
    unsigned v;
    asm volatile("ld.global.cs.u8 %0, [%1];" : "=r"(v) : "l"(ptr));
    return static_cast<std::uint8_t>(v);
}

// Convert 8 BF16 elements (uint4) to 8 clamped FP16 elements (uint4).
__device__ __forceinline__ uint4 bf16x8_to_f16x8(uint4 v) {
    const std::uint32_t in[4] = {v.x, v.y, v.z, v.w};
    std::uint32_t out[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = bf16x2_to_float2(in[i]);
        const __half2 h = __floats2half2_rn(
            fminf(fmaxf(f.x, -65504.0f), 65504.0f),
            fminf(fmaxf(f.y, -65504.0f), 65504.0f));
        out[i] = *reinterpret_cast<const std::uint32_t*>(&h);
    }
    return make_uint4(out[0], out[1], out[2], out[3]);
}

// Fast inner product of 16 E2M1 weights (uint2 = 8 bytes) with 16 BF16 activations (2 x uint4),
// returning raw unscaled dot product in FP32.
__device__ __forceinline__ float dot16_nvfp4_bf16(uint2 w_codes, uint4 x_lo, uint4 x_hi) {
    const std::uint32_t x_bits[8] = {
        x_lo.x, x_lo.y, x_lo.z, x_lo.w, x_hi.x, x_hi.y, x_hi.z, x_hi.w,
    };
    const std::uint32_t w_words[2] = {w_codes.x, w_codes.y};
    float acc0 = 0.0f;
    float acc1 = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const std::uint8_t wb = static_cast<std::uint8_t>((w_words[i >> 2] >> (8 * (i & 3))) & 0xFFu);
        const float2 wf       = decode_nvfp4_e2m1x2_f32(wb);
        const float2 xf       = bf16x2_to_float2(x_bits[i]);
        acc0                  = fmaf(wf.x, xf.x, acc0);
        acc1                  = fmaf(wf.y, xf.y, acc1);
    }
    return acc0 + acc1;
}

// Fast inner product of 16 E2M1 weights with 16 E2M1 activations using Blackwell FP16x2 SIMD
// (exact: max sum of 16 E2M1*E2M1 products is 16*36 = 576, exact in FP16 with 0 precision loss!).
__device__ __forceinline__ float dot16_nvfp4_nvfp4(uint2 w_codes, uint2 a_codes) {
    const std::uint32_t ww[2] = {w_codes.x, w_codes.y};
    const std::uint32_t aw[2] = {a_codes.x, a_codes.y};
    __half2 acc0 = __float2half2_rn(0.0f);
    __half2 acc1 = __float2half2_rn(0.0f);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const std::uint8_t wb0 = static_cast<std::uint8_t>((ww[0] >> (8 * i)) & 0xFFu);
        const std::uint8_t ab0 = static_cast<std::uint8_t>((aw[0] >> (8 * i)) & 0xFFu);
        const std::uint8_t wb1 = static_cast<std::uint8_t>((ww[1] >> (8 * i)) & 0xFFu);
        const std::uint8_t ab1 = static_cast<std::uint8_t>((aw[1] >> (8 * i)) & 0xFFu);
        acc0 = __hfma2(decode_nvfp4_e2m1x2_f16(wb0), decode_nvfp4_e2m1x2_f16(ab0), acc0);
        acc1 = __hfma2(decode_nvfp4_e2m1x2_f16(wb1), decode_nvfp4_e2m1x2_f16(ab1), acc1);
    }
    const float2 f0 = __half22float2(acc0);
    const float2 f1 = __half22float2(acc1);
    return (f0.x + f0.y) + (f1.x + f1.y);
}

// Fast decode of 16 E2M1 weights * E4M3 scale -> 16 BF16 (2 x uint4) using FP16x2 SIMD.
// Max value 6 * 448 = 2688 << 65504, min non-zero 0.5 * 2^-9 = 2^-10 >> 2^-14 (zero over/underflow!).
__device__ __forceinline__ void decode_nvfp4_group16_to_bf16(uint2 wc, std::uint8_t sc_u8,
                                                             uint4& out_lo, uint4& out_hi) {
    const __half2 h_sc        = __half2half2(decode_e4m3_f16(sc_u8));
    const std::uint32_t ww[2] = {wc.x, wc.y};
    std::uint32_t out_u32[8];
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        const std::uint8_t wb  = static_cast<std::uint8_t>((ww[p >> 2] >> (8 * (p & 3))) & 0xFFu);
        const __half2 hv       = __hmul2(decode_nvfp4_e2m1x2_f16(wb), h_sc);
        const float2 fv        = __half22float2(hv);
        const __nv_bfloat162 b = __floats2bfloat162_rn(fv.x, fv.y);
        out_u32[p]             = *reinterpret_cast<const std::uint32_t*>(&b);
    }
    out_lo = make_uint4(out_u32[0], out_u32[1], out_u32[2], out_u32[3]);
    out_hi = make_uint4(out_u32[4], out_u32[5], out_u32[6], out_u32[7]);
}

// =============================================================================
// 1. W4A16 High-Bandwidth GEMV (T == 1)
//    8 warps/CTA, 2 rows/warp = 16 output rows/CTA.
//    Each lane handles 16 elements (1 group) per step -> 512 elements/warp/step.
// =============================================================================
template <bool HasBias, bool Accumulate>
__global__ __launch_bounds__(256, 2) void nvfp4_w4a16_gemv_kernel(
    const __nv_bfloat16* __restrict__ x,
    const std::uint8_t* __restrict__ w_codes,
    const std::uint8_t* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out,
    float weight_scale_2,
    std::int32_t N,
    std::int32_t K) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * 8 + warp) * 2;
    const int row1 = row0 + 1;
    if (row0 >= N) return;
    const bool has_row1 = (row1 < N);

    const std::int64_t code_stride  = K >> 1;
    const std::int64_t scale_stride = K >> 4;
    const int n_groups              = K >> 4;

    const std::uint8_t* c0 = w_codes + static_cast<std::int64_t>(row0) * code_stride;
    const std::uint8_t* s0 = w_scales + static_cast<std::int64_t>(row0) * scale_stride;
    const std::uint8_t* c1 = has_row1 ? (c0 + code_stride) : c0;
    const std::uint8_t* s1 = has_row1 ? (s0 + scale_stride) : s0;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int g = lane; g < n_groups; g += 32) {
        const __nv_bfloat16* xp = x + g * 16;
        const uint4 x_lo        = load_vec<uint4>(xp);
        const uint4 x_hi        = load_vec<uint4>(xp + 8);

        const uint2 wc0         = ld_weight_u64(c0 + g * 8);
        const float sc0         = decode_e4m3_f32(ld_weight_u8(s0 + g));
        acc0                    = fmaf(dot16_nvfp4_bf16(wc0, x_lo, x_hi), sc0, acc0);

        if (has_row1) {
            const uint2 wc1 = ld_weight_u64(c1 + g * 8);
            const float sc1 = decode_e4m3_f32(ld_weight_u8(s1 + g));
            acc1            = fmaf(dot16_nvfp4_bf16(wc1, x_lo, x_hi), sc1, acc1);
        }
    }

    acc0 = warp_reduce_sum(acc0);
    if (has_row1) acc1 = warp_reduce_sum(acc1);

    if (lane == 0) {
        float v0 = acc0 * weight_scale_2;
        if constexpr (HasBias) v0 += __bfloat162float(bias[row0]);
        if constexpr (Accumulate) v0 += __bfloat162float(out[row0]);
        out[row0] = __float2bfloat16_rn(v0);

        if (has_row1) {
            float v1 = acc1 * weight_scale_2;
            if constexpr (HasBias) v1 += __bfloat162float(bias[row1]);
            if constexpr (Accumulate) v1 += __bfloat162float(out[row1]);
            out[row1] = __float2bfloat16_rn(v1);
        }
    }
}

// =============================================================================
// 2. W4A16 Weight-Once Small-T Kernel (2 <= T <= 32, e.g. DFlash-2 T=16 verify)
//    Reads each weight row ONCE across TileT tokens (TileT in {2, 4, 8, 16}).
//    8 warps/CTA, 1 row/warp = 8 rows/CTA.
// =============================================================================
template <int TileT, bool HasBias, bool Accumulate>
__global__ __launch_bounds__(256, 2) void nvfp4_w4a16_small_t_kernel(
    const __nv_bfloat16* __restrict__ x,
    const std::uint8_t* __restrict__ w_codes,
    const std::uint8_t* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out,
    float weight_scale_2,
    std::int32_t T,
    std::int32_t N,
    std::int32_t K) {
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int row   = static_cast<int>(blockIdx.x) * 8 + warp;
    const int tok0  = static_cast<int>(blockIdx.y) * TileT;
    if (row >= N) return;
    const int live_t = min(TileT, T - tok0);

    const std::int64_t code_stride  = K >> 1;
    const std::int64_t scale_stride = K >> 4;
    const int n_groups              = K >> 4;

    const std::uint8_t* cp = w_codes + static_cast<std::int64_t>(row) * code_stride;
    const std::uint8_t* sp = w_scales + static_cast<std::int64_t>(row) * scale_stride;

    float acc[TileT];
#pragma unroll
    for (int t = 0; t < TileT; ++t) acc[t] = 0.0f;

    for (int g = lane; g < n_groups; g += 32) {
        const uint2 wc   = ld_weight_u64(cp + g * 8);
        const float sc   = decode_e4m3_f32(ld_weight_u8(sp + g));
        const std::uint32_t ww[2] = {wc.x, wc.y};

        // Decode 16 weights ONCE into scaled FP32 registers and reuse across all TileT tokens.
        float2 wf[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const std::uint8_t wb = static_cast<std::uint8_t>((ww[i >> 2] >> (8 * (i & 3))) & 0xFFu);
            const float2 raw      = decode_nvfp4_e2m1x2_f32(wb);
            wf[i].x               = raw.x * sc;
            wf[i].y               = raw.y * sc;
        }

#pragma unroll
        for (int t = 0; t < TileT; ++t) {
            if (t < live_t) {
                const __nv_bfloat16* xp = x + static_cast<std::int64_t>(tok0 + t) * K + g * 16;
                const uint4 x_lo        = load_vec<uint4>(xp);
                const uint4 x_hi        = load_vec<uint4>(xp + 8);
                const std::uint32_t xb[8] = {
                    x_lo.x, x_lo.y, x_lo.z, x_lo.w, x_hi.x, x_hi.y, x_hi.z, x_hi.w,
                };
                float s = acc[t];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float2 xf = bf16x2_to_float2(xb[i]);
                    s               = fmaf(wf[i].x, xf.x, s);
                    s               = fmaf(wf[i].y, xf.y, s);
                }
                acc[t] = s;
            }
        }
    }

    const float bval = HasBias ? __bfloat162float(bias[row]) : 0.0f;
#pragma unroll
    for (int t = 0; t < TileT; ++t) {
        if (t < live_t) {
            const float sum = warp_reduce_sum(acc[t]);
            if (lane == 0) {
                float v = sum * weight_scale_2 + bval;
                __nv_bfloat16* dst = out + static_cast<std::int64_t>(tok0 + t) * N + row;
                if constexpr (Accumulate) v += __bfloat162float(*dst);
                *dst = __float2bfloat16_rn(v);
            }
        }
    }
}

// =============================================================================
// 2B. Full-Cache-Line Coalesced Blackwell BF16 Tensor Core W4A16 Small-M (2 <= T <= 32 & lm_head!)
//     BM=16, BN=32, BK=256, WarpsM=1, WarpsN=4 (128 threads/CTA), 2-stage cp.async!
//     BK=256 => 128B/row codes (8 contiguous threads x 16B = FULL 128B cache line!) +
//     16B/row scales (1 uint4/row = 0 sector waste!) + exact BF16 cp.async for A (zero FP16 underflow!).
//     E2M1 (1 mantissa bit) * E4M3 (3 mantissa bits) fits EXACTLY in BF16 (7 mantissa bits)!
// =============================================================================
template <bool IsLmHead, bool HasBias, bool Accumulate>
__global__ __launch_bounds__(128, 3) void nvfp4_w4a16_f16_mma_bk256_kernel(
    const __nv_bfloat16* __restrict__ x,
    const std::uint8_t* __restrict__ w_codes,
    const std::uint8_t* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ bias,
    void* __restrict__ out_ptr,
    float scale_combined,
    float softcap,
    std::int32_t T,
    std::int32_t N,
    std::int32_t K) {
    constexpr int BM       = 16;
    constexpr int BN       = 32;
    constexpr int BK       = 256;
    constexpr int kStages  = 2;
    constexpr int kAStride = BK + 8;  // 264 BF16 (bank-conflict-free)
    constexpr int kCodeRow = BK / 2;  // 128 B = 1 FULL cache line per row!
    constexpr int kSclRow  = BK / 16; // 16 B  = 1 uint4 per row!

    __shared__ __align__(16) __nv_bfloat16 s_a[kStages][BM * kAStride];
    __shared__ __align__(16) std::uint8_t s_bc[kStages][BN * kCodeRow];
    __shared__ __align__(16) std::uint8_t s_bs[kStages][BN * kSclRow];

    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;  // 0..3 (8 rows/warp)
    const int lane      = tid & 31;
    const int group_id  = lane >> 2;  // 0..7 (m16n8k16 B row)
    const int t_in_g    = lane & 3;   // 0..3 (byte offset in 8B group)
    const int row_begin = static_cast<int>(blockIdx.x) * BN;
    const int tok_begin = static_cast<int>(blockIdx.y) * BM;
    const int k_tiles   = K / BK;

    const std::int64_t code_stride  = K >> 1;
    const std::int64_t scale_stride = K >> 4;
    const unsigned long long w_pol  = l2_weight_policy(gridDim.y == 1);

    auto stage_tile = [&](int stage, int kt) {
        const int k0 = kt * BK;
        // 1. B_codes: 32 rows * 8 segments of 16B = 256 tasks -> 2 cp.async/thread (100% 128B coalesced!)
#pragma unroll
        for (int rep = 0; rep < 2; ++rep) {
            const int task  = tid + rep * 128;
            const int r     = task >> 3;  // 0..31
            const int seg   = task & 7;   // 0..7 (8*16 = 128B contiguous!)
            const int row   = row_begin + r;
            auto* dst       = s_bc[stage] + r * kCodeRow + seg * 16;
            const auto* src = w_codes + static_cast<std::int64_t>(row) * code_stride +
                              kt * kCodeRow + seg * 16;
            if (row < N) {
                cp_async_cg_policy(dst, src, w_pol);
            } else {
                cp_async_zfill<16>(dst, src, 0);
            }
        }
        // 2. B_scales: 32 rows * 16B -> 32 threads each copy 16B contiguous!
        if (tid < BN) {
            const int row   = row_begin + tid;
            auto* dst       = s_bs[stage] + tid * kSclRow;
            const auto* src = w_scales + static_cast<std::int64_t>(row) * scale_stride + kt * kSclRow;
            if (row < N) {
                cp_async_cg_policy(dst, src, w_pol);
            } else {
                cp_async_zfill<16>(dst, src, 0);
            }
        }
        // 3. A[16, 256] BF16 direct cp.async (ZERO conversion, exact BF16 dynamic range!):
#pragma unroll
        for (int rep = 0; rep < 4; ++rep) {
            const int idx   = tid + rep * 128;
            const int r     = idx >> 5;         // 0..15
            const int c8    = (idx & 31) << 3;  // 0, 8, ..., 248
            const int tok   = tok_begin + r;
            auto* dst       = s_a[stage] + r * kAStride + c8;
            const auto* src = x + static_cast<std::int64_t>(tok) * K + k0 + c8;
            cp_async_zfill<16>(dst, src, (tok < T) ? 16 : 0);
        }
        cp_commit();
    };

    if (k_tiles > 0) stage_tile(0, 0);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int a_mat = lane >> 3;
    const int a_r   = (lane & 7) + ((a_mat & 1) << 3);
    const int a_c   = (a_mat >> 1) * 8;
    const int my_sr = warp * 8 + group_id;

    for (int kt = 0; kt < k_tiles; ++kt) {
        const int stage = kt & 1;
        if (kt + 1 < k_tiles) {
            stage_tile(stage ^ 1, kt + 1);
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();

        const std::uint8_t* bc_row = s_bc[stage] + my_sr * kCodeRow;
        const std::uint8_t* bs_row = s_bs[stage] + my_sr * kSclRow;

#pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            unsigned af0, af1, af2, af3;
            ldmatrix_x4(af0, af1, af2, af3, smem_addr(s_a[stage] + a_r * kAStride + ks * 16 + a_c));

            const __half2 h_sc       = __half2half2(decode_e4m3_f16(bs_row[ks]));
            const std::uint8_t b_lo  = bc_row[ks * 8 + t_in_g];
            const std::uint8_t b_hi  = bc_row[ks * 8 + 4 + t_in_g];
            const float2 f0          = __half22float2(__hmul2(decode_nvfp4_e2m1x2_f16(b_lo), h_sc));
            const float2 f1          = __half22float2(__hmul2(decode_nvfp4_e2m1x2_f16(b_hi), h_sc));
            const __nv_bfloat162 bb0 = __floats2bfloat162_rn(f0.x, f0.y);
            const __nv_bfloat162 bb1 = __floats2bfloat162_rn(f1.x, f1.y);
            const unsigned bf0       = *reinterpret_cast<const unsigned*>(&bb0);
            const unsigned bf1       = *reinterpret_cast<const unsigned*>(&bb1);

            mma_bf16(acc[0], acc[1], acc[2], acc[3], af0, af1, af2, af3, bf0, bf1);
        }
        __syncthreads();
    }

    const int cr = lane >> 2;
    const int cc = 2 * (lane & 3);
    const int t0 = tok_begin + cr;
    const int t1 = t0 + 8;
    const int n0 = row_begin + warp * 8 + cc;
    const int n1 = n0 + 1;

    if constexpr (IsLmHead) {
        auto* out         = static_cast<float*>(out_ptr);
        const float inv_c = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
        auto finish = [&](float x) {
            float v = x * scale_combined;
            if (softcap > 0.0f) v = softcap * tanhf(v * inv_c);
            return v;
        };
        if (t0 < T) {
            if (n0 < N) out[static_cast<std::int64_t>(t0) * N + n0] = finish(acc[0]);
            if (n1 < N) out[static_cast<std::int64_t>(t0) * N + n1] = finish(acc[1]);
        }
        if (t1 < T) {
            if (n0 < N) out[static_cast<std::int64_t>(t1) * N + n0] = finish(acc[2]);
            if (n1 < N) out[static_cast<std::int64_t>(t1) * N + n1] = finish(acc[3]);
        }
    } else {
        auto* out      = static_cast<__nv_bfloat16*>(out_ptr);
        const float b0 = (HasBias && n0 < N) ? __bfloat162float(bias[n0]) : 0.0f;
        const float b1 = (HasBias && n1 < N) ? __bfloat162float(bias[n1]) : 0.0f;
        auto store = [&](int t, int n, float a, float b) {
            float v          = a * scale_combined + b;
            __nv_bfloat16* p = out + static_cast<std::int64_t>(t) * N + n;
            if constexpr (Accumulate) v += __bfloat162float(*p);
            *p = __float2bfloat16_rn(v);
        };
        if (t0 < T) {
            if (n0 < N) store(t0, n0, acc[0], b0);
            if (n1 < N) store(t0, n1, acc[1], b1);
        }
        if (t1 < T) {
            if (n0 < N) store(t1, n0, acc[2], b0);
            if (n1 < N) store(t1, n1, acc[3], b1);
        }
    }
}

// Fallback BK=64 variant when K % 256 != 0 (still K % 64 == 0).
template <bool IsLmHead, bool HasBias, bool Accumulate>
__global__ __launch_bounds__(128, 6) void nvfp4_w4a16_bf16_mma_small_m_kernel(
    const __nv_bfloat16* __restrict__ x,
    const std::uint8_t* __restrict__ w_codes,
    const std::uint8_t* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ bias,
    void* __restrict__ out_ptr,
    float scale_combined,
    float softcap,
    std::int32_t T,
    std::int32_t N,
    std::int32_t K) {
    constexpr int BM      = 16;
    constexpr int BN      = 32;
    constexpr int BK      = 64;
    constexpr int kStride = BK + 8;  // 72 FP16 (+16B pad avoids bank conflicts)

    __shared__ __align__(16) __half a_smem[2][BM * kStride];

    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;  // 0..3 (each warp owns 8 output rows)
    const int lane      = tid & 31;
    const int group_id  = lane >> 2;  // 0..7 (exact m16n8k16 B row!)
    const int t_in_g    = lane & 3;   // 0..3 (exact group 0..3 of BK=64 AND byte offset!)
    const int row_begin = static_cast<int>(blockIdx.x) * BN;
    const int tok_begin = static_cast<int>(blockIdx.y) * BM;
    const int k_tiles   = K / BK;

    const std::int64_t code_stride  = K >> 1;
    const std::int64_t scale_stride = K >> 4;

    const int my_row   = row_begin + warp * 8 + group_id;
    const bool row_ok  = (my_row < N);
    const std::uint8_t* my_cp = w_codes + static_cast<std::int64_t>(my_row) * code_stride;
    const std::uint8_t* my_sp = w_scales + static_cast<std::int64_t>(my_row) * scale_stride;

    // 128 threads load A[16, 64] BF16 -> FP16 into a_smem[stage]: EXACTLY 1 uint4/thread!
    const int a_load_r   = tid >> 3;
    const int a_load_c8  = (tid & 7) << 3;
    const int a_load_tok = tok_begin + a_load_r;
    const bool a_tok_ok  = (a_load_tok < T);

    auto load_a = [&](int stage, int kt) {
        __half* dst = a_smem[stage] + a_load_r * kStride + a_load_c8;
        if (a_tok_ok) {
            const uint4 xv = load_vec<uint4>(
                x + static_cast<std::int64_t>(a_load_tok) * K + kt * BK + a_load_c8);
            store_vec<uint4>(dst, bf16x8_to_f16x8(xv));
        } else {
            store_vec<uint4>(dst, make_uint4(0u, 0u, 0u, 0u));
        }
    };

    auto load_w = [&](int kt, uint2& wc, std::uint32_t& sc4) {
        if (row_ok) {
            const int g0 = kt * 4;
            wc  = ld_weight_u64(my_cp + (g0 + t_in_g) * 8);
            sc4 = ld_weight_u32(my_sp + g0);
        } else {
            wc  = make_uint2(0u, 0u);
            sc4 = 0u;
        }
    };

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint2 wc_cur = make_uint2(0u, 0u), wc_nxt = make_uint2(0u, 0u);
    std::uint32_t sc4_cur = 0u, sc4_nxt = 0u;

    if (k_tiles > 0) {
        load_a(0, 0);
        load_w(0, wc_cur, sc4_cur);
        __syncthreads();
    }

    const int a_mat   = lane >> 3;
    const int a_r     = (lane & 7) + ((a_mat & 1) << 3);
    const int a_c     = (a_mat >> 1) * 8;
    const int base_l  = lane & ~3;
    const int sh_bits = 8 * t_in_g;

    for (int kt = 0; kt < k_tiles; ++kt) {
        const int stage = kt & 1;
        if (kt + 1 < k_tiles) {
            load_a(stage ^ 1, kt + 1);
            load_w(kt + 1, wc_nxt, sc4_nxt);
        }

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            unsigned af0, af1, af2, af3;
            ldmatrix_x4(af0, af1, af2, af3, smem_addr(a_smem[stage] + a_r * kStride + ks * 16 + a_c));

            const std::uint32_t w_lo = __shfl_sync(0xFFFFFFFFu, wc_cur.x, base_l | ks);
            const std::uint32_t w_hi = __shfl_sync(0xFFFFFFFFu, wc_cur.y, base_l | ks);
            const std::uint8_t sc_u8 = static_cast<std::uint8_t>((sc4_cur >> (8 * ks)) & 0xFFu);
            const __half2 h_sc       = __half2half2(decode_e4m3_f16(sc_u8));
            const std::uint8_t b_lo  = static_cast<std::uint8_t>((w_lo >> sh_bits) & 0xFFu);
            const std::uint8_t b_hi  = static_cast<std::uint8_t>((w_hi >> sh_bits) & 0xFFu);
            const __half2 hb0        = __hmul2(decode_nvfp4_e2m1x2_f16(b_lo), h_sc);
            const __half2 hb1        = __hmul2(decode_nvfp4_e2m1x2_f16(b_hi), h_sc);
            const unsigned bf0       = *reinterpret_cast<const unsigned*>(&hb0);
            const unsigned bf1       = *reinterpret_cast<const unsigned*>(&hb1);

            mma_f16(acc[0], acc[1], acc[2], acc[3], af0, af1, af2, af3, bf0, bf1);
        }

        if (kt + 1 < k_tiles) {
            wc_cur  = wc_nxt;
            sc4_cur = sc4_nxt;
            __syncthreads();
        }
    }

    const int cr = lane >> 2;
    const int cc = 2 * (lane & 3);
    const int t0 = tok_begin + cr;
    const int t1 = t0 + 8;
    const int n0 = row_begin + warp * 8 + cc;
    const int n1 = n0 + 1;

    if constexpr (IsLmHead) {
        auto* out         = static_cast<float*>(out_ptr);
        const float inv_c = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
        auto finish = [&](float x) {
            float v = x * scale_combined;
            if (softcap > 0.0f) v = softcap * tanhf(v * inv_c);
            return v;
        };
        if (t0 < T) {
            if (n0 < N) out[static_cast<std::int64_t>(t0) * N + n0] = finish(acc[0]);
            if (n1 < N) out[static_cast<std::int64_t>(t0) * N + n1] = finish(acc[1]);
        }
        if (t1 < T) {
            if (n0 < N) out[static_cast<std::int64_t>(t1) * N + n0] = finish(acc[2]);
            if (n1 < N) out[static_cast<std::int64_t>(t1) * N + n1] = finish(acc[3]);
        }
    } else {
        auto* out      = static_cast<__nv_bfloat16*>(out_ptr);
        const float b0 = (HasBias && n0 < N) ? __bfloat162float(bias[n0]) : 0.0f;
        const float b1 = (HasBias && n1 < N) ? __bfloat162float(bias[n1]) : 0.0f;
        auto store = [&](int t, int n, float a, float b) {
            float v          = a * scale_combined + b;
            __nv_bfloat16* p = out + static_cast<std::int64_t>(t) * N + n;
            if constexpr (Accumulate) v += __bfloat162float(*p);
            *p = __float2bfloat16_rn(v);
        };
        if (t0 < T) {
            if (n0 < N) store(t0, n0, acc[0], b0);
            if (n1 < N) store(t0, n1, acc[1], b1);
        }
        if (t1 < T) {
            if (n0 < N) store(t1, n0, acc[2], b0);
            if (n1 < N) store(t1, n1, acc[3], b1);
        }
    }
}

// =============================================================================
// 3. W4A16 Tiled BF16 Tensor Core GEMM (T > 32, prefill for attention / ViT fc1)
//    BM=64, BN=128, BK=64, WarpsM=2, WarpsN=4 (256 threads/CTA), GroupM=8 L2 swizzle.
// =============================================================================
template <bool HasBias, bool Accumulate>
__global__ __launch_bounds__(256, 2) void nvfp4_w4a16_bf16_mma_kernel(
    const __nv_bfloat16* __restrict__ x,
    const std::uint8_t* __restrict__ w_codes,
    const std::uint8_t* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out,
    float weight_scale_2,
    std::int32_t T,
    std::int32_t N,
    std::int32_t K) {
    constexpr int BM      = 64;
    constexpr int BN      = 128;
    constexpr int BK      = 64;
    constexpr int kStride = BK + 8;

    __shared__ __align__(16) __nv_bfloat16 a_smem[BM * kStride];
    __shared__ __align__(16) __nv_bfloat16 b_smem[BN * kStride];

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int warp_m = warp >> 2;  // 0..1 (32 rows/warp -> 2 mma_m)
    const int warp_n = warp & 3;   // 0..3 (32 cols/warp -> 4 mma_n)

    // GroupM=8 L2 CTA swizzle so B weights stay L2-resident across 512 tokens!
    constexpr int kGroupM  = 8;
    const int n_blocks     = static_cast<int>(gridDim.x);
    const int m_blocks     = static_cast<int>(gridDim.y);
    const int linear_id    = static_cast<int>(blockIdx.y) * n_blocks + static_cast<int>(blockIdx.x);
    const int bpg          = kGroupM * n_blocks;
    const int group_id     = linear_id / bpg;
    const int first_m      = group_id * kGroupM;
    const int group_m      = min(kGroupM, m_blocks - first_m);
    const int in_group     = linear_id - group_id * bpg;
    const int tile_m       = first_m + (in_group % group_m);
    const int tile_n       = in_group / group_m;

    const int row_begin = tile_n * BN;
    const int tok_begin = tile_m * BM;
    const int k_tiles   = K / BK;

    const std::int64_t code_stride  = K >> 1;
    const std::int64_t scale_stride = K >> 4;

    auto load_tile = [&](int kt) {
        const int k0 = kt * BK;
        // 256 threads load A[64, 64] BF16: 512 uint4 -> 2 uint4/thread.
#pragma unroll
        for (int rep = 0; rep < 2; ++rep) {
            const int idx = tid + rep * 256;
            const int r   = idx >> 3;
            const int c8  = (idx & 7) << 3;
            const int tok = tok_begin + r;
            __nv_bfloat16* dst = a_smem + r * kStride + c8;
            if (tok < T) {
                store_vec<uint4>(dst, load_vec<uint4>(x + static_cast<std::int64_t>(tok) * K + k0 + c8));
            } else {
                store_vec<uint4>(dst, make_uint4(0u, 0u, 0u, 0u));
            }
        }
        // 256 threads dequantize B[128, 64] NVFP4 -> BF16: 512 groups -> 2 groups/thread.
#pragma unroll
        for (int rep = 0; rep < 2; ++rep) {
            const int idx = tid + rep * 256;
            const int r   = idx >> 2;
            const int g4  = idx & 3;
            const int row = row_begin + r;
            __nv_bfloat16* dst = b_smem + r * kStride + g4 * 16;
            if (row < N) {
                const int g           = (k0 >> 4) + g4;
                const uint2 wc        = ld_weight_u64(w_codes + static_cast<std::int64_t>(row) * code_stride + g * 8);
                const std::uint8_t sc = ld_weight_u8(w_scales + static_cast<std::int64_t>(row) * scale_stride + g);
                uint4 o_lo, o_hi;
                decode_nvfp4_group16_to_bf16(wc, sc, o_lo, o_hi);
                store_vec<uint4>(dst, o_lo);
                store_vec<uint4>(dst + 8, o_hi);
            } else {
                store_vec<uint4>(dst, make_uint4(0u, 0u, 0u, 0u));
                store_vec<uint4>(dst + 8, make_uint4(0u, 0u, 0u, 0u));
            }
        }
    };

    float acc[2][4][4] = {};

    const int a_mat = lane >> 3;
    const int a_r   = (lane & 7) + ((a_mat & 1) << 3);
    const int a_c   = (a_mat >> 1) * 8;
    const int b_r   = lane & 7;
    const int b_c   = ((lane >> 3) & 1) * 8;

    for (int kt = 0; kt < k_tiles; ++kt) {
        load_tile(kt);
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            unsigned af[2][4];
            unsigned bf[4][2];
#pragma unroll
            for (int mm = 0; mm < 2; ++mm) {
                const int r = warp_m * 32 + mm * 16 + a_r;
                ldmatrix_x4(af[mm][0], af[mm][1], af[mm][2], af[mm][3],
                            smem_addr(a_smem + r * kStride + ks + a_c));
            }
#pragma unroll
            for (int mn = 0; mn < 4; ++mn) {
                const int r = warp_n * 32 + mn * 8 + b_r;
                ldmatrix_x2(bf[mn][0], bf[mn][1],
                            smem_addr(b_smem + r * kStride + ks + b_c));
            }
#pragma unroll
            for (int mm = 0; mm < 2; ++mm) {
#pragma unroll
                for (int mn = 0; mn < 4; ++mn) {
                    mma_bf16(acc[mm][mn][0], acc[mm][mn][1], acc[mm][mn][2], acc[mm][mn][3],
                             af[mm][0], af[mm][1], af[mm][2], af[mm][3],
                             bf[mn][0], bf[mn][1]);
                }
            }
        }
        __syncthreads();
    }

    const int cr = lane >> 2;
    const int cc = 2 * (lane & 3);
#pragma unroll
    for (int mm = 0; mm < 2; ++mm) {
        const int t0 = tok_begin + warp_m * 32 + mm * 16 + cr;
        const int t1 = t0 + 8;
#pragma unroll
        for (int mn = 0; mn < 4; ++mn) {
            const int n0 = row_begin + warp_n * 32 + mn * 8 + cc;
            const int n1 = n0 + 1;
            const float b0 = (HasBias && n0 < N) ? __bfloat162float(bias[n0]) : 0.0f;
            const float b1 = (HasBias && n1 < N) ? __bfloat162float(bias[n1]) : 0.0f;
            if (t0 < T) {
                if (n0 < N) {
                    float v = acc[mm][mn][0] * weight_scale_2 + b0;
                    __nv_bfloat16* p = out + static_cast<std::int64_t>(t0) * N + n0;
                    if constexpr (Accumulate) v += __bfloat162float(*p);
                    *p = __float2bfloat16_rn(v);
                }
                if (n1 < N) {
                    float v = acc[mm][mn][1] * weight_scale_2 + b1;
                    __nv_bfloat16* p = out + static_cast<std::int64_t>(t0) * N + n1;
                    if constexpr (Accumulate) v += __bfloat162float(*p);
                    *p = __float2bfloat16_rn(v);
                }
            }
            if (t1 < T) {
                if (n0 < N) {
                    float v = acc[mm][mn][2] * weight_scale_2 + b0;
                    __nv_bfloat16* p = out + static_cast<std::int64_t>(t1) * N + n0;
                    if constexpr (Accumulate) v += __bfloat162float(*p);
                    *p = __float2bfloat16_rn(v);
                }
                if (n1 < N) {
                    float v = acc[mm][mn][3] * weight_scale_2 + b1;
                    __nv_bfloat16* p = out + static_cast<std::int64_t>(t1) * N + n1;
                    if constexpr (Accumulate) v += __bfloat162float(*p);
                    *p = __float2bfloat16_rn(v);
                }
            }
        }
    }
}

// =============================================================================
// 4. Native Blackwell sm_120a W4A4 NVFP4 Tensor Core GEMM (m16n8k64 mxf4nvf4)
//    BM=64, BN=128, BK=128, WarpsM=2, WarpsN=4 (256 threads/CTA), 2-stage cp.async.
//    27 KiB SMEM -> 3 CTAs/SM; exact dynamic per-token OR static act_scale_2.
// =============================================================================
__device__ __forceinline__ int nvfp4_swz64(int row, int logical_byte) {
    // 64 bytes/row = 4 segments of 16 bytes; XOR segment with row & 3.
    const int seg = (logical_byte >> 4) ^ (row & 3);
    return (seg << 4) | (logical_byte & 15);
}

__global__ __launch_bounds__(256, 2) void nvfp4_w4a4_mma_kernel(
    const std::uint8_t* __restrict__ a_codes,
    const std::uint8_t* __restrict__ a_scales,
    const float* __restrict__ act_scale_2,
    float static_act_scale_2,
    const std::uint8_t* __restrict__ b_codes,
    const std::uint8_t* __restrict__ b_scales,
    float weight_scale_2,
    __nv_bfloat16* __restrict__ out,
    std::int32_t T,
    std::int32_t N,
    std::int32_t K) {
    constexpr int BM       = 64;
    constexpr int BN       = 128;
    constexpr int BK       = 128;
    constexpr int kStages  = 2;
    constexpr int kCodeRow = BK / 2;   // 64 B
    constexpr int kK64     = BK / 64;  // 2

    __shared__ __align__(16) std::uint8_t s_a_codes[kStages][BM * kCodeRow];
    __shared__ __align__(16) std::uint8_t s_b_codes[kStages][BN * kCodeRow];
    __shared__ __align__(16) std::uint32_t s_a_scale4[kStages][BM * kK64];
    __shared__ __align__(16) std::uint32_t s_b_scale4[kStages][BN * kK64];

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int warp_m = warp >> 2;  // 0..1 (32 rows/warp -> 2 mma_m)
    const int warp_n = warp & 3;   // 0..3 (32 cols/warp -> 4 mma_n)

    // GroupM=8 L2 CTA swizzle so B weights stay L2-resident across 512 tokens during prefill!
    constexpr int kGroupM  = 8;
    const int n_blocks     = static_cast<int>(gridDim.x);
    const int m_blocks     = static_cast<int>(gridDim.y);
    const int linear_id    = static_cast<int>(blockIdx.y) * n_blocks + static_cast<int>(blockIdx.x);
    const int bpg          = kGroupM * n_blocks;
    const int group_id     = linear_id / bpg;
    const int first_m      = group_id * kGroupM;
    const int group_m      = min(kGroupM, m_blocks - first_m);
    const int in_group     = linear_id - group_id * bpg;
    const int tile_m       = first_m + (in_group % group_m);
    const int tile_n       = in_group / group_m;

    const int row_begin = tile_n * BN;
    const int tok_begin = tile_m * BM;
    const int k_tiles   = K / BK;

    const std::int64_t code_stride   = K >> 1;
    const std::int64_t scale4_stride = K >> 6;  // number of uint32_t (4x E4M3) per row
    const auto* a_s4_g               = reinterpret_cast<const std::uint32_t*>(a_scales);
    const auto* b_s4_g               = reinterpret_cast<const std::uint32_t*>(b_scales);
    const unsigned long long w_pol   = l2_weight_policy(gridDim.y == 1);

    auto stage_tile = [&](int stage, int kt) {
        // Stage A codes: 64 * 4 = 256 tasks = 1 task/thread.
        {
            const int r   = tid >> 2;
            const int seg = tid & 3;
            const int tok = tok_begin + r;
            const int pb  = nvfp4_swz64(r, seg * 16);
            auto* dst     = s_a_codes[stage] + r * kCodeRow + pb;
            const auto* src = a_codes + static_cast<std::int64_t>(tok) * code_stride +
                              kt * kCodeRow + seg * 16;
            cp_async_zfill<16>(dst, src, (tok < T) ? 16 : 0);
        }
        // Stage A scales: 64 * 2 = 128 uint32_t loads.
        if (tid < BM * kK64) {
            const int r   = tid >> 1;
            const int k64 = tid & 1;
            const int tok = tok_begin + r;
            s_a_scale4[stage][tid] = (tok < T)
                ? a_s4_g[static_cast<std::int64_t>(tok) * scale4_stride + kt * kK64 + k64]
                : 0u;
        }
        // Stage B codes: 128 * 4 = 512 tasks = 2 tasks/thread.
#pragma unroll
        for (int rep = 0; rep < 2; ++rep) {
            const int task = tid + rep * 256;
            const int r    = task >> 2;
            const int seg  = task & 3;
            const int row  = row_begin + r;
            const int pb   = nvfp4_swz64(r, seg * 16);
            auto* dst      = s_b_codes[stage] + r * kCodeRow + pb;
            const auto* src = b_codes + static_cast<std::int64_t>(row) * code_stride +
                              kt * kCodeRow + seg * 16;
            if (row < N) {
                cp_async_cg_policy(dst, src, w_pol);
            } else {
                cp_async_zfill<16>(dst, src, 0);
            }
        }
        // Stage B scales: 128 * 2 = 256 uint32_t loads = 1/thread.
        {
            const int r   = tid >> 1;
            const int k64 = tid & 1;
            const int row = row_begin + r;
            s_b_scale4[stage][tid] = (row < N)
                ? b_s4_g[static_cast<std::int64_t>(row) * scale4_stride + kt * kK64 + k64]
                : 0u;
        }
        cp_commit();
    };

    if (k_tiles > 0) stage_tile(0, 0);
    if (k_tiles > 1) stage_tile(1, 1);

    float acc[2][4][4] = {};

    // Exact Blackwell sm_120a m16n8k64 mxf4nvf4 lane mapping (verified against cinference).
    const int a_mat = lane >> 3;
    const int a_r   = (lane & 7) + ((a_mat & 1) << 3);
    const int a_cb  = (a_mat >> 1) * 16;
    const int b_r   = lane & 7;
    const int b_cb  = ((lane >> 3) & 1) * 16;
    const int sfa_r = ((lane & 1) << 3) | (lane >> 2);
    const int sfb_r = lane >> 2;

    for (int kt = 0; kt < k_tiles; ++kt) {
        const int stage = kt & 1;
        if (kt + 1 < k_tiles) {
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();

#pragma unroll
        for (int lk = 0; lk < kK64; ++lk) {
            unsigned af[2][4];
            unsigned bf[4][2];
            unsigned sfa[2];
            unsigned sfb[4];

#pragma unroll
            for (int mm = 0; mm < 2; ++mm) {
                const int r  = warp_m * 32 + mm * 16 + a_r;
                const int pb = nvfp4_swz64(r, lk * 32 + a_cb);
                ldmatrix_x4(af[mm][0], af[mm][1], af[mm][2], af[mm][3],
                            smem_addr(s_a_codes[stage] + r * kCodeRow + pb));
                const int sr = warp_m * 32 + mm * 16 + sfa_r;
                sfa[mm]      = s_a_scale4[stage][sr * kK64 + lk];
            }
#pragma unroll
            for (int mn = 0; mn < 4; ++mn) {
                const int r  = warp_n * 32 + mn * 8 + b_r;
                const int pb = nvfp4_swz64(r, lk * 32 + b_cb);
                ldmatrix_x2(bf[mn][0], bf[mn][1],
                            smem_addr(s_b_codes[stage] + r * kCodeRow + pb));
                const int sr = warp_n * 32 + mn * 8 + sfb_r;
                sfb[mn]      = s_b_scale4[stage][sr * kK64 + lk];
            }
#pragma unroll
            for (int mm = 0; mm < 2; ++mm) {
#pragma unroll
                for (int mn = 0; mn < 4; ++mn) {
                    mma_nvfp4_e4m3(acc[mm][mn][0], acc[mm][mn][1], acc[mm][mn][2], acc[mm][mn][3],
                                   af[mm][0], af[mm][1], af[mm][2], af[mm][3],
                                   bf[mn][0], bf[mn][1], sfa[mm], sfb[mn]);
                }
            }
        }
        __syncthreads();
        if (kt + kStages < k_tiles) {
            stage_tile(stage, kt + kStages);
        }
    }

    const int cr = lane >> 2;
    const int cc = 2 * (lane & 3);
#pragma unroll
    for (int mm = 0; mm < 2; ++mm) {
        const int t0   = tok_begin + warp_m * 32 + mm * 16 + cr;
        const int t1   = t0 + 8;
        const float a0 = (t0 < T) ? ((act_scale_2 ? act_scale_2[t0] : static_act_scale_2) * weight_scale_2) : 0.0f;
        const float a1 = (t1 < T) ? ((act_scale_2 ? act_scale_2[t1] : static_act_scale_2) * weight_scale_2) : 0.0f;
#pragma unroll
        for (int mn = 0; mn < 4; ++mn) {
            const int n0 = row_begin + warp_n * 32 + mn * 8 + cc;
            const int n1 = n0 + 1;
            if (t0 < T) {
                if (n0 < N) out[static_cast<std::int64_t>(t0) * N + n0] = __float2bfloat16_rn(acc[mm][mn][0] * a0);
                if (n1 < N) out[static_cast<std::int64_t>(t0) * N + n1] = __float2bfloat16_rn(acc[mm][mn][1] * a0);
            }
            if (t1 < T) {
                if (n0 < N) out[static_cast<std::int64_t>(t1) * N + n0] = __float2bfloat16_rn(acc[mm][mn][2] * a1);
                if (n1 < N) out[static_cast<std::int64_t>(t1) * N + n1] = __float2bfloat16_rn(acc[mm][mn][3] * a1);
            }
        }
    }
}

__device__ __forceinline__ int nvfp4_swz128(int row, int logical_byte) {
    // 128 bytes/row = 8 segments of 16 bytes; XOR segment with row & 7 (zero bank conflicts!).
    const int seg = (logical_byte >> 4) ^ (row & 7);
    return (seg << 4) | (logical_byte & 15);
}

// =============================================================================
// 4B. Full-Cache-Line Coalesced Blackwell sm_120a W4A4 Small-M Tensor Core GEMM (2 <= T <= 16)
//     BM=16, BN=32, BK=256, WarpsM=1, WarpsN=4 (128 threads/CTA), 2-stage cp.async!
//     BK=256 => 128B/row FULL cache-line coalesced B_codes + 16B/row uint4 B_scales!
//     13.5 KiB SMEM -> 6 CTAs/SM, 208 CTAs even on N=6656 (100% SM saturation on 170 SMs!)
// =============================================================================
__global__ __launch_bounds__(128, 6) void nvfp4_w4a4_mma_t16_bk256_kernel(
    const std::uint8_t* __restrict__ a_codes,
    const std::uint8_t* __restrict__ a_scales,
    const float* __restrict__ act_scale_2,
    float static_act_scale_2,
    const std::uint8_t* __restrict__ b_codes,
    const std::uint8_t* __restrict__ b_scales,
    float weight_scale_2,
    __nv_bfloat16* __restrict__ out,
    std::int32_t T,
    std::int32_t N,
    std::int32_t K) {
    constexpr int BM       = 16;
    constexpr int BN       = 32;
    constexpr int BK       = 256;
    constexpr int kStages  = 2;
    constexpr int kCodeRow = BK / 2;   // 128 B = FULL cache line!
    constexpr int kK64     = BK / 64;  // 4 uint32s = 16 B per row!

    __shared__ __align__(16) std::uint8_t s_a_codes[kStages][BM * kCodeRow];
    __shared__ __align__(16) std::uint8_t s_b_codes[kStages][BN * kCodeRow];
    __shared__ __align__(16) std::uint32_t s_a_scale4[kStages][BM * kK64];
    __shared__ __align__(16) std::uint32_t s_b_scale4[kStages][BN * kK64];

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp_n = tid >> 5;  // 0..3 (each warp owns 1 mma_n = 8 cols!)
    const int lane   = tid & 31;

    const int row_begin = static_cast<int>(blockIdx.x) * BN;
    const int tok_begin = static_cast<int>(blockIdx.y) * BM;
    const int k_tiles   = K / BK;

    const std::int64_t code_stride   = K >> 1;
    const std::int64_t scale4_stride = K >> 6;
    const auto* a_s4_g               = reinterpret_cast<const std::uint32_t*>(a_scales);
    const auto* b_s4_g               = reinterpret_cast<const std::uint32_t*>(b_scales);
    const unsigned long long w_pol   = l2_weight_policy(gridDim.y == 1);

    auto stage_tile = [&](int stage, int kt) {
        // Stage A codes: 16 * 8 = 128 tasks -> EXACTLY 1 cp.async per thread!
        {
            const int r   = tid >> 3;
            const int seg = tid & 7;
            const int tok = tok_begin + r;
            const int pb  = nvfp4_swz128(r, seg * 16);
            auto* dst     = s_a_codes[stage] + r * kCodeRow + pb;
            const auto* src = a_codes + static_cast<std::int64_t>(tok) * code_stride +
                              kt * kCodeRow + seg * 16;
            cp_async_zfill<16>(dst, src, (tok < T) ? 16 : 0);
        }
        // Stage A scales: 16 rows * 16B -> 16 threads x 16B cp.async!
        if (tid < BM) {
            const int tok = tok_begin + tid;
            auto* dst     = s_a_scale4[stage] + tid * kK64;
            const auto* src = a_s4_g + static_cast<std::int64_t>(tok) * scale4_stride + kt * kK64;
            cp_async_zfill<16>(dst, src, (tok < T) ? 16 : 0);
        }
        // Stage B codes: 32 * 8 = 256 tasks -> 2 cp.async/thread (100% 128B full-line coalesced!)
#pragma unroll
        for (int rep = 0; rep < 2; ++rep) {
            const int task  = tid + rep * 128;
            const int r     = task >> 3;
            const int seg   = task & 7;
            const int row   = row_begin + r;
            const int pb    = nvfp4_swz128(r, seg * 16);
            auto* dst       = s_b_codes[stage] + r * kCodeRow + pb;
            const auto* src = b_codes + static_cast<std::int64_t>(row) * code_stride +
                              kt * kCodeRow + seg * 16;
            if (row < N) {
                cp_async_cg_policy(dst, src, w_pol);
            } else {
                cp_async_zfill<16>(dst, src, 0);
            }
        }
        // Stage B scales: 32 rows * 16B -> 32 threads x 16B cp.async!
        if (tid < BN) {
            const int row   = row_begin + tid;
            auto* dst       = s_b_scale4[stage] + tid * kK64;
            const auto* src = b_s4_g + static_cast<std::int64_t>(row) * scale4_stride + kt * kK64;
            if (row < N) {
                cp_async_cg_policy(dst, src, w_pol);
            } else {
                cp_async_zfill<16>(dst, src, 0);
            }
        }
        cp_commit();
    };

    if (k_tiles > 0) stage_tile(0, 0);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int a_mat = lane >> 3;
    const int a_r   = (lane & 7) + ((a_mat & 1) << 3);
    const int a_cb  = (a_mat >> 1) * 16;
    const int b_r   = lane & 7;
    const int b_cb  = ((lane >> 3) & 1) * 16;
    const int sfa_r = ((lane & 1) << 3) | (lane >> 2);
    const int sfb_r = lane >> 2;

    for (int kt = 0; kt < k_tiles; ++kt) {
        const int stage = kt & 1;
        if (kt + 1 < k_tiles) {
            stage_tile(stage ^ 1, kt + 1);
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();

#pragma unroll
        for (int lk = 0; lk < kK64; ++lk) {
            unsigned af0, af1, af2, af3;
            const int pb_a = nvfp4_swz128(a_r, lk * 32 + a_cb);
            ldmatrix_x4(af0, af1, af2, af3, smem_addr(s_a_codes[stage] + a_r * kCodeRow + pb_a));
            const unsigned sfa = s_a_scale4[stage][sfa_r * kK64 + lk];

            const int r  = warp_n * 8 + b_r;
            const int pb = nvfp4_swz128(r, lk * 32 + b_cb);
            unsigned bf0, bf1;
            ldmatrix_x2(bf0, bf1, smem_addr(s_b_codes[stage] + r * kCodeRow + pb));
            const unsigned sfb = s_b_scale4[stage][(warp_n * 8 + sfb_r) * kK64 + lk];
            mma_nvfp4_e4m3(acc[0], acc[1], acc[2], acc[3],
                           af0, af1, af2, af3, bf0, bf1, sfa, sfb);
        }
        __syncthreads();
    }

    const int cr   = lane >> 2;
    const int cc   = 2 * (lane & 3);
    const int t0   = tok_begin + cr;
    const int t1   = t0 + 8;
    const float a0 = (t0 < T) ? ((act_scale_2 ? act_scale_2[t0] : static_act_scale_2) * weight_scale_2) : 0.0f;
    const float a1 = (t1 < T) ? ((act_scale_2 ? act_scale_2[t1] : static_act_scale_2) * weight_scale_2) : 0.0f;
    const int n0   = row_begin + warp_n * 8 + cc;
    const int n1   = n0 + 1;
    if (t0 < T) {
        if (n0 < N) out[static_cast<std::int64_t>(t0) * N + n0] = __float2bfloat16_rn(acc[0] * a0);
        if (n1 < N) out[static_cast<std::int64_t>(t0) * N + n1] = __float2bfloat16_rn(acc[1] * a0);
    }
    if (t1 < T) {
        if (n0 < N) out[static_cast<std::int64_t>(t1) * N + n0] = __float2bfloat16_rn(acc[2] * a1);
        if (n1 < N) out[static_cast<std::int64_t>(t1) * N + n1] = __float2bfloat16_rn(acc[3] * a1);
    }
}

// Fallback BK=128 variant when K % 256 != 0 (still K % 128 == 0).
__global__ __launch_bounds__(128, 6) void nvfp4_w4a4_mma_t16_kernel(
    const std::uint8_t* __restrict__ a_codes,
    const std::uint8_t* __restrict__ a_scales,
    const float* __restrict__ act_scale_2,
    float static_act_scale_2,
    const std::uint8_t* __restrict__ b_codes,
    const std::uint8_t* __restrict__ b_scales,
    float weight_scale_2,
    __nv_bfloat16* __restrict__ out,
    std::int32_t T,
    std::int32_t N,
    std::int32_t K) {
    constexpr int BM       = 16;
    constexpr int BN       = 32;
    constexpr int BK       = 128;
    constexpr int kStages  = 3;
    constexpr int kCodeRow = BK / 2;   // 64 B
    constexpr int kK64     = BK / 64;  // 2

    __shared__ __align__(16) std::uint8_t s_a_codes[kStages][BM * kCodeRow];
    __shared__ __align__(16) std::uint8_t s_b_codes[kStages][BN * kCodeRow];
    __shared__ __align__(16) std::uint32_t s_a_scale4[kStages][BM * kK64];
    __shared__ __align__(16) std::uint32_t s_b_scale4[kStages][BN * kK64];

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp_n = tid >> 5;  // 0..3 (each warp owns 1 mma_n = 8 cols!)
    const int lane   = tid & 31;

    const int row_begin = static_cast<int>(blockIdx.x) * BN;
    const int tok_begin = static_cast<int>(blockIdx.y) * BM;
    const int k_tiles   = K / BK;

    const std::int64_t code_stride   = K >> 1;
    const std::int64_t scale4_stride = K >> 6;
    const auto* a_s4_g               = reinterpret_cast<const std::uint32_t*>(a_scales);
    const auto* b_s4_g               = reinterpret_cast<const std::uint32_t*>(b_scales);
    const unsigned long long w_pol   = l2_weight_policy(gridDim.y == 1);

    auto stage_tile = [&](int stage, int kt) {
        // Stage A codes: 16 * 4 = 64 tasks
        if (tid < BM * 4) {
            const int r   = tid >> 2;
            const int seg = tid & 3;
            const int tok = tok_begin + r;
            const int pb  = nvfp4_swz64(r, seg * 16);
            auto* dst     = s_a_codes[stage] + r * kCodeRow + pb;
            const auto* src = a_codes + static_cast<std::int64_t>(tok) * code_stride +
                              kt * kCodeRow + seg * 16;
            cp_async_zfill<16>(dst, src, (tok < T) ? 16 : 0);
        }
        // Stage A scales: 16 * 2 = 32 uint32s
        if (tid < BM * kK64) {
            const int r   = tid >> 1;
            const int k64 = tid & 1;
            const int tok = tok_begin + r;
            s_a_scale4[stage][tid] = (tok < T)
                ? a_s4_g[static_cast<std::int64_t>(tok) * scale4_stride + kt * kK64 + k64]
                : 0u;
        }
        // Stage B codes: 32 * 4 = 128 tasks -> EXACTLY 1 cp.async per thread!
        {
            const int r   = tid >> 2;
            const int seg = tid & 3;
            const int row = row_begin + r;
            const int pb  = nvfp4_swz64(r, seg * 16);
            auto* dst     = s_b_codes[stage] + r * kCodeRow + pb;
            const auto* src = b_codes + static_cast<std::int64_t>(row) * code_stride +
                              kt * kCodeRow + seg * 16;
            if (row < N) {
                cp_async_cg_policy(dst, src, w_pol);
            } else {
                cp_async_zfill<16>(dst, src, 0);
            }
        }
        // Stage B scales: 32 * 2 = 64 uint32s
        if (tid < BN * kK64) {
            const int r   = tid >> 1;
            const int k64 = tid & 1;
            const int row = row_begin + r;
            s_b_scale4[stage][tid] = (row < N)
                ? b_s4_g[static_cast<std::int64_t>(row) * scale4_stride + kt * kK64 + k64]
                : 0u;
        }
        cp_commit();
    };

    const int preload = min(kStages - 1, k_tiles);
    for (int s = 0; s < preload; ++s) stage_tile(s, s);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int a_mat = lane >> 3;
    const int a_r   = (lane & 7) + ((a_mat & 1) << 3);
    const int a_cb  = (a_mat >> 1) * 16;
    const int b_r   = lane & 7;
    const int b_cb  = ((lane >> 3) & 1) * 16;
    const int sfa_r = ((lane & 1) << 3) | (lane >> 2);
    const int sfb_r = lane >> 2;

    for (int kt = 0; kt < k_tiles; ++kt) {
        const int stage = kt % kStages;
        if (kt + preload < k_tiles) {
            stage_tile((kt + preload) % kStages, kt + preload);
        }
        if (kt + 2 < k_tiles) {
            cp_wait<2>();
        } else if (kt + 1 < k_tiles) {
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();

#pragma unroll
        for (int lk = 0; lk < kK64; ++lk) {
            unsigned af0, af1, af2, af3;
            const int pb_a = nvfp4_swz64(a_r, lk * 32 + a_cb);
            ldmatrix_x4(af0, af1, af2, af3, smem_addr(s_a_codes[stage] + a_r * kCodeRow + pb_a));
            const unsigned sfa = s_a_scale4[stage][sfa_r * kK64 + lk];

            const int r  = warp_n * 8 + b_r;
            const int pb = nvfp4_swz64(r, lk * 32 + b_cb);
            unsigned bf0, bf1;
            ldmatrix_x2(bf0, bf1, smem_addr(s_b_codes[stage] + r * kCodeRow + pb));
            const unsigned sfb = s_b_scale4[stage][(warp_n * 8 + sfb_r) * kK64 + lk];
            mma_nvfp4_e4m3(acc[0], acc[1], acc[2], acc[3],
                           af0, af1, af2, af3, bf0, bf1, sfa, sfb);
        }
        __syncthreads();
    }

    const int cr   = lane >> 2;
    const int cc   = 2 * (lane & 3);
    const int t0   = tok_begin + cr;
    const int t1   = t0 + 8;
    const float a0 = (t0 < T) ? ((act_scale_2 ? act_scale_2[t0] : static_act_scale_2) * weight_scale_2) : 0.0f;
    const float a1 = (t1 < T) ? ((act_scale_2 ? act_scale_2[t1] : static_act_scale_2) * weight_scale_2) : 0.0f;
    const int n0   = row_begin + warp_n * 8 + cc;
    const int n1   = n0 + 1;
    if (t0 < T) {
        if (n0 < N) out[static_cast<std::int64_t>(t0) * N + n0] = __float2bfloat16_rn(acc[0] * a0);
        if (n1 < N) out[static_cast<std::int64_t>(t0) * N + n1] = __float2bfloat16_rn(acc[1] * a0);
    }
    if (t1 < T) {
        if (n0 < N) out[static_cast<std::int64_t>(t1) * N + n0] = __float2bfloat16_rn(acc[2] * a1);
        if (n1 < N) out[static_cast<std::int64_t>(t1) * N + n1] = __float2bfloat16_rn(acc[3] * a1);
    }
}

// =============================================================================
// 5A. W4A4 High-Bandwidth GEMV (T == 1)
//     8 warps/CTA, 2 rows/warp = 16 output rows/CTA, FP16x2 SIMD dot16!
// =============================================================================
__global__ __launch_bounds__(256, 2) void nvfp4_w4a4_gemv_kernel(
    const std::uint8_t* __restrict__ a_codes,
    const std::uint8_t* __restrict__ a_scales,
    const float* __restrict__ act_scale_2,
    float static_act_scale_2,
    const std::uint8_t* __restrict__ b_codes,
    const std::uint8_t* __restrict__ b_scales,
    float weight_scale_2,
    __nv_bfloat16* __restrict__ out,
    std::int32_t N,
    std::int32_t K) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * 8 + warp) * 2;
    const int row1 = row0 + 1;
    if (row0 >= N) return;
    const bool has_row1 = (row1 < N);

    const std::int64_t code_stride  = K >> 1;
    const std::int64_t scale_stride = K >> 4;
    const int n_groups              = K >> 4;

    const std::uint8_t* c0 = b_codes + static_cast<std::int64_t>(row0) * code_stride;
    const std::uint8_t* s0 = b_scales + static_cast<std::int64_t>(row0) * scale_stride;
    const std::uint8_t* c1 = has_row1 ? (c0 + code_stride) : c0;
    const std::uint8_t* s1 = has_row1 ? (s0 + scale_stride) : s0;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int g = lane; g < n_groups; g += 32) {
        const uint2 ac  = load_vec<uint2>(a_codes + g * 8);
        const float asc = decode_e4m3_f32(a_scales[g]);

        const uint2 wc0 = ld_weight_u64(c0 + g * 8);
        const float sc0 = decode_e4m3_f32(ld_weight_u8(s0 + g)) * asc;
        acc0            = fmaf(dot16_nvfp4_nvfp4(wc0, ac), sc0, acc0);

        if (has_row1) {
            const uint2 wc1 = ld_weight_u64(c1 + g * 8);
            const float sc1 = decode_e4m3_f32(ld_weight_u8(s1 + g)) * asc;
            acc1            = fmaf(dot16_nvfp4_nvfp4(wc1, ac), sc1, acc1);
        }
    }

    acc0 = warp_reduce_sum(acc0);
    if (has_row1) acc1 = warp_reduce_sum(acc1);

    if (lane == 0) {
        const float sc2 = (act_scale_2 ? act_scale_2[0] : static_act_scale_2) * weight_scale_2;
        out[row0]       = __float2bfloat16_rn(acc0 * sc2);
        if (has_row1) out[row1] = __float2bfloat16_rn(acc1 * sc2);
    }
}

// =============================================================================
// 5B. W4A4 Exact Small-T Fallback (for K % 128 != 0)
// =============================================================================
template <int TileT>
__global__ __launch_bounds__(256, 2) void nvfp4_w4a4_small_t_kernel(
    const std::uint8_t* __restrict__ a_codes,
    const std::uint8_t* __restrict__ a_scales,
    const float* __restrict__ act_scale_2,
    float static_act_scale_2,
    const std::uint8_t* __restrict__ b_codes,
    const std::uint8_t* __restrict__ b_scales,
    float weight_scale_2,
    __nv_bfloat16* __restrict__ out,
    std::int32_t T,
    std::int32_t N,
    std::int32_t K) {
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int row    = static_cast<int>(blockIdx.x) * 8 + warp;
    const int tok0   = static_cast<int>(blockIdx.y) * TileT;
    if (row >= N) return;
    const int live_t = min(TileT, T - tok0);

    const std::int64_t code_stride  = K >> 1;
    const std::int64_t scale_stride = K >> 4;
    const int n_groups              = K >> 4;

    const std::uint8_t* wcp = b_codes + static_cast<std::int64_t>(row) * code_stride;
    const std::uint8_t* wsp = b_scales + static_cast<std::int64_t>(row) * scale_stride;

    float acc[TileT];
#pragma unroll
    for (int t = 0; t < TileT; ++t) acc[t] = 0.0f;

    for (int g = lane; g < n_groups; g += 32) {
        const uint2 wc   = ld_weight_u64(wcp + g * 8);
        const float wsc  = decode_e4m3_f32(ld_weight_u8(wsp + g));
        const std::uint32_t ww[2] = {wc.x, wc.y};

        float2 wf[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const std::uint8_t wb = static_cast<std::uint8_t>((ww[i >> 2] >> (8 * (i & 3))) & 0xFFu);
            const float2 raw      = decode_nvfp4_e2m1x2_f32(wb);
            wf[i].x               = raw.x * wsc;
            wf[i].y               = raw.y * wsc;
        }

#pragma unroll
        for (int t = 0; t < TileT; ++t) {
            if (t < live_t) {
                const int tok   = tok0 + t;
                const uint2 ac  = load_vec<uint2>(a_codes + static_cast<std::int64_t>(tok) * code_stride + g * 8);
                const float asc = decode_e4m3_f32(a_scales[static_cast<std::int64_t>(tok) * scale_stride + g]);
                const std::uint32_t aw[2] = {ac.x, ac.y};
                float gsum = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const std::uint8_t ab = static_cast<std::uint8_t>((aw[i >> 2] >> (8 * (i & 3))) & 0xFFu);
                    const float2 af       = decode_nvfp4_e2m1x2_f32(ab);
                    gsum                  = fmaf(wf[i].x, af.x, gsum);
                    gsum                  = fmaf(wf[i].y, af.y, gsum);
                }
                acc[t] = fmaf(gsum, asc, acc[t]);
            }
        }
    }

#pragma unroll
    for (int t = 0; t < TileT; ++t) {
        if (t < live_t) {
            const float sum = warp_reduce_sum(acc[t]);
            if (lane == 0) {
                const int tok   = tok0 + t;
                const float sc2 = (act_scale_2 ? act_scale_2[tok] : static_act_scale_2) * weight_scale_2;
                out[static_cast<std::int64_t>(tok) * N + row] = __float2bfloat16_rn(sum * sc2);
            }
        }
    }
}

// =============================================================================
// 6. W4A16 NVFP4 LM Head -> FP32 Logits with Fused Output Multiplier & Softcap
// =============================================================================
template <int TileT>
__global__ __launch_bounds__(256, 2) void nvfp4_lm_head_kernel(
    const __nv_bfloat16* __restrict__ x,
    const std::uint8_t* __restrict__ w_codes,
    const std::uint8_t* __restrict__ w_scales,
    float* __restrict__ logits_out,
    float scale_combined,  // weight_scale_2 * logit_scale
    float softcap,
    std::int32_t T,
    std::int32_t N,
    std::int32_t K) {
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int row    = static_cast<int>(blockIdx.x) * 8 + warp;
    const int tok0   = static_cast<int>(blockIdx.y) * TileT;
    if (row >= N) return;
    const int live_t = min(TileT, T - tok0);

    const std::int64_t code_stride  = K >> 1;
    const std::int64_t scale_stride = K >> 4;
    const int n_groups              = K >> 4;
    const std::uint8_t* cp          = w_codes + static_cast<std::int64_t>(row) * code_stride;
    const std::uint8_t* sp          = w_scales + static_cast<std::int64_t>(row) * scale_stride;

    float acc[TileT];
#pragma unroll
    for (int t = 0; t < TileT; ++t) acc[t] = 0.0f;

    for (int g = lane; g < n_groups; g += 32) {
        const uint2 wc   = ld_weight_u64(cp + g * 8);
        const float sc   = decode_e4m3_f32(ld_weight_u8(sp + g));
        const std::uint32_t ww[2] = {wc.x, wc.y};

        float2 wf[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const std::uint8_t wb = static_cast<std::uint8_t>((ww[i >> 2] >> (8 * (i & 3))) & 0xFFu);
            const float2 raw      = decode_nvfp4_e2m1x2_f32(wb);
            wf[i].x               = raw.x * sc;
            wf[i].y               = raw.y * sc;
        }

#pragma unroll
        for (int t = 0; t < TileT; ++t) {
            if (t < live_t) {
                const __nv_bfloat16* xp = x + static_cast<std::int64_t>(tok0 + t) * K + g * 16;
                const uint4 x_lo        = load_vec<uint4>(xp);
                const uint4 x_hi        = load_vec<uint4>(xp + 8);
                const std::uint32_t xb[8] = {
                    x_lo.x, x_lo.y, x_lo.z, x_lo.w, x_hi.x, x_hi.y, x_hi.z, x_hi.w,
                };
                float s = acc[t];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float2 xf = bf16x2_to_float2(xb[i]);
                    s               = fmaf(wf[i].x, xf.x, s);
                    s               = fmaf(wf[i].y, xf.y, s);
                }
                acc[t] = s;
            }
        }
    }

    const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
#pragma unroll
    for (int t = 0; t < TileT; ++t) {
        if (t < live_t) {
            const float sum = warp_reduce_sum(acc[t]);
            if (lane == 0) {
                float v = sum * scale_combined;
                if (softcap > 0.0f) {
                    v = softcap * tanhf(v * inv_cap);
                }
                logits_out[static_cast<std::int64_t>(tok0 + t) * N + row] = v;
            }
        }
    }
}

}  // namespace

void nvfp4_linear_w4a16(const __nv_bfloat16* x, const Nvfp4Matrix& w, __nv_bfloat16* out,
                        std::int32_t T, cudaStream_t stream,
                        const __nv_bfloat16* bias, bool accumulate) {
    if (T <= 0 || w.N <= 0 || w.K <= 0) return;

    auto dispatch = [&](auto has_bias_tag, auto acc_tag) {
        constexpr bool kBias = decltype(has_bias_tag)::value;
        constexpr bool kAcc  = decltype(acc_tag)::value;
        if (T == 1) {
            const dim3 grid((w.N + 15) / 16);
            nvfp4_w4a16_gemv_kernel<kBias, kAcc><<<grid, 256, 0, stream>>>(
                x, w.codes, w.scales, bias, out, w.weight_scale_2, w.N, w.K);
        } else if (T <= 32 && (w.K % 256) == 0) {
            const dim3 grid((w.N + 31) / 32, (T + 15) / 16);
            nvfp4_w4a16_f16_mma_bk256_kernel<false, kBias, kAcc><<<grid, 128, 0, stream>>>(
                x, w.codes, w.scales, bias, out, w.weight_scale_2, 0.0f, T, w.N, w.K);
        } else if (T <= 32 && (w.K % 64) == 0) {
            const dim3 grid((w.N + 31) / 32, (T + 15) / 16);
            nvfp4_w4a16_bf16_mma_small_m_kernel<false, kBias, kAcc><<<grid, 128, 0, stream>>>(
                x, w.codes, w.scales, bias, out, w.weight_scale_2, 0.0f, T, w.N, w.K);
        } else if (T <= 32) {
            const dim3 grid((w.N + 7) / 8, (T + 15) / 16);
            nvfp4_w4a16_small_t_kernel<16, kBias, kAcc><<<grid, 256, 0, stream>>>(
                x, w.codes, w.scales, bias, out, w.weight_scale_2, T, w.N, w.K);
        } else {
            const dim3 grid((w.N + 127) / 128, (T + 63) / 64);
            nvfp4_w4a16_bf16_mma_kernel<kBias, kAcc><<<grid, 256, 0, stream>>>(
                x, w.codes, w.scales, bias, out, w.weight_scale_2, T, w.N, w.K);
        }
    };

    if (bias != nullptr) {
        if (accumulate) dispatch(std::true_type{}, std::true_type{});
        else            dispatch(std::true_type{}, std::false_type{});
    } else {
        if (accumulate) dispatch(std::false_type{}, std::true_type{});
        else            dispatch(std::false_type{}, std::false_type{});
    }
}

void nvfp4_linear_w4a4(const Nvfp4Activation& a, const Nvfp4Matrix& w, __nv_bfloat16* out,
                       std::int32_t T, cudaStream_t stream) {
    if (T <= 0 || w.N <= 0 || w.K <= 0) return;

    if (T == 1) {
        const dim3 grid((w.N + 15) / 16);
        nvfp4_w4a4_gemv_kernel<<<grid, 256, 0, stream>>>(
            a.codes, a.scales, a.act_scale_2, a.static_scale_2,
            w.codes, w.scales, w.weight_scale_2, out, w.N, w.K);
        return;
    }

    // Native Blackwell m16n8k64 mxf4nvf4 Tensor Cores:
    //   2..16  : BM=16, BN=128 (zero M-padding waste for B=2..16 & DFlash-2 T=16!)
    //   T > 16 : BM=64, BN=128 with GroupM=8 L2 swizzle for prefill
    if ((w.K % 128) == 0) {
        if (T <= 16 && (w.K % 256) == 0) {
            const dim3 grid((w.N + 31) / 32, 1);
            nvfp4_w4a4_mma_t16_bk256_kernel<<<grid, 128, 0, stream>>>(
                a.codes, a.scales, a.act_scale_2, a.static_scale_2,
                w.codes, w.scales, w.weight_scale_2, out, T, w.N, w.K);
        } else if (T <= 16) {
            const dim3 grid((w.N + 31) / 32, 1);
            nvfp4_w4a4_mma_t16_kernel<<<grid, 128, 0, stream>>>(
                a.codes, a.scales, a.act_scale_2, a.static_scale_2,
                w.codes, w.scales, w.weight_scale_2, out, T, w.N, w.K);
        } else {
            const dim3 grid((w.N + 127) / 128, (T + 63) / 64);
            nvfp4_w4a4_mma_kernel<<<grid, 256, 0, stream>>>(
                a.codes, a.scales, a.act_scale_2, a.static_scale_2,
                w.codes, w.scales, w.weight_scale_2, out, T, w.N, w.K);
        }
        return;
    }

    const dim3 grid((w.N + 7) / 8, (T + 15) / 16);
    nvfp4_w4a4_small_t_kernel<16><<<grid, 256, 0, stream>>>(
        a.codes, a.scales, a.act_scale_2, a.static_scale_2,
        w.codes, w.scales, w.weight_scale_2, out, T, w.N, w.K);
}

void nvfp4_lm_head(const __nv_bfloat16* x, const Nvfp4Matrix& w, float* logits_out,
                   std::int32_t T, float logit_scale, float softcap, cudaStream_t stream) {
    if (T <= 0 || w.N <= 0 || w.K <= 0) return;
    const float combined = w.weight_scale_2 * logit_scale;
    if (T == 1) {
        const dim3 grid((w.N + 7) / 8, 1);
        nvfp4_lm_head_kernel<1><<<grid, 256, 0, stream>>>(
            x, w.codes, w.scales, logits_out, combined, softcap, T, w.N, w.K);
    } else if ((w.K % 256) == 0) {
        const dim3 grid((w.N + 31) / 32, (T + 15) / 16);
        nvfp4_w4a16_f16_mma_bk256_kernel<true, false, false><<<grid, 128, 0, stream>>>(
            x, w.codes, w.scales, nullptr, logits_out, combined, softcap, T, w.N, w.K);
    } else if ((w.K % 64) == 0) {
        const dim3 grid((w.N + 31) / 32, (T + 15) / 16);
        nvfp4_w4a16_bf16_mma_small_m_kernel<true, false, false><<<grid, 128, 0, stream>>>(
            x, w.codes, w.scales, nullptr, logits_out, combined, softcap, T, w.N, w.K);
    } else {
        const dim3 grid((w.N + 7) / 8, (T + 15) / 16);
        nvfp4_lm_head_kernel<16><<<grid, 256, 0, stream>>>(
            x, w.codes, w.scales, logits_out, combined, softcap, T, w.N, w.K);
    }
}

}  // namespace glimmerengine::kernels
