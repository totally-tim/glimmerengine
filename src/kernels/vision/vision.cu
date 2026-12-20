// Muse Glimmer 1.5 ViT-G/14 Vision Encoder CUDA kernels (sm_120a).

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/common/math.cuh"
#include "kernels/common/math.h"
#include "kernels/common/mma.cuh"
#include "kernels/common/warp.cuh"
#include "kernels/vision/vision.h"

#include <cuda_bf16.h>
#include <math_constants.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace glimmerengine::kernels {
namespace {

// -----------------------------------------------------------------------------
// 1. Tiled BF16 Tensor Core GEMM (BM=64, BN=64, BK=32, 4x2 warps = 256 threads)
//    Handles arbitrary K (including K=1176 for patch_embedding) via bounds-checked SMEM load.
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void vision_bf16_gemm_kernel(
    const __nv_bfloat16* __restrict__ A, const __nv_bfloat16* __restrict__ B,
    const __nv_bfloat16* __restrict__ bias, __nv_bfloat16* __restrict__ C,
    std::int32_t M, std::int32_t N, std::int32_t K) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 32;

    const int block_m  = static_cast<int>(blockIdx.y) * BM;
    const int block_n  = static_cast<int>(blockIdx.x) * BN;
    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;  // 0..7
    const int lane     = tid & 31;
    const int warp_m   = warp >> 1;  // 0..3 (4x16 = 64)
    const int warp_n   = warp & 1;   // 0..1 (2x32 = 64, 4 n-tiles of 8)
    const int group_id = lane >> 2;  // 0..7
    const int thr_in_g = lane & 3;   // 0..3

    __shared__ alignas(16) __nv_bfloat16 sA[BM][BK + 8];
    __shared__ alignas(16) __nv_bfloat16 sB[BN][BK + 8];

    float acc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[nt][c] = 0.0f;
    }

    for (std::int32_t k0 = 0; k0 < K; k0 += BK) {
        // Load sA[64][32] and sB[64][32]: 256 threads * 8 elements = 2048 elements = 64*32.
        const int lr = tid >> 2;       // 0..63
        const int lc = (tid & 3) * 8;  // 0, 8, 16, 24

        const int gm = block_m + lr;
        if (gm < M && k0 + lc + 8 <= K) {
            *reinterpret_cast<uint4*>(&sA[lr][lc]) =
                *reinterpret_cast<const uint4*>(A + static_cast<std::int64_t>(gm) * K + k0 + lc);
        } else {
            for (int j = 0; j < 8; ++j) {
                sA[lr][lc + j] = (gm < M && k0 + lc + j < K)
                                     ? A[static_cast<std::int64_t>(gm) * K + k0 + lc + j]
                                     : __float2bfloat16(0.0f);
            }
        }

        const int gn = block_n + lr;
        if (gn < N && k0 + lc + 8 <= K) {
            *reinterpret_cast<uint4*>(&sB[lr][lc]) =
                *reinterpret_cast<const uint4*>(B + static_cast<std::int64_t>(gn) * K + k0 + lc);
        } else {
            for (int j = 0; j < 8; ++j) {
                sB[lr][lc + j] = (gn < N && k0 + lc + j < K)
                                     ? B[static_cast<std::int64_t>(gn) * K + k0 + lc + j]
                                     : __float2bfloat16(0.0f);
            }
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_sub = ks * 16;
            const int row0  = warp_m * 16 + group_id;
            const int row1  = row0 + 8;

            const std::uint32_t a0 = *reinterpret_cast<const std::uint32_t*>(&sA[row0][k_sub + thr_in_g * 2]);
            const std::uint32_t a1 = *reinterpret_cast<const std::uint32_t*>(&sA[row1][k_sub + thr_in_g * 2]);
            const std::uint32_t a2 = *reinterpret_cast<const std::uint32_t*>(&sA[row0][k_sub + 8 + thr_in_g * 2]);
            const std::uint32_t a3 = *reinterpret_cast<const std::uint32_t*>(&sA[row1][k_sub + 8 + thr_in_g * 2]);

#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int nb_row       = warp_n * 32 + nt * 8 + group_id;
                const std::uint32_t b0 = *reinterpret_cast<const std::uint32_t*>(&sB[nb_row][k_sub + thr_in_g * 2]);
                const std::uint32_t b1 = *reinterpret_cast<const std::uint32_t*>(&sB[nb_row][k_sub + 8 + thr_in_g * 2]);
                mma_bf16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                         a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    const int out_m0 = block_m + warp_m * 16 + group_id;
    const int out_m1 = out_m0 + 8;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int out_n0 = block_n + warp_n * 32 + nt * 8 + thr_in_g * 2;
        const int out_n1 = out_n0 + 1;
        const float b0   = (bias != nullptr && out_n0 < N) ? __bfloat162float(bias[out_n0]) : 0.0f;
        const float b1   = (bias != nullptr && out_n1 < N) ? __bfloat162float(bias[out_n1]) : 0.0f;
        if (out_m0 < M) {
            if (out_n0 < N) C[static_cast<std::int64_t>(out_m0) * N + out_n0] = __float2bfloat16(acc[nt][0] + b0);
            if (out_n1 < N) C[static_cast<std::int64_t>(out_m0) * N + out_n1] = __float2bfloat16(acc[nt][1] + b1);
        }
        if (out_m1 < M) {
            if (out_n0 < N) C[static_cast<std::int64_t>(out_m1) * N + out_n0] = __float2bfloat16(acc[nt][2] + b0);
            if (out_n1 < N) C[static_cast<std::int64_t>(out_m1) * N + out_n1] = __float2bfloat16(acc[nt][3] + b1);
        }
    }
}

// -----------------------------------------------------------------------------
// 2. Bilinear 32x32 position embedding lookup + add
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void vision_add_bilinear_pos_embed_kernel(
    __nv_bfloat16* __restrict__ hidden, const __nv_bfloat16* __restrict__ pos_table,
    const std::int32_t* __restrict__ indices, const float* __restrict__ weights,
    std::int32_t N, std::int32_t D) {
    const std::int32_t n = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t d = static_cast<std::int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (n >= N || d >= D) return;

    float pos = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const std::int32_t idx = indices[static_cast<std::int64_t>(c) * N + n];
        const float w          = weights[static_cast<std::int64_t>(c) * N + n];
        pos = fmaf(w, __bfloat162float(pos_table[static_cast<std::int64_t>(idx) * D + d]), pos);
    }
    const std::int64_t off = static_cast<std::int64_t>(n) * D + d;
    hidden[off] = __float2bfloat16(__bfloat162float(hidden[off]) + pos);
}

// -----------------------------------------------------------------------------
// 3. LayerNorm (eps=1e-5, weight + bias)
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void vision_layernorm_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias, __nv_bfloat16* __restrict__ out,
    std::int32_t N, std::int32_t D, float eps) {
    const std::int32_t n = static_cast<std::int32_t>(blockIdx.x);
    if (n >= N) return;
    const int tid = static_cast<int>(threadIdx.x);

    const __nv_bfloat16* row = x + static_cast<std::int64_t>(n) * D;
    __nv_bfloat16* dst       = out + static_cast<std::int64_t>(n) * D;

    float sum   = 0.0f;
    float sumsq = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        const float v = __bfloat162float(row[d]);
        sum += v;
        sumsq += v * v;
    }

    __shared__ float s_sum[8];
    __shared__ float s_sq[8];
    sum   = warp_sum(sum);
    sumsq = warp_sum(sumsq);
    if ((tid & 31) == 0) {
        s_sum[tid >> 5] = sum;
        s_sq[tid >> 5]  = sumsq;
    }
    __syncthreads();
    if (tid < 32) {
        float vs = (tid < 8) ? s_sum[tid] : 0.0f;
        float vq = (tid < 8) ? s_sq[tid] : 0.0f;
        vs       = warp_sum(vs);
        vq       = warp_sum(vq);
        if (tid == 0) {
            const float mean = vs / static_cast<float>(D);
            const float var  = fmaxf(0.0f, vq / static_cast<float>(D) - mean * mean);
            s_sum[0]         = mean;
            s_sq[0]          = rsqrtf(var + eps);
        }
    }
    __syncthreads();
    const float mean    = s_sum[0];
    const float inv_std = s_sq[0];

    for (int d = tid; d < D; d += blockDim.x) {
        const float v = (__bfloat162float(row[d]) - mean) * inv_std;
        const float w = (weight != nullptr) ? __bfloat162float(weight[d]) : 1.0f;
        const float b = (bias != nullptr) ? __bfloat162float(bias[d]) : 0.0f;
        dst[d]        = __float2bfloat16(fmaf(v, w, b));
    }
}

// -----------------------------------------------------------------------------
// 4. Row gather for window permutation / unpermutation
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void vision_gather_rows_kernel(
    const __nv_bfloat16* __restrict__ src, const std::int32_t* __restrict__ perm,
    __nv_bfloat16* __restrict__ dst, std::int32_t N, std::int32_t D) {
    const std::int32_t n    = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t vecs = D >> 3;
    const std::int32_t v    = static_cast<std::int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (n >= N || v >= vecs) return;

    const std::int32_t src_row = perm[n];
    const auto* s = reinterpret_cast<const uint4*>(src + static_cast<std::int64_t>(src_row) * D);
    auto* d       = reinterpret_cast<uint4*>(dst + static_cast<std::int64_t>(n) * D);
    d[v]          = s[v];
}

// -----------------------------------------------------------------------------
// 5. Split packed QKV [N, 3 * 1536] -> Q, K, V [N, 16, 96] + 2D NeoX RoPE on Q, K
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void vision_qkv_split_rope2d_kernel(
    const __nv_bfloat16* __restrict__ qkv, const float* __restrict__ cos_48,
    const float* __restrict__ sin_48, __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out, __nv_bfloat16* __restrict__ v_out, std::int32_t N) {
    constexpr int kH    = dims::kVisionHeads;    // 16
    constexpr int kD    = dims::kVisionHeadDim;  // 96
    constexpr int kHalf = kD / 2;                // 48
    constexpr int kDim  = dims::kVisionHidden;   // 1536

    const std::int32_t n = static_cast<std::int32_t>(blockIdx.y);
    const int idx        = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;  // 0 .. 16*48-1 = 767
    if (n >= N || idx >= kH * kHalf) return;

    const int h = idx / kHalf;
    const int i = idx % kHalf;

    const __nv_bfloat16* row = qkv + static_cast<std::int64_t>(n) * (3 * kDim);
    const float c            = cos_48[static_cast<std::int64_t>(n) * kHalf + i];
    const float s            = sin_48[static_cast<std::int64_t>(n) * kHalf + i];

    const std::int64_t out_base = (static_cast<std::int64_t>(n) * kH + h) * kD;

    // Q NeoX half-split: (q[i], q[i+48])
    const float q0 = __bfloat162float(row[h * kD + i]);
    const float q1 = __bfloat162float(row[h * kD + i + kHalf]);
    q_out[out_base + i]         = __float2bfloat16(q0 * c - q1 * s);
    q_out[out_base + i + kHalf] = __float2bfloat16(q1 * c + q0 * s);

    // K NeoX half-split
    const float k0 = __bfloat162float(row[kDim + h * kD + i]);
    const float k1 = __bfloat162float(row[kDim + h * kD + i + kHalf]);
    k_out[out_base + i]         = __float2bfloat16(k0 * c - k1 * s);
    k_out[out_base + i + kHalf] = __float2bfloat16(k1 * c + k0 * s);

    // V copy
    v_out[out_base + i]         = row[2 * kDim + h * kD + i];
    v_out[out_base + i + kHalf] = row[2 * kDim + h * kD + i + kHalf];
}

// -----------------------------------------------------------------------------
// 6. Bidirectional Varlen Vision Attention (H=16, D=96, online softmax, SMEM tiled K/V)
//    Grid: (num_q_tiles_per_seg_max? -> simpler: 1 CTA per (head, q_block_of_4), binary-search
//    segment from cu_seqlens! Handles arbitrary window & full segments cleanly with full SM occupancy.)
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(128) void vision_varlen_attention_kernel(
    const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V, const std::int32_t* __restrict__ cu_seqlens,
    std::int32_t num_segs, std::int32_t total_tokens, __nv_bfloat16* __restrict__ out) {
    constexpr int kH     = dims::kVisionHeads;    // 16
    constexpr int kD     = dims::kVisionHeadDim;  // 96
    constexpr int kTile  = 32;
    constexpr float kScl = 0.10206207261596575f;  // 1 / sqrt(96)

    const int h    = static_cast<int>(blockIdx.x);   // 0..15
    const int warp = static_cast<int>(threadIdx.x) >> 5;  // 0..3 (4 Q tokens per CTA)
    const int lane = static_cast<int>(threadIdx.x) & 31;  // 0..31 (3 dims per lane -> 96)
    const int tid  = static_cast<int>(threadIdx.x);

    const std::int32_t q_base = static_cast<std::int32_t>(blockIdx.y) * 4;
    const std::int32_t q_idx  = q_base + warp;
    if (q_base >= total_tokens) return;

    // Locate segment for q_base (all 4 tokens in a CTA may span a segment boundary; each warp
    // resolves its own exact segment [seg_lo, seg_hi), and the CTA loops over the union range
    // while masking each warp to its own segment!).
    auto find_seg = [&](std::int32_t tok, std::int32_t& lo, std::int32_t& hi) {
        if (tok >= total_tokens) {
            lo = 0;
            hi = 0;
            return;
        }
        int l = 0, r = num_segs - 1;
        while (l < r) {
            int mid = (l + r) >> 1;
            if (cu_seqlens[mid + 1] <= tok) l = mid + 1;
            else r = mid;
        }
        lo = cu_seqlens[l];
        hi = cu_seqlens[l + 1];
    };

    std::int32_t my_lo = 0, my_hi = 0;
    find_seg(q_idx, my_lo, my_hi);

    std::int32_t first_lo = 0, first_hi = 0, last_lo = 0, last_hi = 0;
    find_seg(q_base, first_lo, first_hi);
    find_seg(min(total_tokens - 1, q_base + 3), last_lo, last_hi);
    const std::int32_t union_lo = first_lo;
    const std::int32_t union_hi = last_hi;

    // Each lane owns 3 dimensions: lane, lane+32, lane+64 (D = 96).
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f;
    if (q_idx < total_tokens) {
        const __nv_bfloat16* qp = Q + (static_cast<std::int64_t>(q_idx) * kH + h) * kD;
        q0 = __bfloat162float(qp[lane]) * kScl;
        q1 = __bfloat162float(qp[lane + 32]) * kScl;
        q2 = __bfloat162float(qp[lane + 64]) * kScl;
    }

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
    float m = -CUDART_INF_F;
    float l = 0.0f;

    __shared__ __nv_bfloat16 sK[kTile][kD];
    __shared__ __nv_bfloat16 sV[kTile][kD];

    for (std::int32_t k0 = union_lo; k0 < union_hi; k0 += kTile) {
        const int count = min(kTile, union_hi - k0);
        // 128 threads load `count * 96` BF16 elements (128 threads * 24 loops? Use 4 elems/iter via uint2).
        const int total_u2 = count * (kD / 4);  // count * 24
        for (int idx = tid; idx < total_u2; idx += 128) {
            const int j  = idx / 24;
            const int u2 = idx % 24;
            const std::int64_t off = (static_cast<std::int64_t>(k0 + j) * kH + h) * kD;
            reinterpret_cast<uint2*>(sK[j])[u2] = reinterpret_cast<const uint2*>(K + off)[u2];
            reinterpret_cast<uint2*>(sV[j])[u2] = reinterpret_cast<const uint2*>(V + off)[u2];
        }
        __syncthreads();

        if (q_idx < total_tokens) {
            const int j_lo = max(0, my_lo - k0);
            const int j_hi = min(count, my_hi - k0);
            for (int j = j_lo; j < j_hi; ++j) {
                float score = q0 * __bfloat162float(sK[j][lane]) +
                              q1 * __bfloat162float(sK[j][lane + 32]) +
                              q2 * __bfloat162float(sK[j][lane + 64]);
                score = warp_sum(score);

                const float m_new = fmaxf(m, score);
                const float alpha = __expf(m - m_new);
                const float p     = __expf(score - m_new);
                m                 = m_new;
                l                 = l * alpha + p;

                acc0 = fmaf(p, __bfloat162float(sV[j][lane]), acc0 * alpha);
                acc1 = fmaf(p, __bfloat162float(sV[j][lane + 32]), acc1 * alpha);
                acc2 = fmaf(p, __bfloat162float(sV[j][lane + 64]), acc2 * alpha);
            }
        }
        __syncthreads();
    }

    if (q_idx < total_tokens) {
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        __nv_bfloat16* op = out + (static_cast<std::int64_t>(q_idx) * kH + h) * kD;
        op[lane]      = __float2bfloat16(acc0 * inv_l);
        op[lane + 32] = __float2bfloat16(acc1 * inv_l);
        op[lane + 64] = __float2bfloat16(acc2 * inv_l);
    }
}

// -----------------------------------------------------------------------------
// 7. Exact erf GELU & residual add & 2x2 channel-major pixel_shuffle
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void vision_gelu_inplace_kernel(__nv_bfloat16* __restrict__ x,
                                                                  std::int64_t count) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float v = __bfloat162float(x[i]);
    x[i]          = __float2bfloat16(0.5f * v * (1.0f + erff(v * 0.7071067811865475f)));
}

__global__ __launch_bounds__(256) void vision_residual_add_kernel(
    __nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ src, std::int64_t count) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    dst[i] = __float2bfloat16(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
}

__global__ __launch_bounds__(256) void vision_pixel_shuffle_2x2_kernel(
    const __nv_bfloat16* __restrict__ in, __nv_bfloat16* __restrict__ out,
    std::int32_t H, std::int32_t W, std::int32_t D) {
    const std::int32_t oh = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t ow = static_cast<std::int32_t>(blockIdx.z);
    const std::int32_t d  = static_cast<std::int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (d >= D) return;

    const std::int32_t out_w   = W / 2;
    const std::int64_t out_tok = static_cast<std::int64_t>(oh) * out_w + ow;
    const std::int64_t out_off = out_tok * (D * 4) + static_cast<std::int64_t>(d) * 4;

    const std::int64_t p00 = static_cast<std::int64_t>(2 * oh) * W + (2 * ow);
    const std::int64_t p01 = p00 + 1;
    const std::int64_t p10 = static_cast<std::int64_t>(2 * oh + 1) * W + (2 * ow);
    const std::int64_t p11 = p10 + 1;

    // Channel-major order matching SGLang: merged.permute(0, 2, 1).view(..., D * 4).
    out[out_off + 0] = in[p00 * D + d];
    out[out_off + 1] = in[p01 * D + d];
    out[out_off + 2] = in[p10 * D + d];
    out[out_off + 3] = in[p11 * D + d];
}

}  // namespace

void vision_bf16_linear(const __nv_bfloat16* x, const __nv_bfloat16* w,
                        const __nv_bfloat16* bias, __nv_bfloat16* out,
                        std::int32_t T, std::int32_t N, std::int32_t K, cudaStream_t stream) {
    if (T <= 0 || N <= 0) return;
    const dim3 grid(static_cast<unsigned>(div_up(N, 64)), static_cast<unsigned>(div_up(T, 64)));
    vision_bf16_gemm_kernel<<<grid, 256, 0, stream>>>(x, w, bias, out, T, N, K);
    CUDA_CHECK(cudaGetLastError());
}

void vision_add_bilinear_pos_embed(__nv_bfloat16* hidden, const __nv_bfloat16* pos_table,
                                   const std::int32_t* indices, const float* weights,
                                   std::int32_t N, std::int32_t D, cudaStream_t stream) {
    if (N <= 0) return;
    const dim3 grid(static_cast<unsigned>(div_up(D, 256)), static_cast<unsigned>(N));
    vision_add_bilinear_pos_embed_kernel<<<grid, 256, 0, stream>>>(
        hidden, pos_table, indices, weights, N, D);
    CUDA_CHECK(cudaGetLastError());
}

void vision_layernorm(const __nv_bfloat16* x, const __nv_bfloat16* weight,
                      const __nv_bfloat16* bias, __nv_bfloat16* out,
                      std::int32_t N, std::int32_t D, float eps, cudaStream_t stream) {
    if (N <= 0) return;
    vision_layernorm_kernel<<<static_cast<unsigned>(N), 256, 0, stream>>>(
        x, weight, bias, out, N, D, eps);
    CUDA_CHECK(cudaGetLastError());
}

void vision_gather_rows(const __nv_bfloat16* src, const std::int32_t* perm,
                        __nv_bfloat16* dst, std::int32_t N, std::int32_t D, cudaStream_t stream) {
    if (N <= 0) return;
    const std::int32_t vecs = D >> 3;
    const dim3 grid(static_cast<unsigned>(div_up(vecs, 256)), static_cast<unsigned>(N));
    vision_gather_rows_kernel<<<grid, 256, 0, stream>>>(src, perm, dst, N, D);
    CUDA_CHECK(cudaGetLastError());
}

void vision_qkv_split_rope2d(const __nv_bfloat16* qkv, const float* cos_48, const float* sin_48,
                             __nv_bfloat16* q_out, __nv_bfloat16* k_out, __nv_bfloat16* v_out,
                             std::int32_t N, cudaStream_t stream) {
    if (N <= 0) return;
    constexpr int kWork = dims::kVisionHeads * (dims::kVisionHeadDim / 2);  // 768
    const dim3 grid(static_cast<unsigned>(div_up(kWork, 256)), static_cast<unsigned>(N));
    vision_qkv_split_rope2d_kernel<<<grid, 256, 0, stream>>>(
        qkv, cos_48, sin_48, q_out, k_out, v_out, N);
    CUDA_CHECK(cudaGetLastError());
}

void vision_varlen_attention(const __nv_bfloat16* q, const __nv_bfloat16* k,
                             const __nv_bfloat16* v, const std::int32_t* cu_seqlens,
                             std::int32_t num_segs, std::int32_t total_tokens,
                             __nv_bfloat16* out, cudaStream_t stream) {
    if (num_segs <= 0 || total_tokens <= 0) return;
    const dim3 grid(dims::kVisionHeads, static_cast<unsigned>(div_up(total_tokens, 4)));
    vision_varlen_attention_kernel<<<grid, 128, 0, stream>>>(
        q, k, v, cu_seqlens, num_segs, total_tokens, out);
    CUDA_CHECK(cudaGetLastError());
}

void vision_gelu_inplace(__nv_bfloat16* x, std::int64_t count, cudaStream_t stream) {
    if (count <= 0) return;
    const unsigned blocks = static_cast<unsigned>((count + 255) / 256);
    vision_gelu_inplace_kernel<<<blocks, 256, 0, stream>>>(x, count);
    CUDA_CHECK(cudaGetLastError());
}

void vision_residual_add(__nv_bfloat16* dst, const __nv_bfloat16* src,
                         std::int64_t count, cudaStream_t stream) {
    if (count <= 0) return;
    const unsigned blocks = static_cast<unsigned>((count + 255) / 256);
    vision_residual_add_kernel<<<blocks, 256, 0, stream>>>(dst, src, count);
    CUDA_CHECK(cudaGetLastError());
}

void vision_pixel_shuffle_2x2(const __nv_bfloat16* in, __nv_bfloat16* out,
                              std::int32_t H, std::int32_t W, std::int32_t D,
                              cudaStream_t stream) {
    if (H <= 0 || W <= 0 || (H & 1) != 0 || (W & 1) != 0) {
        throw std::invalid_argument("vision_pixel_shuffle_2x2: H and W must be positive even");
    }
    const dim3 grid(static_cast<unsigned>(div_up(D, 256)),
                    static_cast<unsigned>(H / 2),
                    static_cast<unsigned>(W / 2));
    vision_pixel_shuffle_2x2_kernel<<<grid, 256, 0, stream>>>(in, out, H, W, D);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace glimmerengine::kernels
