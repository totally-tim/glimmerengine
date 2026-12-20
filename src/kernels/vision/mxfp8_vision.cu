// Adapted from chonkengine-dual-sparks/src/kernels/linear/mxfp8_kernels.cu for ViT-G/14 MXFP8.
// Supports native Blackwell mma.sync.aligned.m16n8k32.kind::mxf8f6f4.block_scale + BF16 bias + residual add.

#include "core/device.h"
#include "kernels/common/math.h"
#include "kernels/common/mx_mma.cuh"
#include "kernels/vision/vision.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <stdexcept>

namespace glimmerengine::kernels {
namespace {

constexpr std::size_t align256(std::size_t v) noexcept { return (v + 255u) & ~std::size_t{255u}; }

__global__ __launch_bounds__(256) void quantize_act_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ x, std::int32_t tokens, std::int32_t k,
    std::uint8_t* __restrict__ codes, std::uint8_t* __restrict__ scales) {
    const std::int32_t blocks_per_row = k >> 5;
    const std::int64_t total_blocks   = static_cast<std::int64_t>(tokens) * blocks_per_row;
    const std::int64_t blk_id = static_cast<std::int64_t>(blockIdx.x) * (blockDim.x >> 2) +
                                static_cast<std::int64_t>(threadIdx.x >> 2);
    if (blk_id >= total_blocks) return;

    const int sub               = static_cast<int>(threadIdx.x) & 3;
    const std::int64_t base     = blk_id * 32 + sub * 8;
    const uint4 raw             = *reinterpret_cast<const uint4*>(x + base);
    const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);

    float vals[8];
    float local_max = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f  = __bfloat1622float2(pairs[i]);
        vals[2 * i]     = f.x;
        vals[2 * i + 1] = f.y;
        local_max       = fmaxf(local_max, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 1));
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 2));

    float inv_scale       = 0.0f;
    const std::uint8_t e8 = mx::amax_to_ue8m0_e4m3(local_max, inv_scale);

    std::uint8_t q8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float s = fminf(fmaxf(vals[i] * inv_scale, -448.0f), 448.0f);
        q8[i]         = static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(s, __NV_SATFINITE, __NV_E4M3));
    }
    *reinterpret_cast<uint2*>(codes + base) = *reinterpret_cast<const uint2*>(q8);
    if (sub == 0) scales[blk_id] = e8;
}

template <int BM, int BN, int WarpsM, int WarpsN, bool AddToOut>
__global__ __launch_bounds__(WarpsM * WarpsN * 32, 2) void mxfp8_vision_gemm_kernel(
    const std::uint8_t* __restrict__ a_codes, const std::uint8_t* __restrict__ a_scales,
    const std::uint8_t* __restrict__ b_codes, const std::uint8_t* __restrict__ b_scales,
    const __nv_bfloat16* __restrict__ bias, __nv_bfloat16* __restrict__ out,
    std::int32_t M, std::int32_t N, std::int32_t K) {
    constexpr int BK       = 64;
    constexpr int kBlocks  = BK / 32;
    constexpr int kThreads = WarpsM * WarpsN * 32;
    constexpr int kNTiles  = BN / (WarpsN * 8);

    const int block_m  = static_cast<int>(blockIdx.y) * BM;
    const int block_n  = static_cast<int>(blockIdx.x) * BN;
    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int warp_m   = warp / WarpsN;
    const int warp_n   = warp % WarpsN;
    const int group_id = lane >> 2;
    const int thr_in_g = lane & 3;

    __shared__ alignas(16) std::uint8_t sA[2][BM][BK + 16];
    __shared__ alignas(16) std::uint8_t sB[2][BN][BK + 16];
    __shared__ std::uint8_t sSA[2][BM][kBlocks];
    __shared__ std::uint8_t sSB[2][BN][kBlocks];

    float acc[kNTiles][4];
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[nt][c] = 0.0f;
    }

    const std::int32_t k_blocks_total = K >> 5;

    auto load_tile = [&](std::int32_t k0, int st) {
        const std::int32_t kb0 = k0 >> 5;
#pragma unroll
        for (int i = tid; i < BM * 4; i += kThreads) {
            const int lr = i >> 2;
            const int lc = (i & 3) * 16;
            const int gm = block_m + lr;
            if (gm < M) {
                *reinterpret_cast<uint4*>(&sA[st][lr][lc]) =
                    *reinterpret_cast<const uint4*>(a_codes + static_cast<std::int64_t>(gm) * K + k0 + lc);
                if ((i & 3) == 0) {
                    sSA[st][lr][0] = a_scales[static_cast<std::int64_t>(gm) * k_blocks_total + kb0];
                    sSA[st][lr][1] = a_scales[static_cast<std::int64_t>(gm) * k_blocks_total + kb0 + 1];
                }
            } else {
                *reinterpret_cast<uint4*>(&sA[st][lr][lc]) = make_uint4(0, 0, 0, 0);
                if ((i & 3) == 0) { sSA[st][lr][0] = 0; sSA[st][lr][1] = 0; }
            }
        }
#pragma unroll
        for (int i = tid; i < BN * 4; i += kThreads) {
            const int lr = i >> 2;
            const int lc = (i & 3) * 16;
            const int gn = block_n + lr;
            if (gn < N) {
                *reinterpret_cast<uint4*>(&sB[st][lr][lc]) =
                    *reinterpret_cast<const uint4*>(b_codes + static_cast<std::int64_t>(gn) * K + k0 + lc);
                if ((i & 3) == 0) {
                    sSB[st][lr][0] = b_scales[static_cast<std::int64_t>(gn) * k_blocks_total + kb0];
                    sSB[st][lr][1] = b_scales[static_cast<std::int64_t>(gn) * k_blocks_total + kb0 + 1];
                }
            } else {
                *reinterpret_cast<uint4*>(&sB[st][lr][lc]) = make_uint4(0, 0, 0, 0);
                if ((i & 3) == 0) { sSB[st][lr][0] = 0; sSB[st][lr][1] = 0; }
            }
        }
    };

    load_tile(0, 0);
    __syncthreads();

    int stage = 0;
    for (std::int32_t k0 = 0; k0 < K; k0 += BK) {
        const std::int32_t next_k0 = k0 + BK;
        const int next_stage       = stage ^ 1;
        if (next_k0 < K) load_tile(next_k0, next_stage);

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_sub = ks * 32;
            const int row0  = warp_m * 16 + group_id;
            const int row1  = row0 + 8;

            const std::uint32_t a0 = *reinterpret_cast<const std::uint32_t*>(&sA[stage][row0][k_sub + thr_in_g * 4]);
            const std::uint32_t a1 = *reinterpret_cast<const std::uint32_t*>(&sA[stage][row1][k_sub + thr_in_g * 4]);
            const std::uint32_t a2 = *reinterpret_cast<const std::uint32_t*>(&sA[stage][row0][k_sub + 16 + thr_in_g * 4]);
            const std::uint32_t a3 = *reinterpret_cast<const std::uint32_t*>(&sA[stage][row1][k_sub + 16 + thr_in_g * 4]);
            const std::uint32_t sf_a =
                static_cast<std::uint32_t>(sSA[stage][(thr_in_g & 1) ? row1 : row0][ks]);

#pragma unroll
            for (int nt = 0; nt < kNTiles; ++nt) {
                const int nb_row       = warp_n * (kNTiles * 8) + nt * 8 + group_id;
                const std::uint32_t b0 = *reinterpret_cast<const std::uint32_t*>(&sB[stage][nb_row][k_sub + thr_in_g * 4]);
                const std::uint32_t b1 = *reinterpret_cast<const std::uint32_t*>(&sB[stage][nb_row][k_sub + 16 + thr_in_g * 4]);
                const std::uint32_t sf_b = static_cast<std::uint32_t>(sSB[stage][nb_row][ks]);
                mx::mma_mxfp8_mxfp8_m16n8k32(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                                             a0, a1, a2, a3, b0, b1, sf_a, sf_b);
            }
        }

        if (next_k0 < K) {
            __syncthreads();
            stage = next_stage;
        }
    }

    const int out_m0 = block_m + warp_m * 16 + group_id;
    const int out_m1 = out_m0 + 8;
    auto write_elem = [&](int m, int n, float val) {
        if (bias != nullptr) val += __bfloat162float(bias[n]);
        __nv_bfloat16* ptr = out + static_cast<std::int64_t>(m) * N + n;
        if constexpr (AddToOut) val += __bfloat162float(*ptr);
        *ptr = __float2bfloat16(val);
    };

#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
        const int out_n0 = block_n + warp_n * (kNTiles * 8) + nt * 8 + thr_in_g * 2;
        const int out_n1 = out_n0 + 1;
        if (out_m0 < M) {
            if (out_n0 < N) write_elem(out_m0, out_n0, acc[nt][0]);
            if (out_n1 < N) write_elem(out_m0, out_n1, acc[nt][1]);
        }
        if (out_m1 < M) {
            if (out_n0 < N) write_elem(out_m1, out_n0, acc[nt][2]);
            if (out_n1 < N) write_elem(out_m1, out_n1, acc[nt][3]);
        }
    }
}

}  // namespace

std::size_t mxfp8_linear_workspace_bytes(std::int32_t K, std::int32_t max_tokens) {
    if (K <= 0 || max_tokens <= 0) return 0;
    return align256(static_cast<std::size_t>(max_tokens) * K) +
           align256(static_cast<std::size_t>(max_tokens) * (K >> 5));
}

void mxfp8_linear_bf16(const __nv_bfloat16* x, const Mxfp8Matrix& w, __nv_bfloat16* out,
                       std::int32_t T, void* workspace, std::size_t workspace_bytes,
                       cudaStream_t stream, bool add_to_out) {
    if (T <= 0 || w.N <= 0) return;
    if ((w.K & 63) != 0) throw std::invalid_argument("mxfp8_linear_bf16: K must be multiple of 64");

    const std::size_t codes_bytes  = align256(static_cast<std::size_t>(T) * w.K);
    const std::size_t scales_bytes = align256(static_cast<std::size_t>(T) * (w.K >> 5));
    if (workspace == nullptr || workspace_bytes < codes_bytes + scales_bytes) {
        throw std::invalid_argument("mxfp8_linear_bf16: insufficient workspace");
    }

    auto* a_codes  = static_cast<std::uint8_t*>(workspace);
    auto* a_scales = a_codes + codes_bytes;

    const std::int64_t total_blocks = static_cast<std::int64_t>(T) * (w.K >> 5);
    const unsigned q_grid           = static_cast<unsigned>((total_blocks + 63) / 64);
    quantize_act_mxfp8_kernel<<<q_grid, 256, 0, stream>>>(x, T, w.K, a_codes, a_scales);
    CUDA_CHECK(cudaGetLastError());

    const dim3 grid(static_cast<unsigned>(div_up(w.N, 128)), static_cast<unsigned>(div_up(T, 64)));
    if (add_to_out) {
        mxfp8_vision_gemm_kernel<64, 128, 4, 2, true><<<grid, 256, 0, stream>>>(
            a_codes, a_scales, w.codes, w.scales, w.bias, out, T, w.N, w.K);
    } else {
        mxfp8_vision_gemm_kernel<64, 128, 4, 2, false><<<grid, 256, 0, stream>>>(
            a_codes, a_scales, w.codes, w.scales, w.bias, out, T, w.N, w.K);
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace glimmerengine::kernels
