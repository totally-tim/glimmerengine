// Weightless QK RMSNorm + NeoX RoPE + SWA/Global KV append & tree commit kernels.
#include "kernels/attention/attention.h"

#include "kernels/common/memory.cuh"
#include "kernels/common/nvfp4_codec.cuh"
#include "kernels/common/warp.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cmath>
#include <cstdint>

namespace glimmerengine::kernels {
namespace {

constexpr int kHeadDim = dims::kHeadDim;  // 128
constexpr int kQHeads  = dims::kQHeads;   // 32
constexpr int kKvHeads = dims::kKvHeads;  // 2
constexpr int kQkvg    = dims::kQkvgRows; // 8704
constexpr int kSwaWin  = dims::kSlidingWindow;  // 2048
constexpr int kSwaMask = kSwaWin - 1;

// One warp (32 lanes) processes one 128-dim head (4 elements/lane: i, i+32, i+64, i+96 ->
// wait: for NeoX half-split RoPE, pair (d, d+64) is super clean when lane owns d=lane, d=lane+32
// along with d+64, d+96!).
__device__ __forceinline__ void head_qk_norm_neox_rope(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int lane,
    int pos,
    bool apply_rope,
    float rope_theta,
    float rms_eps) {
    // Lane l handles pairs: (l, l+64) and (l+32, l+96).
    const int d0 = lane;
    const int d1 = lane + 32;
    float x0     = __bfloat162float(src[d0]);
    float x1     = __bfloat162float(src[d1]);
    float x2     = __bfloat162float(src[d0 + 64]);
    float x3     = __bfloat162float(src[d1 + 64]);

    const float sq   = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
    const float sum  = warp_sum(sq);
    const float rstd = rsqrtf(sum * (1.0f / static_cast<float>(kHeadDim)) + rms_eps);

    x0 *= rstd;
    x1 *= rstd;
    x2 *= rstd;
    x3 *= rstd;

    if (apply_rope) {
        const float p     = static_cast<float>(pos);
        const float inv0  = powf(rope_theta, -2.0f * static_cast<float>(d0) / static_cast<float>(kHeadDim));
        const float inv1  = powf(rope_theta, -2.0f * static_cast<float>(d1) / static_cast<float>(kHeadDim));
        float s0, c0, s1, c1;
        __sincosf(p * inv0, &s0, &c0);
        __sincosf(p * inv1, &s1, &c1);

        const float y0 = x0 * c0 - x2 * s0;
        const float y2 = x0 * s0 + x2 * c0;
        const float y1 = x1 * c1 - x3 * s1;
        const float y3 = x1 * s1 + x3 * c1;
        x0 = y0; x1 = y1; x2 = y2; x3 = y3;
    }

    dst[d0]      = __float2bfloat16_rn(x0);
    dst[d1]      = __float2bfloat16_rn(x1);
    dst[d0 + 64] = __float2bfloat16_rn(x2);
    dst[d1 + 64] = __float2bfloat16_rn(x3);
}

// Grid: (T, kQHeads + kKvHeads + kKvHeads + kQHeads) -> split into 2D or 1D blocks of 8 warps.
// Each block handles 1 token `t = blockIdx.x`, 32 warps? Even cleaner: 256 threads (8 warps) loop
// over all 32 Q heads, 2 K heads, 2 V heads, and 32 Gate heads for token t.
__global__ __launch_bounds__(256) void qkvg_split_qk_norm_rope_kernel(
    const __nv_bfloat16* __restrict__ qkvg,
    const std::int32_t* __restrict__ positions,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    __nv_bfloat16* __restrict__ gate_out,
    bool apply_rope,
    float rope_theta,
    float rms_eps) {
    const int t    = static_cast<int>(blockIdx.x);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int pos  = positions[t];

    const __nv_bfloat16* row = qkvg + static_cast<std::int64_t>(t) * kQkvg;
    const __nv_bfloat16* q_s = row;
    const __nv_bfloat16* k_s = row + dims::kQProjRows;
    const __nv_bfloat16* v_s = k_s + dims::kKvProjRows;
    const __nv_bfloat16* g_s = v_s + dims::kKvProjRows;

    __nv_bfloat16* q_d = q_out + static_cast<std::int64_t>(t) * dims::kQProjRows;
    __nv_bfloat16* k_d = k_out + static_cast<std::int64_t>(t) * dims::kKvProjRows;
    __nv_bfloat16* v_d = v_out + static_cast<std::int64_t>(t) * dims::kKvProjRows;
    __nv_bfloat16* g_d = gate_out + static_cast<std::int64_t>(t) * dims::kGateProjRows;

    // 32 Q heads across 8 warps (4 iterations).
    for (int h = warp; h < kQHeads; h += 8) {
        head_qk_norm_neox_rope(q_s + h * kHeadDim, q_d + h * kHeadDim,
                               lane, pos, apply_rope, rope_theta, rms_eps);
    }

    // 2 K heads (warps 0..1) and 2 V heads (warps 2..3).
    if (warp < kKvHeads) {
        head_qk_norm_neox_rope(k_s + warp * kHeadDim, k_d + warp * kHeadDim,
                               lane, pos, apply_rope, rope_theta, rms_eps);
    } else if (warp < 2 * kKvHeads) {
        const int h = warp - kKvHeads;
        const int tid_in_warp = lane;
        // Copy 128 BF16 = 32 uint64_t (or 16 uint4). 32 lanes -> 4 BF16 (uint2) per lane.
        store_vec<uint2>(v_d + h * kHeadDim + tid_in_warp * 4,
                         load_vec<uint2>(v_s + h * kHeadDim + tid_in_warp * 4));
    }

    // Copy Gate [4096] BF16 across all 256 threads (16 BF16 = 2 uint4 per thread).
    const int tid = static_cast<int>(threadIdx.x);
    for (int i = tid; i < dims::kGateProjRows / 8; i += 256) {
        store_vec<uint4>(g_d + i * 8, load_vec<uint4>(g_s + i * 8));
    }
}

__global__ __launch_bounds__(256) void qk_norm_rope_inplace_kernel(
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    const std::int32_t* __restrict__ positions,
    bool apply_rope,
    float rope_theta,
    float rms_eps) {
    const int t    = static_cast<int>(blockIdx.x);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int pos  = positions[t];

    __nv_bfloat16* q_row = q + static_cast<std::int64_t>(t) * dims::kQProjRows;
    __nv_bfloat16* k_row = k + static_cast<std::int64_t>(t) * dims::kKvProjRows;
    for (int h = warp; h < kQHeads; h += 8) {
        head_qk_norm_neox_rope(q_row + h * kHeadDim, q_row + h * kHeadDim,
                               lane, pos, apply_rope, rope_theta, rms_eps);
    }
    if (warp < kKvHeads) {
        head_qk_norm_neox_rope(k_row + warp * kHeadDim, k_row + warp * kHeadDim,
                               lane, pos, apply_rope, rope_theta, rms_eps);
    }
}

// Write one 128-dim head of K and V into paged Global KV pool (NVFP4, FP8, or BF16).
__device__ __forceinline__ void write_global_kv_head(
    const __nv_bfloat16* __restrict__ k_head,
    const __nv_bfloat16* __restrict__ v_head,
    const GlobalKvPoolView& pool,
    std::int32_t global_layer,
    std::int32_t phys_page,
    std::int32_t page_off,
    std::int32_t kv_head,
    int lane) {
    // Base index in [num_pages][13][64][2]:
    const std::int64_t head_slot =
        (((static_cast<std::int64_t>(phys_page) * dims::kGlobalLayers + global_layer) *
          kKvPageSize + page_off) * kKvHeads + kv_head);

    if (pool.storage == KvCacheStorage::Nvfp4) {
        // 8 groups of 16 elements -> lanes 0..7 each quantize one group of K and one group of V.
        if (lane < 8) {
            const int g = lane;
            {
                const uint4 lo = load_vec<uint4>(k_head + g * 16);
                const uint4 hi = load_vec<uint4>(k_head + g * 16 + 8);
                const std::uint32_t xb[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
                float2 vals[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) vals[i] = bf16x2_to_float2(xb[i]);
                const auto q = quantize_kv_nvfp4_group16(vals);
                store_vec<uint2>(pool.k_codes + head_slot * 64 + g * 8,
                                 make_uint2(q.codes_lo, q.codes_hi));
                pool.k_scales[head_slot * 8 + g] = q.scale;
            }
            {
                const uint4 lo = load_vec<uint4>(v_head + g * 16);
                const uint4 hi = load_vec<uint4>(v_head + g * 16 + 8);
                const std::uint32_t xb[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
                float2 vals[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) vals[i] = bf16x2_to_float2(xb[i]);
                const auto q = quantize_kv_nvfp4_group16(vals);
                store_vec<uint2>(pool.v_codes + head_slot * 64 + g * 8,
                                 make_uint2(q.codes_lo, q.codes_hi));
                pool.v_scales[head_slot * 8 + g] = q.scale;
            }
        }
    } else if (pool.storage == KvCacheStorage::Fp8) {
        // 32 lanes -> 4 elements per lane.
        const int d = lane * 4;
        std::uint8_t* kd = pool.k_fp8 + head_slot * kHeadDim + d;
        std::uint8_t* vd = pool.v_fp8 + head_slot * kHeadDim + d;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            kd[i] = __nv_cvt_float_to_fp8(__bfloat162float(k_head[d + i]), __NV_SATFINITE, __NV_E4M3);
            vd[i] = __nv_cvt_float_to_fp8(__bfloat162float(v_head[d + i]), __NV_SATFINITE, __NV_E4M3);
        }
    } else {
        // BF16: 32 lanes -> 4 BF16 (uint2) per lane.
        const int d = lane * 4;
        store_vec<uint2>(pool.k_bf16 + head_slot * kHeadDim + d, load_vec<uint2>(k_head + d));
        store_vec<uint2>(pool.v_bf16 + head_slot * kHeadDim + d, load_vec<uint2>(v_head + d));
    }
}

__global__ __launch_bounds__(64) void swa_kv_append_kernel(
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ active_slots,
    SwaKvPoolView pool,
    std::int32_t swa_layer) {
    const int t    = static_cast<int>(blockIdx.x);
    const int h    = static_cast<int>(threadIdx.x) >> 5;  // 0..1
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int pos  = positions[t];
    const int slot = active_slots ? active_slots[t] : 0;
    const int ring = pos & kSwaMask;

    const std::int64_t dst_head =
        (((static_cast<std::int64_t>(slot) * dims::kSwaLayers + swa_layer) * kSwaWin + ring) *
         kKvHeads + h) * kHeadDim;
    const std::int64_t src_head = (static_cast<std::int64_t>(t) * kKvHeads + h) * kHeadDim;
    const int d                 = lane * 4;
    store_vec<uint2>(pool.k_ring + dst_head + d, load_vec<uint2>(k + src_head + d));
    store_vec<uint2>(pool.v_ring + dst_head + d, load_vec<uint2>(v + src_head + d));
}

__global__ __launch_bounds__(64) void global_kv_append_kernel(
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ active_slots,
    const std::int32_t* __restrict__ block_tables,
    std::int32_t block_table_stride,
    GlobalKvPoolView pool,
    std::int32_t global_layer) {
    const int t    = static_cast<int>(blockIdx.x);
    const int h    = static_cast<int>(threadIdx.x) >> 5;  // 0..1
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int pos  = positions[t];
    const int slot = active_slots ? active_slots[t] : 0;
    const int page = block_tables[static_cast<std::int64_t>(slot) * block_table_stride + (pos >> kKvPageShift)];
    const int poff = pos & kKvPageMask;

    const std::int64_t src_head = (static_cast<std::int64_t>(t) * kKvHeads + h) * kHeadDim;
    write_global_kv_head(k + src_head, v + src_head, pool, global_layer, page, poff, h, lane);
}

__global__ __launch_bounds__(64) void swa_kv_tree_commit_kernel(
    const __nv_bfloat16* __restrict__ tree_k,
    const __nv_bfloat16* __restrict__ tree_v,
    const SpecTreeCommit* __restrict__ commit,
    SwaKvPoolView pool,
    std::int32_t swa_layer) {
    const int step = static_cast<int>(blockIdx.x);
    if (step >= commit->count) return;
    const int node = commit->path_nodes[step];
    const int pos  = commit->pos0 + step;
    const int slot = commit->active_slot;
    const int ring = pos & kSwaMask;
    const int h    = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int d    = lane * 4;

    const std::int64_t dst_head =
        (((static_cast<std::int64_t>(slot) * dims::kSwaLayers + swa_layer) * kSwaWin + ring) *
         kKvHeads + h) * kHeadDim;
    const std::int64_t src_head = (static_cast<std::int64_t>(node) * kKvHeads + h) * kHeadDim;
    store_vec<uint2>(pool.k_ring + dst_head + d, load_vec<uint2>(tree_k + src_head + d));
    store_vec<uint2>(pool.v_ring + dst_head + d, load_vec<uint2>(tree_v + src_head + d));
}

__global__ __launch_bounds__(64) void global_kv_tree_commit_kernel(
    const __nv_bfloat16* __restrict__ tree_k,
    const __nv_bfloat16* __restrict__ tree_v,
    const SpecTreeCommit* __restrict__ commit,
    const std::int32_t* __restrict__ block_tables,
    std::int32_t block_table_stride,
    GlobalKvPoolView pool,
    std::int32_t global_layer) {
    const int step = static_cast<int>(blockIdx.x);
    if (step >= commit->count) return;
    const int node = commit->path_nodes[step];
    const int pos  = commit->pos0 + step;
    const int slot = commit->active_slot;
    const int page = block_tables[static_cast<std::int64_t>(slot) * block_table_stride + (pos >> kKvPageShift)];
    const int poff = pos & kKvPageMask;
    const int h    = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;

    const std::int64_t src_head = (static_cast<std::int64_t>(node) * kKvHeads + h) * kHeadDim;
    write_global_kv_head(tree_k + src_head, tree_v + src_head, pool, global_layer, page, poff, h, lane);
}

}  // namespace

void qkvg_split_qk_norm_rope(const __nv_bfloat16* qkvg, const std::int32_t* positions,
                             __nv_bfloat16* q_out, __nv_bfloat16* k_out,
                             __nv_bfloat16* v_out, __nv_bfloat16* gate_out,
                             std::int32_t T, bool apply_rope, float rope_theta, float rms_eps,
                             cudaStream_t stream) {
    if (T <= 0) return;
    qkvg_split_qk_norm_rope_kernel<<<T, 256, 0, stream>>>(
        qkvg, positions, q_out, k_out, v_out, gate_out, apply_rope, rope_theta, rms_eps);
}

void qk_norm_rope_inplace(__nv_bfloat16* q, __nv_bfloat16* k,
                          const std::int32_t* positions, std::int32_t T,
                          bool apply_rope, float rope_theta, float rms_eps,
                          cudaStream_t stream) {
    if (T <= 0) return;
    qk_norm_rope_inplace_kernel<<<T, 256, 0, stream>>>(
        q, k, positions, apply_rope, rope_theta, rms_eps);
}

void swa_kv_append(const __nv_bfloat16* k, const __nv_bfloat16* v,
                   const std::int32_t* positions, const std::int32_t* active_slots,
                   const SwaKvPoolView& pool, std::int32_t swa_layer,
                   std::int32_t T, cudaStream_t stream) {
    if (T <= 0) return;
    swa_kv_append_kernel<<<T, 64, 0, stream>>>(k, v, positions, active_slots, pool, swa_layer);
}

void global_kv_append(const __nv_bfloat16* k, const __nv_bfloat16* v,
                      const std::int32_t* positions, const std::int32_t* active_slots,
                      const std::int32_t* block_tables, std::int32_t block_table_stride,
                      const GlobalKvPoolView& pool, std::int32_t global_layer,
                      std::int32_t T, cudaStream_t stream) {
    if (T <= 0) return;
    global_kv_append_kernel<<<T, 64, 0, stream>>>(
        k, v, positions, active_slots, block_tables, block_table_stride, pool, global_layer);
}

void swa_kv_tree_commit(const __nv_bfloat16* tree_k, const __nv_bfloat16* tree_v,
                        const SpecTreeCommit* commit_dev, const SwaKvPoolView& pool,
                        std::int32_t swa_layer, cudaStream_t stream) {
    swa_kv_tree_commit_kernel<<<kSpecTreeMaxDepth, 64, 0, stream>>>(
        tree_k, tree_v, commit_dev, pool, swa_layer);
}

void global_kv_tree_commit(const __nv_bfloat16* tree_k, const __nv_bfloat16* tree_v,
                           const SpecTreeCommit* commit_dev,
                           const std::int32_t* block_tables, std::int32_t block_table_stride,
                           const GlobalKvPoolView& pool, std::int32_t global_layer,
                           cudaStream_t stream) {
    global_kv_tree_commit_kernel<<<kSpecTreeMaxDepth, 64, 0, stream>>>(
        tree_k, tree_v, commit_dev, block_tables, block_table_stride, pool, global_layer);
}

void swa_checkpoint_copy(const SwaKvPoolView& active_pool, std::int32_t active_slot,
                         const SwaKvPoolView& ckpt_pool, std::int32_t ckpt_slot,
                         bool active_to_ckpt, cudaStream_t stream) {
    const std::size_t half_bytes = dims::kSwaRingBytesPerSeq / 2u;  // K or V alone = 39 MiB
    const std::size_t elems      = half_bytes / sizeof(__nv_bfloat16);
    __nv_bfloat16* ak = active_pool.k_ring + static_cast<std::size_t>(active_slot) * elems;
    __nv_bfloat16* av = active_pool.v_ring + static_cast<std::size_t>(active_slot) * elems;
    __nv_bfloat16* ck = ckpt_pool.k_ring + static_cast<std::size_t>(ckpt_slot) * elems;
    __nv_bfloat16* cv = ckpt_pool.v_ring + static_cast<std::size_t>(ckpt_slot) * elems;
    if (active_to_ckpt) {
        cudaMemcpyAsync(ck, ak, half_bytes, cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(cv, av, half_bytes, cudaMemcpyDeviceToDevice, stream);
    } else {
        cudaMemcpyAsync(ak, ck, half_bytes, cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(av, cv, half_bytes, cudaMemcpyDeviceToDevice, stream);
    }
}

}  // namespace glimmerengine::kernels
