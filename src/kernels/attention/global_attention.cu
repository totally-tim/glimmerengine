// Muse Glimmer 1.5 Global NoPE Paged Attention (13 layers, Hq=32, Hkv=2, D=128, GQA=16).
// Supports QAT-native unit-scale NVFP4 KV (3.66 KiB/tok), FP8 KV (6.5 KiB/tok), and BF16 KV (13 KiB/tok).
// Split-KV for small T / long context (saturates 170 SMs on RTX 5090 up to 1M context) + fused sigmoid gate.
#include "kernels/attention/attention.h"

#include "kernels/common/memory.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/nvfp4_codec.cuh"
#include "kernels/common/warp.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math_constants.h>

#include <cmath>
#include <cstdint>

namespace glimmerengine::kernels {
namespace {

constexpr int kHeadDim = dims::kHeadDim;  // 128
constexpr int kQHeads  = dims::kQHeads;   // 32
constexpr int kKvHeads = dims::kKvHeads;  // 2
constexpr int kGqa     = dims::kGqaGroup; // 16
constexpr int kTileK   = 32;              // keys staged in SMEM per tile

// Cooperatively decode up to tile_len paged K/V rows into BF16 SMEM [kTileK][128].
template <KvCacheStorage Storage>
__device__ __forceinline__ void load_global_kv_tile(
    const GlobalKvPoolView& pool,
    std::int32_t global_layer,
    const std::int32_t* __restrict__ block_table,
    int tile_start,
    int tile_len,
    int hkv,
    int tid,
    __nv_bfloat16 (&s_k)[kTileK][kHeadDim],
    __nv_bfloat16 (&s_v)[kTileK][kHeadDim]) {
    if constexpr (Storage == KvCacheStorage::Nvfp4) {
        // tile_len * 8 groups of 16 elements <= 256 tasks = <= 1 task/thread!
        const int total_groups = tile_len * 8;
        for (int idx = tid; idx < total_groups; idx += 256) {
            const int ki        = idx >> 3;
            const int g         = idx & 7;
            const int kpos      = tile_start + ki;
            const int phys_page = block_table[kpos >> kKvPageShift];
            const int poff      = kpos & kKvPageMask;
            const std::int64_t head_slot =
                (((static_cast<std::int64_t>(phys_page) * dims::kGlobalLayers + global_layer) *
                  kKvPageSize + poff) * kKvHeads + hkv);

            // Decode K group (16 E2M1 nibbles * E4M3 scale -> 16 BF16).
            {
                const uint2 kc   = load_vec<uint2>(pool.k_codes + head_slot * 64 + g * 8);
                const float ksc  = decode_e4m3_f32(pool.k_scales[head_slot * 8 + g]);
                const std::uint32_t kw[2] = {kc.x, kc.y};
                std::uint32_t out32[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const std::uint8_t b = static_cast<std::uint8_t>((kw[i >> 2] >> (8 * (i & 3))) & 0xFFu);
                    const float2 f       = decode_nvfp4_e2m1x2_f32(b);
                    const __nv_bfloat162 bv = __floats2bfloat162_rn(f.x * ksc, f.y * ksc);
                    out32[i]             = *reinterpret_cast<const std::uint32_t*>(&bv);
                }
                store_vec<uint4>(&s_k[ki][g * 16], make_uint4(out32[0], out32[1], out32[2], out32[3]));
                store_vec<uint4>(&s_k[ki][g * 16 + 8], make_uint4(out32[4], out32[5], out32[6], out32[7]));
            }
            // Decode V group.
            {
                const uint2 vc   = load_vec<uint2>(pool.v_codes + head_slot * 64 + g * 8);
                const float vsc  = decode_e4m3_f32(pool.v_scales[head_slot * 8 + g]);
                const std::uint32_t vw[2] = {vc.x, vc.y};
                std::uint32_t out32[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const std::uint8_t b = static_cast<std::uint8_t>((vw[i >> 2] >> (8 * (i & 3))) & 0xFFu);
                    const float2 f       = decode_nvfp4_e2m1x2_f32(b);
                    const __nv_bfloat162 bv = __floats2bfloat162_rn(f.x * vsc, f.y * vsc);
                    out32[i]             = *reinterpret_cast<const std::uint32_t*>(&bv);
                }
                store_vec<uint4>(&s_v[ki][g * 16], make_uint4(out32[0], out32[1], out32[2], out32[3]));
                store_vec<uint4>(&s_v[ki][g * 16 + 8], make_uint4(out32[4], out32[5], out32[6], out32[7]));
            }
        }
    } else if constexpr (Storage == KvCacheStorage::Fp8) {
        // tile_len * 16 chunks of 8 elements <= 512 tasks.
        for (int idx = tid; idx < tile_len * 16; idx += 256) {
            const int ki        = idx >> 4;
            const int c8        = (idx & 15) << 3;
            const int kpos      = tile_start + ki;
            const int phys_page = block_table[kpos >> kKvPageShift];
            const int poff      = kpos & kKvPageMask;
            const std::int64_t head_slot =
                (((static_cast<std::int64_t>(phys_page) * dims::kGlobalLayers + global_layer) *
                  kKvPageSize + poff) * kKvHeads + hkv);
            const std::uint8_t* kp = pool.k_fp8 + head_slot * kHeadDim + c8;
            const std::uint8_t* vp = pool.v_fp8 + head_slot * kHeadDim + c8;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                s_k[ki][c8 + i] = __float2bfloat16_rn(decode_e4m3_f32(kp[i]));
                s_v[ki][c8 + i] = __float2bfloat16_rn(decode_e4m3_f32(vp[i]));
            }
        }
    } else {
        // BF16 direct copy: tile_len * 16 uint4s.
        for (int idx = tid; idx < tile_len * 16; idx += 256) {
            const int ki        = idx >> 4;
            const int c8        = (idx & 15) << 3;
            const int kpos      = tile_start + ki;
            const int phys_page = block_table[kpos >> kKvPageShift];
            const int poff      = kpos & kKvPageMask;
            const std::int64_t head_slot =
                (((static_cast<std::int64_t>(phys_page) * dims::kGlobalLayers + global_layer) *
                  kKvPageSize + poff) * kKvHeads + hkv);
            store_vec<uint4>(&s_k[ki][c8], load_vec<uint4>(pool.k_bf16 + head_slot * kHeadDim + c8));
            store_vec<uint4>(&s_v[ki][c8], load_vec<uint4>(pool.v_bf16 + head_slot * kHeadDim + c8));
        }
    }
}

// =============================================================================
// 1. Split-KV Global Attention Kernel (handles both causal prefill/decode & tree verify!)
//    Grid: (T, kKvHeads, num_splits). When num_splits == 1, writes directly to `out` with gate!
// =============================================================================
template <KvCacheStorage Storage, bool TreeMode>
__global__ __launch_bounds__(256, 3) void global_attention_split_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ tree_k,
    const __nv_bfloat16* __restrict__ tree_v,
    const SpecTreeDesc* __restrict__ tree,
    const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ seq_slots,
    const std::int32_t* __restrict__ block_tables,
    std::int32_t block_table_stride,
    GlobalKvPoolView pool,
    std::int32_t global_layer,
    float attn_scale,
    std::int32_t num_splits,
    float* __restrict__ partial_acc,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    __nv_bfloat16* __restrict__ out) {
    __shared__ __align__(16) __nv_bfloat16 s_k[kTileK][kHeadDim];
    __shared__ __align__(16) __nv_bfloat16 s_v[kTileK][kHeadDim];

    const int t     = static_cast<int>(blockIdx.x);
    if constexpr (TreeMode) {
        if (t >= tree->num_nodes) return;
    }
    const int hkv   = static_cast<int>(blockIdx.y);
    const int split = static_cast<int>(blockIdx.z);
    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;

    const int slot = TreeMode ? tree->active_slot : (seq_slots ? seq_slots[t] : 0);
    const int k_total = TreeMode ? tree->pos0 : (positions[t] + 1);
    const std::int32_t* block_table =
        block_tables + static_cast<std::int64_t>(slot) * block_table_stride;

    const int qh0 = hkv * kGqa + warp * 2;
    const int qh1 = qh0 + 1;
    const int d0  = lane * 4;

    float q0[4], q1[4];
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m0 = -CUDART_INF_F, l0 = 0.0f;
    float m1 = -CUDART_INF_F, l1 = 0.0f;

    {
        const uint2 v0 = load_vec<uint2>(q + (static_cast<std::int64_t>(t) * kQHeads + qh0) * kHeadDim + d0);
        const uint2 v1 = load_vec<uint2>(q + (static_cast<std::int64_t>(t) * kQHeads + qh1) * kHeadDim + d0);
        const auto* b0 = reinterpret_cast<const __nv_bfloat16*>(&v0);
        const auto* b1 = reinterpret_cast<const __nv_bfloat16*>(&v1);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            q0[i] = __bfloat162float(b0[i]) * attn_scale;
            q1[i] = __bfloat162float(b1[i]) * attn_scale;
        }
    }

    auto attend_kv = [&](const __nv_bfloat16* kb, const __nv_bfloat16* vb) {
        float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float kf = __bfloat162float(kb[i]);
            s0 = fmaf(q0[i], kf, s0);
            s1 = fmaf(q1[i], kf, s1);
        }
        s0 = warp_sum(s0);
        s1 = warp_sum(s1);

        const float m0_new = fmaxf(m0, s0);
        const float a0     = expf(m0 - m0_new);
        const float p0     = expf(s0 - m0_new);
        l0 = l0 * a0 + p0;
        m0 = m0_new;

        const float m1_new = fmaxf(m1, s1);
        const float a1     = expf(m1 - m1_new);
        const float p1     = expf(s1 - m1_new);
        l1 = l1 * a1 + p1;
        m1 = m1_new;

#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float vf = __bfloat162float(vb[i]);
            acc0[i] = fmaf(p0, vf, acc0[i] * a0);
            acc1[i] = fmaf(p1, vf, acc1[i] * a1);
        }
    };

    // Partition committed keys [0 .. k_total) across num_splits along 32-key tile boundaries.
    const int n_tiles   = (k_total + kTileK - 1) / kTileK;
    const int t_begin   = (n_tiles * split) / num_splits;
    const int t_end     = (n_tiles * (split + 1)) / num_splits;
    const int k_beg     = t_begin * kTileK;
    const int k_end     = min(t_end * kTileK, k_total);

    for (int tile_start = k_beg; tile_start < k_end; tile_start += kTileK) {
        const int tile_len = min(kTileK, k_end - tile_start);
        load_global_kv_tile<Storage>(pool, global_layer, block_table, tile_start, tile_len,
                                     hkv, tid, s_k, s_v);
        __syncthreads();
        for (int ki = 0; ki < tile_len; ++ki) {
            const uint2 kv = load_vec<uint2>(&s_k[ki][d0]);
            const uint2 vv = load_vec<uint2>(&s_v[ki][d0]);
            attend_kv(reinterpret_cast<const __nv_bfloat16*>(&kv),
                      reinterpret_cast<const __nv_bfloat16*>(&vv));
        }
        __syncthreads();
    }

    // In TreeMode, split 0 also attends to tree ancestor nodes in tree_k/tree_v.
    if constexpr (TreeMode) {
        if (split == 0) {
            const int M = tree->num_nodes;
            const std::uint32_t amask = tree->ancestor_mask[t];
            for (int idx = tid; idx < M * (kHeadDim / 8); idx += 256) {
                const int ni = idx >> 4;
                const int c8 = (idx & 15) << 3;
                const std::int64_t off = (static_cast<std::int64_t>(ni) * kKvHeads + hkv) * kHeadDim + c8;
                store_vec<uint4>(&s_k[ni][c8], load_vec<uint4>(tree_k + off));
                store_vec<uint4>(&s_v[ni][c8], load_vec<uint4>(tree_v + off));
            }
            __syncthreads();
            for (int ni = 0; ni < M; ++ni) {
                if ((amask & (1u << static_cast<unsigned>(ni))) == 0u) continue;
                const uint2 kv = load_vec<uint2>(&s_k[ni][d0]);
                const uint2 vv = load_vec<uint2>(&s_v[ni][d0]);
                attend_kv(reinterpret_cast<const __nv_bfloat16*>(&kv),
                          reinterpret_cast<const __nv_bfloat16*>(&vv));
            }
        }
    }

    if (num_splits == 1) {
        const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        const uint2 gv0    = load_vec<uint2>(gate + (static_cast<std::int64_t>(t) * kQHeads + qh0) * kHeadDim + d0);
        const uint2 gv1    = load_vec<uint2>(gate + (static_cast<std::int64_t>(t) * kQHeads + qh1) * kHeadDim + d0);
        const auto* gb0    = reinterpret_cast<const __nv_bfloat16*>(&gv0);
        const auto* gb1    = reinterpret_cast<const __nv_bfloat16*>(&gv1);
        __nv_bfloat16 r0[4], r1[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float sig0 = 1.0f / (1.0f + expf(-__bfloat162float(gb0[i])));
            const float sig1 = 1.0f / (1.0f + expf(-__bfloat162float(gb1[i])));
            r0[i]            = __float2bfloat16_rn((acc0[i] * inv_l0) * sig0);
            r1[i]            = __float2bfloat16_rn((acc1[i] * inv_l1) * sig1);
        }
        store_vec<uint2>(out + (static_cast<std::int64_t>(t) * kQHeads + qh0) * kHeadDim + d0,
                         *reinterpret_cast<const uint2*>(r0));
        store_vec<uint2>(out + (static_cast<std::int64_t>(t) * kQHeads + qh1) * kHeadDim + d0,
                         *reinterpret_cast<const uint2*>(r1));
        return;
    }

    // Write split partials for merge kernel.
    const std::int64_t row0 = static_cast<std::int64_t>(t) * kQHeads + qh0;
    const std::int64_t row1 = row0 + 1;
    const std::int64_t p0_i = row0 * num_splits + split;
    const std::int64_t p1_i = row1 * num_splits + split;
    if (lane == 0) {
        partial_m[p0_i] = m0;
        partial_l[p0_i] = l0;
        partial_m[p1_i] = m1;
        partial_l[p1_i] = l1;
    }
    store_vec<float4>(partial_acc + p0_i * kHeadDim + d0, make_float4(acc0[0], acc0[1], acc0[2], acc0[3]));
    store_vec<float4>(partial_acc + p1_i * kHeadDim + d0, make_float4(acc1[0], acc1[1], acc1[2], acc1[3]));
}

// Merge Split-KV partials + fuse gated sigmoid multiply into BF16 out[T, 32, 128].
__global__ __launch_bounds__(128) void global_split_merge_kernel(
    const float* __restrict__ partial_acc,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    std::int32_t num_splits) {
    const int row = static_cast<int>(blockIdx.x);  // t * 32 + qh
    const int d   = static_cast<int>(threadIdx.x); // 0..127

    const std::int64_t base = static_cast<std::int64_t>(row) * num_splits;

    float m_max = -CUDART_INF_F;
    for (int s = 0; s < num_splits; ++s) {
        m_max = fmaxf(m_max, partial_m[base + s]);
    }

    float l_sum = 0.0f;
    float acc   = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const float ls = partial_l[base + s];
        if (ls <= 0.0f) continue;
        const float w = expf(partial_m[base + s] - m_max);
        l_sum += ls * w;
        acc   += partial_acc[(base + s) * kHeadDim + d] * w;
    }

    const float val = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
    const float g   = __bfloat162float(gate[static_cast<std::int64_t>(row) * kHeadDim + d]);
    const float sig = 1.0f / (1.0f + expf(-g));
    out[static_cast<std::int64_t>(row) * kHeadDim + d] = __float2bfloat16_rn(val * sig);
}

int choose_num_splits(std::int32_t T, std::int32_t max_kv_len, std::int32_t max_splits) {
    if (T >= 64 || max_kv_len <= 256) return 1;
    // Aim for >= 128 CTAs across 170 SMs on RTX 5090 while keeping >= 128 keys per split.
    const int by_len = max(1, max_kv_len / 128);
    const int target = max(1, 170 / max(1, T * kKvHeads));
    return min(max_splits, min(by_len, target));
}

template <bool TreeMode>
void launch_global_attention(const __nv_bfloat16* q, const __nv_bfloat16* gate,
                             const __nv_bfloat16* tree_k, const __nv_bfloat16* tree_v,
                             const SpecTreeDesc* tree_dev,
                             const std::int32_t* positions, const std::int32_t* seq_slots,
                             const std::int32_t* block_tables, std::int32_t block_table_stride,
                             const GlobalKvPoolView& pool, std::int32_t global_layer,
                             std::int32_t T, std::int32_t max_kv_len, float attn_scale,
                             const AttnSplitWorkspace& ws, __nv_bfloat16* out,
                             cudaStream_t stream) {
    if (T <= 0) return;
    const int num_splits =
        (ws.partial_acc && ws.partial_m && ws.partial_l)
            ? choose_num_splits(T, max_kv_len, ws.max_splits)
            : 1;
    const dim3 grid(T, kKvHeads, num_splits);

    switch (pool.storage) {
    case KvCacheStorage::Nvfp4:
        global_attention_split_kernel<KvCacheStorage::Nvfp4, TreeMode><<<grid, 256, 0, stream>>>(
            q, gate, tree_k, tree_v, tree_dev, positions, seq_slots, block_tables, block_table_stride,
            pool, global_layer, attn_scale, num_splits, ws.partial_acc, ws.partial_m, ws.partial_l, out);
        break;
    case KvCacheStorage::Fp8:
        global_attention_split_kernel<KvCacheStorage::Fp8, TreeMode><<<grid, 256, 0, stream>>>(
            q, gate, tree_k, tree_v, tree_dev, positions, seq_slots, block_tables, block_table_stride,
            pool, global_layer, attn_scale, num_splits, ws.partial_acc, ws.partial_m, ws.partial_l, out);
        break;
    case KvCacheStorage::BF16:
        global_attention_split_kernel<KvCacheStorage::BF16, TreeMode><<<grid, 256, 0, stream>>>(
            q, gate, tree_k, tree_v, tree_dev, positions, seq_slots, block_tables, block_table_stride,
            pool, global_layer, attn_scale, num_splits, ws.partial_acc, ws.partial_m, ws.partial_l, out);
        break;
    }

    if (num_splits > 1) {
        global_split_merge_kernel<<<T * kQHeads, kHeadDim, 0, stream>>>(
            ws.partial_acc, ws.partial_m, ws.partial_l, gate, out, num_splits);
    }
}

}  // namespace

// Cooperatively decode up to tile_len paged K/V rows into BF16 SMEM [kTileK][Stride].
template <KvCacheStorage Storage, int Stride, int Threads>
__device__ __forceinline__ void load_global_kv_tile_strided(
    const GlobalKvPoolView& pool,
    std::int32_t global_layer,
    const std::int32_t* __restrict__ block_table,
    int tile_start,
    int tile_len,
    int hkv,
    int tid,
    __nv_bfloat16 (&s_k)[kTileK][Stride],
    __nv_bfloat16 (&s_v)[kTileK][Stride]) {
    if constexpr (Storage == KvCacheStorage::Nvfp4) {
        const int total_groups = kTileK * 8;
        for (int idx = tid; idx < total_groups; idx += Threads) {
            const int ki = idx >> 3;
            const int g  = idx & 7;
            if (ki >= tile_len) {
                store_vec<uint4>(&s_k[ki][g * 16], make_uint4(0u, 0u, 0u, 0u));
                store_vec<uint4>(&s_k[ki][g * 16 + 8], make_uint4(0u, 0u, 0u, 0u));
                store_vec<uint4>(&s_v[ki][g * 16], make_uint4(0u, 0u, 0u, 0u));
                store_vec<uint4>(&s_v[ki][g * 16 + 8], make_uint4(0u, 0u, 0u, 0u));
                continue;
            }
            const int kpos      = tile_start + ki;
            const int phys_page = block_table[kpos >> kKvPageShift];
            const int poff      = kpos & kKvPageMask;
            const std::int64_t head_slot =
                (((static_cast<std::int64_t>(phys_page) * dims::kGlobalLayers + global_layer) *
                  kKvPageSize + poff) * kKvHeads + hkv);
            {
                const uint2 kc   = load_vec<uint2>(pool.k_codes + head_slot * 64 + g * 8);
                const float ksc  = decode_e4m3_f32(pool.k_scales[head_slot * 8 + g]);
                const std::uint32_t kw[2] = {kc.x, kc.y};
                std::uint32_t out32[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const std::uint8_t b = static_cast<std::uint8_t>((kw[i >> 2] >> (8 * (i & 3))) & 0xFFu);
                    const float2 f       = decode_nvfp4_e2m1x2_f32(b);
                    const __nv_bfloat162 bv = __floats2bfloat162_rn(f.x * ksc, f.y * ksc);
                    out32[i]             = *reinterpret_cast<const std::uint32_t*>(&bv);
                }
                store_vec<uint4>(&s_k[ki][g * 16], make_uint4(out32[0], out32[1], out32[2], out32[3]));
                store_vec<uint4>(&s_k[ki][g * 16 + 8], make_uint4(out32[4], out32[5], out32[6], out32[7]));
            }
            {
                const uint2 vc   = load_vec<uint2>(pool.v_codes + head_slot * 64 + g * 8);
                const float vsc  = decode_e4m3_f32(pool.v_scales[head_slot * 8 + g]);
                const std::uint32_t vw[2] = {vc.x, vc.y};
                std::uint32_t out32[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const std::uint8_t b = static_cast<std::uint8_t>((vw[i >> 2] >> (8 * (i & 3))) & 0xFFu);
                    const float2 f       = decode_nvfp4_e2m1x2_f32(b);
                    const __nv_bfloat162 bv = __floats2bfloat162_rn(f.x * vsc, f.y * vsc);
                    out32[i]             = *reinterpret_cast<const std::uint32_t*>(&bv);
                }
                store_vec<uint4>(&s_v[ki][g * 16], make_uint4(out32[0], out32[1], out32[2], out32[3]));
                store_vec<uint4>(&s_v[ki][g * 16 + 8], make_uint4(out32[4], out32[5], out32[6], out32[7]));
            }
        }
    } else if constexpr (Storage == KvCacheStorage::Fp8) {
        for (int idx = tid; idx < kTileK * 16; idx += Threads) {
            const int ki = idx >> 4;
            const int c8 = (idx & 15) << 3;
            if (ki >= tile_len) {
                store_vec<uint4>(&s_k[ki][c8], make_uint4(0u, 0u, 0u, 0u));
                store_vec<uint4>(&s_v[ki][c8], make_uint4(0u, 0u, 0u, 0u));
                continue;
            }
            const int kpos      = tile_start + ki;
            const int phys_page = block_table[kpos >> kKvPageShift];
            const int poff      = kpos & kKvPageMask;
            const std::int64_t head_slot =
                (((static_cast<std::int64_t>(phys_page) * dims::kGlobalLayers + global_layer) *
                  kKvPageSize + poff) * kKvHeads + hkv);
            const std::uint8_t* kp = pool.k_fp8 + head_slot * kHeadDim + c8;
            const std::uint8_t* vp = pool.v_fp8 + head_slot * kHeadDim + c8;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                s_k[ki][c8 + i] = __float2bfloat16_rn(decode_e4m3_f32(kp[i]));
                s_v[ki][c8 + i] = __float2bfloat16_rn(decode_e4m3_f32(vp[i]));
            }
        }
    } else {
        for (int idx = tid; idx < kTileK * 16; idx += Threads) {
            const int ki = idx >> 4;
            const int c8 = (idx & 15) << 3;
            if (ki >= tile_len) {
                store_vec<uint4>(&s_k[ki][c8], make_uint4(0u, 0u, 0u, 0u));
                store_vec<uint4>(&s_v[ki][c8], make_uint4(0u, 0u, 0u, 0u));
                continue;
            }
            const int kpos      = tile_start + ki;
            const int phys_page = block_table[kpos >> kKvPageShift];
            const int poff      = kpos & kKvPageMask;
            const std::int64_t head_slot =
                (((static_cast<std::int64_t>(phys_page) * dims::kGlobalLayers + global_layer) *
                  kKvPageSize + poff) * kKvHeads + hkv);
            store_vec<uint4>(&s_k[ki][c8], load_vec<uint4>(pool.k_bf16 + head_slot * kHeadDim + c8));
            store_vec<uint4>(&s_v[ki][c8], load_vec<uint4>(pool.v_bf16 + head_slot * kHeadDim + c8));
        }
    }
}

// =============================================================================
// GQA-16 BF16 Tensor Core Global NoPE Prefill Attention (T >= 32, 100% BF16 lossless!)
// =============================================================================
template <KvCacheStorage Storage>
__global__ __launch_bounds__(128, 3) void global_attention_tc_prefill_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ seq_slots,
    const std::int32_t* __restrict__ block_tables,
    std::int32_t block_table_stride,
    GlobalKvPoolView pool,
    std::int32_t global_layer,
    std::int32_t T,
    float attn_scale,
    __nv_bfloat16* __restrict__ out) {
    constexpr int kStride = kHeadDim + 8;
    __shared__ __align__(16) __nv_bfloat16 s_k[kTileK][kStride];
    __shared__ __align__(16) __nv_bfloat16 s_v[kTileK][kStride];

    const int t_base  = static_cast<int>(blockIdx.x) * 4;
    const int hkv     = static_cast<int>(blockIdx.y);
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int t       = t_base + warp;
    const bool tok_ok = (t < T);

    const int slot   = seq_slots ? seq_slots[t_base] : 0;
    const int my_end = tok_ok ? (positions[t] + 1) : 0;
    const int t_last = min(T - 1, t_base + 3);
    const int u_end  = positions[t_last] + 1;
    const std::int32_t* block_table =
        block_tables + static_cast<std::int64_t>(slot) * block_table_stride;

    __nv_bfloat16* my_qs = (warp < 2) ? &s_k[warp * 16][0] : &s_v[(warp - 2) * 16][0];
    if (tok_ok) {
        const __nv_bfloat16* q_src =
            q + (static_cast<std::int64_t>(t) * kQHeads + hkv * kGqa) * kHeadDim;
        for (int idx = lane; idx < kGqa * (kHeadDim / 8); idx += 32) {
            const int r  = idx >> 4;
            const int c8 = (idx & 15) << 3;
            store_vec<uint4>(my_qs + r * kStride + c8, load_vec<uint4>(q_src + r * kHeadDim + c8));
        }
    }
    __syncthreads();

    const int a_mat = lane >> 3;
    const int a_r   = (lane & 7) + ((a_mat & 1) << 3);
    const int a_c   = (a_mat >> 1) * 8;
    const int b_r   = lane & 7;
    const int b_c   = ((lane >> 3) & 1) * 8;
    const int v_r   = lane & 15;
    const int cr    = lane >> 2;
    const int cc    = 2 * (lane & 3);

    unsigned qf[8][4];
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        ldmatrix_x4(qf[ks][0], qf[ks][1], qf[ks][2], qf[ks][3],
                    smem_addr(my_qs + a_r * kStride + ks * 16 + a_c));
    }
    __syncthreads();

    float acc[16][4];
#pragma unroll
    for (int dn = 0; dn < 16; ++dn) {
        acc[dn][0] = 0.0f; acc[dn][1] = 0.0f; acc[dn][2] = 0.0f; acc[dn][3] = 0.0f;
    }
    float m0 = -CUDART_INF_F, l0 = 0.0f;
    float m1 = -CUDART_INF_F, l1 = 0.0f;

    for (int tile_start = 0; tile_start < u_end; tile_start += kTileK) {
        const int tile_len = min(kTileK, u_end - tile_start);
        load_global_kv_tile_strided<Storage, kStride, 128>(
            pool, global_layer, block_table, tile_start, tile_len, hkv, tid, s_k, s_v);
        __syncthreads();

        if (tok_ok && tile_start < my_end) {
            float s[4][4] = {};
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
#pragma unroll
                for (int mn = 0; mn < 4; ++mn) {
                    unsigned bf0, bf1;
                    ldmatrix_x2(bf0, bf1, smem_addr(&s_k[mn * 8 + b_r][ks * 16 + b_c]));
                    mma_bf16(s[mn][0], s[mn][1], s[mn][2], s[mn][3],
                             qf[ks][0], qf[ks][1], qf[ks][2], qf[ks][3], bf0, bf1);
                }
            }

            float rm0 = m0, rm1 = m1;
#pragma unroll
            for (int mn = 0; mn < 4; ++mn) {
                const int k0   = tile_start + mn * 8 + cc;
                const int k1   = k0 + 1;
                const bool ok0 = (k0 < my_end);
                const bool ok1 = (k1 < my_end);
                s[mn][0]       = ok0 ? (s[mn][0] * attn_scale) : -CUDART_INF_F;
                s[mn][1]       = ok1 ? (s[mn][1] * attn_scale) : -CUDART_INF_F;
                s[mn][2]       = ok0 ? (s[mn][2] * attn_scale) : -CUDART_INF_F;
                s[mn][3]       = ok1 ? (s[mn][3] * attn_scale) : -CUDART_INF_F;
                rm0            = fmaxf(rm0, fmaxf(s[mn][0], s[mn][1]));
                rm1            = fmaxf(rm1, fmaxf(s[mn][2], s[mn][3]));
            }
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 2));

            const float alpha0 = (m0 > -1e30f) ? __expf(m0 - rm0) : 0.0f;
            const float alpha1 = (m1 > -1e30f) ? __expf(m1 - rm1) : 0.0f;
            l0 *= alpha0;
            l1 *= alpha1;
#pragma unroll
            for (int dn = 0; dn < 16; ++dn) {
                acc[dn][0] *= alpha0; acc[dn][1] *= alpha0;
                acc[dn][2] *= alpha1; acc[dn][3] *= alpha1;
            }

            unsigned pf[2][4];
            float psum0 = 0.0f, psum1 = 0.0f;
#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                const int m_a   = kh * 2;
                const int m_b   = m_a + 1;
                const float p00 = (s[m_a][0] > -1e30f) ? __expf(s[m_a][0] - rm0) : 0.0f;
                const float p01 = (s[m_a][1] > -1e30f) ? __expf(s[m_a][1] - rm0) : 0.0f;
                const float p10 = (s[m_a][2] > -1e30f) ? __expf(s[m_a][2] - rm1) : 0.0f;
                const float p11 = (s[m_a][3] > -1e30f) ? __expf(s[m_a][3] - rm1) : 0.0f;
                const float p20 = (s[m_b][0] > -1e30f) ? __expf(s[m_b][0] - rm0) : 0.0f;
                const float p21 = (s[m_b][1] > -1e30f) ? __expf(s[m_b][1] - rm0) : 0.0f;
                const float p30 = (s[m_b][2] > -1e30f) ? __expf(s[m_b][2] - rm1) : 0.0f;
                const float p31 = (s[m_b][3] > -1e30f) ? __expf(s[m_b][3] - rm1) : 0.0f;
                psum0 += (p00 + p01) + (p20 + p21);
                psum1 += (p10 + p11) + (p30 + p31);
                const __nv_bfloat162 b0 = __floats2bfloat162_rn(p00, p01);
                const __nv_bfloat162 b1 = __floats2bfloat162_rn(p10, p11);
                const __nv_bfloat162 b2 = __floats2bfloat162_rn(p20, p21);
                const __nv_bfloat162 b3 = __floats2bfloat162_rn(p30, p31);
                pf[kh][0] = *reinterpret_cast<const unsigned*>(&b0);
                pf[kh][1] = *reinterpret_cast<const unsigned*>(&b1);
                pf[kh][2] = *reinterpret_cast<const unsigned*>(&b2);
                pf[kh][3] = *reinterpret_cast<const unsigned*>(&b3);
            }
            psum0 += __shfl_xor_sync(0xFFFFFFFFu, psum0, 1);
            psum0 += __shfl_xor_sync(0xFFFFFFFFu, psum0, 2);
            psum1 += __shfl_xor_sync(0xFFFFFFFFu, psum1, 1);
            psum1 += __shfl_xor_sync(0xFFFFFFFFu, psum1, 2);
            l0 += psum0;
            l1 += psum1;
            m0 = rm0;
            m1 = rm1;

#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
#pragma unroll
                for (int dn = 0; dn < 16; ++dn) {
                    unsigned vf0, vf1;
                    ldmatrix_x2_t(vf0, vf1, smem_addr(&s_v[kh * 16 + v_r][dn * 8]));
                    mma_bf16(acc[dn][0], acc[dn][1], acc[dn][2], acc[dn][3],
                             pf[kh][0], pf[kh][1], pf[kh][2], pf[kh][3], vf0, vf1);
                }
            }
        }
        __syncthreads();
    }

    if (!tok_ok) return;
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const int qh0      = hkv * kGqa + cr;
    const int qh1      = qh0 + 8;
    const std::int64_t row0 = (static_cast<std::int64_t>(t) * kQHeads + qh0) * kHeadDim;
    const std::int64_t row1 = (static_cast<std::int64_t>(t) * kQHeads + qh1) * kHeadDim;

#pragma unroll
    for (int dn = 0; dn < 16; ++dn) {
        const int c0    = dn * 8 + cc;
        const int c1    = c0 + 1;
        const float g00 = __bfloat162float(gate[row0 + c0]);
        const float g01 = __bfloat162float(gate[row0 + c1]);
        const float g10 = __bfloat162float(gate[row1 + c0]);
        const float g11 = __bfloat162float(gate[row1 + c1]);
        out[row0 + c0]  = __float2bfloat16_rn((acc[dn][0] * inv_l0) / (1.0f + __expf(-g00)));
        out[row0 + c1]  = __float2bfloat16_rn((acc[dn][1] * inv_l0) / (1.0f + __expf(-g01)));
        out[row1 + c0]  = __float2bfloat16_rn((acc[dn][2] * inv_l1) / (1.0f + __expf(-g10)));
        out[row1 + c1]  = __float2bfloat16_rn((acc[dn][3] * inv_l1) / (1.0f + __expf(-g11)));
    }
}

void global_attention_forward(const __nv_bfloat16* q, const __nv_bfloat16* gate,
                              const std::int32_t* positions, const std::int32_t* seq_slots,
                              const std::int32_t* block_tables, std::int32_t block_table_stride,
                              const GlobalKvPoolView& pool, std::int32_t global_layer,
                              std::int32_t T, std::int32_t max_kv_len, float attn_scale,
                              const AttnSplitWorkspace& ws, __nv_bfloat16* out,
                              cudaStream_t stream) {
    if (T > dims::kMaxRunning) {
        const dim3 grid((T + 3) / 4, kKvHeads);
        switch (pool.storage) {
        case KvCacheStorage::Nvfp4:
            global_attention_tc_prefill_kernel<KvCacheStorage::Nvfp4><<<grid, 128, 0, stream>>>(
                q, gate, positions, seq_slots, block_tables, block_table_stride, pool, global_layer,
                T, attn_scale, out);
            return;
        case KvCacheStorage::Fp8:
            global_attention_tc_prefill_kernel<KvCacheStorage::Fp8><<<grid, 128, 0, stream>>>(
                q, gate, positions, seq_slots, block_tables, block_table_stride, pool, global_layer,
                T, attn_scale, out);
            return;
        case KvCacheStorage::BF16:
            global_attention_tc_prefill_kernel<KvCacheStorage::BF16><<<grid, 128, 0, stream>>>(
                q, gate, positions, seq_slots, block_tables, block_table_stride, pool, global_layer,
                T, attn_scale, out);
            return;
        }
    }
    launch_global_attention<false>(q, gate, nullptr, nullptr, nullptr, positions, seq_slots,
                                   block_tables, block_table_stride, pool, global_layer, T,
                                   max_kv_len, attn_scale, ws, out, stream);
}

void global_attention_tree_forward(const __nv_bfloat16* q, const __nv_bfloat16* gate,
                                   const __nv_bfloat16* tree_k, const __nv_bfloat16* tree_v,
                                   const SpecTreeDesc* tree_dev,
                                   const std::int32_t* block_tables, std::int32_t block_table_stride,
                                   const GlobalKvPoolView& pool, std::int32_t global_layer,
                                   std::int32_t M, std::int32_t max_kv_len, float attn_scale,
                                   const AttnSplitWorkspace& ws, __nv_bfloat16* out,
                                   cudaStream_t stream) {
    launch_global_attention<true>(q, gate, tree_k, tree_v, tree_dev, nullptr, nullptr,
                                  block_tables, block_table_stride, pool, global_layer, M,
                                  max_kv_len, attn_scale, ws, out, stream);
}

}  // namespace glimmerengine::kernels
