// Muse Glimmer 1.5 SWA-2048 Attention (39 layers, Hq=32, Hkv=2, D=128, GQA=16, fused sigmoid gate).
// Each CTA owns (token t, kv_head hkv) and processes all 16 GQA query heads simultaneously (16 warps
// or 8 warps x 2 heads -> 16x K/V DRAM reuse!). Online FP32 softmax + fused output * sigmoid(gate).
#include "kernels/attention/attention.h"

#include "kernels/common/memory.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/warp.cuh"

#include <cuda_bf16.h>
#include <math_constants.h>

#include <cmath>
#include <cstdint>

namespace glimmerengine::kernels {
namespace {

constexpr int kHeadDim = dims::kHeadDim;        // 128
constexpr int kQHeads  = dims::kQHeads;         // 32
constexpr int kKvHeads = dims::kKvHeads;        // 2
constexpr int kGqa     = dims::kGqaGroup;       // 16
constexpr int kSwaWin  = dims::kSlidingWindow;  // 2048
constexpr int kSwaMask = kSwaWin - 1;
constexpr int kTileK   = 32;                    // keys staged in SMEM per tile

// 8 warps = 256 threads per CTA; each warp owns 2 GQA query heads (total 16 Q heads sharing 1 KV head).
// SMEM: k_s[32][128] + v_s[32][128] BF16 = 16 KiB -> high occupancy!
__global__ __launch_bounds__(256, 3) void swa_attention_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ seq_slots,
    SwaKvPoolView pool,
    std::int32_t swa_layer,
    float attn_scale,
    __nv_bfloat16* __restrict__ out) {
    __shared__ __align__(16) __nv_bfloat16 s_k[kTileK][kHeadDim];
    __shared__ __align__(16) __nv_bfloat16 s_v[kTileK][kHeadDim];

    const int t    = static_cast<int>(blockIdx.x);
    const int hkv  = static_cast<int>(blockIdx.y);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;  // 0..7
    const int lane = tid & 31;  // 0..31 (4 dims/lane)

    const int pos   = positions[t];
    const int slot  = seq_slots ? seq_slots[t] : 0;
    const int k_beg = (pos >= kSwaWin) ? (pos - kSwaWin + 1) : 0;
    const int k_end = pos + 1;  // inclusive of pos

    const int qh0 = hkv * kGqa + warp * 2;
    const int qh1 = qh0 + 1;

    const __nv_bfloat16* q0_ptr = q + (static_cast<std::int64_t>(t) * kQHeads + qh0) * kHeadDim;
    const __nv_bfloat16* q1_ptr = q + (static_cast<std::int64_t>(t) * kQHeads + qh1) * kHeadDim;

    // Load 4 dims/lane for both query heads, pre-multiplied by attn_scale.
    float q0[4], q1[4];
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m0 = -CUDART_INF_F, l0 = 0.0f;
    float m1 = -CUDART_INF_F, l1 = 0.0f;

    const int d0 = lane * 4;
    {
        const uint2 v0 = load_vec<uint2>(q0_ptr + d0);
        const uint2 v1 = load_vec<uint2>(q1_ptr + d0);
        const auto* b0 = reinterpret_cast<const __nv_bfloat16*>(&v0);
        const auto* b1 = reinterpret_cast<const __nv_bfloat16*>(&v1);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            q0[i] = __bfloat162float(b0[i]) * attn_scale;
            q1[i] = __bfloat162float(b1[i]) * attn_scale;
        }
    }

    const std::int64_t layer_base =
        (static_cast<std::int64_t>(slot) * dims::kSwaLayers + swa_layer) * kSwaWin;

    for (int tile_start = k_beg; tile_start < k_end; tile_start += kTileK) {
        const int tile_len = min(kTileK, k_end - tile_start);

        // Cooperatively load tile_len keys & values into SMEM (256 threads; 32 keys * 16 uint4 = 512 uint4).
        for (int idx = tid; idx < tile_len * (kHeadDim / 8); idx += 256) {
            const int ki   = idx >> 4;
            const int c8   = (idx & 15) << 3;
            const int ring = (tile_start + ki) & kSwaMask;
            const std::int64_t off = ((layer_base + ring) * kKvHeads + hkv) * kHeadDim + c8;
            store_vec<uint4>(&s_k[ki][c8], load_vec<uint4>(pool.k_ring + off));
            store_vec<uint4>(&s_v[ki][c8], load_vec<uint4>(pool.v_ring + off));
        }
        __syncthreads();

        for (int ki = 0; ki < tile_len; ++ki) {
            const uint2 kv = load_vec<uint2>(&s_k[ki][d0]);
            const uint2 vv = load_vec<uint2>(&s_v[ki][d0]);
            const auto* kb = reinterpret_cast<const __nv_bfloat16*>(&kv);
            const auto* vb = reinterpret_cast<const __nv_bfloat16*>(&vv);

            float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float kf = __bfloat162float(kb[i]);
                s0 = fmaf(q0[i], kf, s0);
                s1 = fmaf(q1[i], kf, s1);
            }
            s0 = warp_sum(s0);
            s1 = warp_sum(s1);

            // Online softmax update for head 0.
            const float m0_new = fmaxf(m0, s0);
            const float a0     = expf(m0 - m0_new);
            const float p0     = expf(s0 - m0_new);
            l0                 = l0 * a0 + p0;
            m0                 = m0_new;

            // Online softmax update for head 1.
            const float m1_new = fmaxf(m1, s1);
            const float a1     = expf(m1 - m1_new);
            const float p1     = expf(s1 - m1_new);
            l1                 = l1 * a1 + p1;
            m1                 = m1_new;

#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float vf = __bfloat162float(vb[i]);
                acc0[i] = fmaf(p0, vf, acc0[i] * a0);
                acc1[i] = fmaf(p1, vf, acc1[i] * a1);
            }
        }
        __syncthreads();
    }

    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;

    const __nv_bfloat16* g0_ptr = gate + (static_cast<std::int64_t>(t) * kQHeads + qh0) * kHeadDim + d0;
    const __nv_bfloat16* g1_ptr = gate + (static_cast<std::int64_t>(t) * kQHeads + qh1) * kHeadDim + d0;
    __nv_bfloat16* o0_ptr       = out + (static_cast<std::int64_t>(t) * kQHeads + qh0) * kHeadDim + d0;
    __nv_bfloat16* o1_ptr       = out + (static_cast<std::int64_t>(t) * kQHeads + qh1) * kHeadDim + d0;

    const uint2 gv0 = load_vec<uint2>(g0_ptr);
    const uint2 gv1 = load_vec<uint2>(g1_ptr);
    const auto* gb0 = reinterpret_cast<const __nv_bfloat16*>(&gv0);
    const auto* gb1 = reinterpret_cast<const __nv_bfloat16*>(&gv1);

    __nv_bfloat16 r0[4], r1[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float sig0 = 1.0f / (1.0f + expf(-__bfloat162float(gb0[i])));
        const float sig1 = 1.0f / (1.0f + expf(-__bfloat162float(gb1[i])));
        r0[i]            = __float2bfloat16_rn((acc0[i] * inv_l0) * sig0);
        r1[i]            = __float2bfloat16_rn((acc1[i] * inv_l1) * sig1);
    }
    store_vec<uint2>(o0_ptr, *reinterpret_cast<const uint2*>(r0));
    store_vec<uint2>(o1_ptr, *reinterpret_cast<const uint2*>(r1));
}

// Tree-masked SWA-2048 verify attention for M <= 16 nodes.
__global__ __launch_bounds__(256, 3) void swa_attention_tree_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ tree_k,
    const __nv_bfloat16* __restrict__ tree_v,
    const SpecTreeDesc* __restrict__ tree,
    SwaKvPoolView pool,
    std::int32_t swa_layer,
    float attn_scale,
    __nv_bfloat16* __restrict__ out) {
    __shared__ __align__(16) __nv_bfloat16 s_k[kTileK][kHeadDim];
    __shared__ __align__(16) __nv_bfloat16 s_v[kTileK][kHeadDim];

    const int u    = static_cast<int>(blockIdx.x);
    if (u >= tree->num_nodes) return;
    const int hkv  = static_cast<int>(blockIdx.y);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int pos0     = tree->pos0;
    const int node_pos = pos0 + tree->depth[u];
    const int slot     = tree->active_slot;
    const int k_beg    = (node_pos >= kSwaWin) ? (node_pos - kSwaWin + 1) : 0;
    const int k_end    = pos0;  // committed prefix strictly before pos0
    const std::uint32_t amask = tree->ancestor_mask[u];

    const int qh0 = hkv * kGqa + warp * 2;
    const int qh1 = qh0 + 1;
    const int d0  = lane * 4;

    float q0[4], q1[4];
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m0 = -CUDART_INF_F, l0 = 0.0f;
    float m1 = -CUDART_INF_F, l1 = 0.0f;

    {
        const uint2 v0 = load_vec<uint2>(q + (static_cast<std::int64_t>(u) * kQHeads + qh0) * kHeadDim + d0);
        const uint2 v1 = load_vec<uint2>(q + (static_cast<std::int64_t>(u) * kQHeads + qh1) * kHeadDim + d0);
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

    const std::int64_t layer_base =
        (static_cast<std::int64_t>(slot) * dims::kSwaLayers + swa_layer) * kSwaWin;

    // 1. Committed SWA ring prefix [k_beg .. pos0).
    for (int tile_start = k_beg; tile_start < k_end; tile_start += kTileK) {
        const int tile_len = min(kTileK, k_end - tile_start);
        for (int idx = tid; idx < tile_len * (kHeadDim / 8); idx += 256) {
            const int ki   = idx >> 4;
            const int c8   = (idx & 15) << 3;
            const int ring = (tile_start + ki) & kSwaMask;
            const std::int64_t off = ((layer_base + ring) * kKvHeads + hkv) * kHeadDim + c8;
            store_vec<uint4>(&s_k[ki][c8], load_vec<uint4>(pool.k_ring + off));
            store_vec<uint4>(&s_v[ki][c8], load_vec<uint4>(pool.v_ring + off));
        }
        __syncthreads();
        for (int ki = 0; ki < tile_len; ++ki) {
            const uint2 kv = load_vec<uint2>(&s_k[ki][d0]);
            const uint2 vv = load_vec<uint2>(&s_v[ki][d0]);
            attend_kv(reinterpret_cast<const __nv_bfloat16*>(&kv),
                      reinterpret_cast<const __nv_bfloat16*>(&vv));
        }
        __syncthreads();
    }

    // 2. Tree ancestor nodes in [0 .. num_nodes).
    const int M = tree->num_nodes;
    for (int idx = tid; idx < M * (kHeadDim / 8); idx += 256) {
        const int ni   = idx >> 4;
        const int c8   = (idx & 15) << 3;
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

    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;

    const uint2 gv0 = load_vec<uint2>(gate + (static_cast<std::int64_t>(u) * kQHeads + qh0) * kHeadDim + d0);
    const uint2 gv1 = load_vec<uint2>(gate + (static_cast<std::int64_t>(u) * kQHeads + qh1) * kHeadDim + d0);
    const auto* gb0 = reinterpret_cast<const __nv_bfloat16*>(&gv0);
    const auto* gb1 = reinterpret_cast<const __nv_bfloat16*>(&gv1);

    __nv_bfloat16 r0[4], r1[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float sig0 = 1.0f / (1.0f + expf(-__bfloat162float(gb0[i])));
        const float sig1 = 1.0f / (1.0f + expf(-__bfloat162float(gb1[i])));
        r0[i]            = __float2bfloat16_rn((acc0[i] * inv_l0) * sig0);
        r1[i]            = __float2bfloat16_rn((acc1[i] * inv_l1) * sig1);
    }
    store_vec<uint2>(out + (static_cast<std::int64_t>(u) * kQHeads + qh0) * kHeadDim + d0,
                     *reinterpret_cast<const uint2*>(r0));
    store_vec<uint2>(out + (static_cast<std::int64_t>(u) * kQHeads + qh1) * kHeadDim + d0,
                     *reinterpret_cast<const uint2*>(r1));
}

// =============================================================================
// GQA-16 BF16 Tensor Core SWA-2048 Prefill Attention (T >= 16, 100% BF16 lossless!)
// 1 CTA = (4 consecutive tokens, 1 KV head), 4 warps = 128 threads (1 warp = 1 token x all 16 Q heads!).
// Output C of Q[16,128]@K[32,128]^T maps bit-exact to A of P[16,32]@V[32,128] -> zero SMEM round-trip!
// =============================================================================
__global__ __launch_bounds__(128, 3) void swa_attention_tc_prefill_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ seq_slots,
    SwaKvPoolView pool,
    std::int32_t swa_layer,
    std::int32_t T,
    float attn_scale,
    __nv_bfloat16* __restrict__ out) {
    constexpr int kStride = kHeadDim + 8;  // 136 BF16 (bank-conflict-free, 16B aligned)
    __shared__ __align__(16) __nv_bfloat16 s_k[kTileK][kStride];
    __shared__ __align__(16) __nv_bfloat16 s_v[kTileK][kStride];

    const int t_base = static_cast<int>(blockIdx.x) * 4;
    const int hkv    = static_cast<int>(blockIdx.y);
    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;  // 0..3 (1 token per warp!)
    const int lane   = tid & 31;
    const int t      = t_base + warp;
    const bool tok_ok = (t < T);

    const int slot = seq_slots ? seq_slots[t_base] : 0;
    const int pos  = tok_ok ? positions[t] : positions[t_base];
    const int my_beg = (pos >= kSwaWin) ? (pos - kSwaWin + 1) : 0;
    const int my_end = tok_ok ? (pos + 1) : 0;

    // Union key range across the 4 warps (positions are monotonic in a prefill chunk).
    const int t_last    = min(T - 1, t_base + 3);
    const int pos_first = positions[t_base];
    const int pos_last  = positions[t_last];
    const int union_beg = (pos_first >= kSwaWin) ? (pos_first - kSwaWin + 1) : 0;
    const int union_end = pos_last + 1;

    // Stage all 4 warps' Q[16, 128] through s_k/s_v ONCE at startup -> load into registers qf[8][4]!
    // s_k holds warps 0..1 (32 rows), s_v holds warps 2..3 (32 rows) -> ZERO extra SMEM!
    __nv_bfloat16* my_qs = (warp < 2) ? &s_k[warp * 16][0] : &s_v[(warp - 2) * 16][0];
    if (tok_ok) {
        const __nv_bfloat16* q_src =
            q + (static_cast<std::int64_t>(t) * kQHeads + hkv * kGqa) * kHeadDim;
        // 32 lanes copy 16 * 16 = 256 uint4 -> 8 uint4/lane.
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
    const int cr    = lane >> 2;        // 0..7 (Q head 0..7; +8 for Q head 8..15)
    const int cc    = 2 * (lane & 3);   // 0, 2, 4, 6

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

    const std::int64_t layer_base =
        (static_cast<std::int64_t>(slot) * dims::kSwaLayers + swa_layer) * kSwaWin;

    for (int tile_start = union_beg; tile_start < union_end; tile_start += kTileK) {
        const int tile_len = min(kTileK, union_end - tile_start);

        // 128 threads load tile_len K & V rows into s_k / s_v (zero-pad trailing rows).
        for (int idx = tid; idx < kTileK * (kHeadDim / 8); idx += 128) {
            const int ki = idx >> 4;
            const int c8 = (idx & 15) << 3;
            if (ki < tile_len) {
                const int ring = (tile_start + ki) & kSwaMask;
                const std::int64_t off = ((layer_base + ring) * kKvHeads + hkv) * kHeadDim + c8;
                store_vec<uint4>(&s_k[ki][c8], load_vec<uint4>(pool.k_ring + off));
                store_vec<uint4>(&s_v[ki][c8], load_vec<uint4>(pool.v_ring + off));
            } else {
                store_vec<uint4>(&s_k[ki][c8], make_uint4(0u, 0u, 0u, 0u));
                store_vec<uint4>(&s_v[ki][c8], make_uint4(0u, 0u, 0u, 0u));
            }
        }
        __syncthreads();

        if (tok_ok && tile_start < my_end && tile_start + tile_len > my_beg) {
            // 1. S[16, 32] = Q[16, 128] @ K[32, 128]^T via mma_bf16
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

            // 2. Mask + scale + exact 4-lane online softmax max
            float rm0 = m0, rm1 = m1;
#pragma unroll
            for (int mn = 0; mn < 4; ++mn) {
                const int k0   = tile_start + mn * 8 + cc;
                const int k1   = k0 + 1;
                const bool ok0 = (k0 >= my_beg && k0 < my_end);
                const bool ok1 = (k1 >= my_beg && k1 < my_end);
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

            // 3. O[16, 128] += P[16, 32] @ V[32, 128] via ldmatrix_x2_t + mma_bf16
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
        const int c0 = dn * 8 + cc;
        const int c1 = c0 + 1;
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

}  // namespace

void swa_attention_forward(const __nv_bfloat16* q, const __nv_bfloat16* gate,
                           const std::int32_t* positions, const std::int32_t* seq_slots,
                           const SwaKvPoolView& pool, std::int32_t swa_layer,
                           std::int32_t T, float attn_scale,
                           __nv_bfloat16* out, cudaStream_t stream) {
    if (T <= 0) return;
    // Use GQA-16 BF16 Tensor Core prefill kernel for single-sequence prefill chunks (T > kMaxRunning)!
    if (T > dims::kMaxRunning) {
        const dim3 grid((T + 3) / 4, kKvHeads);
        swa_attention_tc_prefill_kernel<<<grid, 128, 0, stream>>>(
            q, gate, positions, seq_slots, pool, swa_layer, T, attn_scale, out);
        return;
    }
    const dim3 grid(T, kKvHeads);
    swa_attention_kernel<<<grid, 256, 0, stream>>>(
        q, gate, positions, seq_slots, pool, swa_layer, attn_scale, out);
}

void swa_attention_tree_forward(const __nv_bfloat16* q, const __nv_bfloat16* gate,
                                const __nv_bfloat16* tree_k, const __nv_bfloat16* tree_v,
                                const SpecTreeDesc* tree_dev, const SwaKvPoolView& pool,
                                std::int32_t swa_layer, std::int32_t M, float attn_scale,
                                __nv_bfloat16* out, cudaStream_t stream) {
    if (M <= 0) return;
    const dim3 grid(M, kKvHeads);
    swa_attention_tree_kernel<<<grid, 256, 0, stream>>>(
        q, gate, tree_k, tree_v, tree_dev, pool, swa_layer, attn_scale, out);
}

}  // namespace glimmerengine::kernels
