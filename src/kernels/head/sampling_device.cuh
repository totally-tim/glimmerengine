// Adapted for glimmerengine from cinference/chonkengine sampling_device.cuh. See NOTICE.
// Extended cleanly to exact top-64 candidate tracking (Muse Glimmer 1.5 default top_k=64).
#pragma once

#include "kernels/common/score_id_order.cuh"
#include "kernels/head/head.h"
#include "kernels/head/sampling_workspace.h"

#include <climits>
#include <cstdint>
#include <math_constants.h>

namespace glimmerengine::kernels {

// Exact descending 32-lane bitonic warp sort.
__device__ __forceinline__ unsigned long long sampling_warp_sort32_desc(unsigned long long v,
                                                                        int lane) {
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

// Merge two descending sorted 32-element warp lists -> returns (top32, bot32) both descending!
__device__ __forceinline__ void sampling_warp_merge_split64(unsigned long long a,
                                                            unsigned long long b, int lane,
                                                            unsigned long long& hi32,
                                                            unsigned long long& lo32) {
    // Bitonic merge of descending `a` (0..31) and reversed `b` (ascending 0..31):
    const unsigned long long b_rev = __shfl_xor_sync(0xffffffffu, b, 31);
    hi32 = (a > b_rev) ? a : b_rev;
    lo32 = (a > b_rev) ? b_rev : a;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        const unsigned long long oh = __shfl_xor_sync(0xffffffffu, hi32, d);
        if ((hi32 < oh) != ((lane & d) != 0)) hi32 = oh;
        const unsigned long long ol = __shfl_xor_sync(0xffffffffu, lo32, d);
        if ((lo32 < ol) != ((lane & d) != 0)) lo32 = ol;
    }
}

// Merge a sorted top-64 state (hi32 = ranks 0..31, lo32 = ranks 32..63) with a sorted 32-list `in32`.
__device__ __forceinline__ void sampling_warp_merge_top64(unsigned long long& hi32,
                                                          unsigned long long& lo32,
                                                          unsigned long long in32, int lane) {
    // First merge `hi32` with `in32` -> new `hi32` (top 32) and overflow `mid32`.
    unsigned long long new_hi, mid32;
    sampling_warp_merge_split64(hi32, in32, lane, new_hi, mid32);
    // Then merge `lo32` with `mid32` -> new `lo32` (ranks 32..63).
    unsigned long long new_lo, discard;
    sampling_warp_merge_split64(lo32, mid32, lane, new_lo, discard);
    hi32 = new_hi;
    lo32 = new_lo;
}

__device__ __forceinline__ void sampling_warp_merge_top64_from32(unsigned long long& hi32,
                                                                 unsigned long long& lo32,
                                                                 unsigned long long in_key,
                                                                 int cap, int lane) {
    const unsigned long long thresh = (cap <= 32)
        ? __shfl_sync(0xffffffffu, hi32, cap - 1)
        : __shfl_sync(0xffffffffu, lo32, cap - 33);
    if (__ballot_sync(0xffffffffu, in_key > thresh) == 0u) return;
    const unsigned long long sorted_in = sampling_warp_sort32_desc(in_key, lane);
    sampling_warp_merge_top64(hi32, lo32, sorted_in, lane);
}

__device__ inline unsigned long long sampling_block_max_key(unsigned long long key,
                                                            unsigned long long* warp_keys) {
    constexpr unsigned int kMask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        const unsigned long long other = __shfl_down_sync(kMask, key, offset);
        if (other > key) key = other;
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) warp_keys[warp] = key;
    __syncthreads();
    key = (warp == 0 && lane < (blockDim.x >> 5)) ? warp_keys[lane] : 0ull;
    if (warp == 0) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            const unsigned long long other = __shfl_down_sync(kMask, key, offset);
            if (other > key) key = other;
        }
    }
    return key;
}

__host__ __device__ __forceinline__ unsigned long long sampling_splitmix64(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

__host__ __device__ __forceinline__ float sampling_uniform(unsigned long long seed, int position,
                                                           int purpose, unsigned int sub) {
    unsigned long long key = seed;
    key = sampling_splitmix64(
        key ^ (static_cast<unsigned long long>(static_cast<unsigned int>(position)) *
               0xD1B54A32D192ED03ull));
    key = sampling_splitmix64(
        key ^ (static_cast<unsigned long long>(static_cast<unsigned int>(purpose)) << 21) ^
        (static_cast<unsigned long long>(sub) * 0x2545F4914F6CDD1Dull));
    const unsigned int bits = static_cast<unsigned int>(key >> 40);
    return static_cast<float>(bits) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ int sampling_candidate_cap(const SamplingConfig& cfg,
                                                      std::int32_t vocab) {
    int cap = kSamplerCandidateCap;
    if (cfg.top_k > 0 && cfg.top_k < cap) cap = cfg.top_k;
    if (vocab < cap) cap = vocab;
    return cap;
}

__device__ __forceinline__ int sampling_partial_offset(int col, int tile, int j) {
    return (col * kSamplerMaxTiles + tile) * kSamplerCandidateCap + j;
}

__device__ __forceinline__ int sampling_dist_offset(int col, int j) {
    return col * kSamplerCandidateCap + j;
}

__host__ __device__ inline float apply_token_penalties(float x, const SamplingConfig& cfg, int count) {
    if (count != 0 && cfg.repetition_penalty != 1.0f) {
        x = (x < 0.0f) ? (x * cfg.repetition_penalty) : (x / cfg.repetition_penalty);
    }
    const int generated = count & ~kPromptSeen;
    if (generated > 0) {
        x -= cfg.frequency_penalty * static_cast<float>(generated);
        x -= cfg.presence_penalty;
    }
    return x;
}

__device__ __forceinline__ bool target_token_allowed(const SamplingTokenFilter& f, int id) {
    if (!f.size) return true;
    const int* ids = f.ids_device ? f.ids_device : f.ids_inline;
    for (int i = 0; i < f.size; ++i) {
        if (ids[i] == id) return !f.exclude;
    }
    return f.exclude;
}

__device__ __forceinline__ float sampling_adjusted_logit(float raw, int v, const SamplingConfig& c,
                                                         const std::int32_t* overlay = nullptr,
                                                         int overlay_len = 0) {
    if (!c.uses_token_counts()) return raw;
    int cnt = c.token_counts != nullptr ? c.token_counts[v] : 0;
    for (int j = 0; j < overlay_len; ++j) {
        if (overlay[j] == v) ++cnt;
    }
    return apply_token_penalties(raw, c, cnt);
}

__device__ inline int sampling_support(const SamplingConfig& cfg, const float* cand_val,
                                       int n, float* prob) {
    const float m = cand_val[0];
    for (int j = 0; j < n; ++j) {
        prob[j] = __expf((cand_val[j] - m) / cfg.temperature);
    }
    const float e0           = prob[0];
    const float min_p_thresh = (cfg.min_p > 0.0f) ? cfg.min_p * e0 : -1.0f;
    int n_minp               = 0;
    float surv_sum           = 0.0f;
    for (int j = 0; j < n; ++j) {
        if (min_p_thresh >= 0.0f && prob[j] < min_p_thresh) break;
        surv_sum += prob[j];
        n_minp = j + 1;
    }
    if (n_minp < 1) {
        n_minp   = 1;
        surv_sum = prob[0];
    }
    int support = n_minp;
    if (cfg.top_p < 1.0f) {
        const float top_p_target = cfg.top_p * surv_sum;
        float cum                = 0.0f;
        support                  = 0;
        for (int j = 0; j < n_minp; ++j) {
            cum += prob[j];
            support = j + 1;
            if (cum >= top_p_target) break;
        }
        if (support < 1) support = 1;
    }
    float ssum = 0.0f;
    for (int j = 0; j < support; ++j) ssum += prob[j];
    const float inv = 1.0f / ssum;
    for (int j = 0; j < support; ++j) prob[j] *= inv;
    while (support > 1 && prob[support - 1] == 0.0f) --support;
    return support;
}

__device__ __forceinline__ int sampling_pick_from_support(const int* cand_idx, const float* prob,
                                                          int n, int exclude, float u) {
    float mass = 0.0f;
    for (int j = 0; j < n; ++j) {
        if (cand_idx[j] == exclude) continue;
        mass += prob[j];
    }
    if (mass <= 0.0f) return cand_idx[0];
    const float goal = u * mass;
    float acc        = 0.0f;
    int picked       = cand_idx[0];
    for (int j = 0; j < n; ++j) {
        if (cand_idx[j] == exclude) continue;
        acc += prob[j];
        picked = cand_idx[j];
        if (goal < acc) return picked;
    }
    return picked;
}

__device__ __forceinline__ int sampling_pick_residual(const int* cand_idx, const float* prob, int n,
                                                      const std::int32_t* q_idx, const float* q_prob,
                                                      int q_n, float u) {
    float residual[kSamplerCandidateCap];
    float mass = 0.0f;
    for (int j = 0; j < n; ++j) {
        float q = 0.0f;
        for (int t = 0; t < q_n; ++t) {
            if (q_idx[t] == cand_idx[j]) {
                q = q_prob[t];
                break;
            }
        }
        residual[j] = (prob[j] > q) ? (prob[j] - q) : 0.0f;
        mass += residual[j];
    }
    if (mass <= 0.0f) return cand_idx[0];
    const float goal = u * mass;
    float acc        = 0.0f;
    int picked       = cand_idx[0];
    for (int j = 0; j < n; ++j) {
        if (!(residual[j] > 0.0f)) continue;
        acc += residual[j];
        picked = cand_idx[j];
        if (goal < acc) return picked;
    }
    return picked;
}

}  // namespace glimmerengine::kernels
