// Exact top-64 sampling kernel for Muse Glimmer 1.5 (vocab 202,048).
// Supports single-config or per-row batched SamplingConfig, greedy argmax, penalties,
// target token filter, and JSON-Schema grammar bitmasks. Zero CUB overhead, CUDA-graph safe.

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/head/head.h"
#include "kernels/head/sampling_device.cuh"

#include <cmath>
#include <stdexcept>

namespace glimmerengine::kernels {
namespace {

__launch_bounds__(kSamplerBlock) __global__ void sampling_partial_topk64_kernel(
    const float* __restrict__ logits, const SamplingConfig* __restrict__ configs,
    bool batched_configs, std::int32_t vocab, std::int32_t row_stride, std::int32_t num_tiles,
    SamplingWorkspace ws, const std::uint32_t* __restrict__ logit_masks,
    const std::int32_t* __restrict__ mask_row_indices, std::int32_t mask_stride_words) {
    const int col  = static_cast<int>(blockIdx.y);
    const int tile = static_cast<int>(blockIdx.x);
    const SamplingConfig cfg = batched_configs ? configs[col] : configs[0];
    const bool greedy        = !(cfg.temperature > 0.0f);
    const bool penalties     = cfg.uses_token_counts();
    const int cap            = greedy ? 1 : sampling_candidate_cap(cfg, vocab);

    const std::int64_t base = static_cast<std::int64_t>(col) * row_stride;
    const int tile_len      = (vocab + num_tiles - 1) / num_tiles;
    const int t_begin       = tile * tile_len;
    const int t_end         = min(vocab, t_begin + tile_len);

    const std::int32_t mask_row =
        (logit_masks == nullptr) ? -1 : (mask_row_indices != nullptr ? mask_row_indices[col] : col);
    const std::uint32_t* row_mask =
        (mask_row >= 0 && mask_stride_words > 0)
            ? (logit_masks + static_cast<std::size_t>(mask_row) * mask_stride_words)
            : nullptr;

    if (greedy) {
        __shared__ unsigned long long warp_keys[kSamplerBlock / 32];
        unsigned long long best = 0ull;
        for (int v = t_begin + static_cast<int>(threadIdx.x); v < t_end; v += kSamplerBlock) {
            if (row_mask != nullptr && (((row_mask[v >> 5] >> (v & 31)) & 1u) == 0u)) continue;
            if (!target_token_allowed(cfg.target_filter, v)) continue;
            const float raw = logits[base + v];
            if (::isnan(raw)) continue;
            const float x = penalties ? sampling_adjusted_logit(raw, v, cfg) : raw;
            const unsigned long long key = score_id_order_key(x, v);
            if (key > best) best = key;
        }
        best = sampling_block_max_key(best, warp_keys);
        if (threadIdx.x == 0) ws.partial_keys[sampling_partial_offset(col, tile, 0)] = best;
        return;
    }

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    unsigned long long hi32 = 0ull;
    unsigned long long lo32 = 0ull;

    for (int chunk = t_begin + warp * 32; chunk < t_end; chunk += kSamplerBlock) {
        const int v            = chunk + lane;
        unsigned long long key = 0ull;
        if (v < t_end) {
            const bool mask_ok = (row_mask == nullptr) ||
                                 (((row_mask[v >> 5] >> (v & 31)) & 1u) != 0u);
            if (mask_ok && target_token_allowed(cfg.target_filter, v)) {
                const float raw = logits[base + v];
                if (!::isnan(raw)) {
                    const float x = penalties ? sampling_adjusted_logit(raw, v, cfg) : raw;
                    key           = score_id_order_key(x, v);
                }
            }
        }
        sampling_warp_merge_top64_from32(hi32, lo32, key, cap, lane);
    }

    __shared__ unsigned long long smem[kSamplerBlock / 32][kSamplerCandidateCap];
    smem[warp][lane]      = hi32;
    smem[warp][lane + 32] = lo32;
    __syncthreads();

    if (warp == 0) {
        unsigned long long m_hi = smem[0][lane];
        unsigned long long m_lo = smem[0][lane + 32];
#pragma unroll
        for (int w = 1; w < kSamplerBlock / 32; ++w) {
            sampling_warp_merge_top64(m_hi, m_lo, smem[w][lane], lane);
            if (cap > 32) sampling_warp_merge_top64(m_hi, m_lo, smem[w][lane + 32], lane);
        }
        if (lane < cap) ws.partial_keys[sampling_partial_offset(col, tile, lane)] = m_hi;
        if (lane + 32 < cap) ws.partial_keys[sampling_partial_offset(col, tile, lane + 32)] = m_lo;
    }
}

__launch_bounds__(kSamplerBlock) __global__ void sampling_finalize_topk64_kernel(
    std::int32_t* __restrict__ out_tokens, const SamplingConfig* __restrict__ configs,
    bool batched_configs, const std::int32_t* __restrict__ positions, std::int32_t purpose,
    std::int32_t vocab, std::int32_t num_tiles, SamplingWorkspace ws, bool count_tokens) {
    const int col            = static_cast<int>(blockIdx.y);
    const int tid            = static_cast<int>(threadIdx.x);
    const SamplingConfig cfg = batched_configs ? configs[col] : configs[0];
    const bool greedy        = !(cfg.temperature > 0.0f);
    const int cap            = greedy ? 1 : sampling_candidate_cap(cfg, vocab);

    if (greedy) {
        __shared__ unsigned long long warp_keys[kSamplerBlock / 32];
        unsigned long long best = 0ull;
        for (int t = tid; t < num_tiles; t += kSamplerBlock) {
            const unsigned long long key = ws.partial_keys[sampling_partial_offset(col, t, 0)];
            if (key > best) best = key;
        }
        best = sampling_block_max_key(best, warp_keys);
        if (tid == 0) {
            const int picked = (best != 0ull) ? id_from_order_key(best) : 0;
            out_tokens[col]  = picked;
            if (count_tokens && cfg.token_counts != nullptr) {
                atomicAdd(&cfg.token_counts[picked], 1);
            }
        }
        return;
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    unsigned long long hi32 = 0ull;
    unsigned long long lo32 = 0ull;

    for (int t = warp; t < num_tiles; t += (kSamplerBlock / 32)) {
        const unsigned long long ch =
            (lane < cap) ? ws.partial_keys[sampling_partial_offset(col, t, lane)] : 0ull;
        sampling_warp_merge_top64(hi32, lo32, ch, lane);
        if (cap > 32) {
            const unsigned long long cl =
                (lane + 32 < cap) ? ws.partial_keys[sampling_partial_offset(col, t, lane + 32)]
                                  : 0ull;
            sampling_warp_merge_top64(hi32, lo32, cl, lane);
        }
    }

    __shared__ unsigned long long smem[kSamplerBlock / 32][kSamplerCandidateCap];
    smem[warp][lane]      = hi32;
    smem[warp][lane + 32] = lo32;
    __syncthreads();

    __shared__ float cand_val[kSamplerCandidateCap];
    __shared__ int cand_idx[kSamplerCandidateCap];
    __shared__ float prob[kSamplerCandidateCap];

    if (warp == 0) {
        unsigned long long m_hi = smem[0][lane];
        unsigned long long m_lo = smem[0][lane + 32];
#pragma unroll
        for (int w = 1; w < kSamplerBlock / 32; ++w) {
            sampling_warp_merge_top64(m_hi, m_lo, smem[w][lane], lane);
            if (cap > 32) sampling_warp_merge_top64(m_hi, m_lo, smem[w][lane + 32], lane);
        }
        if (lane < cap) {
            cand_val[lane] = (m_hi != 0ull) ? score_from_order_key(m_hi) : -CUDART_INF_F;
            cand_idx[lane] = (m_hi != 0ull) ? id_from_order_key(m_hi) : -1;
        }
        if (lane + 32 < cap) {
            cand_val[lane + 32] = (m_lo != 0ull) ? score_from_order_key(m_lo) : -CUDART_INF_F;
            cand_idx[lane + 32] = (m_lo != 0ull) ? id_from_order_key(m_lo) : -1;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int n = cap;
        while (n > 1 && cand_idx[n - 1] < 0) --n;
        if (n <= 1 || cand_idx[0] < 0) {
            const int picked = (cand_idx[0] >= 0) ? cand_idx[0] : 0;
            out_tokens[col]  = picked;
            if (count_tokens && cfg.token_counts != nullptr) {
                atomicAdd(&cfg.token_counts[picked], 1);
            }
            return;
        }
        const int support = sampling_support(cfg, cand_val, n, prob);
        const int pos     = (positions != nullptr) ? positions[col] : 0;
        const bool replay = (purpose == kSamplePurposePrefill) && cfg.replay_seed && cfg.resumes_decode;
        const float u     = sampling_uniform(cfg.seed, pos, replay ? kSamplePurposeDecode : purpose, 0u);
        const int picked  = sampling_pick_from_support(cand_idx, prob, support, -1, u);
        out_tokens[col]   = picked;
        if (count_tokens && cfg.token_counts != nullptr) {
            atomicAdd(&cfg.token_counts[picked], 1);
        }
    }
}

__global__ void increment_token_counts_kernel(const std::int32_t* token_ids, std::int32_t count,
                                              std::int32_t* token_counts) {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (index < count) atomicAdd(&token_counts[token_ids[index]], 1);
}

}  // namespace

std::size_t sampling_workspace_bytes(std::int32_t max_columns) {
    if (max_columns <= 0 || max_columns > kSamplerMaxColumns) {
        throw std::invalid_argument("sampling_workspace_bytes: max_columns out of [1, 32]");
    }
    return make_sampling_workspace_layout(max_columns).bytes;
}

void sample_tokens(const float* logits, std::int32_t T, std::int32_t vocab,
                   std::int32_t row_stride, const SamplingConfig* configs, bool batched_configs,
                   const std::int32_t* positions, std::int32_t purpose,
                   std::int32_t* out_tokens, void* workspace, std::size_t workspace_bytes,
                   cudaStream_t stream, bool count_tokens, const std::uint32_t* logit_masks,
                   const std::int32_t* mask_row_indices, std::int32_t mask_stride_words) {
    if (T <= 0) return;
    if (T > kSamplerMaxColumns) {
        throw std::invalid_argument("sample_tokens: T exceeds kSamplerMaxColumns (32)");
    }
    const SamplingWorkspaceLayout layout = make_sampling_workspace_layout(T);
    if (workspace == nullptr || workspace_bytes < layout.bytes) {
        throw std::invalid_argument("sample_tokens: workspace too small");
    }
    const std::int32_t num_tiles = (vocab > 65536) ? 64 : 16;
    const SamplingWorkspace ws   = layout.bind(workspace);

    const dim3 partial_grid(static_cast<unsigned>(num_tiles), static_cast<unsigned>(T));
    sampling_partial_topk64_kernel<<<partial_grid, kSamplerBlock, 0, stream>>>(
        logits, configs, batched_configs, vocab, row_stride, num_tiles, ws,
        logit_masks, mask_row_indices, mask_stride_words);
    CUDA_CHECK(cudaGetLastError());

    const dim3 final_grid(1u, static_cast<unsigned>(T));
    sampling_finalize_topk64_kernel<<<final_grid, kSamplerBlock, 0, stream>>>(
        out_tokens, configs, batched_configs, positions, purpose, vocab, num_tiles, ws,
        count_tokens);
    CUDA_CHECK(cudaGetLastError());
}

void increment_token_counts(const std::int32_t* token_ids, std::int32_t count,
                            std::int32_t* token_counts, cudaStream_t stream) {
    if (count <= 0 || token_counts == nullptr) return;
    increment_token_counts_kernel<<<div_up(count, 256), 256, 0, stream>>>(
        token_ids, count, token_counts);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace glimmerengine::kernels
