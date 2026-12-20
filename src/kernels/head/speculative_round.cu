// Exact lossless speculative verification for Muse Glimmer 1.5:
//   1. Linear chain verification (k <= 15 drafts, coupled DFlash-2 q_probs OR one-hot lookup/greedy)
//   2. 16-node Tree verification (best-first DFlash-2 tree -> exact SpecTreeCommit for KV commit)
// Supports exact top_k up to 64, min_p, top_p, repetition/presence/frequency penalties, and
// optional JSON grammar bitmasks.

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/head/head.h"
#include "kernels/head/sampling_device.cuh"

#include <cmath>
#include <stdexcept>

namespace glimmerengine::kernels {
namespace {

__device__ __forceinline__ void store_chain_result(const std::int32_t* drafts, std::int32_t k,
                                                   std::int32_t accepted_count,
                                                   std::int32_t terminal_token,
                                                   std::int32_t* length, std::int32_t* anchor,
                                                   std::int32_t* licensed_tokens,
                                                   std::int32_t* licensed_count,
                                                   std::int32_t* accepted,
                                                   const SamplingConfig& cfg) {
    for (int i = 0; i <= k; ++i) licensed_tokens[i] = 0;
    for (int i = 0; i < accepted_count; ++i) licensed_tokens[i] = drafts[i];
    licensed_tokens[accepted_count] = terminal_token;

    const int produced = accepted_count + 1;
    *licensed_count    = produced;
    *accepted          = accepted_count;
    *anchor            = terminal_token;
    *length += produced;
    if (cfg.token_counts != nullptr) {
        for (int i = 0; i < produced; ++i) atomicAdd(&cfg.token_counts[licensed_tokens[i]], 1);
    }
}

// Shared Stage 1: Partial top-64 per (tile, column) with either linear-chain or tree penalty overlay.
template <bool TreeMode>
__launch_bounds__(kSamplerBlock) __global__ void spec_verify_partial_topk64_kernel(
    const float* __restrict__ logits, std::int32_t vocab, std::int32_t row_stride,
    const std::int32_t* __restrict__ drafts, const std::int32_t* __restrict__ current_extent,
    std::int32_t k, const SpecTreeDesc* __restrict__ tree,
    const SamplingConfig* __restrict__ cfg_ptr, std::int32_t num_tiles, SamplingWorkspace ws,
    const std::uint32_t* __restrict__ logit_masks, std::int32_t mask_stride_words) {
    const int col  = static_cast<int>(blockIdx.y);
    const int tile = static_cast<int>(blockIdx.x);

    int active_cols = 0;
    if constexpr (TreeMode) {
        active_cols = tree->num_nodes;
    } else {
        int extent = *current_extent;
        extent     = extent < 0 ? 0 : (extent > k ? k : extent);
        active_cols = extent + 1;
    }
    if (col >= active_cols) return;

    if (tile == 0 && col == 0 && threadIdx.x == 0) {
        *ws.speculative_finalize_count = 0;
    }

    const SamplingConfig cfg = *cfg_ptr;
    const bool greedy        = !(cfg.temperature > 0.0f);
    const bool penalties     = cfg.uses_token_counts();
    const int cap            = greedy ? 1 : sampling_candidate_cap(cfg, vocab);

    const std::int64_t base = static_cast<std::int64_t>(col) * row_stride;
    const int tile_len      = (vocab + num_tiles - 1) / num_tiles;
    const int t_begin       = tile * tile_len;
    const int t_end         = min(vocab, t_begin + tile_len);

    const std::uint32_t* row_mask =
        (logit_masks != nullptr && mask_stride_words > 0)
            ? (logit_masks + static_cast<std::size_t>(col) * mask_stride_words)
            : nullptr;

    std::int32_t overlay[kSpecTreeMaxDepth];
    int overlay_len = 0;
    if (penalties) {
        if constexpr (TreeMode) {
            // Walk parent chain from col back to node 1 (excluding anchor node 0).
            int u = col;
            while (u > 0 && overlay_len < kSpecTreeMaxDepth) {
                overlay[overlay_len++] = tree->tokens[u];
                u = tree->parent[u];
            }
        } else {
            overlay_len = col;
            for (int j = 0; j < overlay_len; ++j) overlay[j] = drafts[j];
        }
    }

    if (greedy) {
        __shared__ unsigned long long warp_keys[kSamplerBlock / 32];
        unsigned long long best = 0ull;
        for (int v = t_begin + static_cast<int>(threadIdx.x); v < t_end; v += kSamplerBlock) {
            if (row_mask != nullptr && (((row_mask[v >> 5] >> (v & 31)) & 1u) == 0u)) continue;
            if (!target_token_allowed(cfg.target_filter, v)) continue;
            const float raw = logits[base + v];
            if (::isnan(raw)) continue;
            const float x = penalties ? sampling_adjusted_logit(raw, v, cfg, overlay, overlay_len)
                                      : raw;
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
                    const float x = penalties
                                        ? sampling_adjusted_logit(raw, v, cfg, overlay, overlay_len)
                                        : raw;
                    key = score_id_order_key(x, v);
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

// Helper inside finalize CTA: reduce partial tiles into ws.dist_{idx,prob,support}[col].
__device__ void reduce_col_tiles(int col, int tid, int cap, bool greedy, int num_tiles,
                                 const SamplingConfig& cfg, SamplingWorkspace& ws) {
    if (greedy) {
        __shared__ unsigned long long warp_keys[kSamplerBlock / 32];
        unsigned long long best = 0ull;
        for (int t = tid; t < num_tiles; t += kSamplerBlock) {
            const unsigned long long key = ws.partial_keys[sampling_partial_offset(col, t, 0)];
            if (key > best) best = key;
        }
        best = sampling_block_max_key(best, warp_keys);
        if (tid == 0) {
            ws.dist_idx[sampling_dist_offset(col, 0)]  = (best != 0ull) ? id_from_order_key(best) : 0;
            ws.dist_prob[sampling_dist_offset(col, 0)] = 1.0f;
            ws.dist_support[col]                       = 1;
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
            ws.dist_idx[sampling_dist_offset(col, 0)]  = (cand_idx[0] >= 0) ? cand_idx[0] : 0;
            ws.dist_prob[sampling_dist_offset(col, 0)] = 1.0f;
            ws.dist_support[col]                       = 1;
            return;
        }
        const int support   = sampling_support(cfg, cand_val, n, prob);
        ws.dist_support[col] = support;
        for (int j = 0; j < support; ++j) {
            const int off    = sampling_dist_offset(col, j);
            ws.dist_idx[off]  = cand_idx[j];
            ws.dist_prob[off] = prob[j];
        }
    }
}

// Stage 2A: Chain finalize + exact lossless speculative acceptance.
__launch_bounds__(kSamplerBlock) __global__ void spec_verify_chain_finalize_kernel(
    const std::int32_t* __restrict__ drafts, const std::int32_t* __restrict__ current_extent,
    std::int32_t k, std::int32_t vocab, const SamplingConfig* __restrict__ cfg_ptr,
    std::int32_t* __restrict__ length, std::int32_t* __restrict__ anchor,
    std::int32_t* __restrict__ licensed_tokens, std::int32_t* __restrict__ licensed_count,
    std::int32_t* __restrict__ accepted, std::int32_t num_tiles, SamplingWorkspace ws,
    const DraftDistribution* __restrict__ draft_dist, const std::int32_t* __restrict__ draft_kind) {
    const int col = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    int extent    = *current_extent;
    extent        = extent < 0 ? 0 : (extent > k ? k : extent);
    if (col > extent) return;

    const SamplingConfig cfg = *cfg_ptr;
    const bool greedy        = !(cfg.temperature > 0.0f);
    const int cap            = greedy ? 1 : sampling_candidate_cap(cfg, vocab);

    reduce_col_tiles(col, tid, cap, greedy, num_tiles, cfg, ws);

    if (tid != 0) return;
    __threadfence();
    const int done_cols = atomicAdd(ws.speculative_finalize_count, 1) + 1;
    if (done_cols != extent + 1) return;
    __threadfence();

    const int L        = *length;
    const bool coupled = (draft_dist != nullptr) && (draft_kind != nullptr) && (*draft_kind != 0);
    int a              = 0;
    int tstar          = 0;

    for (int i = 0; i <= extent; ++i) {
        const int n            = ws.dist_support[i];
        const int* dist_idx    = ws.dist_idx + sampling_dist_offset(i, 0);
        const float* dist_prob = ws.dist_prob + sampling_dist_offset(i, 0);

        if (greedy) {
            const int selected = dist_idx[0];
            if (i < extent && selected == drafts[i]) {
                a = i + 1;
                continue;
            }
            tstar = selected;
            break;
        }

        if (cfg.replay_seed) {
            const float u = sampling_uniform(cfg.seed, L + i, kSamplePurposeDecode, 0u);
            tstar         = sampling_pick_from_support(dist_idx, dist_prob, n, -1, u);
            if (i == extent || tstar != drafts[i]) break;
            ++a;
            continue;
        }

        if (i < extent) {
            const int d = drafts[i];
            float pd    = 0.0f;
            for (int j = 0; j < n; ++j) {
                if (dist_idx[j] == d) {
                    pd = dist_prob[j];
                    break;
                }
            }
            const DraftDistribution* q = nullptr;
            float qd                   = 1.0f;
            if (coupled) {
                const DraftDistribution& dd = draft_dist[i];
                const int q_n               = (dd.n < kDraftSupport) ? dd.n : kDraftSupport;
                for (int j = 0; j < q_n; ++j) {
                    if (dd.ids[j] == d && dd.probs[j] > 0.0f) {
                        q  = &dd;
                        qd = dd.probs[j];
                        break;
                    }
                }
            }
            const float u =
                sampling_uniform(cfg.seed, L + i + 1, kSamplePurposeSpeculativeAccept, 0u);
            if (u * qd < pd) {
                a = i + 1;
                continue;
            }
            const float ur =
                sampling_uniform(cfg.seed, L + i + 1, kSamplePurposeSpeculativeCorrection, 0u);
            tstar = (q != nullptr)
                        ? sampling_pick_residual(dist_idx, dist_prob, n, q->ids, q->probs,
                                                 (q->n < kDraftSupport) ? q->n : kDraftSupport, ur)
                        : sampling_pick_from_support(dist_idx, dist_prob, n, d, ur);
            break;
        }

        const float u =
            sampling_uniform(cfg.seed, L + extent + 1, kSamplePurposeSpeculativeBonus, 0u);
        tstar = sampling_pick_from_support(dist_idx, dist_prob, n, -1, u);
    }

    store_chain_result(drafts, k, a, tstar, length, anchor, licensed_tokens, licensed_count,
                       accepted, cfg);
    *ws.speculative_finalize_count = 0;
}

// Stage 2B: 16-node Tree finalize + lossless tree walk -> SpecTreeCommit.
__launch_bounds__(kSamplerBlock) __global__ void spec_verify_tree_finalize_kernel(
    const SpecTreeDesc* __restrict__ tree, std::int32_t vocab,
    const SamplingConfig* __restrict__ cfg_ptr, std::int32_t* __restrict__ length,
    std::int32_t* __restrict__ anchor, std::int32_t* __restrict__ licensed_tokens,
    std::int32_t* __restrict__ licensed_count, std::int32_t* __restrict__ accepted,
    SpecTreeCommit* __restrict__ commit_out, std::int32_t num_tiles, SamplingWorkspace ws) {
    const int col = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int M   = tree->num_nodes;
    if (col >= M) return;

    const SamplingConfig cfg = *cfg_ptr;
    const bool greedy        = !(cfg.temperature > 0.0f);
    const int cap            = greedy ? 1 : sampling_candidate_cap(cfg, vocab);

    reduce_col_tiles(col, tid, cap, greedy, num_tiles, cfg, ws);

    if (tid != 0) return;
    __threadfence();
    const int done_cols = atomicAdd(ws.speculative_finalize_count, 1) + 1;
    if (done_cols != M) return;
    __threadfence();

    const int L = *length;
    SpecTreeCommit commit{};
    commit.active_slot   = tree->active_slot;
    commit.pos0          = tree->pos0;
    commit.count         = 1;
    commit.path_nodes[0] = 0;

    int cur_node     = 0;
    int accepted_cnt = 0;
    int terminal_tok = 0;

    for (int step = 0; step < kSpecTreeMaxDepth; ++step) {
        const int n            = ws.dist_support[cur_node];
        const int* dist_idx    = ws.dist_idx + sampling_dist_offset(cur_node, 0);
        const float* dist_prob = ws.dist_prob + sampling_dist_offset(cur_node, 0);

        int target_tok = dist_idx[0];
        if (!greedy) {
            // Exact independent draw from target distribution p(cur_node) (100% lossless
            // multi-branch tree verification: matching any child preserves exact target law!).
            const float u = sampling_uniform(cfg.seed, L + step, kSamplePurposeDecode, 0u);
            target_tok    = sampling_pick_from_support(dist_idx, dist_prob, n, -1, u);
        }

        // Check if any direct child v of cur_node proposed target_tok.
        int matched_child = -1;
        for (int ci = 0; ci < tree->num_children[cur_node]; ++ci) {
            const int v = tree->children[cur_node][ci];
            if (v > cur_node && v < M && tree->tokens[v] == target_tok) {
                matched_child = v;
                break;
            }
        }

        if (matched_child >= 0) {
            licensed_tokens[accepted_cnt]          = target_tok;
            commit.committed_tokens[accepted_cnt]  = target_tok;
            commit.path_nodes[commit.count]        = matched_child;
            ++commit.count;
            ++accepted_cnt;
            cur_node = matched_child;
        } else {
            terminal_tok = target_tok;
            break;
        }
    }

    licensed_tokens[accepted_cnt]         = terminal_tok;
    commit.committed_tokens[accepted_cnt] = terminal_tok;
    commit.bonus_token                    = terminal_tok;
    for (int i = accepted_cnt + 1; i < kSpecTreeMaxNodes; ++i) licensed_tokens[i] = 0;

    const int produced = accepted_cnt + 1;
    *licensed_count    = produced;
    *accepted          = accepted_cnt;
    *anchor            = terminal_tok;
    *length += produced;
    if (cfg.token_counts != nullptr) {
        for (int i = 0; i < produced; ++i) atomicAdd(&cfg.token_counts[licensed_tokens[i]], 1);
    }
    *commit_out                    = commit;
    *ws.speculative_finalize_count = 0;
}

}  // namespace

void speculative_verify_chain(const float* logits, std::int32_t vocab, std::int32_t row_stride,
                              const std::int32_t* drafts, const std::int32_t* current_extent,
                              std::int32_t k, const SamplingConfig* config,
                              std::int32_t* length, std::int32_t* anchor,
                              std::int32_t* licensed_tokens, std::int32_t* licensed_count,
                              std::int32_t* accepted, void* workspace, std::size_t workspace_bytes,
                              cudaStream_t stream, const DraftDistribution* draft_dist,
                              const std::int32_t* draft_kind, const std::uint32_t* logit_masks,
                              std::int32_t mask_stride_words) {
    if (k < 1 || k > 15) {
        throw std::invalid_argument("speculative_verify_chain: k must be in [1, 15]");
    }
    const std::int32_t cols              = k + 1;
    const SamplingWorkspaceLayout layout = make_sampling_workspace_layout(cols);
    if (workspace == nullptr || workspace_bytes < layout.bytes) {
        throw std::invalid_argument("speculative_verify_chain: workspace too small");
    }
    const std::int32_t num_tiles = (vocab > 65536) ? 64 : 16;
    const SamplingWorkspace ws   = layout.bind(workspace);

    const dim3 partial_grid(static_cast<unsigned>(num_tiles), static_cast<unsigned>(cols));
    spec_verify_partial_topk64_kernel<false><<<partial_grid, kSamplerBlock, 0, stream>>>(
        logits, vocab, row_stride, drafts, current_extent, k, nullptr, config, num_tiles, ws,
        logit_masks, mask_stride_words);
    CUDA_CHECK(cudaGetLastError());

    const dim3 final_grid(1u, static_cast<unsigned>(cols));
    spec_verify_chain_finalize_kernel<<<final_grid, kSamplerBlock, 0, stream>>>(
        drafts, current_extent, k, vocab, config, length, anchor, licensed_tokens, licensed_count,
        accepted, num_tiles, ws, draft_dist, draft_kind);
    CUDA_CHECK(cudaGetLastError());
}

void speculative_verify_tree(const float* logits, std::int32_t vocab, std::int32_t row_stride,
                             const SpecTreeDesc* tree_dev, const SamplingConfig* config,
                             std::int32_t* length, std::int32_t* anchor,
                             std::int32_t* licensed_tokens, std::int32_t* licensed_count,
                             std::int32_t* accepted, SpecTreeCommit* commit_out,
                             void* workspace, std::size_t workspace_bytes, cudaStream_t stream) {
    const SamplingWorkspaceLayout layout = make_sampling_workspace_layout(kSpecTreeMaxNodes);
    if (workspace == nullptr || workspace_bytes < layout.bytes) {
        throw std::invalid_argument("speculative_verify_tree: workspace too small");
    }
    const std::int32_t num_tiles = (vocab > 65536) ? 64 : 16;
    const SamplingWorkspace ws   = layout.bind(workspace);

    const dim3 partial_grid(static_cast<unsigned>(num_tiles), kSpecTreeMaxNodes);
    spec_verify_partial_topk64_kernel<true><<<partial_grid, kSamplerBlock, 0, stream>>>(
        logits, vocab, row_stride, nullptr, nullptr, 0, tree_dev, config, num_tiles, ws,
        nullptr, 0);
    CUDA_CHECK(cudaGetLastError());

    const dim3 final_grid(1u, kSpecTreeMaxNodes);
    spec_verify_tree_finalize_kernel<<<final_grid, kSamplerBlock, 0, stream>>>(
        tree_dev, vocab, config, length, anchor, licensed_tokens, licensed_count, accepted,
        commit_out, num_tiles, ws);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace glimmerengine::kernels
