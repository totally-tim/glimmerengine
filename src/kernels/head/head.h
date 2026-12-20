#pragma once

// Head sampling and lossless speculative verification kernels for Muse Glimmer 1.5 (single GPU).
// Supports:
//   - Greedy argmax & full temperature + top_k (up to 64) + min_p + top_p + repetition/presence/
//     frequency penalties + JSON grammar bitmask
//   - Batched continuous-batching sampling (up to 32 independent SamplingConfigs in one launch)
//   - Exact lossless speculative verification for both linear chains (up to 15 drafts) and
//     16-node DFlash-2 trees (both greedy & temperature-sampled with coupled q_probs).

#include "core/model_dims.h"
#include "kernels/common/spec_tree.h"

#include <cuda_runtime.h>

#include <climits>
#include <cstddef>
#include <cstdint>

namespace glimmerengine::kernels {

enum SamplePurpose : std::int32_t {
    kSamplePurposePrefill               = 0,
    kSamplePurposeDecode                = 1,
    kSamplePurposeSpeculativeAccept     = 2,
    kSamplePurposeSpeculativeCorrection = 3,
    kSamplePurposeSpeculativeBonus      = 4,
    kSamplePurposeDraft                 = 5,
};

inline constexpr std::int32_t kPromptSeen   = INT32_MIN;
inline constexpr std::int32_t kDraftSupport = dims::kDflashSelectorTopK;  // 16

struct SamplingTokenFilter {
    std::int32_t ids_inline[4]{};
    const std::int32_t* ids_device = nullptr;
    std::int32_t size              = 0;
    bool exclude                   = false;
};

struct SamplingConfig {
    float temperature          = 0.0f;  // <= 0 => greedy
    std::int32_t top_k         = 64;    // exact up to 64; <= 0 keeps 64
    float top_p                = 1.0f;  // >= 1 => disabled
    float min_p                = 0.0f;  // <= 0 => disabled
    float presence_penalty     = 0.0f;
    float frequency_penalty    = 0.0f;
    float repetition_penalty   = 1.0f;
    unsigned long long seed    = 0;
    std::int32_t* token_counts = nullptr;
    bool replay_seed           = false;
    bool resumes_decode        = false;
    SamplingTokenFilter target_filter{};

    __host__ __device__ bool uses_token_counts() const noexcept {
        return repetition_penalty != 1.0f || presence_penalty != 0.0f || frequency_penalty != 0.0f;
    }
};

struct alignas(16) DraftDistribution {
    std::int32_t n = 0;  // 0 => one-hot (greedy / prompt lookup)
    std::int32_t ids[kDraftSupport]{};
    float probs[kDraftSupport]{};
};

[[nodiscard]] std::size_t sampling_workspace_bytes(std::int32_t max_columns);

// Sample T independent rows from FP32 logits [T, row_stride] (vocab = dims::kVocab).
// `configs` can be either 1 shared SamplingConfig (batched_configs=false) or T configs (true).
// `logit_masks`: optional [num_masks, ceil(vocab/32)] uint32 bitmasks; `mask_row_indices[t]`
// maps row t -> mask row (-1 = unmasked).
void sample_tokens(const float* logits, std::int32_t T, std::int32_t vocab,
                   std::int32_t row_stride, const SamplingConfig* configs, bool batched_configs,
                   const std::int32_t* positions, std::int32_t purpose,
                   std::int32_t* out_tokens, void* workspace, std::size_t workspace_bytes,
                   cudaStream_t stream, bool count_tokens = true,
                   const std::uint32_t* logit_masks = nullptr,
                   const std::int32_t* mask_row_indices = nullptr,
                   std::int32_t mask_stride_words = 0);

// Exact lossless speculative chain verification for k <= 15 drafts (cols = k + 1 <= 16).
// Writes:
//   licensed_tokens[0..A] (accepted drafts + correction/bonus terminal)
//   *licensed_count = A + 1, *accepted = A, *anchor = terminal, *length += A + 1.
// If `draft_dist` is non-null and `draft_kind` (*draft_kind != 0), uses coupled DFlash-2
// rejection sampling (u * q(d) < p(d), residual max(0, p - q)); otherwise one-hot (q(d) = 1).
void speculative_verify_chain(const float* logits, std::int32_t vocab, std::int32_t row_stride,
                              const std::int32_t* drafts, const std::int32_t* current_extent,
                              std::int32_t k, const SamplingConfig* config,
                              std::int32_t* length, std::int32_t* anchor,
                              std::int32_t* licensed_tokens, std::int32_t* licensed_count,
                              std::int32_t* accepted, void* workspace, std::size_t workspace_bytes,
                              cudaStream_t stream,
                              const DraftDistribution* draft_dist = nullptr,
                              const std::int32_t* draft_kind = nullptr,
                              const std::uint32_t* logit_masks = nullptr,
                              std::int32_t mask_stride_words = 0);

// Exact lossless speculative tree verification for M <= 16 nodes (`tree_dev`).
// Walks from root node 0: at node u, computes exact target token (greedy or coupled/one-hot
// sample); if any child v of u has `tree->tokens[v] == target_tok`, accepts v and descends,
// else emits target_tok as terminal! Produces `SpecTreeCommit` ready for SWA + Global KV commit!
void speculative_verify_tree(const float* logits, std::int32_t vocab, std::int32_t row_stride,
                             const SpecTreeDesc* tree_dev, const SamplingConfig* config,
                             std::int32_t* length, std::int32_t* anchor,
                             std::int32_t* licensed_tokens, std::int32_t* licensed_count,
                             std::int32_t* accepted, SpecTreeCommit* commit_out,
                             void* workspace, std::size_t workspace_bytes, cudaStream_t stream);

// Increment token_counts[token_ids[i]] += 1 for i < count.
void increment_token_counts(const std::int32_t* token_ids, std::int32_t count,
                            std::int32_t* token_counts, cudaStream_t stream);

}  // namespace glimmerengine::kernels
