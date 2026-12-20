#pragma once

// Muse Glimmer 1.5 52-layer target forward pass (Prefill, DecodeBatch / ChainVerify, TreeVerify)
// with optional DFlash-2 tap capture, vision embedding scatter, and CUDA Graph capture.

#include "core/decode_graph.h"
#include "model/config.h"
#include "model/state.h"
#include "model/weights.h"
#include "model/workspace.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <unordered_map>

namespace glimmerengine::model {

struct TargetForwardOptions {
    bool use_static_mlp_scales = false;
    bool capture_dflash_taps   = false;
    bool compute_logits        = true;
    // When compute_logits == true: compute logits for the last `num_logit_rows` tokens of the batch
    // (1 for prefill final chunk; T for decode/verify). 0 => all T tokens.
    std::int32_t num_logit_rows = 0;
    // Optional pre-encoded vision embeddings to scatter at `<|patch|>` token positions.
    const __nv_bfloat16* vision_embeds = nullptr;
    std::int32_t num_vision_tokens     = 0;
    // Optional debug hook: if non-null and >= 0, copies the hidden state exiting layer `dump_layer`
    // (or entering layer 0 if -1) is inspectable in `ws.hidden` after return when `stop_after_layer`
    // is set. Default -1 runs all 52 layers.
    std::int32_t stop_after_layer = -1;
};

class TargetRunner {
public:
    TargetRunner(const TextConfig& cfg, const TargetWeights& weights,
                 bool use_cuda_graph = true);

    // Causal forward pass for T tokens (`ws.token_ids[0..T)`, `ws.positions[0..T)`, `ws.seq_slots[0..T)`).
    // Appends K/V directly to SWA + Global KV pools.
    void forward_causal(ModelState& state, ModelWorkspace& ws,
                        std::int32_t T, std::int32_t max_kv_len,
                        const TargetForwardOptions& opts, cudaStream_t stream);

    // 16-node speculative tree verify forward pass for a single sequence (`tree_dev` on GPU).
    // Saves all 52 layers' K/V to `ws.tree_k`/`ws.tree_v` (does NOT write to persistent KV pools
    // until `commit_tree_kv` is called after `speculative_verify_tree`).
    void forward_tree(ModelState& state, ModelWorkspace& ws,
                      const kernels::SpecTreeDesc* tree_dev,
                      std::int32_t M, std::int32_t max_kv_len,
                      const TargetForwardOptions& opts, cudaStream_t stream);

    // Commit accepted tree path K/V across all 52 layers into persistent SWA + Global KV pools.
    void commit_tree_kv(ModelState& state, const ModelWorkspace& ws,
                        const kernels::SpecTreeCommit* commit_dev, cudaStream_t stream);

    // Clear captured CUDA graphs (e.g., if workspace changes).
    void clear_graphs() noexcept;

private:
    void run_causal_eager(ModelState& state, ModelWorkspace& ws,
                          std::int32_t T, std::int32_t max_kv_len,
                          const TargetForwardOptions& opts, cudaStream_t stream);
    void run_tree_eager(ModelState& state, ModelWorkspace& ws,
                        const kernels::SpecTreeDesc* tree_dev,
                        std::int32_t M, std::int32_t max_kv_len,
                        const TargetForwardOptions& opts, cudaStream_t stream);

    TextConfig cfg_;
    const TargetWeights& w_;
    bool use_cuda_graph_ = true;

    struct GraphKey {
        std::int32_t T          = 0;
        std::int32_t kv_bucket  = 0;
        bool capture_taps       = false;
        bool static_mlp         = false;
        bool is_tree            = false;
        const void* tree_ptr    = nullptr;
        bool operator==(const GraphKey&) const noexcept = default;
    };
    struct GraphKeyHash {
        std::size_t operator()(const GraphKey& k) const noexcept {
            return (static_cast<std::size_t>(k.T) * 1315423911u) ^
                   (static_cast<std::size_t>(k.kv_bucket) << 8) ^
                   (static_cast<std::size_t>(k.capture_taps) << 1) ^
                   (static_cast<std::size_t>(k.static_mlp) << 2) ^
                   (static_cast<std::size_t>(k.is_tree) << 3) ^
                   (reinterpret_cast<std::uintptr_t>(k.tree_ptr) >> 4);
        }
    };
    std::unordered_map<GraphKey, DecodeGraphExecutable, GraphKeyHash> graphs_;
};

}  // namespace glimmerengine::model
