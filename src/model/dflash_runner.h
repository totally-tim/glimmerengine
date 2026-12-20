#pragma once

// Muse Glimmer 1.5 DFlash-2 Assistant GPU runner:
//   - Context KV ingestion from target layers {1, 13, 25, 37, 49} into 5 cyclic SWA-2048 rings
//   - 5-layer DFlash-2 forward pass on [anchor, mask x 15] block with dynamic grouped conv
//   - CandidateSelector lattice scoring -> exact chain walk OR 16-node best-first SpecTreeDesc

#include "core/decode_graph.h"
#include "model/config.h"
#include "model/state.h"
#include "model/weights.h"
#include "model/workspace.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <unordered_map>

namespace glimmerengine::model {

class DflashRunner {
public:
    DflashRunner(const TextConfig& target_cfg, const DflashConfig& dflash_cfg,
                 const TargetWeights& target_w, const DflashWeights& dflash_w,
                 bool use_cuda_graph = true);

    // Project `taps_src` (or `ws.df_taps` if null) [N, 33280] -> fc -> hidden_norm -> 5 layers'
    // (k_proj, v_proj) + learned k_norm + NeoX RoPE -> store into `state.dflash_active` for
    // `active_slot` at `positions_dev[0..N)`.
    void ingest_context(ModelState& state, ModelWorkspace& ws, std::int32_t active_slot,
                        const std::int32_t* positions_dev, std::int32_t N, cudaStream_t stream,
                        const __nv_bfloat16* taps_override = nullptr);

    // Run 5-layer DFlash-2 block forward + shared lm_head + top-16 candidates + CandidateSelector
    // lattice -> walk a 15-token chain into `slot_state->drafts[0..14]` (and optionally
    // `slot_state->draft_dists[0..14]` for lossless T > 0 coupled speculative sampling).
    void propose_chain(ModelState& state, ModelWorkspace& ws, std::int32_t active_slot,
                       const std::int32_t* anchor_dev, const std::int32_t* base_pos_dev,
                       float temperature, std::uint64_t seed, std::uint32_t draw_id,
                       std::int32_t* draft_tokens_out, kernels::DraftDistribution* dists_out,
                       cudaStream_t stream);

    // Run 5-layer DFlash-2 block forward + CandidateSelector lattice -> build a 16-node
    // best-first `SpecTreeDesc` into `tree_out`.
    void propose_tree(ModelState& state, ModelWorkspace& ws, std::int32_t active_slot,
                      const std::int32_t* anchor_dev, const std::int32_t* base_pos_dev,
                      std::int32_t max_nodes, float branch_temperature,
                      kernels::SpecTreeDesc* tree_out, cudaStream_t stream);

private:
    // Shared backbone: runs 5 DFlash-2 layers + shared lm_head + top-16 + CandidateSelector lattice.
    // Outputs live in `ws.df_cand_ids [15, 16]` and `ws.df_lattice_scores [15, 16, 16]`.
    void run_backbone_and_lattice(ModelState& state, ModelWorkspace& ws, std::int32_t active_slot,
                                  const std::int32_t* anchor_dev, const std::int32_t* base_pos_dev,
                                  cudaStream_t stream);
    void run_backbone_and_lattice_eager(ModelState& state, ModelWorkspace& ws,
                                        std::int32_t active_slot,
                                        const std::int32_t* anchor_dev,
                                        const std::int32_t* base_pos_dev,
                                        cudaStream_t stream);

    TextConfig target_cfg_;
    DflashConfig cfg_;
    const TargetWeights& tw_;
    const DflashWeights& dw_;
    bool use_cuda_graph_ = true;

    struct GraphKey {
        std::int32_t active_slot        = 0;
        const std::int32_t* anchor_dev  = nullptr;
        const std::int32_t* base_pos_dev = nullptr;
        bool operator==(const GraphKey&) const noexcept = default;
    };
    struct GraphKeyHash {
        std::size_t operator()(const GraphKey& k) const noexcept {
            return (static_cast<std::size_t>(k.active_slot) * 1315423911u) ^
                   reinterpret_cast<std::uintptr_t>(k.anchor_dev) ^
                   (reinterpret_cast<std::uintptr_t>(k.base_pos_dev) << 3);
        }
    };
    std::unordered_map<GraphKey, DecodeGraphExecutable, GraphKeyHash> backbone_graphs_;
};

}  // namespace glimmerengine::model
