#pragma once

// Pre-allocated single-arena activation workspace for Muse Glimmer 1.5 target + DFlash-2 + sampler.

#include "core/arena.h"
#include "core/model_dims.h"
#include "kernels/attention/attention.h"
#include "kernels/common/spec_tree.h"
#include "kernels/head/head.h"
#include "kernels/nvfp4/nvfp4.h"

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>

namespace glimmerengine::model {

struct ModelWorkspace {
    std::int32_t max_tokens     = 2048;
    std::int32_t max_logit_rows = 32;
    bool has_dflash             = false;

    DeviceBuffer backing;
    std::size_t total_bytes = 0;

    // Target forward activation buffers (sized for max_tokens)
    __nv_bfloat16* hidden   = nullptr;  // [max_tokens, 6656]
    __nv_bfloat16* normed   = nullptr;  // [max_tokens, 6656]
    __nv_bfloat16* qkvg     = nullptr;  // [max_tokens, 8704]
    __nv_bfloat16* q        = nullptr;  // [max_tokens, 4096]
    __nv_bfloat16* k        = nullptr;  // [max_tokens, 256]
    __nv_bfloat16* v        = nullptr;  // [max_tokens, 256]
    __nv_bfloat16* gate     = nullptr;  // [max_tokens, 4096]
    __nv_bfloat16* attn_out = nullptr;  // [max_tokens, 4096]
    __nv_bfloat16* proj_out = nullptr;  // [max_tokens, 6656]
    __nv_bfloat16* gate_up  = nullptr;  // [max_tokens, 39936]

    // W4A4 NVFP4 activation staging (max K = max(6656, 19968) = 19968)
    kernels::Nvfp4Activation act_nvfp4;

    // Split-KV attention scratch
    kernels::AttnSplitWorkspace attn_split;

    // 52-layer temporary K/V for 16-node speculative tree verification (851 KiB total!)
    // Layout: [layer][16][2][128] BF16
    __nv_bfloat16* tree_k = nullptr;
    __nv_bfloat16* tree_v = nullptr;

    // Logits [max_logit_rows, vocab] FP32 & sampling workspace
    float* logits          = nullptr;
    void* sampling_ws      = nullptr;
    std::size_t sampling_ws_bytes = 0;

    // Step inputs on device
    std::int32_t* token_ids     = nullptr;  // [max_tokens]
    std::int32_t* positions     = nullptr;  // [max_tokens]
    std::int32_t* seq_slots     = nullptr;  // [max_tokens]
    std::int32_t* sampled_out   = nullptr;  // [max_logit_rows]
    kernels::SamplingConfig* sampling_cfgs = nullptr;  // [max_logit_rows]

    // Grammar bitmask buffer on device: [max_logit_rows, ceil(vocab/32)] uint32
    std::uint32_t* logit_masks  = nullptr;
    std::int32_t* mask_row_idx  = nullptr;
    std::int32_t mask_stride_words = 0;

    // DFlash-2 staging buffers
    __nv_bfloat16* df_taps         = nullptr;  // [max_tokens, 33280]
    __nv_bfloat16* df_ctx_hidden   = nullptr;  // [max_tokens, 6656]
    __nv_bfloat16* df_ctx_k        = nullptr;  // [max_tokens, 1024]
    __nv_bfloat16* df_ctx_v        = nullptr;  // [max_tokens, 1024]
    __nv_bfloat16* df_blk_hidden   = nullptr;  // [16, 6656]
    __nv_bfloat16* df_blk_residual = nullptr;  // [16, 6656]
    __nv_bfloat16* df_blk_conv     = nullptr;  // [16, 6656]
    __nv_bfloat16* df_blk_proj     = nullptr;  // [16, 1664]
    __nv_bfloat16* df_blk_qkv      = nullptr;  // [16, 6144]
    __nv_bfloat16* df_blk_q        = nullptr;  // [16, 4096]
    __nv_bfloat16* df_blk_k        = nullptr;  // [16, 1024]
    __nv_bfloat16* df_blk_v        = nullptr;  // [16, 1024]
    __nv_bfloat16* df_blk_attn     = nullptr;  // [16, 4096]
    __nv_bfloat16* df_blk_gate_up  = nullptr;  // [16, 39936]
    __nv_bfloat16* df_blk_mlp_mid  = nullptr;  // [16, 19968]
    __nv_bfloat16* df_sel_proj_h   = nullptr;  // [15, 256]
    std::int32_t* df_blk_ids       = nullptr;  // [16]
    std::int32_t* df_blk_pos       = nullptr;  // [16]
    std::int32_t* df_cand_ids      = nullptr;  // [15, 16]
    float* df_unary_logits         = nullptr;  // [15, 16]
    float* df_lattice_scores       = nullptr;  // [15, 16, 16]

    [[nodiscard]] static std::size_t required_bytes(std::int32_t max_tokens,
                                                    std::int32_t max_logit_rows,
                                                    bool has_dflash);
    [[nodiscard]] static ModelWorkspace allocate(std::int32_t max_tokens,
                                                 std::int32_t max_logit_rows,
                                                 bool has_dflash);

    [[nodiscard]] __nv_bfloat16* layer_tree_k(std::int32_t layer) const noexcept {
        return tree_k + static_cast<std::size_t>(layer) * kernels::kSpecTreeMaxNodes *
                            dims::kKvHeads * dims::kHeadDim;
    }
    [[nodiscard]] __nv_bfloat16* layer_tree_v(std::int32_t layer) const noexcept {
        return tree_v + static_cast<std::size_t>(layer) * kernels::kSpecTreeMaxNodes *
                            dims::kKvHeads * dims::kHeadDim;
    }
};

}  // namespace glimmerengine::model
