#pragma once

// Direct ModelOpt sharded safetensors weight loader for Muse Glimmer 1.5 30B NVFP4
// (Target LLM + optional DFlash-2 assistant + optional ViT-G/14 vision encoder).

#include "core/arena.h"
#include "core/model_dims.h"
#include "kernels/nvfp4/nvfp4.h"
#include "kernels/vision/vision.h"
#include "model/config.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace glimmerengine::model {

struct TargetLayerWeights {
    const __nv_bfloat16* input_layernorm_w           = nullptr;  // [6656], offset (1 + w)
    const __nv_bfloat16* post_attention_layernorm_w  = nullptr;  // [6656], offset (1 + w), eps=1e-8
    const __nv_bfloat16* pre_feedforward_layernorm_w = nullptr;  // [6656], offset (1 + w)
    const __nv_bfloat16* post_feedforward_layernorm_w = nullptr; // [6656], offset (1 + w), eps=1e-8

    // Attention projections (W4A16 NVFP4):
    // If q/k/v/gate share weight_scale_2, `qkvg_fused` is valid (8704 x 6656);
    // otherwise individual projections are populated.
    bool qkvg_is_fused = false;
    kernels::Nvfp4Matrix qkvg_fused;
    kernels::Nvfp4Matrix q_proj;
    kernels::Nvfp4Matrix k_proj;
    kernels::Nvfp4Matrix v_proj;
    kernels::Nvfp4Matrix gate_proj;
    kernels::Nvfp4Matrix o_proj;

    // MLP projections (QAT-native W4A4 NVFP4):
    // If gate/up share weight_scale_2 (and input_scale), `gate_up_fused` is valid (39936 x 6656).
    bool gate_up_is_fused = false;
    kernels::Nvfp4Matrix gate_up_fused;
    kernels::Nvfp4Matrix mlp_gate_proj;
    kernels::Nvfp4Matrix mlp_up_proj;
    kernels::Nvfp4Matrix mlp_down_proj;
};

struct TargetWeights {
    kernels::Nvfp4Matrix embed_tokens;  // [202048, 6656] W4A16 NVFP4
    std::array<TargetLayerWeights, dims::kLayers> layers;
    const __nv_bfloat16* final_norm_w = nullptr;  // [6656], direct (w, NO +1)
    kernels::Nvfp4Matrix lm_head;                 // [202048, 6656] W4A16 NVFP4
    bool per_layer_norms_are_offset = true;       // verified at load time from layer 0 norm mean

    // Optional lossless hot-vocab subset of lm_head for DFlash-2 draft head acceleration.
    kernels::Nvfp4Matrix hot_lm_head;
    const std::int32_t* hot_token_ids = nullptr;  // [hot_vocab_size] on device
    std::int32_t hot_vocab_size       = 0;
};

struct DflashConvWeights {
    const __nv_bfloat16* base_kernel       = nullptr;  // [2, 2, 6656] BF16
    const __nv_bfloat16* kernel_projection = nullptr;  // [1664, 6656] BF16
};

struct DflashLayerWeights {
    const __nv_bfloat16* input_layernorm_w          = nullptr;  // [6656] plain RMSNorm
    const __nv_bfloat16* post_attention_layernorm_w = nullptr;  // [6656] plain RMSNorm
    const __nv_bfloat16* q_norm_w                   = nullptr;  // [128]  plain RMSNorm
    const __nv_bfloat16* k_norm_w                   = nullptr;  // [128]  plain RMSNorm

    bool qkv_is_fused = false;
    kernels::Nvfp4Matrix qkv_fused;  // [6144, 6656] W4A16 NVFP4
    kernels::Nvfp4Matrix q_proj;     // [4096, 6656]
    kernels::Nvfp4Matrix k_proj;     // [1024, 6656]
    kernels::Nvfp4Matrix v_proj;     // [1024, 6656]
    kernels::Nvfp4Matrix o_proj;     // [6656, 4096]

    bool gate_up_is_fused = false;
    kernels::Nvfp4Matrix gate_up_fused;  // [39936, 6656]
    kernels::Nvfp4Matrix mlp_gate_proj;
    kernels::Nvfp4Matrix mlp_up_proj;
    kernels::Nvfp4Matrix mlp_down_proj;  // [6656, 19968]

    DflashConvWeights attention_conv;
    DflashConvWeights mlp_conv;
};

struct DflashWeights {
    bool loaded = false;
    kernels::Nvfp4Matrix fc;                   // [6656, 33280] W4A16 NVFP4
    const __nv_bfloat16* hidden_norm_w = nullptr;  // [6656] plain RMSNorm
    const __nv_bfloat16* norm_w        = nullptr;  // [6656] plain RMSNorm
    std::array<DflashLayerWeights, dims::kDflashLayers> layers;

    // CandidateSelector (all BF16):
    const __nv_bfloat16* pred_codebook     = nullptr;  // [202048, 256]
    const __nv_bfloat16* succ_codebook     = nullptr;  // [202048, 256]
    const __nv_bfloat16* hidden_projection = nullptr;  // [256, 6656]
};

struct VisionLayerWeights {
    const __nv_bfloat16* norm1_w = nullptr;
    const __nv_bfloat16* norm1_b = nullptr;
    const __nv_bfloat16* norm2_w = nullptr;
    const __nv_bfloat16* norm2_b = nullptr;

    // MXFP8 attention projections (+ BF16 bias): fused qkv [4608, 1536] or split q,k,v
    bool qkv_is_fused = false;
    kernels::Mxfp8Matrix qkv_fused;
    kernels::Mxfp8Matrix q_proj;
    kernels::Mxfp8Matrix k_proj;
    kernels::Mxfp8Matrix v_proj;
    kernels::Mxfp8Matrix proj;

    // MLP: fc1 = W4A16 NVFP4 [8960, 1536] + BF16 bias; fc2 = MXFP8 [1536, 8960] + BF16 bias
    kernels::Nvfp4Matrix mlp_fc1;
    const __nv_bfloat16* mlp_fc1_bias = nullptr;
    kernels::Mxfp8Matrix mlp_fc2;
};

struct VisionWeights {
    bool loaded = false;
    const __nv_bfloat16* patch_embedding_w     = nullptr;  // [1536, 1176] BF16
    const __nv_bfloat16* pos_embedding_table   = nullptr;  // [1024, 1536] BF16
    const __nv_bfloat16* ln_pre_w              = nullptr;
    const __nv_bfloat16* ln_pre_b              = nullptr;
    const __nv_bfloat16* ln_post_w             = nullptr;
    const __nv_bfloat16* ln_post_b             = nullptr;
    std::array<VisionLayerWeights, dims::kVisionLayers> layers;

    const __nv_bfloat16* adapter_fc1_w         = nullptr;  // [4096, 6144] BF16
    const __nv_bfloat16* adapter_fc2_w         = nullptr;  // [4096, 4096] BF16
    const __nv_bfloat16* vision_projection_w   = nullptr;  // [6656, 4096] BF16
};

struct LoadedWeights {
    TargetWeights target;
    DflashWeights dflash;
    VisionWeights vision;

    DeviceBuffer target_arena;
    DeviceBuffer dflash_arena;
    DeviceBuffer vision_arena;

    std::size_t target_bytes   = 0;
    std::size_t dflash_bytes   = 0;
    std::size_t vision_bytes   = 0;
    std::uint64_t bytes_read   = 0;
    double load_seconds        = 0.0;

    [[nodiscard]] static LoadedWeights load(const ModelConfig& cfg, bool load_vision,
                                            bool load_dflash, int read_threads,
                                            cudaStream_t stream);
};

}  // namespace glimmerengine::model
