#pragma once

// Parsed Muse Glimmer 1.5 target, vision, and optional DFlash-2 assistant configuration.

#include "core/model_dims.h"

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace glimmerengine::model {

struct TextConfig {
    std::int32_t hidden_size        = dims::kHidden;
    std::int32_t intermediate_size  = dims::kInter;
    std::int32_t num_hidden_layers  = dims::kLayers;
    std::int32_t num_attention_heads = dims::kQHeads;
    std::int32_t num_key_value_heads = dims::kKvHeads;
    std::int32_t head_dim           = dims::kHeadDim;
    std::int32_t vocab_size         = dims::kVocab;
    std::int32_t max_position_embeddings = dims::kMaxPos;
    std::int32_t sliding_window     = dims::kSlidingWindow;
    float rope_theta                = dims::kRopeTheta;
    float rms_norm_eps              = dims::kRmsEps;
    float post_norm_eps             = dims::kPostNormEps;
    float qk_scale_factor           = dims::kQkScaleFactor;
    float attn_scale                = dims::kAttnScale;
    float output_multiplier         = dims::kOutputMultiplier;
    float final_logit_softcapping   = dims::kFinalLogitSoftcap;
    std::int32_t bos_token_id       = dims::kTokBos;
    std::vector<std::int32_t> eos_token_ids{dims::kTokEos, dims::kTokEot};
    std::int32_t pad_token_id       = dims::kTokPad;
    std::int32_t image_token_id     = dims::kTokPatch;
    bool normalize_tok_embeddings   = true;
    bool use_qk_norm                = true;
    bool use_attn_output_gate       = true;
    bool rope_is_neox_style         = true;
};

struct VisionConfig {
    bool present                    = false;
    std::int32_t hidden_size        = dims::kVisionHidden;
    std::int32_t intermediate_size  = dims::kVisionInter;
    std::int32_t num_hidden_layers  = dims::kVisionLayers;
    std::int32_t num_attention_heads = dims::kVisionHeads;
    std::int32_t head_dim           = dims::kVisionHeadDim;
    std::int32_t patch_size         = dims::kVisionPatchSize;
    std::int32_t patch_temporal     = dims::kVisionPatchTemporal;
    std::int32_t merge_size         = dims::kVisionMergeSize;
    std::int32_t pos_emb_height     = dims::kVisionPosEmbSide;
    std::int32_t pos_emb_width      = dims::kVisionPosEmbSide;
    std::int32_t out_hidden_size    = dims::kVisionOutHidden;
    std::int32_t projector_hidden_size = dims::kVisionAdapterHidden;
    float layer_norm_eps            = dims::kVisionLayerNormEps;
    float rope_theta                = dims::kVisionRopeTheta;
    bool use_ij_pos_encoding        = true;
};

struct DflashConfig {
    bool present                    = false;
    std::filesystem::path dir;
    std::int32_t hidden_size        = dims::kDflashHidden;
    std::int32_t intermediate_size  = dims::kDflashInter;
    std::int32_t num_hidden_layers  = dims::kDflashLayers;
    std::int32_t num_attention_heads = dims::kDflashQHeads;
    std::int32_t num_key_value_heads = dims::kDflashKvHeads;
    std::int32_t head_dim           = dims::kDflashHeadDim;
    std::int32_t sliding_window     = dims::kDflashWindow;
    float rope_theta                = dims::kDflashRopeTheta;
    float rms_norm_eps              = dims::kDflashRmsEps;
    std::int32_t block_size         = dims::kDflashBlockSize;
    std::int32_t mask_token_id      = dims::kDflashMaskTokenId;
    std::int32_t conv_kernel_size   = dims::kDflashConvKernel;
    std::int32_t conv_group_size    = dims::kDflashConvGroup;
    std::int32_t selector_rank      = dims::kDflashSelectorRank;
    std::int32_t selector_top_k     = dims::kDflashSelectorTopK;
    float output_multiplier         = 1.0f;
    float final_logit_softcapping   = 0.0f;
    std::vector<std::int32_t> target_layer_ids{1, 13, 25, 37, 49};
};

struct ModelConfig {
    std::string architecture;
    std::string model_name;
    std::filesystem::path model_dir;
    TextConfig text;
    VisionConfig vision;
    DflashConfig dflash;

    [[nodiscard]] static ModelConfig load(const std::filesystem::path& model_dir,
                                          const std::filesystem::path& dflash_dir = {});
};

}  // namespace glimmerengine::model
