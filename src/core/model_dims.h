#pragma once

// Exact dimensions, layer schedule, and special tokens of Muse Glimmer 1.5 30B NVFP4
// (meta-models/Muse-Glimmer-1.5-30B-NVFP4 + meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant).
// Verified directly against config.json, hf_quant_config.json, qat_quantization_spec.json,
// safetensors headers, tokenizer.json, and SGLang PR #59492.

#include <array>
#include <cstdint>

namespace glimmerengine::dims {

// -----------------------------------------------------------------------------
// Language Model (52-layer Dense Causal Transformer)
// -----------------------------------------------------------------------------
inline constexpr std::int32_t kHidden        = 6656;
inline constexpr std::int32_t kInter         = 19968;
inline constexpr std::int32_t kGateUpRows    = 2 * kInter;  // 39936
inline constexpr std::int32_t kLayers        = 52;
inline constexpr std::int32_t kGlobalLayers  = 13;  // layers 3, 7, 11, ..., 51 (NoPE)
inline constexpr std::int32_t kSwaLayers     = 39;  // remaining layers (SWA-2048 + RoPE)
inline constexpr std::int32_t kVocab         = 202048;
inline constexpr std::int32_t kVocabPadded   = 202112;  // 128-aligned for NVFP4 kernels (+64 rows)
inline constexpr std::int32_t kMaxPos        = 1048576;

inline constexpr std::int32_t kQHeads        = 32;
inline constexpr std::int32_t kKvHeads       = 2;
inline constexpr std::int32_t kGqaGroup      = kQHeads / kKvHeads;  // 16
inline constexpr std::int32_t kHeadDim       = 128;
inline constexpr std::int32_t kQProjRows     = kQHeads * kHeadDim;   // 4096
inline constexpr std::int32_t kKvProjRows    = kKvHeads * kHeadDim;  // 256
inline constexpr std::int32_t kGateProjRows  = kQProjRows;           // 4096
// Fused [Q, K, V, Gate] projection rows: 4096 + 256 + 256 + 4096 = 8704 (= 68 * 128).
inline constexpr std::int32_t kQkvgRows      = kQProjRows + 2 * kKvProjRows + kGateProjRows;

inline constexpr std::int32_t kSlidingWindow = 2048;  // visible distance < 2048 (keys in [pos-2047, pos])
inline constexpr float kRopeTheta            = 500000.0f;
inline constexpr float kRmsEps               = 1e-5f;
inline constexpr float kPostNormEps          = 1e-8f;
// HF config.json stores qk_scale_factor = 3.87; effective attention scale is 3.87 / sqrt(128).
inline constexpr float kQkScaleFactor        = 3.87f;
inline constexpr float kAttnScale            = 0.34206290328408164f;  // 3.87 / sqrt(128.0)
inline constexpr float kOutputMultiplier     = 0.19611613513818404f;  // 1 / sqrt(26)
inline constexpr float kFinalLogitSoftcap    = 20.0f;

// Layer pattern: [sliding, sliding, sliding, full] x 13.
[[nodiscard]] constexpr bool is_global_layer(std::int32_t layer) noexcept {
    return (layer & 3) == 3;
}
[[nodiscard]] constexpr bool is_swa_layer(std::int32_t layer) noexcept {
    return !is_global_layer(layer);
}
[[nodiscard]] constexpr std::int32_t global_layer_index(std::int32_t layer) noexcept {
    return is_global_layer(layer) ? (layer >> 2) : -1;
}
[[nodiscard]] constexpr std::int32_t swa_layer_index(std::int32_t layer) noexcept {
    return is_swa_layer(layer) ? (layer - (layer >> 2)) : -1;
}

static_assert(kHidden % 128 == 0);
static_assert(kInter % 128 == 0);
static_assert(kQkvgRows == 8704 && kQkvgRows % 128 == 0);
static_assert(kVocabPadded % 128 == 0 && kVocabPadded >= kVocab);
static_assert(is_swa_layer(0) && swa_layer_index(0) == 0);
static_assert(is_global_layer(3) && global_layer_index(3) == 0);
static_assert(is_global_layer(51) && global_layer_index(51) == 12);
static_assert(is_swa_layer(50) && swa_layer_index(50) == 38);

// -----------------------------------------------------------------------------
// NVFP4 Weight & Global KV Cache Constants
// -----------------------------------------------------------------------------
inline constexpr std::int32_t kNvfp4GroupSize     = 16;
inline constexpr std::int32_t kKvNvfp4CodeBytes   = kHeadDim / 2;               // 64 B/head/tok
inline constexpr std::int32_t kKvNvfp4ScaleBytes  = kHeadDim / kNvfp4GroupSize; // 8 B/head/tok
// Global KV per token across all 13 global layers (K + V, Hkv=2, D=128):
//   NVFP4 (QAT-native, unit global scale 1.0): 13 * 2 * 2 * (64 + 8) = 3,744 B/tok (3.656 KiB/tok)
//   FP8   (E4M3 per head):                     13 * 2 * 2 * 128      = 6,656 B/tok (6.500 KiB/tok)
//   BF16  (exact reference):                   13 * 2 * 2 * 256      = 13,312 B/tok (13.000 KiB/tok)
inline constexpr std::size_t kGlobalKvBytesPerTokNvfp4 =
    std::size_t(kGlobalLayers) * 2u * std::size_t(kKvHeads) *
    std::size_t(kKvNvfp4CodeBytes + kKvNvfp4ScaleBytes);
inline constexpr std::size_t kGlobalKvBytesPerTokFp8 =
    std::size_t(kGlobalLayers) * 2u * std::size_t(kKvHeads) * std::size_t(kHeadDim);
inline constexpr std::size_t kGlobalKvBytesPerTokBf16 =
    std::size_t(kGlobalLayers) * 2u * std::size_t(kKvHeads) * std::size_t(kHeadDim) * 2u;

// 39 SWA-2048 layers (BF16 cyclic ring) per active sequence or prefix snapshot:
//   39 * 2048 * 2 (K+V) * 2 (Hkv) * 128 * 2 B = 81,788,928 B = 78.00 MiB.
inline constexpr std::size_t kSwaRingBytesPerSeq =
    std::size_t(kSwaLayers) * std::size_t(kSlidingWindow) * 2u *
    std::size_t(kKvHeads) * std::size_t(kHeadDim) * 2u;

static_assert(kGlobalKvBytesPerTokNvfp4 == 3744);
static_assert(kGlobalKvBytesPerTokBf16 == 13312);
static_assert(kSwaRingBytesPerSeq == 81788928);

// -----------------------------------------------------------------------------
// DFlash-2 Drafter (Muse-Glimmer-1.5-30B-NVFP4-assistant)
// -----------------------------------------------------------------------------
inline constexpr std::int32_t kDflashLayers       = 5;
inline constexpr std::int32_t kDflashHidden       = kHidden;  // 6656
inline constexpr std::int32_t kDflashInter        = kInter;   // 19968
inline constexpr std::int32_t kDflashQHeads       = 32;
inline constexpr std::int32_t kDflashKvHeads      = 8;
inline constexpr std::int32_t kDflashHeadDim      = 128;
inline constexpr std::int32_t kDflashBlockSize    = 16;  // 1 anchor + 15 draft slots
inline constexpr std::int32_t kDflashDraftSlots   = kDflashBlockSize - 1;  // 15
inline constexpr std::int32_t kDflashWindow       = 2048;
inline constexpr std::int32_t kDflashConvKernel   = 2;
inline constexpr std::int32_t kDflashConvGroup    = 16;
inline constexpr std::int32_t kDflashConvGroups   = kDflashHidden / kDflashConvGroup;  // 416
inline constexpr std::int32_t kDflashConvProjRows = 2 * kDflashConvKernel * kDflashConvGroups;  // 1664
inline constexpr std::int32_t kDflashSelectorRank = 256;
inline constexpr std::int32_t kDflashSelectorTopK = 16;
inline constexpr std::int32_t kDflashMaskTokenId  = 201818;
inline constexpr float kDflashRopeTheta           = 500000.0f;
inline constexpr float kDflashRmsEps              = 1e-5f;
inline constexpr std::array<std::int32_t, kDflashLayers> kDflashTapLayers = {1, 13, 25, 37, 49};
inline constexpr std::int32_t kDflashFcInCols     = kDflashLayers * kDflashHidden;  // 33280

static_assert(kDflashConvProjRows == 1664);
static_assert(kDflashFcInCols == 33280 && kDflashFcInCols % 128 == 0);

// -----------------------------------------------------------------------------
// Perception Encoder (ViT-G/14, 50 layers, mixed W4A16_NVFP4 + MXFP8)
// -----------------------------------------------------------------------------
inline constexpr std::int32_t kVisionHidden         = 1536;
inline constexpr std::int32_t kVisionInter          = 8960;
inline constexpr std::int32_t kVisionLayers         = 50;
inline constexpr std::int32_t kVisionHeads          = 16;
inline constexpr std::int32_t kVisionHeadDim        = kVisionHidden / kVisionHeads;  // 96
inline constexpr std::int32_t kVisionPatchSize      = 14;
inline constexpr std::int32_t kVisionPatchTemporal  = 2;
inline constexpr std::int32_t kVisionPatchDim       = kVisionPatchTemporal * 3 * kVisionPatchSize * kVisionPatchSize;  // 1176
inline constexpr std::int32_t kVisionMergeSize      = 2;
inline constexpr std::int32_t kVisionPosEmbSide     = 32;  // 32x32 = 1024 learned grid
inline constexpr std::int32_t kVisionWindowSize     = kVisionPosEmbSide * kVisionPatchSize;  // 448
inline constexpr std::int32_t kVisionMaxImageTokens = 4096;  // max merged visual tokens per image
inline constexpr std::int32_t kVisionMaxPatches     = kVisionMaxImageTokens * kVisionMergeSize * kVisionMergeSize;  // 16384
inline constexpr std::int32_t kVisionOutHidden      = kVisionHidden * kVisionMergeSize * kVisionMergeSize;  // 6144
inline constexpr std::int32_t kVisionAdapterHidden  = 4096;
inline constexpr float kVisionLayerNormEps          = 1e-5f;
inline constexpr float kVisionRopeTheta             = 10000.0f;

// Vision layer pattern: [window, window, window, full] x 12 + [window, full] (50 layers total).
[[nodiscard]] constexpr bool is_vision_full_layer(std::int32_t layer) noexcept {
    return (layer == 49) || ((layer & 3) == 3);
}

static_assert(kVisionHeadDim == 96);
static_assert(kVisionPatchDim == 1176);
static_assert(kVisionOutHidden == 6144);
static_assert(is_vision_full_layer(3) && !is_vision_full_layer(48) && is_vision_full_layer(49));

// -----------------------------------------------------------------------------
// Special Token IDs (verified from tokenizer.json / config.json)
// -----------------------------------------------------------------------------
inline constexpr std::int32_t kTokBos               = 200000;  // <|begin_of_text|>
inline constexpr std::int32_t kTokEos               = 200001;  // <|end_of_text|>
inline constexpr std::int32_t kTokEom               = 200007;  // <|eom|>
inline constexpr std::int32_t kTokEot               = 200008;  // <|eot|>
inline constexpr std::int32_t kTokPad               = 200018;  // <|finetune_right_pad|>
inline constexpr std::int32_t kTokStart             = 200022;  // <|start|>
inline constexpr std::int32_t kTokMessage           = 200023;  // <|message|>
inline constexpr std::int32_t kTokImageStart        = 200080;  // <|image_start|>
inline constexpr std::int32_t kTokImageEnd          = 200081;  // <|image_end|>
inline constexpr std::int32_t kTokVidStart          = 200082;  // <|vid_start|>
inline constexpr std::int32_t kTokVidEnd            = 200083;  // <|vid_end|>
inline constexpr std::int32_t kTokVidFrameSep       = 200087;  // <|vid_frame_separator|>
inline constexpr std::int32_t kTokImage             = 200090;  // <|image|>
inline constexpr std::int32_t kTokVideo             = 200091;  // <|video|>
inline constexpr std::int32_t kTokPatch             = 200092;  // <|patch|> (image_token_id in config.json)

// Scheduler / step constants (aligned with chonkengine/qwengine-dual-sparks).
inline constexpr std::int32_t kEosToken             = kTokEot;
inline constexpr std::int32_t kMaxStepTokens        = 16;  // full DFlash-2 block (1 anchor + 15 drafts)
inline constexpr std::int32_t kMaxRunning           = 32;

}  // namespace glimmerengine::dims
