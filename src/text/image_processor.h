// Exact Muse Glimmer 1.5 Image Processor (ViT-G/14, patch=14, merge=2, temporal=2, max_tokens=4096).
// Adapted from chonkengine-dual-sparks/src/text/image_processor.h and SGLang MuseGlimmerImageProcessor.
#pragma once

#include "core/model_dims.h"

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace glimmerengine::text {

struct ProcessedImage {
    // Flattened BF16 patches [grid_h * grid_w, 1176] where 1176 = 2 (temporal) * 3 (RGB) * 14 * 14.
    // Layout matches MuseGlimmerImageProcessor: (grid_t=1, grid_h, grid_w, temporal=2, C=3, ph=14, pw=14).
    std::vector<std::uint16_t> patches_bf16;
    // Retained resized RGB [resized_h * resized_w * 3] for preemption replay after patches are freed.
    std::vector<std::uint8_t> resized_rgb;
    std::int32_t grid_t    = 1;
    std::int32_t grid_h    = 0;  // resized_h / 14 (even)
    std::int32_t grid_w    = 0;  // resized_w / 14 (even)
    std::int32_t resized_h = 0;  // grid_h * 14
    std::int32_t resized_w = 0;  // grid_w * 14
    std::uint64_t content_hash = 0;

    [[nodiscard]] std::int32_t num_patches() const noexcept { return grid_t * grid_h * grid_w; }
    [[nodiscard]] std::int32_t token_rows() const noexcept { return grid_h / dims::kVisionMergeSize; }
    [[nodiscard]] std::int32_t token_cols() const noexcept { return grid_w / dims::kVisionMergeSize; }
    [[nodiscard]] std::int32_t num_image_tokens() const noexcept {
        return grid_t * token_rows() * token_cols();
    }
};

struct ImageProcessOptions {
    std::int32_t patch_size        = dims::kVisionPatchSize;      // 14
    std::int32_t merge_size        = dims::kVisionMergeSize;      // 2
    std::int32_t temporal_patch    = dims::kVisionPatchTemporal;  // 2
    std::int32_t max_image_tokens  = dims::kVisionMaxImageTokens; // 4096
    std::size_t max_encoded_bytes  = 32ULL << 20;
};

struct GlimmerImageGrid {
    std::int32_t grid_h    = 0;  // patch rows (multiple of merge_size)
    std::int32_t grid_w    = 0;  // patch cols (multiple of merge_size)
    std::int32_t resized_h = 0;  // grid_h * patch_size
    std::int32_t resized_w = 0;  // grid_w * patch_size
    std::int32_t num_tokens() const noexcept { return (grid_h / 2) * (grid_w / 2); }
};

// Exact port of MuseGlimmerImageProcessor's get_aspect_ratio_preserving_size(h, w, patch*merge, max_tokens).
[[nodiscard]] GlimmerImageGrid glimmer_image_grid(std::int32_t height, std::int32_t width,
                                                  std::int32_t patch_size = dims::kVisionPatchSize,
                                                  std::int32_t merge_size = dims::kVisionMergeSize,
                                                  std::int32_t max_tokens = dims::kVisionMaxImageTokens);

// Reconstruct BF16 patches from retained resized_rgb (e.g. after preemption).
[[nodiscard]] std::vector<std::uint16_t> replay_image_patches(const ProcessedImage& image);

// Decode a data URI ("data:image/...;base64,...") into Muse Glimmer 1.5 BF16 patches.
[[nodiscard]] ProcessedImage process_image_url(std::string_view url,
                                               const ImageProcessOptions& options = {});

// Decode raw encoded PNG/JPEG/BMP/WebP bytes into Muse Glimmer 1.5 BF16 patches.
[[nodiscard]] ProcessedImage process_image_bytes(const std::uint8_t* data, std::size_t size,
                                                 const ImageProcessOptions& options = {});

// Directly pack an RGB8 buffer [height * width * 3] (useful for tests).
[[nodiscard]] ProcessedImage process_rgb_image(const std::uint8_t* rgb, std::int32_t width,
                                               std::int32_t height,
                                               const ImageProcessOptions& options = {});

}  // namespace glimmerengine::text
