#pragma once

// Muse Glimmer 1.5 Perception Encoder (ViT-G/14) GPU runner.
// Processes `text::ProcessedImage` patches -> [num_vision_tokens, 6656] BF16 embeddings on GPU.

#include "core/arena.h"
#include "model/config.h"
#include "model/weights.h"
#include "text/image_processor.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

namespace glimmerengine::model {

class VisionEncoder {
public:
    VisionEncoder(const VisionConfig& cfg, const VisionWeights& weights);

    // Encode a single preprocessed image into GPU BF16 embeddings [num_vision_tokens, 6656].
    // Returns an owning DeviceBuffer of exact size `num_vision_tokens * 6656 * sizeof(__nv_bfloat16)`.
    [[nodiscard]] DeviceBuffer encode_image(const text::ProcessedImage& img, cudaStream_t stream);

private:
    VisionConfig cfg_;
    const VisionWeights& w_;
};

}  // namespace glimmerengine::model
