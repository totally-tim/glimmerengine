#pragma once

// Sampling & speculative verification workspace for Muse Glimmer 1.5 (vocab 202,048).
// Supports exact top_k up to 64 (matching Muse Glimmer generation_config.json default top_k=64),
// continuous-batching B up to 32, and speculative verification up to 16 columns/nodes.

#include "kernels/common/math.h"

#include <cstddef>
#include <cstdint>

namespace glimmerengine::kernels {

inline constexpr int kSamplerBlock        = 256;
inline constexpr int kSamplerMaxTiles     = 64;
inline constexpr int kSamplerCandidateCap = 64;  // exact top_k=64 support!
inline constexpr int kSamplerMaxColumns   = 32;

struct SamplingWorkspace {
    unsigned long long* partial_keys         = nullptr;  // [cols][kSamplerMaxTiles][64]
    std::int32_t* dist_idx                   = nullptr;  // [cols][64]
    float* dist_prob                         = nullptr;  // [cols][64]
    std::int32_t* dist_support               = nullptr;  // [cols]
    std::int32_t* speculative_finalize_count = nullptr;  // [1]
};

struct SamplingWorkspaceLayout {
    std::size_t partial_keys               = 0;
    std::size_t dist_idx                   = 0;
    std::size_t dist_prob                  = 0;
    std::size_t dist_support               = 0;
    std::size_t speculative_finalize_count = 0;
    std::size_t bytes                      = 0;

    [[nodiscard]] SamplingWorkspace bind(void* backing) const {
        auto* base = static_cast<unsigned char*>(backing);
        return {
            reinterpret_cast<unsigned long long*>(base + partial_keys),
            reinterpret_cast<std::int32_t*>(base + dist_idx),
            reinterpret_cast<float*>(base + dist_prob),
            reinterpret_cast<std::int32_t*>(base + dist_support),
            reinterpret_cast<std::int32_t*>(base + speculative_finalize_count),
        };
    }
};

inline SamplingWorkspaceLayout make_sampling_workspace_layout(std::int32_t max_columns) {
    SamplingWorkspaceLayout out;
    std::size_t offset = 0;
    const auto add     = [&](std::size_t bytes) {
        const std::size_t at = offset;
        offset               = align_up<256>(offset + bytes);
        return at;
    };
    out.partial_keys = add(sizeof(unsigned long long) * kSamplerCandidateCap *
                           kSamplerMaxTiles * static_cast<std::size_t>(max_columns));
    out.dist_idx     = add(sizeof(std::int32_t) * kSamplerCandidateCap *
                           static_cast<std::size_t>(max_columns));
    out.dist_prob    = add(sizeof(float) * kSamplerCandidateCap *
                           static_cast<std::size_t>(max_columns));
    out.dist_support = add(sizeof(std::int32_t) * static_cast<std::size_t>(max_columns));
    out.speculative_finalize_count = add(sizeof(std::int32_t));
    out.bytes                      = offset;
    return out;
}

}  // namespace glimmerengine::kernels
