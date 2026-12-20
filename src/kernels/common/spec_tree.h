#pragma once

// Device/host speculative verification tree descriptor for DFlash-2 (up to 16 nodes, depth <= 16).
// Adapted from qwengine-dual-sparks/src/kernels/common/spec_tree.h. See NOTICE.
// Muse Glimmer has no GDN recurrent state, so tree verification only needs ancestor masks for
// SWA + Global attention and accepted-path KV commit.

#include <cstdint>

#if defined(__CUDACC__)
#define GLIMMER_HD __host__ __device__
#else
#define GLIMMER_HD
#endif

namespace glimmerengine::kernels {

inline constexpr std::int32_t kSpecTreeMaxNodes    = 16;  // 1 anchor + up to 15 drafts
inline constexpr std::int32_t kSpecTreeMaxDepth    = 16;  // linear chain up to depth 15
inline constexpr std::int32_t kSpecTreeMaxChildren = 15;

// Per-sequence speculative tree descriptor.
// Invariant: node 0 is the committed anchor (parent[0] = -1, depth[0] = 0).
// Every node u in [1, num_nodes) satisfies 0 <= parent[u] < u and 1 <= depth[u] < kSpecTreeMaxDepth.
struct alignas(16) SpecTreeDesc {
    std::int32_t num_nodes   = 1;
    std::int32_t max_depth   = 0;
    std::int32_t active_slot = 0;
    std::int32_t pos0        = 0;

    std::int32_t tokens[kSpecTreeMaxNodes]       = {};
    std::int32_t parent[kSpecTreeMaxNodes]       = {};
    std::int32_t depth[kSpecTreeMaxNodes]        = {};
    std::int32_t num_children[kSpecTreeMaxNodes] = {};
    std::int32_t children[kSpecTreeMaxNodes][kSpecTreeMaxChildren] = {};

    // Bitmask of ancestor nodes in [0, num_nodes) visible to node u (always includes node 0 and u).
    std::uint32_t ancestor_mask[kSpecTreeMaxNodes] = {};

    // 0: child sampled from DFlash-2 candidate distribution; 1: deterministic point-mass (lookup/greedy).
    std::uint8_t child_is_point_mass[kSpecTreeMaxNodes][kSpecTreeMaxChildren] = {};
    std::int8_t dist_slot[kSpecTreeMaxNodes] = {};
};

struct alignas(16) SpecTreeCommit {
    std::int32_t count                     = 1;  // accepted path length in [1, 16] (anchor included)
    std::int32_t active_slot               = 0;
    std::int32_t pos0                      = 0;
    std::int32_t bonus_token               = -1;
    std::int32_t path_nodes[kSpecTreeMaxDepth] = {};  // pass indices [0, ..., winning leaf]
    std::int32_t committed_tokens[kSpecTreeMaxDepth] = {};  // emitted tokens (accepted drafts + bonus)
};

GLIMMER_HD inline void spec_tree_build_linear(SpecTreeDesc& desc, std::int32_t active_slot,
                                              std::int32_t pos0, const std::int32_t* tokens,
                                              std::int32_t num_nodes) noexcept {
    desc             = SpecTreeDesc{};
    desc.num_nodes   = num_nodes > kSpecTreeMaxNodes ? kSpecTreeMaxNodes : (num_nodes < 1 ? 1 : num_nodes);
    desc.max_depth   = desc.num_nodes - 1;
    desc.active_slot = active_slot;
    desc.pos0        = pos0;
    std::uint32_t mask = 0u;
    for (std::int32_t i = 0; i < desc.num_nodes; ++i) {
        mask |= (1u << static_cast<unsigned>(i));
        desc.tokens[i]        = tokens[i];
        desc.parent[i]        = i - 1;
        desc.depth[i]         = i;
        desc.ancestor_mask[i] = mask;
        desc.dist_slot[i]     = static_cast<std::int8_t>(i);
        if (i > 0) {
            desc.children[i - 1][0]     = i;
            desc.num_children[i - 1]    = 1;
            desc.child_is_point_mass[i - 1][0] = 0;
        }
    }
}

}  // namespace glimmerengine::kernels
