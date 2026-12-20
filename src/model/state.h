#pragma once

// GPU KV caches (13-layer paged Global KV + 39-layer SWA-2048 active/checkpoint pools +
// 5-layer DFlash-2 SWA-2048 pools) and per-slot execution/sampling device state.

#include "core/arena.h"
#include "core/model_dims.h"
#include "glimmerengine/types.h"
#include "kernels/attention/attention.h"
#include "kernels/common/spec_tree.h"
#include "kernels/dflash/dflash.h"
#include "kernels/head/head.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace glimmerengine::model {

struct PoolSizing {
    std::int32_t max_running_slots   = 1;
    std::int32_t swa_ckpt_slots      = 0;
    std::int32_t dflash_ckpt_slots   = 0;
    std::int32_t global_kv_pages     = 0;  // 64 tokens per page
    std::int32_t max_pages_per_slot  = 0;
    std::size_t global_kv_bytes      = 0;
    std::size_t swa_pool_bytes       = 0;
    std::size_t dflash_pool_bytes    = 0;
};

// Compute safe pool sizes from current free VRAM, leaving `headroom_bytes` (default 1.5 GiB)
// for workspace, CUDA graphs, vision activations, and driver overhead.
[[nodiscard]] PoolSizing compute_pool_sizing(const EngineOptions& opts, bool has_dflash,
                                             std::size_t free_vram_bytes,
                                             std::size_t workspace_bytes,
                                             std::size_t headroom_bytes = std::size_t(1536) << 20);

struct DeviceSpecSlotState {
    std::int32_t anchor          = 0;
    std::int32_t length          = 0;
    std::int32_t base_pos        = 0;
    std::int32_t extent          = 0;
    std::int32_t draft_kind      = 0;  // 0 = one-hot / lookup, 1 = coupled DFlash-2
    std::int32_t licensed_count  = 0;
    std::int32_t accepted        = 0;
    std::int32_t drafts[dims::kDflashDraftSlots]{};
    std::int32_t licensed_tokens[dims::kDflashBlockSize]{};
    kernels::DraftDistribution draft_dists[dims::kDflashDraftSlots]{};
    kernels::SpecTreeDesc tree{};
    kernels::SpecTreeCommit tree_commit{};
};

struct ModelState {
    PoolSizing sizing;
    KvCacheStorage kv_storage = KvCacheStorage::Nvfp4;

    // 13-layer paged global KV pool
    DeviceBuffer global_kv_buf;
    kernels::GlobalKvPoolView global_kv;

    // 39-layer SWA-2048 cyclic BF16 pools (active running slots + radix checkpoint slots)
    DeviceBuffer swa_active_buf;
    kernels::SwaKvPoolView swa_active;
    DeviceBuffer swa_ckpt_buf;
    kernels::SwaKvPoolView swa_ckpt;

    // 5-layer DFlash-2 SWA-2048 cyclic BF16 pools (active + tip checkpoints)
    DeviceBuffer dflash_active_buf;
    kernels::DflashKvPoolView dflash_active;
    DeviceBuffer dflash_ckpt_buf;
    kernels::DflashKvPoolView dflash_ckpt;

    // Device block tables: [max_running_slots, max_pages_per_slot] int32
    DeviceBuffer block_tables_buf;
    std::int32_t* block_tables = nullptr;
    std::int32_t block_table_stride = 0;

    // Per-slot token occurrence counts for penalties: [max_running_slots, vocab] int32
    DeviceBuffer token_counts_buf;
    std::int32_t* token_counts = nullptr;

    // Per-slot speculative state on device: [max_running_slots] DeviceSpecSlotState
    DeviceBuffer spec_slots_buf;
    DeviceSpecSlotState* spec_slots = nullptr;

    // Host mirror of block tables for fast incremental updates
    std::vector<std::vector<std::int32_t>> host_block_tables;

    [[nodiscard]] static ModelState allocate(const PoolSizing& sizing, KvCacheStorage storage,
                                             bool has_dflash);

    void set_slot_pages(std::int32_t slot, std::uint32_t offset,
                        const std::vector<std::int32_t>& pages, cudaStream_t stream);
    void clear_slot_token_counts(std::int32_t slot, cudaStream_t stream);
    void zero_active_swa_slot(std::int32_t slot, cudaStream_t stream);
    void zero_active_dflash_slot(std::int32_t slot, cudaStream_t stream);

    [[nodiscard]] std::int32_t* slot_token_counts(std::int32_t slot) const noexcept {
        return token_counts + static_cast<std::size_t>(slot) * dims::kVocab;
    }
    [[nodiscard]] DeviceSpecSlotState* slot_spec(std::int32_t slot) const noexcept {
        return spec_slots + slot;
    }
};

}  // namespace glimmerengine::model
