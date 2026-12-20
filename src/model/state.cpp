#include "model/state.h"

#include "core/device.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <stdexcept>

namespace glimmerengine::model {
namespace {

constexpr std::size_t align256(std::size_t v) noexcept { return (v + 255u) & ~std::size_t{255u}; }

std::size_t global_kv_bytes_per_page(KvCacheStorage storage) noexcept {
    switch (storage) {
    case KvCacheStorage::Nvfp4: return dims::kGlobalKvBytesPerTokNvfp4 * kernels::kKvPageSize;
    case KvCacheStorage::Fp8:   return dims::kGlobalKvBytesPerTokFp8 * kernels::kKvPageSize;
    case KvCacheStorage::BF16:  return dims::kGlobalKvBytesPerTokBf16 * kernels::kKvPageSize;
    }
    return dims::kGlobalKvBytesPerTokNvfp4 * kernels::kKvPageSize;
}

constexpr std::size_t kDflashRingBytesPerSlot =
    std::size_t(dims::kDflashLayers) * dims::kDflashWindow * 2u *
    dims::kDflashKvHeads * dims::kDflashHeadDim * sizeof(__nv_bfloat16);  // 40 MiB

}  // namespace

PoolSizing compute_pool_sizing(const EngineOptions& opts, bool has_dflash,
                               std::size_t free_vram_bytes, std::size_t workspace_bytes,
                               std::size_t headroom_bytes) {
    PoolSizing s;
    s.max_running_slots = std::clamp<std::int32_t>(
        static_cast<std::int32_t>(opts.max_running_requests), 1, dims::kMaxRunning);
    s.max_pages_per_slot = static_cast<std::int32_t>(
        (opts.max_context + kernels::kKvPageSize - 1) / kernels::kKvPageSize);

    const std::size_t per_slot_active_bytes =
        dims::kSwaRingBytesPerSeq + (has_dflash ? kDflashRingBytesPerSlot : 0u) +
        std::size_t(dims::kVocab) * sizeof(std::int32_t) +
        std::size_t(s.max_pages_per_slot) * sizeof(std::int32_t);

    const std::size_t reserved = workspace_bytes + headroom_bytes;
    if (free_vram_bytes <= reserved + per_slot_active_bytes) {
        throw StartupError("Insufficient GPU VRAM for workspace + active SWA slot");
    }
    std::size_t budget = free_vram_bytes - reserved;

    // Shrink max_running_slots if budget cannot hold both active slots and minimum KV pages.
    const std::size_t page_bytes = global_kv_bytes_per_page(opts.kv_cache);
    const std::size_t min_kv_bytes = std::size_t(64) * page_bytes;  // >= 4096 tokens
    while (s.max_running_slots > 1 &&
           static_cast<std::size_t>(s.max_running_slots) * per_slot_active_bytes + min_kv_bytes >
               budget) {
        --s.max_running_slots;
    }
    budget -= static_cast<std::size_t>(s.max_running_slots) * per_slot_active_bytes;

    // Split remaining budget between SWA/DFlash prefix checkpoint slots and Global KV pages.
    const std::size_t ckpt_slot_bytes =
        dims::kSwaRingBytesPerSeq + (has_dflash ? kDflashRingBytesPerSlot : 0u);

    if (opts.swa_checkpoint_slots > 0) {
        s.swa_ckpt_slots = static_cast<std::int32_t>(opts.swa_checkpoint_slots);
    } else {
        // Reserve ~25% of remaining budget for radix prefix checkpoints (capped at 32 slots),
        // leaving ~75% for up to 1M+ tokens of NVFP4 global KV!
        const std::size_t ckpt_budget = budget / 4;
        s.swa_ckpt_slots = std::clamp<std::int32_t>(
            static_cast<std::int32_t>(ckpt_budget / ckpt_slot_bytes), 4, 32);
    }
    while (s.swa_ckpt_slots > 0 &&
           static_cast<std::size_t>(s.swa_ckpt_slots) * ckpt_slot_bytes + min_kv_bytes > budget) {
        --s.swa_ckpt_slots;
    }
    s.dflash_ckpt_slots = has_dflash ? s.swa_ckpt_slots : 0;
    budget -= static_cast<std::size_t>(s.swa_ckpt_slots) * ckpt_slot_bytes;

    const std::int32_t max_fit_pages = static_cast<std::int32_t>(budget / page_bytes);
    if (opts.kv_cache_pages > 0) {
        s.global_kv_pages = std::min<std::int32_t>(
            static_cast<std::int32_t>(opts.kv_cache_pages), max_fit_pages);
    } else {
        // Cap at max_running * max_pages_per_slot (no point allocating more than max_context * slots)
        const std::int64_t cap_pages =
            static_cast<std::int64_t>(s.max_running_slots + 2) * s.max_pages_per_slot;
        s.global_kv_pages = static_cast<std::int32_t>(
            std::min<std::int64_t>(max_fit_pages, std::max<std::int64_t>(cap_pages, 16384)));
    }
    if (s.global_kv_pages < 16) {
        throw StartupError("Insufficient VRAM for global KV pool (< 1024 tokens)");
    }

    s.global_kv_bytes   = static_cast<std::size_t>(s.global_kv_pages) * page_bytes;
    s.swa_pool_bytes    = static_cast<std::size_t>(s.max_running_slots + s.swa_ckpt_slots) *
                          dims::kSwaRingBytesPerSeq;
    s.dflash_pool_bytes = has_dflash
                              ? static_cast<std::size_t>(s.max_running_slots + s.dflash_ckpt_slots) *
                                    kDflashRingBytesPerSlot
                              : 0u;
    return s;
}

ModelState ModelState::allocate(const PoolSizing& sizing, KvCacheStorage storage, bool has_dflash) {
    ModelState st;
    st.sizing     = sizing;
    st.kv_storage = storage;

    // 1. Global KV pool
    st.global_kv.storage   = storage;
    st.global_kv.num_pages = sizing.global_kv_pages;
    const std::size_t n_slots =
        static_cast<std::size_t>(sizing.global_kv_pages) * dims::kGlobalLayers *
        kernels::kKvPageSize * dims::kKvHeads;

    if (storage == KvCacheStorage::Nvfp4) {
        const std::size_t code_bytes  = align256(n_slots * dims::kKvNvfp4CodeBytes);
        const std::size_t scale_bytes = align256(n_slots * dims::kKvNvfp4ScaleBytes);
        st.global_kv_buf              = DeviceBuffer(2 * code_bytes + 2 * scale_bytes);
        auto* base                    = static_cast<std::uint8_t*>(st.global_kv_buf.p);
        st.global_kv.k_codes          = base;
        st.global_kv.v_codes          = base + code_bytes;
        st.global_kv.k_scales         = base + 2 * code_bytes;
        st.global_kv.v_scales         = base + 2 * code_bytes + scale_bytes;
    } else if (storage == KvCacheStorage::Fp8) {
        const std::size_t fp8_bytes = align256(n_slots * dims::kHeadDim);
        st.global_kv_buf            = DeviceBuffer(2 * fp8_bytes);
        auto* base                  = static_cast<std::uint8_t*>(st.global_kv_buf.p);
        st.global_kv.k_fp8          = base;
        st.global_kv.v_fp8          = base + fp8_bytes;
    } else {
        const std::size_t bf16_bytes = align256(n_slots * dims::kHeadDim * sizeof(__nv_bfloat16));
        st.global_kv_buf             = DeviceBuffer(2 * bf16_bytes);
        auto* base                   = static_cast<std::uint8_t*>(st.global_kv_buf.p);
        st.global_kv.k_bf16          = reinterpret_cast<__nv_bfloat16*>(base);
        st.global_kv.v_bf16          = reinterpret_cast<__nv_bfloat16*>(base + bf16_bytes);
    }

    // 2. SWA-2048 active & checkpoint pools
    const std::size_t swa_half_per_slot = dims::kSwaRingBytesPerSeq / 2;
    {
        const std::size_t half_total = static_cast<std::size_t>(sizing.max_running_slots) * swa_half_per_slot;
        st.swa_active_buf            = DeviceBuffer(2 * half_total);
        auto* base                   = static_cast<std::uint8_t*>(st.swa_active_buf.p);
        st.swa_active.max_slots      = sizing.max_running_slots;
        st.swa_active.k_ring         = reinterpret_cast<__nv_bfloat16*>(base);
        st.swa_active.v_ring         = reinterpret_cast<__nv_bfloat16*>(base + half_total);
    }
    if (sizing.swa_ckpt_slots > 0) {
        const std::size_t half_total = static_cast<std::size_t>(sizing.swa_ckpt_slots) * swa_half_per_slot;
        st.swa_ckpt_buf              = DeviceBuffer(2 * half_total);
        auto* base                   = static_cast<std::uint8_t*>(st.swa_ckpt_buf.p);
        st.swa_ckpt.max_slots        = sizing.swa_ckpt_slots;
        st.swa_ckpt.k_ring           = reinterpret_cast<__nv_bfloat16*>(base);
        st.swa_ckpt.v_ring           = reinterpret_cast<__nv_bfloat16*>(base + half_total);
    }

    // 3. DFlash-2 SWA-2048 active & checkpoint pools
    if (has_dflash) {
        const std::size_t df_half_per_slot = kDflashRingBytesPerSlot / 2;
        const std::size_t half_active = static_cast<std::size_t>(sizing.max_running_slots) * df_half_per_slot;
        st.dflash_active_buf          = DeviceBuffer(2 * half_active);
        auto* base                    = static_cast<std::uint8_t*>(st.dflash_active_buf.p);
        st.dflash_active.max_slots    = sizing.max_running_slots;
        st.dflash_active.k_ring       = reinterpret_cast<__nv_bfloat16*>(base);
        st.dflash_active.v_ring       = reinterpret_cast<__nv_bfloat16*>(base + half_active);

        if (sizing.dflash_ckpt_slots > 0) {
            const std::size_t half_ckpt = static_cast<std::size_t>(sizing.dflash_ckpt_slots) * df_half_per_slot;
            st.dflash_ckpt_buf          = DeviceBuffer(2 * half_ckpt);
            auto* cbase                 = static_cast<std::uint8_t*>(st.dflash_ckpt_buf.p);
            st.dflash_ckpt.max_slots    = sizing.dflash_ckpt_slots;
            st.dflash_ckpt.k_ring       = reinterpret_cast<__nv_bfloat16*>(cbase);
            st.dflash_ckpt.v_ring       = reinterpret_cast<__nv_bfloat16*>(cbase + half_ckpt);
        }
    }

    // 4. Block tables, token counts, speculative slot states
    st.block_table_stride = sizing.max_pages_per_slot;
    st.block_tables_buf   = DeviceBuffer(
        static_cast<std::size_t>(sizing.max_running_slots) * st.block_table_stride * sizeof(std::int32_t));
    st.block_tables_buf.fill(0);
    st.block_tables = static_cast<std::int32_t*>(st.block_tables_buf.p);
    st.host_block_tables.assign(sizing.max_running_slots,
                                std::vector<std::int32_t>(st.block_table_stride, 0));

    st.token_counts_buf = DeviceBuffer(
        static_cast<std::size_t>(sizing.max_running_slots) * dims::kVocab * sizeof(std::int32_t));
    st.token_counts_buf.fill(0);
    st.token_counts = static_cast<std::int32_t*>(st.token_counts_buf.p);

    st.spec_slots_buf = DeviceBuffer(
        static_cast<std::size_t>(sizing.max_running_slots) * sizeof(DeviceSpecSlotState));
    st.spec_slots_buf.fill(0);
    st.spec_slots = static_cast<DeviceSpecSlotState*>(st.spec_slots_buf.p);

    spdlog::info("Allocated KV pools: global={} pages ({} tok, {:.2f} GiB {}), "
                 "SWA={} active + {} ckpt ({:.2f} GiB), DFlash={:.2f} GiB",
                 sizing.global_kv_pages,
                 static_cast<std::int64_t>(sizing.global_kv_pages) * kernels::kKvPageSize,
                 double(sizing.global_kv_bytes) / double(1ull << 30),
                 kv_cache_storage_name(storage),
                 sizing.max_running_slots, sizing.swa_ckpt_slots,
                 double(sizing.swa_pool_bytes) / double(1ull << 30),
                 double(sizing.dflash_pool_bytes) / double(1ull << 30));
    return st;
}

void ModelState::set_slot_pages(std::int32_t slot, std::uint32_t offset,
                                const std::vector<std::int32_t>& pages, cudaStream_t stream) {
    if (pages.empty()) return;
    auto& hbt = host_block_tables.at(slot);
    if (offset + pages.size() > hbt.size()) {
        throw std::out_of_range("set_slot_pages: exceeds max_pages_per_slot");
    }
    std::copy(pages.begin(), pages.end(), hbt.begin() + offset);
    CUDA_CHECK(cudaMemcpyAsync(
        block_tables + static_cast<std::size_t>(slot) * block_table_stride + offset,
        pages.data(), pages.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));
}

void ModelState::clear_slot_token_counts(std::int32_t slot, cudaStream_t stream) {
    CUDA_CHECK(cudaMemsetAsync(slot_token_counts(slot), 0,
                               std::size_t(dims::kVocab) * sizeof(std::int32_t), stream));
}

void ModelState::zero_active_swa_slot(std::int32_t slot, cudaStream_t stream) {
    const std::size_t half = dims::kSwaRingBytesPerSeq / 2;
    const std::size_t off  = static_cast<std::size_t>(slot) * (half / sizeof(__nv_bfloat16));
    CUDA_CHECK(cudaMemsetAsync(swa_active.k_ring + off, 0, half, stream));
    CUDA_CHECK(cudaMemsetAsync(swa_active.v_ring + off, 0, half, stream));
}

void ModelState::zero_active_dflash_slot(std::int32_t slot, cudaStream_t stream) {
    if (dflash_active.k_ring == nullptr) return;
    const std::size_t half = kDflashRingBytesPerSlot / 2;
    const std::size_t off  = static_cast<std::size_t>(slot) * (half / sizeof(__nv_bfloat16));
    CUDA_CHECK(cudaMemsetAsync(dflash_active.k_ring + off, 0, half, stream));
    CUDA_CHECK(cudaMemsetAsync(dflash_active.v_ring + off, 0, half, stream));
}

}  // namespace glimmerengine::model
