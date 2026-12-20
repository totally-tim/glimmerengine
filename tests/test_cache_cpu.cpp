// CPU unit tests for glimmerengine::cache (paged global KV allocator, SWA-2048 snapshot pool,
// TinyLFU RadixTree prefix cache, and continuous-batching Scheduler).

#include "cache/kv_allocator.h"
#include "cache/radix_tree.h"
#include "cache/scheduler.h"
#include "cache/swa_pool_allocator.h"

#include <iostream>
#include <stdexcept>
#include <vector>

using namespace glimmerengine;
using namespace glimmerengine::cache;

#define CHECK(cond)                                                                             \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            throw std::runtime_error(std::string("CHECK failed at line ") +                     \
                                     std::to_string(__LINE__) + ": " #cond);                    \
        }                                                                                       \
    } while (0)

int main() {
    KvBlockAllocator kv_alloc(64);
    ActiveSlotPool active_pool(8);
    SwaCheckpointPool swa_pool(8);
    DFlashTipCache tip_cache(8);
    RadixTree tree(kv_alloc, swa_pool, &tip_cache);

    // Allocate 2 pages (128 tokens) and attach an SWA-2048 snapshot checkpoint.
    std::vector<TokenId> prefix(128);
    for (int i = 0; i < 128; ++i) prefix[static_cast<std::size_t>(i)] = 1000 + i;

    std::vector<std::int32_t> pages;
    CHECK(kv_alloc.alloc_n(2, pages));
    const std::int32_t swa_slot = swa_pool.alloc();
    CHECK(swa_slot >= 0);

    const RadixNodeId leaf = tree.insert_or_attach(tree.root_id(), prefix, pages, swa_slot);
    CHECK(leaf != tree.root_id());

    // Match the same prefix plus a 64-token suffix -> should hit both pages and recover swa_slot.
    std::vector<TokenId> query = prefix;
    for (int i = 0; i < 64; ++i) query.push_back(5000 + i);
    const auto m = tree.match_prefix(query);
    CHECK(m.matched_tokens == 128);
    CHECK(m.swa_ckpt_slot == swa_slot);
    CHECK(m.matched_kv_pages == pages);
    tree.unlock_path(m.locked_node_id);

    // Scheduler smoke: submit a request reusing the warm prefix.
    SchedulerConfig cfg;
    cfg.max_running        = 8;
    cfg.prefill_chunk_size = 256;
    cfg.max_context        = 8192;
    Scheduler sched(cfg, kv_alloc, active_pool, swa_pool, tip_cache, tree);

    RequestSpec spec;
    spec.prompt_tokens  = query;
    spec.max_new_tokens = 16;
    const auto req_id   = sched.submit_request(std::move(spec));
    CHECK(req_id > 0);

    const StepPlan plan = sched.next_step();
    CHECK(plan.kind == StepPlan::Kind::PrefillChunk || plan.kind == StepPlan::Kind::PrefillBatch);

    std::cout << "ALL cache_cpu TESTS PASSED\n";
    return 0;
}
