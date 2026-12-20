// Adapted for glimmerengine from chonkengine-dual-sparks/include/chonkengine/engine.h. See NOTICE.
#pragma once

#include <glimmerengine/types.h>

#include <chrono>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace glimmerengine {

class Engine;

class PreparedPrompt {
public:
    PreparedPrompt();
    PreparedPrompt(const PreparedPrompt&);
    PreparedPrompt& operator=(const PreparedPrompt&);
    PreparedPrompt(PreparedPrompt&&) noexcept;
    PreparedPrompt& operator=(PreparedPrompt&&) noexcept;
    ~PreparedPrompt();

    [[nodiscard]] const PromptSummary& summary() const noexcept;
    [[nodiscard]] const PromptPreparationStats& stats() const noexcept;
    [[nodiscard]] bool valid() const noexcept { return state_ != nullptr; }

private:
    struct State;
    std::shared_ptr<State> state_;
    friend class Engine;
};

class GenerationHandle {
public:
    GenerationHandle();
    GenerationHandle(const GenerationHandle&)            = delete;
    GenerationHandle& operator=(const GenerationHandle&) = delete;
    GenerationHandle(GenerationHandle&&) noexcept;
    GenerationHandle& operator=(GenerationHandle&&) noexcept;
    ~GenerationHandle();

    [[nodiscard]] bool valid() const noexcept { return state_ != nullptr; }
    void cancel() noexcept;
    GenerationResult wait(OutputSink* sink = nullptr);

private:
    struct State;
    std::shared_ptr<State> state_;
    friend class Engine;
};

class Engine {
public:
    explicit Engine(EngineOptions options);
    Engine(const Engine&)            = delete;
    Engine& operator=(const Engine&) = delete;
    Engine(Engine&&) noexcept;
    Engine& operator=(Engine&&) noexcept;
    ~Engine();

    [[nodiscard]] PreparedPrompt prepare(PromptInput input,
                                         const PreparationControl& control = {}) const;
    [[nodiscard]] PreparedPrompt prepare_tokens(std::span<const TokenId> token_ids,
                                                bool allow_prefix_reuse = true) const;
    [[nodiscard]] std::uint32_t count_tokens(PromptInput input,
                                             const PreparationControl& control = {}) const;
    [[nodiscard]] ModelSamplingDefaults sampling_defaults() const;

    [[nodiscard]] GenerationHandle
    submit(PreparedPrompt prompt, RequestOptions options,
           OutputConsumerMode consumer_mode                       = OutputConsumerMode::Aggregate,
           GenerationObservationOptions observation               = {},
           std::chrono::steady_clock::time_point pending_deadline = {});

    GenerationResult generate(PreparedPrompt prompt, RequestOptions options,
                              OutputSink* sink                     = nullptr,
                              const CancellationView& cancellation = {});

    [[nodiscard]] const EngineOptions& options() const;
    [[nodiscard]] LoadSummary load_summary() const;
    [[nodiscard]] MemorySummary memory_summary() const;
    [[nodiscard]] RuntimeStats runtime_stats() const;
    [[nodiscard]] bool is_available() const;
    [[nodiscard]] bool has_failed() const;

    void request_stop();
    void reset_memory_peaks() noexcept;

    void note_prepare_begin() const noexcept;
    void note_prepare_end() const noexcept;

private:
    class Impl;
    std::shared_ptr<Impl> impl_;
    friend class GenerationHandle;
};

}  // namespace glimmerengine
