#pragma once

/**
 * @file ContextGauge.hpp
 * @brief How full one conversation's context window is.
 *
 * Holds what counting it needs beside the messages: the prompt sizes each
 * provider reported, the size of the tools last offered, and where automatic
 * compaction starts. The conversation, its provider and its model stay the
 * owner's, which passes them in.
 *
 * Not synchronised: its owner guards it with the lock that guards the
 * conversation it counts.
 */

#include "ContextWindowTracker.hpp"

#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace core::context {

/// The provider and model a conversation is counted for.
struct ContextTarget {
    const std::shared_ptr<core::llm::LLMProvider>& provider;
    std::string_view model;
};

class ContextGauge {
public:
    using Messages = std::vector<core::llm::Message>;

    /// The count refresh() last took.
    [[nodiscard]] const ContextWindowSnapshot& snapshot() const noexcept { return snapshot_; }

    /// Counts @p history again: the system prompt and the tools take the same
    /// window the conversation does.
    void refresh(const Messages& history, ContextTarget target) noexcept;

    /// Counts @p history for a target that may not be the conversation's own
    /// (a turn keeps the one it started with), without keeping the result.
    [[nodiscard]] ContextWindowSnapshot measure(
        const Messages& history, ContextTarget target) const noexcept;

    /// The conversation moved to another provider or model: a measurement its
    /// history carries for that one may apply again.
    void target_changed() noexcept { restore_pending_ = true; }

    /// Another conversation took the place of the one counted so far. The
    /// tools offered to the old one say nothing about it.
    void conversation_replaced() noexcept;

    /// The tools a request offers.
    void set_offered_tools(std::span<const core::llm::Tool> tools);

    /// Whether anything told what the tools take: a request, or a measurement
    /// @p history carries.
    [[nodiscard]] bool knows_offered_tools(const Messages& history, ContextTarget target) noexcept;

    /// What the offered tools take in a request for @p model.
    [[nodiscard]] std::size_t tool_tokens(std::string_view model) const noexcept;

    /// Records what the provider behind @p key (LLMProvider::context_key)
    /// measured for a request, on the last message of @p history it carried
    /// as well.
    void record(std::string key, const ContextMeasurement& measurement, Messages& history);

    void set_compaction_policy(CompactionTriggerPolicy policy, ContextTarget target) noexcept;

    /// Whether @p history is due for automatic compaction once
    /// @p incoming_tokens join it (ContextWindowTracker::compaction_decision).
    [[nodiscard]] bool compaction_due(
        const Messages& history, ContextTarget target, std::size_t incoming_tokens) noexcept;

private:
    /// Adopts what @p history carries for @p target, once after either changed.
    void restore(const Messages& history, ContextTarget target) noexcept;
    void refresh_compaction_start(ContextTarget target) noexcept;

    ContextWindowSnapshot snapshot_;
    /// Kept per target (provider, endpoint, model), so a switch or a turn
    /// served elsewhere never borrows another tokenizer's numbers.
    ContextCalibration calibration_;
    /// ContextWindowTracker::tool_chars of the tools last offered; nullopt
    /// until a request or the history tells.
    std::optional<std::size_t> tool_chars_;
    /// The history or its target changed since restore() last looked.
    bool restore_pending_ = true;
    CompactionTriggerPolicy compaction_policy_{
        .configured_token_threshold = 0,
        .use_model_aware_default_threshold = false,
    };
};

} // namespace core::context
