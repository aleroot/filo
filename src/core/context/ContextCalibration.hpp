#pragma once

#include "../llm/ConversationDigest.hpp"
#include "../llm/Models.hpp"

#include <cstddef>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace core::context {

/// A prompt size a provider reported, and what Filo estimated for the same
/// request.
struct ContextMeasurement {
    std::size_t prompt_tokens = 0;     ///< As reported (cached and uncached input).
    std::size_t estimated_tokens = 0;  ///< Filo's estimate of the history it sent.
    /// Filo's estimate of the tools it offered; nullopt when not recorded.
    std::optional<std::size_t> tool_tokens;
    core::llm::conversation::Anchor anchor; ///< The history it sent.
};

/// Measured prompt sizes, one per measurement target
/// (LLMProvider::context_key: provider, endpoint and model).
///
/// A conversation can move between providers on every turn, and each one
/// tokenizes and frames it differently, so a size one target reported never
/// calibrates another. A target keeps its measurement while it serves other
/// turns: when the conversation returns to it, the measurement still covers
/// the part of the history it saw, and only what was added since is estimated.
/// A history that no longer begins with the measured one (compacted, rewound,
/// edited) is estimated until the target reports again, scaled by how far
/// the estimate was from the last size that target reported.
class ContextCalibration {
public:
    static constexpr std::size_t kMaxTargets = 16;
    static constexpr std::size_t kMinScalingTokens = 1024;

    void record(std::string key, ContextMeasurement measurement);

    /// Records a measurement on @p history as well: on the last message the
    /// measured request carried, when that is where @p history ends. The
    /// measurement then travels with the history, saved and resumed with it.
    void record_on_history(std::string key, ContextMeasurement measurement,
                           std::vector<core::llm::Message>& history);

    /// Adopts the newest measurement @p history carries for @p key that is
    /// newer than what is already held. @p estimate_of gives the estimate
    /// that request's history would take today.
    void restore_from_history(
        std::string_view key,
        std::span<const core::llm::Message> history,
        const std::function<std::size_t(std::span<const core::llm::Message>)>& estimate_of);

    /// Tokens a request takes for @p key, given Filo's @p estimate of its
    /// @p history and @p tool_tokens of its tools; nullopt when no
    /// measurement of @p key says anything about it.
    [[nodiscard]] std::optional<std::size_t> calibrated(
        std::string_view key,
        const std::vector<core::llm::Message>& history,
        std::size_t estimate,
        std::size_t tool_tokens = 0) const;

    /// The tools estimate of @p key's measurement, when that measurement
    /// recorded one and covers @p history.
    [[nodiscard]] std::optional<std::size_t> tool_tokens(
        std::string_view key, std::span<const core::llm::Message> history) const;

    void clear() noexcept { targets_.clear(); }
    [[nodiscard]] bool empty() const noexcept { return targets_.empty(); }

private:
    /// What @p key last reported; null when it has reported nothing.
    [[nodiscard]] const ContextMeasurement* find(std::string_view key) const noexcept;

    /// How many turns of @p history the measurement for @p key covers; 0
    /// when it has none that covers @p history.
    [[nodiscard]] std::size_t measured_turns(
        std::string_view key, std::span<const core::llm::Message> history) const;

    /// Most recently recorded first.
    std::vector<std::pair<std::string, ContextMeasurement>> targets_;
};

} // namespace core::context
