#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace core::llm {

enum class ReasoningCapability : std::uint32_t {
    Effort = 1U << 0,
    MaxEffort = 1U << 1,
    XHighEffort = 1U << 2,
    Disable = 1U << 3,
    Required = 1U << 4,
    FixedMax = 1U << 5,
    UltraEffort = 1U << 6,
    MinimalEffort = 1U << 7,
    MapsLowToHigh = 1U << 8,
    MapsMediumToHigh = 1U << 9,
    MapsXHighToMax = 1U << 10,
    MapsMinimalToLow = 1U << 11,
    MapsMinimalToOff = 1U << 12,
    MapsXHighToHigh = 1U << 13,
    ToggleOnly = 1U << 14,
    MapsHighToXHigh = 1U << 15,
    /// The model offers `persistent`: long-running work against a time
    /// budget instead of a reasoning level (codex-rs ReasoningEffort::Persistent).
    PersistentEffort = 1U << 16,
};

class ReasoningCapabilities {
public:
    using Storage = std::uint32_t;

    constexpr ReasoningCapabilities() noexcept = default;
    constexpr explicit ReasoningCapabilities(ReasoningCapability capability) noexcept
        : features_(static_cast<Storage>(capability)) {}

    [[nodiscard]] static constexpr ReasoningCapabilities from_bits(
        Storage features) noexcept {
        return ReasoningCapabilities(features);
    }

    [[nodiscard]] constexpr bool supports(ReasoningCapability capability) const noexcept {
        return (features_ & static_cast<Storage>(capability)) != 0;
    }

    [[nodiscard]] constexpr bool supports_effort() const noexcept {
        return supports(ReasoningCapability::Effort);
    }

    [[nodiscard]] constexpr Storage bits() const noexcept { return features_; }
    [[nodiscard]] constexpr bool empty() const noexcept { return features_ == 0; }

private:
    constexpr explicit ReasoningCapabilities(Storage features) noexcept
        : features_(features) {}

    Storage features_ = 0;

    friend constexpr ReasoningCapabilities operator|(
        ReasoningCapability lhs,
        ReasoningCapability rhs) noexcept;
    friend constexpr ReasoningCapabilities operator|(
        ReasoningCapabilities lhs,
        ReasoningCapability rhs) noexcept;
};

[[nodiscard]] constexpr ReasoningCapabilities operator|(
    ReasoningCapability lhs,
    ReasoningCapability rhs) noexcept {
    return ReasoningCapabilities{
        static_cast<ReasoningCapabilities::Storage>(
            static_cast<ReasoningCapabilities::Storage>(lhs)
            | static_cast<ReasoningCapabilities::Storage>(rhs))};
}

[[nodiscard]] constexpr ReasoningCapabilities operator|(
    ReasoningCapabilities lhs,
    ReasoningCapability rhs) noexcept {
    return ReasoningCapabilities{
        static_cast<ReasoningCapabilities::Storage>(
            lhs.features_ | static_cast<ReasoningCapabilities::Storage>(rhs))};
}

/**
 * What a provider's catalog says `ultra` means for one model.
 *
 * `ultra` is Filo's selection, never a wire value: each protocol resolves it
 * to one of its own levels and may pair it with a behaviour. Catalogs only
 * describe the model; the protocol that serves it decides how to apply this,
 * so a provider without a catalog description keeps its own fixed mapping.
 */
struct UltraEffortProfile {
    /// Level the provider drives the model at under `ultra`. Unset (or not
    /// offered) leaves the choice to the protocol's fallback rule.
    std::optional<std::string> effort;
    /// The model is tuned to delegate work to subagents on its own initiative
    /// under `ultra`, rather than only when the user asks for it.
    bool proactive_delegation = false;
    /// Outside `ultra`, delegate only on explicit request (codex-rs ExplicitRequestOnly).
    bool explicit_delegation = false;
};

/**
 * What a provider's catalog says the `persistent` selection needs (codex-rs
 * ModelMessages::persistent_instructions and ::persistent_turn_budget).
 * Like `ultra`, a description only: the protocol that serves the model
 * decides how to apply it.
 */
struct PersistentEffortProfile {
    /// Standing developer guidance while the selection is active. nullopt:
    /// the catalog said nothing and the protocol's bundled text applies;
    /// empty: the catalog turned the guidance off.
    std::optional<std::string> instructions;
    /// The time budget each root turn runs against.
    struct TurnBudget {
        /// Body of the `<developer_instructions>` block a turn opens with.
        std::string instructions;
        /// Text after it; `{{ deadline }}` expands to a UTC timestamp.
        std::string deadline_template;
        std::int64_t budget_seconds = 0;
        /// Renew the deadline on the first request at least this long after
        /// the turn started or last renewed; 0 keeps it fixed.
        std::int64_t refresh_interval_seconds = 0;
    };
    std::optional<TurnBudget> turn_budget;
};

/**
 * Provider-advertised reasoning controls for a model.
 *
 * Keeping this separate from the broad Reasoning capability lets protocols
 * choose a supported wire mode without identifying model generations by name.
 */
struct ModelReasoningProfile {
    ReasoningCapabilities effort;
    bool adaptive_thinking = false;
    bool manual_thinking = false;
    bool complete = false;
    std::optional<std::string> catalog_default_effort;
    std::vector<std::string> supported_efforts;
    std::optional<bool> summary_supported;
    std::optional<std::string> default_summary;
    /// Set only when the catalog offers `ultra` and describes it.
    std::optional<UltraEffortProfile> ultra;
    /// Set only when the catalog offers `persistent` and describes it.
    std::optional<PersistentEffortProfile> persistent;
};

} // namespace core::llm
