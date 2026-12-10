#pragma once

#include "core/config/ConfigManager.hpp"
#include "core/llm/ReasoningCapabilities.hpp"
#include "core/llm/ReasoningEffortResolution.hpp"

#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tui {

/// The /settings category that sets the effort each provider starts from.
inline constexpr std::string_view kEffortSettingsCategory = "Effort";

/// `ui_effort`: when the footer's model badge names the effort level.
enum class EffortBadgeMode {
    Always,       ///< On every turn, whatever decided the level.
    WhenChanged,  ///< Only once /effort changed it for the session.
};

/// Anything but kUiEffortChanged reads as Always, the default.
[[nodiscard]] EffortBadgeMode effort_badge_mode(std::string_view ui_effort);

/// What decides the effort a turn runs at, strongest first.
enum class EffortSource {
    Session,       ///< /effort, --effort.
    Provider,      ///< The provider's own `reasoning_effort`.
    AllProviders,  ///< The `reasoning_effort` set for every provider.
    Model,         ///< Nothing is set: the model's own default.
};

/// What is known about the provider and model a turn runs on.
struct EffortTarget {
    std::string provider;
    std::string model;
    /// The level the provider applies when the session names none, as
    /// LLMProvider::configured_effort reports it: "" for none, "none" for off.
    std::string configured;
    /// Which setting `configured` comes from.
    core::config::EffortOrigin configured_origin = core::config::EffortOrigin::Model;
    /// Empty when the model has no effort control, or none Filo knows of.
    core::llm::ReasoningCapabilities capabilities;
    /// The level the provider's catalog publishes as the model's default.
    std::string catalog_default;
};

/// The effort a turn runs at, and why.
struct EffectiveEffort {
    EffortSource source = EffortSource::Model;
    /// The level asked for: "" when the model decides, "none" for off.
    std::string requested;
    /// What the model runs, in the words the UI uses ("high", "off", "on").
    /// Empty when Filo cannot tell: an unpublished model default, or a
    /// configured level on a model with no known effort control.
    std::string runs_as;
    /// The model has an effort control Filo knows about.
    bool controllable = false;
    /// How `requested` became `runs_as`; Exact when nothing was asked for.
    core::llm::ReasoningEffortResolutionKind resolution =
        core::llm::ReasoningEffortResolutionKind::Exact;
};

[[nodiscard]] EffectiveEffort resolve_effective_effort(std::string_view session_effort,
                                                       const EffortTarget& target);

/// What the footer's model badge appends for the effort; empty for nothing.
/// Only a level the model is known to run at is named: one /effort set always
/// shows, a default only in Always mode. An unpublished model default shows
/// nothing rather than a placeholder.
[[nodiscard]] std::string effort_badge_label(const EffectiveEffort& effort, EffortBadgeMode mode);

/// How a stored effort value reads in the UI: "High", "Off", "Model default".
[[nodiscard]] std::string effort_level_label(std::string_view value);

/// The default a session without /effort runs at, with what decided it:
/// "high (openai setting)", "medium (all providers)", "max (model default)",
/// or "the model's default" when nothing is known.
[[nodiscard]] std::string describe_effort_default(const EffortTarget& target);

/// Everything `/effort status` reports.
struct EffortStatus {
    std::string session_effort;
    EffortTarget target;
    /// Where the provider's own level is written ("user settings",
    /// "workspace settings", "config"); empty when it sets none.
    std::string provider_setting_source;
    /// The level set for all providers ("" for none), and where.
    std::string shared_level;
    std::string shared_setting_source;
    /// Router/Auto picks the provider per turn, so no single default applies.
    bool routed = false;
};

/// One line per setting that can decide the effort, strongest first, with
/// the one in use marked. Lines are separated by '\n'.
[[nodiscard]] std::string describe_effort_status(const EffortStatus& status);

/// A provider the Effort page lists.
struct EffortProviderFacts {
    std::string name;
    /// The model its level is judged against: the one in use, else its
    /// configured default.
    std::string model;
    core::llm::ReasoningCapabilities capabilities;
    std::string catalog_default;
    /// The conversation runs on it.
    bool active = false;
};

/// One row of the Effort page.
struct EffortSettingsRow {
    enum class Kind {
        AllProviders,  ///< `reasoning_effort`
        Badge,         ///< `ui_effort`
        Provider,      ///< `providers.<name>.reasoning_effort`
    };
    Kind kind = Kind::Provider;
    /// Kind::Provider only.
    std::string provider;
    std::string label;
    std::string value;
    std::string description;
    /// Nothing is set in the scope being edited; the value comes from below.
    bool inherited = true;
    /// The stored value the row stands at: the scope's own, else the one in
    /// effect. Always one of effort_row_choices().
    std::string current;
};

/// The stored values Left/Right moves a row of `kind` through, in order.
[[nodiscard]] std::span<const std::string_view> effort_row_choices(EffortSettingsRow::Kind kind);

/// The choice `direction` (+1/-1) steps away from where `row` stands.
[[nodiscard]] std::string next_effort_choice(const EffortSettingsRow& row, int direction);

/// How a stored choice of a row of `kind` reads ("Always", "All providers").
[[nodiscard]] std::string effort_choice_label(EffortSettingsRow::Kind kind, std::string_view value);

/// The level for all providers, the footer badge, then one row per provider.
/// `scoped` is what the edited scope's settings.json sets.
[[nodiscard]] std::vector<EffortSettingsRow>
effort_settings_rows(const core::config::AppConfig& config,
                     const core::config::ManagedSettings& scoped,
                     std::span<const EffortProviderFacts> providers);

/// The listed providers that keep a level of their own, as "grok high, kimi
/// max": what a change to the level for all providers does not reach.
[[nodiscard]] std::string providers_with_own_effort(const core::config::AppConfig& config,
                                                    std::span<const EffortProviderFacts> providers);

} // namespace tui
