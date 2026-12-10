#include "EffortSettings.hpp"

#include "core/utils/StringUtils.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <format>
#include <optional>
#include <utility>

namespace tui {

namespace {

using core::config::EffortOrigin;
using ResolutionKind = core::llm::ReasoningEffortResolutionKind;

constexpr std::string_view kAuto = "auto";
constexpr std::string_view kOff = "off";

/// `lead`, then every effort level.
template <std::size_t N>
constexpr auto followed_by_levels(const std::array<std::string_view, N>& lead) {
    std::array<std::string_view, N + core::llm::kEffortLevels.size()> choices{};
    std::ranges::copy(lead, choices.begin());
    std::ranges::copy(core::llm::kEffortLevels, choices.begin() + N);
    return choices;
}

constexpr auto kSharedChoices = followed_by_levels(std::array{kAuto, kOff});
constexpr auto kProviderChoices =
    followed_by_levels(std::array{core::config::kInheritedEffort, kAuto, kOff});
constexpr std::array<std::string_view, 2> kBadgeChoices{
    core::config::kUiEffortAlways, core::config::kUiEffortChanged};

[[nodiscard]] std::string lowered(std::string_view value) {
    return core::utils::str::to_lower_ascii_copy(core::utils::str::trim_ascii_view(value));
}

/// A level in the words the UI uses: the wire's "none" is "off".
[[nodiscard]] std::string spoken_level(std::string_view level) {
    auto spoken = lowered(level);
    return core::llm::is_reasoning_off_effort(spoken) ? std::string(kOff) : spoken;
}

/// The choice a stored effort stands for; `unset` when it names none.
[[nodiscard]] std::string effort_choice_of(std::string_view stored, std::string_view unset) {
    const auto parsed = core::llm::parse_effort_selection(stored);
    if (!parsed) return std::string(unset);
    if (parsed->empty()) return std::string(kAuto);
    return spoken_level(*parsed);
}

/// The level to name for `effort`: what the model runs, else what was asked
/// for. Empty when the model's own default applies and nobody published it,
/// which includes an `off` the model cannot honour.
[[nodiscard]] std::string shown_level(const EffectiveEffort& effort) {
    if (!effort.runs_as.empty()) return effort.runs_as;
    if (effort.resolution == ResolutionKind::UnsupportedProviderDefault) return {};
    return spoken_level(effort.requested);
}

/// "Model default (medium)" when the catalog publishes one.
[[nodiscard]] std::string model_default_value(std::string_view catalog_default) {
    const auto published = spoken_level(catalog_default);
    return published.empty() ? std::string("Model default")
                             : std::format("Model default ({})", published);
}

/// "gpt-6.2 runs it as high." when the model does not take `level` as asked.
[[nodiscard]] std::string adjustment_note(std::string_view level, const EffortProviderFacts& facts) {
    const auto parsed = core::llm::parse_effort_selection(level);
    if (!parsed || parsed->empty() || facts.capabilities.empty()) return {};
    const auto resolution = core::llm::resolve_reasoning_effort(*parsed, facts.capabilities);
    const std::string model = facts.model.empty() ? facts.name : facts.model;
    switch (resolution.kind) {
        case ResolutionKind::Mapped:
        case ResolutionKind::UnsupportedFallback:
        case ResolutionKind::RequiredMinimum:
            return std::format(" {} runs it as {}.", model, resolution.effective);
        case ResolutionKind::UnsupportedProviderDefault:
            return std::format(" {} cannot turn reasoning off and keeps its own default.", model);
        case ResolutionKind::ProviderDefault:
        case ResolutionKind::Exact:
            break;
    }
    return {};
}

[[nodiscard]] const core::config::ProviderConfig*
find_provider(const core::config::AppConfig& config, std::string_view name) {
    const auto it = config.providers.find(std::string(name));
    return it == config.providers.end() ? nullptr : &it->second;
}

[[nodiscard]] EffortSettingsRow provider_row(const core::config::AppConfig& config,
                                             const core::config::ManagedSettings& scoped,
                                             const EffortProviderFacts& facts) {
    EffortSettingsRow row;
    row.kind = EffortSettingsRow::Kind::Provider;
    row.provider = facts.name;
    row.label = facts.active ? facts.name + " (in use)" : facts.name;

    const auto* provider = find_provider(config, facts.name);
    const auto own = scoped.provider_efforts.find(facts.name);
    row.inherited = own == scoped.provider_efforts.end();
    // What the row stands at: this scope's value, else the provider's own
    // level from any other layer, else the level for all providers.
    const bool has_own = !row.inherited
        || (provider && provider->reasoning_effort_origin == EffortOrigin::Provider);
    row.current = !row.inherited
        ? effort_choice_of(own->second, core::config::kInheritedEffort)
        : has_own ? effort_choice_of(provider->reasoning_effort, core::config::kInheritedEffort)
                  : std::string(core::config::kInheritedEffort);

    // Each description says where the level comes from, so the panel adds no
    // "inherits" remark of its own to these rows.
    const std::string model = facts.model.empty() ? facts.name : facts.model;
    const std::string_view origin = row.inherited ? "From config or the other scope"
                                                  : "Set in this scope";
    if (row.current == core::config::kInheritedEffort) {
        const auto shared = effort_choice_of(config.reasoning_effort, kAuto);
        const std::string_view follows = row.inherited ? "Follows All Providers"
                                                       : "Set in this scope: follows All Providers";
        if (shared == kAuto) {
            row.value = model_default_value(facts.catalog_default);
            row.description = std::format("{}, which sets no level: {} decides.", follows, model);
        } else {
            row.value = effort_level_label(shared);
            row.description = std::format("{}.{}", follows, adjustment_note(shared, facts));
        }
    } else if (row.current == kAuto) {
        row.value = model_default_value(facts.catalog_default);
        row.description = std::format(
            "{}: {} keeps its own default, whatever All Providers says.", origin, model);
    } else {
        row.value = effort_level_label(row.current);
        row.description = std::format(
            "{}: its own level.{}", origin, adjustment_note(row.current, facts));
    }
    return row;
}

} // namespace

EffortBadgeMode effort_badge_mode(std::string_view ui_effort) {
    return lowered(ui_effort) == core::config::kUiEffortChanged ? EffortBadgeMode::WhenChanged
                                                                : EffortBadgeMode::Always;
}

EffectiveEffort resolve_effective_effort(std::string_view session_effort,
                                         const EffortTarget& target) {
    EffectiveEffort effort;
    const bool from_session = !session_effort.empty();
    effort.requested = from_session ? std::string(session_effort) : target.configured;
    effort.controllable = !target.capabilities.empty();
    if (from_session) {
        effort.source = EffortSource::Session;
    } else if (effort.requested.empty()) {
        effort.source = EffortSource::Model;
    } else {
        effort.source = target.configured_origin == EffortOrigin::AllProviders
            ? EffortSource::AllProviders
            : EffortSource::Provider;
    }

    const std::string model_default = spoken_level(target.catalog_default);
    if (effort.requested.empty()) {
        effort.runs_as = model_default;
        return effort;
    }
    if (!effort.controllable) {
        // The session's own choice is shown as chosen. A configured default
        // on a model with no known effort control claims nothing.
        if (from_session) effort.runs_as = spoken_level(effort.requested);
        return effort;
    }
    const auto resolution =
        core::llm::resolve_reasoning_effort(effort.requested, target.capabilities);
    effort.resolution = resolution.kind;
    switch (resolution.kind) {
        case ResolutionKind::ProviderDefault:
        case ResolutionKind::UnsupportedProviderDefault:
            effort.runs_as = model_default;
            break;
        case ResolutionKind::Exact:
        case ResolutionKind::RequiredMinimum:
        case ResolutionKind::Mapped:
        case ResolutionKind::UnsupportedFallback:
            effort.runs_as = resolution.effective;
            break;
    }
    return effort;
}

std::string effort_badge_label(const EffectiveEffort& effort, EffortBadgeMode mode) {
    if (effort.source == EffortSource::Session) return shown_level(effort);
    if (mode == EffortBadgeMode::WhenChanged) return {};
    return effort.runs_as;
}

std::string effort_level_label(std::string_view value) {
    const std::string level = spoken_level(value);
    if (level.empty() || level == kAuto) return "Model default";
    if (level == "xhigh") return "XHigh";
    const bool known = level == kOff || level == "on"
        || std::ranges::find(core::llm::kEffortLevels, level) != core::llm::kEffortLevels.end();
    if (!known) return std::string(value);
    std::string label = level;
    label.front() = static_cast<char>(std::toupper(static_cast<unsigned char>(label.front())));
    return label;
}

std::string describe_effort_default(const EffortTarget& target) {
    const auto effort = resolve_effective_effort({}, target);
    const std::string level = shown_level(effort);
    if (level.empty()) return "the model's default";
    // An `off` the model cannot honour leaves its own default in charge.
    if (effort.resolution == ResolutionKind::UnsupportedProviderDefault) {
        return std::format("{} (model default)", level);
    }
    switch (effort.source) {
        case EffortSource::Provider:
            return std::format("{} ({} setting)", level, target.provider);
        case EffortSource::AllProviders:
            return std::format("{} (all providers)", level);
        case EffortSource::Session:
        case EffortSource::Model:
            break;
    }
    return std::format("{} (model default)", level);
}

std::string describe_effort_status(const EffortStatus& status) {
    const auto& target = status.target;
    const auto effort = resolve_effective_effort(status.session_effort, target);
    const std::string asked = spoken_level(effort.requested);
    const std::string model = target.model.empty() ? std::string("the model") : target.model;
    const auto in_use = [&](EffortSource source) {
        return effort.source == source ? std::string_view("  ← in use") : std::string_view{};
    };
    const auto with_source = [](std::string level, std::string_view source) {
        return source.empty() ? level : std::format("{} · {}", level, source);
    };

    std::vector<std::string> lines;
    if (status.routed && effort.source != EffortSource::Session) {
        lines.emplace_back("Effort: each routed provider's default");
    } else {
        const auto level = shown_level(effort);
        lines.push_back(std::format(
            "Effort: {}", level.empty() ? std::string("the model's default") : level));
    }
    lines.push_back(std::format(
        "This session (/effort): {}{}",
        status.session_effort.empty() ? std::string(kAuto) : spoken_level(status.session_effort),
        in_use(EffortSource::Session)));
    if (!status.routed) {
        const bool own = target.configured_origin == EffortOrigin::Provider;
        lines.push_back(std::format(
            "{} setting: {}{}",
            target.provider,
            own ? with_source(target.configured.empty() ? std::string(kAuto)
                                                        : spoken_level(target.configured),
                              status.provider_setting_source)
                : std::string("not set"),
            in_use(EffortSource::Provider)));
    }
    lines.push_back(std::format(
        "All providers: {}{}",
        status.shared_level.empty()
            ? std::string("not set")
            : with_source(spoken_level(status.shared_level), status.shared_setting_source),
        status.routed ? std::string_view{} : in_use(EffortSource::AllProviders)));
    if (!status.routed) {
        const std::string published = spoken_level(target.catalog_default);
        lines.push_back(std::format(
            "Model default ({}): {}{}",
            model,
            published.empty() ? std::string("not published") : published,
            in_use(EffortSource::Model)));
    }

    if (status.routed) {
        lines.emplace_back(
            "Router/Auto picks the provider each turn. Without /effort, each one applies "
            "its own setting, else the level for all providers, else its model's default.");
    } else if (target.capabilities.supports(core::llm::ReasoningCapability::ToggleOnly)) {
        lines.emplace_back(
            target.capabilities.supports(core::llm::ReasoningCapability::Required)
                ? "This model requires thinking; effort levels do not change its intensity."
                : "This model supports thinking on/off; enabled effort levels all map to on.");
    } else if (!effort.requested.empty() && !effort.controllable) {
        lines.push_back(std::format(
            "{} reports no effort control for {}, so the level may not apply.",
            target.provider, model));
    } else {
        switch (effort.resolution) {
            case ResolutionKind::Mapped:
                lines.push_back(std::format("{} runs {} as {}.", model, asked, effort.runs_as));
                break;
            case ResolutionKind::UnsupportedFallback:
                lines.push_back(std::format(
                    "{} does not offer {}; it runs {}.", model, asked, effort.runs_as));
                break;
            case ResolutionKind::RequiredMinimum:
                lines.push_back(std::format(
                    "{} cannot turn reasoning off; it runs {}.", model, effort.runs_as));
                break;
            case ResolutionKind::UnsupportedProviderDefault:
                lines.push_back(std::format(
                    "{} cannot turn reasoning off; its own default applies.", model));
                break;
            case ResolutionKind::ProviderDefault:
            case ResolutionKind::Exact:
                break;
        }
    }
    lines.push_back(std::format(
        "Defaults: /settings → Effort, or /effort defaults. Levels: {}",
        core::llm::selectable_effort_levels()));

    std::string out;
    for (const auto& line : lines) {
        if (!out.empty()) out += '\n';
        out += line;
    }
    return out;
}

std::span<const std::string_view> effort_row_choices(EffortSettingsRow::Kind kind) {
    switch (kind) {
        case EffortSettingsRow::Kind::AllProviders: return kSharedChoices;
        case EffortSettingsRow::Kind::Badge:        return kBadgeChoices;
        case EffortSettingsRow::Kind::Provider:     break;
    }
    return kProviderChoices;
}

std::string next_effort_choice(const EffortSettingsRow& row, int direction) {
    const auto choices = effort_row_choices(row.kind);
    const auto at = std::ranges::find(choices, std::string_view(row.current));
    const auto index = at == choices.end() ? 0 : static_cast<int>(at - choices.begin());
    const auto count = static_cast<int>(choices.size());
    return std::string(choices[static_cast<std::size_t>(((index + direction) % count + count) % count)]);
}

std::string effort_choice_label(EffortSettingsRow::Kind kind, std::string_view value) {
    if (kind == EffortSettingsRow::Kind::Badge) {
        return effort_badge_mode(value) == EffortBadgeMode::Always ? "Always"
                                                                   : "Only after /effort";
    }
    if (kind == EffortSettingsRow::Kind::Provider && value == core::config::kInheritedEffort) {
        return "All providers";
    }
    return effort_level_label(value);
}

std::vector<EffortSettingsRow>
effort_settings_rows(const core::config::AppConfig& config,
                     const core::config::ManagedSettings& scoped,
                     std::span<const EffortProviderFacts> providers) {
    std::vector<EffortSettingsRow> rows;
    rows.reserve(providers.size() + 2);

    EffortSettingsRow shared;
    shared.kind = EffortSettingsRow::Kind::AllProviders;
    shared.label = "All Providers";
    shared.inherited = !scoped.reasoning_effort.has_value();
    shared.current = effort_choice_of(
        scoped.reasoning_effort.value_or(config.reasoning_effort), kAuto);
    shared.value = effort_level_label(shared.current);
    shared.description =
        "What every provider starts from when /effort is not set. A provider's own level wins.";
    rows.push_back(std::move(shared));

    EffortSettingsRow badge;
    badge.kind = EffortSettingsRow::Kind::Badge;
    badge.label = "Footer Badge";
    badge.inherited = !scoped.ui_effort.has_value();
    badge.current = effort_badge_mode(scoped.ui_effort.value_or(config.ui_effort))
            == EffortBadgeMode::Always
        ? std::string(core::config::kUiEffortAlways)
        : std::string(core::config::kUiEffortChanged);
    badge.value = effort_choice_label(badge.kind, badge.current);
    badge.description =
        "Name the effort in the footer's model badge on every turn, or only after "
        "/effort changed it.";
    rows.push_back(std::move(badge));

    for (const auto& facts : providers) {
        rows.push_back(provider_row(config, scoped, facts));
    }
    return rows;
}

std::string providers_with_own_effort(const core::config::AppConfig& config,
                                      std::span<const EffortProviderFacts> providers) {
    std::string out;
    for (const auto& facts : providers) {
        const auto* provider = find_provider(config, facts.name);
        if (!provider || provider->reasoning_effort_origin != EffortOrigin::Provider) continue;
        if (!out.empty()) out += ", ";
        out += std::format("{} {}", facts.name, effort_choice_of(provider->reasoning_effort, kAuto));
    }
    return out;
}

} // namespace tui
