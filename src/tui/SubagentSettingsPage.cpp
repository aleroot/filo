#include "SubagentSettingsPage.hpp"

#include "EffortSettings.hpp"
#include "SettingsInput.hpp"
#include "core/llm/ReasoningEffortResolution.hpp"

#include <algorithm>
#include <format>
#include <utility>

namespace tui {

ConfigSubagentModelStore::ConfigSubagentModelStore(
    core::config::ConfigManager& config,
    std::function<std::filesystem::path()> workspace)
    : config_(config), workspace_(std::move(workspace)) {}

core::config::AppConfig ConfigSubagentModelStore::config() const {
    return config_.get_config();
}

std::expected<core::config::SubagentModelChoices, std::string>
ConfigSubagentModelStore::scoped(core::config::SettingsScope scope) const {
    return core::config::read_subagent_overlay(
        config_.get_subagent_overlay_path(scope, workspace_()));
}

bool ConfigSubagentModelStore::save(core::config::SettingsScope scope,
                                    std::string_view subagent,
                                    const std::optional<core::config::SubagentModelChoice>& choice,
                                    std::string* error) {
    return config_.persist_subagent_model(scope, subagent, choice, workspace_(), error);
}

SubagentSettingsPage::SubagentSettingsPage(SubagentModelStore& store,
                                           std::function<void()> on_saved)
    : store_(store), on_saved_(std::move(on_saved)) {}

void SubagentSettingsPage::open() {
    cursor_.reset();
    views_.clear();
}

const SubagentSettingsPage::ScopeView&
SubagentSettingsPage::view(core::config::SettingsScope scope) {
    if (const auto it = views_.find(scope); it != views_.end()) return it->second;
    auto scoped = store_.scoped(scope);
    auto& view = views_[scope];
    if (!scoped) {
        view.note = std::format("Could not read {} agent settings: {}",
                                settings_scope_label(scope), scoped.error());
    }
    view.rows = subagent_settings_rows(
        store_.config(), scoped.value_or(core::config::SubagentModelChoices{}));
    cursor_.clamp(view.rows.size());
    return view;
}

const std::vector<SubagentSettingsRow>&
SubagentSettingsPage::rows(core::config::SettingsScope scope) {
    return view(scope).rows;
}

const std::string& SubagentSettingsPage::note(core::config::SettingsScope scope) {
    return view(scope).note;
}

std::vector<SettingsPanelRow> SubagentSettingsPage::panel_rows(core::config::SettingsScope scope) {
    std::vector<SettingsPanelRow> panel;
    for (const auto& row : rows(scope)) {
        panel.push_back(SettingsPanelRow{
            .label = row.name,
            .value = row.value,
            .description = row.description,
            .inherited = row.inherited,
            .chooser = "model",
            .cycled = "effort",
        });
    }
    return panel;
}

std::optional<SubagentSettingsPage::Action>
SubagentSettingsPage::handle(const ftxui::Event& event, core::config::SettingsScope scope) {
    using ftxui::Event;
    const auto& list = rows(scope);
    if (event == Event::Escape) return Action{.kind = Action::Kind::Back};
    if (list.empty()) return std::nullopt;
    if (cursor_.handle(event, list.size())) return Action{.kind = Action::Kind::Notice};
    const auto& row = list[static_cast<std::size_t>(cursor_.selected())];

    if (event == Event::ArrowLeft || event == Event::ArrowRight) {
        const auto effort = scoped_choice(scope, row.name).reasoning_effort;
        const auto next = next_effort_choice(
            {.kind = EffortSettingsRow::Kind::Provider,
             .current = effort ? describe_subagent_effort(*effort)
                               : std::string(core::config::kInheritedEffort)},
            event == Event::ArrowLeft ? -1 : 1);
        // "inherit" is no level: it parses to unset.
        return Action{.kind = Action::Kind::SetEffort,
                      .subagent = row.name,
                      .effort = core::llm::parse_effort_selection(next)};
    }
    if (event == Event::Return) {
        return Action{
            .kind = Action::Kind::Choose,
            .subagent = row.name,
            .current = effective_subagent_choice(store_.config(), row.name),
        };
    }
    if (event == Event::Backspace || event == Event::Delete) {
        if (row.inherited) {
            return Action{.kind = Action::Kind::Notice,
                          .message = std::string(kAlreadyInheritingNotice)};
        }
        return Action{.kind = Action::Kind::Clear, .subagent = row.name};
    }
    return std::nullopt;
}

core::config::SubagentModelChoice
SubagentSettingsPage::scoped_choice(core::config::SettingsScope scope,
                                    std::string_view subagent) const {
    // A file that cannot be read sets nothing here; saving to it reports why.
    const auto scoped = store_.scoped(scope);
    if (!scoped) return {};
    const auto it = scoped->find(subagent);
    return it != scoped->end() ? it->second : core::config::SubagentModelChoice{};
}

std::string SubagentSettingsPage::save_model(core::config::SettingsScope scope,
                                             std::string_view subagent,
                                             std::string provider, std::string model) {
    auto choice = scoped_choice(scope, subagent);
    choice.provider = std::move(provider);
    choice.model = std::move(model);
    return save(scope, subagent, choice, subagent, describe_subagent_choice(choice));
}

std::string SubagentSettingsPage::save_effort(core::config::SettingsScope scope,
                                              std::string_view subagent,
                                              std::optional<std::string> effort) {
    auto choice = scoped_choice(scope, subagent);
    choice.reasoning_effort = std::move(effort);
    return save(scope, subagent, choice, std::format("{} effort", subagent),
                choice.reasoning_effort.transform(describe_subagent_effort));
}

std::string SubagentSettingsPage::clear(core::config::SettingsScope scope,
                                        std::string_view subagent) {
    return save(scope, subagent, {}, subagent, std::nullopt);
}

std::string SubagentSettingsPage::save(core::config::SettingsScope scope,
                                       std::string_view subagent,
                                       const core::config::SubagentModelChoice& choice,
                                       std::string_view label,
                                       const std::optional<std::string>& value) {
    // A choice that sets nothing is removed rather than left as an empty entry.
    const auto stored = choice == core::config::SubagentModelChoice{}
        ? std::nullopt : std::optional(choice);
    std::string error;
    if (!store_.save(scope, subagent, stored, &error)) return settings_save_failed(scope, error);
    views_.clear();
    if (on_saved_) on_saved_();
    return settings_saved(scope, std::format("{} · {}", kAgentsSettingsCategory, label), value);
}

} // namespace tui
