#include "EffortSettingsPage.hpp"

#include "SettingsInput.hpp"

#include <algorithm>
#include <format>
#include <utility>

namespace tui {

ConfigEffortSettingsStore::ConfigEffortSettingsStore(
    core::config::ConfigManager& config,
    std::function<std::filesystem::path()> workspace,
    std::function<std::vector<EffortProviderFacts>()> providers)
    : config_(config), workspace_(std::move(workspace)), providers_(std::move(providers)) {}

core::config::AppConfig ConfigEffortSettingsStore::config() const {
    return config_.get_config();
}

core::config::ManagedSettings
ConfigEffortSettingsStore::scoped(core::config::SettingsScope scope) const {
    return config_.get_settings_overlay(scope);
}

std::vector<EffortProviderFacts> ConfigEffortSettingsStore::providers() const {
    return providers_ ? providers_() : std::vector<EffortProviderFacts>{};
}

bool ConfigEffortSettingsStore::save_setting(core::config::SettingsScope scope,
                                             core::config::ManagedSettingKey key,
                                             const std::optional<std::string>& value,
                                             std::string* error) {
    return config_.persist_managed_setting(scope, key, value, workspace_(), error);
}

bool ConfigEffortSettingsStore::save_provider(core::config::SettingsScope scope,
                                              std::string_view provider,
                                              const std::optional<std::string>& value,
                                              std::string* error) {
    return config_.persist_provider_effort(scope, provider, value, workspace_(), error);
}

EffortSettingsPage::EffortSettingsPage(
    EffortSettingsStore& store,
    std::function<std::string(const core::config::AppConfig& before)> on_saved)
    : store_(store), on_saved_(std::move(on_saved)) {}

void EffortSettingsPage::open() {
    cursor_.reset();
    providers_.reset();
    views_.clear();
}

const std::vector<EffortSettingsRow>&
EffortSettingsPage::rows(core::config::SettingsScope scope) {
    if (const auto it = views_.find(scope); it != views_.end()) return it->second;
    if (!providers_) providers_ = store_.providers();
    auto& view = views_[scope];
    view = effort_settings_rows(store_.config(), store_.scoped(scope), *providers_);
    cursor_.clamp(view.size());
    return view;
}

std::vector<SettingsPanelRow> EffortSettingsPage::panel_rows(core::config::SettingsScope scope) {
    std::vector<SettingsPanelRow> panel;
    for (const auto& row : rows(scope)) {
        panel.push_back(SettingsPanelRow{
            .label = row.label,
            .value = row.value,
            .description = row.description,
            // A provider row's description already says where its level
            // comes from.
            .inherited = row.inherited && row.kind != EffortSettingsRow::Kind::Provider,
        });
    }
    return panel;
}

std::optional<EffortSettingsPage::Action>
EffortSettingsPage::handle(const ftxui::Event& event, core::config::SettingsScope scope) {
    using ftxui::Event;
    if (event == Event::Escape) return Action{.kind = Action::Kind::Back};
    const auto& list = rows(scope);
    if (list.empty()) return std::nullopt;
    if (cursor_.handle(event, list.size())) return Action{.kind = Action::Kind::Notice};
    const auto& row = list[static_cast<std::size_t>(cursor_.selected())];

    if (event == Event::ArrowLeft || event == Event::ArrowRight || event == Event::Return) {
        return Action{
            .kind = Action::Kind::Save,
            .row = row,
            .value = next_effort_choice(row, event == Event::ArrowLeft ? -1 : 1),
        };
    }
    if (event == Event::Backspace || event == Event::Delete) {
        if (row.inherited) {
            return Action{.kind = Action::Kind::Notice,
                          .message = std::string(kAlreadyInheritingNotice)};
        }
        return Action{.kind = Action::Kind::Save, .row = row};
    }
    if (event == Event::Character('e') || event == Event::Character('E')) {
        return Action{.kind = Action::Kind::Notice,
                      .message = "This setting only takes the listed values."};
    }
    return std::nullopt;
}

std::string EffortSettingsPage::save(core::config::SettingsScope scope, const Action& action) {
    using Kind = EffortSettingsRow::Kind;
    const auto& row = action.row;
    const auto before = store_.config();
    std::string error;
    const bool saved = row.kind == Kind::Provider
        ? store_.save_provider(scope, row.provider, action.value, &error)
        : store_.save_setting(scope,
                              row.kind == Kind::AllProviders
                                  ? core::config::ManagedSettingKey::ReasoningEffort
                                  : core::config::ManagedSettingKey::UiEffort,
                              action.value, &error);
    if (!saved) return settings_save_failed(scope, error);
    views_.clear();

    std::string status = settings_saved(
        scope,
        std::format("{} · {}", kEffortSettingsCategory,
                    row.kind == Kind::Provider ? row.provider : row.label),
        action.value.transform(
            [&](const std::string& value) { return effort_choice_label(row.kind, value); }));
    if (row.kind == Kind::AllProviders && providers_) {
        // Say what the new level does not reach, so a provider that stays on
        // its own is not mistaken for a setting that did not apply.
        if (const auto own = providers_with_own_effort(store_.config(), *providers_);
            !own.empty()) {
            status += std::format(". Own level kept: {}", own);
        }
    }
    if (on_saved_) {
        if (const auto note = on_saved_(before); !note.empty()) {
            status += std::format(" ({})", note);
        }
    }
    return status;
}

} // namespace tui
