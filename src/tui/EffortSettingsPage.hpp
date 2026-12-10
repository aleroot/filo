#pragma once

#include "EffortSettings.hpp"
#include "PromptComponents.hpp"
#include "SettingsInput.hpp"

#include <ftxui/component/event.hpp>

#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace tui {

/// Where the Effort page reads and saves what it shows.
class EffortSettingsStore {
public:
    virtual ~EffortSettingsStore() = default;
    /// The configuration in effect now.
    [[nodiscard]] virtual core::config::AppConfig config() const = 0;
    /// What `scope` itself sets.
    [[nodiscard]] virtual core::config::ManagedSettings
    scoped(core::config::SettingsScope scope) const = 0;
    /// The providers the page lists, in the order it lists them.
    [[nodiscard]] virtual std::vector<EffortProviderFacts> providers() const = 0;
    /// Sets, or with nullopt clears, the level for all providers
    /// (ManagedSettingKey::ReasoningEffort) or the footer badge (UiEffort).
    virtual bool save_setting(core::config::SettingsScope scope,
                              core::config::ManagedSettingKey key,
                              const std::optional<std::string>& value,
                              std::string* error) = 0;
    /// Sets, or with nullopt clears, one provider's own level.
    virtual bool save_provider(core::config::SettingsScope scope,
                               std::string_view provider,
                               const std::optional<std::string>& value,
                               std::string* error) = 0;
};

/// The store backed by the loaded configuration. `workspace` names the
/// directory workspace-scoped files belong to; `providers` answers
/// EffortSettingsStore::providers().
class ConfigEffortSettingsStore final : public EffortSettingsStore {
public:
    ConfigEffortSettingsStore(core::config::ConfigManager& config,
                              std::function<std::filesystem::path()> workspace,
                              std::function<std::vector<EffortProviderFacts>()> providers);
    [[nodiscard]] core::config::AppConfig config() const override;
    [[nodiscard]] core::config::ManagedSettings
    scoped(core::config::SettingsScope scope) const override;
    [[nodiscard]] std::vector<EffortProviderFacts> providers() const override;
    bool save_setting(core::config::SettingsScope scope,
                      core::config::ManagedSettingKey key,
                      const std::optional<std::string>& value,
                      std::string* error) override;
    bool save_provider(core::config::SettingsScope scope,
                       std::string_view provider,
                       const std::optional<std::string>& value,
                       std::string* error) override;

private:
    core::config::ConfigManager& config_;
    std::function<std::filesystem::path()> workspace_;
    std::function<std::vector<EffortProviderFacts>()> providers_;
};

/// The drilled-in Effort page of /settings: the level every provider starts
/// from, whether the footer names it, and each provider's own level.
/// UI thread only.
class EffortSettingsPage {
public:
    struct Action {
        enum class Kind {
            Save,    ///< Store `value` (nullopt: clear the scope's own) for `row`.
            Back,    ///< Return to the category overview.
            Notice,  ///< Nothing to do but tell the user `message`.
        };
        Kind kind;
        EffortSettingsRow row = {};
        std::optional<std::string> value = {};
        std::string message = {};
    };

    /// `on_saved` runs after every successful save with the configuration as
    /// it was before, so the host can apply what changed to the running
    /// session. It may return a note to append to the status line.
    EffortSettingsPage(EffortSettingsStore& store,
                       std::function<std::string(const core::config::AppConfig& before)> on_saved);

    /// Entering the page: first row selected, providers and files read again.
    void open();
    [[nodiscard]] const std::vector<EffortSettingsRow>& rows(core::config::SettingsScope scope);
    /// rows() as the /settings panel draws them.
    [[nodiscard]] std::vector<SettingsPanelRow> panel_rows(core::config::SettingsScope scope);
    [[nodiscard]] int selected() const noexcept { return cursor_.selected(); }

    /// Nullopt for keys the page does not use (the host handles those, Tab
    /// for instance).
    [[nodiscard]] std::optional<Action> handle(const ftxui::Event& event,
                                               core::config::SettingsScope scope);

    /// Carries out a Save action and returns the status line to show.
    std::string save(core::config::SettingsScope scope, const Action& action);

private:
    EffortSettingsStore& store_;
    std::function<std::string(const core::config::AppConfig& before)> on_saved_;
    /// Read once per visit: asking every provider for its catalog on each
    /// frame would be wasteful.
    std::optional<std::vector<EffortProviderFacts>> providers_;
    std::map<core::config::SettingsScope, std::vector<EffortSettingsRow>> views_;
    SettingsRowCursor cursor_;
};

} // namespace tui
