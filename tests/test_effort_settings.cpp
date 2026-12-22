#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "TestEnvironment.hpp"
#include "core/config/ConfigManager.hpp"
#include "core/llm/HttpLLMProvider.hpp"
#include "core/llm/ReasoningCapabilities.hpp"
#include "core/llm/protocols/OpenAIResponsesProtocol.hpp"
#include "core/utils/InterprocessFile.hpp"
#include "core/utils/Uuid.hpp"
#include "tui/EffortSettings.hpp"
#include "tui/EffortSettingsPage.hpp"
#include "tui/PromptComponents.hpp"

#include <ftxui/dom/elements.hpp>
#include <ftxui/screen/screen.hpp>

#include <filesystem>
#include <format>
#include <fstream>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using core::config::ConfigManager;
using core::config::EffortOrigin;
using core::config::ManagedSettingKey;
using core::config::SettingsScope;
using core::llm::ReasoningCapability;
using Catch::Matchers::ContainsSubstring;

namespace {

void write(const fs::path& path, std::string_view text) {
    fs::create_directories(path.parent_path());
    std::ofstream(path, std::ios::binary) << text;
}

std::string read(const fs::path& path) {
    return core::utils::read_file(path).value_or("");
}

/// Destroyed last (declared first), after the environment is restored, so
/// the singleton is left loaded from the real environment again.
struct ReloadConfigOnExit {
    fs::path cwd = fs::current_path();
    ~ReloadConfigOnExit() {
        auto& manager = ConfigManager::get_instance();
        manager.set_config_override(std::nullopt);
        manager.load(cwd);
    }
};

/// A config home and project of its own, so nothing here touches the user's
/// configuration.
struct ConfigFixture {
    ReloadConfigOnExit reload_on_exit;
    fs::path root = fs::canonical(fs::temp_directory_path())
        / ("filo_effort_" + core::utils::random_uuid_v4());
    fs::path base = root / "xdg" / "filo";
    fs::path project = root / "project";
    test_support::ScopedEnvVar xdg{"XDG_CONFIG_HOME", (root / "xdg").string()};
    test_support::ScopedEnvVar state{"XDG_STATE_HOME", (root / "state").string()};
    test_support::ScopedUnsetEnv profile{"FILO_PROFILE"};
    ConfigManager& manager = ConfigManager::get_instance();

    ConfigFixture() {
        manager.set_config_override(std::nullopt);
        fs::create_directories(base);
        fs::create_directories(project);
    }
    ~ConfigFixture() {
        manager.set_config_override(std::nullopt);
        std::error_code ignored;
        fs::remove_all(root, ignored);
    }
    void load() { manager.load(project); }
    [[nodiscard]] const core::config::ProviderConfig& provider(const std::string& name) const {
        return manager.get_config().providers.at(name);
    }
};

/// A provider on the bundled GPT-6.2 card (catalog default: low), with no
/// network: an empty provider name skips catalog discovery.
core::llm::HttpLLMProvider codex_provider(std::string configured) {
    return core::llm::HttpLLMProvider(
        "https://chatgpt.com/backend-api/codex",
        nullptr, "gpt-6.2-sol",
        std::make_unique<core::llm::protocols::CodexResponsesProtocol>(),
        core::config::ApiType::OpenAI, "", {}, {}, {}, {}, {},
        std::move(configured));
}

std::string effort_sent_by(const core::llm::LLMProvider& provider) {
    core::llm::ChatRequest request;
    request.model = "gpt-6.2-sol";
    const auto items = provider.conversation_control_items(request);
    REQUIRE(items.size() == 1);
    return items[0].payload;
}

constexpr auto kLevels = ReasoningCapability::Effort | ReasoningCapability::Disable;

tui::EffortTarget target(std::string configured, EffortOrigin origin,
                         core::llm::ReasoningCapabilities capabilities = kLevels,
                         std::string catalog_default = "medium") {
    tui::EffortTarget target;
    target.provider = "openai";
    target.model = "gpt-test";
    target.configured = std::move(configured);
    target.configured_origin = origin;
    target.capabilities = capabilities;
    target.catalog_default = std::move(catalog_default);
    return target;
}

/// The text of @p element, styles stripped.
std::string render_plain(ftxui::Element element) {
    auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(120), ftxui::Dimension::Fixed(60));
    ftxui::Render(screen, element);
    std::string plain;
    const std::string styled = screen.ToString();
    for (std::size_t i = 0; i < styled.size(); ++i) {
        if (styled[i] == '\x1b') {
            while (i < styled.size() && styled[i] != 'm') ++i;
        } else {
            plain += styled[i];
        }
    }
    return plain;
}

class FakeStore final : public tui::EffortSettingsStore {
public:
    core::config::AppConfig app;
    core::config::ManagedSettings user;
    std::vector<tui::EffortProviderFacts> listed;
    mutable int provider_reads = 0;
    bool fail = false;

    [[nodiscard]] core::config::AppConfig config() const override { return app; }
    [[nodiscard]] core::config::ManagedSettings scoped(SettingsScope scope) const override {
        return scope == SettingsScope::User ? user : core::config::ManagedSettings{};
    }
    [[nodiscard]] std::vector<tui::EffortProviderFacts> providers() const override {
        ++provider_reads;
        return listed;
    }
    bool save_setting(SettingsScope, ManagedSettingKey key,
                      const std::optional<std::string>& value, std::string* error) override {
        if (fail) {
            *error = "disk full";
            return false;
        }
        if (key == ManagedSettingKey::ReasoningEffort) {
            user.reasoning_effort = value;
            app.reasoning_effort = value.value_or("");
            resolve();
        } else {
            user.ui_effort = value;
            app.ui_effort = value.value_or("always");
        }
        return true;
    }
    bool save_provider(SettingsScope, std::string_view provider,
                       const std::optional<std::string>& value, std::string*) override {
        if (value) {
            user.provider_efforts[std::string(provider)] = *value;
        } else {
            user.provider_efforts.erase(std::string(provider));
        }
        own[std::string(provider)] = value.value_or("");
        resolve();
        return true;
    }

    /// What ConfigManager::load does with the two settings.
    void resolve() {
        for (auto& [name, provider] : app.providers) {
            const auto level = own.contains(name) ? own.at(name) : std::string{};
            if (!level.empty() && level != "inherit") {
                provider.reasoning_effort = level;
                provider.reasoning_effort_origin = EffortOrigin::Provider;
            } else if (!app.reasoning_effort.empty() && app.reasoning_effort != "auto") {
                provider.reasoning_effort = app.reasoning_effort;
                provider.reasoning_effort_origin = EffortOrigin::AllProviders;
            } else {
                provider.reasoning_effort.clear();
                provider.reasoning_effort_origin = EffortOrigin::Model;
            }
        }
    }
    std::map<std::string, std::string> own;
};

tui::EffortProviderFacts facts(std::string name, std::string model, bool active = false,
                               std::string catalog_default = {}) {
    tui::EffortProviderFacts entry;
    entry.name = std::move(name);
    entry.model = std::move(model);
    entry.capabilities = kLevels | ReasoningCapability::XHighEffort;
    entry.catalog_default = std::move(catalog_default);
    entry.active = active;
    return entry;
}

} // namespace

// ── Configuration ───────────────────────────────────────────────────────────

TEST_CASE("The effort for all providers reaches every provider that sets none",
          "[config][effort]") {
    ConfigFixture fx;
    write(fx.base / "config.json", R"({
        "reasoning_effort": "medium",
        "providers": {
            "openai": { "model": "gpt-6.2-sol" },
            "claude": { "model": "claude-sonnet-5", "reasoning_effort": "max" },
            "gemini": { "model": "gemini-2.5-flash", "reasoning_effort": "auto" },
            "zai":    { "model": "glm-5.1", "reasoning_effort": "inherit" }
        }
    })");
    fx.load();

    CHECK(fx.manager.get_config().reasoning_effort == "medium");
    CHECK(fx.provider("openai").reasoning_effort == "medium");
    CHECK(fx.provider("openai").reasoning_effort_origin == EffortOrigin::AllProviders);
    // A provider's own level wins, the built-in ones included.
    CHECK(fx.provider("claude").reasoning_effort == "max");
    CHECK(fx.provider("claude").reasoning_effort_origin == EffortOrigin::Provider);
    CHECK(fx.provider("grok").reasoning_effort == "high");
    CHECK(fx.provider("grok").reasoning_effort_origin == EffortOrigin::Provider);
    CHECK(fx.provider("kimi").reasoning_effort == "medium");
    CHECK(fx.provider("kimi").reasoning_effort_origin == EffortOrigin::AllProviders);
    // `auto` pins the model's default against the shared level.
    CHECK(fx.provider("gemini").reasoning_effort == "auto");
    CHECK(fx.provider("gemini").reasoning_effort_origin == EffortOrigin::Provider);
    // `inherit` hands the choice back.
    CHECK(fx.provider("zai").reasoning_effort == "medium");
    CHECK(fx.provider("zai").reasoning_effort_origin == EffortOrigin::AllProviders);
}

TEST_CASE("Without an effort for all providers, a provider keeps only its own",
          "[config][effort]") {
    ConfigFixture fx;
    write(fx.base / "config.json", R"({
        "providers": { "zai": { "model": "glm-5.1", "reasoning_effort": "inherit" } }
    })");
    fx.load();

    CHECK(fx.manager.get_config().reasoning_effort.empty());
    CHECK(fx.manager.get_config().ui_effort == core::config::kUiEffortAlways);
    CHECK(fx.provider("openai").reasoning_effort.empty());
    CHECK(fx.provider("openai").reasoning_effort_origin == EffortOrigin::Model);
    CHECK(fx.provider("zai").reasoning_effort.empty());
    CHECK(fx.provider("zai").reasoning_effort_origin == EffortOrigin::Model);
    CHECK(fx.provider("grok").reasoning_effort == "high");
    CHECK(fx.provider("grok").reasoning_effort_origin == EffortOrigin::Provider);

    // An explicit `auto` for all providers is no level either.
    write(fx.base / "settings.json", R"({"reasoning_effort":"auto"})");
    fx.load();
    CHECK(fx.provider("openai").reasoning_effort_origin == EffortOrigin::Model);
}

TEST_CASE("settings.json saves a provider's effort the way config.json spells it",
          "[config][effort]") {
    ConfigFixture fx;
    fx.load();
    std::string error;

    REQUIRE(fx.manager.persist_managed_setting(
        SettingsScope::User, ManagedSettingKey::ReasoningEffort, "low", fx.project, &error));
    REQUIRE(fx.manager.persist_provider_effort(
        SettingsScope::User, "openai", "high", fx.project, &error));
    CHECK(error.empty());
    CHECK(read(fx.base / "settings.json")
          == "{\"reasoning_effort\":\"low\",\"providers\":{\"openai\":{\"reasoning_effort\":\"high\"}}}\n");
    CHECK(fx.provider("openai").reasoning_effort == "high");
    CHECK(fx.provider("openai").reasoning_effort_origin == EffortOrigin::Provider);
    CHECK(fx.provider("claude").reasoning_effort == "low");
    CHECK(fx.manager.get_settings_overlay(SettingsScope::User).provider_efforts.at("openai")
          == "high");

    // Another managed setting leaves the provider entry in the file.
    REQUIRE(fx.manager.persist_managed_setting(
        SettingsScope::User, ManagedSettingKey::UiEffort, "changed", fx.project, &error));
    CHECK_THAT(read(fx.base / "settings.json"), ContainsSubstring(R"("openai":{"reasoning_effort":"high"})"));
    CHECK(fx.manager.get_config().ui_effort == "changed");

    // The workspace's settings win over the user's.
    REQUIRE(fx.manager.persist_provider_effort(
        SettingsScope::Workspace, "openai", "inherit", fx.project, &error));
    CHECK(fx.provider("openai").reasoning_effort == "low");
    CHECK(fx.provider("openai").reasoning_effort_origin == EffortOrigin::AllProviders);
    REQUIRE(fx.manager.persist_provider_effort(
        SettingsScope::Workspace, "openai", std::nullopt, fx.project, &error));
    CHECK_FALSE(fs::exists(fx.project / ".filo" / "settings.json"));
    CHECK(fx.provider("openai").reasoning_effort == "high");

    // Clearing everything removes the file.
    REQUIRE(fx.manager.persist_provider_effort(
        SettingsScope::User, "openai", std::nullopt, fx.project, &error));
    REQUIRE(fx.manager.persist_managed_setting(
        SettingsScope::User, ManagedSettingKey::ReasoningEffort, std::nullopt, fx.project, &error));
    REQUIRE(fx.manager.persist_managed_setting(
        SettingsScope::User, ManagedSettingKey::UiEffort, std::nullopt, fx.project, &error));
    CHECK_FALSE(fs::exists(fx.base / "settings.json"));
    CHECK(fx.provider("openai").reasoning_effort.empty());
}

TEST_CASE("settings.json sets a provider's effort without defining a provider",
          "[config][effort]") {
    ConfigFixture fx;
    write(fx.base / "settings.json",
          R"({"providers":{"nowhere":{"reasoning_effort":"high"},"claude":{"reasoning_effort":"xhigh"}}})");
    fx.load();

    CHECK_FALSE(fx.manager.get_config().providers.contains("nowhere"));
    CHECK(fx.provider("claude").reasoning_effort == "xhigh");

    // A provider the project's config.json defines afterwards takes the level
    // the user saved for it, unless the project sets its own.
    write(fx.project / ".filo" / "config.json", R"({"providers":{
        "nowhere": { "api_type": "openai", "base_url": "http://127.0.0.1:9/v1", "model": "m" }
    }})");
    fx.load();
    CHECK(fx.provider("nowhere").reasoning_effort == "high");
    CHECK(fx.provider("nowhere").reasoning_effort_origin == EffortOrigin::Provider);
    write(fx.project / ".filo" / "config.json", R"({"providers":{
        "nowhere": { "api_type": "openai", "base_url": "http://127.0.0.1:9/v1", "model": "m",
                     "reasoning_effort": "low" }
    }})");
    fx.load();
    CHECK(fx.provider("nowhere").reasoning_effort == "low");
    fs::remove(fx.project / ".filo" / "config.json");
    fx.load();
    // Still listed as set, so the file round-trips and the page can clear it.
    CHECK(fx.manager.get_settings_overlay(SettingsScope::User).provider_efforts.contains("nowhere"));

    std::string error;
    CHECK_FALSE(fx.manager.persist_provider_effort(
        SettingsScope::User, "", "high", fx.project, &error));
    CHECK_FALSE(error.empty());
}

TEST_CASE("Under --config, effort settings are saved in that config's own state",
          "[config][effort][config-overlay]") {
    ConfigFixture fx;
    const fs::path source = fx.root / "work-config";
    write(source / "config.json", R"({"default_provider":"claude","reasoning_effort":"low"})");
    fx.manager.set_config_override(source);
    fx.load();
    CHECK(fx.provider("openai").reasoning_effort == "low");
    CHECK(fx.provider("openai").reasoning_effort_origin == EffortOrigin::AllProviders);

    std::string error;
    REQUIRE(fx.manager.persist_provider_effort(
        SettingsScope::User, "openai", "xhigh", fx.project, &error));
    REQUIRE(fx.manager.persist_managed_setting(
        SettingsScope::User, ManagedSettingKey::ReasoningEffort, "high", fx.project, &error));
    const fs::path saved = fx.manager.get_settings_path(SettingsScope::User, fx.project);
    CHECK(saved.string().starts_with((fx.root / "state").string()));
    CHECK_FALSE(fs::exists(fx.base / "settings.json"));
    CHECK_FALSE(fs::exists(source / "settings.json"));
    CHECK(fx.provider("openai").reasoning_effort == "xhigh");
    CHECK(fx.provider("openai").reasoning_effort_origin == EffortOrigin::Provider);
    CHECK(fx.provider("claude").reasoning_effort == "high");
    CHECK(fx.manager.get_settings_overlay(SettingsScope::User).provider_efforts.at("openai")
          == "xhigh");

    // A saved effort for a name nothing defines creates no provider there either.
    REQUIRE(fx.manager.persist_provider_effort(
        SettingsScope::User, "nowhere", "high", fx.project, &error));
    CHECK_FALSE(fx.manager.get_config().providers.contains("nowhere"));
    CHECK(fx.provider("openai").reasoning_effort == "xhigh");

    fx.manager.set_config_override(std::nullopt);
    fx.load();
    CHECK(fx.provider("openai").reasoning_effort.empty());
}

// ── Provider ────────────────────────────────────────────────────────────────

TEST_CASE("A provider's configured effort can be changed while it runs",
          "[effort][provider]") {
    auto provider = codex_provider("high");
    CHECK(provider.configured_effort() == "high");
    CHECK(provider.catalog_default_effort("gpt-6.2-sol") == "low");
    CHECK(provider.catalog_default_effort("") == "low");
    CHECK(provider.catalog_default_effort("no-such-model").empty());
    CHECK_THAT(effort_sent_by(provider), ContainsSubstring(R"("effort":"high")"));

    // A conversation isolated from it before the change follows it too.
    const auto fork = provider.fork_for_parallel_request();
    REQUIRE(fork);
    provider.set_configured_effort("Medium");
    CHECK(provider.configured_effort() == "medium");
    CHECK(fork->configured_effort() == "medium");
    CHECK_THAT(effort_sent_by(*fork), ContainsSubstring(R"("effort":"medium")"));

    // `off` is the wire's `none`; `auto` and anything unknown clear the level.
    provider.set_configured_effort("off");
    CHECK(provider.configured_effort() == "none");
    provider.set_configured_effort("auto");
    CHECK(provider.configured_effort().empty());
    CHECK_THAT(effort_sent_by(*fork), ContainsSubstring(R"("effort":"low")"));
    provider.set_configured_effort("high");
    provider.set_configured_effort("inherit");
    CHECK(fork->configured_effort().empty());
}

// ── What a turn runs at ─────────────────────────────────────────────────────

TEST_CASE("The effort of a turn is the session's, the provider's, everyone's, then the model's",
          "[tui][effort]") {
    using tui::EffortSource;
    const auto own = target("high", EffortOrigin::Provider);
    const auto shared = target("low", EffortOrigin::AllProviders);
    const auto none = target("", EffortOrigin::Model);

    auto effort = tui::resolve_effective_effort("max", own);
    CHECK(effort.source == EffortSource::Session);
    CHECK(effort.requested == "max");
    // The model offers no `max`: the footer says what it really runs.
    CHECK(effort.runs_as == "high");

    effort = tui::resolve_effective_effort("", own);
    CHECK(effort.source == EffortSource::Provider);
    CHECK(effort.runs_as == "high");

    effort = tui::resolve_effective_effort("", shared);
    CHECK(effort.source == EffortSource::AllProviders);
    CHECK(effort.runs_as == "low");

    effort = tui::resolve_effective_effort("", none);
    CHECK(effort.source == EffortSource::Model);
    CHECK(effort.requested.empty());
    CHECK(effort.runs_as == "medium");

    // A provider pinned to `auto` reports no level: the model decides.
    effort = tui::resolve_effective_effort("", target("", EffortOrigin::Provider));
    CHECK(effort.source == EffortSource::Model);

    effort = tui::resolve_effective_effort("none", none);
    CHECK(effort.runs_as == "off");
    // Off where reasoning cannot be turned off leaves the model's default.
    const core::llm::ReasoningCapabilities always_on(ReasoningCapability::ToggleOnly);
    effort = tui::resolve_effective_effort("none", target("", EffortOrigin::Model, always_on));
    CHECK(effort.runs_as == "medium");
    // ...and when nobody published that default, nothing claims it is off.
    const auto unpublished = target("none", EffortOrigin::Provider, always_on, "");
    effort = tui::resolve_effective_effort("none", unpublished);
    CHECK(effort.runs_as.empty());
    CHECK(tui::effort_badge_label(effort, tui::EffortBadgeMode::WhenChanged).empty());
    CHECK(tui::effort_badge_label(tui::resolve_effective_effort("", unpublished),
                                  tui::EffortBadgeMode::Always).empty());
    CHECK(tui::describe_effort_default(unpublished) == "the model's default");
    // With a published default, that default is named, not credited to the setting.
    CHECK(tui::describe_effort_default(target("none", EffortOrigin::Provider, always_on))
          == "medium (model default)");
    tui::EffortStatus status;
    status.session_effort = "none";
    status.target = unpublished;
    CHECK_THAT(tui::describe_effort_status(status),
               ContainsSubstring("Effort: the model's default\n"));
}

TEST_CASE("Effort levels and their labels come from one list", "[tui][effort]") {
    CHECK(core::llm::selectable_effort_levels()
          == "auto, off, low, medium, high, xhigh, max, ultra, persistent");
    CHECK(core::llm::parse_effort_selection(" X-High ") == "xhigh");
    CHECK(tui::effort_level_label("xhigh") == "XHigh");
    CHECK(tui::effort_level_label("medium") == "Medium");
    CHECK(tui::effort_level_label("none") == "Off");
    CHECK(tui::effort_level_label("on") == "On");
    CHECK(tui::effort_level_label("auto") == "Model default");
    CHECK(tui::effort_level_label("Turbo") == "Turbo");
}

TEST_CASE("The footer badge names the effort always, or only once /effort changed it",
          "[tui][effort]") {
    using tui::EffortBadgeMode;
    const auto label = [](std::string_view session, const tui::EffortTarget& target,
                          EffortBadgeMode mode = EffortBadgeMode::Always) {
        return tui::effort_badge_label(tui::resolve_effective_effort(session, target), mode);
    };
    const auto own = target("high", EffortOrigin::Provider);
    const auto none = target("", EffortOrigin::Model);
    const auto unpublished = target("", EffortOrigin::Model, kLevels, "");
    const auto no_control = target("high", EffortOrigin::AllProviders, {}, "");

    CHECK(tui::effort_badge_mode("always") == EffortBadgeMode::Always);
    CHECK(tui::effort_badge_mode("") == EffortBadgeMode::Always);
    CHECK(tui::effort_badge_mode(" Changed ") == EffortBadgeMode::WhenChanged);

    CHECK(label("", own) == "high");
    CHECK(label("", none) == "medium");
    // A reasoning model whose default nobody published: nothing, not "auto".
    CHECK(label("", unpublished).empty());
    // A default claims nothing on a model with no known effort control...
    CHECK(label("", no_control).empty());
    // ...but what the user chose is always shown, `none` as `off`.
    CHECK(label("xhigh", no_control) == "xhigh");
    CHECK(label("none", no_control) == "off");
    CHECK(label("low", own) == "low");

    CHECK(label("", own, EffortBadgeMode::WhenChanged).empty());
    CHECK(label("", none, EffortBadgeMode::WhenChanged).empty());
    CHECK(label("low", own, EffortBadgeMode::WhenChanged) == "low");

    CHECK(tui::format_model_status_badge("openai", "gpt-test", label("", own))
          == " openai · gpt-test · high ");
    CHECK(tui::format_model_status_badge("openai", "gpt-test", label("", no_control))
          == " openai · gpt-test ");
}

TEST_CASE("The effort status lists what can decide the effort and marks what does",
          "[tui][effort]") {
    tui::EffortStatus status;
    status.target = target("high", EffortOrigin::Provider);
    status.provider_setting_source = "user settings";
    status.shared_level = "low";
    status.shared_setting_source = "config";

    auto text = tui::describe_effort_status(status);
    CHECK_THAT(text, ContainsSubstring("Effort: high\n"));
    CHECK_THAT(text, ContainsSubstring("This session (/effort): auto\n"));
    CHECK_THAT(text, ContainsSubstring("openai setting: high · user settings  ← in use\n"));
    CHECK_THAT(text, ContainsSubstring("All providers: low · config\n"));
    CHECK_THAT(text, ContainsSubstring("Model default (gpt-test): medium\n"));
    CHECK_THAT(text, ContainsSubstring("/settings → Effort"));

    status.session_effort = "max";
    text = tui::describe_effort_status(status);
    CHECK_THAT(text, ContainsSubstring("This session (/effort): max  ← in use\n"));
    CHECK_THAT(text, ContainsSubstring("gpt-test does not offer max; it runs high."));
    CHECK_THAT(text, !ContainsSubstring("user settings  ← in use"));

    status.session_effort.clear();
    status.target = target("", EffortOrigin::Model, kLevels, "");
    status.provider_setting_source.clear();
    status.shared_level.clear();
    text = tui::describe_effort_status(status);
    CHECK_THAT(text, ContainsSubstring("Effort: the model's default\n"));
    CHECK_THAT(text, ContainsSubstring("openai setting: not set\n"));
    CHECK_THAT(text, ContainsSubstring("All providers: not set\n"));
    CHECK_THAT(text, ContainsSubstring("Model default (gpt-test): not published  ← in use\n"));

    // Router/Auto has no single provider to speak for.
    status.routed = true;
    status.shared_level = "high";
    text = tui::describe_effort_status(status);
    CHECK_THAT(text, ContainsSubstring("Effort: each routed provider's default\n"));
    CHECK_THAT(text, ContainsSubstring("All providers: high · config\n"));
    CHECK_THAT(text, !ContainsSubstring("Model default"));
    CHECK_THAT(text, !ContainsSubstring("in use"));

    CHECK(tui::describe_effort_default(target("high", EffortOrigin::Provider))
          == "high (openai setting)");
    CHECK(tui::describe_effort_default(target("low", EffortOrigin::AllProviders))
          == "low (all providers)");
    CHECK(tui::describe_effort_default(target("", EffortOrigin::Model)) == "medium (model default)");
    CHECK(tui::describe_effort_default(target("", EffortOrigin::Model, kLevels, ""))
          == "the model's default");
}

// ── /settings → Effort ──────────────────────────────────────────────────────

TEST_CASE("The Effort page shows each provider's level and where it comes from",
          "[tui][settings][effort]") {
    core::config::AppConfig config;
    config.reasoning_effort = "medium";
    config.ui_effort = "always";
    config.providers["openai"].reasoning_effort = "medium";
    config.providers["openai"].reasoning_effort_origin = EffortOrigin::AllProviders;
    config.providers["grok"].reasoning_effort = "high";
    config.providers["grok"].reasoning_effort_origin = EffortOrigin::Provider;
    config.providers["claude"].reasoning_effort = "max";
    config.providers["claude"].reasoning_effort_origin = EffortOrigin::Provider;
    config.providers["kimi"].reasoning_effort = "auto";
    config.providers["kimi"].reasoning_effort_origin = EffortOrigin::Provider;
    core::config::ManagedSettings scoped;
    scoped.reasoning_effort = "medium";
    scoped.provider_efforts["claude"] = "max";
    scoped.provider_efforts["kimi"] = "auto";
    const std::vector providers{
        facts("openai", "gpt-6.2-sol", true, "low"), facts("grok", "grok-4.6"),
        facts("claude", "claude-sonnet-5"), facts("kimi", "kimi-k3", false, "max")};

    const auto rows = tui::effort_settings_rows(config, scoped, providers);
    REQUIRE(rows.size() == 6);
    using Kind = tui::EffortSettingsRow::Kind;

    CHECK(rows[0].kind == Kind::AllProviders);
    CHECK(rows[0].label == "All Providers");
    CHECK(rows[0].value == "Medium");
    CHECK(rows[0].current == "medium");
    CHECK_FALSE(rows[0].inherited);

    CHECK(rows[1].kind == Kind::Badge);
    CHECK(rows[1].value == "Always");
    CHECK(rows[1].inherited);

    CHECK(rows[2].label == "openai (in use)");
    CHECK(rows[2].provider == "openai");
    CHECK(rows[2].value == "Medium");
    CHECK(rows[2].current == "inherit");
    CHECK(rows[2].inherited);
    CHECK(rows[2].description == "Follows All Providers.");

    // Its own level from below this scope (config, or the built-in default).
    CHECK(rows[3].value == "High");
    CHECK(rows[3].current == "high");
    CHECK(rows[3].inherited);
    CHECK(rows[3].description == "From config or the other scope: its own level.");

    // The model offers no `max`: the row says what it runs instead.
    CHECK(rows[4].value == "Max");
    CHECK_FALSE(rows[4].inherited);
    CHECK(rows[4].description
          == "Set in this scope: its own level. claude-sonnet-5 runs it as high.");

    CHECK(rows[5].value == "Model default (max)");
    CHECK(rows[5].current == "auto");
    CHECK(rows[5].description
          == "Set in this scope: kimi-k3 keeps its own default, whatever All Providers says.");

    CHECK(tui::providers_with_own_effort(config, providers) == "grok high, claude max, kimi auto");

    // Left/Right walk the choices of the row's kind and wrap around.
    CHECK(tui::next_effort_choice(rows[0], 1) == "high");
    CHECK(tui::next_effort_choice(rows[0], -1) == "low");
    CHECK(tui::next_effort_choice(rows[1], 1) == "changed");
    CHECK(tui::next_effort_choice(rows[2], 1) == "auto");
    CHECK(tui::next_effort_choice(rows[2], -1) == "ultra");
    CHECK(tui::effort_choice_label(Kind::Provider, "inherit") == "All providers");
    CHECK(tui::effort_choice_label(Kind::Badge, "changed") == "Only after /effort");
    CHECK(tui::effort_choice_label(Kind::AllProviders, "auto") == "Model default");
    CHECK(tui::effort_level_label("none") == "Off");

    // With nothing set anywhere the model decides, and the row says so.
    config.reasoning_effort.clear();
    config.providers["openai"].reasoning_effort.clear();
    config.providers["openai"].reasoning_effort_origin = EffortOrigin::Model;
    const auto unset = tui::effort_settings_rows(config, {}, providers);
    CHECK(unset[0].value == "Model default");
    CHECK(unset[0].inherited);
    CHECK(unset[2].value == "Model default (low)");
    CHECK(unset[2].description
          == "Follows All Providers, which sets no level: gpt-6.2-sol decides.");
}

TEST_CASE("The Effort page turns keys into saves, clears and notices",
          "[tui][settings][effort]") {
    FakeStore store;
    store.app.ui_effort = "always";
    store.app.providers["openai"];
    store.app.providers["grok"];
    store.own["grok"] = "high";
    store.resolve();
    store.listed = {facts("openai", "gpt-6.2-sol", true), facts("grok", "grok-4.6")};
    std::vector<std::string> applied;
    tui::EffortSettingsPage page(store, [&](const core::config::AppConfig& before) {
        applied.push_back(before.reasoning_effort);
        return std::string{};
    });
    page.open();
    using Kind = tui::EffortSettingsPage::Action::Kind;
    const auto scope = SettingsScope::User;

    CHECK_FALSE(page.handle(ftxui::Event::Tab, scope).has_value());
    REQUIRE(page.rows(scope).size() == 4);
    CHECK(page.panel_rows(scope)[2].label == "openai (in use)");
    // The panel's own "inherits" remark is left to the rows that need it.
    CHECK(page.panel_rows(scope)[0].inherited);
    CHECK_FALSE(page.panel_rows(scope)[2].inherited);

    // All Providers: Right moves from the model's default to Off.
    auto action = page.handle(ftxui::Event::ArrowRight, scope);
    REQUIRE(action.has_value());
    CHECK(action->kind == Kind::Save);
    CHECK(action->value == std::optional<std::string>{"off"});
    action->value = "medium";
    auto status = page.save(scope, *action);
    CHECK_THAT(status, ContainsSubstring("User setting saved: Effort · All Providers -> Medium"));
    // What the new level does not reach is said at once.
    CHECK_THAT(status, ContainsSubstring("Own level kept: grok high"));
    CHECK(applied == std::vector<std::string>{""});
    CHECK(page.rows(scope)[0].value == "Medium");
    CHECK(page.rows(scope)[2].value == "Medium");
    CHECK(page.rows(scope)[3].value == "High");

    // A provider: 3 selects openai, Left steps back from "All providers".
    REQUIRE(page.handle(ftxui::Event::Character('3'), scope)->kind == Kind::Notice);
    CHECK(page.selected() == 2);
    action = page.handle(ftxui::Event::ArrowLeft, scope);
    REQUIRE(action.has_value());
    CHECK(action->row.provider == "openai");
    CHECK(action->value == std::optional<std::string>{"ultra"});
    status = page.save(scope, *action);
    CHECK_THAT(status, ContainsSubstring("Effort · openai -> Ultra"));
    CHECK(store.user.provider_efforts.at("openai") == "ultra");
    CHECK_FALSE(page.rows(scope)[2].inherited);

    // Backspace clears the scope's own value, once.
    action = page.handle(ftxui::Event::Backspace, scope);
    REQUIRE(action.has_value());
    CHECK(action->kind == Kind::Save);
    CHECK_FALSE(action->value.has_value());
    CHECK_THAT(page.save(scope, *action), ContainsSubstring("openai -> inherit"));
    CHECK(page.rows(scope)[2].value == "Medium");
    action = page.handle(ftxui::Event::Backspace, scope);
    REQUIRE(action.has_value());
    CHECK(action->kind == Kind::Notice);
    CHECK_THAT(action->message, ContainsSubstring("already inheriting"));

    // The footer badge row.
    REQUIRE(page.handle(ftxui::Event::ArrowUp, scope)->kind == Kind::Notice);
    CHECK(page.selected() == 1);
    action = page.handle(ftxui::Event::Return, scope);
    REQUIRE(action.has_value());
    CHECK(action->value == std::optional<std::string>{"changed"});
    CHECK_THAT(page.save(scope, *action), ContainsSubstring("Footer Badge -> Only after /effort"));
    CHECK(store.app.ui_effort == "changed");

    CHECK_THAT(page.handle(ftxui::Event::Character('e'), scope)->message,
               ContainsSubstring("only takes the listed values"));
    CHECK(page.handle(ftxui::Event::Escape, scope)->kind == Kind::Back);

    // Providers are read once per visit, not on every frame.
    CHECK(store.provider_reads == 1);
    page.open();
    static_cast<void>(page.rows(scope));
    CHECK(store.provider_reads == 2);

    store.fail = true;
    action = page.handle(ftxui::Event::ArrowRight, scope);
    REQUIRE(action.has_value());
    const auto applied_before = applied.size();
    CHECK_THAT(page.save(scope, *action), ContainsSubstring("Could not save User setting: disk full"));
    CHECK(applied.size() == applied_before);
}

TEST_CASE("A settings page longer than its panel scrolls with the selection",
          "[tui][settings][effort]") {
    std::vector<tui::SettingsPanelRow> rows;
    for (int i = 1; i <= 9; ++i) {
        tui::SettingsPanelRow row;
        row.label = std::format("provider-{}", i);
        row.value = "High";
        row.description = "Its own level.";
        rows.push_back(std::move(row));
    }
    const auto draw = [&](int selected, int max_rows) {
        return render_plain(tui::render_settings_panel(
            "User", "/tmp/settings.json", "Effort", rows, selected, "", {}, max_rows));
    };

    const auto all = draw(0, 0);
    CHECK_THAT(all, ContainsSubstring("[1] provider-1"));
    CHECK_THAT(all, ContainsSubstring("[9] provider-9"));
    CHECK_THAT(all, !ContainsSubstring("more"));

    const auto top = draw(0, 4);
    CHECK_THAT(top, ContainsSubstring("[1] provider-1"));
    CHECK_THAT(top, ContainsSubstring("[4] provider-4"));
    CHECK_THAT(top, !ContainsSubstring("[5] provider-5"));
    CHECK_THAT(top, ContainsSubstring("↓ 5 more"));
    CHECK_THAT(top, !ContainsSubstring("↑"));

    const auto middle = draw(5, 4);
    CHECK_THAT(middle, ContainsSubstring("↑ 3 more"));
    CHECK_THAT(middle, ContainsSubstring("[4] provider-4"));
    CHECK_THAT(middle, ContainsSubstring("[6] provider-6"));
    CHECK_THAT(middle, ContainsSubstring("[7] provider-7"));
    CHECK_THAT(middle, ContainsSubstring("↓ 2 more"));

    const auto bottom = draw(8, 4);
    CHECK_THAT(bottom, ContainsSubstring("↑ 5 more"));
    CHECK_THAT(bottom, ContainsSubstring("[9] provider-9"));
    CHECK_THAT(bottom, !ContainsSubstring("↓"));
}
