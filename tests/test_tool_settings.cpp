#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "TestEnvironment.hpp"
#include "core/config/ConfigManager.hpp"
#include "core/context/CodexPromptFraming.hpp"
#include "core/context/PromptFraming.hpp"
#include "core/context/WorkingRules.hpp"
#include "core/memory/MemoryStore.hpp"
#include "core/tools/ToolNames.hpp"
#include "core/tools/ToolSelection.hpp"
#include "core/utils/InterprocessFile.hpp"
#include "core/utils/StringUtils.hpp"
#include "core/utils/Uuid.hpp"
#include "tui/ToolSettingsPage.hpp"

#include <ftxui/component/event.hpp>

#include <filesystem>
#include <ranges>
#include <fstream>
#include <optional>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using core::config::ConfigManager;
using core::config::ManagedSettingKey;
using core::config::SettingsScope;
using core::tools::ToolPreset;
using core::tools::ToolSelection;
using Catch::Matchers::ContainsSubstring;
using ftxui::Event;

namespace {

void write(const fs::path& path, std::string_view text) {
    fs::create_directories(path.parent_path());
    std::ofstream(path, std::ios::binary) << text;
}

std::string read(const fs::path& path) {
    return core::utils::read_file(path).value_or("");
}

/// Destroyed last (declared first), so the singleton is loaded from the real
/// environment again.
struct ReloadConfigOnExit {
    fs::path cwd = fs::current_path();
    ~ReloadConfigOnExit() {
        auto& manager = ConfigManager::get_instance();
        manager.set_config_override(std::nullopt);
        manager.load(cwd);
    }
};

struct ConfigFixture {
    ReloadConfigOnExit reload_on_exit;
    fs::path root = fs::canonical(fs::temp_directory_path())
        / ("filo_tools_" + core::utils::random_uuid_v4());
    fs::path base = root / "xdg" / "filo";
    fs::path project = root / "project";
    test_support::ScopedEnvVar xdg{"XDG_CONFIG_HOME", (root / "xdg").string()};
    test_support::ScopedEnvVar state{"XDG_STATE_HOME", (root / "state").string()};
    test_support::ScopedUnsetEnv profile{"FILO_PROFILE"};
    ConfigManager& manager = ConfigManager::get_instance();

    ConfigFixture() {
        manager.set_config_override(std::nullopt);
        fs::create_directories(project);
    }
    ~ConfigFixture() {
        manager.set_config_override(std::nullopt);
        std::error_code ignored;
        fs::remove_all(root, ignored);
    }
    void load() { manager.load(project); }
    [[nodiscard]] bool deferred(std::string_view name) const {
        for (const auto& server : manager.get_config().mcp_servers) {
            if (server.name == name) return server.loading == core::tools::ToolLoading::on_demand;
        }
        FAIL("no MCP server " << name);
        return false;
    }
};

class FakeStore final : public tui::ToolSettingsStore {
public:
    core::config::AppConfig app;
    core::config::ManagedSettings user;
    std::vector<tui::McpServerToolFacts> listed;

    [[nodiscard]] core::config::AppConfig config() const override { return app; }
    [[nodiscard]] core::config::ManagedSettings scoped(SettingsScope scope) const override {
        return scope == SettingsScope::User ? user : core::config::ManagedSettings{};
    }
    [[nodiscard]] bool available(std::string_view name) const override {
        // A build without Python.
        return name != core::tools::names::kPython;
    }
    [[nodiscard]] std::vector<tui::McpServerToolFacts> servers() const override { return listed; }
    bool save_builtin_tools(SettingsScope, const std::optional<std::string>& value,
                            std::string*) override {
        user.builtin_tools = value;
        app.builtin_tools = value.value_or("");
        return true;
    }
    bool save_mcp_tool_loading(SettingsScope, std::string_view server,
                               const std::optional<std::string>& value, std::string*) override {
        if (value) {
            user.mcp_tool_loading[std::string(server)] = *value;
        } else {
            user.mcp_tool_loading.erase(std::string(server));
        }
        for (auto& configured : app.mcp_servers) {
            if (configured.name == server) {
                configured.loading = value ? core::tools::parse_tool_loading(*value).value_or(
                                                 core::tools::ToolLoading::automatic)
                                           : core::tools::ToolLoading::automatic;
            }
        }
        return true;
    }
    bool save_mcp_tool_disabled(SettingsScope, std::string_view server,
                                const std::optional<std::string>& value, std::string*) override {
        if (value) {
            user.mcp_tool_disabled[std::string(server)] = *value;
        } else {
            user.mcp_tool_disabled.erase(std::string(server));
        }
        for (auto& configured : app.mcp_servers) {
            if (configured.name != server) continue;
            configured.disabled_tools.clear();
            if (value) {
                for (auto part : std::views::split(*value, ',')) {
                    auto name = core::utils::str::trim_ascii_view(
                        std::string_view(part.begin(), part.end()));
                    if (!name.empty()) configured.disabled_tools.emplace_back(name);
                }
            }
        }
        return true;
    }
};

std::string save(tui::ToolSettingsPage& page, const Event& event) {
    const auto action = page.handle(event, SettingsScope::User);
    REQUIRE(action.has_value());
    REQUIRE(action->kind == tui::ToolSettingsPage::Action::Kind::Save);
    return page.save(SettingsScope::User, *action);
}

} // namespace

// ── Configuration ───────────────────────────────────────────────────────────

TEST_CASE("settings.json saves the built-in tools and each MCP server's loading",
          "[config][tools]") {
    ConfigFixture fx;
    write(fx.base / "config.json", R"({"mcp_servers":[
        {"name":"docs","transport":"stdio","command":"docs-mcp"},
        {"name":"big","transport":"stdio","command":"big-mcp","deferred":true}]})");
    fx.load();
    std::string error;
    CHECK(fx.manager.get_config().builtin_tools.empty());
    CHECK_FALSE(fx.deferred("docs"));
    CHECK(fx.deferred("big"));

    REQUIRE(fx.manager.persist_managed_setting(
        SettingsScope::User, ManagedSettingKey::BuiltinTools, "minimal", fx.project, &error));
    REQUIRE(fx.manager.persist_mcp_tool_loading(
        SettingsScope::User, "docs", std::string(core::config::kMcpToolsOnDemand), fx.project, &error));
    REQUIRE(fx.manager.persist_mcp_tool_loading(
        SettingsScope::User, "big", std::string(core::config::kMcpToolsLoaded), fx.project, &error));
    CHECK(read(fx.base / "settings.json")
          == "{\"builtin_tools\":\"minimal\",\"mcp_tool_loading\":{\"big\":\"loaded\",\"docs\":\"on_demand\"}}\n");
    CHECK(fx.manager.get_config().builtin_tools == "minimal");
    CHECK(fx.deferred("docs"));
    CHECK_FALSE(fx.deferred("big"));

    // Beside a provider's effort, both maps stay valid JSON.
    REQUIRE(fx.manager.persist_managed_setting(
        SettingsScope::User, ManagedSettingKey::BuiltinTools, std::nullopt, fx.project, &error));
    REQUIRE(fx.manager.persist_provider_effort(SettingsScope::User, "openai", "high", fx.project, &error));
    CHECK(read(fx.base / "settings.json")
          == "{\"providers\":{\"openai\":{\"reasoning_effort\":\"high\"}},"
             "\"mcp_tool_loading\":{\"big\":\"loaded\",\"docs\":\"on_demand\"}}\n");
    CHECK(fx.deferred("docs"));
    REQUIRE(fx.manager.persist_provider_effort(SettingsScope::User, "openai", std::nullopt, fx.project, &error));

    // The workspace's choice wins over the user's.
    REQUIRE(fx.manager.persist_mcp_tool_loading(
        SettingsScope::Workspace, "docs", std::string(core::config::kMcpToolsLoaded), fx.project, &error));
    CHECK_FALSE(fx.deferred("docs"));

    // A server no layer defines is not created, and a bad value is refused.
    REQUIRE(fx.manager.persist_mcp_tool_loading(
        SettingsScope::User, "ghost", std::string(core::config::kMcpToolsOnDemand), fx.project, &error));
    CHECK(fx.manager.get_config().mcp_servers.size() == 2);
    CHECK_FALSE(fx.manager.persist_mcp_tool_loading(
        SettingsScope::User, "docs", std::string("sometimes"), fx.project, &error));
    CHECK_THAT(error, ContainsSubstring("on_demand"));

    // Clearing returns each server to its own `deferred`.
    for (const auto* name : {"docs", "big", "ghost"}) {
        REQUIRE(fx.manager.persist_mcp_tool_loading(SettingsScope::User, name, std::nullopt, fx.project, &error));
    }
    REQUIRE(fx.manager.persist_mcp_tool_loading(SettingsScope::Workspace, "docs", std::nullopt, fx.project, &error));
    REQUIRE(fx.manager.persist_managed_setting(
        SettingsScope::User, ManagedSettingKey::BuiltinTools, std::nullopt, fx.project, &error));
    CHECK_FALSE(fs::exists(fx.base / "settings.json"));
    CHECK_FALSE(fx.deferred("docs"));
    CHECK(fx.deferred("big"));
}

// ── Prompt ──────────────────────────────────────────────────────────────────

TEST_CASE("The prompt speaks only of the tools the conversation offers", "[context][tools]") {
    const core::context::FiloPromptFraming framing;
    const auto full = framing.runtime("BUILD", ToolSelection::all());
    CHECK(full.find(std::string(core::context::working_rule_text(
              core::context::WorkingRule::ToolEfficiency))) != std::string::npos);
    CHECK_THAT(full, ContainsSubstring("via the `task` tool"));

    const auto minimal = framing.runtime("BUILD", ToolSelection::of(ToolPreset::Minimal));
    CHECK_THAT(minimal, !ContainsSubstring("`task`"));
    CHECK_THAT(minimal, !ContainsSubstring("Prefer dedicated tools"));
    CHECK_THAT(minimal, ContainsSubstring("into one command or script"));

    const auto basic = framing.runtime("BUILD", ToolSelection::of(ToolPreset::Basic));
    CHECK_THAT(basic, ContainsSubstring("Prefer dedicated tools over shell (read, apply_patch);"));
    CHECK_THAT(basic, !ContainsSubstring("`task`"));

    // Every dedicated tool kept but the shell switched off: the rule must not
    // say "over shell", naming a capability the conversation does not have.
    const auto no_shell = framing.runtime("BUILD", ToolSelection::all().setting("run_terminal_command", false));
    CHECK_THAT(no_shell, ContainsSubstring("Prefer dedicated tools (read, grep_search, apply_patch, python);"));
    CHECK_THAT(no_shell, !ContainsSubstring("over shell"));
}

TEST_CASE("The memory block points only at the memory tools the conversation offers",
          "[memory][tools]") {
    core::memory::MemoryState state;
    state.settings.enabled = true;
    state.settings.auto_capture = true;
    for (int i = 0; i < 3; ++i) {
        core::memory::MemoryEntry entry;
        entry.id = "m" + std::to_string(i);
        entry.content = "Fact " + std::to_string(i);
        entry.scope = "project";
        state.entries.push_back(std::move(entry));
    }
    const auto full = core::memory::build_memory_prompt_block(state, 1);
    CHECK_THAT(full, ContainsSubstring("[Memory Capture]"));
    CHECK_THAT(full, ContainsSubstring("`conversation` tool"));
    CHECK_THAT(full, ContainsSubstring("search them with the `memory`"));

    const auto bare = core::memory::build_memory_prompt_block(
        state, 1, true, {.memory = false, .conversation = false});
    CHECK_THAT(bare, ContainsSubstring("Fact 0"));
    CHECK_THAT(bare, !ContainsSubstring("[Memory Capture]"));
    CHECK_THAT(bare, !ContainsSubstring("`conversation`"));
    CHECK_THAT(bare, !ContainsSubstring("`memory`"));
}

// ── Tools page ──────────────────────────────────────────────────────────────

TEST_CASE("The Tools page lists a preset scale, the available tools and MCP servers",
          "[tui][tools]") {
    FakeStore store;
    store.app.mcp_servers.push_back({.name = "docs", .transport = "stdio", .command = "docs"});
    store.listed.push_back({.name = "docs", .tools = std::vector<std::string>(12, "t"), .connected = true});
    tui::ToolSettingsPage page(store, nullptr);
    page.open();

    const auto& rows = page.rows(SettingsScope::User);
    REQUIRE(rows.size() == 1 + core::tools::builtin_tool_catalog().size() - 1 + 1);
    CHECK(rows.front().kind == tui::ToolSettingsRow::Kind::Preset);
    CHECK(rows.front().value == "\u25cb Minimal  \u25cb Basic  \u25cb Advanced  \u25cf Full   (23 of 23)");
    CHECK(rows.front().inherited);
    CHECK(std::ranges::none_of(rows, [](const auto& row) { return row.name == "python"; }));
    CHECK(rows[1].label == "Shell");
    CHECK(rows.back().label == "MCP docs");
    CHECK(rows.back().value == "Automatic");
    CHECK_THAT(rows.back().description, ContainsSubstring("12 tools."));
}

TEST_CASE("The Tools page steps presets, keeps a hand-made selection, and switches tools",
          "[tui][tools]") {
    FakeStore store;
    store.app.mcp_servers.push_back({.name = "docs", .transport = "stdio", .command = "docs"});
    store.listed.push_back({.name = "docs", .tools = {"a", "b"}, .connected = true});
    tui::ToolSettingsPage page(store, nullptr);
    page.open();

    // Full is the end of the scale.
    const auto at_end = page.handle(Event::ArrowRight, SettingsScope::User);
    REQUIRE(at_end.has_value());
    CHECK(at_end->kind == tui::ToolSettingsPage::Action::Kind::Notice);

    CHECK_THAT(save(page, Event::ArrowLeft), ContainsSubstring("Advanced"));
    CHECK(store.user.builtin_tools == "advanced");
    save(page, Event::ArrowLeft);
    save(page, Event::ArrowLeft);
    CHECK(store.app.builtin_tools == "minimal");

    // Switching Read on (row 3: preset, shell, read) makes a Custom selection.
    REQUIRE(page.handle(Event::ArrowDown, SettingsScope::User).has_value());
    REQUIRE(page.handle(Event::ArrowDown, SettingsScope::User).has_value());
    CHECK(page.rows(SettingsScope::User)[2].label == "Read");
    CHECK_THAT(save(page, Event::Return), ContainsSubstring("Read -> On"));
    CHECK(store.app.builtin_tools == "run_terminal_command,read");
    CHECK(page.rows(SettingsScope::User).front().value
          == "\u25cf Custom  \u25cb Minimal  \u25cb Basic  \u25cb Advanced  \u25cb Full   (2 of 23)");

    // Trying a preset keeps Custom on the scale, one step back.
    REQUIRE(page.handle(Event::Character('1'), SettingsScope::User).has_value());
    save(page, Event::ArrowRight);
    CHECK(store.app.builtin_tools == "minimal");
    CHECK(page.rows(SettingsScope::User).front().value
          == "\u25cb Custom  \u25cf Minimal  \u25cb Basic  \u25cb Advanced  \u25cb Full   (1 of 23)");
    save(page, Event::ArrowLeft);
    CHECK(store.app.builtin_tools == "run_terminal_command,read");

    // An MCP server steps along loaded, automatic and on demand, and resets.
    const auto last = page.rows(SettingsScope::User).size();
    for (std::size_t i = 0; i + 1 < last; ++i) {
        REQUIRE(page.handle(Event::ArrowDown, SettingsScope::User).has_value());
    }
    CHECK_THAT(save(page, Event::ArrowRight), ContainsSubstring("On demand"));
    CHECK(store.user.mcp_tool_loading.at("docs") == "on_demand");
    CHECK(page.rows(SettingsScope::User).back().value == "On demand");
    CHECK_THAT(save(page, Event::ArrowLeft), ContainsSubstring("Automatic"));
    CHECK_THAT(save(page, Event::ArrowLeft), ContainsSubstring("Loaded"));
    CHECK(store.user.mcp_tool_loading.at("docs") == "loaded");
    save(page, Event::Backspace);
    CHECK(store.user.mcp_tool_loading.empty());
    const auto again = page.handle(Event::Backspace, SettingsScope::User);
    REQUIRE(again.has_value());
    CHECK(again->kind == tui::ToolSettingsPage::Action::Kind::Notice);
}

TEST_CASE("Enter on an MCP server opens its tools, and a switch saves the disabled list",
          "[tui][tools]") {
    FakeStore store;
    store.app.mcp_servers.push_back({.name = "docs", .transport = "stdio", .command = "docs"});
    store.listed.push_back({.name = "docs", .tools = {"search", "archive"}, .connected = true});
    tui::ToolSettingsPage page(store, nullptr);
    page.open();

    // Walk to the server row (preset + 23 built-ins, then the server).
    const auto last = page.rows(SettingsScope::User).size();
    for (std::size_t i = 0; i + 1 < last; ++i) {
        REQUIRE(page.handle(Event::ArrowDown, SettingsScope::User).has_value());
    }
    CHECK(page.rows(SettingsScope::User).back().kind == tui::ToolSettingsRow::Kind::McpServer);

    // Enter drills in; the rows are now the server's tools.
    const auto drill = page.handle(Event::Return, SettingsScope::User);
    REQUIRE(drill.has_value());
    CHECK(drill->kind == tui::ToolSettingsPage::Action::Kind::Up);
    const auto& tools = page.rows(SettingsScope::User);
    REQUIRE(tools.size() == 2);
    CHECK(tools[0].kind == tui::ToolSettingsRow::Kind::McpTool);
    CHECK(tools[0].name == "search");
    CHECK(tools[0].value == "On");

    // Switching the first tool off saves it as the server's disabled list.
    CHECK_THAT(save(page, Event::ArrowRight), ContainsSubstring("search -> Off"));
    CHECK(store.user.mcp_tool_disabled.at("docs") == "search");
    CHECK(page.rows(SettingsScope::User)[0].value == "Off");

    // Esc returns to the tool list, where the server row reports one off.
    const auto up = page.handle(Event::Escape, SettingsScope::User);
    REQUIRE(up.has_value());
    CHECK(up->kind == tui::ToolSettingsPage::Action::Kind::Up);
    CHECK_THAT(page.rows(SettingsScope::User).back().description, ContainsSubstring("1 off"));

    // Backspace on a tool row resets the whole server list. Walk back to the
    // server row and drill in again.
    const auto count = page.rows(SettingsScope::User).size();
    for (std::size_t i = 0; i + 1 < count; ++i) {
        REQUIRE(page.handle(Event::ArrowDown, SettingsScope::User).has_value());
    }
    REQUIRE(page.handle(Event::Return, SettingsScope::User).has_value());  // drill in again
    save(page, Event::Backspace);
    CHECK(store.user.mcp_tool_disabled.empty());
    CHECK(page.rows(SettingsScope::User)[0].value == "On");
}

TEST_CASE("settings.json saves each MCP server's disabled tools, workspace over user",
          "[config][tools]") {
    ConfigFixture fx;
    write(fx.base / "config.json", R"({"mcp_servers":[
        {"name":"docs","transport":"stdio","command":"docs-mcp"}]})");
    fx.load();
    std::string error;
    REQUIRE(fx.manager.persist_mcp_tool_disabled(
        SettingsScope::User, "docs", std::string("archive,delete"), fx.project, &error));
    CHECK(read(fx.base / "settings.json")
          == "{\"mcp_tool_disabled\":{\"docs\":\"archive,delete\"}}\n");
    const auto disabled = [&] {
        for (const auto& server : fx.manager.get_config().mcp_servers) {
            if (server.name == "docs") return server.disabled_tools;
        }
        return std::vector<std::string>{};
    };
    CHECK(disabled() == std::vector<std::string>{"archive", "delete"});

    // The workspace list replaces the user's.
    REQUIRE(fx.manager.persist_mcp_tool_disabled(
        SettingsScope::Workspace, "docs", std::string("archive"), fx.project, &error));
    CHECK(disabled() == std::vector<std::string>{"archive"});

    // An explicit empty list masks the user's; nullopt inherits it again.
    REQUIRE(fx.manager.persist_mcp_tool_disabled(
        SettingsScope::Workspace, "docs", std::string(" , "), fx.project, &error));
    CHECK(disabled().empty());
    REQUIRE(fx.manager.persist_mcp_tool_disabled(SettingsScope::Workspace, "docs", std::nullopt, fx.project, &error));
    CHECK(disabled() == std::vector<std::string>{"archive", "delete"});
    REQUIRE(fx.manager.persist_mcp_tool_disabled(SettingsScope::User, "docs", std::nullopt, fx.project, &error));
    CHECK(disabled().empty());
    CHECK_FALSE(fs::exists(fx.base / "settings.json"));
}

TEST_CASE("The Codex prompt names only the search tools the conversation offers",
          "[context][tools]") {
    core::context::CodexPrompt prompt;
    prompt.instructions =
        "You are Codex.\n\n- When you search for text or files, use `rg` and `find`.\n- Edit carefully.";
    const core::context::CodexPromptFraming framing(prompt);

    const auto full = framing.runtime("BUILD", ToolSelection::all());
    CHECK_THAT(full, ContainsSubstring("`grep_search`"));
    CHECK_THAT(full, ContainsSubstring("`file_search`"));

    const auto minimal = framing.runtime("BUILD", ToolSelection::of(ToolPreset::Minimal));
    CHECK_THAT(minimal, !ContainsSubstring("`grep_search`"));
    CHECK_THAT(minimal, !ContainsSubstring("`file_search`"));
    CHECK_THAT(minimal, ContainsSubstring("use the shell"));

    const auto only_grep = framing.runtime(
        "BUILD", ToolSelection::of(ToolPreset::Minimal).setting("grep_search", true));
    CHECK_THAT(only_grep, ContainsSubstring("`grep_search`"));
    CHECK_THAT(only_grep, !ContainsSubstring("`file_search`"));
}

TEST_CASE("The --tools flag accepts presets, none and tool lists, and refuses nonsense",
          "[tools][cli]") {
    CHECK(ToolSelection::parse("minimal") == ToolSelection::of(ToolPreset::Minimal));
    CHECK(ToolSelection::parse("shell") == ToolSelection::of(ToolPreset::Minimal));
    CHECK(ToolSelection::parse("shell,read")
          == ToolSelection::of(ToolPreset::Minimal).setting("read", true));
    CHECK(ToolSelection::parse("none") == ToolSelection::only({}));
    CHECK_FALSE(ToolSelection::parse("everything").has_value());
    CHECK_FALSE(ToolSelection::parse("").has_value());
}
