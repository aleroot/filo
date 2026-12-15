#pragma once

#include "PromptComponents.hpp"
#include "SettingsInput.hpp"
#include "core/config/ConfigManager.hpp"
#include "core/tools/ToolSelection.hpp"

#include <ftxui/component/event.hpp>

#include <cstddef>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace tui {

/// The /settings category that selects the tools the model is offered.
inline constexpr std::string_view kToolsSettingsCategory = "Tools";

/// One configured MCP server, as the Tools page lists it.
struct McpServerToolFacts {
    std::string name;
    /// The tools the server registered, in its own order; empty while it is
    /// not connected.
    std::vector<std::string> tools;
    bool connected = false;
};

/// One row of the Tools page.
struct ToolSettingsRow {
    enum class Kind {
        Preset,     ///< The preset scale of the built-in tools.
        Tool,       ///< One built-in tool, on or off.
        McpServer,  ///< One MCP server: loaded, automatic or on demand; Enter opens its tools.
        McpTool,    ///< One tool of the opened MCP server, on or off.
    };
    Kind kind = Kind::Preset;
    /// The tool or server name; empty for the preset row. For an McpTool row
    /// this is the tool name; `server` names the server it belongs to.
    std::string name;
    std::string server;
    std::string label;
    std::string value;
    std::string description;
    /// The edited scope does not set it; the value comes from below.
    bool inherited = true;
    /// A tool that is offered, a server whose tools may be withheld.
    bool on = false;
};

/// The preset row, one row per built-in tool @p available reports, then one
/// row per MCP server, for the selection @p config holds. @p custom is the
/// hand-made selection the preset scale can return to, if any.
[[nodiscard]] std::vector<ToolSettingsRow> tool_settings_rows(
    const core::config::AppConfig& config,
    const core::config::ManagedSettings& scoped,
    const std::function<bool(std::string_view)>& available,
    const std::vector<McpServerToolFacts>& servers,
    const std::optional<core::tools::ToolSelection>& custom);

/// Where the Tools page reads and saves what it shows.
class ToolSettingsStore {
public:
    virtual ~ToolSettingsStore() = default;
    /// The configuration in effect now.
    [[nodiscard]] virtual core::config::AppConfig config() const = 0;
    /// What `scope` itself sets.
    [[nodiscard]] virtual core::config::ManagedSettings
    scoped(core::config::SettingsScope scope) const = 0;
    /// Whether the built-in tool @p name exists in this session (Python
    /// needs a build with it, memory can be off).
    [[nodiscard]] virtual bool available(std::string_view name) const = 0;
    /// The configured MCP servers, in configuration order.
    [[nodiscard]] virtual std::vector<McpServerToolFacts> servers() const = 0;
    /// Sets, or with nullopt clears, `builtin_tools`.
    virtual bool save_builtin_tools(core::config::SettingsScope scope,
                                    const std::optional<std::string>& value,
                                    std::string* error) = 0;
    /// Sets, or with nullopt clears, one server's `mcp_tool_loading`.
    virtual bool save_mcp_tool_loading(core::config::SettingsScope scope,
                                       std::string_view server,
                                       const std::optional<std::string>& value,
                                       std::string* error) = 0;
    /// Sets, or with nullopt clears, one server's `mcp_tool_disabled` list.
    virtual bool save_mcp_tool_disabled(core::config::SettingsScope scope,
                                        std::string_view server,
                                        const std::optional<std::string>& value,
                                        std::string* error) = 0;
};

/// The store backed by the loaded configuration. `workspace` names the
/// directory workspace-scoped files belong to.
class ConfigToolSettingsStore final : public ToolSettingsStore {
public:
    ConfigToolSettingsStore(core::config::ConfigManager& config,
                            std::function<std::filesystem::path()> workspace,
                            std::function<bool(std::string_view)> available,
                            std::function<std::vector<McpServerToolFacts>()> servers);
    [[nodiscard]] core::config::AppConfig config() const override;
    [[nodiscard]] core::config::ManagedSettings
    scoped(core::config::SettingsScope scope) const override;
    [[nodiscard]] bool available(std::string_view name) const override;
    [[nodiscard]] std::vector<McpServerToolFacts> servers() const override;
    bool save_builtin_tools(core::config::SettingsScope scope,
                            const std::optional<std::string>& value,
                            std::string* error) override;
    bool save_mcp_tool_loading(core::config::SettingsScope scope,
                               std::string_view server,
                               const std::optional<std::string>& value,
                               std::string* error) override;
    bool save_mcp_tool_disabled(core::config::SettingsScope scope,
                                std::string_view server,
                                const std::optional<std::string>& value,
                                std::string* error) override;

private:
    core::config::ConfigManager& config_;
    std::function<std::filesystem::path()> workspace_;
    std::function<bool(std::string_view)> available_;
    std::function<std::vector<McpServerToolFacts>()> servers_;
};

/// The drilled-in Tools page of /settings: a preset scale for the built-in
/// tools, a switch per built-in tool, and a row per MCP server. Enter on a
/// server opens its tools, each with a switch; Esc returns to the list.
/// UI thread only.
class ToolSettingsPage {
public:
    struct Action {
        enum class Kind {
            Save,    ///< Store `value` (nullopt: clear the scope's own) for `row`.
            Back,    ///< Return to the category overview.
            Up,      ///< Returned from a server's tools to the tool list.
            Notice,  ///< Nothing to do but tell the user `message`.
        };
        Kind kind;
        ToolSettingsRow row = {};
        std::optional<std::string> value = {};
        std::string message = {};
    };

    /// `on_saved` runs after every successful save with the configuration as
    /// it was before, so the host can apply what changed to open
    /// conversations. It may return a note to append to the status line.
    ToolSettingsPage(ToolSettingsStore& store,
                     std::function<std::string(const core::config::AppConfig& before)> on_saved);

    /// Entering the page: first row selected, servers and files read again.
    /// The hand-made selection the scale can return to survives a visit.
    void open();
    [[nodiscard]] const std::vector<ToolSettingsRow>& rows(core::config::SettingsScope scope);
    /// rows() as the /settings panel draws them.
    [[nodiscard]] std::vector<SettingsPanelRow> panel_rows(core::config::SettingsScope scope);
    [[nodiscard]] int selected() const noexcept { return cursor_.selected(); }
    /// The category's line in the /settings overview: "23 tools · Basic ·
    /// 6 offered", and how many of its choices the scope sets.
    [[nodiscard]] std::string overview(core::config::SettingsScope scope);
    /// The note above the rows: what the page chooses, or which server's
    /// tools are open.
    [[nodiscard]] std::string note(core::config::SettingsScope scope);

    /// Nullopt for keys the page does not use (the host handles those, Tab
    /// for instance).
    [[nodiscard]] std::optional<Action> handle(const ftxui::Event& event,
                                               core::config::SettingsScope scope);

    /// Carries out a Save action and returns the status line to show.
    std::string save(core::config::SettingsScope scope, const Action& action);

private:
    [[nodiscard]] core::tools::ToolSelection current_selection() const;
    [[nodiscard]] std::optional<Action> step_preset(const ToolSettingsRow& row, int direction);
    [[nodiscard]] std::vector<ToolSettingsRow> server_tool_rows(
        std::string_view server, core::config::SettingsScope scope);

    ToolSettingsStore& store_;
    std::function<std::string(const core::config::AppConfig& before)> on_saved_;
    std::optional<std::vector<McpServerToolFacts>> servers_;
    /// The server whose tools are open, if any.
    std::optional<std::string> server_;
    std::map<core::config::SettingsScope, std::vector<ToolSettingsRow>> views_;
    /// The last hand-made selection, kept while the user tries presets.
    std::optional<core::tools::ToolSelection> last_custom_;
    SettingsRowCursor cursor_;
};

} // namespace tui
