#include "ToolSettingsPage.hpp"

#include <algorithm>
#include <array>
#include <format>
#include <ranges>
#include <utility>

namespace tui {

namespace {

using core::tools::ToolPreset;
using core::tools::ToolSelection;

/// The preset scale: an optional hand-made stop, then every preset.
[[nodiscard]] std::vector<ToolSelection> preset_stops(const ToolSelection& current,
                                                      const std::optional<ToolSelection>& custom) {
    std::vector<ToolSelection> stops;
    if (!current.preset()) {
        stops.push_back(current);
    } else if (custom) {
        stops.push_back(*custom);
    }
    for (const auto preset : core::tools::kToolPresets) stops.push_back(ToolSelection::of(preset));
    return stops;
}

using core::tools::ToolLoading;

/// The loading scale, from declared in every request to loaded on demand.
constexpr std::array kServerLoadingScale{ToolLoading::loaded, ToolLoading::automatic,
                                         ToolLoading::on_demand};

[[nodiscard]] std::string server_loading_label(ToolLoading loading) {
    switch (loading) {
        case ToolLoading::loaded: return "Loaded";
        case ToolLoading::automatic: return "Automatic";
        case ToolLoading::on_demand: return "On demand";
    }
    return "Automatic";
}

[[nodiscard]] std::string_view server_loading_help(ToolLoading loading) {
    switch (loading) {
        case ToolLoading::loaded: return "Every schema is sent with each request.";
        case ToolLoading::automatic:
            return "Schemas are sent while all such servers fit in a tenth of the context window, at most "
                   "20,000 tokens; beyond that the model searches for the tools it needs.";
        case ToolLoading::on_demand: return "The model searches for the tools it needs and loads them.";
    }
    return {};
}

/// The loading @p step places along the scale from @p current, wrapping.
[[nodiscard]] ToolLoading stepped_loading(ToolLoading current, int step) {
    const auto size = static_cast<int>(kServerLoadingScale.size());
    const auto at = static_cast<int>(std::ranges::find(kServerLoadingScale, current)
                                     - kServerLoadingScale.begin());
    return kServerLoadingScale[static_cast<std::size_t>(((at + step) % size + size) % size)];
}

[[nodiscard]] std::string join_names(const std::vector<std::string>& names) {
    std::string joined;
    for (const auto& name : names) {
        if (!joined.empty()) joined += ',';
        joined += name;
    }
    return joined;
}

[[nodiscard]] const core::config::McpServerConfig* find_server(
    const core::config::AppConfig& config, std::string_view name) {
    const auto it = std::ranges::find(config.mcp_servers, name, &core::config::McpServerConfig::name);
    return it == config.mcp_servers.end() ? nullptr : &*it;
}

} // namespace

std::vector<ToolSettingsRow> tool_settings_rows(
    const core::config::AppConfig& config,
    const core::config::ManagedSettings& scoped,
    const std::function<bool(std::string_view)>& available,
    const std::vector<McpServerToolFacts>& servers,
    const std::optional<ToolSelection>& custom) {
    std::vector<ToolSettingsRow> rows;
    const auto selection = ToolSelection::from_setting(config.builtin_tools);
    const auto preset = selection.preset();
    const bool own = scoped.builtin_tools.has_value();

    std::size_t listed = 0;
    std::size_t offered = 0;
    for (const auto& tool : core::tools::builtin_tool_catalog()) {
        if (!available(tool.name)) continue;
        ++listed;
        if (selection.offers(tool.name)) ++offered;
    }

    // A scale the user moves along with Left/Right, drawn as radio marks.
    std::string scale;
    const auto stops = preset_stops(selection, custom);
    for (const auto& stop : stops) {
        if (!scale.empty()) scale += "  ";
        scale += stop == selection ? "\u25cf " : "\u25cb ";
        scale += core::tools::tool_selection_label(stop);
    }
    std::string help = preset ? std::string(core::tools::tool_preset_help(*preset))
        : selection == ToolSelection::only({})
            ? std::string("No built-in tools: the model has only MCP and skill tools.")
            : std::string("Your own selection. Left/Right tries the presets, and Custom comes "
                          "back to it.");
    // The count rides with the scale: a long description is cut at the edge.
    scale += std::format("   ({} of {})", offered, listed);
    rows.push_back(ToolSettingsRow{
        .kind = ToolSettingsRow::Kind::Preset,
        .label = "Preset",
        .value = std::move(scale),
        .description = std::move(help),
        .inherited = !own,
    });

    for (const auto& tool : core::tools::builtin_tool_catalog()) {
        if (!available(tool.name)) continue;
        const bool on = selection.offers(tool.name);
        rows.push_back(ToolSettingsRow{
            .kind = ToolSettingsRow::Kind::Tool,
            .name = std::string(tool.name),
            .label = std::string(tool.title),
            .value = on ? "On" : "Off",
            .description = std::format("{} ({})", tool.summary, tool.name),
            .inherited = !own,
            .on = on,
        });
    }

    for (const auto& server : servers) {
        const auto* configured = find_server(config, server.name);
        const auto loading = configured ? configured->loading : ToolLoading::automatic;
        const std::size_t off = configured ? configured->disabled_tools.size() : 0;
        std::string description = server.connected
            ? std::format("{} tool{}", server.tools.size(), server.tools.size() == 1 ? "" : "s")
            : std::string("Not connected");
        if (off > 0) description += std::format(", {} off", off);
        description += ". ";
        description += server_loading_help(loading);
        description += " Enter opens its tools.";
        rows.push_back(ToolSettingsRow{
            .kind = ToolSettingsRow::Kind::McpServer,
            .name = server.name,
            .label = std::format("MCP {}", server.name),
            .value = server_loading_label(loading),
            .description = std::move(description),
            .inherited = !scoped.mcp_tool_loading.contains(server.name),
            .on = loading != ToolLoading::loaded,
        });
    }
    return rows;
}

ConfigToolSettingsStore::ConfigToolSettingsStore(
    core::config::ConfigManager& config,
    std::function<std::filesystem::path()> workspace,
    std::function<bool(std::string_view)> available,
    std::function<std::vector<McpServerToolFacts>()> servers)
    : config_(config)
    , workspace_(std::move(workspace))
    , available_(std::move(available))
    , servers_(std::move(servers)) {}

core::config::AppConfig ConfigToolSettingsStore::config() const {
    return config_.get_config();
}

core::config::ManagedSettings
ConfigToolSettingsStore::scoped(core::config::SettingsScope scope) const {
    return config_.get_settings_overlay(scope);
}

bool ConfigToolSettingsStore::available(std::string_view name) const {
    return available_ && available_(name);
}

std::vector<McpServerToolFacts> ConfigToolSettingsStore::servers() const {
    return servers_ ? servers_() : std::vector<McpServerToolFacts>{};
}

bool ConfigToolSettingsStore::save_builtin_tools(core::config::SettingsScope scope,
                                                 const std::optional<std::string>& value,
                                                 std::string* error) {
    return config_.persist_managed_setting(
        scope, core::config::ManagedSettingKey::BuiltinTools, value, workspace_(), error);
}

bool ConfigToolSettingsStore::save_mcp_tool_loading(core::config::SettingsScope scope,
                                                    std::string_view server,
                                                    const std::optional<std::string>& value,
                                                    std::string* error) {
    return config_.persist_mcp_tool_loading(scope, server, value, workspace_(), error);
}

bool ConfigToolSettingsStore::save_mcp_tool_disabled(core::config::SettingsScope scope,
                                                     std::string_view server,
                                                     const std::optional<std::string>& value,
                                                     std::string* error) {
    return config_.persist_mcp_tool_disabled(scope, server, value, workspace_(), error);
}

ToolSettingsPage::ToolSettingsPage(
    ToolSettingsStore& store,
    std::function<std::string(const core::config::AppConfig& before)> on_saved)
    : store_(store), on_saved_(std::move(on_saved)) {}

void ToolSettingsPage::open() {
    cursor_.reset();
    servers_.reset();
    server_.reset();
    views_.clear();
}

std::vector<ToolSettingsRow> ToolSettingsPage::server_tool_rows(
    std::string_view server, core::config::SettingsScope scope) {
    std::vector<ToolSettingsRow> rows;
    const auto facts = std::ranges::find(*servers_, server, &McpServerToolFacts::name);
    if (facts == servers_->end()) return rows;
    const auto config = store_.config();
    const auto* configured = find_server(config, server);
    const auto& disabled = configured ? configured->disabled_tools : std::vector<std::string>{};
    const bool own = store_.scoped(scope).mcp_tool_disabled.contains(std::string(server));
    for (const auto& tool : facts->tools) {
        const bool on = !std::ranges::contains(disabled, tool);
        rows.push_back(ToolSettingsRow{
            .kind = ToolSettingsRow::Kind::McpTool,
            .name = tool,
            .server = std::string(server),
            .label = tool,
            .value = on ? "On" : "Off",
            .description = on ? "Offered to the model."
                              : "Switched off: offered to no one, and every call is refused.",
            .inherited = !own,
            .on = on,
        });
    }
    return rows;
}

const std::vector<ToolSettingsRow>& ToolSettingsPage::rows(core::config::SettingsScope scope) {
    if (const auto it = views_.find(scope); it != views_.end()) return it->second;
    if (!servers_) servers_ = store_.servers();
    auto& view = views_[scope];
    view = server_
        ? server_tool_rows(*server_, scope)
        : tool_settings_rows(
              store_.config(), store_.scoped(scope),
              [this](std::string_view name) { return store_.available(name); },
              *servers_, last_custom_);
    cursor_.clamp(view.size());
    return view;
}

std::vector<SettingsPanelRow> ToolSettingsPage::panel_rows(core::config::SettingsScope scope) {
    std::vector<SettingsPanelRow> panel;
    for (const auto& row : rows(scope)) {
        panel.push_back(SettingsPanelRow{
            .label = row.label,
            .value = row.value,
            .description = row.description,
            // Tool switches follow the preset row: saying it on every one of
            // them would be noise.
            .inherited = row.inherited && row.kind != ToolSettingsRow::Kind::Tool
                && row.kind != ToolSettingsRow::Kind::McpTool,
        });
    }
    return panel;
}

ToolSelection ToolSettingsPage::current_selection() const {
    return ToolSelection::from_setting(store_.config().builtin_tools);
}

std::string ToolSettingsPage::overview(core::config::SettingsScope scope) {
    std::size_t tools = 0;
    std::size_t offered = 0;
    std::size_t set_in_scope = 0;
    for (const auto& row : rows(scope)) {
        if (row.kind == ToolSettingsRow::Kind::Tool) {
            ++tools;
            if (row.on) ++offered;
        } else if (!row.inherited && row.kind != ToolSettingsRow::Kind::McpTool) {
            ++set_in_scope;
        }
    }
    auto summary = std::format("{} tools \u00b7 {} \u00b7 {} offered", tools,
                               core::tools::tool_selection_label(current_selection()), offered);
    if (set_in_scope > 0) summary += std::format(" \u00b7 {} set in this scope", set_in_scope);
    return summary;
}

std::string ToolSettingsPage::note(core::config::SettingsScope scope) {
    if (server_) {
        const auto& list = rows(scope);
        return std::format(
            "MCP {} \u00b7 {} tool{}. Left/Right switches a tool; Backspace resets the server's "
            "list; Esc returns to the tool list.",
            *server_, list.size(), list.size() == 1 ? "" : "s");
    }
    return "Presets choose among Filo's built-in tools; MCP and skill tools stay. An MCP server "
           "loaded on demand is listed by select_tools, and the model loads the tools it needs. "
           "Enter on a server opens its tools.";
}

std::optional<ToolSettingsPage::Action>
ToolSettingsPage::step_preset(const ToolSettingsRow& row, int direction) {
    const auto current = current_selection();
    const auto stops = preset_stops(current, last_custom_);
    const auto at = std::ranges::find(stops, current);
    const auto index = static_cast<int>(at - stops.begin());
    const int next = std::clamp(index + direction, 0, static_cast<int>(stops.size()) - 1);
    if (next == index) {
        return Action{.kind = Action::Kind::Notice,
                      .message = direction > 0 ? "Full is the largest preset."
                                               : "This is the smallest choice on the scale."};
    }
    // Trying a preset keeps the hand-made selection one step away.
    if (!current.preset()) last_custom_ = current;
    return Action{
        .kind = Action::Kind::Save,
        .row = row,
        .value = stops[static_cast<std::size_t>(next)].to_setting(),
    };
}

std::optional<ToolSettingsPage::Action>
ToolSettingsPage::handle(const ftxui::Event& event, core::config::SettingsScope scope) {
    using ftxui::Event;
    if (event == Event::Escape) {
        if (server_) {
            server_.reset();
            cursor_.reset();
            views_.clear();
            return Action{.kind = Action::Kind::Up};
        }
        return Action{.kind = Action::Kind::Back};
    }
    const auto& list = rows(scope);
    if (list.empty()) return std::nullopt;
    if (cursor_.handle(event, list.size())) return Action{.kind = Action::Kind::Notice};
    const auto row = list[static_cast<std::size_t>(cursor_.selected())];

    // Enter on a server opens its tools; Left/Right/Space still switch loading.
    if (row.kind == ToolSettingsRow::Kind::McpServer && event == Event::Return) {
        server_ = row.name;
        cursor_.reset();
        views_.clear();
        return Action{.kind = Action::Kind::Up};
    }

    const bool step = event == Event::ArrowLeft || event == Event::ArrowRight
        || event == Event::Return || event == Event::Character(' ');
    if (step) {
        switch (row.kind) {
            case ToolSettingsRow::Kind::Preset:
                return step_preset(row, event == Event::ArrowLeft ? -1 : 1);
            case ToolSettingsRow::Kind::Tool: {
                const auto next = current_selection().setting(row.name, !row.on);
                if (!next.preset()) last_custom_ = next;
                return Action{.kind = Action::Kind::Save, .row = row, .value = next.to_setting()};
            }
            case ToolSettingsRow::Kind::McpServer: {
                const auto config = store_.config();
                const auto* configured = find_server(config, row.name);
                const auto next = stepped_loading(
                    configured ? configured->loading : ToolLoading::automatic,
                    event == Event::ArrowLeft ? -1 : 1);
                return Action{
                    .kind = Action::Kind::Save,
                    .row = row,
                    .value = std::string(core::tools::tool_loading_name(next)),
                };
            }
            case ToolSettingsRow::Kind::McpTool: {
                const auto config = store_.config();
                const auto* configured = find_server(config, row.server);
                auto disabled = configured ? configured->disabled_tools : std::vector<std::string>{};
                if (row.on) {
                    disabled.push_back(row.name);
                } else {
                    std::erase(disabled, row.name);
                }
                // An explicit list (empty when none) so the edited scope masks
                // a lower layer's disables; only Backspace inherits.
                return Action{
                    .kind = Action::Kind::Save,
                    .row = row,
                    .value = join_names(disabled),
                };
            }
        }
    }
    if (event == Event::Backspace || event == Event::Delete) {
        if (row.inherited) {
            return Action{.kind = Action::Kind::Notice,
                          .message = std::string(kAlreadyInheritingNotice)};
        }
        return Action{.kind = Action::Kind::Save, .row = row};
    }
    if (event == Event::Character('e') || event == Event::Character('E')) {
        return Action{.kind = Action::Kind::Notice, .message = std::string(kListedValuesOnlyNotice)};
    }
    return std::nullopt;
}

std::string ToolSettingsPage::save(core::config::SettingsScope scope, const Action& action) {
    const auto& row = action.row;
    const auto before = store_.config();
    std::string error;
    bool saved = false;
    switch (row.kind) {
        case ToolSettingsRow::Kind::McpServer:
            saved = store_.save_mcp_tool_loading(scope, row.name, action.value, &error);
            break;
        case ToolSettingsRow::Kind::McpTool:
            saved = store_.save_mcp_tool_disabled(scope, row.server, action.value, &error);
            break;
        default:
            saved = store_.save_builtin_tools(scope, action.value, &error);
            break;
    }
    if (!saved) return settings_save_failed(scope, error);
    views_.clear();

    const auto shown = action.value.transform([&](const std::string& value) {
        if (row.kind == ToolSettingsRow::Kind::McpServer) {
            return server_loading_label(
                core::tools::parse_tool_loading(value).value_or(ToolLoading::automatic));
        }
        if (row.kind == ToolSettingsRow::Kind::McpTool) {
            // Read the refreshed effective list: a lower layer may still
            // disable the tool after this scope's entry was cleared.
            const auto config = store_.config();
            const auto* configured = find_server(config, row.server);
            const bool off = configured && std::ranges::contains(configured->disabled_tools, row.name);
            return std::string(off ? "Off" : "On");
        }
        const auto selection = ToolSelection::from_setting(value);
        if (row.kind == ToolSettingsRow::Kind::Tool) {
            return std::string(selection.offers(row.name) ? "On" : "Off");
        }
        return std::string(core::tools::tool_selection_label(selection));
    });
    std::string status = settings_saved(
        scope, std::format("{} \u00b7 {}", kToolsSettingsCategory, row.label), shown);
    if (on_saved_) {
        if (const auto note = on_saved_(before); !note.empty()) status += std::format(" ({})", note);
    }
    return status;
}

} // namespace tui
