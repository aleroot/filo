#include "ToolSettingsPage.hpp"

#include <algorithm>
#include <format>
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

[[nodiscard]] std::string server_loading_label(bool deferred) {
    return deferred ? "On demand" : "Loaded";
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
        const auto configured = std::ranges::find(config.mcp_servers, server.name,
                                                  &core::config::McpServerConfig::name);
        const bool deferred = configured != config.mcp_servers.end() && configured->deferred;
        std::string description = server.tool_count
            ? std::format("{} tool{}. ", *server.tool_count, *server.tool_count == 1 ? "" : "s")
            : std::string("Not connected. ");
        description += deferred
            ? "Listed by select_tools: the model loads the ones it needs."
            : "Every schema is sent with each request.";
        rows.push_back(ToolSettingsRow{
            .kind = ToolSettingsRow::Kind::McpServer,
            .name = server.name,
            .label = std::format("MCP {}", server.name),
            .value = server_loading_label(deferred),
            .description = std::move(description),
            .inherited = !scoped.mcp_tool_loading.contains(server.name),
            .on = deferred,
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

ToolSettingsPage::ToolSettingsPage(
    ToolSettingsStore& store,
    std::function<std::string(const core::config::AppConfig& before)> on_saved)
    : store_(store), on_saved_(std::move(on_saved)) {}

void ToolSettingsPage::open() {
    cursor_.reset();
    servers_.reset();
    views_.clear();
}

const std::vector<ToolSettingsRow>& ToolSettingsPage::rows(core::config::SettingsScope scope) {
    if (const auto it = views_.find(scope); it != views_.end()) return it->second;
    if (!servers_) servers_ = store_.servers();
    auto& view = views_[scope];
    view = tool_settings_rows(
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
            .inherited = row.inherited && row.kind != ToolSettingsRow::Kind::Tool,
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
        } else if (!row.inherited) {
            ++set_in_scope;
        }
    }
    auto summary = std::format("{} tools \u00b7 {} \u00b7 {} offered", tools,
                               core::tools::tool_selection_label(current_selection()), offered);
    if (set_in_scope > 0) summary += std::format(" \u00b7 {} set in this scope", set_in_scope);
    return summary;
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
    if (event == Event::Escape) return Action{.kind = Action::Kind::Back};
    const auto& list = rows(scope);
    if (list.empty()) return std::nullopt;
    if (cursor_.handle(event, list.size())) return Action{.kind = Action::Kind::Notice};
    const auto row = list[static_cast<std::size_t>(cursor_.selected())];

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
            case ToolSettingsRow::Kind::McpServer:
                return Action{
                    .kind = Action::Kind::Save,
                    .row = row,
                    .value = std::string(row.on ? core::config::kMcpToolsLoaded
                                                : core::config::kMcpToolsOnDemand),
                };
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
    const bool server = row.kind == ToolSettingsRow::Kind::McpServer;
    const bool saved = server
        ? store_.save_mcp_tool_loading(scope, row.name, action.value, &error)
        : store_.save_builtin_tools(scope, action.value, &error);
    if (!saved) return settings_save_failed(scope, error);
    views_.clear();

    const auto shown = action.value.transform([&](const std::string& value) {
        if (server) return server_loading_label(value == core::config::kMcpToolsOnDemand);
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
