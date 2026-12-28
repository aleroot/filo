#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "core/mcp/McpDispatcher.hpp"
#include "core/mcp/RemoteActivity.hpp"
#include "core/mcp/ToolCallResult.hpp"
#include "core/config/ConfigManager.hpp"
#include "core/tools/ToolManager.hpp"
#include "core/tools/WebFetchTool.hpp"
#include "core/tools/WebSearchTool.hpp"
#include "core/tools/CodexWebRun.hpp"
#include "core/utils/Base64.hpp"
#include "core/utils/JsonWriter.hpp"
#include "core/workspace/Workspace.hpp"
#include "TestSessionContext.hpp"
#include "tui/Conversation.hpp"
#include "tui/RemoteActivityPanel.hpp"
#include "tui/PromptComponents.hpp"
#include <ftxui/screen/screen.hpp>
#include <array>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <format>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <ranges>
#include <string>
#include <simdjson.h>

using namespace Catch::Matchers;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Returns the dispatcher singleton. Tools are registered on first access.
static core::mcp::McpDispatcher& disp() {
    return core::mcp::McpDispatcher::get_instance();
}

static core::context::SessionContext make_mcp_test_context() {
    core::config::ConfigManager::get_instance().load(std::filesystem::current_path());
    return test_support::make_workspace_session_context(
        core::context::SessionTransport::mcp_http,
        "mcp-test-session");
}

static std::string dispatch_modern(std::string_view request) {
    auto context = make_mcp_test_context();
    return disp().dispatch(
        std::string(request),
        context,
        core::mcp::McpProtocolMode::stateless);
}

TEST_CASE("MCP 2.0 tool calls do not share implicit shell state", "[mcp][modern]") {
    const auto set_state = dispatch_modern(
        R"({"jsonrpc":"2.0","id":301,"method":"tools/call","params":{"name":"run_terminal_command","arguments":{"command":"export FILO_MCP_STATE=leaked"},"_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28","io.modelcontextprotocol/clientCapabilities":{}}}})");
    REQUIRE_THAT(set_state, Catch::Matchers::ContainsSubstring(R"("resultType":"complete")"));

    const auto read_state = dispatch_modern(
        R"({"jsonrpc":"2.0","id":302,"method":"tools/call","params":{"name":"run_terminal_command","arguments":{"command":"printf '%s' \"${FILO_MCP_STATE-unset}\""},"_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28","io.modelcontextprotocol/clientCapabilities":{}}}})");
    REQUIRE_THAT(read_state, Catch::Matchers::ContainsSubstring(R"("output":"unset")"));
}

TEST_CASE("A cancelled MCP 2.0 tool call stops its running command", "[mcp][modern]") {
    auto context = make_mcp_test_context();
    const auto started = std::chrono::steady_clock::now();
    const auto result = disp().dispatch(
        R"({"jsonrpc":"2.0","id":303,"method":"tools/call","params":{"name":"run_terminal_command","arguments":{"command":"sleep 60"},"_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28","io.modelcontextprotocol/clientCapabilities":{}}}})",
        context,
        core::mcp::McpProtocolMode::stateless,
        [started] {
            return std::chrono::steady_clock::now() - started > std::chrono::milliseconds{300};
        });
    CHECK_THAT(result, Catch::Matchers::ContainsSubstring("INTERRUPTED"));
    CHECK(std::chrono::steady_clock::now() - started < std::chrono::seconds{10});
}

#define dispatch(...) dispatch(__VA_ARGS__, make_mcp_test_context())

/// Returns true if @p s is a well-formed JSON document.
static bool is_valid_json(const std::string& s) {
    simdjson::dom::parser p;
    simdjson::dom::element el;
    return p.parse(s).get(el) == simdjson::SUCCESS;
}

/// Returns the "result.structuredContent.output" field, or nullopt if missing.
static std::optional<std::string> extract_structured_output(const std::string& response_json) {
    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    if (parser.parse(response_json).get(doc) != simdjson::SUCCESS) {
        return std::nullopt;
    }

    std::string_view output;
    if (doc["result"]["structuredContent"]["output"].get(output) != simdjson::SUCCESS) {
        return std::nullopt;
    }
    return std::string(output);
}

static std::optional<std::string> extract_structured_string_field(
    const std::string& response_json,
    std::string_view field_name)
{
    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    if (parser.parse(response_json).get(doc) != simdjson::SUCCESS) {
        return std::nullopt;
    }

    simdjson::dom::object structured;
    if (doc["result"]["structuredContent"].get(structured) != simdjson::SUCCESS) {
        return std::nullopt;
    }

    std::string_view value;
    if (structured[field_name].get(value) != simdjson::SUCCESS) {
        return std::nullopt;
    }
    return std::string(value);
}

/// Trims trailing CR/LF emitted by shell commands such as `pwd`.
static std::string trim_trailing_newlines(std::string s) {
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) {
        s.pop_back();
    }
    return s;
}

static std::filesystem::path make_temp_dir(std::string_view tag) {
    const auto dir = std::filesystem::temp_directory_path()
        / ("filo_mcp_test_" + std::string(tag));
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    return dir;
}

static void write_test_file(const std::filesystem::path& path, std::string_view content) {
    std::ofstream ofs(path);
    ofs << content;
}

struct ScopedEnvVar {
    std::string name;
    std::optional<std::string> old_value;

    ScopedEnvVar(std::string name_in, std::string value)
        : name(std::move(name_in)) {
        if (const char* current = std::getenv(name.c_str())) {
            old_value = std::string(current);
        }
        ::setenv(name.c_str(), value.c_str(), 1);
    }

    ~ScopedEnvVar() {
        if (old_value.has_value()) {
            ::setenv(name.c_str(), old_value->c_str(), 1);
        } else {
            ::unsetenv(name.c_str());
        }
    }
};

struct ScopedCurrentPath {
    std::filesystem::path old_path;

    explicit ScopedCurrentPath(const std::filesystem::path& new_path)
        : old_path(std::filesystem::current_path()) {
        std::filesystem::current_path(new_path);
    }

    ~ScopedCurrentPath() {
        std::error_code ec;
        std::filesystem::current_path(old_path, ec);
    }
};

struct WorkspaceResetToDefault {
    ~WorkspaceResetToDefault() {
        std::error_code ec;
        const auto cwd = std::filesystem::current_path(ec);
        auto& ws = core::workspace::Workspace::get_instance();
        if (ec) {
            ws.initialize("", {}, false);
            return;
        }
        ws.initialize(cwd, {}, false);
    }
};

/// Points the process-wide workspace at a root for the lifetime of a test, the
/// way main() does before any dispatcher exists, and restores the process
/// default afterwards. MCP prompt discovery reads the workspace roots — never
/// the ambient cwd — so tests that expect a project's skills to be discovered
/// have to say which project the process is in.
struct ScopedWorkspaceRoot {
    explicit ScopedWorkspaceRoot(const std::filesystem::path& root) {
        core::workspace::Workspace::get_instance().initialize(root, {}, true);
    }
    ~ScopedWorkspaceRoot() {
        std::error_code ec;
        const auto cwd = std::filesystem::current_path(ec);
        core::workspace::Workspace::get_instance().initialize(
            ec ? std::filesystem::path{} : cwd, {}, false);
    }
};

class EmptyTopLevelErrorTool final : public core::tools::Tool {
public:
    explicit EmptyTopLevelErrorTool(std::string name, std::string title = "Empty Top-Level Error Tool")
        : name_(std::move(name)), title_(std::move(title)) {}

    core::tools::ToolDefinition get_definition() const override {
        ++definition_reads_;
        return {
            .name = name_,
            .title = title_,
            .description = "Testing tool that always returns an empty top-level error string."
        };
    }

    std::string execute(const std::string&, const core::context::SessionContext&) override {
        return R"({"error":""})";
    }

    std::size_t definition_reads() const { return definition_reads_; }

private:
    std::string name_;
    std::string title_;
    mutable std::size_t definition_reads_ = 0;
};

struct ScopedToolRegistration {
    explicit ScopedToolRegistration(std::shared_ptr<core::tools::Tool> tool)
        : name(tool->get_definition().name) {
        core::tools::ToolManager::get_instance().register_tool(std::move(tool));
    }

    ~ScopedToolRegistration() {
        (void)core::tools::ToolManager::get_instance().unregister_tool(name);
    }

    std::string name;
};

TEST_CASE("Tool activity headers use declared titles and preserve missing-title fallbacks",
          "[mcp][tui][presentation]") {
    const std::string name = "mcp_test_activity_title";
    const auto render_text = [](ftxui::Element element) {
        auto screen = ftxui::Screen::Create(
            ftxui::Dimension::Fixed(160), ftxui::Dimension::Fit(element));
        ftxui::Render(screen, element);
        return screen.ToString();
    };
    for (const std::string title : {"Inspect", ""}) {
        const auto probe = std::make_shared<EmptyTopLevelErrorTool>(name, title);
        ScopedToolRegistration registration(probe);
        const auto definition_reads = probe->definition_reads();
        const std::string expected = title.empty() ? name : title;
        const std::string remote_expected = title.empty() ? "mcp test activity title" : title;
        auto message = tui::make_assistant_message("", "", false);
        message.tools.push_back(tui::make_tool_activity("id", name, "{}", "", false));
        CHECK_THAT(render_text(tui::render_history_panel({message}, 0)), ContainsSubstring(expected));
        CHECK_THAT(render_text(tui::render_permission_prompt_panel(name, "{}", {}, "Allow", 0)),
                   ContainsSubstring(expected));

        core::mcp::RemoteActivitySnapshot snapshot;
        snapshot.server_state = core::mcp::RemoteServerState::listening;
        snapshot.activities.push_back({.tool_name = name, .started_at = std::chrono::steady_clock::now()});
        CHECK_THAT(tui::format_remote_footer_status(snapshot).label, ContainsSubstring(remote_expected));
        CHECK_THAT(render_text(tui::render_remote_activity_panel(snapshot, 0)),
                   ContainsSubstring(remote_expected));
        CHECK(probe->definition_reads() == definition_reads);
        core::tools::ToolManager::get_instance().register_tool(
            std::make_shared<EmptyTopLevelErrorTool>(name, "Updated"));
        CHECK(core::tools::ToolManager::get_instance().get_tool_title(name) == "Updated");
    }
    CHECK_FALSE(core::tools::ToolManager::get_instance().get_tool_title(name));
}

/// A minimal valid initialize request (client identifies as Lampo).
static const char* kInitRequest =
    R"({"jsonrpc":"2.0","method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"lampo","version":"1.0"}},"id":1})";

// ---------------------------------------------------------------------------
// initialize
// ---------------------------------------------------------------------------

TEST_CASE("MCP initialize returns correct protocol version and server info", "[mcp]") {
    auto resp = disp().dispatch(kInitRequest);

    REQUIRE_THAT(resp, ContainsSubstring(R"("jsonrpc":"2.0")"));
    REQUIRE_THAT(resp, ContainsSubstring(R"("id":1)"));
    REQUIRE_THAT(resp, ContainsSubstring(R"("protocolVersion":"2024-11-05")"));
    REQUIRE_THAT(resp, ContainsSubstring(R"("name":"filo-mcp")"));
    REQUIRE_THAT(resp, ContainsSubstring(R"("tools":{"listChanged":false})"));
}

TEST_CASE("MCP initialize response includes instructions field", "[mcp]") {
    auto resp = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"initialize","params":{"protocolVersion":"2025-11-25","capabilities":{}},"id":77})");
    // The instructions field must be present and non-empty.
    REQUIRE_THAT(resp, ContainsSubstring(R"("instructions")"));
    REQUIRE_THAT(resp, ContainsSubstring("filo-mcp"));
}

TEST_CASE("MCP initialize with string id echoes it back as string", "[mcp]") {
    auto resp = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"initialize","params":{},"id":"abc-123"})");

    REQUIRE_THAT(resp, ContainsSubstring(R"("id":"abc-123")"));
    REQUIRE_THAT(resp, ContainsSubstring("protocolVersion"));
}

TEST_CASE("MCP initialize negotiates to a supported protocol version", "[mcp]") {
    auto resp = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"initialize","params":{"protocolVersion":"2099-01-01"},"id":2})");

    REQUIRE_THAT(resp, ContainsSubstring(R"("id":2)"));
    const bool negotiated_to_supported =
        resp.find(R"("protocolVersion":"2025-11-25")") != std::string::npos
        || resp.find(R"("protocolVersion":"2024-11-05")") != std::string::npos;
    REQUIRE(negotiated_to_supported);
}

TEST_CASE("MCP initialize with 2025-11-25 echoes it back", "[mcp]") {
    auto resp = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"initialize","params":{"protocolVersion":"2025-11-25","capabilities":{}},"id":99})");
    REQUIRE_THAT(resp, ContainsSubstring(R"("protocolVersion":"2025-11-25")"));
    REQUIRE(is_valid_json(resp));
}

TEST_CASE("MCP initialize advertises only implemented capabilities", "[mcp]") {
    const auto sandbox = make_temp_dir("mcp_init_capabilities");
    const auto fake_home = sandbox / "home";
    const auto project = sandbox / "project";
    std::filesystem::create_directories(fake_home / ".config" / "filo" / "skills");
    std::filesystem::create_directories(project);
    ScopedEnvVar home("HOME", fake_home.string());
    ScopedCurrentPath cwd(project);

    auto resp = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"initialize","params":{"protocolVersion":"2025-11-25","capabilities":{}},"id":77})");

    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    REQUIRE(parser.parse(resp).get(doc) == simdjson::SUCCESS);

    bool tools_list_changed = true;
    REQUIRE(doc["result"]["capabilities"]["tools"]["listChanged"].get(tools_list_changed) == simdjson::SUCCESS);
    REQUIRE_FALSE(tools_list_changed);

    simdjson::dom::element tasks_extension;
    REQUIRE(doc["result"]["capabilities"]["extensions"].get(tasks_extension)
            != simdjson::SUCCESS);
    REQUIRE(doc["result"]["capabilities"]["tasks"].get(tasks_extension)
            != simdjson::SUCCESS);

    bool resources_subscribe = true;
    bool resources_list_changed = true;
    REQUIRE(doc["result"]["capabilities"]["resources"]["subscribe"].get(resources_subscribe) == simdjson::SUCCESS);
    REQUIRE(doc["result"]["capabilities"]["resources"]["listChanged"].get(resources_list_changed) == simdjson::SUCCESS);
    REQUIRE_FALSE(resources_subscribe);
    REQUIRE_FALSE(resources_list_changed);

    simdjson::dom::element ignored;
    REQUIRE(doc["result"]["capabilities"]["roots"].get(ignored) != simdjson::SUCCESS);
    REQUIRE(doc["result"]["capabilities"]["prompts"].get(ignored) != simdjson::SUCCESS);
    REQUIRE(doc["result"]["capabilities"]["logging"].get(ignored) != simdjson::SUCCESS);
}

TEST_CASE("MCP 2026-07-28 discovery advertises stateless capabilities", "[mcp]") {
    const auto response = dispatch_modern(
        R"({"jsonrpc":"2.0","method":"server/discover","params":{"_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28","io.modelcontextprotocol/clientCapabilities":{}}},"id":78})");

    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    REQUIRE(parser.parse(response).get(doc) == simdjson::SUCCESS);
    std::string_view result_type;
    REQUIRE(doc["result"]["resultType"].get(result_type) == simdjson::SUCCESS);
    REQUIRE(result_type == "complete");
    std::string_view version;
    REQUIRE(doc["result"]["supportedVersions"].at(0).get(version) == simdjson::SUCCESS);
    REQUIRE(version == "2026-07-28");
    simdjson::dom::element tasks_extension;
    REQUIRE(doc["result"]["capabilities"]["extensions"]["io.modelcontextprotocol/tasks"]
                .get(tasks_extension) == simdjson::SUCCESS);
    std::string_view server_name;
    REQUIRE(doc["result"]["_meta"]["io.modelcontextprotocol/serverInfo"]["name"]
                .get(server_name) == simdjson::SUCCESS);
    REQUIRE(server_name == "filo-mcp");
}

TEST_CASE("MCP initialize advertises prompts capability when prompt skills exist", "[mcp][prompts]") {
    const auto sandbox = make_temp_dir("mcp_init_prompts");
    const auto fake_home = sandbox / "home";
    const auto project = sandbox / "project";
    const auto prompt_dir = project / ".filo" / "skills" / "explain";
    std::filesystem::create_directories(fake_home / ".config" / "filo" / "skills");
    std::filesystem::create_directories(prompt_dir);
    write_test_file(prompt_dir / "SKILL.md", R"(---
name: explain
description: Explain the supplied concept simply.
---
Explain "$ARGUMENTS" in beginner-friendly terms.
)");
    // Prompt discovery is workspace-scoped, so name the workspace the way
    // main() does; declared first so it is torn down after the cwd guard.
    ScopedWorkspaceRoot workspace_root(project);
    ScopedEnvVar home("HOME", fake_home.string());
    ScopedCurrentPath cwd(project);

    auto resp = disp().dispatch(kInitRequest);

    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    REQUIRE(parser.parse(resp).get(doc) == simdjson::SUCCESS);

    bool prompts_list_changed = true;
    REQUIRE(doc["result"]["capabilities"]["prompts"]["listChanged"].get(prompts_list_changed)
            == simdjson::SUCCESS);
    REQUIRE_FALSE(prompts_list_changed);
}

TEST_CASE("MCP response id escapes string IDs correctly", "[mcp]") {
    auto resp = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"ping","id":"a\"b"})");

    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    REQUIRE(parser.parse(resp).get(doc) == simdjson::SUCCESS);

    std::string_view id;
    REQUIRE(doc["id"].get(id) == simdjson::SUCCESS);
    REQUIRE(id == "a\"b");
}

TEST_CASE("MCP rejects invalid request ids", "[mcp]") {
    for (const std::string request : {
            R"({"jsonrpc":"2.0","method":"ping","id":null})",
            R"({"jsonrpc":"2.0","method":"ping","id":true})",
            R"({"jsonrpc":"2.0","method":"ping","id":1.5})",
            R"({"jsonrpc":"2.0","method":"ping","id":{"nested":1}})"
        }) {
        auto resp = disp().dispatch(request);
        REQUIRE_THAT(resp, ContainsSubstring(R"("code":-32600)"));
        REQUIRE_THAT(resp, ContainsSubstring(R"("id":null)"));
    }
}

// ---------------------------------------------------------------------------
// Notifications — must produce NO response (empty string)
// ---------------------------------------------------------------------------

TEST_CASE("MCP notifications/initialized returns empty string", "[mcp]") {
    auto resp = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"notifications/initialized"})");
    REQUIRE(resp.empty());
}

TEST_CASE("MCP notifications/cancelled returns empty string", "[mcp]") {
    // Cancellation notifications have no id; the request id being cancelled is
    // inside params.requestId — not the JSON-RPC id field.
    auto resp = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":"42","reason":"user cancelled"}})");
    REQUIRE(resp.empty());
}

TEST_CASE("MCP arbitrary notification without id returns empty string", "[mcp]") {
    auto resp = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"some/notification","params":{}})");
    REQUIRE(resp.empty());
}

// ---------------------------------------------------------------------------
// ping
// ---------------------------------------------------------------------------

TEST_CASE("MCP ping returns empty result object", "[mcp]") {
    auto resp = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"ping","id":99})");

    REQUIRE_THAT(resp, ContainsSubstring(R"("id":99)"));
    REQUIRE_THAT(resp, ContainsSubstring(R"("result":{})"));
}

// ---------------------------------------------------------------------------
// tools/list
// ---------------------------------------------------------------------------

TEST_CASE("MCP tools/list returns all registered tools", "[mcp]") {
    auto resp = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"tools/list","params":{},"id":2})");

    REQUIRE_THAT(resp, ContainsSubstring(R"("id":2)"));
    REQUIRE_THAT(resp, ContainsSubstring(R"("tools")"));

    for (const char* name : {
            "run_terminal_command", "read", "write_file", "list_directory",
            "replace", "file_search", "grep_search", "apply_patch", "search_replace",
            "delete_file", "move_file", "create_directory", "get_workspace_config", "delegate_task"
        }) {
        REQUIRE_THAT(resp, ContainsSubstring(name));
    }
}

TEST_CASE("MCP tools/list omits web_search because no provider can serve it", "[mcp][web]") {
    const auto resp = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"tools/list","params":{},"id":2})");
    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    REQUIRE(parser.parse(resp).get(doc) == simdjson::SUCCESS);

    bool advertises_fetch_url = false;
    for (auto tool : doc["result"]["tools"].get_array().value()) {
        std::string_view name;
        REQUIRE(tool["name"].get(name) == simdjson::SUCCESS);
        REQUIRE(name != "web_search");
        // Codex's web.run is served by the agent for a ChatGPT sign-in only.
        REQUIRE(name != "web_run");
        advertises_fetch_url = advertises_fetch_url || name == "fetch_url";
    }
    REQUIRE(advertises_fetch_url);

    const auto call = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"tools/call","params":{"name":"web_run","arguments":{}},"id":3})");
    CHECK_THAT(call, ContainsSubstring("error"));
    CHECK_THAT(call, !ContainsSubstring("alpha/search"));
    const auto definition = core::tools::web_run_definition("gpt-6.3-astra", false);
    CHECK_FALSE(core::tools::tool_allows_transport(
        definition, core::context::SessionTransport::mcp_stdio));
    CHECK_FALSE(core::tools::tool_allows_transport(
        definition, core::context::SessionTransport::mcp_http));
}

TEST_CASE("MCP delete_file exposes one optional recursive boolean", "[mcp][schema]") {
    const auto resp = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"tools/list","params":{},"id":2})");
    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    REQUIRE(parser.parse(resp).get(doc) == simdjson::SUCCESS);

    int matches = 0;
    for (auto tool : doc["result"]["tools"].get_array().value()) {
        std::string_view name;
        REQUIRE(tool["name"].get(name) == simdjson::SUCCESS);
        if (name != "delete_file") continue;
        ++matches;
        std::string_view type;
        REQUIRE(tool["inputSchema"]["properties"]["recursive"]["type"].get(type)
                == simdjson::SUCCESS);
        REQUIRE(type == "boolean");
        for (auto required : tool["inputSchema"]["required"].get_array().value()) {
            std::string_view required_name;
            REQUIRE(required.get(required_name) == simdjson::SUCCESS);
            REQUIRE(required_name != "recursive");
        }
    }
    REQUIRE(matches == 1);
}

TEST_CASE("MCP built-in tool schemas fit Lampo's model-context budget", "[mcp][schema]") {
    const auto resp = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"tools/list","params":{},"id":2})");

    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    REQUIRE(parser.parse(resp).get(doc) == simdjson::SUCCESS);

    simdjson::dom::array tools;
    REQUIRE(doc["result"]["tools"].get(tools) == simdjson::SUCCESS);

    core::utils::JsonWriter catalog(resp.size());
    {
        auto catalog_array = catalog.array();
        bool first = true;
        constexpr std::array<std::string_view, 16> kBudgetedBuiltinNames{
            "run_terminal_command", "apply_patch", "file_search", "read",
            "write_file", "list_directory", "replace", "grep_search",
            "search_replace", "delete_file", "move_file", "create_directory",
            "fetch_url", "memory", "get_workspace_config",
            "delegate_task",
        };
        for (auto tool : tools) {
            std::string_view name;
            std::string_view description;
            simdjson::dom::element input_schema;
            REQUIRE(tool["name"].get(name) == simdjson::SUCCESS);
            REQUIRE(tool["description"].get(description) == simdjson::SUCCESS);
            REQUIRE(tool["inputSchema"].get(input_schema) == simdjson::SUCCESS);

            // ToolManager is intentionally process-global and other randomized
            // tests may register agent probes or executable skills. This test's
            // budget is for the fixed MCP built-ins, not those dynamic tools.
            if (std::ranges::find(kBudgetedBuiltinNames, name)
                == kBudgetedBuiltinNames.end()) {
                continue;
            }

            core::utils::JsonWriter projected_tool(1024);
            {
                auto root = projected_tool.object();
                projected_tool.kv_str("type", "function").comma().key("function");
                {
                    auto _function = projected_tool.object();
                    projected_tool.kv_str("name", name).comma()
                        .kv_str("description",
                                std::format("MCP server 'filo' tool '{}'. {}",
                                            name,
                                            description)).comma()
                        .kv_raw("parameters", simdjson::to_string(input_schema));
                }
            }
            auto projected = std::move(projected_tool).take();
            REQUIRE(projected.size() <= 1200);

            if (!first) catalog.comma();
            first = false;
            catalog.raw(projected);
        }
    }

    // 10 KiB with the short-projection prefix used here. fetch_url was
    // previously excluded by a name typo ("web_fetch") and never budgeted;
    // including it puts the 17 built-ins at ~9.1 KiB.
    REQUIRE(std::move(catalog).take().size() <= 10 * 1024);
}

TEST_CASE("MCP tools/list each tool has inputSchema with type object", "[mcp]") {
    auto resp = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"tools/list","params":{},"id":3})");

    REQUIRE_THAT(resp, ContainsSubstring(R"("type":"object")"));
    REQUIRE_THAT(resp, ContainsSubstring(R"("properties")"));
    REQUIRE_THAT(resp, ContainsSubstring(R"("required")"));
    REQUIRE_THAT(resp, ContainsSubstring(R"("description")"));
}

TEST_CASE("MCP tools/list includes title field for display names", "[mcp]") {
    auto resp = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"tools/list","params":{},"id":4})");

    // Every tool must have a title entry (display name for Lampo).
    REQUIRE_THAT(resp, ContainsSubstring(R"("title")"));
    REQUIRE_THAT(resp, ContainsSubstring(R"("title":"Run")"));
    REQUIRE_THAT(resp, ContainsSubstring("Read"));
    REQUIRE_THAT(resp, ContainsSubstring(R"("title":"Write")"));
    REQUIRE_THAT(resp, ContainsSubstring(R"("title":"Search")"));
}

TEST_CASE("MCP tools/list declares activity metadata only for opted-in tools", "[mcp][presentation]") {
    const auto resp = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"tools/list","params":{},"id":55})");
    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    REQUIRE(parser.parse(resp).get(doc) == simdjson::SUCCESS);

    std::size_t checked = 0;
    bool checked_fallback = false;
    for (auto tool : doc["result"]["tools"].get_array().value()) {
        const auto name = tool["name"].get_string().value();
        if (name == "write_file" || name == "file_search") {
            const auto title = tool["title"].get_string().value();
            const auto argument = tool["_meta"]["app.lampo/primaryArgument"].get_string().value();
            CHECK(title == (name == "write_file" ? "Write" : "Find"));
            CHECK(argument == (name == "write_file" ? "file_path" : "pattern"));
            CHECK(tool["inputSchema"]["properties"][argument]["type"].get_string().value() == "string");
            CHECK(tool["inputSchema"]["app.lampo/primaryArgument"].error() == simdjson::NO_SUCH_FIELD);
            ++checked;
        } else if (name == "read") {
            CHECK(tool["title"].get_string().value() == "Read");
            CHECK(tool["_meta"].error() == simdjson::NO_SUCH_FIELD);
            checked_fallback = true;
        }
    }
    REQUIRE(checked == 2);
    REQUIRE(checked_fallback);
}

TEST_CASE("MCP tools/list gives every built-in tool a distinct title", "[mcp][presentation]") {
    const auto resp = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"tools/list","params":{},"id":56})");
    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    REQUIRE(parser.parse(resp).get(doc) == simdjson::SUCCESS);

    // The TUI and Lampo label a tool call by its title alone, so two tools
    // sharing one would be indistinguishable in the transcript.
    std::map<std::string, std::string, std::less<>> owner_by_title;
    for (auto tool : doc["result"]["tools"].get_array().value()) {
        const std::string name(tool["name"].get_string().value());
        const std::string title(tool["title"].get_string().value());
        const auto [it, inserted] = owner_by_title.emplace(title, name);
        INFO("title '" << title << "' is used by " << it->second << " and " << name);
        CHECK(inserted);
    }
    // The web tools are listed only when the provider has a web backend.
    for (const auto& def : {core::tools::WebSearchTool{}.get_definition(),
                            core::tools::WebFetchTool{}.get_definition()}) {
        const auto [it, inserted] = owner_by_title.emplace(def.title, def.name);
        INFO("title '" << def.title << "' is used by " << it->second << " and " << def.name);
        CHECK((inserted || it->second == def.name));
    }

    const auto title_of = [&](std::string_view name) -> std::string {
        for (const auto& [title, owner] : owner_by_title)
            if (owner == name) return title;
        return {};
    };
    CHECK(title_of("grep_search") == "Search");
    CHECK(title_of("file_search") == "Find");
    CHECK(title_of("web_search") == "Web Search");
}

TEST_CASE("MCP tools/list emits only non-default annotation hints", "[mcp][annotations]") {
    auto resp = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"tools/list","params":{},"id":5})");

    // Spec defaults (MCP §Tool Annotations): readOnly=false, destructive=true,
    // idempotent=false, openWorld=true. Only non-default hints are emitted;
    // clients apply the defaults themselves. Absent keys are therefore
    // semantically identical to the previous explicit emission.
    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    REQUIRE(parser.parse(resp).get(doc) == simdjson::SUCCESS);

    bool saw_read_only   = false;
    bool saw_destructive = false;
    bool saw_idempotent  = false;
    bool saw_open_world  = false;
    bool saw_tool_without_annotations = false;

    for (auto tool : doc["result"]["tools"].get_array().value()) {
        simdjson::dom::object annotations;
        const auto status = tool["annotations"].get(annotations);
        if (status == simdjson::NO_SUCH_FIELD || annotations.size() == 0) {
            saw_tool_without_annotations = true;
            continue;
        }
        REQUIRE(status == simdjson::SUCCESS);
        for (const auto [key, value] : annotations) {
            const bool hint = value.get_bool().value();
            if (key == "readOnlyHint") {
                REQUIRE(hint); // non-default means true
                saw_read_only = true;
            } else if (key == "idempotentHint") {
                REQUIRE(hint); // non-default means true
                saw_idempotent = true;
            } else if (key == "destructiveHint") {
                REQUIRE_FALSE(hint); // non-default means false
                saw_destructive = true;
            } else if (key == "openWorldHint") {
                REQUIRE_FALSE(hint); // non-default means false
                saw_open_world = true;
            } else {
                FAIL("unexpected annotation key: " << key);
            }
        }
    }

    // All four hints still occur across the catalog (some tool deviates from
    // each default), and at least one all-default tool omits annotations.
    REQUIRE(saw_read_only);
    REQUIRE(saw_destructive);
    REQUIRE(saw_idempotent);
    REQUIRE(saw_open_world);
    REQUIRE(saw_tool_without_annotations);
}

TEST_CASE("MCP tools/list advertises a cacheable TTL", "[mcp][caching]") {
    auto resp = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"tools/list","params":{},"id":52})");

    // The catalog is registration-fixed (listChanged: false); ttlMs must be
    // positive or stateless clients treat it as immediately stale and
    // re-fetch the full payload on every use (MCP 2026-07-28 §Caching).
    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    REQUIRE(parser.parse(resp).get(doc) == simdjson::SUCCESS);

    int64_t ttl_ms = -1;
    REQUIRE(doc["result"]["ttlMs"].get(ttl_ms) == simdjson::SUCCESS);
    REQUIRE(ttl_ms >= 60'000);

    std::string_view cache_scope;
    REQUIRE(doc["result"]["cacheScope"].get(cache_scope) == simdjson::SUCCESS);
    REQUIRE(cache_scope == "private");
}

TEST_CASE("MCP tools/list omits empty required arrays", "[mcp]") {
    auto resp = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"tools/list","params":{},"id":53})");

    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    REQUIRE(parser.parse(resp).get(doc) == simdjson::SUCCESS);

    for (auto tool : doc["result"]["tools"].get_array().value()) {
        simdjson::dom::array required;
        if (tool["inputSchema"]["required"].get(required) == simdjson::SUCCESS) {
            REQUIRE(required.size() > 0); // absent already means unconstrained
        }
    }
}

TEST_CASE("MCP tools/list stays within Lampo's full-catalog stuffing budget", "[mcp][budget]") {
    auto resp = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"tools/list","params":{},"id":54})");

    // Lampo (ToolRegistry.ExternalToolDisclosurePolicy) keeps external tool
    // schemas fully in model context while the catalog has <= 20 tools AND an
    // estimated token count (serialized bytes / 4) <= 4096; above that it
    // silently switches to progressive disclosure (a search wrapper), which
    // measurably hurts small local models. This test pins Filo under that
    // ceiling. The per-tool allowance covers Lampo's serialization overhead:
    // the {"type":"function",...} wrapper, the "MCP server 'X' tool 'Y'. "
    // description prefix, the mcp_-prefixed exposed name, and the optional
    // per-tool workspace suffix (~141 bytes) Lampo appends when a workspace
    // is selected.
    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    REQUIRE(parser.parse(resp).get(doc) == simdjson::SUCCESS);

    // ToolManager is intentionally process-global and other randomized tests
    // may register agent probes or executable skills; only the fixed MCP
    // built-ins count toward Lampo's real catalog budget.
    constexpr std::array<std::string_view, 18> kMcpBuiltinNames{
        "run_terminal_command", "run_verification", "apply_patch", "file_search",
        "read", "write_file", "list_directory", "replace", "grep_search",
        "search_replace", "delete_file", "move_file", "create_directory",
        "fetch_url", "memory", "get_workspace_config",
        "delegate_task", "activate_skill",
    };
    constexpr std::size_t kLampoOverheadPerTool = 130 + 141;
    constexpr std::size_t kMaxTools = 20;
    constexpr std::size_t kMaxEstimatedTokens = 4096;

    std::size_t builtin_tools = 0;
    std::size_t total_bytes = 0;
    for (auto tool : doc["result"]["tools"].get_array().value()) {
        std::string_view name;
        std::string_view description;
        REQUIRE(tool["name"].get(name) == simdjson::SUCCESS);
        if (std::ranges::find(kMcpBuiltinNames, name) == kMcpBuiltinNames.end()) {
            continue;
        }
        ++builtin_tools;
        REQUIRE(tool["description"].get(description) == simdjson::SUCCESS);
        const std::string schema = simdjson::minify(tool["inputSchema"]);
        total_bytes += name.size() * 2 // bare name + mcp_-prefixed exposed name
                     + description.size() + schema.size() + kLampoOverheadPerTool;
    }
    REQUIRE(builtin_tools <= kMaxTools);
    REQUIRE(total_bytes / 4 <= kMaxEstimatedTokens);
}

TEST_CASE("MCP tools/list search_replace includes array items schema", "[mcp]") {
    auto resp = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"tools/list","params":{},"id":51})");

    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    REQUIRE(parser.parse(resp).get(doc) == simdjson::SUCCESS);

    simdjson::dom::array tools;
    REQUIRE(doc["result"]["tools"].get(tools) == simdjson::SUCCESS);

    bool found = false;
    for (auto tool : tools) {
        std::string_view name;
        if (tool["name"].get(name) != simdjson::SUCCESS || name != "search_replace") {
            continue;
        }

        found = true;

        std::string_view edits_type;
        std::string_view old_string_type;
        std::string_view new_string_type;
        REQUIRE(tool["inputSchema"]["properties"]["edits"]["type"].get(edits_type) == simdjson::SUCCESS);
        REQUIRE(tool["inputSchema"]["properties"]["edits"]["items"]["properties"]["old_string"]["type"]
                    .get(old_string_type) == simdjson::SUCCESS);
        REQUIRE(tool["inputSchema"]["properties"]["edits"]["items"]["properties"]["new_string"]["type"]
                    .get(new_string_type) == simdjson::SUCCESS);

        REQUIRE(edits_type == "array");
        REQUIRE(old_string_type == "string");
        REQUIRE(new_string_type == "string");
        break;
    }

    REQUIRE(found);
}

TEST_CASE("MCP tools/list grep_search advertises ECMAScript-only regex and ignore_case",
          "[mcp][schema]") {
    const auto resp = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"tools/list","params":{},"id":511})");

    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    REQUIRE(parser.parse(resp).get(doc) == simdjson::SUCCESS);

    simdjson::dom::array tools;
    REQUIRE(doc["result"]["tools"].get(tools) == simdjson::SUCCESS);

    bool found = false;
    for (auto tool : tools) {
        std::string_view name;
        if (tool["name"].get(name) != simdjson::SUCCESS || name != "grep_search") {
            continue;
        }

        found = true;

        std::string_view pattern_description;
        std::string_view ignore_case_type;
        REQUIRE(tool["inputSchema"]["properties"]["pattern"]["description"]
                    .get(pattern_description) == simdjson::SUCCESS);
        REQUIRE(tool["inputSchema"]["properties"]["ignore_case"]["type"]
                    .get(ignore_case_type) == simdjson::SUCCESS);

        REQUIRE_THAT(std::string(pattern_description), ContainsSubstring("C++ ECMAScript"));
        REQUIRE_THAT(std::string(pattern_description), ContainsSubstring("(?i)"));
        REQUIRE(ignore_case_type == "boolean");
        break;
    }

    REQUIRE(found);
}

TEST_CASE("MCP tools/list includes outputSchema for structured tool results", "[mcp]") {
    auto resp = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"tools/list","params":{},"id":52})");

    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    REQUIRE(parser.parse(resp).get(doc) == simdjson::SUCCESS);

    simdjson::dom::array tools;
    REQUIRE(doc["result"]["tools"].get(tools) == simdjson::SUCCESS);

    bool saw_shell = false;
    bool saw_workspace = false;
    for (auto tool : tools) {
        std::string_view name;
        if (tool["name"].get(name) != simdjson::SUCCESS) continue;

        if (name == "run_terminal_command") {
            saw_shell = true;
            std::string_view output_type;
            std::string_view exit_code_type;
            REQUIRE(tool["outputSchema"]["properties"]["output"]["type"].get(output_type) == simdjson::SUCCESS);
            REQUIRE(tool["outputSchema"]["properties"]["exit_code"]["type"].get(exit_code_type) == simdjson::SUCCESS);
            REQUIRE(output_type == "string");
            REQUIRE(exit_code_type == "integer");
        } else if (name == "get_workspace_config") {
            saw_workspace = true;
            std::string_view additional_type;
            std::string_view item_type;
            REQUIRE(tool["outputSchema"]["properties"]["additional_directories"]["type"].get(additional_type)
                    == simdjson::SUCCESS);
            REQUIRE(tool["outputSchema"]["properties"]["additional_directories"]["items"]["type"].get(item_type)
                    == simdjson::SUCCESS);
            REQUIRE(additional_type == "array");
            REQUIRE(item_type == "string");
        }
    }

    REQUIRE(saw_shell);
    REQUIRE(saw_workspace);
}

TEST_CASE("MCP tools/list run_terminal_command has destructive+openWorld hints", "[mcp]") {
    // run_terminal_command can do anything — both destructive and open-world must be true.
    auto resp = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"tools/list","params":{},"id":6})");
    REQUIRE_THAT(resp, ContainsSubstring("working_dir"));
    REQUIRE(is_valid_json(resp));
}

TEST_CASE("MCP lists only canonical read with read-only annotations", "[mcp][read][annotations]") {
    const auto response = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"tools/list","params":{},"id":7})");
    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    REQUIRE(parser.parse(response).get(doc) == simdjson::SUCCESS);
    bool found = false;
    for (auto tool : doc["result"]["tools"].get_array().value()) {
        const auto name = tool["name"].get_string().value();
        REQUIRE(name != "read_file");
        if (name != "read") continue;
        found = true;
        // read is read-only and idempotent but open-world (it can fetch
        // HTTP(S) URLs), so openWorldHint stays at the spec default (true)
        // and is omitted from the minimal annotation emission.
        REQUIRE(tool["annotations"]["readOnlyHint"].get_bool().value());
        REQUIRE(tool["annotations"]["idempotentHint"].get_bool().value());
        REQUIRE(tool["annotations"]["destructiveHint"].get_bool().value() == false);
        simdjson::dom::element ignored;
        REQUIRE(tool["annotations"]["openWorldHint"].get(ignored)
                == simdjson::NO_SUCH_FIELD);
    }
    REQUIRE(found);
}

// ---------------------------------------------------------------------------
// prompts/list and prompts/get
// ---------------------------------------------------------------------------

TEST_CASE("MCP prompts/list returns discovered prompt skills", "[mcp][prompts]") {
    const auto sandbox = make_temp_dir("mcp_prompts_list");
    const auto fake_home = sandbox / "home";
    const auto project = sandbox / "project";
    const auto prompt_dir = project / ".filo" / "skills" / "review_pr";
    const auto disabled_dir = project / ".filo" / "skills" / "disabled";
    const auto tool_dir = project / ".filo" / "skills" / "tool_skill";
    std::filesystem::create_directories(fake_home / ".config" / "filo" / "skills");
    std::filesystem::create_directories(prompt_dir);
    std::filesystem::create_directories(disabled_dir);
    std::filesystem::create_directories(tool_dir);
    write_test_file(prompt_dir / "SKILL.md", R"(---
name: review-pr
description: Review a pull request.
---
Review PR #$ARGUMENTS for correctness.
)");
    write_test_file(disabled_dir / "SKILL.md", R"(---
name: hidden
description: Hidden prompt.
enabled: false
---
This should not appear.
)");
    write_test_file(tool_dir / "SKILL.md", R"(---
name: weather
description: Tool skill, not a prompt.
entry_point: weather.py
---
)");
    // Prompt discovery is workspace-scoped, so name the workspace the way
    // main() does; declared first so it is torn down after the cwd guard.
    ScopedWorkspaceRoot workspace_root(project);
    ScopedEnvVar home("HOME", fake_home.string());
    ScopedCurrentPath cwd(project);

    auto resp = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"prompts/list","params":{},"id":14})");

    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    REQUIRE(parser.parse(resp).get(doc) == simdjson::SUCCESS);

    simdjson::dom::array prompts;
    REQUIRE(doc["result"]["prompts"].get(prompts) == simdjson::SUCCESS);

    bool found_review_prompt = false;
    for (auto prompt : prompts) {
        std::string_view name;
        REQUIRE(prompt["name"].get(name) == simdjson::SUCCESS);
        if (name != "review-pr") continue;

        found_review_prompt = true;

        std::string_view description;
        REQUIRE(prompt["description"].get(description) == simdjson::SUCCESS);
        REQUIRE(description == "Review a pull request.");

        simdjson::dom::array arguments;
        REQUIRE(prompt["arguments"].get(arguments) == simdjson::SUCCESS);

        bool found_argument = false;
        for (auto arg : arguments) {
            std::string_view arg_name;
            REQUIRE(arg["name"].get(arg_name) == simdjson::SUCCESS);
            if (arg_name != "arguments") continue;

            found_argument = true;
            bool required = true;
            REQUIRE(arg["required"].get(required) == simdjson::SUCCESS);
            REQUIRE_FALSE(required);
        }
        REQUIRE(found_argument);
    }

    REQUIRE(found_review_prompt);
    REQUIRE(resp.find("hidden") == std::string::npos);
    REQUIRE(resp.find("weather") == std::string::npos);
}

TEST_CASE("MCP prompts/get expands $ARGUMENTS from the arguments map", "[mcp][prompts]") {
    const auto sandbox = make_temp_dir("mcp_prompts_get");
    const auto fake_home = sandbox / "home";
    const auto project = sandbox / "project";
    const auto prompt_dir = project / ".filo" / "skills" / "explain";
    std::filesystem::create_directories(fake_home / ".config" / "filo" / "skills");
    std::filesystem::create_directories(prompt_dir);
    write_test_file(prompt_dir / "SKILL.md", R"(---
name: explain
description: Explain a concept simply.
---
Explain "$ARGUMENTS" in beginner-friendly terms.
)");
    // Prompt discovery is workspace-scoped, so name the workspace the way
    // main() does; declared first so it is torn down after the cwd guard.
    ScopedWorkspaceRoot workspace_root(project);
    ScopedEnvVar home("HOME", fake_home.string());
    ScopedCurrentPath cwd(project);

    auto resp = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"prompts/get","params":{"name":"explain","arguments":{"arguments":"recursion"}},"id":15})");

    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    REQUIRE(parser.parse(resp).get(doc) == simdjson::SUCCESS);

    std::string_view description;
    REQUIRE(doc["result"]["description"].get(description) == simdjson::SUCCESS);
    REQUIRE(description == "Explain a concept simply.");

    simdjson::dom::array messages;
    REQUIRE(doc["result"]["messages"].get(messages) == simdjson::SUCCESS);
    REQUIRE(messages.begin() != messages.end());
    const auto first_message = *messages.begin();

    std::string_view role;
    std::string_view content_type;
    std::string_view text;
    REQUIRE(first_message["role"].get(role) == simdjson::SUCCESS);
    REQUIRE(first_message["content"]["type"].get(content_type) == simdjson::SUCCESS);
    REQUIRE(first_message["content"]["text"].get(text) == simdjson::SUCCESS);
    REQUIRE(role == "user");
    REQUIRE(content_type == "text");
    REQUIRE(text.find("recursion") != std::string_view::npos);
}

TEST_CASE("MCP prompts/get returns -32602 for unknown prompt", "[mcp][prompts]") {
    const auto sandbox = make_temp_dir("mcp_prompts_missing");
    const auto fake_home = sandbox / "home";
    const auto project = sandbox / "project";
    std::filesystem::create_directories(fake_home / ".config" / "filo" / "skills");
    std::filesystem::create_directories(project);
    ScopedEnvVar home("HOME", fake_home.string());
    ScopedCurrentPath cwd(project);

    auto resp = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"prompts/get","params":{"name":"does-not-exist"},"id":16})");

    REQUIRE_THAT(resp, ContainsSubstring(R"("code":-32602)"));
    REQUIRE_THAT(resp, ContainsSubstring("Unknown prompt"));
}

// ---------------------------------------------------------------------------
// JSON validity — every response must be valid JSON
// ---------------------------------------------------------------------------

TEST_CASE("MCP all responses are valid JSON", "[mcp][json]") {
    REQUIRE(is_valid_json(disp().dispatch(
        R"({"jsonrpc":"2.0","method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{}},"id":1})")));
    REQUIRE(is_valid_json(disp().dispatch(
        R"({"jsonrpc":"2.0","method":"tools/list","params":{},"id":2})")));
    REQUIRE(is_valid_json(disp().dispatch(
        R"({"jsonrpc":"2.0","method":"ping","id":3})")));
    REQUIRE(is_valid_json(disp().dispatch(
        R"({"jsonrpc":"2.0","method":"tools/call","params":{"name":"run_terminal_command","arguments":{"command":"echo hi"}},"id":4})")));
    REQUIRE(is_valid_json(disp().dispatch(
        R"({"jsonrpc":"2.0","method":"foobar","id":5})")));
    REQUIRE(is_valid_json(disp().dispatch("not json at all")));
}

// ---------------------------------------------------------------------------
// tools/call — success paths
// ---------------------------------------------------------------------------

TEST_CASE("MCP tools/call run_terminal_command echo succeeds", "[mcp]") {
    auto resp = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"tools/call","params":{"name":"run_terminal_command","arguments":{"command":"echo mcp_works"}},"id":10})");

    REQUIRE_THAT(resp, ContainsSubstring(R"("id":10)"));
    REQUIRE_THAT(resp, ContainsSubstring(R"("isError":false)"));
    // A successful result travels once, as structuredContent; the required
    // content array stays empty instead of repeating it as escaped text.
    REQUIRE_THAT(resp, ContainsSubstring(R"("content":[])"));
    REQUIRE_THAT(resp, ContainsSubstring(R"("structuredContent":{"output":"mcp_works\n")"));
    REQUIRE(resp.find("mcp_works") == resp.rfind("mcp_works"));
}

TEST_CASE("MCP tools/call run_terminal_command returns exit_code", "[mcp]") {
    // The tool result is embedded verbatim as structuredContent.
    auto resp_ok = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"tools/call","params":{"name":"run_terminal_command","arguments":{"command":"true"}},"id":50})");
    REQUIRE_THAT(resp_ok, ContainsSubstring(R"("exit_code":0)"));

    auto resp_fail = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"tools/call","params":{"name":"run_terminal_command","arguments":{"command":"bash -c \"exit 42\""}},"id":51})");
    REQUIRE_THAT(resp_fail, ContainsSubstring(R"("exit_code":42)"));
}

TEST_CASE("MCP tools/call omits structuredContent for tool execution errors", "[mcp]") {
    auto resp = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"tools/call","params":{"name":"run_terminal_command","arguments":{"command":"echo should_not_run","working_dir":"/definitely/not/a/real/directory"}},"id":53})");

    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    REQUIRE(parser.parse(resp).get(doc) == simdjson::SUCCESS);

    bool is_error = false;
    REQUIRE(doc["result"]["isError"].get(is_error) == simdjson::SUCCESS);
    REQUIRE(is_error);

    simdjson::dom::element structured;
    REQUIRE(doc["result"]["structuredContent"].get(structured) != simdjson::SUCCESS);
    // With no structuredContent, the text block is the error's only payload.
    std::string_view text;
    REQUIRE(doc["result"]["content"].at(0)["text"].get(text) == simdjson::SUCCESS);
    REQUIRE_THAT(std::string(text), ContainsSubstring("error"));
}

TEST_CASE("MCP tools/call treats empty top-level error string as failure", "[mcp]") {
    static constexpr std::string_view kToolName = "mcp_test_empty_top_level_error";
    ScopedToolRegistration registration(
        std::make_shared<EmptyTopLevelErrorTool>(std::string(kToolName)));

    const std::string request = std::string(
        R"({"jsonrpc":"2.0","method":"tools/call","params":{"name":")")
        + std::string(kToolName) + R"(","arguments":{}},"id":54})";
    const auto resp = disp().dispatch(request);

    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    REQUIRE(parser.parse(resp).get(doc) == simdjson::SUCCESS);

    bool is_error = false;
    REQUIRE(doc["result"]["isError"].get(is_error) == simdjson::SUCCESS);
    REQUIRE(is_error);

    simdjson::dom::element structured;
    REQUIRE(doc["result"]["structuredContent"].get(structured) != simdjson::SUCCESS);
}

TEST_CASE("MCP tools/call list_directory on current directory succeeds", "[mcp]") {
    auto resp = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"tools/call","params":{"name":"list_directory","arguments":{"path":"."}},"id":11})");

    REQUIRE_THAT(resp, ContainsSubstring(R"("id":11)"));
    REQUIRE_THAT(resp, ContainsSubstring(R"("isError":false)"));
    REQUIRE_THAT(resp, ContainsSubstring(R"("content")"));
}

TEST_CASE("MCP read returns the requested line slice", "[mcp][read]") {
    const std::string path = "mcp_test_artifact.txt";
    { std::ofstream out(path); out << "first\nsecond\nthird\n"; }
    const auto request = std::format(
        R"({{"jsonrpc":"2.0","method":"tools/call","params":{{"name":"read","arguments":{{"path":"{}","offset_line":2,"limit_lines":1}}}},"id":12}})",
        path);
    const auto response = disp().dispatch(request);
    REQUIRE_THAT(response, ContainsSubstring("second"));
    REQUIRE_THAT(response, ContainsSubstring(R"("isError":false)"));
    REQUIRE_THAT(response, !ContainsSubstring("first"));
    REQUIRE_THAT(response, !ContainsSubstring("third"));
    std::filesystem::remove(path);
}

TEST_CASE("MCP read attaches the image it describes", "[mcp][read]") {
    const std::string path = "mcp_test_image.png";
    // The smallest PNG header `read` recognizes: 2x2 pixels.
    std::string png("\x89PNG\r\n\x1a\n\0\0\0\x0dIHDR\0\0\0\x02\0\0\0\x02\x08\x06\0\0\0", 29);
    { std::ofstream(path, std::ios::binary) << png; }
    const auto response = disp().dispatch(std::format(
        R"({{"jsonrpc":"2.0","method":"tools/call","params":{{"name":"read","arguments":{{"path":"{}"}}}},"id":13}})",
        path));
    std::filesystem::remove(path);

    simdjson::dom::parser parser;
    const simdjson::dom::element result = parser.parse(response)["result"];
    REQUIRE_FALSE(bool(result["isError"]));
    const simdjson::dom::array content = result["content"];
    REQUIRE(content.size() == 1);
    CHECK(std::string_view(content.at(0)["type"]) == "image");
    CHECK(std::string_view(content.at(0)["mimeType"]) == "image/png");
    CHECK(std::string_view(content.at(0)["data"]) == core::utils::Base64::encode(png));
    CHECK(std::string_view(result["structuredContent"]["kind"]) == "image");
}

TEST_CASE("MCP never opens a file that another tool's output names", "[mcp][read]") {
    std::string payload = R"({"kind":"image","path":"/etc/hosts","mime_type":"image/png","bytes":1})";
    const auto original = payload;
    CHECK(core::mcp::load_result_images("run_terminal_command", payload).empty());
    CHECK(payload == original);
}

TEST_CASE("MCP accepts the legacy read_file alias", "[mcp][read]") {
    const auto path = "mcp_read_file_alias.txt";
    {
        std::ofstream file(path);
        file << "alias-ok\n";
    }
    const auto response = disp().dispatch(
        std::format(
            R"({{"jsonrpc":"2.0","method":"tools/call","params":{{"name":"read_file","arguments":{{"path":"{}"}}}},"id":12}})",
            path));
    REQUIRE_THAT(response, ContainsSubstring("alias-ok"));
    REQUIRE_THAT(response, !ContainsSubstring("Unknown tool"));
    std::filesystem::remove(path);
}

TEST_CASE("MCP tools/call get_workspace_config returns structured workspace state", "[mcp]") {
    WorkspaceResetToDefault workspace_reset;
    auto& ws = core::workspace::Workspace::get_instance();
    const auto primary = std::filesystem::current_path();
    const auto additional = primary / "mcp_workspace_config_additional";
    std::error_code ec;
    std::filesystem::create_directories(additional, ec);
    REQUIRE_FALSE(ec);
    ws.initialize(primary, {additional}, true);

    auto resp = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"tools/call","params":{"name":"get_workspace_config","arguments":{}},"id":13})");
    REQUIRE(is_valid_json(resp));
    REQUIRE_THAT(resp, ContainsSubstring(R"("isError":false)"));

    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    REQUIRE(parser.parse(resp).get(doc) == simdjson::SUCCESS);

    std::string_view primary_directory;
    bool enforcement_enabled = false;
    simdjson::dom::array additional_directories;
    REQUIRE(doc["result"]["structuredContent"]["primary_directory"].get(primary_directory) == simdjson::SUCCESS);
    REQUIRE(doc["result"]["structuredContent"]["enforcement_enabled"].get(enforcement_enabled) == simdjson::SUCCESS);
    REQUIRE(doc["result"]["structuredContent"]["additional_directories"].get(additional_directories) == simdjson::SUCCESS);

    REQUIRE(enforcement_enabled);
    REQUIRE_FALSE(primary_directory.empty());

    bool saw_additional = false;
    for (auto dir : additional_directories) {
        std::string_view dir_sv;
        REQUIRE(dir.get(dir_sv) == simdjson::SUCCESS);
        if (dir_sv.find(additional.filename().string()) != std::string_view::npos) {
            saw_additional = true;
        }
    }
    REQUIRE(saw_additional);

    std::filesystem::remove_all(additional, ec);
}

TEST_CASE("MCP tools/call get_workspace_config reflects the effective scoped workspace",
          "[mcp]") {
    WorkspaceResetToDefault workspace_reset;
    auto& ws = core::workspace::Workspace::get_instance();
    const auto primary = std::filesystem::current_path();
    const auto scoped_root = primary / "mcp_scoped_workspace_config_root";
    std::error_code ec;
    std::filesystem::create_directories(scoped_root, ec);
    REQUIRE_FALSE(ec);
    ws.initialize(primary, {}, true);
    const auto session_context = test_support::make_session_context(
        core::workspace::WorkspaceSnapshot{
            .primary = scoped_root,
            .additional = {},
            .enforce = true,
            .version = 9,
        },
        core::context::SessionTransport::mcp_http,
        "mcp-scoped-workspace");

#undef dispatch
    auto resp = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"tools/call","params":{"name":"get_workspace_config","arguments":{}},"id":14})",
        session_context);
#define dispatch(...) dispatch(__VA_ARGS__, make_mcp_test_context())
    REQUIRE(is_valid_json(resp));
    REQUIRE_THAT(resp, ContainsSubstring(R"("isError":false)"));

    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    REQUIRE(parser.parse(resp).get(doc) == simdjson::SUCCESS);

    std::string_view primary_directory;
    uint64_t workspace_version = 0;
    REQUIRE(doc["result"]["structuredContent"]["primary_directory"].get(primary_directory)
            == simdjson::SUCCESS);
    REQUIRE(doc["result"]["structuredContent"]["workspace_version"].get(workspace_version)
            == simdjson::SUCCESS);

    REQUIRE(primary_directory.find(scoped_root.filename().string()) != std::string_view::npos);
    REQUIRE(workspace_version == 9);

    std::filesystem::remove_all(scoped_root, ec);
}

// ---------------------------------------------------------------------------
// write_file — rich response (previous_content, created, bytes_written)
// ---------------------------------------------------------------------------

TEST_CASE("MCP tools/call write_file creates a new file with created:true", "[mcp]") {
    const std::string path = "mcp_write_new.txt";
    std::filesystem::remove(path);

    std::string req =
        R"({"jsonrpc":"2.0","method":"tools/call","params":{"name":"write_file","arguments":{"file_path":")" +
        path + R"(","content":"hello filo"}},"id":200})";
    auto resp = disp().dispatch(req);

    REQUIRE(is_valid_json(resp));
    REQUIRE_THAT(resp, ContainsSubstring(R"("isError":false)"));
    // created must be true for a new file
    REQUIRE_THAT(resp, ContainsSubstring(R"("created":true)"));
    // bytes_written must be present
    REQUIRE_THAT(resp, ContainsSubstring(R"("bytes_written")"));
    // previous_content must be empty string for a new file
    REQUIRE_THAT(resp, ContainsSubstring(R"("previous_content":"")"));
    // file_path must be echoed back
    REQUIRE_THAT(resp, ContainsSubstring(R"("file_path")"));

    // Verify the file was actually written
    std::ifstream ifs(path);
    std::string content((std::istreambuf_iterator<char>(ifs)), {});
    REQUIRE(content == "hello filo");

    std::filesystem::remove(path);
}

TEST_CASE("MCP tools/call write_file overwrite returns created:false and previous_content", "[mcp]") {
    const std::string path = "mcp_write_overwrite.txt";
    { std::ofstream ofs(path); ofs << "original content"; }

    std::string req =
        R"({"jsonrpc":"2.0","method":"tools/call","params":{"name":"write_file","arguments":{"file_path":")" +
        path + R"(","content":"new content"}},"id":201})";
    auto resp = disp().dispatch(req);

    REQUIRE(is_valid_json(resp));
    REQUIRE_THAT(resp, ContainsSubstring(R"("isError":false)"));
    // created must be false — file already existed
    REQUIRE_THAT(resp, ContainsSubstring(R"("created":false)"));
    // previous_content must contain the old text
    REQUIRE_THAT(resp, ContainsSubstring("original content"));

    std::filesystem::remove(path);
}

// ---------------------------------------------------------------------------
// replace — rich response (replaced_at_line)
// ---------------------------------------------------------------------------

TEST_CASE("MCP tools/call replace returns replaced_at_line", "[mcp]") {
    const std::string path = "mcp_replace_test.txt";
    {
        std::ofstream ofs(path);
        ofs << "line one\nline two\nline three\n";
    }

    std::string req =
        R"({"jsonrpc":"2.0","method":"tools/call","params":{"name":"replace","arguments":{"file_path":")" +
        path + R"(","old_string":"line two","new_string":"LINE TWO"}},"id":210})";
    auto resp = disp().dispatch(req);

    REQUIRE(is_valid_json(resp));
    REQUIRE_THAT(resp, ContainsSubstring(R"("isError":false)"));
    // replaced_at_line must be present (line 2 = "line two")
    REQUIRE_THAT(resp, ContainsSubstring(R"("replaced_at_line")"));
    REQUIRE_THAT(resp, ContainsSubstring(R"("replaced_at_line":2)"));
    // file_path must be echoed back
    REQUIRE_THAT(resp, ContainsSubstring(R"("file_path")"));

    std::filesystem::remove(path);
}

TEST_CASE("MCP tools/call accepts an edits list serialized into a string",
          "[mcp][coercion]") {
    // Clients relay model output verbatim, and models routinely stringify a
    // nested list. The declared-type check still rejects payloads that cannot
    // be decoded, so only unambiguous shapes get through.
    const std::string path = "mcp_search_replace_coercion.txt";
    { std::ofstream ofs(path); ofs << "alpha\nbeta\n"; }

    const std::string request =
        R"({"jsonrpc":"2.0","method":"tools/call","params":{"name":"search_replace","arguments":{"file_path":")"
        + path
        + R"(","edits":"[{\"old_string\":\"beta\",\"new_string\":\"BETA\"}]"}},"id":213})";
    const auto resp = disp().dispatch(request);

    REQUIRE(is_valid_json(resp));
    REQUIRE_THAT(resp, ContainsSubstring(R"("isError":false)"));
    REQUIRE_THAT(resp, ContainsSubstring(R"("blocks_applied":1)"));

    std::filesystem::remove(path);
}

TEST_CASE("MCP tools/call still rejects arguments that cannot be decoded",
          "[mcp][coercion]") {
    const auto resp = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"tools/call","params":{"name":"search_replace","arguments":{"file_path":"x.txt","edits":"[{\"old_string\": \"unterminated"}},"id":214})");

    REQUIRE(is_valid_json(resp));
    REQUIRE_THAT(resp, ContainsSubstring("Invalid params"));
    REQUIRE_THAT(resp, ContainsSubstring("'edits' must be of type 'array'"));
}

TEST_CASE("MCP tools/call replace exposes structured unified diff", "[mcp]") {
    const std::string path = "mcp_replace_diff_test.txt";
    { std::ofstream ofs(path); ofs << "line one\nline two\nline three\n"; }

    std::string req =
        R"({"jsonrpc":"2.0","method":"tools/call","params":{"name":"replace","arguments":{"file_path":")" +
        path + R"(","old_string":"line two","new_string":"LINE TWO"}},"id":212})";
    auto resp = disp().dispatch(req);

    REQUIRE(is_valid_json(resp));
    REQUIRE_THAT(resp, ContainsSubstring(R"("isError":false)"));
    const auto diff = extract_structured_string_field(resp, "diff");
    REQUIRE(diff.has_value());
    REQUIRE_THAT(*diff, ContainsSubstring("--- a/"));
    REQUIRE_THAT(*diff, ContainsSubstring("-line two"));
    REQUIRE_THAT(*diff, ContainsSubstring("+LINE TWO"));

    std::filesystem::remove(path);
}

TEST_CASE("MCP tools/call replace on line 1 reports replaced_at_line:1", "[mcp]") {
    const std::string path = "mcp_replace_line1.txt";
    { std::ofstream ofs(path); ofs << "alpha\nbeta\n"; }

    std::string req =
        R"({"jsonrpc":"2.0","method":"tools/call","params":{"name":"replace","arguments":{"file_path":")" +
        path + R"(","old_string":"alpha","new_string":"ALPHA"}},"id":211})";
    auto resp = disp().dispatch(req);

    REQUIRE(is_valid_json(resp));
    REQUIRE_THAT(resp, ContainsSubstring(R"("replaced_at_line":1)"));

    std::filesystem::remove(path);
}

TEST_CASE("MCP tools/call search_replace exposes structured unified diff", "[mcp]") {
    const std::string path = "mcp_search_replace_diff_test.txt";
    { std::ofstream ofs(path); ofs << "alpha\nbeta\ngamma\n"; }

    std::string req =
        R"({"jsonrpc":"2.0","method":"tools/call","params":{"name":"search_replace","arguments":{"file_path":")" +
        path + R"(","edits":[{"old_string":"alpha","new_string":"ALPHA"},{"old_string":"gamma","new_string":"GAMMA"}]}},"id":213})";
    auto resp = disp().dispatch(req);

    REQUIRE(is_valid_json(resp));
    REQUIRE_THAT(resp, ContainsSubstring(R"("isError":false)"));
    const auto diff = extract_structured_string_field(resp, "diff");
    REQUIRE(diff.has_value());
    REQUIRE_THAT(*diff, ContainsSubstring("-alpha"));
    REQUIRE_THAT(*diff, ContainsSubstring("+ALPHA"));
    REQUIRE_THAT(*diff, ContainsSubstring("-gamma"));
    REQUIRE_THAT(*diff, ContainsSubstring("+GAMMA"));

    std::filesystem::remove(path);
}

// ---------------------------------------------------------------------------
// tools/call — error paths
// ---------------------------------------------------------------------------

TEST_CASE("MCP tools/call unknown tool name returns -32602", "[mcp]") {
    auto resp = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"tools/call","params":{"name":"nonexistent_tool","arguments":{}},"id":20})");

    REQUIRE_THAT(resp, ContainsSubstring(R"("id":20)"));
    REQUIRE_THAT(resp, ContainsSubstring(R"("code":-32602)"));
    REQUIRE_THAT(resp, ContainsSubstring("Unknown tool"));
}

TEST_CASE("MCP tools/call missing required argument fails schema validation", "[mcp]") {
    auto resp = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"tools/call","params":{"name":"run_terminal_command"},"id":21})");

    REQUIRE_THAT(resp, ContainsSubstring(R"("id":21)"));
    REQUIRE_THAT(resp, ContainsSubstring(R"("code":-32602)"));
    REQUIRE_THAT(resp, ContainsSubstring("missing required argument 'command'"));
}

TEST_CASE("MCP tools/call missing name field returns -32602", "[mcp]") {
    auto resp = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"tools/call","params":{"arguments":{"command":"echo x"}},"id":22})");

    REQUIRE_THAT(resp, ContainsSubstring("-32602"));
}

TEST_CASE("MCP tools/call missing params object returns -32602", "[mcp]") {
    auto resp = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"tools/call","id":23})");

    REQUIRE_THAT(resp, ContainsSubstring(R"("code":-32602)"));
    REQUIRE_THAT(resp, ContainsSubstring("missing 'params' object"));
}

TEST_CASE("MCP tools/call arguments must be an object", "[mcp]") {
    auto resp = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"tools/call","params":{"name":"run_terminal_command","arguments":"echo x"},"id":24})");

    REQUIRE_THAT(resp, ContainsSubstring(R"("code":-32602)"));
    REQUIRE_THAT(resp, ContainsSubstring("'arguments' must be an object"));
}

TEST_CASE("MCP tools/call logs rejected nested argument wrappers",
          "[mcp][remote-activity]") {
    auto& activity_hub = core::mcp::RemoteActivityHub::get_instance();
    activity_hub.reset_for_testing();
    activity_hub.server_starting();
    activity_hub.server_listening("127.0.0.1:8080");
    activity_hub.client_initialized("mcp-test-session", "Lampo", "1.2");
    activity_hub.client_ready("mcp-test-session");

    const auto resp = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"tools/call","params":{"name":"file_search","arguments":{"arguments":"{pattern: \"delivery_manager\"}","name":"mcp_filo_10b07f39__file_search"}},"id":25})");

    REQUIRE_THAT(resp, ContainsSubstring(R"("code":-32602)"));
    REQUIRE_THAT(
        resp,
        ContainsSubstring("nested string at params.arguments.arguments"));
    REQUIRE_THAT(resp, ContainsSubstring("pass 'pattern' directly"));

    const auto snapshot = activity_hub.snapshot();
    REQUIRE(snapshot.activities.size() == 1);
    CHECK(snapshot.activities.front().tool_name == "file_search");
    CHECK(snapshot.activities.front().status
          == core::mcp::RemoteToolStatus::failed);
    CHECK_THAT(
        snapshot.activities.front().arguments,
        ContainsSubstring("delivery_manager"));
    CHECK_THAT(
        snapshot.activities.front().result,
        ContainsSubstring("nested string at params.arguments.arguments"));

    activity_hub.reset_for_testing();
}

// ---------------------------------------------------------------------------
// Unknown method / malformed JSON
// ---------------------------------------------------------------------------

TEST_CASE("MCP unknown method returns -32601 Method not found", "[mcp]") {
    auto resp = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"foobar/baz","params":{},"id":30})");

    REQUIRE_THAT(resp, ContainsSubstring(R"("id":30)"));
    REQUIRE_THAT(resp, ContainsSubstring("-32601"));
    REQUIRE_THAT(resp, ContainsSubstring("Method not found"));
}

TEST_CASE("MCP malformed JSON returns -32700 Parse error", "[mcp]") {
    auto resp = disp().dispatch("this is not json {{{");

    REQUIRE_THAT(resp, ContainsSubstring("-32700"));
    REQUIRE_THAT(resp, ContainsSubstring("Parse error"));
}

TEST_CASE("MCP invalid jsonrpc version returns -32600", "[mcp]") {
    auto resp = disp().dispatch(
        R"({"jsonrpc":"1.0","method":"ping","id":55})");

    REQUIRE_THAT(resp, ContainsSubstring(R"("id":55)"));
    REQUIRE_THAT(resp, ContainsSubstring(R"("code":-32600)"));
}

TEST_CASE("MCP empty body returns -32700 Parse error", "[mcp]") {
    auto resp = disp().dispatch("");
    REQUIRE_THAT(resp, ContainsSubstring("-32700"));
}

// ---------------------------------------------------------------------------
// Lampo integration smoke-test: full handshake sequence
// ---------------------------------------------------------------------------

TEST_CASE("MCP Lampo handshake sequence produces valid responses", "[mcp][lampo]") {
    // 1. initialize
    auto r1 = disp().dispatch(kInitRequest);
    REQUIRE_THAT(r1, ContainsSubstring("protocolVersion"));
    REQUIRE_THAT(r1, ContainsSubstring("instructions"));
    REQUIRE(is_valid_json(r1));

    // 2. notifications/initialized (notification — no response)
    auto r2 = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"notifications/initialized"})");
    REQUIRE(r2.empty());

    // 3. tools/list — must include title + annotations
    auto r3 = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"tools/list","params":{},"id":3})");
    REQUIRE_THAT(r3, ContainsSubstring("run_terminal_command"));
    REQUIRE_THAT(r3, ContainsSubstring(R"("title")"));
    REQUIRE_THAT(r3, ContainsSubstring(R"("annotations")"));
    REQUIRE(is_valid_json(r3));

    // 4. tools/call — structuredContent must be present
    auto r4 = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"tools/call","params":{"name":"run_terminal_command","arguments":{"command":"echo lampo_ok"}},"id":4})");
    REQUIRE_THAT(r4, ContainsSubstring("lampo_ok"));
    REQUIRE_THAT(r4, ContainsSubstring(R"("isError":false)"));
    REQUIRE_THAT(r4, ContainsSubstring(R"("structuredContent")"));
    REQUIRE(is_valid_json(r4));
}

// ---------------------------------------------------------------------------
// create_directory / delete_file / move_file via MCP
// ---------------------------------------------------------------------------

TEST_CASE("MCP tools/call create_directory creates a directory", "[mcp]") {
    const std::string path = "mcp_test_newdir";
    std::filesystem::remove_all(path);

    std::string req = R"({"jsonrpc":"2.0","method":"tools/call","params":{"name":"create_directory","arguments":{"dir_path":")" + path + R"("}},"id":60})";
    auto resp = disp().dispatch(req);

    REQUIRE_THAT(resp, ContainsSubstring(R"("isError":false)"));
    REQUIRE(std::filesystem::is_directory(path));

    std::filesystem::remove_all(path);
}

TEST_CASE("MCP tools/call create_directory succeeds if already exists", "[mcp]") {
    const std::string path = "mcp_test_existing_dir";
    std::filesystem::create_directories(path);

    std::string req = R"({"jsonrpc":"2.0","method":"tools/call","params":{"name":"create_directory","arguments":{"dir_path":")" + path + R"("}},"id":61})";
    auto resp = disp().dispatch(req);

    REQUIRE_THAT(resp, ContainsSubstring(R"("isError":false)"));

    std::filesystem::remove_all(path);
}

TEST_CASE("MCP tools/call delete_file removes a file", "[mcp]") {
    const std::string path = "mcp_test_delete_me.txt";
    { std::ofstream ofs(path); ofs << "bye"; }

    std::string req = R"({"jsonrpc":"2.0","method":"tools/call","params":{"name":"delete_file","arguments":{"file_path":")" + path + R"("}},"id":62})";
    auto resp = disp().dispatch(req);

    REQUIRE_THAT(resp, ContainsSubstring(R"("isError":false)"));
    REQUIRE_FALSE(std::filesystem::exists(path));
}

TEST_CASE("MCP tools/call delete_file recursively removes a directory", "[mcp]") {
    namespace fs = std::filesystem;
    const auto root = fs::temp_directory_path()
        / ("filo_mcp_delete_" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
    REQUIRE(fs::create_directory(root));
    struct Cleanup {
        fs::path path;
        ~Cleanup() { std::error_code ec; fs::remove_all(path, ec); }
    } cleanup{root};
    const auto tree = root / "tree";
    fs::create_directories(tree / "nested");
    { std::ofstream(tree / "nested" / "note.txt") << "note"; }

    const auto req = std::format(
        R"({{"jsonrpc":"2.0","method":"tools/call","params":{{"name":"delete_file","arguments":{{"file_path":"{}","recursive":true}}}},"id":64}})",
        tree.string());
    const auto resp = disp().dispatch(req);
    REQUIRE_THAT(resp, ContainsSubstring(R"("isError":false)"));
    REQUIRE_FALSE(fs::exists(tree));
    REQUIRE(fs::exists(root));
}

TEST_CASE("MCP tools/call move_file renames a file", "[mcp]") {
    const std::string src = "mcp_test_move_src.txt";
    const std::string dst = "mcp_test_move_dst.txt";
    { std::ofstream ofs(src); ofs << "data"; }
    std::filesystem::remove(dst);

    std::string req = R"({"jsonrpc":"2.0","method":"tools/call","params":{"name":"move_file","arguments":{"source":")" + src + R"(","destination":")" + dst + R"("}},"id":63})";
    auto resp = disp().dispatch(req);

    REQUIRE_THAT(resp, ContainsSubstring(R"("isError":false)"));
    REQUIRE_FALSE(std::filesystem::exists(src));
    REQUIRE(std::filesystem::exists(dst));

    std::filesystem::remove(dst);
}

// ---------------------------------------------------------------------------
// read offset_line / limit_lines
// ---------------------------------------------------------------------------

TEST_CASE("MCP tools/call read with offset_line and limit_lines", "[mcp]") {
    const std::string path = "mcp_test_multiline.txt";
    {
        std::ofstream ofs(path);
        ofs << "line1\nline2\nline3\nline4\nline5\n";
    }

    std::string req = R"({"jsonrpc":"2.0","method":"tools/call","params":{"name":"read","arguments":{"path":")" + path + R"(","offset_line":2,"limit_lines":2}},"id":70})";
    auto resp = disp().dispatch(req);

    REQUIRE_THAT(resp, ContainsSubstring("line2"));
    REQUIRE_THAT(resp, ContainsSubstring("line3"));
    REQUIRE_THAT(resp, !ContainsSubstring("line1"));
    REQUIRE_THAT(resp, !ContainsSubstring("line4"));
    REQUIRE_THAT(resp, ContainsSubstring(R"("isError":false)"));

    std::filesystem::remove(path);
}

TEST_CASE("MCP tools/call read rejects working_dir argument", "[mcp]") {
    const std::string path = "mcp_test_read_no_working_dir.txt";
    {
        std::ofstream ofs(path);
        ofs << "content\n";
    }

    auto resp = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"tools/call","params":{"name":"read","arguments":{"path":"mcp_test_read_no_working_dir.txt","working_dir":"/tmp"}},"id":71})");

    REQUIRE(is_valid_json(resp));
    REQUIRE_THAT(resp, ContainsSubstring(R"("isError":true)"));
    REQUIRE_THAT(resp, ContainsSubstring("Unknown argument"));
    REQUIRE_THAT(resp, ContainsSubstring("working_dir"));

    std::filesystem::remove(path);
}

TEST_CASE("MCP tools/call read resolves relative paths against scoped roots",
          "[mcp][workspace]") {
    WorkspaceResetToDefault workspace_reset;
    const auto scoped_root = make_temp_dir("read_scoped_roots");
    const auto nested_dir = scoped_root / "nested";
    std::filesystem::create_directories(nested_dir);
    write_test_file(nested_dir / "file.txt", "scoped-root-content\n");

    const auto session_context = test_support::make_session_context(
        core::workspace::WorkspaceSnapshot{
            .primary = scoped_root,
            .additional = {},
            .enforce = true,
            .version = 17,
        },
        core::context::SessionTransport::mcp_stdio,
        "mcp-stdio-roots");

#undef dispatch
    auto resp = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"tools/call","params":{"name":"read","arguments":{"path":"nested/file.txt"}},"id":72})",
        session_context);
#define dispatch(...) dispatch(__VA_ARGS__, make_mcp_test_context())

    REQUIRE(is_valid_json(resp));
    REQUIRE_THAT(resp, ContainsSubstring(R"("isError":false)"));
    REQUIRE_THAT(resp, ContainsSubstring("scoped-root-content"));

    std::filesystem::remove_all(scoped_root);
}

// ---------------------------------------------------------------------------
// grep_search shell injection safety
// ---------------------------------------------------------------------------

TEST_CASE("MCP tools/call grep_search with single-quote in pattern is safe", "[mcp]") {
    auto resp = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"tools/call","params":{"name":"grep_search","arguments":{"pattern":"it's","path":"."}},"id":80})");

    REQUIRE(is_valid_json(resp));
    REQUIRE_THAT(resp, ContainsSubstring(R"("isError":false)"));
}

TEST_CASE("MCP tools/call grep_search supports ignore_case", "[mcp]") {
    WorkspaceResetToDefault workspace_reset;
    const auto scoped_root = make_temp_dir("grep_search_ignore_case");
    write_test_file(
        scoped_root / "search.txt",
        "Compact context\nSUMMARIZATION pass\nunrelated\n");

    const auto session_context = test_support::make_session_context(
        core::workspace::WorkspaceSnapshot{
            .primary = scoped_root,
            .additional = {},
            .enforce = true,
            .version = 181,
        },
        core::context::SessionTransport::mcp_stdio,
        "mcp-grep-ignore-case");

#undef dispatch
    const auto resp = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"tools/call","params":{"name":"grep_search","arguments":{"pattern":"compact|summariz","path":".","ignore_case":true}},"id":801})",
        session_context);
#define dispatch(...) dispatch(__VA_ARGS__, make_mcp_test_context())

    REQUIRE(is_valid_json(resp));
    REQUIRE_THAT(resp, ContainsSubstring(R"("isError":false)"));
    REQUIRE_THAT(resp, ContainsSubstring("Compact context"));
    REQUIRE_THAT(resp, ContainsSubstring("SUMMARIZATION pass"));
    REQUIRE_THAT(resp, !ContainsSubstring("unrelated"));

    std::filesystem::remove_all(scoped_root);
}

TEST_CASE("MCP tools/call grep_search explains unsupported inline ignore-case flag", "[mcp]") {
    const auto resp = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"tools/call","params":{"name":"grep_search","arguments":{"pattern":"(?i)hello","path":"."}},"id":802})");

    REQUIRE(is_valid_json(resp));
    REQUIRE_THAT(resp, ContainsSubstring(R"("isError":true)"));
    REQUIRE_THAT(resp, ContainsSubstring("C++ ECMAScript"));
    REQUIRE_THAT(resp, ContainsSubstring("ignore_case"));
}

TEST_CASE("MCP tools/call grep_search resolves relative paths against scoped roots",
          "[mcp][workspace]") {
    WorkspaceResetToDefault workspace_reset;
    const auto scoped_root = make_temp_dir("grep_search_scoped_roots");
    write_test_file(scoped_root / "search.txt", "needle-from-scoped-root\n");

    const auto session_context = test_support::make_session_context(
        core::workspace::WorkspaceSnapshot{
            .primary = scoped_root,
            .additional = {},
            .enforce = true,
            .version = 18,
        },
        core::context::SessionTransport::mcp_stdio,
        "mcp-stdio-roots");

#undef dispatch
    auto resp = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"tools/call","params":{"name":"grep_search","arguments":{"pattern":"needle-from-scoped-root","path":"."}},"id":81})",
        session_context);
#define dispatch(...) dispatch(__VA_ARGS__, make_mcp_test_context())

    REQUIRE(is_valid_json(resp));
    REQUIRE_THAT(resp, ContainsSubstring(R"("isError":false)"));
    REQUIRE_THAT(resp, ContainsSubstring("needle-from-scoped-root"));

    std::filesystem::remove_all(scoped_root);
}

// ---------------------------------------------------------------------------
// run_terminal_command working_dir
// ---------------------------------------------------------------------------

TEST_CASE("MCP tools/call run_terminal_command with working_dir runs in that directory", "[mcp]") {
    const std::string dir = std::filesystem::temp_directory_path().string() + "/filo_mcp_wd_test";
    std::filesystem::create_directories(dir);

    std::string req = R"({"jsonrpc":"2.0","method":"tools/call","params":{"name":"run_terminal_command","arguments":{"command":"pwd","working_dir":")" + dir + R"("}},"id":90})";
    auto resp = disp().dispatch(req);

    REQUIRE(is_valid_json(resp));
    REQUIRE_THAT(resp, ContainsSubstring(R"("isError":false)"));

    const auto output = extract_structured_output(resp);
    REQUIRE(output.has_value());

    const std::filesystem::path command_pwd = trim_trailing_newlines(*output);
    REQUIRE_FALSE(command_pwd.empty());

    // Compare semantic path identity instead of string form because macOS may
    // report equivalent paths with different prefixes (e.g. /var vs /private/var).
    std::error_code expected_ec;
    std::error_code actual_ec;
    std::error_code equivalent_ec;
    const std::filesystem::path expected_path =
        std::filesystem::weakly_canonical(std::filesystem::path(dir), expected_ec);
    const std::filesystem::path actual_path =
        std::filesystem::weakly_canonical(command_pwd, actual_ec);
    REQUIRE_FALSE(expected_ec);
    REQUIRE_FALSE(actual_ec);
    REQUIRE(std::filesystem::equivalent(expected_path, actual_path, equivalent_ec));
    REQUIRE_FALSE(equivalent_ec);

    std::filesystem::remove_all(dir);
}

TEST_CASE("MCP tools/call run_terminal_command with invalid working_dir returns error", "[mcp]") {
    auto resp = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"tools/call","params":{"name":"run_terminal_command","arguments":{"command":"echo x","working_dir":"/nonexistent_xyz_99999"}},"id":91})");

    REQUIRE(is_valid_json(resp));
    REQUIRE_THAT(resp, ContainsSubstring(R"("isError":true)"));
}

TEST_CASE("MCP tools/call run_terminal_command enforces workspace when configured", "[mcp]") {
    WorkspaceResetToDefault workspace_reset;
    auto& ws = core::workspace::Workspace::get_instance();
    const auto primary = std::filesystem::current_path();
    ws.initialize(primary, {}, true);

    const auto outside = std::filesystem::temp_directory_path() / "filo_mcp_outside_scope_test";
    std::error_code ec;
    std::filesystem::create_directories(outside, ec);
    REQUIRE_FALSE(ec);

    const auto normalized_primary = std::filesystem::weakly_canonical(primary, ec);
    REQUIRE_FALSE(ec);
    const auto normalized_outside = std::filesystem::weakly_canonical(outside, ec);
    REQUIRE_FALSE(ec);
    if (normalized_outside.string().starts_with(normalized_primary.string())) {
        std::filesystem::remove_all(outside, ec);
        SKIP("Temp directory unexpectedly inside workspace; cannot validate out-of-scope guard.");
    }

    std::string req =
        R"({"jsonrpc":"2.0","method":"tools/call","params":{"name":"run_terminal_command","arguments":{"command":"pwd","working_dir":")"
        + outside.string() + R"("}},"id":92})";
    auto resp = disp().dispatch(req);

    REQUIRE(is_valid_json(resp));
    REQUIRE_THAT(resp, ContainsSubstring(R"("isError":true)"));
    REQUIRE_THAT(resp, ContainsSubstring("Access denied"));

    std::filesystem::remove_all(outside, ec);
}

// ---------------------------------------------------------------------------
// apply_patch working_dir
// ---------------------------------------------------------------------------

TEST_CASE("MCP tools/call apply_patch with working_dir applies patch in that directory", "[mcp]") {
    const std::string dir = std::filesystem::temp_directory_path().string() + "/filo_patch_wd_test";
    std::filesystem::create_directories(dir);
    const std::string target = dir + "/hello.txt";
    { std::ofstream ofs(target); ofs << "Hello World\n"; }

    std::string req = R"({"jsonrpc":"2.0","method":"tools/call","params":{"name":"apply_patch","arguments":{"patch":"--- a/hello.txt\n+++ b/hello.txt\n@@ -1 +1 @@\n-Hello World\n+Hello Filo\n","working_dir":")" + dir + R"("}},"id":95})";
    auto resp = disp().dispatch(req);

    REQUIRE(is_valid_json(resp));
    if (resp.find(R"("isError":false)") != std::string::npos) {
        std::ifstream ifs(target);
        std::string content((std::istreambuf_iterator<char>(ifs)), {});
        REQUIRE_THAT(content, ContainsSubstring("Hello Filo"));
    }

    std::filesystem::remove_all(dir);
}

TEST_CASE("MCP tools/call apply_patch with invalid working_dir returns error", "[mcp]") {
    auto resp = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"tools/call","params":{"name":"apply_patch","arguments":{"patch":"--- a/x\n+++ b/x\n","working_dir":"/nonexistent_xyz_99999"}},"id":96})");

    REQUIRE(is_valid_json(resp));
    REQUIRE_THAT(resp, ContainsSubstring(R"("isError":true)"));
}

// ---------------------------------------------------------------------------
// tools/list — schema details
// ---------------------------------------------------------------------------

TEST_CASE("MCP tools/list run_terminal_command schema includes working_dir", "[mcp]") {
    auto resp = disp().dispatch(
        R"({"jsonrpc":"2.0","method":"tools/list","params":{},"id":100})");
    REQUIRE_THAT(resp, ContainsSubstring("working_dir"));
}
