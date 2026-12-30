#pragma once

#include <string>
#include <string_view>
#include <vector>
#include <unordered_map>
#include <mutex>
#include <thread>
#include <future>
#include <atomic>
#include <functional>
#include <stdexcept>
#include <optional>
#include <chrono>
#include <cpr/cprtypes.h>
#include <memory>
#include "../config/ConfigManager.hpp"
#include "../tools/Tool.hpp"
#include "../net/EgressScope.hpp"
#include "../policy/PolicyTypes.hpp"
#include "McpServerStatus.hpp"

namespace core::mcp {

class McpHttpAuth;

// ---------------------------------------------------------------------------
// McpToolDef — tool descriptor returned by tools/list.
// ---------------------------------------------------------------------------
struct McpToolParameter {
    std::string name;
    std::string type;
    std::string description;
    bool required = false;
    std::string schema;
    std::string items_schema;
};

struct McpToolDef {
    std::string name;
    std::string title;
    std::string description;
    std::vector<McpToolParameter> parameters;
    std::string input_schema;
    std::string output_schema;
    core::tools::ToolAnnotations annotations = {};
};

// ---------------------------------------------------------------------------
// Resources and prompts descriptors.
// ---------------------------------------------------------------------------
struct McpResourceDef {
    std::string uri;
    std::string name;
    std::string title;
    std::string description;
    std::string mime_type;
};

struct McpResourceTemplateDef {
    std::string uri_template;
    std::string name;
    std::string title;
    std::string description;
    std::string mime_type;
};

struct McpPromptArgumentDef {
    std::string name;
    std::string title;
    std::string description;
    bool required = false;
};

struct McpPromptDef {
    std::string name;
    std::string title;
    std::string description;
    std::vector<McpPromptArgumentDef> arguments;
};

using McpSamplingCallback =
    std::function<std::string(std::string_view server_name, std::string_view params_json)>;

// ---------------------------------------------------------------------------
// IMcpClientSession — interface for both stdio and HTTP MCP sessions.
// ---------------------------------------------------------------------------
class IMcpClientSession {
public:
    virtual ~IMcpClientSession() = default;

    // Perform the initialize handshake and call tools/list.
    // Returns the list of tools exposed by this server.
    // Throws std::runtime_error on failure.
    [[nodiscard]] virtual std::vector<McpToolDef> initialize() = 0;

    // Call a specific tool.  arguments_json is a JSON object string, e.g. {"path":"/foo"}.
    // Returns the tool result as a JSON string.
    [[nodiscard]] virtual std::string call_tool(const std::string& tool_name,
                                                const std::string& arguments_json) = 0;

    // List concrete resources exposed by the server.
    [[nodiscard]] virtual std::vector<McpResourceDef> list_resources() = 0;

    // List parameterized resource templates exposed by the server.
    [[nodiscard]] virtual std::vector<McpResourceTemplateDef> list_resource_templates() = 0;

    // Read one resource by URI.
    [[nodiscard]] virtual std::string read_resource(const std::string& uri) = 0;

    // List prompt templates exposed by the server.
    [[nodiscard]] virtual std::vector<McpPromptDef> list_prompts() = 0;

    // Expand one prompt by name with optional JSON object arguments.
    [[nodiscard]] virtual std::string get_prompt(const std::string& prompt_name,
                                                 const std::string& arguments_json) = 0;

    [[nodiscard]] virtual bool supports_resources() const noexcept = 0;
    [[nodiscard]] virtual bool supports_prompts() const noexcept = 0;
    [[nodiscard]] virtual bool supports_sampling() const noexcept = 0;

    /// What the server reported in its initialize result; empty before
    /// initialize() returns.
    [[nodiscard]] virtual McpServerInfo server_info() const { return {}; }

    /**
     * The network destination of a remote session.
     *
     * Empty for a local stdio server: its boundary is the process tree, not a
     * destination, so it cannot be authorized as a network principal.
     */
    [[nodiscard]] virtual std::optional<core::policy::Resource> network_endpoint() const {
        return std::nullopt;
    }

    // Graceful shutdown.
    virtual void shutdown() noexcept = 0;
};

// ---------------------------------------------------------------------------
// StdioMcpSession — spawns a subprocess and speaks MCP over its stdin/stdout.
// ---------------------------------------------------------------------------
class StdioMcpSession : public IMcpClientSession {
public:
    explicit StdioMcpSession(const core::config::McpServerConfig& config,
                             McpSamplingCallback sampling_callback = {},
                             std::chrono::milliseconds request_timeout =
                                 std::chrono::seconds(60));
    ~StdioMcpSession() override;

    [[nodiscard]] std::vector<McpToolDef> initialize() override;
    [[nodiscard]] std::string call_tool(const std::string& tool_name,
                                        const std::string& arguments_json) override;
    [[nodiscard]] std::vector<McpResourceDef> list_resources() override;
    [[nodiscard]] std::vector<McpResourceTemplateDef> list_resource_templates() override;
    [[nodiscard]] std::string read_resource(const std::string& uri) override;
    [[nodiscard]] std::vector<McpPromptDef> list_prompts() override;
    [[nodiscard]] std::string get_prompt(const std::string& prompt_name,
                                         const std::string& arguments_json) override;
    [[nodiscard]] bool supports_resources() const noexcept override {
        return server_supports_resources_.load(std::memory_order_acquire);
    }
    [[nodiscard]] bool supports_prompts() const noexcept override {
        return server_supports_prompts_.load(std::memory_order_acquire);
    }
    [[nodiscard]] bool supports_sampling() const noexcept override {
        return client_sampling_enabled_.load(std::memory_order_acquire);
    }
    [[nodiscard]] McpServerInfo server_info() const override { return server_info_; }
    void shutdown() noexcept override;

private:
    // Internal JSON-RPC helpers
    [[nodiscard]] std::string send_request(std::string_view method,
                                           std::string_view params_json,
                                           std::chrono::milliseconds timeout);
    void send_notification(std::string_view method, std::string_view params_json = "");

    // Reader loop (runs on reader_thread_)
    void reader_loop();
    void update_server_capabilities(std::string_view initialize_result);
    [[nodiscard]] bool write_message(std::string_view message);
    void close_write_fd_locked() noexcept;

    int write_fd_ = -1;
    int read_fd_  = -1;
    // Self-pipe used to wake reader_loop() out of poll() during shutdown.
    // Closing read_fd_ from another thread is neither guaranteed to wake a
    // blocked reader nor safe against fd-number reuse, so shutdown() signals
    // here first and closes read_fd_ only once the reader thread has joined.
    int wake_pipe_[2] = {-1, -1};
    pid_t child_pid_ = -1;
    std::string server_name_;
    McpSamplingCallback sampling_callback_;
    std::chrono::milliseconds request_timeout_;

    std::atomic<bool> running_{false};
    std::atomic<bool> transport_closed_{false};
    std::thread reader_thread_;

    std::mutex pending_mutex_;
    std::unordered_map<int, std::promise<std::string>> pending_;
    std::atomic<int> next_id_{1};

    std::mutex write_mutex_;  // serialises writes to the child's stdin
    std::atomic<bool> server_supports_tools_{true};
    std::atomic<bool> server_tools_advertised_{false};
    std::atomic<bool> server_supports_resources_{false};
    std::atomic<bool> server_supports_prompts_{false};
    std::atomic<bool> client_sampling_enabled_{false};
    // Written by initialize() before the session is shared, read only after.
    McpServerInfo server_info_;
};

// ---------------------------------------------------------------------------
// HttpMcpSession — Streamable HTTP MCP client (JSON and SSE response modes).
// ---------------------------------------------------------------------------
class HttpMcpSession : public IMcpClientSession {
public:
    explicit HttpMcpSession(const core::config::McpServerConfig& config,
                            McpSamplingCallback sampling_callback = {},
                            std::chrono::milliseconds request_timeout =
                                std::chrono::milliseconds{0},
                            std::shared_ptr<McpHttpAuth> auth = nullptr);
    ~HttpMcpSession() override;

    [[nodiscard]] std::vector<McpToolDef> initialize() override;
    [[nodiscard]] std::string call_tool(const std::string& tool_name,
                                        const std::string& arguments_json) override;
    [[nodiscard]] std::vector<McpResourceDef> list_resources() override;
    [[nodiscard]] std::vector<McpResourceTemplateDef> list_resource_templates() override;
    [[nodiscard]] std::string read_resource(const std::string& uri) override;
    [[nodiscard]] std::vector<McpPromptDef> list_prompts() override;
    [[nodiscard]] std::string get_prompt(const std::string& prompt_name,
                                         const std::string& arguments_json) override;
    [[nodiscard]] bool supports_resources() const noexcept override {
        return server_supports_resources_.load(std::memory_order_acquire);
    }
    [[nodiscard]] bool supports_prompts() const noexcept override {
        return server_supports_prompts_.load(std::memory_order_acquire);
    }
    [[nodiscard]] bool supports_sampling() const noexcept override {
        // Streamable HTTP sampling requires a bidirectional channel that this
        // transport adapter does not currently implement.
        return false;
    }
    [[nodiscard]] std::optional<core::policy::Resource> network_endpoint() const override {
        return endpoint_;
    }
    [[nodiscard]] McpServerInfo server_info() const override { return server_info_; }
    void shutdown() noexcept override;

private:
    struct HttpJsonResponse {
        long status_code = 0;
        std::string body;
        cpr::Header headers;
    };

    [[nodiscard]] cpr::Header build_request_headers(bool include_protocol_header) const;
    // A null body ends the session with DELETE.
    [[nodiscard]] HttpJsonResponse request_once(core::net::EgressScope& scope,
                                                const std::string* body,
                                                bool include_protocol_header);
    [[nodiscard]] HttpJsonResponse post_json(const std::string& body,
                                             bool include_protocol_header = true);
    [[nodiscard]] std::string send_request(std::string_view method,
                                           std::string_view params_json);
    void update_server_capabilities(std::string_view initialize_result);
    void update_negotiated_protocol_version(std::string_view initialize_result);

    std::string url_;
    // The destination this session talks to, resolved once from the URL.
    std::optional<core::policy::Resource> endpoint_;
    std::string server_name_;
    std::string protocol_version_{"2025-11-25"};
    std::string session_id_;
    // Non-auth extra headers (Authorization is owned by auth_ when present).
    std::vector<std::pair<std::string, std::string>> extra_headers_;
    std::shared_ptr<McpHttpAuth> auth_;
    std::chrono::milliseconds request_timeout_;
    McpSamplingCallback sampling_callback_;
    std::atomic<int> next_id_{1};
    std::mutex request_mutex_;
    std::atomic<bool> server_supports_tools_{true};
    std::atomic<bool> server_tools_advertised_{false};
    std::atomic<bool> server_supports_resources_{false};
    std::atomic<bool> server_supports_prompts_{false};
    // Written by initialize() before the session is shared, read only after.
    McpServerInfo server_info_;
};

// Normalize a Streamable HTTP response body to a single JSON-RPC message.
// Accepts plain application/json bodies and text/event-stream SSE payloads.
// Exposed for unit tests and shared HTTP response handling.
[[nodiscard]] std::string normalize_streamable_http_response_body(std::string_view body);

// Expand ${VAR} / $VAR placeholders using the process environment.
[[nodiscard]] std::string expand_mcp_env_placeholders(std::string_view value);

// ---------------------------------------------------------------------------
// Factory
// ---------------------------------------------------------------------------
[[nodiscard]] std::unique_ptr<IMcpClientSession>
make_mcp_session(const core::config::McpServerConfig& config,
                 McpSamplingCallback sampling_callback = {},
                 std::string_view config_dir = {},
                 std::shared_ptr<McpHttpAuth> http_auth = {});

// ---------------------------------------------------------------------------
// parse_tools_list — converts a tools/list JSON result into McpToolDef vector.
// ---------------------------------------------------------------------------
[[nodiscard]] std::vector<McpToolDef> parse_tools_list(std::string_view json_result);
[[nodiscard]] std::vector<McpResourceDef> parse_resources_list(std::string_view json_result);
[[nodiscard]] std::vector<McpResourceTemplateDef>
parse_resource_templates_list(std::string_view json_result);
[[nodiscard]] std::vector<McpPromptDef> parse_prompts_list(std::string_view json_result);

} // namespace core::mcp
