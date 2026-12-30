#include "../core/tools/shell/ShellSessions.hpp"
#include "Daemon.hpp"
#include "ApiGateway.hpp"
#include "RequestReplayCache.hpp"
#include <httplib.h>
#include <format>
#include "../core/config/ConfigManager.hpp"
#include "../core/agent/Agent.hpp"
#include "../core/memory/MemorySystem.hpp"
#include "../core/llm/ProviderManager.hpp"
#include "../core/llm/ProviderFactory.hpp"
#include "../core/mcp/McpDispatcher.hpp"
#include "../core/mcp/McpRoots.hpp"
#include "../core/mcp/RemoteActivity.hpp"
#include "../core/tools/ToolManager.hpp"
#include "../core/context/SessionContext.hpp"
#include "../core/session/SessionStore.hpp"
#include "../core/utils/JsonUtils.hpp"
#include "../core/utils/JsonWriter.hpp"
#include "../core/utils/Base64.hpp"
#include "../core/utils/StringUtils.hpp"
#include "../core/workspace/Workspace.hpp"
#include "../core/logging/Logger.hpp"
#include <simdjson.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <exception>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace exec::daemon {

namespace {
std::mutex g_server_mutex;
std::shared_ptr<httplib::Server> g_svr;

/// Startup steering policy for every session this daemon creates.
///
/// Written once by run_server() before the listener starts, so the reads below
/// need no lock. A daemon has no per-connection steering: `--no-steering` on
/// the command line has to mean the same thing over HTTP as it does in the TUI,
/// including the tool-side denial that SteeringGuard derives from it.
core::context::SteeringPolicy g_steering_policy;
} // namespace

void stop_server() {
    std::shared_ptr<httplib::Server> server;
    {
        std::lock_guard<std::mutex> lock(g_server_mutex);
        server = g_svr;
    }
    if (server) server->stop();
}

void init_providers(gateway::ProviderCatalog* provider_catalog = nullptr) {
    auto& config_manager = core::config::ConfigManager::get_instance();
    const auto& config = config_manager.get_config();
    auto& provider_manager = core::llm::ProviderManager::get_instance();

    for (const auto& [name, pconfig] : config.providers) {
        if (auto provider = core::llm::ProviderFactory::create_provider(name, pconfig)) {
            const auto caps = provider->capabilities();
            provider_manager.register_provider(name, provider);
            if (provider_catalog != nullptr) {
                provider_catalog->providers.insert({name, caps.is_local});
                provider_catalog->provider_default_models[name] = pconfig.model;
            }
        }
    }
}

namespace {

constexpr std::string_view kJsonRpcParseErrorPrefix{
    R"({"jsonrpc":"2.0","error":{"code":-32700)"};
constexpr std::string_view kJsonRpcInvalidRequestPrefix{
    R"({"jsonrpc":"2.0","error":{"code":-32600)"};

[[nodiscard]] detail::RequestReplayCache& replay_cache() {
    static detail::RequestReplayCache cache;
    return cache;
}

[[nodiscard]] std::string configured_mcp_bearer_token() {
    const char* token = std::getenv("FILO_MCP_BEARER_TOKEN");
    if (token == nullptr) return {};
    return std::string(token);
}

[[nodiscard]] bool constant_time_equal(std::string_view lhs,
                                       std::string_view rhs) noexcept {
    if (lhs.size() != rhs.size()) return false;

    unsigned char diff = 0;
    for (std::size_t i = 0; i < lhs.size(); ++i) {
        diff |= static_cast<unsigned char>(lhs[i]) ^ static_cast<unsigned char>(rhs[i]);
    }
    return diff == 0;
}

[[nodiscard]] bool has_valid_mcp_authorization(const httplib::Request& req,
                                               std::string_view token) {
    if (token.empty()) return true;
    if (!req.has_header("Authorization")) return false;

    const std::string authorization = req.get_header_value("Authorization");
    constexpr std::string_view prefix = "Bearer ";
    if (!authorization.starts_with(prefix)) return false;

    const std::string_view presented_token{
        authorization.data() + prefix.size(),
        authorization.size() - prefix.size(),
    };
    return constant_time_equal(presented_token, token);
}

using core::utils::JsonWriter;
struct ResponseId {
    enum class Kind {
        none,
        integer,
        string,
    };

    Kind kind = Kind::none;
    int64_t integer_value = 0;
    std::string string_value;
};

struct ParsedJsonRpcMessage {
    enum class Kind {
        request,
        notification,
        response,
    };

    Kind kind = Kind::request;
    ResponseId id;
    std::string method;
};

struct ParsedMcpClientInfo {
    std::string name{"Client"};
    std::string version;
};

struct PendingServerResponse {
    PendingServerResponse()
        : future(promise.get_future().share()) {}

    std::promise<std::string> promise;
    std::shared_future<std::string> future;
};

struct HttpSessionState {
    std::string protocol_version;
    bool client_ready = false;
    bool client_supports_roots = false;
    bool client_supports_roots_list_changed = false;
    bool roots_dirty = false;
    bool roots_refresh_in_progress = false;
    std::optional<core::workspace::WorkspaceSnapshot> cached_workspace;
    std::uint64_t workspace_version = 0;
    std::unordered_map<std::string, std::shared_ptr<PendingServerResponse>> pending_server_responses;
    std::uint64_t next_server_request_id = 1;
    std::deque<std::chrono::steady_clock::time_point> recent_tool_calls;
    /// Atomic so the session reaper can read it without taking `mutex`.
    std::atomic<std::chrono::steady_clock::time_point> last_used{
        std::chrono::steady_clock::now()};
    std::condition_variable roots_cv;
    std::mutex mutex;
};

std::mutex g_http_sessions_mutex;
std::unordered_map<std::string, std::shared_ptr<HttpSessionState>> g_http_sessions;
/// Wakes the session reaper when the first session of an idle server appears.
std::condition_variable g_http_sessions_cv;

// Clients routinely disconnect without DELETE, so a long-running daemon has to
// retire abandoned sessions itself. The map holds the only reference to an
// idle session: request handlers keep theirs for the whole request and only
// take one under g_http_sessions_mutex, so use_count() == 1 under that mutex
// means no request is in flight.
constexpr auto kHttpSessionIdleTimeout = std::chrono::hours{24};
constexpr std::size_t kMaxHttpSessions = 256;
/// Persistent shells are the expensive part of a session (a bash process
/// each); they are retired much sooner than the session that owns them.
constexpr auto kSessionShellIdleTimeout = std::chrono::minutes{60};
/// Upper bound on how long the reaper sleeps while any session exists.
constexpr auto kSessionReaperMaxSleep = std::chrono::minutes{5};

constexpr std::size_t kMaxToolCallsPerWindow = 512;
constexpr auto kToolRateWindow = std::chrono::minutes{1};

void write_response_id(JsonWriter& w, const ResponseId& id) {
    w.key("id");
    switch (id.kind) {
        case ResponseId::Kind::integer:
            w.number(id.integer_value);
            break;
        case ResponseId::Kind::string:
            w.str(id.string_value);
            break;
        case ResponseId::Kind::none:
            w.null_val();
            break;
    }
}

[[nodiscard]] std::string make_jsonrpc_error_body(const ResponseId& id,
                                                  int code,
                                                  std::string_view message) {
    JsonWriter w(128 + message.size());
    {
        auto _obj = w.object();
        w.kv_str("jsonrpc", "2.0").comma();
        write_response_id(w, id);
        w.comma().key("error");
        {
            auto _err = w.object();
            w.kv_num("code", code).comma().kv_str("message", message);
        }
    }
    return std::move(w).take();
}

[[nodiscard]] std::string make_unsupported_protocol_error_body(
    const ResponseId& id,
    std::string_view requested) {
    JsonWriter w(320);
    {
        auto object = w.object();
        w.kv_str("jsonrpc", "2.0").comma();
        write_response_id(w, id);
        w.comma().key("error");
        {
            auto error = w.object();
            w.kv_num("code", -32022).comma()
                .kv_str("message", "Unsupported MCP-Protocol-Version header.").comma()
                .key("data");
            {
                auto data = w.object();
                w.kv_str("requested", requested).comma().key("supported");
                {
                    auto supported = w.array();
                    w.str("2026-07-28").comma()
                        .str("2025-11-25").comma()
                        .str("2024-11-05");
                }
            }
        }
    }
    return std::move(w).take();
}

[[nodiscard]] std::optional<ParsedJsonRpcMessage>
parse_jsonrpc_message(const std::string& json_body) {
    simdjson::ondemand::parser parser;
    simdjson::padded_string storage;
    simdjson::ondemand::document doc;
    if (parser.iterate(core::utils::json::padded_view(json_body, storage)).get(doc)
        != simdjson::SUCCESS) {
        return std::nullopt;
    }

    simdjson::ondemand::object root;
    if (doc.get_object().get(root) != simdjson::SUCCESS) return std::nullopt;

    std::string_view jsonrpc;
    if (root["jsonrpc"].get_string().get(jsonrpc) != simdjson::SUCCESS || jsonrpc != "2.0") {
        return std::nullopt;
    }

    ParsedJsonRpcMessage parsed;

    simdjson::ondemand::value id_value;
    if (root["id"].get(id_value) == simdjson::SUCCESS) {
        simdjson::ondemand::json_type id_type;
        if (id_value.type().get(id_type) != simdjson::SUCCESS) return std::nullopt;

        if (id_type == simdjson::ondemand::json_type::number) {
            int64_t id_num = 0;
            if (id_value.get_int64().get(id_num) != simdjson::SUCCESS) return std::nullopt;
            parsed.id.kind = ResponseId::Kind::integer;
            parsed.id.integer_value = id_num;
        } else if (id_type == simdjson::ondemand::json_type::string) {
            std::string_view id_str;
            if (id_value.get_string().get(id_str) != simdjson::SUCCESS) return std::nullopt;
            parsed.id.kind = ResponseId::Kind::string;
            parsed.id.string_value.assign(id_str);
        } else {
            return std::nullopt;
        }
    }

    std::string_view method;
    if (root["method"].get_string().get(method) == simdjson::SUCCESS) {
        parsed.method.assign(method);
        parsed.kind = parsed.id.kind == ResponseId::Kind::none
            ? ParsedJsonRpcMessage::Kind::notification
            : ParsedJsonRpcMessage::Kind::request;
        return parsed;
    }

    simdjson::ondemand::value ignored;
    if (root["result"].get(ignored) == simdjson::SUCCESS
        || root["error"].get(ignored) == simdjson::SUCCESS) {
        parsed.kind = ParsedJsonRpcMessage::Kind::response;
        return parsed;
    }

    return std::nullopt;
}

[[nodiscard]] ParsedMcpClientInfo
extract_mcp_client_info(std::string_view json_body) {
    ParsedMcpClientInfo info;
    simdjson::dom::parser parser;
    simdjson::padded_string padded{std::string(json_body)};
    simdjson::dom::element document;
    if (parser.parse(padded).get(document) != simdjson::SUCCESS) return info;

    simdjson::dom::element client_info;
    if (document["params"]["clientInfo"].get(client_info) != simdjson::SUCCESS) {
        return info;
    }

    std::string_view name;
    if (client_info["name"].get(name) == simdjson::SUCCESS) {
        info.name = std::string(name);
    }
    std::string_view version;
    if (client_info["version"].get(version) == simdjson::SUCCESS) {
        info.version = std::string(version);
    }
    return info;
}

[[nodiscard]] ParsedMcpClientInfo
extract_modern_client_info(std::string_view json_body) {
    ParsedMcpClientInfo info;
    info.name.clear();
    simdjson::dom::parser parser;
    simdjson::padded_string padded{std::string(json_body)};
    simdjson::dom::element document;
    if (parser.parse(padded).get(document) != simdjson::SUCCESS) return info;

    simdjson::dom::element client_info;
    if (document["params"]["_meta"]["io.modelcontextprotocol/clientInfo"]
            .get(client_info) != simdjson::SUCCESS) {
        return info;
    }

    std::string_view name;
    if (client_info["name"].get(name) == simdjson::SUCCESS) {
        info.name = std::string(name);
    }
    std::string_view version;
    if (client_info["version"].get(version) == simdjson::SUCCESS) {
        info.version = std::string(version);
    }
    return info;
}

[[nodiscard]] std::optional<std::string>
extract_initialize_protocol_version(std::string_view response_body) {
    simdjson::ondemand::parser parser;
    simdjson::padded_string padded(response_body);
    simdjson::ondemand::document doc;
    if (parser.iterate(padded).get(doc) != simdjson::SUCCESS) return std::nullopt;

    simdjson::ondemand::object root;
    if (doc.get_object().get(root) != simdjson::SUCCESS) return std::nullopt;

    simdjson::ondemand::object result;
    if (root["result"].get_object().get(result) != simdjson::SUCCESS) return std::nullopt;

    std::string_view version;
    if (result["protocolVersion"].get_string().get(version) != simdjson::SUCCESS) {
        return std::nullopt;
    }
    return std::string(version);
}

[[nodiscard]] std::string response_id_key(const ResponseId& id) {
    switch (id.kind) {
        case ResponseId::Kind::integer:
            return std::format("i:{}", id.integer_value);
        case ResponseId::Kind::string:
            return std::string("s:") + id.string_value;
        case ResponseId::Kind::none:
            return {};
    }
    return {};
}

[[nodiscard]] std::string string_response_id_key(std::string_view id) {
    return std::string("s:") + std::string(id);
}

[[nodiscard]] bool request_needs_authoritative_workspace(const ParsedJsonRpcMessage& parsed) {
    return parsed.kind == ParsedJsonRpcMessage::Kind::request
        && core::mcp::is_workspace_sensitive_request(parsed.method);
}

[[nodiscard]] std::string build_sse_message(std::string_view payload) {
    std::string event;
    event.reserve(payload.size() + 24);
    event += "event: message\n";
    event += "data: ";
    event += payload;
    event += "\n\n";
    return event;
}

[[nodiscard]] std::optional<std::string> parse_origin_host(std::string_view origin) {
    // Strictly allow only http(s) origins. Reject opaque/special origins.
    const auto lower = core::utils::str::to_lower_ascii_copy(origin);
    std::size_t pos = std::string_view::npos;
    if (lower.starts_with("http://")) {
        pos = 7;
    } else if (lower.starts_with("https://")) {
        pos = 8;
    } else {
        return std::nullopt;
    }

    std::string_view rest = origin.substr(pos);
    if (rest.empty()) return std::nullopt;

    // Reject userinfo section.
    const std::size_t at = rest.find('@');
    const std::size_t slash = rest.find('/');
    if (at != std::string_view::npos
        && (slash == std::string_view::npos || at < slash)) {
        return std::nullopt;
    }

    const std::size_t authority_end = rest.find('/');
    std::string_view authority = (authority_end == std::string_view::npos)
        ? rest
        : rest.substr(0, authority_end);
    if (authority.empty()) return std::nullopt;

    // IPv6 literal
    if (authority.front() == '[') {
        const std::size_t end = authority.find(']');
        if (end == std::string_view::npos) return std::nullopt;
        return core::utils::str::to_lower_ascii_copy(authority.substr(0, end + 1));
    }

    const std::size_t colon = authority.find(':');
    if (colon == std::string_view::npos) {
        return core::utils::str::to_lower_ascii_copy(authority);
    }
    return core::utils::str::to_lower_ascii_copy(authority.substr(0, colon));
}

[[nodiscard]] bool is_loopback_host(std::string_view host) {
    const auto lower = core::utils::str::to_lower_ascii_copy(host);
    return lower == "localhost"
        || lower == "127.0.0.1"
        || lower == "::1"
        || lower == "[::1]";
}

[[nodiscard]] bool is_origin_allowed(const httplib::Request& req,
                                     std::string_view listen_host) {
    if (!req.has_header("Origin")) return true;

    const std::string origin = req.get_header_value("Origin");
    const auto origin_host = parse_origin_host(origin);
    if (!origin_host.has_value()) return false;
    if (is_loopback_host(*origin_host)) return true;

    const auto bind_host = core::utils::str::to_lower_ascii_copy(listen_host);
    if (bind_host != "0.0.0.0" && bind_host != "::" && !bind_host.empty()) {
        return *origin_host == bind_host;
    }
    return false;
}

[[nodiscard]] std::optional<std::string>
extract_request_id_for_replay(std::string_view json_body) {
    simdjson::ondemand::parser parser;
    simdjson::padded_string padded(json_body);
    simdjson::ondemand::document doc;
    if (parser.iterate(padded).get(doc) != simdjson::SUCCESS) return std::nullopt;

    simdjson::ondemand::object root;
    if (doc.get_object().get(root) != simdjson::SUCCESS) return std::nullopt;

    simdjson::ondemand::value id_value;
    if (root["id"].get(id_value) != simdjson::SUCCESS) return std::nullopt;

    simdjson::ondemand::json_type id_type;
    if (id_value.type().get(id_type) != simdjson::SUCCESS) return std::nullopt;

    if (id_type == simdjson::ondemand::json_type::number) {
        int64_t id_num = 0;
        if (id_value.get_int64().get(id_num) != simdjson::SUCCESS) return std::nullopt;
        return std::format("i:{}", id_num);
    }
    if (id_type == simdjson::ondemand::json_type::string) {
        std::string_view id_str;
        if (id_value.get_string().get(id_str) != simdjson::SUCCESS) return std::nullopt;
        return std::string("s:") + std::string(id_str);
    }
    return std::nullopt;
}

[[nodiscard]] uint64_t fnv1a64(std::string_view value) {
    uint64_t hash = 1469598103934665603ULL;
    for (const unsigned char ch : value) {
        hash ^= static_cast<uint64_t>(ch);
        hash *= 1099511628211ULL;
    }
    return hash;
}

[[nodiscard]] std::optional<std::string> build_replay_key(const httplib::Request& req) {
    const auto request_id = extract_request_id_for_replay(req.body);
    if (!request_id.has_value()) return std::nullopt;

    if (!req.has_header("MCP-Session-Id")) return std::nullopt;
    const std::string session_id = req.get_header_value("MCP-Session-Id");
    if (session_id.empty()) return std::nullopt;

    const std::string session_key = detail::RequestReplayCache::session_token(session_id);

    const uint64_t h1 = fnv1a64(req.body);
    const uint64_t h2 = static_cast<uint64_t>(std::hash<std::string_view>{}(req.body));
    return std::format(
        "{}|{}|{:016x}{:016x}|{:08x}",
        session_key,
        *request_id,
        h1,
        h2,
        static_cast<unsigned>(req.body.size()));
}

[[nodiscard]] bool has_required_accept_header(const httplib::Request& req) {
    if (!req.has_header("Accept")) return false;

    const std::string accept = core::utils::str::to_lower_ascii_copy(req.get_header_value("Accept"));
    return accept.find("application/json") != std::string::npos
        && accept.find("text/event-stream") != std::string::npos;
}

[[nodiscard]] bool has_supported_protocol_header(const httplib::Request& req) {
    if (!req.has_header("MCP-Protocol-Version")) return true;
    const std::string version = req.get_header_value("MCP-Protocol-Version");
    return version == "2024-11-05"
        || version == "2025-11-25"
        || version == "2026-07-28";
}

[[nodiscard]] std::optional<std::string> decode_mcp_header_value(std::string_view value) {
    constexpr std::string_view prefix = "=?base64?";
    constexpr std::string_view suffix = "?=";
    if (!value.starts_with(prefix) || !value.ends_with(suffix)) {
        return std::string(value);
    }
    return core::utils::Base64::decode(
        value.substr(prefix.size(), value.size() - prefix.size() - suffix.size()));
}

[[nodiscard]] std::optional<std::string> modern_request_name(
    std::string_view body,
    std::string_view method) {
    const std::string_view field = method == "resources/read" ? "uri"
        : (method == "tasks/get" || method == "tasks/update" || method == "tasks/cancel")
            ? "taskId"
            : (method == "tools/call" || method == "prompts/get") ? "name" : "";
    if (field.empty()) return std::string{};

    simdjson::dom::parser parser;
    simdjson::padded_string padded{std::string(body)};
    simdjson::dom::element document;
    std::string_view value;
    if (parser.parse(padded).get(document) != simdjson::SUCCESS
        || document["params"][field].get(value) != simdjson::SUCCESS) {
        return std::nullopt;
    }
    return std::string(value);
}

[[nodiscard]] std::optional<std::string> validate_modern_request(
    const httplib::Request& req,
    const ParsedJsonRpcMessage& parsed) {
    if (!req.has_header("Mcp-Method")
        || req.get_header_value("Mcp-Method") != parsed.method) {
        return "Mcp-Method header does not match the JSON-RPC method.";
    }

    simdjson::dom::parser parser;
    simdjson::padded_string padded{req.body};
    simdjson::dom::element document;
    std::string_view body_version;
    if (parser.parse(padded).get(document) != simdjson::SUCCESS
        || document["params"]["_meta"]["io.modelcontextprotocol/protocolVersion"]
                .get(body_version) != simdjson::SUCCESS
        || body_version != "2026-07-28") {
        return "MCP-Protocol-Version header does not match request _meta.";
    }

    const auto expected_name = modern_request_name(req.body, parsed.method);
    if (!expected_name.has_value()) {
        return "Request is missing the field required for Mcp-Name.";
    }
    if (expected_name->empty()) return std::nullopt;
    if (!req.has_header("Mcp-Name")) return "Missing required Mcp-Name header.";
    const auto actual_name = decode_mcp_header_value(req.get_header_value("Mcp-Name"));
    if (!actual_name.has_value() || *actual_name != *expected_name) {
        return "Mcp-Name header does not match the JSON-RPC request.";
    }
    return std::nullopt;
}

[[nodiscard]] bool has_modern_client_capabilities(std::string_view body) {
    simdjson::dom::parser parser;
    simdjson::padded_string padded{std::string(body)};
    simdjson::dom::element document;
    simdjson::dom::object capabilities;
    return parser.parse(padded).get(document) == simdjson::SUCCESS
        && document["params"]["_meta"]["io.modelcontextprotocol/clientCapabilities"]
               .get(capabilities) == simdjson::SUCCESS;
}

/// Everything a session owns outside g_http_sessions. Shared by DELETE,
/// idle expiry and capacity eviction.
void release_http_session_resources(std::string_view session_id) {
    core::mcp::RemoteActivityHub::get_instance().client_closed(session_id);
    replay_cache().clear_session(session_id);
    core::tools::ToolManager::get_instance().clear_session_state(session_id);
}

[[nodiscard]] std::pair<std::string, std::shared_ptr<HttpSessionState>>
create_http_session(std::string protocol_version) {
    static std::random_device rd;
    static constexpr std::string_view kHex = "0123456789abcdef";

    std::string evicted_id;
    std::shared_ptr<HttpSessionState> evicted;
    std::pair<std::string, std::shared_ptr<HttpSessionState>> created;
    {
        std::lock_guard<std::mutex> lock(g_http_sessions_mutex);
        for (;;) {
            std::array<unsigned char, 16> bytes{};
            for (auto& byte : bytes) {
                byte = static_cast<unsigned char>(rd());
            }

            std::string session_id;
            session_id.reserve(bytes.size() * 2);
            for (const unsigned char byte : bytes) {
                session_id.push_back(kHex[byte >> 4]);
                session_id.push_back(kHex[byte & 0x0f]);
            }

            if (g_http_sessions.contains(session_id)) continue;

            auto state = std::make_shared<HttpSessionState>();
            state->protocol_version = std::move(protocol_version);
            g_http_sessions.emplace(session_id, state);
            created = {std::move(session_id), std::move(state)};
            break;
        }

        if (g_http_sessions.size() > kMaxHttpSessions) {
            // Evict the least recently used idle session. When every session
            // is busy the map briefly exceeds the cap instead.
            auto victim = g_http_sessions.end();
            for (auto it = g_http_sessions.begin(); it != g_http_sessions.end(); ++it) {
                if (it->second == created.second || it->second.use_count() != 1) continue;
                if (victim == g_http_sessions.end()
                    || it->second->last_used.load() < victim->second->last_used.load()) {
                    victim = it;
                }
            }
            if (victim != g_http_sessions.end()) {
                evicted_id = victim->first;
                evicted = std::move(victim->second);
                g_http_sessions.erase(victim);
            }
        }
    }
    g_http_sessions_cv.notify_all();
    if (evicted) release_http_session_resources(evicted_id);
    return created;
}

[[nodiscard]] std::shared_ptr<HttpSessionState> find_http_session(std::string_view session_id) {
    std::lock_guard<std::mutex> lock(g_http_sessions_mutex);
    auto it = g_http_sessions.find(std::string(session_id));
    if (it == g_http_sessions.end()) return {};
    return it->second;
}

[[nodiscard]] bool erase_http_session(std::string_view session_id) {
    std::lock_guard<std::mutex> lock(g_http_sessions_mutex);
    return g_http_sessions.erase(std::string(session_id)) > 0;
}

void clear_http_sessions() {
    std::lock_guard<std::mutex> lock(g_http_sessions_mutex);
    g_http_sessions.clear();
}

/// Guarded by g_http_sessions_mutex.
bool g_http_session_reaper_stop = false;

/// Retires sessions idle for kHttpSessionIdleTimeout, shells idle for
/// kSessionShellIdleTimeout and expired replay responses. Sleeps without
/// waking while no session exists (replay entries belong to sessions).
void run_http_session_reaper(core::tools::shell::ShellSessions& shells) {
    std::unique_lock<std::mutex> lock(g_http_sessions_mutex);
    while (!g_http_session_reaper_stop) {
        const auto now = std::chrono::steady_clock::now();
        std::vector<std::pair<std::string, std::shared_ptr<HttpSessionState>>> expired;
        std::vector<std::string> live_session_ids;
        live_session_ids.reserve(g_http_sessions.size());
        for (auto it = g_http_sessions.begin(); it != g_http_sessions.end();) {
            if (it->second.use_count() == 1
                && now - it->second->last_used.load() >= kHttpSessionIdleTimeout) {
                expired.emplace_back(it->first, std::move(it->second));
                it = g_http_sessions.erase(it);
            } else {
                live_session_ids.push_back(it->first);
                ++it;
            }
        }
        lock.unlock();

        for (const auto& [session_id, session] : expired) {
            release_http_session_resources(session_id);
        }
        expired.clear();
        replay_cache().prune_expired();
        const auto next_shell_deadline = shells.reap_idle(
            live_session_ids, kSessionShellIdleTimeout);

        lock.lock();
        if (g_http_session_reaper_stop) break;
        if (g_http_sessions.empty()) {
            g_http_sessions_cv.wait(lock);
            continue;
        }
        auto wake_at = std::chrono::steady_clock::now() + kSessionReaperMaxSleep;
        if (next_shell_deadline.has_value()) {
            // A shell whose deadline passed while it was busy is retried later
            // instead of spinning.
            wake_at = std::min(
                wake_at,
                std::max(*next_shell_deadline, now + std::chrono::seconds{1}));
        }
        g_http_sessions_cv.wait_until(lock, wake_at);
    }
}

/// Owns the reaper thread for the lifetime of one daemon run.
class HttpSessionReaperThread {
public:
    explicit HttpSessionReaperThread(std::shared_ptr<core::tools::shell::ShellSessions> shells) {
        {
            std::lock_guard<std::mutex> lock(g_http_sessions_mutex);
            g_http_session_reaper_stop = false;
        }
        thread_ = std::thread([shells = std::move(shells)] { run_http_session_reaper(*shells); });
    }

    HttpSessionReaperThread(const HttpSessionReaperThread&) = delete;
    HttpSessionReaperThread& operator=(const HttpSessionReaperThread&) = delete;

    ~HttpSessionReaperThread() {
        {
            std::lock_guard<std::mutex> lock(g_http_sessions_mutex);
            g_http_session_reaper_stop = true;
        }
        g_http_sessions_cv.notify_all();
        thread_.join();
    }

private:
    std::thread thread_;
};

[[nodiscard]] bool consume_tool_call_budget(HttpSessionState& session) {
    const auto now = std::chrono::steady_clock::now();
    while (!session.recent_tool_calls.empty()
           && now - session.recent_tool_calls.front() > kToolRateWindow) {
        session.recent_tool_calls.pop_front();
    }
    if (session.recent_tool_calls.size() >= kMaxToolCallsPerWindow) {
        return false;
    }
    session.recent_tool_calls.push_back(now);
    return true;
}

void mark_session_workspace_dirty(HttpSessionState& session) {
    session.roots_dirty = true;
    session.cached_workspace.reset();
    session.roots_cv.notify_all();
}

void apply_session_workspace(HttpSessionState& session,
                             core::workspace::WorkspaceSnapshot snapshot) {
    snapshot.version = ++session.workspace_version;
    session.cached_workspace = std::move(snapshot);
    session.roots_dirty = false;
    session.roots_refresh_in_progress = false;
    session.roots_cv.notify_all();
}

void fail_session_workspace_refresh(HttpSessionState& session) {
    session.cached_workspace.reset();
    session.roots_dirty = true;
    session.roots_refresh_in_progress = false;
    session.roots_cv.notify_all();
}

[[nodiscard]] std::shared_ptr<PendingServerResponse>
register_pending_server_response(HttpSessionState& session,
                                 std::string request_id) {
    auto pending = std::make_shared<PendingServerResponse>();
    session.pending_server_responses.emplace(
        string_response_id_key(request_id),
        pending);
    return pending;
}

[[nodiscard]] std::shared_ptr<PendingServerResponse>
take_pending_server_response(HttpSessionState& session,
                             std::string_view response_id) {
    auto it = session.pending_server_responses.find(std::string(response_id));
    if (it == session.pending_server_responses.end()) {
        return {};
    }

    auto pending = it->second;
    session.pending_server_responses.erase(it);
    return pending;
}

[[nodiscard]] detail::McpDispatchResult dispatch_mcp_payload(
    const std::string& body,
    const std::optional<core::workspace::WorkspaceSnapshot>& workspace_override,
    std::string_view session_id,
    core::mcp::McpProtocolMode mode = core::mcp::McpProtocolMode::legacy,
    const std::function<bool()>& cancellation_requested = {}) {
    detail::McpDispatchResult result;
    const auto snapshot = workspace_override.value_or(
        core::workspace::Workspace::get_instance().remote_snapshot());
    auto session_context = core::context::make_session_context(
        snapshot,
        core::context::SessionTransport::mcp_http,
        std::string(session_id));
    session_context.steering_policy = g_steering_policy;

    result.body = core::mcp::McpDispatcher::get_instance().dispatch(
        body, session_context, mode, cancellation_requested);
    if (result.body.empty()) {
        result.status = 202;
        return result;
    }
    if (result.body.starts_with(kJsonRpcParseErrorPrefix)
        || result.body.starts_with(kJsonRpcInvalidRequestPrefix)) {
        result.status = 400;
    }
    return result;
}

/// Bodies up to this size are handed to httplib, which copies them next to
/// the headers to save a write; larger ones are streamed from where they are.
constexpr std::size_t kMaxCopiedResponseBytes = 64 * 1024;

void write_mcp_result(httplib::Response& res, detail::SharedDispatchResult result) {
    res.status = result->status;
    if (result->body.empty()) return;
    if (result->body.size() <= kMaxCopiedResponseBytes) {
        res.set_content(result->body, "application/json");
        return;
    }
    const std::size_t size = result->body.size();
    res.set_content_provider(
        size,
        "application/json",
        [result = std::move(result)](std::size_t offset, std::size_t length, httplib::DataSink& sink) {
            return sink.write(result->body.data() + offset, length);
        });
}

// Takes the result by value so the body, which can be megabytes, is moved
// into the response rather than copied.
void write_mcp_result(httplib::Response& res, detail::McpDispatchResult result) {
    if (result.body.size() <= kMaxCopiedResponseBytes) {
        res.status = result.status;
        if (!result.body.empty()) {
            res.set_content(std::move(result.body), "application/json");
        }
        return;
    }
    write_mcp_result(res, std::make_shared<const detail::McpDispatchResult>(std::move(result)));
}

void set_cors_headers(const httplib::Request& req, httplib::Response& res) {
    res.set_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS, DELETE");
    const std::string allowed_headers = req.has_header("Access-Control-Request-Headers")
        ? req.get_header_value("Access-Control-Request-Headers")
        : "Content-Type, Accept, Authorization, MCP-Protocol-Version, MCP-Session-Id, "
          "Mcp-Method, Mcp-Name, Last-Event-ID";
    res.set_header("Access-Control-Allow-Headers", allowed_headers);
    res.set_header("Access-Control-Expose-Headers", "MCP-Session-Id");
    res.set_header("Access-Control-Max-Age", "86400");
    res.set_header("Vary", "Origin");
    if (req.has_header("Origin")) {
        res.set_header("Access-Control-Allow-Origin", req.get_header_value("Origin"));
    }
}

[[nodiscard]] bool enforce_origin_policy(const httplib::Request& req,
                                         httplib::Response& res,
                                         std::string_view listen_host) {
    if (is_origin_allowed(req, listen_host)) return true;

    res.status = 403;
    res.set_content(
        R"({"jsonrpc":"2.0","error":{"code":-32001,"message":"Forbidden origin"},"id":null})",
        "application/json");
    return false;
}

[[nodiscard]] bool enforce_mcp_authorization(const httplib::Request& req,
                                             httplib::Response& res) {
    const std::string token = configured_mcp_bearer_token();
    if (has_valid_mcp_authorization(req, token)) return true;

    res.status = 401;
    res.set_header("WWW-Authenticate", R"(Bearer realm="filo-mcp")");
    res.set_content(
        R"({"jsonrpc":"2.0","error":{"code":-32001,"message":"Unauthorized MCP request"},"id":null})",
        "application/json");
    return false;
}

void handle_daemon_exception(const httplib::Request& /*req*/,
                             httplib::Response& res,
                             std::exception_ptr ep) {
    std::string message = "Unknown internal server error";
    try {
        if (ep) std::rethrow_exception(ep);
    } catch (const std::exception& e) {
        message = e.what();
    }
    core::logging::error("Daemon request handler exception: {}", message);
    res.status = 500;
    res.set_content(
        std::format(
            R"({{"error":"Internal server error: {}"}})",
            core::utils::escape_json_string(message)),
        "application/json");
}

void handle_ping(const httplib::Request&, httplib::Response& res) {
    res.set_content(R"({"status":"ok","message":"Filo daemon is running."})",
                    "application/json");
}

void handle_mcp_options(const std::string& host,
                        const httplib::Request& req,
                        httplib::Response& res) {
    if (!enforce_origin_policy(req, res, host)) return;
    set_cors_headers(req, res);
    res.status = 204;
}

void handle_mcp_get(const std::string& host,
                    const httplib::Request& req,
                    httplib::Response& res) {
    if (!enforce_origin_policy(req, res, host)) return;
    set_cors_headers(req, res);
    if (!enforce_mcp_authorization(req, res)) return;
    res.status = 405;
    res.set_header("Allow",
                   req.get_header_value("MCP-Protocol-Version") == "2026-07-28"
                       ? "POST, OPTIONS"
                       : "POST, GET, OPTIONS, DELETE");
    res.set_content(R"({"error":"Method Not Allowed — use POST /mcp"})",
                    "application/json");
}

void handle_mcp_delete(const std::string& host,
                       const httplib::Request& req,
                       httplib::Response& res) {
    if (!enforce_origin_policy(req, res, host)) return;
    set_cors_headers(req, res);
    if (!enforce_mcp_authorization(req, res)) return;

    if (req.get_header_value("MCP-Protocol-Version") == "2026-07-28") {
        res.status = 405;
        res.set_header("Allow", "POST, OPTIONS");
        res.set_content(R"({"error":"Method Not Allowed — MCP 2026-07-28 has no protocol sessions"})",
                        "application/json");
        return;
    }

    if (!req.has_header("MCP-Session-Id")) {
        res.status = 400;
        res.set_content(
            R"({"error":"Missing MCP-Session-Id header"})",
            "application/json");
        return;
    }

    const std::string session_id = req.get_header_value("MCP-Session-Id");
    if (session_id.empty()) {
        res.status = 400;
        res.set_content(
            R"({"error":"Empty MCP-Session-Id header"})",
            "application/json");
        return;
    }

    if (!erase_http_session(session_id)) {
        res.status = 404;
        res.set_content(
            R"({"jsonrpc":"2.0","error":{"code":-32001,"message":"Session not found"},"id":null})",
            "application/json");
        return;
    }

    release_http_session_resources(session_id);
    res.status = 204;
}

void handle_mcp_post(const std::string& host,
                     const httplib::Request& req,
                     httplib::Response& res) {
    if (!enforce_origin_policy(req, res, host)) return;
    set_cors_headers(req, res);
    if (!enforce_mcp_authorization(req, res)) return;

    if (req.body.empty()) {
        res.status = 400;
        res.set_content(R"({"error":"Empty request body"})", "application/json");
        return;
    }

    if (!has_required_accept_header(req)) {
        res.status = 406;
        res.set_content(
            R"({"error":"Invalid Accept header. MCP clients must advertise both application/json and text/event-stream."})",
            "application/json");
        return;
    }

    const auto parsed = parse_jsonrpc_message(req.body);


    if (!has_supported_protocol_header(req)) {
        res.status = 400;
        const ResponseId id = parsed.has_value() ? parsed->id : ResponseId{};
        res.set_content(make_unsupported_protocol_error_body(
            id,
            req.get_header_value("MCP-Protocol-Version")),
            "application/json");
        return;
    }

    const bool modern = req.has_header("MCP-Protocol-Version")
        && req.get_header_value("MCP-Protocol-Version") == "2026-07-28";
    if (modern) {
        if (!parsed.has_value()) {
            res.status = 400;
            res.set_content(R"({"jsonrpc":"2.0","error":{"code":-32600,"message":"Invalid Request"},"id":null})",
                            "application/json");
            return;
        }
        if (parsed->kind != ParsedJsonRpcMessage::Kind::request) {
            res.status = 400;
            res.set_content(make_jsonrpc_error_body(
                parsed->id,
                -32600,
                "Invalid Request: MCP 2026-07-28 HTTP accepts JSON-RPC requests only."),
                "application/json");
            return;
        }
        if (const auto validation_error = validate_modern_request(req, *parsed)) {
            res.status = 400;
            res.set_content(make_jsonrpc_error_body(parsed->id, -32020, *validation_error),
                            "application/json");
            return;
        }
        if (!has_modern_client_capabilities(req.body)) {
            res.status = 400;
            res.set_content(make_jsonrpc_error_body(
                parsed->id,
                -32602,
                "Invalid params: missing io.modelcontextprotocol/clientCapabilities metadata."),
                "application/json");
            return;
        }

        // Stateless requests carry identity per request; the activity hub
        // keys them under the empty session id used by dispatch_mcp_payload.
        // clientInfo is optional per request: a request without it must not
        // erase the identity an earlier request reported.
        const auto client_info = extract_modern_client_info(req.body);
        if (!client_info.name.empty()) {
            core::mcp::RemoteActivityHub::get_instance().client_identified(
                {}, client_info.name, client_info.version);
        }

        // In 2026-07-28 a client cancels a request by closing its stream, so
        // a dropped connection stops the tool instead of letting it run to
        // its timeout for a reply nobody will read. A client that only
        // half-closes (shuts down its write side, then waits) cannot be told
        // apart from one that hung up, so its call is cancelled too.
        auto result = dispatch_mcp_payload(
            req.body,
            std::nullopt,
            {},
            core::mcp::McpProtocolMode::stateless,
            [&req] { return req.is_connection_closed(); });
        if (result.body.find(R"("code":-32601)") != std::string::npos) {
            result.status = 404;
        } else if (result.body.find(R"("code":-32021)") != std::string::npos) {
            result.status = 400;
        }
        write_mcp_result(res, std::move(result));
        return;
    }

    std::shared_ptr<HttpSessionState> session;
    // Idle time counts from the end of a session's last request, so it is
    // stamped on the way out as well: otherwise a long tool call would make
    // its session look idle the moment it returned.
    struct TouchSessionOnExit {
        const std::shared_ptr<HttpSessionState>& session;
        ~TouchSessionOnExit() {
            if (session) session->last_used.store(std::chrono::steady_clock::now());
        }
    } touch_session_on_exit{session};
    std::string session_id;
    std::optional<core::workspace::WorkspaceSnapshot> workspace_override;
    bool should_refresh_roots = false;

    if (parsed.has_value()) {
        const bool has_session_header = req.has_header("MCP-Session-Id");
        if (!has_session_header) {
            if (parsed->kind != ParsedJsonRpcMessage::Kind::request
                || parsed->method != "initialize") {
                res.status = 400;
                res.set_content(
                    make_jsonrpc_error_body(parsed->id, -32002,
                                            "Missing MCP-Session-Id header. Send initialize first."),
                    "application/json");
                return;
            }

            auto init_result = dispatch_mcp_payload(req.body, std::nullopt, {});
            if (init_result.status == 200 && !init_result.body.empty()) {
                if (auto version = extract_initialize_protocol_version(init_result.body)) {
                    auto [new_session_id, new_session] = create_http_session(std::move(*version));
                    const auto client_info = extract_mcp_client_info(req.body);
                    const auto roots_capability =
                        core::mcp::extract_roots_capability_from_initialize(req.body);
                    {
                        std::lock_guard<std::mutex> lock(new_session->mutex);
                        new_session->client_supports_roots = roots_capability.supported;
                        new_session->client_supports_roots_list_changed =
                            roots_capability.list_changed;
                        new_session->roots_dirty = roots_capability.supported;
                    }
                    core::mcp::RemoteActivityHub::get_instance().client_initialized(
                        new_session_id,
                        client_info.name,
                        client_info.version);
                    res.set_header("MCP-Session-Id", new_session_id);
                }
            }
            write_mcp_result(res, std::move(init_result));
            return;
        }

        session_id = req.get_header_value("MCP-Session-Id");
        if (session_id.empty()) {
            res.status = 400;
            res.set_content(
                make_jsonrpc_error_body(parsed->id, -32002, "Empty MCP-Session-Id header"),
                "application/json");
            return;
        }

        session = find_http_session(session_id);
        if (!session) {
            res.status = 404;
            res.set_content(
                make_jsonrpc_error_body(parsed->id, -32001, "Session not found"),
                "application/json");
            return;
        }
        core::mcp::RemoteActivityHub::get_instance().client_seen(session_id);

        if (parsed->kind == ParsedJsonRpcMessage::Kind::request
            && parsed->method == "initialize") {
            res.status = 400;
            res.set_content(
                make_jsonrpc_error_body(parsed->id, -32600,
                                        "Initialize requests must not include MCP-Session-Id"),
                "application/json");
            return;
        }

        if (parsed->kind == ParsedJsonRpcMessage::Kind::response) {
            std::shared_ptr<PendingServerResponse> pending;
            {
                std::lock_guard<std::mutex> lock(session->mutex);
                pending = take_pending_server_response(*session, response_id_key(parsed->id));
            }

            if (pending) {
                try {
                    pending->promise.set_value(req.body);
                } catch (...) {
                }
            }
            res.status = 202;
            return;
        }

        {
            std::unique_lock<std::mutex> lock(session->mutex);
            session->last_used = std::chrono::steady_clock::now();

            if (req.has_header("MCP-Protocol-Version")) {
                const std::string version = req.get_header_value("MCP-Protocol-Version");
                if (version != session->protocol_version) {
                    res.status = 400;
                    res.set_content(
                        make_jsonrpc_error_body(
                            parsed->id,
                            -32002,
                            std::format("MCP-Protocol-Version mismatch. Expected {}.",
                                        session->protocol_version)),
                        "application/json");
                    return;
                }
            }

            if (parsed->kind == ParsedJsonRpcMessage::Kind::notification
                && parsed->method == "notifications/roots/list_changed") {
                mark_session_workspace_dirty(*session);
                lock.unlock();
                core::tools::ToolManager::get_instance().clear_session_state(session_id);
                lock.lock();
            }

            if (!session->client_ready) {
                if (parsed->kind == ParsedJsonRpcMessage::Kind::notification
                    && parsed->method == "notifications/initialized") {
                    session->client_ready = true;
                    core::mcp::RemoteActivityHub::get_instance().client_ready(session_id);
                } else if (!(parsed->kind == ParsedJsonRpcMessage::Kind::request
                             && parsed->method == "ping")) {
                    res.status = 400;
                    res.set_content(
                        make_jsonrpc_error_body(
                            parsed->id,
                            -32002,
                            "Session not ready. Send notifications/initialized first."),
                        "application/json");
                    return;
                }
            }

            if (parsed->kind == ParsedJsonRpcMessage::Kind::request
                && parsed->method == "tools/call"
                && !consume_tool_call_budget(*session)) {
                res.status = 429;
                res.set_content(
                    make_jsonrpc_error_body(parsed->id, -32002,
                                            "Tool invocation rate limit exceeded"),
                    "application/json");
                return;
            }

            if (request_needs_authoritative_workspace(*parsed) && session->client_supports_roots) {
                while (session->roots_refresh_in_progress) {
                    session->roots_cv.wait(lock, [&]() {
                        return !session->roots_refresh_in_progress;
                    });
                }

                if (session->cached_workspace.has_value() && !session->roots_dirty) {
                    workspace_override = *session->cached_workspace;
                } else {
                    session->roots_refresh_in_progress = true;
                    should_refresh_roots = true;
                }
            } else if (request_needs_authoritative_workspace(*parsed)
                       && session->cached_workspace.has_value()) {
                workspace_override = *session->cached_workspace;
            }
        }
    }

    const auto replay_key = build_replay_key(req);
    if (!replay_key.has_value()) {
        detail::McpDispatchResult execution_result;
        try {
            execution_result = dispatch_mcp_payload(req.body, workspace_override, session_id);
        } catch (const std::exception& e) {
            execution_result.status = 500;
            execution_result.body = std::format(
                R"({{"error":"Internal server error: {}"}})",
                core::utils::escape_json_string(e.what()));
        } catch (...) {
            execution_result.status = 500;
            execution_result.body = R"({"error":"Internal server error"})";
        }
        write_mcp_result(res, std::move(execution_result));
        return;
    }

    auto decision = replay_cache().begin(*replay_key);
    if (decision.kind == detail::RequestReplayCache::DecisionKind::replay_completed) {
        write_mcp_result(res, std::move(decision.replay_result));
        return;
    }
    if (decision.kind == detail::RequestReplayCache::DecisionKind::wait_inflight) {
        write_mcp_result(res, replay_cache().wait_for(decision.inflight));
        return;
    }

    if (should_refresh_roots && session) {
        std::string roots_request_id;
        std::shared_ptr<PendingServerResponse> pending_roots_response;
        std::uint64_t next_workspace_version = 0;
        {
            std::lock_guard<std::mutex> lock(session->mutex);
            roots_request_id = std::format("roots-{}", session->next_server_request_id++);
            pending_roots_response = register_pending_server_response(*session, roots_request_id);
            next_workspace_version = session->workspace_version + 1;
        }

        const ResponseId request_id = parsed->id;
        const std::string roots_request_body =
            core::mcp::build_roots_list_request_body(roots_request_id);
        const std::string original_request_body = req.body;
        const std::string replay_key_value = *replay_key;
        auto inflight = decision.inflight;
        auto session_ptr = session;

        res.status = 200;
        res.set_chunked_content_provider(
            "text/event-stream",
            [session_ptr,
             session_id,
             request_id,
             roots_request_id,
             roots_request_body,
             original_request_body,
             pending_roots_response,
             next_workspace_version,
             replay_key_value,
             inflight,
             sent = false](size_t, httplib::DataSink& sink) mutable -> bool {
                if (sent) {
                    return true;
                }
                sent = true;

                auto finish_and_stream =
                    [&](detail::McpDispatchResult result, bool cache_result) -> bool {
                        // This runs after the handler returned; see
                        // TouchSessionOnExit.
                        session_ptr->last_used.store(std::chrono::steady_clock::now());
                        const std::string payload = build_sse_message(result.body);
                        const bool wrote = sink.write(payload.data(), payload.size());
                        sink.done();
                        replay_cache().finish(
                            replay_key_value, inflight, std::move(result), cache_result);
                        return wrote;
                    };

                const std::string roots_request_event = build_sse_message(roots_request_body);
                if (!sink.write(roots_request_event.data(), roots_request_event.size())) {
                    {
                        std::lock_guard<std::mutex> lock(session_ptr->mutex);
                        session_ptr->pending_server_responses.erase(
                            string_response_id_key(roots_request_id));
                        fail_session_workspace_refresh(*session_ptr);
                    }
                    detail::McpDispatchResult error_result{
                        .status = 200,
                        .body = make_jsonrpc_error_body(
                            request_id,
                            -32603,
                            "Failed to stream roots/list request to client"),
                    };
                    replay_cache().finish(replay_key_value, inflight, std::move(error_result), false);
                    return false;
                }

                try {
                    if (pending_roots_response->future.wait_for(std::chrono::seconds{15})
                        != std::future_status::ready) {
                        // Roots are an optimisation, not a precondition: the server
                        // already has a configured workspace. Failing the call here
                        // made every tools/call depend on a client round trip, so a
                        // client that answers slowly (or not at all) could never use
                        // any tool. Degrade to the known workspace instead.
                        std::optional<core::workspace::WorkspaceSnapshot> fallback_workspace;
                        {
                            std::lock_guard<std::mutex> lock(session_ptr->mutex);
                            session_ptr->pending_server_responses.erase(
                                string_response_id_key(roots_request_id));
                            fail_session_workspace_refresh(*session_ptr);
                            fallback_workspace = session_ptr->cached_workspace;
                        }
                        const auto fallback_result = dispatch_mcp_payload(
                            original_request_body,
                            fallback_workspace,
                            session_id);
                        return finish_and_stream(fallback_result, false);
                    }

                    std::string roots_response_body = pending_roots_response->future.get();
                    std::string roots_error;
                    auto snapshot = core::mcp::parse_roots_list_response(
                        roots_response_body,
                        roots_request_id,
                        next_workspace_version,
                        roots_error);
                    if (!snapshot.has_value()) {
                        {
                            std::lock_guard<std::mutex> lock(session_ptr->mutex);
                            fail_session_workspace_refresh(*session_ptr);
                        }
                        core::tools::ToolManager::get_instance().clear_session_state(session_id);
                        detail::McpDispatchResult invalid_roots_result{
                            .status = 200,
                            .body = make_jsonrpc_error_body(
                                request_id,
                                -32002,
                                roots_error),
                        };
                        return finish_and_stream(invalid_roots_result, false);
                    }

                    bool clear_shell = false;
                    std::optional<core::workspace::WorkspaceSnapshot> resolved_workspace;
                    {
                        std::lock_guard<std::mutex> lock(session_ptr->mutex);
                        clear_shell = !session_ptr->cached_workspace.has_value()
                            || session_ptr->cached_workspace->primary != snapshot->primary
                            || session_ptr->cached_workspace->additional != snapshot->additional
                            || session_ptr->cached_workspace->enforce != snapshot->enforce;
                        apply_session_workspace(*session_ptr, *snapshot);
                        resolved_workspace = session_ptr->cached_workspace;
                    }

                    if (clear_shell) {
                        core::tools::ToolManager::get_instance().clear_session_state(session_id);
                    }

                    auto final_result = dispatch_mcp_payload(
                        original_request_body,
                        resolved_workspace,
                        session_id);
                    const bool cacheable =
                        final_result.status == 200 || final_result.status == 202;
                    return finish_and_stream(std::move(final_result), cacheable);
                } catch (const std::exception& e) {
                    {
                        std::lock_guard<std::mutex> lock(session_ptr->mutex);
                        fail_session_workspace_refresh(*session_ptr);
                    }
                    core::tools::ToolManager::get_instance().clear_session_state(session_id);
                    detail::McpDispatchResult error_result{
                        .status = 200,
                        .body = make_jsonrpc_error_body(
                            request_id,
                            -32603,
                            std::format("Failed to refresh workspace roots: {}",
                                        e.what())),
                    };
                    return finish_and_stream(error_result, false);
                } catch (...) {
                    {
                        std::lock_guard<std::mutex> lock(session_ptr->mutex);
                        fail_session_workspace_refresh(*session_ptr);
                    }
                    core::tools::ToolManager::get_instance().clear_session_state(session_id);
                    detail::McpDispatchResult error_result{
                        .status = 200,
                        .body = make_jsonrpc_error_body(
                            request_id,
                            -32603,
                            "Failed to refresh workspace roots"),
                    };
                    return finish_and_stream(error_result, false);
                }
            });
        return;
    }

    detail::McpDispatchResult execution_result;
    try {
        execution_result = dispatch_mcp_payload(req.body, workspace_override, session_id);
    } catch (const std::exception& e) {
        execution_result.status = 500;
        execution_result.body = std::format(
            R"({{"error":"Internal server error: {}"}})",
            core::utils::escape_json_string(e.what()));
    } catch (...) {
        execution_result.status = 500;
        execution_result.body = R"({"error":"Internal server error"})";
    }

    const bool cache_result = execution_result.status == 200 || execution_result.status == 202;
    write_mcp_result(res, replay_cache().finish(
        *replay_key, decision.inflight, std::move(execution_result), cache_result));
}

void handle_api_chat(
    const httplib::Request& req,
    httplib::Response& res,
    const std::shared_ptr<core::memory::MemorySystem>& memory_system,
    const std::shared_ptr<core::scm::WorkspaceLeaseRegistry>&
        workspace_leases) {
    simdjson::ondemand::parser parser;
    simdjson::padded_string padded_body(req.body);
    simdjson::ondemand::document doc;

    if (parser.iterate(padded_body).get(doc) != simdjson::SUCCESS) {
        res.status = 400;
        res.set_content(R"({"error":"Invalid JSON"})", "application/json");
        return;
    }

    std::string_view prompt;
    if (doc["prompt"].get_string().get(prompt) != simdjson::SUCCESS) {
        res.status = 400;
        res.set_content(R"({"error":"Missing 'prompt' field"})", "application/json");
        return;
    }

    auto& config_manager = core::config::ConfigManager::get_instance();
    const auto& config = config_manager.get_config();
    auto& provider_manager = core::llm::ProviderManager::get_instance();

    std::shared_ptr<core::llm::LLMProvider> llm_provider;
    try {
        llm_provider = provider_manager.get_provider(config.default_provider);
    } catch (const std::exception& e) {
        res.status = 500;
        std::string body = std::format(
            R"({{"error":"Failed to initialize default provider: {}"}})",
            core::utils::escape_json_string(e.what()));
        res.set_content(body, "application/json");
        return;
    }

    auto& tool_manager = core::tools::ToolManager::get_instance();
    auto agent_session_context = core::context::make_session_context(
        core::workspace::Workspace::get_instance().snapshot(),
        core::context::SessionTransport::unspecified,
        core::session::SessionStore::generate_id());
    agent_session_context.steering_policy = g_steering_policy;
    auto agent = std::make_shared<core::agent::Agent>(
        llm_provider,
        tool_manager,
        std::move(agent_session_context),
        core::agent::ToolResultStore::default_root(),
        std::shared_ptr<core::power::SleepInhibitor>{},
        std::shared_ptr<core::session::SessionStatsRegistry>{},
        nullptr,
        memory_system,
        workspace_leases);
    agent->set_execution_journal(std::make_shared<core::session::ExecutionJournal>());
    agent->set_active_provider_name(config.default_provider);
    agent->apply_tool_setting(config);

    std::string final_response;
    agent->send_message(
        std::string(prompt),
        [&final_response](const std::string& text) { final_response += text; },
        [](const std::string& /*name*/, const std::string& /*args*/) {},
        []() {});

    res.set_content(
        std::format(R"({{"response":"{}"}})", core::utils::escape_json_string(final_response)),
        "application/json");
}

} // namespace

void run_server(int port,
                const std::string& host,
                bool enable_api_gateway,
                bool enable_mcp_http,
                const core::context::SteeringPolicy& steering_policy) {
    g_steering_policy = steering_policy;
    if (enable_mcp_http) {
        core::mcp::RemoteActivityHub::get_instance().server_starting();
    }
    auto svr = std::make_shared<httplib::Server>();
    {
        std::lock_guard<std::mutex> lock(g_server_mutex);
        g_svr = svr;
    }

    auto& config_manager = core::config::ConfigManager::get_instance();
    const auto& config = config_manager.get_config();
    auto& provider_manager = core::llm::ProviderManager::get_instance();

    gateway::ProviderCatalog provider_catalog;
    init_providers(enable_api_gateway ? &provider_catalog : nullptr);

    clear_http_sessions();
    std::optional<HttpSessionReaperThread> session_reaper;
    if (enable_mcp_http) {
        session_reaper.emplace(core::tools::ToolManager::get_instance().shell_sessions());
    }

    // Pre-construct the McpDispatcher singleton so tools are registered once,
    // at startup, before any request arrives.  Concurrent HTTP handler threads
    // only ever READ the ToolManager map — they never write it.
    auto& dispatcher = core::mcp::McpDispatcher::get_instance();
    (void)dispatcher;   // suppress unused-variable warning

    // Local command proxy is expected to be stable under transient disconnects.
    svr->set_tcp_nodelay(true);
    svr->set_read_timeout(std::chrono::seconds{30});
    svr->set_write_timeout(std::chrono::seconds{120});
    svr->set_keep_alive_timeout(20);
    svr->set_keep_alive_max_count(200);
    svr->set_payload_max_length(4 * 1024 * 1024);

    svr->set_exception_handler(handle_daemon_exception);

    // -------------------------------------------------------------------------
    // Health check
    // -------------------------------------------------------------------------
    svr->Get("/ping", handle_ping);

    // -------------------------------------------------------------------------
    // MCP Streamable-HTTP transport
    //
    // Spec §Transport: servers MUST return HTTP 405 for wrong method on /mcp.
    // -------------------------------------------------------------------------

    if (enable_mcp_http) {
        const auto host_copy = std::string(host);
        svr->Options("/mcp", std::bind_front(handle_mcp_options, host_copy));
        svr->Get("/mcp", std::bind_front(handle_mcp_get, host_copy));
        svr->Post("/mcp", std::bind_front(handle_mcp_post, host_copy));
        svr->Delete("/mcp", std::bind_front(handle_mcp_delete, host_copy));
    }

    // Optional API gateway endpoints.
    if (enable_api_gateway) {
        gateway::ApiGateway api_gateway(
            config,
            provider_manager,
            std::move(provider_catalog));
        api_gateway.register_routes(*svr);
    }

    // Legacy local endpoint.
    auto memory_system = core::memory::make_memory_system(
        core::memory::MemoryConfig{.tool_recovery = config.tool_recovery});
    auto workspace_leases =
        std::make_shared<core::scm::WorkspaceLeaseRegistry>();
    svr->Post("/api/chat", [memory_system, workspace_leases](
                               const httplib::Request& req,
                               httplib::Response& res) {
        handle_api_chat(req, res, memory_system, workspace_leases);
    });

    if (!svr->bind_to_port(host, port)) {
        core::logging::error("Filo daemon failed to bind to {}:{}.", host, port);
        if (enable_mcp_http) {
            core::mcp::RemoteActivityHub::get_instance().server_failed(
                std::format("Could not listen on {}:{}.", host, port));
        }
        std::lock_guard<std::mutex> lock(g_server_mutex);
        if (g_svr == svr) g_svr.reset();
        return;
    }

    core::logging::info("Filo daemon listening on {}:{}.", host, port);
    if (enable_mcp_http) {
        core::mcp::RemoteActivityHub::get_instance().server_listening(
            std::format("{}:{}", host, port));
    }
    core::logging::info("Health check : http://{}:{}/ping", host, port);
    if (enable_mcp_http) {
        if (!is_loopback_host(host) && configured_mcp_bearer_token().empty()) {
            core::logging::warn(
                "Filo MCP is listening on non-loopback host '{}' without FILO_MCP_BEARER_TOKEN. "
                "Remote clients can access shell and filesystem tools; set a bearer token or restrict network access.",
                host);
        }
        core::logging::info("MCP endpoint : http://{}:{}/mcp", host, port);
    }
    if (enable_api_gateway) {
        core::logging::info("API gateway endpoints: /v1/models, /v1/chat/completions, /v1/messages");
    }

    const bool listen_ok = svr->listen_after_bind();
    if (!listen_ok) {
        core::logging::error("Filo daemon stopped with a listen error on {}:{}.", host, port);
        if (enable_mcp_http) {
            core::mcp::RemoteActivityHub::get_instance().server_failed(
                std::format("The listener stopped with an error on {}:{}.", host, port));
        }
    } else {
        core::logging::info("Filo daemon stopped.");
        if (enable_mcp_http) {
            core::mcp::RemoteActivityHub::get_instance().server_stopped();
        }
    }

    {
        std::lock_guard<std::mutex> lock(g_server_mutex);
        if (g_svr == svr) g_svr.reset();
    }
}

} // namespace exec::daemon
