#pragma once

#include "ToolDefinition.hpp"
#include "../context/SessionContext.hpp"

#include <memory>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace core::llm {
class LLMProvider;
}
namespace core::session {
class SessionStatsRegistry;
}
namespace core::policy {
class PolicySnapshot;
}
namespace core::changes {
class TurnChangeTracker;
}

namespace core::tools {

/// True when a tool result looks like an error response. All Filo tools
/// return {"error": "..."} on failure, and a denied call is answered so too.
[[nodiscard]] inline bool is_tool_error(std::string_view result) noexcept {
    return result.find("\"error\"") != std::string_view::npos;
}

/**
 * @brief Per-call metadata available to provider-aware tools.
 *
 * Most tools only need a SessionContext and can keep implementing the legacy
 * execute(json, SessionContext) overload. Provider-aware tools, such as web
 * search adapters, can override execute(json, ToolInvocationContext) to inspect
 * the active provider/model and tool-call id without coupling to Agent internals.
 */
struct ToolInvocationContext {
    core::context::SessionContext session_context;
    std::string tool_call_id{};
    std::string provider_name{};
    std::string model_name{};
    std::shared_ptr<core::llm::LLMProvider> provider{};
    std::function<bool()> cancellation_requested{};
    std::shared_ptr<core::session::SessionStatsRegistry> session_stats{};
    std::shared_ptr<core::changes::TurnChangeTracker> change_tracker{};
    // Optional policy snapshot supplied by trusted host code, never tool input.
    // A null pointer preserves existing behavior: the tool is unconstrained.
    // When present, a tool that reaches the network must authorize every
    // request through it.
    std::shared_ptr<const core::policy::PolicySnapshot> policy{};
};

[[nodiscard]] constexpr bool tool_allows_transport(
    const ToolDefinition& definition,
    core::context::SessionTransport transport) noexcept {
    return !definition.agent_only
        || (transport != core::context::SessionTransport::mcp_stdio
            && transport != core::context::SessionTransport::mcp_http);
}

/**
 * @brief Abstract base class for all filo MCP tools.
 *
 * Every concrete tool must implement two pure-virtual methods:
 *
 *  - @c get_definition() — returns a @c ToolDefinition that the MCP dispatcher
 *    serialises into the @c tools/list response.
 *
 *  - @c execute() — performs the actual work for the supplied
 *    @c SessionContext and returns a JSON string result that is embedded in
 *    the @c tools/call response.
 *
 * ### Tool result contract
 *
 * @c execute() must return a valid JSON object string (@c '{' … @c '}').
 * Success/failure is inferred from top-level MCP-compatible fields:
 *
 * @code{.json}
 * // Success — no top-level error marker
 * {"output": "hello\n", "exit_code": 0}
 *
 * // Failure — top-level "error" field
 * {"error": "file not found: /tmp/x.txt"}
 *
 * // Failure — explicit MCP-style flag is also accepted
 * {"isError": true, "error": "validation failed"}
 * @endcode
 *
 * The MCP dispatcher sets @c tools/call.result.isError using top-level
 * @c isError or @c error. Do not rely on key ordering.
 */
class Tool {
public:
    virtual ~Tool() = default;

    /**
     * @brief Returns the tool's schema and metadata.
     *
     * Read on every request that lists tools (ToolManager::get_all_tools),
     * so a definition may follow configuration, e.g. `read` offers
     * `question` only while a reader model is set. Keep it cheap.
     *
     * @return A @c ToolDefinition describing the tool's name, description,
     *         parameters, and behavioral annotations.
     */
    virtual ToolDefinition get_definition() const = 0;

    /**
     * @brief The contract a call is normalized against when it runs.
     *
     * The advertised definition by default. A tool may accept fields only
     * Filo itself sends (an exec script's translated calls) without offering
     * them to a model; it declares them here.
     */
    virtual ToolDefinition execution_definition() const { return get_definition(); }

    /**
     * @brief Executes the tool with the supplied arguments and session context.
     *
     * @param json_args  A JSON object string containing the arguments passed
     *                   by the LLM/client in the @c tools/call request.
     *                   May be @c "{}" if the client omitted @c arguments.
     * @param context    Per-call execution context. The caller is responsible
     *                   for choosing the authoritative workspace and session
     *                   identity up front and passing it explicitly.
     *
     * @return A JSON object string. On failure, set top-level @c error (or
     *         top-level @c isError=true). See the
     *         class-level documentation for the full contract.
     */
    virtual std::string execute(const std::string& json_args, const core::context::SessionContext& context) = 0;

    /**
     * @brief Executes the tool with full invocation metadata.
     *
     * The default adapter preserves source compatibility for existing tools.
     * New provider-aware tools should override this overload.
     */
    virtual std::string execute(const std::string& json_args,
                                const ToolInvocationContext& invocation) {
        return execute(json_args, invocation.session_context);
    }

    /**
     * @brief Clears per-session state owned by this tool.
     *
     * Stateless tools keep the default no-op. Stateful tools use this hook for
     * explicit lifecycle cleanup instead of hidden process-wide registries.
     */
    virtual void clear_session_state(std::string_view) {}

    /**
     * @brief Re-keys per-session state when a live session changes its id.
     *
     * Called when the same conversation continues under a new session id
     * (compaction rotation, branching), so state the conversation built is
     * carried over instead of being orphaned under the old id.
     */
    virtual void move_session_state(std::string_view /*from*/, std::string_view /*to*/) {}
};

} // namespace core::tools
