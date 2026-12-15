#pragma once

#include "ToolLoading.hpp"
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

/**
 * @brief How a tool's network access can be constrained.
 *
 * This is a capability, not a hint. A tool that declares @c unmediated can
 * reach the network in ways no policy can intercept, so a policy refuses it
 * outright instead of pretending to protect it. Only Filo's own adapters set
 * this value; a remote server's annotations never do.
 */
enum class NetworkMediation {
    /// The tool does not reach the network.
    none,
    /// The tool authorizes every request through the policy before it
    /// performs it, so a decision reaches the actual operation.
    mediated,
    /// The tool may reach the network and cannot be constrained.
    unmediated,
};

/**
 * @brief Describes a single parameter accepted by a tool.
 *
 * Maps directly to one entry in the JSON Schema @c properties object returned
 * by @c tools/list.  The @c type field must be a JSON Schema primitive type
 * token: @c "string", @c "boolean", @c "integer", @c "number", @c "object",
 * or @c "array".
 */
struct ToolParameter {
    std::string name;         ///< Parameter key — must be a valid JSON object key
    std::string type;         ///< JSON Schema type token (e.g. @c "string")
    std::string description = {};  ///< Human-readable description shown to the LLM / UI
    bool        required = false; ///< If true, included in the JSON Schema @c required array
    /// Optional full JSON Schema object for this parameter. If set, serializers
    /// should emit it verbatim and ignore the convenience fields below.
    std::string schema = {};
    /// Raw JSON Schema object for array element type (only meaningful when @c type == "array").
    /// Emitted verbatim as @c "items": <items_schema> in the serialized schema.
    /// Leave empty for untyped arrays or non-array parameters.
    std::string items_schema = {};
};

/**
 * @brief Behavioral hints advertised to MCP clients via the @c annotations field.
 *
 * These flags correspond to the optional @c annotations object in the MCP
 * 2025-11-25 specification (section §Tools).  Clients such as Lampo can use
 * them to render appropriate UI affordances — e.g. a destructive badge, a
 * read-safe icon, or an idempotent retry button — without executing the tool
 * first.
 *
 * All hints default to @c false.  Only set a hint to @c true when you are
 * confident the property holds for @em every invocation of the tool.
 */
struct ToolAnnotations {
    /// Tool never writes to disk, never executes processes, and never modifies
    /// any external state.  Safe to call without user confirmation.
    bool read_only_hint = false;

    /// Tool may irreversibly delete or overwrite data.  Clients should surface
    /// a confirmation prompt or highlight the action in their UI.
    bool destructive_hint = false;

    /// Calling the tool multiple times with identical arguments produces the
    /// same observable result.  Safe for clients to retry on transient failure.
    bool idempotent_hint = false;

    /// Tool reaches outside the local filesystem — e.g. network calls, spawns
    /// arbitrary processes, or interacts with external services.
    bool open_world_hint = false;
};

/**
 * @brief Complete descriptor for one tool, returned by @c Tool::get_definition().
 *
 * The dispatcher serialises this struct into the JSON Schema object emitted by
 * @c tools/list.  Fields map to the MCP 2025-11-25 tool object as follows:
 *
 * | C++ field    | MCP field      | Required |
 * |--------------|----------------|----------|
 * | name         | name           | yes      |
 * | title        | title          | no       |
 * | description  | description    | no       |
 * | parameters   | inputSchema    | yes      |
 * | input_schema | inputSchema    | no       |
 * | output_schema| outputSchema   | no       |
 * | annotations  | annotations    | no       |
 * | primary_argument | _meta["app.lampo/primaryArgument"] | no |
 *
 * @note If @c input_schema is empty, serializers construct @c inputSchema from
 *       @c parameters. Tools with complex nested arguments may provide a raw
 *       @c input_schema instead. @c output_schema describes the successful
 *       structure returned in @c structuredContent.
 */
struct ToolDefinition {
    std::string name = {};         ///< Programmatic identifier used in @c tools/call (e.g. @c "read")
    std::string title = {};        ///< Human-readable display name used by MCP clients and Filo.
    std::string description = {};  ///< Prose description shown to the LLM to guide tool selection
    std::vector<ToolParameter> parameters = {};  ///< Ordered list of accepted parameters
    std::string input_schema = {}; ///< Optional raw JSON Schema object overriding parameter-derived inputSchema
    /// Send @c input_schema byte for byte, never canonicalized, and never
    /// strict: for a tool whose endpoint accepts only its own declaration
    /// (the ChatGPT backend reserves Codex's `web.run`).
    bool verbatim_input_schema = false;
    std::string output_schema = {}; ///< Optional raw JSON Schema object for successful structuredContent
    ToolAnnotations annotations = {};            ///< Behavioral hints for MCP clients (all default to @c false)
    /// Internal trust marker. It is never populated from remote MCP metadata;
    /// only built-in tools may mint receipts accepted by AUTO's quality gate.
    bool trusted_verification_receipts = false;
    /// How the tool's network access can be constrained. It is set by Filo's
    /// own adapters, never by a server's annotations.
    ///
    /// A tool that declares @c unmediated may egress and cannot be
    /// constrained, so a policy refuses it outright rather than pretending to
    /// protect it.
    NetworkMediation network_mediation = NetworkMediation::none;
    /// Local exposure policy, never serialized as MCP metadata. Internal
    /// agent tools must remain private even in a shared TUI/MCP registry.
    bool agent_only = false;
    /// Optional primary string argument shown in MCP activity rows.
    std::string primary_argument = {};
    /// How the tool's declaration reaches the model: in every request, or
    /// once the conversation loads it with `select_tools` (SelectTools.hpp).
    /// Set by the registry from how the tool was registered, never by the
    /// tool or a server's metadata.
    ToolLoading loading = ToolLoading::loaded;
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
