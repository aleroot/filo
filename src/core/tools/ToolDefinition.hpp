#pragma once

#include "ToolLoading.hpp"

#include <string>
#include <vector>

namespace core::tools {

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

} // namespace core::tools
