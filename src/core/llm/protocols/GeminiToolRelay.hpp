#pragma once

/**
 * @file
 * @brief Tool changes in a Gemini conversation.
 *
 * `tools` leads Gemini's cached prefix and the API takes no declaration in a
 * message, so declaring a tool mid-conversation would send the whole
 * conversation uncached. A request that replays its recorded changes
 * (core/llm/ToolDeclarations.hpp) keeps its first declarations instead, and
 * adds one tool that calls any other by name: `call_added_tool`. A change is a
 * user text giving the new tools' schemas. The Antigravity hub does the same
 * with `call_mcp_tool` (observed on 2.42.0).
 *
 * Only the wire knows the relay. A relayed call is read as a call of the tool
 * it names, so everything that gates, runs or shows it sees the real tool.
 */

#include "../Models.hpp"

#include <string>
#include <string_view>
#include <unordered_set>

namespace core::llm::gemini_tool_relay {

inline constexpr std::string_view kToolName = "call_added_tool";

/// The declaration of `call_added_tool`. It never changes.
[[nodiscard]] const Tool& declaration();

/// What tells the model about @p change.
[[nodiscard]] std::string change_notice(const ToolDeclarationChange& change);

/// Which calls of a replayed conversation go through the relay: those of a
/// tool the request does not declare, or whose declaration a change replaced.
class Routing {
public:
    /// Starts with the tools @p request declares. Without a replayed record
    /// nothing goes through the relay.
    explicit Routing(const ChatRequest& request);

    /// Follows @p change; the messages after it are routed by it.
    void apply(const ToolDeclarationChange& change);
    /// The name the wire gives a call of @p name, which must outlive the result.
    [[nodiscard]] std::string_view wire_name(const std::string& name) const;
    /// The arguments object the wire gives @p function.
    [[nodiscard]] std::string wire_arguments(const ToolCall::Function& function) const;

private:
    [[nodiscard]] bool relays(const std::string& name) const;

    bool active_;
    std::unordered_set<std::string> direct_;
};

/// The arguments of the `call_added_tool` call that stands for @p function.
[[nodiscard]] std::string relayed_arguments(const ToolCall::Function& function);

/// Turns a `call_added_tool` call into the call it stands for. Any other call,
/// and one that names no tool, stays as it is.
void unwrap(ToolCall::Function& function);

} // namespace core::llm::gemini_tool_relay
