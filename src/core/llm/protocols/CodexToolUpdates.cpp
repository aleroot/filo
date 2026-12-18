#include "CodexToolUpdates.hpp"

#include "../ToolDeclarations.hpp"
#include "../../tools/ExecTool.hpp"

#include <algorithm>
#include <format>
#include <optional>
#include <ranges>

namespace core::llm::codex_tool_updates {

namespace {

// codex-rs prompts/src/model_messages/incremental_tools.rs, the bundled texts.
constexpr std::string_view kToolUpdateHint =
    "This is an incremental tools update. Previously declared tools remain available for direct "
    "calls unless explicitly marked unavailable. If a tool is redefined here, its latest "
    "definition replaces the earlier one.";
constexpr std::string_view kRemovedToolsHeader =
    "The following tools are no longer available. Do not call them:";
constexpr std::string_view kExecToolsUpdateHint =
    "Use these definitions and namespace instructions with `functions.exec`. Each replaces its "
    "earlier version in full. Unlisted tools keep their latest definitions and `tools` methods.";
constexpr std::string_view kExecToolsRemovedHeader =
    "Listed `Tool:` entries are unavailable until redefined or rediscovered. `Namespace "
    "instructions:` removes guidance only. Unlisted entries are unchanged.";

[[nodiscard]] const Tool* find_tool(std::span<const Tool> tools, std::string_view name) {
    const auto it = std::ranges::find(tools, name, [](const Tool& tool) -> std::string_view {
        return tool.function.name;
    });
    return it == tools.end() ? nullptr : &*it;
}

/// The tools @p change leaves of @p tools.
[[nodiscard]] std::vector<Tool> applied(std::vector<Tool> tools, const ToolDeclarationChange& change) {
    for (const auto& name : change.removed) {
        std::erase_if(tools, [&](const Tool& tool) { return tool.function.name == name; });
    }
    tools.insert(tools.end(), change.declared.begin(), change.declared.end());
    return tools;
}

[[nodiscard]] Message developer_text(std::string text) {
    Message message;
    message.role = "developer";
    message.content = std::move(text);
    message.synthetic = true;
    return message;
}

[[nodiscard]] Message developer_item(std::string item) {
    Message message;
    message.role = "developer";
    message.synthetic = true;
    message.continuation_items.push_back(ContinuationItem{
        .provider = "openai",
        .kind = std::string(kNativeMessageContinuationKind),
        .payload = std::move(item),
    });
    return message;
}

/// A notice listing @p names under @p header, one `- ` line each.
[[nodiscard]] std::string notice(std::string_view header, std::span<const std::string> names) {
    std::string text(header);
    for (const auto& name : names) {
        text += "\n- ";
        text += name;
    }
    return text;
}

void append_top_level_updates(const std::vector<Tool>& before, const std::vector<Tool>& after,
                              const Layout& layout, std::vector<Message>& out) {
    const auto top_level = [&](const Tool& tool) { return !layout.script || layout.top_level(tool); };
    std::vector<Tool> changed;
    for (const auto& tool : after) {
        if (!top_level(tool)) continue;
        const Tool* then = find_tool(before, tool.function.name);
        if (!then || !same_tool_declaration(*then, tool)) changed.push_back(tool);
    }
    std::vector<std::string> removed;
    for (const auto& tool : before) {
        if (top_level(tool) && !find_tool(after, tool.function.name)) {
            removed.push_back(layout.qualified_name(tool));
        }
    }
    if (!changed.empty()) {
        out.push_back(developer_text(std::string(kToolUpdateHint)));
        out.push_back(developer_item(layout.declarations_item(changed)));
    }
    if (!removed.empty()) out.push_back(developer_text(notice(kRemovedToolsHeader, removed)));
}

void append_exec_updates(const std::vector<Tool>& before, const std::vector<Tool>& after,
                         std::vector<Message>& out) {
    const auto then = core::tools::tool_script_entries(before);
    const auto now = core::tools::tool_script_entries(after);
    const auto entry = [](const auto& entries, std::string_view key) {
        return std::ranges::find(entries, key, &core::tools::ToolScriptEntry::key);
    };
    std::string definitions;
    for (const auto& current : now) {
        const auto earlier = entry(then, current.key);
        if (earlier != then.end() && earlier->description == current.description) continue;
        if (!definitions.empty()) definitions += "\n\n";
        definitions += current.description;
    }
    std::vector<std::string> removed;
    for (const auto& earlier : then) {
        if (entry(now, earlier.key) == now.end()) removed.push_back(earlier.key);
    }
    if (!definitions.empty()) {
        out.push_back(developer_text(std::format("{}\n\n## Namespace: functions\n{}",
                                                 kExecToolsUpdateHint, definitions)));
    }
    if (!removed.empty()) out.push_back(developer_text(notice(kExecToolsRemovedHeader, removed)));
}

[[nodiscard]] std::optional<std::size_t> baseline_index(const std::vector<Message>& messages) {
    for (std::size_t i = messages.size(); i-- > 0;) {
        if (messages[i].tool_declarations.baseline) return i;
    }
    return std::nullopt;
}

} // namespace

bool has_tool_changes(const std::vector<Message>& messages) {
    const auto start = baseline_index(messages);
    return start && std::ranges::any_of(messages | std::views::drop(*start + 1),
                                        [](const Message& message) {
                                            return !message.tool_declarations.empty();
                                        });
}

std::vector<Message> with_tool_updates(const std::vector<Message>& messages,
                                       std::span<const Tool> baseline, const Layout& layout) {
    const auto start = baseline_index(messages);
    if (!start) return messages;
    std::vector<Message> result;
    result.reserve(messages.size() + 4);
    std::vector<Tool> declared(baseline.begin(), baseline.end());
    for (std::size_t i = 0; i < messages.size(); ++i) {
        result.push_back(messages[i]);
        const auto& change = messages[i].tool_declarations;
        if (i <= *start || change.empty()) continue;
        auto next = applied(declared, change);
        append_top_level_updates(declared, next, layout, result);
        if (layout.script) append_exec_updates(declared, next, result);
        declared = std::move(next);
    }
    return result;
}

} // namespace core::llm::codex_tool_updates
