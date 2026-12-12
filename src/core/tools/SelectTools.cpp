#include "SelectTools.hpp"

#include "ToolNames.hpp"
#include "../utils/JsonUtils.hpp"
#include "../utils/JsonWriter.hpp"

#include <algorithm>
#include <ranges>

#include <simdjson.h>

namespace core::tools {

namespace {

constexpr std::size_t kSummaryBytes = 160;

/// The first line of @p description, cut at a word boundary (an ASCII space
/// never splits a UTF-8 sequence).
[[nodiscard]] std::string summary_of(std::string_view description) {
    description = description.substr(0, description.find('\n'));
    if (description.size() <= kSummaryBytes) return std::string(description);
    const auto cut = description.substr(0, kSummaryBytes).rfind(' ');
    return std::string(description.substr(0, cut == std::string_view::npos ? kSummaryBytes : cut)) + "…";
}

[[nodiscard]] std::vector<std::string> requested_names(std::string_view arguments) {
    std::vector<std::string> names;
    simdjson::dom::parser parser;
    simdjson::padded_string padded(arguments);
    simdjson::dom::element root;
    simdjson::dom::array list;
    if (parser.parse(padded).get(root) != simdjson::SUCCESS
        || root["names"].get(list) != simdjson::SUCCESS) {
        return names;
    }
    for (const auto entry : list) {
        std::string_view name;
        if (entry.get(name) == simdjson::SUCCESS && !name.empty()) names.emplace_back(name);
    }
    return names;
}

[[nodiscard]] const core::llm::Tool* find(std::span<const core::llm::Tool> tools, std::string_view name) {
    const auto it = std::ranges::find_if(tools, [&](const core::llm::Tool& tool) {
        return tool.function.name == name;
    });
    return it == tools.end() ? nullptr : &*it;
}

[[nodiscard]] std::string join(const std::vector<std::string>& names) {
    std::string joined;
    for (const auto& name : names) {
        if (!joined.empty()) joined += ", ";
        joined += name;
    }
    return joined;
}

} // namespace

ToolDefinition select_tools_definition(std::span<const core::llm::Tool> deferred) {
    std::string description =
        "Load tools by exact name so you can call them. The tools below are available but "
        "not loaded; a loaded tool is callable from your next tool call and stays loaded. "
        "Call the tools you already have directly, never through select_tools.\n\nLoadable tools:";
    for (const auto& tool : deferred) {
        description += "\n- ";
        description += tool.function.name;
        if (const auto summary = summary_of(tool.function.description); !summary.empty()) {
            description += ": ";
            description += summary;
        }
    }
    return ToolDefinition{
        .name = std::string(names::kSelectTools),
        .title = std::string(names::kSelectToolsTitle),
        .description = std::move(description),
        .parameters = {{
            .name = "names",
            .type = "array",
            .description = "Exact names of the tools to load.",
            .required = true,
            .items_schema = R"({"type":"string"})",
        }},
        .annotations = {.read_only_hint = true, .idempotent_hint = true},
        .agent_only = true,
    };
}

std::unordered_set<std::string> selected_tool_names(std::span<const core::llm::Message> conversation) {
    std::unordered_set<std::string> selected;
    for (const auto& message : conversation) {
        for (const auto& call : message.tool_calls) {
            if (call.function.name != names::kSelectTools) continue;
            for (auto& name : requested_names(call.function.arguments)) selected.insert(std::move(name));
        }
    }
    return selected;
}

void offer_deferred_tools(std::vector<core::llm::Tool>& tools,
                          std::span<const core::llm::Message> conversation,
                          bool can_select) {
    if (!can_select) return;
    std::vector<core::llm::Tool> deferred;
    for (const auto& tool : tools) {
        if (tool.function.deferred) deferred.push_back(tool);
    }
    if (deferred.empty()) return;
    const auto selected = selected_tool_names(conversation);
    std::erase_if(tools, [&](const core::llm::Tool& tool) {
        return tool.function.deferred && !selected.contains(tool.function.name);
    });
    tools.push_back(core::llm::Tool{.function = select_tools_definition(deferred)});
}

std::string execute_select_tools(std::string_view arguments,
                                 std::span<const core::llm::Tool> available) {
    const auto requested = requested_names(arguments);
    if (requested.empty()) {
        return R"({"error":"Pass the exact names of the tools to load in \"names\"."})";
    }
    std::vector<std::string> loaded;
    std::vector<std::string> already;
    std::vector<std::string> unknown;
    for (const auto& name : requested) {
        const auto* tool = find(available, name);
        if (!tool) {
            unknown.push_back(name);
        } else if (tool->function.deferred) {
            loaded.push_back(name);
        } else {
            already.push_back(name);
        }
    }
    std::string report;
    if (!loaded.empty()) {
        report += "Loaded: " + join(loaded) + ". Call them from your next tool call.";
    }
    if (!already.empty()) {
        if (!report.empty()) report += '\n';
        report += "Already available, call directly: " + join(already) + '.';
    }
    if (!unknown.empty()) {
        if (!report.empty()) report += '\n';
        report += "Unknown: " + join(unknown)
            + ". Only the exact names listed in select_tools can be loaded.";
    }
    core::utils::JsonWriter writer(report.size() + 32);
    {
        auto root = writer.object();
        writer.kv_str(loaded.empty() && already.empty() ? "error" : "result", report);
    }
    return std::move(writer).take();
}

} // namespace core::tools
