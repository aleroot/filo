#include "SelectTools.hpp"

#include "ToolNames.hpp"
#include "ToolSchema.hpp"
#include "ToolSearch.hpp"
#include "../utils/JsonUtils.hpp"
#include "../utils/JsonWriter.hpp"

#include <algorithm>
#include <format>
#include <iterator>
#include <ranges>

#include <simdjson.h>

namespace core::tools {

namespace {

constexpr std::size_t kSummaryBytes = 160;
/// A context window whose size is unknown leaves the automatic tools this many
/// tokens: a tenth of the smallest window Filo commonly runs.
constexpr std::size_t kUnknownWindowBudgetTokens = 12'800;
constexpr std::size_t kContextShareDivisor = 10;
/// The most the automatic tools may take on any window: a tenth of a 200k one.
/// Every request pays for its declarations again, however much room is left.
constexpr std::size_t kMaxAutomaticToolTokens = 20'000;
/// Bytes per token of a JSON declaration, the estimate the context accounting
/// uses for text it has not measured.
constexpr std::size_t kBytesPerToken = 4;
/// The description names at most this many withheld tools; a larger set is
/// found by query.
constexpr std::size_t kMaxListedTools = 40;

/// The first line of @p description, cut at a word boundary (an ASCII space
/// never splits a UTF-8 sequence).
[[nodiscard]] std::string summary_of(std::string_view description) {
    description = description.substr(0, description.find('\n'));
    if (description.size() <= kSummaryBytes) return std::string(description);
    const auto cut = description.substr(0, kSummaryBytes).rfind(' ');
    return std::string(description.substr(0, cut == std::string_view::npos ? kSummaryBytes : cut)) + "…";
}

/// The strings of the array @p key of @p object.
[[nodiscard]] std::vector<std::string> strings_of(simdjson::dom::object object, std::string_view key) {
    std::vector<std::string> values;
    simdjson::dom::array list;
    if (object[key].get(list) != simdjson::SUCCESS) return values;
    for (const auto entry : list) {
        std::string_view value;
        if (entry.get(value) == simdjson::SUCCESS && !value.empty()) values.emplace_back(value);
    }
    return values;
}

/// What a `select_tools` call asks for: exact names, and a search.
struct Request {
    std::vector<std::string> names;
    ToolSearchRequest search;
};

[[nodiscard]] Request parse_request(std::string_view arguments) {
    Request request{.search = ToolSearchRequest::parse(arguments)};
    simdjson::dom::parser parser;
    const simdjson::padded_string padded(arguments);
    if (simdjson::dom::object root; parser.parse(padded).get(root) == simdjson::SUCCESS) {
        request.names = strings_of(root, "names");
    }
    return request;
}

[[nodiscard]] const core::llm::Tool* find(std::span<const core::llm::Tool> tools, std::string_view name) {
    const auto it = std::ranges::find(tools, name, [](const core::llm::Tool& tool) -> const std::string& {
        return tool.function.name;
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

/// Tokens @p tool's declaration takes in a request: its name, description and
/// input schema.
[[nodiscard]] std::size_t declaration_tokens(const core::llm::Tool& tool) {
    const auto& definition = tool.function;
    return (definition.name.size() + definition.description.size()
            + schema::canonical_input_schema(definition).size() + kBytesPerToken - 1)
        / kBytesPerToken;
}

/// Whether the automatic tools of @p tools are withheld from this request.
[[nodiscard]] bool withholds_automatic_tools(std::span<const core::llm::Tool> tools,
                                             std::size_t context_window_tokens) {
    std::size_t tokens = 0;
    for (const auto& tool : tools) {
        if (tool.function.loading == ToolLoading::automatic) tokens += declaration_tokens(tool);
    }
    return tokens > automatic_tool_budget(context_window_tokens);
}

} // namespace

std::size_t automatic_tool_budget(std::size_t context_window_tokens) noexcept {
    return context_window_tokens == 0 ? kUnknownWindowBudgetTokens
                                      : std::min(context_window_tokens / kContextShareDivisor,
                                                 kMaxAutomaticToolTokens);
}

ToolDefinition select_tools_definition(std::span<const core::llm::Tool> loadable) {
    std::string description =
        "Load tools that are available but not declared yet, so you can call them. Load them by "
        "exact name, or describe what you need in `query` to load the best matches. A loaded tool "
        "is callable from your next tool call and stays loaded. Call the tools you already have "
        "directly, never through select_tools.\n\nLoadable tools:";
    for (const auto& tool : loadable | std::views::take(kMaxListedTools)) {
        description += "\n- ";
        description += tool.function.name;
        if (const auto summary = summary_of(tool.function.description); !summary.empty()) {
            description += ": ";
            description += summary;
        }
    }
    if (loadable.size() > kMaxListedTools) {
        description += std::format("\n- … and {} more: find them with `query`.",
                                   loadable.size() - kMaxListedTools);
    }
    return ToolDefinition{
        .name = std::string(names::kSelectTools),
        .title = std::string(names::kSelectToolsTitle),
        .description = std::move(description),
        .parameters = {
            {
                .name = "names",
                .type = "array",
                .description = "Exact names of the tools to load.",
                .items_schema = R"({"type":"string"})",
            },
            {
                .name = "query",
                .type = "string",
                .description = "What the tools you need do; loads the best matches.",
            },
            {
                .name = "limit",
                .type = "integer",
                .description = std::format("How many matches of `query` to load. Defaults to {}.",
                                           kDefaultToolSearchLimit),
            },
        },
        .annotations = {.read_only_hint = true, .idempotent_hint = true},
        .agent_only = true,
    };
}

std::unordered_set<std::string> selected_tool_names(std::span<const core::llm::Message> conversation) {
    std::unordered_set<std::string> selected;
    std::unordered_set<std::string> calls;
    simdjson::dom::parser parser;
    for (const auto& message : conversation) {
        for (const auto& call : message.tool_calls) {
            if (call.function.name != names::kSelectTools) continue;
            calls.insert(call.id);
            const simdjson::padded_string padded(call.function.arguments);
            if (simdjson::dom::object root; parser.parse(padded).get(root) == simdjson::SUCCESS) {
                for (auto& name : strings_of(root, "names")) selected.insert(std::move(name));
            }
        }
        // A query loads what its result reports.
        if (message.role != "tool" || !calls.contains(message.tool_call_id)) continue;
        const simdjson::padded_string padded(message.content);
        if (simdjson::dom::object root; parser.parse(padded).get(root) == simdjson::SUCCESS) {
            for (auto& name : strings_of(root, "loaded")) selected.insert(std::move(name));
        }
    }
    return selected;
}

void offer_deferred_tools(core::llm::ChatRequest& request,
                          bool can_select,
                          std::size_t context_window_tokens) {
    if (!can_select) return;
    const bool automatic = withholds_automatic_tools(request.tools, context_window_tokens);
    const auto withholdable = [automatic](const core::llm::Tool& tool) {
        return tool.function.loading == ToolLoading::on_demand
            || (automatic && tool.function.loading == ToolLoading::automatic);
    };
    // select_tools names every tool it can load, loaded or not, so its
    // declaration stays the same as the conversation loads them.
    std::vector<core::llm::Tool> loadable;
    std::ranges::copy_if(request.tools, std::back_inserter(loadable), withholdable);
    if (loadable.empty()) return;
    const auto selected = selected_tool_names(request.messages);
    std::vector<core::llm::Tool> declared;
    for (auto& tool : request.tools) {
        auto& destination = withholdable(tool) && !selected.contains(tool.function.name)
            ? request.withheld_tools
            : declared;
        destination.push_back(std::move(tool));
    }
    request.tools = std::move(declared);
    request.tools.push_back(core::llm::Tool{.function = select_tools_definition(loadable)});
}

std::string execute_select_tools(std::string_view arguments,
                                 std::span<const core::llm::Tool> offered,
                                 std::span<const core::llm::Tool> withheld) {
    const auto request = parse_request(arguments);
    const auto& query = request.search.query;
    if (request.names.empty() && query.empty()) {
        return R"({"error":"Pass the exact names of the tools to load in \"names\", or what you need in \"query\"."})";
    }
    std::vector<const core::llm::Tool*> loaded;
    std::vector<std::string> already;
    std::vector<std::string> unknown;
    const auto load = [&loaded](const core::llm::Tool* tool) {
        if (!std::ranges::contains(loaded, tool)) loaded.push_back(tool);
    };
    for (const auto& name : request.names) {
        if (const auto* tool = find(withheld, name)) {
            load(tool);
        } else if (find(offered, name)) {
            already.push_back(name);
        } else {
            unknown.push_back(name);
        }
    }
    const auto matches = query.empty() ? std::vector<const core::llm::Tool*>{}
                                       : request.search.run(withheld);
    for (const auto* tool : matches) load(tool);

    std::string report;
    if (!loaded.empty()) {
        report += "Loaded, callable from your next tool call:";
        for (const auto* tool : loaded) {
            report += "\n- " + tool->function.name;
            if (const auto summary = summary_of(tool->function.description); !summary.empty()) {
                report += ": " + summary;
            }
        }
    }
    if (!already.empty()) {
        if (!report.empty()) report += '\n';
        report += "Already available, call directly: " + join(already) + '.';
    }
    if (!unknown.empty()) {
        if (!report.empty()) report += '\n';
        report += "Unknown: " + join(unknown)
            + ". Only the tools select_tools lists, or finds with a query, can be loaded.";
    }
    if (!query.empty() && matches.empty()) {
        if (!report.empty()) report += '\n';
        report += "No loadable tool matches \"" + query + "\". Try other words.";
    }
    core::utils::JsonWriter writer(report.size() + 64);
    {
        auto root = writer.object();
        writer.kv_str(loaded.empty() && already.empty() ? "error" : "result", report);
        if (!loaded.empty()) {
            writer.comma().key("loaded");
            auto list = writer.array();
            for (std::size_t i = 0; i < loaded.size(); ++i) {
                if (i > 0) writer.comma();
                writer.str(loaded[i]->function.name);
            }
        }
    }
    return std::move(writer).take();
}

} // namespace core::tools
