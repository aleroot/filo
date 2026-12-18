#include "ToolDeclarations.hpp"

#include "../tools/ToolSchema.hpp"
#include "../utils/JsonWriter.hpp"

#include <algorithm>
#include <ranges>
#include <utility>

namespace core::llm {

namespace {

[[nodiscard]] auto find_tool(std::vector<Tool>& tools, std::string_view name) {
    return std::ranges::find_if(tools, [&](const Tool& tool) { return tool.function.name == name; });
}

[[nodiscard]] const Tool* find_tool(const std::vector<Tool>& tools, std::string_view name) {
    const auto it = std::ranges::find_if(
        tools, [&](const Tool& tool) { return tool.function.name == name; });
    return it == tools.end() ? nullptr : &*it;
}

[[nodiscard]] bool same_change(const ToolDeclarationChange& a, const ToolDeclarationChange& b) {
    return a.baseline == b.baseline && a.removed == b.removed
        && std::ranges::equal(a.declared, b.declared, same_tool_declaration);
}

[[nodiscard]] bool same_tool_set(const std::vector<Tool>& a, const std::vector<Tool>& b) {
    return a.size() == b.size() && std::ranges::all_of(a, [&](const Tool& tool) {
        const Tool* other = find_tool(b, tool.function.name);
        return other && same_tool_declaration(tool, *other);
    });
}

/// What turns @p before into @p after: a redefined tool is unloaded and
/// declared again.
[[nodiscard]] ToolDeclarationChange diff(const std::vector<Tool>& before,
                                         const std::vector<Tool>& after) {
    ToolDeclarationChange change;
    for (const auto& tool : before) {
        const Tool* now = find_tool(after, tool.function.name);
        if (!now || !same_tool_declaration(tool, *now)) {
            change.removed.push_back(tool.function.name);
        }
    }
    for (const auto& tool : after) {
        const Tool* then = find_tool(before, tool.function.name);
        if (!then || !same_tool_declaration(tool, *then)) {
            change.declared.push_back(tool);
        }
    }
    return change;
}

/// Index of the latest message that starts a record, or nullopt.
[[nodiscard]] std::optional<std::size_t> latest_baseline(std::span<const Message> messages) {
    for (std::size_t i = messages.size(); i-- > 0;) {
        if (messages[i].tool_declarations.baseline) return i;
    }
    return std::nullopt;
}

} // namespace

bool same_tool_declaration(const Tool& a, const Tool& b) {
    return a.type == b.type && a.function.name == b.function.name
        && a.function.description == b.function.description
        && a.function.output_schema == b.function.output_schema
        && a.function.verbatim_input_schema == b.function.verbatim_input_schema
        // A verbatim schema is sent as written, so it compares as written.
        && (a.function.verbatim_input_schema
                ? a.function.input_schema == b.function.input_schema
                : core::tools::schema::canonical_input_schema(a.function)
                    == core::tools::schema::canonical_input_schema(b.function));
}

std::optional<std::vector<Tool>> declared_tools(std::span<const Message> messages) {
    const auto start = latest_baseline(messages);
    if (!start) return std::nullopt;
    std::vector<Tool> declared = messages[*start].tool_declarations.declared;
    for (const auto& message : messages.subspan(*start + 1)) {
        const auto& change = message.tool_declarations;
        for (const auto& name : change.removed) {
            const auto it = find_tool(declared, name);
            if (it == declared.end()) return std::nullopt;
            declared.erase(it);
        }
        for (const auto& tool : change.declared) {
            if (find_tool(declared, tool.function.name) != declared.end()) return std::nullopt;
            declared.push_back(tool);
        }
    }
    return declared;
}

bool record_tool_declarations(std::span<Message> messages, const std::vector<Tool>& current) {
    if (messages.empty()) return false;
    const auto prior = declared_tools(std::span<const Message>(messages).first(messages.size() - 1));
    ToolDeclarationChange change;
    bool changed = false;
    if (prior) {
        change = diff(*prior, current);
    } else {
        // Nothing usable to build on: the record starts again here.
        for (auto& message : messages.first(messages.size() - 1)) {
            if (message.tool_declarations.empty()) continue;
            message.tool_declarations = {};
            changed = true;
        }
        change.baseline = true;
        change.declared = current;
    }
    auto& recorded = messages.back().tool_declarations;
    if (same_change(recorded, change)) return changed;
    recorded = std::move(change);
    return true;
}

void clear_tool_declarations(std::span<Message> messages) {
    for (auto& message : messages) message.tool_declarations = {};
}

bool apply_tool_declarations(ChatRequest& request, bool declares_in_messages) {
    if (declares_in_messages && !request.tools.empty()) {
        if (const auto declared = declared_tools(request.messages);
            declared && same_tool_set(*declared, request.tools)) {
            const std::size_t start = *latest_baseline(request.messages);
            for (std::size_t i = 0; i < start; ++i) request.messages[i].tool_declarations = {};
            // A baseline tool still offered unchanged is sent as offered: a
            // record read back from a session keeps only the declaration.
            std::vector<Tool> baseline = request.messages[start].tool_declarations.declared;
            for (auto& tool : baseline) {
                if (const Tool* offered = find_tool(std::as_const(request.tools), tool.function.name);
                    offered && same_tool_declaration(tool, *offered)) {
                    tool = *offered;
                }
            }
            request.tools = std::move(baseline);
            request.tool_declarations_replayed = true;
            return true;
        }
    }
    clear_tool_declarations(request.messages);
    request.tool_declarations_replayed = false;
    return false;
}

void append_tool_declarations_json(std::string& out, const ToolDeclarationChange& change) {
    core::utils::JsonWriter writer(256);
    {
        auto root = writer.object();
        writer.kv_bool("baseline", change.baseline).comma().key("removed");
        {
            auto removed = writer.array();
            for (std::size_t i = 0; i < change.removed.size(); ++i) {
                if (i > 0) writer.comma();
                writer.str(change.removed[i]);
            }
        }
        writer.comma().key("declared");
        auto declared = writer.array();
        for (std::size_t i = 0; i < change.declared.size(); ++i) {
            if (i > 0) writer.comma();
            const auto& tool = change.declared[i];
            auto entry = writer.object();
            writer.kv_str("type", tool.type).comma()
                .kv_str("name", tool.function.name).comma()
                .kv_str("description", tool.function.description).comma()
                .kv_str("input_schema", tool.function.verbatim_input_schema
                                            ? tool.function.input_schema
                                            : core::tools::schema::canonical_input_schema(tool.function));
            if (tool.function.verbatim_input_schema) writer.comma().kv_bool("verbatim", true);
            if (!tool.function.output_schema.empty()) {
                writer.comma().kv_str("output_schema", tool.function.output_schema);
            }
        }
    }
    out += std::move(writer).take();
}

ToolDeclarationChange parse_tool_declarations_json(simdjson::dom::object object) {
    ToolDeclarationChange change;
    bool baseline = false;
    if (object["baseline"].get(baseline) == simdjson::SUCCESS) change.baseline = baseline;
    std::string_view sv;
    simdjson::dom::array removed;
    if (object["removed"].get(removed) == simdjson::SUCCESS) {
        for (const auto name : removed) {
            if (name.get(sv) == simdjson::SUCCESS) change.removed.emplace_back(sv);
        }
    }
    simdjson::dom::array declared;
    if (object["declared"].get(declared) == simdjson::SUCCESS) {
        for (const auto entry : declared) {
            Tool tool;
            if (entry["type"].get(sv) == simdjson::SUCCESS) tool.type = std::string(sv);
            if (entry["name"].get(sv) == simdjson::SUCCESS) tool.function.name = std::string(sv);
            if (entry["description"].get(sv) == simdjson::SUCCESS) tool.function.description = std::string(sv);
            if (entry["input_schema"].get(sv) == simdjson::SUCCESS) tool.function.input_schema = std::string(sv);
            if (bool verbatim = false; entry["verbatim"].get(verbatim) == simdjson::SUCCESS) {
                tool.function.verbatim_input_schema = verbatim;
            }
            if (entry["output_schema"].get(sv) == simdjson::SUCCESS) {
                tool.function.output_schema = std::string(sv);
            }
            if (!tool.function.name.empty()) change.declared.push_back(std::move(tool));
        }
    }
    return change;
}

} // namespace core::llm
