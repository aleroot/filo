#include "GeminiToolRelay.hpp"

#include "../../tools/ToolSchema.hpp"
#include "../../utils/JsonUtils.hpp"
#include "../../utils/JsonWriter.hpp"

#include <simdjson.h>

namespace core::llm::gemini_tool_relay {

const Tool& declaration() {
    static const Tool tool{.function = {
        .name = std::string(kToolName),
        .description =
            "Calls a tool this conversation added after it started. A message gives each added "
            "tool's name and parameters. Call every other tool directly.",
        .parameters = {
            {
                .name = "name",
                .type = "string",
                .description = "Exact name of the added tool.",
                .required = true,
            },
            {
                .name = "arguments",
                .type = "object",
                .description = "The tool's arguments, matching its parameters.",
                .required = true,
            },
        },
    }};
    return tool;
}

std::string change_notice(const ToolDeclarationChange& change) {
    std::string notice = "[Tools changed]";
    if (!change.removed.empty()) {
        notice += "\nNo longer available as declared before:";
        for (const auto& name : change.removed) notice += "\n- " + name;
    }
    if (!change.declared.empty()) {
        notice += "\nAvailable now, each called through ";
        notice += kToolName;
        notice += ':';
        for (const auto& tool : change.declared) {
            core::utils::JsonWriter writer(512);
            {
                auto entry = writer.object();
                writer.kv_str("name", tool.function.name).comma()
                    .kv_str("description", tool.function.description).comma()
                    .key("parameters")
                    .raw(core::tools::schema::canonical_input_schema(tool.function));
            }
            notice += '\n' + std::move(writer).take();
        }
    }
    return notice;
}

Routing::Routing(const ChatRequest& request) : active_(request.tool_declarations_replayed) {
    if (!active_) return;
    direct_.emplace(kToolName);
    for (const auto& tool : request.tools) direct_.insert(tool.function.name);
}

void Routing::apply(const ToolDeclarationChange& change) {
    for (const auto& name : change.removed) direct_.erase(name);
}

bool Routing::relays(const std::string& name) const {
    return active_ && !direct_.contains(name);
}

std::string_view Routing::wire_name(const std::string& name) const {
    return relays(name) ? kToolName : std::string_view(name);
}

std::string Routing::wire_arguments(const ToolCall::Function& function) const {
    return relays(function.name) ? relayed_arguments(function)
                                 : std::string(core::utils::json::object_or_empty(function.arguments));
}

std::string relayed_arguments(const ToolCall::Function& function) {
    core::utils::JsonWriter writer(function.arguments.size() + 64);
    {
        auto root = writer.object();
        writer.kv_str("name", function.name).comma()
            .key("arguments").raw(core::utils::json::object_or_empty(function.arguments));
    }
    return std::move(writer).take();
}

void unwrap(ToolCall::Function& function) {
    if (function.name != kToolName) return;
    simdjson::dom::parser parser;
    const simdjson::padded_string padded(function.arguments);
    simdjson::dom::object root;
    std::string_view name;
    if (parser.parse(padded).get(root) != simdjson::SUCCESS
        || root["name"].get(name) != simdjson::SUCCESS || name.empty()) {
        return;
    }
    std::string arguments = "{}";
    simdjson::dom::element given;
    if (root["arguments"].get(given) == simdjson::SUCCESS) {
        // Some models write the object as a JSON string.
        std::string_view text;
        arguments = given.get(text) == simdjson::SUCCESS ? std::string(text) : simdjson::minify(given);
    }
    function.name = name;
    function.arguments = std::move(arguments);
}

} // namespace core::llm::gemini_tool_relay
