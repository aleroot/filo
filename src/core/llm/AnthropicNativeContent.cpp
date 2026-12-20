#include "AnthropicNativeContent.hpp"

#include <simdjson.h>

#include <optional>
#include <vector>

namespace core::llm {
namespace {

std::optional<AnthropicNativeBlock> native_block(simdjson::dom::element block) {
    std::string_view type;
    if (block["type"].get(type) != simdjson::SUCCESS) return std::nullopt;

    AnthropicNativeBlock result{.kind = AnthropicNativeBlock::Kind::Fallback};
    if (type == "text") {
        result.kind = AnthropicNativeBlock::Kind::Text;
        if (block["text"].get(result.text) != simdjson::SUCCESS) return std::nullopt;
    } else if (type == "thinking") {
        result.kind = AnthropicNativeBlock::Kind::Thinking;
        // The thinking text is optional; a missing field leaves it empty.
        if (block["thinking"].get(result.text) != simdjson::SUCCESS) result.text = {};
    } else if (type == "redacted_thinking") {
        result.kind = AnthropicNativeBlock::Kind::RedactedThinking;
    } else if (type == "tool_use" || type == "server_tool_use") {
        result.kind = type == "tool_use"
            ? AnthropicNativeBlock::Kind::ToolUse
            : AnthropicNativeBlock::Kind::ServerToolUse;
        const auto name_status = block["name"].get(result.name);
        simdjson::dom::element input;
        const auto input_status = block["input"].get(input);
        if (result.kind == AnthropicNativeBlock::Kind::ToolUse
            && (name_status != simdjson::SUCCESS || input_status != simdjson::SUCCESS)) {
            return std::nullopt;
        }
        if (input_status == simdjson::SUCCESS) {
            result.input = simdjson::to_string(input);
        }
    } else if (type == "advisor_tool_result") {
        result.kind = AnthropicNativeBlock::Kind::AdvisorToolResult;
    } else if (type != "fallback") {
        return std::nullopt;
    }
    result.serialized = simdjson::to_string(block);
    return result;
}

} // namespace

bool anthropic_native_assistant_blocks(
    const Message& message, bool omit_thinking,
    const AnthropicNativeBlockVisitor& visitor) {
    for (const auto& item : message.continuation_items) {
        if (item.provider != "anthropic" || item.kind != "assistant_content") continue;
        simdjson::dom::parser parser;
        simdjson::padded_string payload(item.payload);
        simdjson::dom::element doc;
        simdjson::dom::array blocks;
        if (parser.parse(payload).get(doc) != simdjson::SUCCESS
            || doc["content"].get(blocks) != simdjson::SUCCESS) continue;
        std::string text;
        std::vector<AnthropicNativeBlock> selected;
        std::size_t tool_index = 0;
        bool matches = true;
        for (const auto block : blocks) {
            auto native = native_block(block);
            if (!native) { matches = false; break; }
            if (native->kind == AnthropicNativeBlock::Kind::Text) {
                text += native->text;
            } else if (native->kind == AnthropicNativeBlock::Kind::ToolUse) {
                if (tool_index >= message.tool_calls.size()) { matches = false; break; }
                const auto& tool = message.tool_calls[tool_index++];
                std::string_view id;
                simdjson::dom::parser arguments_parser;
                simdjson::padded_string arguments(tool.function.arguments.empty() ? "{}" : tool.function.arguments);
                simdjson::dom::object expected;
                if (block["id"].get(id) != simdjson::SUCCESS || id != tool.id
                    || native->name != tool.function.name
                    || arguments_parser.parse(arguments).get_object().get(expected) != simdjson::SUCCESS
                    || native->input != simdjson::to_string(expected)) {
                    matches = false;
                    break;
                }
            }
            if (omit_thinking
                && (native->kind == AnthropicNativeBlock::Kind::Thinking
                    || native->kind == AnthropicNativeBlock::Kind::RedactedThinking)) {
                continue;
            }
            selected.push_back(std::move(*native));
        }
        if (!matches || text != message.content || tool_index != message.tool_calls.size()
            || selected.empty()) {
            continue;
        }
        for (const auto& block : selected) visitor(block);
        return true;
    }
    return false;
}

bool anthropic_continuation_block(
    const ContinuationItem& item, const AnthropicNativeBlockVisitor& visitor) {
    if (item.kind != "thinking" && item.kind != "redacted_thinking") return false;
    simdjson::dom::parser parser;
    simdjson::padded_string payload(item.payload);
    simdjson::dom::element block;
    if (parser.parse(payload).get(block) != simdjson::SUCCESS) return false;
    const auto native = native_block(block);
    if (!native) return false;
    visitor(*native);
    return true;
}

} // namespace core::llm
