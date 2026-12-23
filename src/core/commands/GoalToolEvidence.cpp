#include "GoalToolEvidence.hpp"

#include "core/agent/ToolRecovery.hpp"
#include "core/tools/ToolNames.hpp"

#include <simdjson.h>

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace core::commands {

namespace {

namespace names = core::tools::names;

[[nodiscard]] bool runs_command(std::string_view tool) noexcept {
    return names::is_terminal_tool(tool) || names::is_verification_tool(tool)
        || tool == names::kPython;
}

/// The command a call ran; its raw arguments when they name none.
[[nodiscard]] std::string command_of(const std::string& arguments_json) {
    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    if (parser.parse(arguments_json).get(doc) == simdjson::SUCCESS) {
        for (const auto* key : {"command", "code"}) {
            std::string_view value;
            if (doc[key].get(value) == simdjson::SUCCESS) return std::string(value);
        }
    }
    return arguments_json;
}

} // namespace

void record_tool_evidence(core::goal::WorkEvidence& evidence,
                          const core::llm::ToolCall& call,
                          const core::llm::Message& result) {
    const auto tool = names::canonical_alias(call.function.name);
    if (names::is_file_modification_tool(tool)) {
        // A refused or failed edit leaves the checks before it valid.
        if (!core::agent::recovery::result_indicates_error(result.content)) evidence.record_edit();
        return;
    }
    if (!runs_command(tool)) return;

    const auto command = command_of(call.function.arguments);
    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    std::string_view output;
    if (parser.parse(result.content).get(doc) != simdjson::SUCCESS
        || doc["output"].get(output) != simdjson::SUCCESS) {
        // A refusal or an error: the command left no output of its own.
        evidence.record_command(command, std::nullopt, result.content);
        return;
    }
    std::int64_t code = 0;
    const bool exited = doc["exit_code"].get(code) == simdjson::SUCCESS;
    evidence.record_command(command, exited ? std::optional(code) : std::nullopt, output);
}

} // namespace core::commands
