// What the agent loop now computes once instead of on every use must come
// out exactly as computing it each time did: the request fingerprint and the
// canonical tool schemas.

#include <catch2/catch_test_macros.hpp>

#include "core/agent/RequestFingerprint.hpp"
#include "core/llm/Models.hpp"
#include "core/tools/ToolSchema.hpp"

#include <string>
#include <vector>

namespace {

using core::llm::Message;

Message message(std::string role, std::string content) {
    Message m;
    m.role = std::move(role);
    m.content = std::move(content);
    return m;
}

/// System messages between turns (they are skipped by every digest), tool
/// calls and their results.
std::vector<Message> conversation_history() {
    std::vector<Message> history;
    history.push_back(message("system", "You are Filo."));
    history.push_back(message("user", "List the files."));
    auto call = message("assistant", "Checking.");
    core::llm::ToolCall tool_call;
    tool_call.id = "call_1";
    tool_call.type = "function";
    tool_call.function.name = "run_terminal_command";
    tool_call.function.arguments = R"({"command":"ls"})";
    call.tool_calls.push_back(tool_call);
    history.push_back(std::move(call));
    auto result = message("tool", std::string(4000, 'x'));
    result.tool_call_id = "call_1";
    history.push_back(std::move(result));
    history.push_back(message("system", "Task state."));
    history.push_back(message("assistant", "Done."));
    history.push_back(message("user", "Thanks."));
    return history;
}

} // namespace

TEST_CASE("A fingerprint given the serialized tools equals one that serializes them",
          "[loop_reuse]") {
    core::llm::ChatRequest request;
    request.model = "m";
    request.messages = conversation_history();
    core::llm::Tool tool;
    tool.function.name = "read";
    tool.function.description = "Read a file";
    tool.function.parameters.push_back({.name = "path", .type = "string", .required = true});
    request.tools.push_back(tool);

    core::llm::ChatRequest tools_only;
    tools_only.tools = request.tools;
    const auto tools_json = core::llm::Serializer::serialize(tools_only);
    const auto given = core::agent::fingerprint(request, tools_json);
    const auto computed = core::agent::fingerprint(request);
    CHECK(given.settings == computed.settings);
    CHECK(given.tools == computed.tools);
    CHECK(given.system == computed.system);
    CHECK(given.messages == computed.messages);
}

TEST_CASE("Canonical input schemas are remembered by everything that shapes them",
          "[loop_reuse]") {
    using core::tools::ToolDefinition;
    namespace schema = core::tools::schema;
    ToolDefinition base;
    base.name = "read";
    base.parameters = {
        {.name = "path", .type = "string", .description = "A path", .required = true},
        {.name = "lines", .type = "array", .items_schema = R"({"type":"integer"})"},
    };

    // Each variant changes one input of the schema; each must come out as
    // computed from scratch, however often it was asked for before.
    std::vector<ToolDefinition> variants(9, base);
    variants[1].parameters[0].name = "file";
    variants[2].parameters[0].type = "integer";
    variants[3].parameters[0].description = "Another path";
    variants[4].parameters[0].required = false;
    variants[5].parameters[1].items_schema = R"({"type":"string"})";
    variants[6].parameters[0].schema = R"({"type":"string","minLength":1})";
    variants[7].input_schema = R"({"type":"object","properties":{"q":{"type":"string"}}})";
    variants[8].parameters.pop_back();

    for (int round = 0; round < 3; ++round) {
        for (std::size_t i = 0; i < variants.size(); ++i) {
            INFO("variant " << i << " round " << round);
            CHECK(schema::canonical_input_schema(variants[i])
                  == schema::detail::compute_canonical_input_schema(variants[i]));
        }
    }
    for (std::size_t i = 1; i < variants.size(); ++i) {
        INFO("variant " << i);
        CHECK(schema::canonical_input_schema(variants[i])
              != schema::canonical_input_schema(base));
    }
}
