#include <catch2/catch_test_macros.hpp>

#include "TestSessionContext.hpp"
#include "core/agent/ScriptToolHost.hpp"
#include "core/tools/ToolNames.hpp"

#include <vector>

namespace {

using namespace core::agent;

core::tools::ToolDefinition terminal_definition() {
    core::tools::ToolDefinition definition;
    definition.name = std::string(core::tools::names::kRunTerminalCommand);
    definition.input_schema = R"({"type":"object"})";
    return definition;
}

struct Harness {
    std::vector<core::llm::Tool> offered;
    std::vector<bool> preapproved;
    int executed = 0;
    ToolApproval answer{.approved = true};

    NestedToolServices services() {
        offered = {core::llm::Tool{.function = terminal_definition()}};
        NestedToolServices services{.session_context = test_support::make_workspace_session_context(
            core::context::SessionTransport::cli)};
        services.offered = offered;
        services.resolve = [](const std::string&) { return terminal_definition(); };
        services.approve = [this](const core::llm::ToolCall&, bool pre) {
            preapproved.push_back(pre);
            return answer;
        };
        services.execute = [this](const core::llm::ToolCall& call,
                                  const std::optional<core::tools::ToolDefinition>&) {
            ++executed;
            return core::llm::Message{.role = "tool", .content = "{}", .name = call.function.name};
        };
        return services;
    }
};

} // namespace

TEST_CASE("A pre-approved script alias still passes the approval gate", "[script-host][permissions]") {
    Harness harness;
    ScriptToolHost host(harness.services());
    const core::tools::ToolScriptCall write{
        "write_stdin", R"({"session_id":1234,"chars":"q\n"})"};

    SECTION("the gate is told the alias skips the prompt, and the call runs") {
        const auto replies = host.run(std::vector{write});
        REQUIRE(harness.preapproved == std::vector<bool>{true});
        CHECK(replies[0].ran);
        CHECK(harness.executed == 1);
    }

    SECTION("a managed denial stops it from running") {
        harness.answer = {.approved = false};
        const auto replies = host.run(std::vector{write});
        REQUIRE(harness.preapproved == std::vector<bool>{true});
        CHECK_FALSE(replies[0].ran);
        CHECK(harness.executed == 0);
    }

    SECTION("a PreToolUse block stops it from running") {
        harness.answer = {.hook_block = std::string("no")};
        const auto replies = host.run(std::vector{write});
        CHECK_FALSE(replies[0].ran);
        CHECK(harness.executed == 0);
    }
}

TEST_CASE("A plain script command is not pre-approved", "[script-host][permissions]") {
    Harness harness;
    ScriptToolHost host(harness.services());
    (void)host.run(std::vector{core::tools::ToolScriptCall{"exec_command", R"({"cmd":"ls"})"}});
    REQUIRE(harness.preapproved == std::vector<bool>{false});
}
