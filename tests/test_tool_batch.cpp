#include <catch2/catch_test_macros.hpp>

#include "core/agent/ToolBatch.hpp"

#include <array>
#include <string>
#include <vector>

using namespace core::agent;
using core::llm::Message;
using core::llm::ToolCall;
using core::tools::ToolDefinition;

namespace {

ToolDefinition read_contract() {
    return ToolDefinition{
        .name = "read",
        .input_schema = R"({"type":"object","properties":{"path":{"type":"string"}},)"
                        R"("required":["path"],"additionalProperties":false})",
    };
}

ToolCall call(std::string name, std::string arguments, std::string id = "call_1") {
    ToolCall made;
    made.id = std::move(id);
    made.function.name = std::move(name);
    made.function.arguments = std::move(arguments);
    return made;
}

/// Gates that let every call through, each recording that it was asked.
struct OpenGates {
    std::vector<std::string> asked;
    std::vector<std::string> announced;
    ToolApproval approval{.approved = true};

    ToolGates gates() {
        return ToolGates{
            .contract = [](const std::string& name) -> std::optional<ToolDefinition> {
                if (name == "read" || name == "memory") return read_contract();
                return std::nullopt;
            },
            .announce = [this](const ToolCall& made) { announced.push_back(made.function.arguments); },
            .offered = [this](const std::string&) { asked.push_back("offered"); return true; },
            .withheld_by_mode = [this](const std::string&) { asked.push_back("mode"); return false; },
            .left_to_execution_model = [this](const std::string&) { asked.push_back("plan"); return false; },
            .approve = [this](const ToolCall&) { asked.push_back("approve"); return approval; },
            .recovery_hint = [](const ToolCall&, const ToolDefinition&,
                                const core::tools::schema::ArgumentIssue&) {
                return std::optional<std::string>("pass a path");
            },
        };
    }
};

Message result(std::string content) {
    return Message{.role = "tool", .content = std::move(content)};
}

} // namespace

TEST_CASE("A call that clears every gate is approved with settled arguments", "[tool-batch]") {
    OpenGates open;
    auto made = call("read", R"({ "path" : "a.txt" })", "");
    const auto verdict = judge_tool_call(made, open.gates(), false);

    CHECK(verdict.approved());
    CHECK(made.id.starts_with("call_"));
    CHECK(made.function.arguments == R"({"path":"a.txt"})");
    // The hook, the prompt and the transcript see the settled bytes.
    REQUIRE(open.announced.size() == 1);
    CHECK(open.announced.front() == made.function.arguments);
    CHECK(open.asked == std::vector<std::string>{"offered", "mode", "plan", "approve"});
}

TEST_CASE("The first gate that says no names the denial", "[tool-batch]") {
    OpenGates open;
    auto gates = open.gates();

    SECTION("memory off for the turn comes before the allow-list") {
        gates.memory_disabled = true;
        gates.offered = [](const std::string&) { return false; };
        auto made = call("memory", R"({"path":"x"})");
        CHECK(judge_tool_call(made, gates, false).denial == ToolDenial::MemoryDisabled);
    }
    SECTION("a tool the step did not offer") {
        gates.offered = [](const std::string&) { return false; };
        auto made = call("read", R"({"path":"x"})");
        CHECK(judge_tool_call(made, gates, false).denial == ToolDenial::NotOffered);
    }
    SECTION("a tool a read-only mode withholds") {
        gates.withheld_by_mode = [](const std::string&) { return true; };
        auto made = call("read", R"({"path":"x"})");
        CHECK(judge_tool_call(made, gates, false).denial == ToolDenial::ReadOnlyMode);
    }
    SECTION("a tool plan mode leaves to the execution model") {
        gates.left_to_execution_model = [](const std::string&) { return true; };
        auto made = call("read", R"({"path":"x"})");
        CHECK(judge_tool_call(made, gates, false).denial == ToolDenial::LeftToExecutionModel);
    }
    SECTION("a call after an earlier denial is skipped without asking") {
        auto made = call("read", R"({"path":"x"})");
        CHECK(judge_tool_call(made, gates, true).denial == ToolDenial::SkippedAfterEarlierDenial);
        CHECK(std::ranges::find(open.asked, std::string_view("approve")) == open.asked.end());
    }
    SECTION("a hook block keeps the hook's reason and pauses the turn") {
        open.approval = ToolApproval{.hook_block = std::string("not on Fridays")};
        auto made = call("read", R"({"path":"x"})");
        const auto verdict = judge_tool_call(made, open.gates(), false);
        CHECK(verdict.denial == ToolDenial::BlockedByHook);
        CHECK(verdict.reason == "not on Fridays");
        CHECK(verdict.pauses_turn());
    }
    SECTION("the user's denial pauses the turn") {
        open.approval = ToolApproval{.approved = false};
        auto made = call("read", R"({"path":"x"})");
        const auto verdict = judge_tool_call(made, open.gates(), false);
        CHECK(verdict.denial == ToolDenial::DeniedByUser);
        CHECK(verdict.pauses_turn());
    }
}

TEST_CASE("An argument failure never hides a denial", "[tool-batch]") {
    OpenGates open;

    SECTION("an unknown tool is reported once it cleared the gates") {
        auto made = call("nope", "[1]");
        const auto verdict = judge_tool_call(made, open.gates(), false);
        CHECK(verdict.denial == ToolDenial::InvalidArguments);
        CHECK(verdict.reason == "tool not found");
        CHECK(verdict.replay_empty_arguments);
        CHECK(denial_trace(verdict, "build") == "[invalid tool call: tool not found]");
    }
    SECTION("the user's denial wins over broken arguments") {
        open.approval = ToolApproval{.approved = false};
        auto made = call("read", "{not json");
        const auto verdict = judge_tool_call(made, open.gates(), false);
        CHECK(verdict.denial == ToolDenial::DeniedByUser);
        CHECK(verdict.replay_empty_arguments);
    }
    SECTION("arguments the contract refuses come with the parameter and a hint") {
        auto made = call("read", R"({"file":"a.txt"})");
        const auto verdict = judge_tool_call(made, open.gates(), false);
        CHECK(verdict.denial == ToolDenial::InvalidArguments);
        CHECK(verdict.recovery_hint == "pass a path");
        // An object the schema refuses is still replayed as sent.
        CHECK_FALSE(verdict.replay_empty_arguments);
        CHECK(made.function.arguments == R"({"file":"a.txt"})");
        CHECK(denial_result(verdict).starts_with(R"({"error":"Invalid tool arguments: )"));
        CHECK(denial_result(verdict).find(R"("recovery_hint":"pass a path")") != std::string::npos);
    }
}

TEST_CASE("A denied call is answered with why", "[tool-batch]") {
    ToolCallVerdict verdict{.denial = ToolDenial::BlockedByHook, .reason = R"(say "no")"};
    CHECK(denial_trace(verdict, "build") == R"([blocked by PreToolUse hook: say "no"])");
    CHECK(denial_result(verdict) == R"({"error":"Tool call blocked by PreToolUse hook: say \"no\""})");

    verdict.reason.clear();
    CHECK(denial_trace(verdict, "build") == "[blocked by PreToolUse hook]");

    verdict = {.denial = ToolDenial::ReadOnlyMode};
    CHECK(denial_trace(verdict, "research") == "[blocked in research mode]");
    CHECK(denial_result(verdict) == R"({"error":"This mode is read-only: the tool is not available."})");

    verdict = {.denial = ToolDenial::DeniedByUser};
    CHECK(denial_result(verdict) == R"({"error":"Tool call denied by user."})");
}

TEST_CASE("History replays the calls as they were judged", "[tool-batch]") {
    std::vector<ToolCall> calls{call("read", "{bad", "call_a"), call("read", R"({"path":"b"})", "call_b")};
    const std::array verdicts{
        ToolCallVerdict{.denial = ToolDenial::InvalidArguments, .replay_empty_arguments = true},
        ToolCallVerdict{},
    };
    Message persisted{.role = "assistant"};
    persisted.tool_calls = {call("read", "{bad", ""), call("read", R"({ "path": "b" })", "call_b")};

    SECTION("ids and replay-safe arguments are adopted") {
        std::vector<Message> history{persisted};
        REQUIRE(reconcile_tool_calls(history, calls, verdicts));
        const auto& replayed = history.back().tool_calls;
        CHECK(replayed[0].id == "call_a");
        CHECK(replayed[0].function.arguments == "{}");
        CHECK(replayed[1].function.arguments == R"({"path":"b"})");
    }
    SECTION("another message is left alone") {
        persisted.tool_calls[1].id = "call_other";
        std::vector<Message> history{persisted};
        CHECK_FALSE(reconcile_tool_calls(history, calls, verdicts));
        CHECK(history.back().tool_calls[0].function.arguments == "{bad");
    }
}

TEST_CASE("Memory failures do not count toward the loop breaker", "[tool-batch]") {
    const std::array calls{
        call("memory", R"({"action":"remember","content":"x"})"),
        call("read", R"({"path":"a"})"),
        call("memory", R"({"action":"list"})"),
    };
    const std::array<ToolCallVerdict, 3> verdicts{};
    const std::array results{
        result(R"({"error":"store full"})"),
        result(R"({"error":"missing"})"),
        result(R"({"error":"bad query"})"),
    };
    const auto tally = tally_tool_batch(calls, verdicts, results);
    CHECK(tally.failed_memory_writes == 1);
    CHECK_FALSE(tally.memory_write_succeeded);
    // The failed write is left out; a failed read of memory still counts.
    CHECK(tally.counted == 2);
    CHECK(tally.all_failed());

    const std::array mixed{result(R"({"ok":true})"), result(R"({"error":"missing"})"), result("[]")};
    const auto recovered = tally_tool_batch(calls, verdicts, mixed);
    CHECK(recovered.memory_write_succeeded);
    CHECK_FALSE(recovered.all_failed());
}

TEST_CASE("A call to disabled memory is noted and not counted when it fails", "[tool-batch]") {
    const std::array calls{call("memory", R"({"action":"remember"})")};
    const std::array verdicts{ToolCallVerdict{.denial = ToolDenial::MemoryDisabled}};
    const std::array results{result(R"({"error":"Memory is unavailable"})")};
    const auto tally = tally_tool_batch(calls, verdicts, results);
    CHECK(tally.rejected_disabled_memory);
    CHECK(tally.counted == 0);
    CHECK_FALSE(tally.all_failed());
}

TEST_CASE("How a turn goes on after a batch", "[tool-batch]") {
    CHECK(after_tool_batch({}) == AfterToolBatch::Continue);
    CHECK(after_tool_batch({.stop_requested = true, .final_handoff = true}) == AfterToolBatch::End);
    CHECK(after_tool_batch({.final_handoff = true}) == AfterToolBatch::AskForHandoffWithoutTools);
    CHECK(after_tool_batch({.final_handoff = true, .handoff_asked_again = true}) == AfterToolBatch::End);
    // A denial pauses even when the batch also used disabled memory.
    CHECK(after_tool_batch({.paused = true, .rejected_disabled_memory = true}) == AfterToolBatch::End);
    CHECK(after_tool_batch({.rejected_disabled_memory = true}) == AfterToolBatch::AskForFinalAnswer);
    CHECK(after_tool_batch({.rejected_disabled_memory = true, .tools_allowed = false})
          == AfterToolBatch::End);
    CHECK(after_tool_batch({.repeating = true}) == AfterToolBatch::AskForFinalAnswer);
    CHECK(after_tool_batch({.repeating = true, .final_answer_asked = true}) == AfterToolBatch::End);
}

TEST_CASE("A stopped batch answers every call that did not run", "[tool-batch]") {
    std::vector<ToolCall> calls{call("read", R"({"path":"a"})", "call_a"),
                                call("read", R"({"path":"b"})", "call_b"),
                                call("read", "[1]", "")};
    // The first was approved, the second denied; the third was never judged.
    std::vector<ToolCallVerdict> verdicts{
        ToolCallVerdict{},
        ToolCallVerdict{.denial = ToolDenial::DeniedByUser},
    };
    stop_unrun_calls(verdicts, calls);
    REQUIRE(verdicts.size() == 3);
    CHECK(verdicts[0].denial == ToolDenial::TurnStopped);
    CHECK(verdicts[1].denial == ToolDenial::DeniedByUser);
    CHECK(verdicts[2].denial == ToolDenial::TurnStopped);
    CHECK(verdicts[2].replay_empty_arguments);
    CHECK(calls[2].id.starts_with("call_"));
    CHECK(denial_trace(verdicts[0], "build") == "[not run: the turn was stopped]");
    CHECK(denial_result(verdicts[0]).find("stopped the turn") != std::string::npos);
}
