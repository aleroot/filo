#include <catch2/catch_test_macros.hpp>

#include "core/agent/ReplyRecovery.hpp"

#include <format>
#include <string>

using namespace core::agent;
using core::llm::OpenTurn;

namespace {

ReplyEnd cut_at_limit(std::string_view text = "partial answer") {
    return ReplyEnd{.text = text, .stop_reason = "max_tokens"};
}

} // namespace

TEST_CASE("A reply cut at its output limit resumes a bounded number of times", "[reply-recovery]") {
    ReplyRecoveries recoveries;
    for (int attempt = 1; attempt <= 3; ++attempt) {
        const auto recovery = recoveries.plan(cut_at_limit());
        REQUIRE(recovery);
        CHECK(recovery->kind == ReplyRecoveryKind::OutputLimit);
        CHECK(recovery->resumes);
        CHECK(recovery->attempt.number == attempt);
        CHECK(recovery->attempt.limit == 3);
    }
    CHECK_FALSE(recoveries.plan(cut_at_limit()));
}

TEST_CASE("A reply cut while still reasoning is asked to plan only the next step", "[reply-recovery]") {
    ReplyRecoveries recoveries;
    const auto answered = recoveries.plan(cut_at_limit());
    const auto reasoning = recoveries.plan(cut_at_limit(""));
    REQUIRE(answered);
    REQUIRE(reasoning);
    CHECK(answered->prompt.starts_with("Output token limit hit."));
    CHECK(reasoning->prompt.starts_with("Your previous response hit the output limit while still reasoning"));
}

TEST_CASE("Nothing is recovered once the user stopped the turn", "[reply-recovery]") {
    ReplyRecoveries recoveries;
    auto end = cut_at_limit();
    end.stop_requested = true;
    CHECK_FALSE(recoveries.plan(end));
    end.stop_requested = false;
    // The stopped reply spent no attempt.
    CHECK(recoveries.plan(end)->attempt.number == 1);
}

TEST_CASE("A reply that keeps tool calls goes on through its tools", "[reply-recovery]") {
    ReplyRecoveries recoveries;
    auto end = cut_at_limit();
    end.calls_streamed = true;
    CHECK_FALSE(recoveries.plan(end));
    // A failed reply cannot keep its calls, and a failure is not recovered.
    end.failed = true;
    CHECK_FALSE(end.keeps_calls());
    CHECK_FALSE(recoveries.plan(end));
}

TEST_CASE("A dropped connection resumes only an answer without calls in flight", "[reply-recovery]") {
    ReplyRecoveries recoveries;
    ReplyEnd end{.failed = true, .transport_cut = true, .text = "half an answer"};
    const auto recovery = recoveries.plan(end);
    REQUIRE(recovery);
    CHECK(recovery->kind == ReplyRecoveryKind::TransportCut);
    CHECK(recovery_notice(*recovery, end, "Kimi")
          == "\n[Kimi lost the connection before the answer finished; continuing automatically (1/3).]\n");

    end.calls_streamed = true;
    CHECK_FALSE(recoveries.plan(end));
    end.calls_streamed = false;
    end.incomplete_tool_call = true;
    CHECK_FALSE(recoveries.plan(end));
    end.incomplete_tool_call = false;
    end.server_tool_pending = true;
    CHECK_FALSE(recoveries.plan(end));
    end.server_tool_pending = false;
    end.text = "";
    CHECK_FALSE(recoveries.plan(end));
}

TEST_CASE("The provider's and the guard's loop cuts share one budget", "[reply-recovery]") {
    ReplyRecoveries recoveries;
    const ReplyEnd repeated{.stop_reason = kRepetitionStopReason};
    CHECK(recoveries.plan(repeated)->kind == ReplyRecoveryKind::Repetition);

    core::llm::ReplyLoopTrip trip;
    const ReplyEnd looped{.text = "before the loop", .loop = &trip};
    const auto second = recoveries.plan(looped);
    REQUIRE(second);
    CHECK(second->kind == ReplyRecoveryKind::ReplyLoop);
    CHECK(second->resumes);
    CHECK(second->attempt.number == 2);

    // A turn that keeps looping ends on a notice.
    const auto spent = recoveries.plan(looped);
    REQUIRE(spent);
    CHECK_FALSE(spent->resumes);
    CHECK(recovery_notice(*spent, looped, "Kimi")
          == "\n[" + core::llm::reply_loop_message(trip) + "]\n");
}

TEST_CASE("A turn the provider left open goes on with the provider's guidance", "[reply-recovery]") {
    ReplyRecoveries recoveries;
    const ReplyEnd filtered{
        .text = "part",
        .open_turn = OpenTurn::ContentFiltered,
        .open_turn_guidance = "Rephrase without the blocked content.",
    };
    for (int attempt = 1; attempt <= 3; ++attempt) {
        const auto recovery = recoveries.plan(filtered);
        REQUIRE(recovery);
        CHECK(recovery->resumes);
        CHECK(recovery->prompt == "Rephrase without the blocked content.");
    }
    const auto spent = recoveries.plan(filtered);
    REQUIRE(spent);
    CHECK_FALSE(spent->resumes);
    CHECK(recovery_notice(*spent, filtered, "Gemini")
          == "\n[Gemini blocked the response with a content filter, and the automatic continuation "
             "limit was reached. Send a message to continue.]");

    // An unfinished turn has its own, larger budget.
    const ReplyEnd unfinished{.text = "part", .open_turn = OpenTurn::Unfinished};
    const auto continued = recoveries.plan(unfinished);
    REQUIRE(continued);
    CHECK(continued->attempt.number == 1);
    CHECK(continued->attempt.limit == 5);
}

TEST_CASE("A reply the provider discarded is sent again with nothing of it kept",
          "[reply-recovery]") {
    ReplyRecoveries recoveries;
    // The schema cut the reply after a complete call: the call is not kept.
    const ReplyEnd discarded{
        .calls_streamed = true,
        .text = "I'll edit the file.",
        .stop_reason = "schema_enforcement_failed",
        .open_turn = OpenTurn::Discarded,
    };
    CHECK_FALSE(discarded.keeps_calls());
    for (int attempt = 1; attempt <= 2; ++attempt) {
        const auto recovery = recoveries.plan(discarded);
        REQUIRE(recovery);
        CHECK(recovery->kind == ReplyRecoveryKind::OpenTurn);
        CHECK(recovery->resumes);
        // No guidance: the same request goes again.
        CHECK(recovery->prompt.empty());
        CHECK(recovery_notice(*recovery, discarded, "Claude")
              == std::format("\n[Claude discarded a response that did not match the request's "
                             "schema; sending the request again ({}/2).]\n",
                             attempt));
    }
    const auto spent = recoveries.plan(discarded);
    REQUIRE(spent);
    CHECK_FALSE(spent->resumes);

    // Its budget is its own.
    const auto continued = recoveries.plan(ReplyEnd{.text = "part", .open_turn = OpenTurn::Unfinished});
    REQUIRE(continued);
    CHECK(continued->attempt.number == 1);
    CHECK(open_turn_name(OpenTurn::Discarded) == "discarded");
}

TEST_CASE("An empty reply is asked again unless something says why it is empty", "[reply-recovery]") {
    ReplyRecoveries recoveries;
    const auto empty = recoveries.plan(ReplyEnd{.text = "  \n"});
    REQUIRE(empty);
    CHECK(empty->kind == ReplyRecoveryKind::EmptyStop);

    CHECK_FALSE(recoveries.plan(ReplyEnd{.stop_reason = "refusal"}));
    CHECK_FALSE(recoveries.plan(ReplyEnd{.server_tool_pending = true}));
    CHECK_FALSE(recoveries.plan(ReplyEnd{.failed = true}));
}

TEST_CASE("Single-shot recoveries count on their own", "[reply-recovery]") {
    ReplyRecoveries recoveries;
    CHECK(recoveries.take_context_overflow());
    CHECK_FALSE(recoveries.take_context_overflow());

    CHECK(recoveries.take_unexpected_stop()->number == 1);
    const auto second = recoveries.take_unexpected_stop();
    REQUIRE(second);
    CHECK(unexpected_stop_status(*second, "Model")
          == "Model announced its next step and stopped; asking it to go on (2/2)");
    CHECK_FALSE(recoveries.take_unexpected_stop());

    for (int i = 0; i < 3; ++i) CHECK(recoveries.take_advisor_resume());
    CHECK_FALSE(recoveries.take_advisor_resume());
}

TEST_CASE("The notices a reply ends with", "[reply-recovery]") {
    CHECK(notice_subject("") == "Model");
    CHECK(empty_reply_notice(ReplyEnd{.incomplete_tool_call = true}, "Model")
          == "\n[Model ended this turn with no visible text or tool calls (stop_reason=unknown). "
             "The stream ended before the provider completed a tool call, so no tool was executed.]");
    CHECK(truncation_notice(ReplyEnd{.stop_reason = "max_tokens"}, "Kimi")
          == "\n\n[Kimi stopped because the response reached max_tokens; this answer may be incomplete.]");
    CHECK(truncation_notice(ReplyEnd{.stop_reason = "end_turn"}, "Kimi").empty());
}
