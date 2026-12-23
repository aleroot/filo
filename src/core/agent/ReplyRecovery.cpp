#include "ReplyRecovery.hpp"

#include "../utils/StringUtils.hpp"

#include <format>

namespace core::agent {

namespace {

constexpr int kMaxOutputRecoveryLimit = 3;
/// How many times one turn may resume a cut answer.
constexpr int kMaxTransportCutRecoveryLimit = 3;
/// A request still too large after one compaction will not fit after another.
constexpr int kMaxContextOverflowRecoveryLimit = 1;
/// How many times one turn may continue after the provider left it open.
constexpr int kMaxTurnContinuationLimit = 5;
/// How many times one turn may ask again after a content filter blocked the
/// response, as Filo's other recoveries do.
constexpr int kMaxContentFilterRetryLimit = 3;
/// How many times one turn may send a request again after the provider
/// discarded its response for not matching the request's schema. Anthropic
/// advises a limited retry: sending it again rarely helps when the prompt and
/// the schema disagree.
constexpr int kMaxDiscardedReplyRetryLimit = 2;
/// How many times one turn may resume a paused server-side advisor call.
constexpr int kMaxAdvisorResumes = 3;
/// How many times one turn may go on from before a loop in the reply.
constexpr int kMaxReplyLoopRecoveryLimit = 2;
/// How many times one turn may ask again after a reply with nothing in it.
constexpr int kMaxEmptyStopRetryLimit = 3;
/// How many times one turn may ask again after a reply that announced its
/// next action and then ended.
constexpr int kMaxUnexpectedStopRetryLimit = 2;

constexpr std::string_view kMaxOutputRecoveryPrompt =
    "Output token limit hit. Resume directly with the next unfinished action or text. "
    "Do not apologize or recap. If a tool call was cut off, emit it again in smaller pieces: "
    "write a minimal working version of a large file first and extend it with later edits.";
/// After a cut that came while the model was still reasoning: everything it
/// planned, tool calls included, is gone, and planning the whole task again
/// fails the same way (oh-my-pi length-stop-retry.md).
constexpr std::string_view kMaxOutputReasoningRecoveryPrompt =
    "Your previous response hit the output limit while still reasoning, so it produced no "
    "answer and no tool call. Planning the whole task again in your reasoning fails the same "
    "way. Reason only about the next step, then take it. For a large deliverable (a file, a "
    "document, a long answer), write a minimal working version now and extend it with later "
    "edits.";
constexpr std::string_view kTransportCutRecoveryPrompt =
    "The connection dropped mid-response. Resume directly with the next unfinished text. "
    "Do not apologize or recap; continue from where the answer stopped, and do not repeat "
    "what you already wrote.";
/// After a reply cut for looping (oh-my-pi thinking-loop-continuation.md).
constexpr std::string_view kReplyLoopRecoveryPrompt =
    "Your previous response was cut off because it began repeating near-identical content "
    "without progress; what you wrote before the repetition is kept. Stop deliberating and "
    "respond now: if the next step needs a tool, call it; otherwise give your complete final "
    "answer. Do not repeat or resume the repeated content.";
/// After a reply with no answer and no tool call (oh-my-pi empty-stop-retry.md).
constexpr std::string_view kEmptyStopRetryPrompt =
    "Your previous response ended without an answer or a tool call, and the task is not "
    "finished. Continue with the next required tool call, or with a final answer for the user.";

/// How the agent goes on with a turn the provider left open: what the notice
/// says happened and how often one turn may do it. What the model is asked
/// comes from the provider (StreamChunk::open_turn_guidance).
struct OpenTurnRecovery {
    std::string_view what_happened;
    std::string_view next_action;
    int limit = 0;
};

[[nodiscard]] constexpr OpenTurnRecovery open_turn_recovery(core::llm::OpenTurn open_turn) noexcept {
    if (open_turn == core::llm::OpenTurn::ContentFiltered) {
        return {
            .what_happened = "blocked the response with a content filter",
            .next_action = "asking for a permitted alternative",
            .limit = kMaxContentFilterRetryLimit,
        };
    }
    if (open_turn == core::llm::OpenTurn::Discarded) {
        return {
            .what_happened = "discarded a response that did not match the request's schema",
            .next_action = "sending the request again",
            .limit = kMaxDiscardedReplyRetryLimit,
        };
    }
    return {
        .what_happened = "stopped before finishing the turn",
        .next_action = "continuing automatically",
        .limit = kMaxTurnContinuationLimit,
    };
}

[[nodiscard]] bool is_truncation_stop_reason(std::string_view stop_reason) noexcept {
    return stop_reason == "max_tokens" || stop_reason == "model_context_window_exceeded";
}

/// Counts one more attempt; empty, counting nothing, once @p limit is spent.
[[nodiscard]] std::optional<RecoveryAttempt> take(int& used, int limit) noexcept {
    if (used >= limit) return std::nullopt;
    return RecoveryAttempt{.number = ++used, .limit = limit};
}

[[nodiscard]] ReplyRecovery resume(ReplyRecoveryKind kind, RecoveryAttempt attempt,
                                   std::string_view prompt) noexcept {
    return {.kind = kind, .resumes = true, .attempt = attempt, .prompt = prompt};
}

[[nodiscard]] ReplyRecovery give_up(ReplyRecoveryKind kind, int used, int limit) noexcept {
    return {.kind = kind, .resumes = false, .attempt = {.number = used, .limit = limit}};
}

[[nodiscard]] std::string empty_reply_detail(const ReplyEnd& end) {
    if (end.incomplete_tool_call) {
        return " The stream ended before the provider completed a tool call, so no tool was executed.";
    }
    if (end.stop_reason == "tool_use") {
        return " The provider reported tool_use, but Filo did not receive a complete tool call.";
    }
    if (end.server_tool_pending) {
        return " The provider paused a server-tool turn before producing client-visible output.";
    }
    if (end.stop_reason == "refusal") {
        return " The provider refused the request without returning displayable text.";
    }
    if (is_truncation_stop_reason(end.stop_reason)) {
        return " The response hit the configured output limit before Filo received a complete text block or tool call.";
    }
    return {};
}

} // namespace

bool ReplyEnd::truncated() const noexcept {
    return incomplete_tool_call || is_truncation_stop_reason(stop_reason);
}

std::optional<ReplyRecovery> ReplyRecoveries::plan(const ReplyEnd& end) {
    if (end.stop_requested) return std::nullopt;
    const bool answer_only = !end.failed && !end.keeps_calls();

    if (answer_only && end.truncated()) {
        if (const auto attempt = take(output_limit_, kMaxOutputRecoveryLimit)) {
            // Cut while still reasoning: everything it planned is gone.
            const bool reasoning_only = end.text.empty() && !end.incomplete_tool_call;
            return resume(ReplyRecoveryKind::OutputLimit, *attempt,
                          reasoning_only ? kMaxOutputReasoningRecoveryPrompt
                                         : kMaxOutputRecoveryPrompt);
        }
    }
    // The provider itself saw the reply repeat and cut it, before the local
    // loop guard did.
    if (answer_only && end.stop_reason == kRepetitionStopReason) {
        if (const auto attempt = take(reply_loop_, kMaxReplyLoopRecoveryLimit)) {
            return resume(ReplyRecoveryKind::Repetition, *attempt, kReplyLoopRecoveryPrompt);
        }
    }
    // What arrived before the connection dropped is a prefix of the answer.
    // A cut with a tool call in flight is left alone: a user turn in the
    // middle of a call is a sequence providers reject.
    if (end.transport_cut && !end.calls_streamed && !end.incomplete_tool_call
        && !end.server_tool_pending && !end.text.empty()) {
        if (const auto attempt = take(transport_cut_, kMaxTransportCutRecoveryLimit)) {
            return resume(ReplyRecoveryKind::TransportCut, *attempt, kTransportCutRecoveryPrompt);
        }
    }
    // What came before the loop stays and the model is asked to act on it
    // now, as oh-my-pi's thinking-loop guard does; a turn that keeps looping
    // ends.
    if (end.loop) {
        if (const auto attempt = take(reply_loop_, kMaxReplyLoopRecoveryLimit)) {
            return resume(ReplyRecoveryKind::ReplyLoop, *attempt, kReplyLoopRecoveryPrompt);
        }
        return give_up(ReplyRecoveryKind::ReplyLoop, reply_loop_, kMaxReplyLoopRecoveryLimit);
    }
    // The model paused before finishing, the server interrupted it, or a
    // content filter blocked the answer. Calls in flight run through the tool
    // path, which also continues the turn.
    if (answer_only && end.open_turn != core::llm::OpenTurn::None) {
        const auto limit = open_turn_recovery(end.open_turn).limit;
        int& used = end.open_turn == core::llm::OpenTurn::ContentFiltered ? content_filter_
                    : end.discarded()                                     ? discarded_
                                                                          : turn_continuation_;
        if (const auto attempt = take(used, limit)) {
            return resume(ReplyRecoveryKind::OpenTurn, *attempt, end.open_turn_guidance);
        }
        return give_up(ReplyRecoveryKind::OpenTurn, used, limit);
    }
    // No answer and no tool call while nothing says why (a refusal, a paused
    // server tool and the cuts above do): asked again instead of ending the
    // turn on nothing, as oh-my-pi does.
    if (answer_only && core::utils::str::trim_ascii_view(end.text).empty() && !end.truncated()
        && end.stop_reason != kRepetitionStopReason && end.stop_reason != "refusal"
        && !end.server_tool_pending) {
        if (const auto attempt = take(empty_stop_, kMaxEmptyStopRetryLimit)) {
            return resume(ReplyRecoveryKind::EmptyStop, *attempt, kEmptyStopRetryPrompt);
        }
    }
    return std::nullopt;
}

std::optional<RecoveryAttempt> ReplyRecoveries::take_context_overflow() {
    return take(context_overflow_, kMaxContextOverflowRecoveryLimit);
}

std::optional<RecoveryAttempt> ReplyRecoveries::take_advisor_resume() {
    return take(advisor_resume_, kMaxAdvisorResumes);
}

std::optional<RecoveryAttempt> ReplyRecoveries::take_unexpected_stop() {
    return take(unexpected_stop_, kMaxUnexpectedStopRetryLimit);
}

std::string notice_subject(std::string_view provider_name) {
    return provider_name.empty() ? std::string("Model") : std::string(provider_name);
}

std::string recovery_notice(const ReplyRecovery& recovery,
                            const ReplyEnd& end,
                            std::string_view subject) {
    const auto [number, limit] = recovery.attempt;
    switch (recovery.kind) {
    case ReplyRecoveryKind::OutputLimit:
        return std::format("\n[{} hit an output limit; continuing automatically ({}/{}).]\n",
                           subject, number, limit);
    case ReplyRecoveryKind::Repetition:
        return std::format("\n[{} cut its reply for repeating itself; continuing ({}/{}).]\n",
                           subject, number, limit);
    case ReplyRecoveryKind::TransportCut:
        return std::format(
            "\n[{} lost the connection before the answer finished; continuing automatically ({}/{}).]\n",
            subject, number, limit);
    case ReplyRecoveryKind::ReplyLoop:
        if (!end.loop) return {};
        return recovery.resumes
            ? std::format("\n[{}: {}. Continuing from before the loop ({}/{}).]\n",
                          subject, core::llm::reply_loop_description(*end.loop), number, limit)
            : "\n[" + core::llm::reply_loop_message(*end.loop) + "]\n";
    case ReplyRecoveryKind::OpenTurn: {
        const auto open = open_turn_recovery(end.open_turn);
        return recovery.resumes
            ? std::format("\n[{} {}; {} ({}/{}).]\n",
                          subject, open.what_happened, open.next_action, number, limit)
            : std::format("\n[{} {}, and the automatic continuation limit was reached. "
                          "Send a message to continue.]",
                          subject, open.what_happened);
    }
    case ReplyRecoveryKind::EmptyStop:
        return std::format(
            "\n[{} ended its reply without an answer or a tool call; asking it to continue ({}/{}).]\n",
            subject, number, limit);
    }
    return {};
}

std::string empty_reply_notice(const ReplyEnd& end, std::string_view subject) {
    return std::format("\n[{} ended this turn with no visible text or tool calls (stop_reason={}).{}]",
                       subject,
                       end.stop_reason.empty() ? std::string_view("unknown") : end.stop_reason,
                       empty_reply_detail(end));
}

std::string truncation_notice(const ReplyEnd& end, std::string_view subject) {
    if (end.incomplete_tool_call) {
        return std::format("\n\n[{} stopped before completing a tool call; no tool was executed.]",
                           subject);
    }
    if (end.stop_reason == "max_tokens") {
        return std::format("\n\n[{} stopped because the response reached max_tokens; this answer may be incomplete.]",
                           subject);
    }
    if (end.stop_reason == kRepetitionStopReason) {
        return std::format("\n\n[{} stopped because the reply kept repeating itself; this answer may be incomplete.]",
                           subject);
    }
    if (end.stop_reason == "model_context_window_exceeded") {
        return std::format("\n\n[{} stopped because the model context window was exceeded; this answer may be incomplete.]",
                           subject);
    }
    return {};
}

std::string unexpected_stop_status(RecoveryAttempt attempt, std::string_view subject) {
    return std::format("{} announced its next step and stopped; asking it to go on ({}/{})",
                       subject, attempt.number, attempt.limit);
}

std::string context_overflow_status(std::string_view subject) {
    return std::format(
        "\n[{} refused the request as larger than its context window; compacting the "
        "conversation and sending it again.]\n",
        subject);
}

std::string_view open_turn_name(core::llm::OpenTurn open_turn) noexcept {
    switch (open_turn) {
    case core::llm::OpenTurn::Unfinished: return "unfinished";
    case core::llm::OpenTurn::Interrupted: return "interrupted";
    case core::llm::OpenTurn::ContentFiltered: return "content_filtered";
    case core::llm::OpenTurn::Discarded: return "discarded";
    case core::llm::OpenTurn::None: break;
    }
    return {};
}

} // namespace core::agent
