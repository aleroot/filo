#pragma once

/**
 * @file ReplyRecovery.hpp
 * @brief How a turn goes on from a reply that ended badly.
 *
 * A reply can end cut short (an output limit, a lost connection, a loop), left
 * open by the provider, or with nothing in it. Each has a recovery: the turn
 * keeps what arrived and asks the model to go on, a bounded number of times
 * per turn. ReplyRecoveries counts those attempts and picks the recovery a
 * reply calls for; the notices say what happened. Nothing here touches the
 * conversation: the Agent applies the plan.
 */

#include "../llm/Models.hpp"
#include "../llm/ReplyLoopGuard.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace core::agent {

/// The stop reason of a reply the provider cut for repeating itself.
inline constexpr std::string_view kRepetitionStopReason = "repetition_truncation";

/// After a reply that announced its next action and then ended (oh-my-pi
/// unexpected-stop-retry.md).
inline constexpr std::string_view kUnexpectedStopRetryPrompt =
    "You said you would continue with a tool call or another action, but your response ended "
    "there. The task is not finished: make the next tool call now, without repeating your "
    "earlier analysis. If no tool is needed, give the final answer now.";

/// How a reply ended, as the recoveries read it.
struct ReplyEnd {
    bool failed = false;
    /// The connection was lost mid-reply.
    bool transport_cut = false;
    bool stop_requested = false;
    /// Complete tool calls arrived.
    bool calls_streamed = false;
    std::string_view text;
    std::string_view stop_reason;
    bool incomplete_tool_call = false;
    bool server_tool_pending = false;
    core::llm::OpenTurn open_turn = core::llm::OpenTurn::None;
    /// What the provider asks the model to hear when it left the turn open.
    std::string_view open_turn_guidance;
    /// Set when the loop guard cut the reply.
    const core::llm::ReplyLoopTrip* loop = nullptr;

    /// A failed, stopped or discarded reply cannot commit the calls it streamed.
    [[nodiscard]] bool keeps_calls() const noexcept {
        return calls_streamed && !failed && !stop_requested && !discarded();
    }
    /// The provider discarded the reply: none of it is kept.
    [[nodiscard]] bool discarded() const noexcept {
        return open_turn == core::llm::OpenTurn::Discarded;
    }
    /// The reply was cut at an output limit, or mid tool call.
    [[nodiscard]] bool truncated() const noexcept;
};

/// One attempt of a bounded recovery.
struct RecoveryAttempt {
    int number = 0;
    int limit = 0;
};

enum class ReplyRecoveryKind : std::uint8_t {
    OutputLimit,
    /// The provider cut the reply for repeating itself.
    Repetition,
    TransportCut,
    /// The loop guard cut the reply.
    ReplyLoop,
    /// The provider left the turn open (StreamChunk::open_turn).
    OpenTurn,
    /// No answer and no tool call, and nothing says why.
    EmptyStop,
};

/// What a turn does about a reply that ended badly.
struct ReplyRecovery {
    ReplyRecoveryKind kind = ReplyRecoveryKind::OutputLimit;
    /// Go on from what arrived. False when the turn spent its attempts at a
    /// reply loop or an open turn: the reply then ends with a notice.
    bool resumes = true;
    RecoveryAttempt attempt;
    /// What the model is asked to go on with.
    std::string_view prompt;
};

/// The recoveries one turn may still take, each kind counted on its own.
class ReplyRecoveries {
public:
    /// The recovery a finished reply calls for, counted against the turn;
    /// empty when the reply stands as it is.
    [[nodiscard]] std::optional<ReplyRecovery> plan(const ReplyEnd& end);

    /// Compacting and sending again, after the provider refused the request
    /// as larger than its context window.
    [[nodiscard]] std::optional<RecoveryAttempt> take_context_overflow();
    /// Sending the turn again so the provider finishes a paused advisor call.
    [[nodiscard]] std::optional<RecoveryAttempt> take_advisor_resume();
    /// Asking again after a reply that announced its next action and ended.
    [[nodiscard]] std::optional<RecoveryAttempt> take_unexpected_stop();

private:
    int output_limit_ = 0;
    int transport_cut_ = 0;
    /// Shared by a reply the provider and one the loop guard cut for looping.
    int reply_loop_ = 0;
    int turn_continuation_ = 0;
    int content_filter_ = 0;
    int discarded_ = 0;
    int empty_stop_ = 0;
    int unexpected_stop_ = 0;
    int context_overflow_ = 0;
    int advisor_resume_ = 0;
};

/// Who a notice names: the provider, or "Model" when it has no name.
[[nodiscard]] std::string notice_subject(std::string_view provider_name);

/// The status line of a recovery the turn takes, or, when its attempts are
/// spent, the notice the reply ends with.
[[nodiscard]] std::string recovery_notice(const ReplyRecovery& recovery,
                                          const ReplyEnd& end,
                                          std::string_view subject);

/// Ends a reply with no text and no tool call: what the provider said, and why
/// that may be.
[[nodiscard]] std::string empty_reply_notice(const ReplyEnd& end, std::string_view subject);

/// Ends a reply that was cut short; empty when it was not.
[[nodiscard]] std::string truncation_notice(const ReplyEnd& end, std::string_view subject);

[[nodiscard]] std::string unexpected_stop_status(RecoveryAttempt attempt, std::string_view subject);

[[nodiscard]] std::string context_overflow_status(std::string_view subject);

/// The journal's name for why the provider left a turn open; empty for none.
[[nodiscard]] std::string_view open_turn_name(core::llm::OpenTurn open_turn) noexcept;

} // namespace core::agent
