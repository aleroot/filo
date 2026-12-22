#pragma once

// Wording of the prompt-cache questions and notices, and the mapping from a
// chosen label back to an action. Kept apart from PromptCacheWatch so the
// text is written once, read once, and testable without threads or a TUI.

#include "QuestionDialogController.hpp"
#include "core/agent/Agent.hpp"
#include "core/agent/PromptCacheGuard.hpp"
#include "core/llm/CodexRateCard.hpp"
#include "core/tools/AskUserQuestionTool.hpp"

#include <optional>
#include <string>
#include <string_view>

namespace tui::prompt_cache {

/// What to do with a prompt whose heavy cache has expired.
enum class SendChoice {
    Send,
    CompactThenSend,
    Cancel,
};

/// What to do with an idle heavy cache that is about to expire.
enum class ExpiryChoice {
    KeepWarm,
    CompactNow,
    LetExpire,
};

inline constexpr std::string_view kCompactThenSendLabel = "Compact, then send";
inline constexpr std::string_view kSendAnywayLabel = "Send anyway";
inline constexpr std::string_view kCancelLabel = "Cancel";
inline constexpr std::string_view kKeepWarmLabel = "Keep warm";
inline constexpr std::string_view kCompactNowLabel = "Compact now";
inline constexpr std::string_view kLetExpireLabel = "Let it expire";

/// Asked before a prompt re-writes an expired heavy cache.
[[nodiscard]] core::tools::QuestionItem send_question(
    const core::agent::PromptCacheAssessment& assessment);

/// The journal's name for @p choice.
[[nodiscard]] std::string_view to_string(SendChoice choice);

/// Asked when "Compact, then send" could not compact, before the prompt
/// re-writes the whole cache after all. Answered with send_choice.
[[nodiscard]] core::tools::QuestionItem uncompacted_send_question(
    const core::agent::PromptCacheAssessment& assessment);

/// Dismissing the question cancels: nothing is sent without an answer.
[[nodiscard]] SendChoice send_choice(
    const std::optional<QuestionDialogAnswers>& answers);

/// Offered shortly before an idle heavy cache expires. "Keep warm" is listed
/// only when @p can_keep_warm.
[[nodiscard]] core::tools::QuestionItem expiry_question(
    const core::agent::PromptCacheAssessment& assessment,
    bool can_keep_warm);

/// Dismissing the notice lets the cache expire.
[[nodiscard]] ExpiryChoice expiry_choice(
    const std::optional<QuestionDialogAnswers>& answers);

/// Transcript line when an unanswered notice outlived the cache.
[[nodiscard]] std::string expired_notice(
    const core::agent::PromptCacheAssessment& assessment);

/// Which automatic renewal a keep-warm request was, out of how many.
struct AutoRenewal {
    int number = 0;
    int budget = 0;
};

/// Transcript line reporting a keep-warm request; @p renewal is set when it
/// ran without asking.
[[nodiscard]] std::string keep_warm_notice(
    const core::agent::Agent::PromptCacheRefresh& refresh,
    const core::llm::PromptCacheProfile& profile,
    std::optional<AutoRenewal> renewal = std::nullopt);

/// Transcript line when a prompt was cancelled before it was sent.
[[nodiscard]] std::string not_sent_notice();

/// Transcript line when the user stopped "Compact, then send" while it
/// compacted: the prompt was not sent.
[[nodiscard]] std::string compaction_stopped_notice();

/// Transcript line when a prompt after the cache expired used the summary
/// written while the session was idle.
[[nodiscard]] std::string idle_compaction_used_notice();

/// What a switch costs the first request on the target, when the picker can
/// price it: plan credits when the target's plan publishes them, else USD
/// per million uncached input tokens, else (@p plan_quota) the plan's
/// unpublished quota.
struct SwitchPrice {
    std::optional<double> usd_per_million;
    bool plan_quota = false;
    /// The target model's plan rates at the tier it would be sent at.
    std::optional<core::llm::PlanCreditRates> target_credits;
    /// The current model's plan rates, when it bills the same plan's credits:
    /// the hint then says how many times dearer or cheaper the target is.
    std::optional<core::llm::PlanCreditRates> current_credits;
};

/// Short note beside a model in the picker: whether switching to it keeps a
/// warm cache, and what it re-sends otherwise. Empty when switching costs
/// nothing extra over staying.
[[nodiscard]] std::string switch_hint(const core::agent::SwitchCacheEstimate& estimate,
                                      const SwitchPrice& price);

/// Sentence after an effort change that leaves the conversation's warm cache
/// behind. Empty when the provider's cache does not depend on the effort, or
/// when there is no heavy warm cache to lose.
[[nodiscard]] std::string effort_switch_note(
    const core::agent::PromptCacheAssessment& assessment);

/// Transcript line when "compact, then switch" could not compact and switched
/// with the whole history.
[[nodiscard]] std::string compact_before_switch_skipped_notice();

} // namespace tui::prompt_cache
