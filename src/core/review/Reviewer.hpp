#pragma once

#include "Types.hpp"

#include "../config/ConfigManager.hpp"

#include <expected>
#include <memory>
#include <string>
#include <string_view>

namespace core::agent {
class Agent;
}

namespace core::llm {
class LLMProvider;
}

namespace core::review {

/// The subagent profile whose provider/model also run /review and the
/// `review` tool, so one setting decides which model reviews.
inline constexpr std::string_view kReviewerProfile = "code-review";

struct ReviewerSelection {
    std::string provider;
    std::string model;
    /// The effort every review turn but the summary runs at:
    /// `subagents.code-review.reasoning_effort` when set ("" = the model's
    /// default), else kReviewEffort.
    std::string effort = std::string(kReviewEffort);
};

/// The conversation a review works for, which its reviewer chain avoids and
/// falls back to: the top-level conversation that launched the delegation
/// the review runs in, else @p session_agent's own. A review a code-review
/// worker runs is then reviewing the code that conversation wrote, and the
/// worker's own model is not mistaken for its author.
struct ReviewedConversation {
    std::string provider;
    std::string model;
};
[[nodiscard]] ReviewedConversation reviewed_conversation(const core::agent::Agent& session_agent);

/// The reviewers to try, in order: `subagents.code-review` (its provider and
/// model, then its `alternatives`, with `avoid_conversation` applied) closed
/// by the conversation's own model. A provider @p unavailable names is passed
/// over; the reviews pass core::llm::routing::model_chain_cooldowns().
[[nodiscard]] core::config::ModelChain
reviewer_chain(const core::config::AppConfig& config,
               std::string_view session_provider,
               std::string_view session_model,
               const core::config::CandidateCheck& unavailable = {});

/// @p requested alone, at the configured reviewer's effort: a model asked for
/// by name has no stand-in.
[[nodiscard]] core::config::ModelChain requested_reviewer(const core::config::AppConfig& config,
                                                          const core::config::ModelChoice& requested,
                                                          std::string_view session_provider,
                                                          std::string_view session_model);

/// A usable candidate as a reviewer: the review runs at its effort, else at
/// kReviewEffort.
[[nodiscard]] ReviewerSelection selection_of(const core::config::ModelCandidate& candidate);

/// What the review UI shows: empty when the conversation's own model reviews,
/// the model when only the model differs, "provider · model" otherwise.
[[nodiscard]] std::string reviewer_label(const ReviewerSelection& reviewer,
                                         std::string_view session_provider,
                                         std::string_view session_model);

struct Reviewer {
    std::shared_ptr<core::llm::LLMProvider> provider;
    ReviewerSelection selection;
    std::string label;
};

/// Acquires @p candidate (usable) as a reviewer: its own provider instance
/// (a fork of the conversation's when the provider is the same), so no
/// review request shares one with the conversation's. Fails when its
/// provider is not available.
[[nodiscard]] std::expected<Reviewer, std::string>
acquire_reviewer(const core::agent::Agent& session_agent,
                 const core::config::ModelCandidate& candidate);

/// The first reviewer of reviewer_chain that can be acquired, for a review
/// that runs as one turn; fails with every reason when none can.
[[nodiscard]] std::expected<Reviewer, std::string>
resolve_reviewer(const core::agent::Agent& session_agent);

/// The conversation's own provider and model as the reviewer (empty label),
/// on its own provider instance. The fallback when the configured reviewer
/// cannot be reached, and the hedge when it goes quiet.
[[nodiscard]] Reviewer conversation_reviewer(const core::agent::Agent& session_agent);

/// An isolated agent of `session_agent` that runs on the reviewer's
/// provider and model with the review system prompt in place of the
/// conversation's, and without its memories, project instructions or
/// repository snapshot (a review unit is given its exact input). Null when
/// the reviewer has no provider.
[[nodiscard]] std::shared_ptr<core::agent::Agent>
make_review_agent(const core::agent::Agent& session_agent, const Reviewer& reviewer);

} // namespace core::review
