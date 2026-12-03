#pragma once

#include "Types.hpp"

#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace core::review {

[[nodiscard]] std::string uncommitted_task();
[[nodiscard]] std::string staged_task();
[[nodiscard]] std::string base_branch_task(std::string_view branch,
                                           std::string_view merge_base_sha);
[[nodiscard]] std::string base_branch_backup_task(std::string_view branch);
[[nodiscard]] std::string against_ref_task(std::string_view ref);
[[nodiscard]] std::string committed_range_task(const CommittedRange& range);
[[nodiscard]] std::string commit_task(std::string_view sha, std::string_view title);

[[nodiscard]] std::string build_plan_prompt(const CampaignInput& input,
                                            const ReviewGroup& group);

[[nodiscard]] std::string build_review_prompt(const CampaignInput& input,
                                              const ReviewGroup& group,
                                              std::span<const RiskItem> risks,
                                              bool tools_available = false);

/// The review turn sent as the next message of the unit's risk-pass
/// conversation: the git context is already there, so it is not sent again.
[[nodiscard]] std::string build_review_followup_prompt(const CampaignInput& input,
                                                       const ReviewGroup& group,
                                                       bool tools_available);

/// Asks the reviewer, in the conversation that produced @p findings, to
/// confirm or refute each by reading the code it depends on. Answered by
/// parse_verdicts; finding i is listed as [i+1].
[[nodiscard]] std::string build_verification_prompt(std::span<const Finding> findings);

[[nodiscard]] std::string_view review_rubric() noexcept;

/// The review engine's system prompt: the reviewer's role, the rubric and
/// the answer schema. The same for every unit, so it is a cached prefix.
[[nodiscard]] std::string_view review_system_prompt() noexcept;

} // namespace core::review
