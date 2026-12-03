#pragma once

#include "UsageResets.hpp"

#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

/// Claude's usage-limit reset grants (Claude Code's `cedar_ember` program):
/// read with `GET /api/oauth/usage?cedar_ember=1`, spent with
/// `POST /api/organizations/{org}/reset_rate_limits`. The server lists grants
/// only to a Claude Code client, so requests carry its User-Agent.
namespace core::llm::claude {

/// The grants of a usage body's `cedar_ember` block with resets left, the one
/// a claim spends (`next_grant_id`) first; only that one can be claimable.
[[nodiscard]] std::vector<UsageResetOffer> parse_reset_grants(std::string_view usage_body);

/// `organization.uuid` of a `GET /api/oauth/profile` body; empty when absent.
[[nodiscard]] std::string parse_profile_organization(std::string_view profile_body);

/// The answer of a `reset_rate_limits` claim.
[[nodiscard]] UsageResetOutcome parse_reset_claim(long status, std::string_view body);

/// The JSON body of a claim of @p grant_id.
[[nodiscard]] std::string reset_claim_body(std::string_view grant_id,
                                           std::string_view request_id);

/// Reset grants of the Claude subscription signed in at @p base_url; nothing
/// for any host but the first-party API.
[[nodiscard]] std::shared_ptr<IUsageResets> make_usage_resets(
    std::string_view base_url, UsageResetCredentialSource credentials,
    UsageResetTransport transport = {});

} // namespace core::llm::claude
