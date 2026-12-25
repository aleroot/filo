#pragma once

/**
 * @file MistralUsageClient.hpp
 * @brief The Vibe plan's usage, read as mistral-vibe 3.2.9 reads it
 *        (vibe/app_server/_billing.py): `GET /v1/billing/subscription` names
 *        the plan, `GET /v1/billing/budget` the share of the monthly Vibe Code
 *        allowance used and of the windows inside it, such as the week.
 */

#include "AccountUsageSource.hpp"

#include <memory>
#include <optional>
#include <string_view>

namespace core::llm {

/// The month becomes the "30d" window and the week "7d"; the plan becomes the
/// tier label. Either body may be empty (a 403 on the budget is a member
/// without the usage permission, a 404 a host without billing). nullopt when
/// neither says anything.
[[nodiscard]] std::optional<protocols::RateLimitInfo> parse_mistral_billing(
    std::string_view subscription_body, std::string_view budget_body);

/// Available on Mistral's API hosts for an authenticated request. Defaults to
/// a shared source so protocol clones coalesce reads per account; an injected
/// fetcher creates an isolated cache for deterministic tests.
[[nodiscard]] std::shared_ptr<IAccountUsageSource> make_mistral_usage_source(
    AccountUsageFetcher fetcher = {});

} // namespace core::llm
