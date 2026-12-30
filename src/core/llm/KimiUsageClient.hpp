#pragma once
#include "protocols/RateLimitInfo.hpp"

#include <cpr/cprtypes.h>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace core::llm {

/// Pure decoder for the Kimi Code `/usages` quota model (kimi-code
/// packages/oauth/src/managed-usage.ts, #3787): `usages.limit_5h`,
/// `usages.limit_7d` and `usages.limit_month_total`, each a `used_ratio` with
/// an ISO `reset_time`, become the windows "5h", "7d" and "30d"; a positive
/// `boosterWallet` becomes the Extra Usage balance. A window the plan does not
/// have is absent, never zero. nullopt when the body carries no window.
[[nodiscard]] std::optional<protocols::RateLimitInfo> parse_kimi_usages(std::string_view body);

/// Plan name from the Kimi Code `/me` profile (`user_level_name`, e.g. "Pro"),
/// as the status line shows it ("Kimi Pro"); empty when the profile names none.
[[nodiscard]] std::string parse_kimi_plan_label(std::string_view body);

class IKimiUsageSource {
public:
    virtual ~IKimiUsageSource() = default;
    /// The account's quota on `base_url`, read with the chat request's own
    /// headers (bearer token and device identity). nullopt = unknown.
    [[nodiscard]] virtual std::optional<protocols::RateLimitInfo> read(
        std::string_view base_url, const cpr::Header& request_headers) = 0;
};

/// Fetch one account's quota; implementations must bound their network work
/// and permit concurrent calls for different accounts.
using KimiUsageFetcher = std::function<std::optional<protocols::RateLimitInfo>(
    std::string_view base_url, const cpr::Header& request_headers)>;

/// Defaults to a shared source so protocol clones coalesce reads per account.
/// An injected fetcher creates an isolated cache for deterministic tests.
[[nodiscard]] std::shared_ptr<IKimiUsageSource> make_kimi_usage_source(
    KimiUsageFetcher fetcher = {});

} // namespace core::llm
