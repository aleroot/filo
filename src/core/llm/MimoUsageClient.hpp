#pragma once
#include "protocols/ApiProtocol.hpp"
#include <functional>
#include <memory>
#include <optional>
#include <string_view>

namespace core::llm {

/// Decodes a Token Plan gateway's `GET /platform/token_plan`: the credits of
/// the current billing period become the "30d" window, its end the reset and
/// subscription end, and `plan_code` the plan name. nullopt without a quota.
[[nodiscard]] std::optional<protocols::RateLimitInfo> parse_mimo_token_plan(std::string_view body);

/// Decodes the pay-as-you-go host's `GET /platform/balance` into a notice
/// with the money left. nullopt when the body names no balance.
[[nodiscard]] std::optional<protocols::RateLimitInfo> parse_mimo_balance(std::string_view body);

class IMimoUsageSource {
public:
    virtual ~IMimoUsageSource() = default;
    /// True when MiMo serves an account document for this host and key. Team
    /// keys (`ttp-`) have none: the endpoint covers individual plans only.
    [[nodiscard]] virtual bool available(
        std::string_view base_url, const cpr::Header& request_headers) const = 0;
    /// The account's quota, read with the chat request's own headers.
    /// nullopt = unknown.
    [[nodiscard]] virtual std::optional<protocols::RateLimitInfo> read(
        std::string_view base_url, const cpr::Header& request_headers) = 0;
};

using MimoUsageFetcher = std::function<std::optional<protocols::RateLimitInfo>(
    std::string_view base_url, const cpr::Header& request_headers)>;

/// Defaults to a shared source so protocol clones coalesce reads per account.
/// An injected fetcher creates an isolated cache for deterministic tests.
[[nodiscard]] std::shared_ptr<IMimoUsageSource> make_mimo_usage_source(
    MimoUsageFetcher fetcher = {});

} // namespace core::llm
