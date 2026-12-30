#pragma once

/**
 * @file AccountUsageSource.hpp
 * @brief Quota read from a provider's account endpoint beside its chat API.
 *
 * Some providers answer chat requests with no plan state (MiMo, Mistral), so
 * the quota comes from a separate document read with the request's own
 * headers. IAccountUsageSource is that read; AccountUsageReading is what a
 * protocol keeps per request: a reading started with the request, taken after
 * the reply, or taken alone for a status refresh.
 */

#include "UsagePrefetch.hpp"
#include "protocols/RateLimitInfo.hpp"

#include <cpr/cprtypes.h>

#include <chrono>
#include <functional>
#include <memory>
#include <optional>
#include <string_view>

namespace core::llm {

class IAccountUsageSource {
public:
    virtual ~IAccountUsageSource() = default;
    /// Whether this host and credential have an account document at all.
    [[nodiscard]] virtual bool available(
        std::string_view base_url, const cpr::Header& request_headers) const = 0;
    /// The account's quota, read with the chat request's own headers.
    /// nullopt = unknown.
    [[nodiscard]] virtual std::optional<protocols::RateLimitInfo> read(
        std::string_view base_url, const cpr::Header& request_headers) = 0;
};

/// One uncached read; must bound its network work and allow concurrent calls.
using AccountUsageFetcher = std::function<std::optional<protocols::RateLimitInfo>(
    std::string_view base_url, const cpr::Header& request_headers)>;
using AccountUsageAvailability = std::function<bool(
    std::string_view base_url, const cpr::Header& request_headers)>;

/// A source that keeps each account's reading for @p ttl, so protocol clones
/// and concurrent streams share one read. Accounts are told apart by host and
/// a hash of the request's credential headers.
[[nodiscard]] std::shared_ptr<IAccountUsageSource> make_cached_account_usage_source(
    AccountUsageAvailability available,
    AccountUsageFetcher fetch,
    std::chrono::steady_clock::duration ttl = std::chrono::seconds(60));

/// Copies what an account document says into a reading taken from the chat
/// response: its windows, plan details and period end. A limit either side
/// reports stays reported.
void merge_account_usage(protocols::RateLimitInfo& into, protocols::RateLimitInfo usage);

/// A protocol's per-request use of an IAccountUsageSource.
class AccountUsageReading {
public:
    explicit AccountUsageReading(std::shared_ptr<IAccountUsageSource> source)
        : source_(std::move(source)) {}

    [[nodiscard]] const std::shared_ptr<IAccountUsageSource>& source() const noexcept {
        return source_;
    }

    /// Drops the previous request's reading and starts this one's.
    void start(std::string_view base_url, const cpr::Header& request_headers);

    /// After the reply: merges the reading started with the request (or a
    /// fresh one) into @p into.
    void merge_into(protocols::RateLimitInfo& into,
                    std::string_view base_url,
                    const cpr::Header& request_headers);

    /// Without a model request, as `/usage` asks.
    [[nodiscard]] protocols::QuotaReading refresh(protocols::RateLimitInfo& into,
                                                  std::string_view base_url,
                                                  const cpr::Header& request_headers);

private:
    std::shared_ptr<IAccountUsageSource> source_;
    UsagePrefetch prefetch_;
};

} // namespace core::llm
