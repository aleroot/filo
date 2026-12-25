#include "AccountUsageSource.hpp"

#include "transport/HttpHeaderUtils.hpp"
#include "UsageSnapshotCache.hpp"
#include "core/utils/Crypto.hpp"

#include <string>
#include <utility>

namespace core::llm {
using protocols::QuotaReading;
using protocols::RateLimitInfo;
namespace {

/// Host and credential: one entry per account, whatever else the request sends.
[[nodiscard]] std::string account_identity(std::string_view base_url, const cpr::Header& headers) {
    while (base_url.ends_with('/')) base_url.remove_suffix(1);
    const std::string credential = transport::find_header(headers, "Authorization").value_or("")
        + '\n' + transport::find_header(headers, "api-key").value_or("");
    return std::string(base_url) + '|' + core::utils::crypto::sha256_hex(credential);
}

class CachedAccountUsageSource final : public IAccountUsageSource {
public:
    CachedAccountUsageSource(AccountUsageAvailability available,
                             AccountUsageFetcher fetch,
                             std::chrono::steady_clock::duration ttl)
        : available_(std::move(available)), fetch_(std::move(fetch)), cache_(ttl) {}

    bool available(std::string_view base_url, const cpr::Header& headers) const override {
        return available_(base_url, headers);
    }

    std::optional<RateLimitInfo> read(std::string_view base_url, const cpr::Header& headers) override {
        if (!available(base_url, headers)) return std::nullopt;
        return cache_.get(account_identity(base_url, headers),
                          [&] { return fetch_(base_url, headers); });
    }

private:
    AccountUsageAvailability available_;
    AccountUsageFetcher fetch_;
    UsageSnapshotCache<RateLimitInfo> cache_;
};

} // namespace

std::shared_ptr<IAccountUsageSource> make_cached_account_usage_source(
    AccountUsageAvailability available,
    AccountUsageFetcher fetch,
    std::chrono::steady_clock::duration ttl) {
    return std::make_shared<CachedAccountUsageSource>(std::move(available), std::move(fetch), ttl);
}

void merge_account_usage(RateLimitInfo& into, RateLimitInfo usage) {
    into.usage_windows = std::move(usage.usage_windows);
    into.subscription = std::move(usage.subscription);
    into.subscription_ends_at = usage.subscription_ends_at;
    into.is_rate_limited |= usage.is_rate_limited;
}

void AccountUsageReading::start(std::string_view base_url, const cpr::Header& request_headers) {
    prefetch_.drop();
    if (!source_->available(base_url, request_headers)) return;
    prefetch_.start([source = source_, base = std::string(base_url), request_headers] {
        return source->read(base, request_headers);
    });
}

void AccountUsageReading::merge_into(RateLimitInfo& into,
                                     std::string_view base_url,
                                     const cpr::Header& request_headers) {
    if (!source_->available(base_url, request_headers)) return;
    if (auto usage = prefetch_.take([&] { return source_->read(base_url, request_headers); })) {
        merge_account_usage(into, std::move(*usage));
    }
}

QuotaReading AccountUsageReading::refresh(RateLimitInfo& into,
                                          std::string_view base_url,
                                          const cpr::Header& request_headers) {
    if (!source_->available(base_url, request_headers)) return QuotaReading::Unavailable;
    auto usage = source_->read(base_url, request_headers);
    if (!usage) return QuotaReading::Failed;
    // No response accompanies a refresh: the account alone says whether a
    // limit still holds, so one that has recovered stops being reported.
    into.is_rate_limited = false;
    merge_account_usage(into, std::move(*usage));
    return QuotaReading::Read;
}

} // namespace core::llm
