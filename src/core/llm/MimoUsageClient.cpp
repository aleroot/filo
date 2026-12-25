#include "MimoUsageClient.hpp"
#include "AccountDocumentHttp.hpp"
#include "MimoModelTraits.hpp"
#include "transport/HttpHeaderUtils.hpp"
#include "core/utils/TimeUtils.hpp"
#include <simdjson.h>
#include <algorithm>
#include <format>
#include <string>
#include <utility>

namespace core::llm {
using protocols::RateLimitInfo;
using protocols::UsageWindow;
namespace {

/// "2026-10-31 23:59:59", in UTC, as unix seconds; 0 when unreadable.
std::int64_t utc_seconds(std::string_view text) {
    std::string iso(text);
    if (const auto space = iso.find(' '); space != std::string::npos) iso[space] = 'T';
    return core::utils::time::parse_timestamp_or_duration(iso);
}

std::string compact_credits(double credits) {
    if (credits >= 1e9) return std::format("{:.2f}B", credits / 1e9);
    if (credits >= 1e6) return std::format("{:.1f}M", credits / 1e6);
    return std::format("{:.0f}", credits);
}

/// The request's MiMo key: `api-key`, as the built-in providers send it, or a
/// bearer token. Empty when it carries neither.
std::string request_key(const cpr::Header& headers) {
    if (auto key = transport::find_header(headers, "api-key"); key && !key->empty()) {
        return std::string(*key);
    }
    std::string_view bearer;
    const auto auth = transport::find_header(headers, "Authorization");
    if (auth) bearer = *auth;
    if (bearer.starts_with("Bearer ")) bearer.remove_prefix(7);
    return std::string(bearer);
}

std::optional<RateLimitInfo> fetch_usage(std::string_view base_url, const cpr::Header& headers) {
    return is_mimo_token_plan_endpoint(base_url)
        ? parse_mimo_token_plan(read_account_document(base_url, "/platform/token_plan", headers))
        : parse_mimo_balance(read_account_document(base_url, "/platform/balance", headers));
}

bool usage_available(std::string_view base_url, const cpr::Header& headers) {
    const std::string key = request_key(headers);
    return is_mimo_endpoint(base_url) && !key.empty() && !key.starts_with("ttp-");
}
} // namespace

std::optional<RateLimitInfo> parse_mimo_token_plan(std::string_view body) {
    simdjson::dom::parser parser;
    simdjson::padded_string padded(body);
    simdjson::dom::element doc;
    double total = 0;
    double used = 0;
    if (parser.parse(padded).get(doc) != simdjson::SUCCESS
        || doc["quota"]["total_credits"].get(total) != simdjson::SUCCESS
        || doc["quota"]["used_credits"].get(used) != simdjson::SUCCESS || total <= 0) {
        return std::nullopt;
    }
    RateLimitInfo info;
    std::string_view text;
    if (doc["period"]["end_at"].get(text) == simdjson::SUCCESS) {
        info.subscription_ends_at = utc_seconds(text);
    }
    const float share = static_cast<float>(std::clamp(used / total, 0.0, 1.5));
    info.usage_windows.push_back(UsageWindow{
        .label = "30d", .utilization = share, .resets_at = info.subscription_ends_at});
    info.is_rate_limited = used >= total;
    info.subscription.tier_label = "MiMo Token Plan";
    if (doc["plan_code"].get(text) == simdjson::SUCCESS && !text.empty()) {
        info.subscription.tier_label += std::format(" ({})", text);
    }
    info.subscription.notice = std::format("{} of {} credits left",
        compact_credits(std::max(0.0, total - used)), compact_credits(total));
    return info;
}

std::optional<RateLimitInfo> parse_mimo_balance(std::string_view body) {
    simdjson::dom::parser parser;
    simdjson::padded_string padded(body);
    simdjson::dom::element doc;
    std::string_view amount;
    if (parser.parse(padded).get(doc) != simdjson::SUCCESS
        || doc["balance_infos"].at(0)["total_available"].get(amount) != simdjson::SUCCESS
        || amount.empty()) {
        return std::nullopt;
    }
    std::string_view currency;
    if (doc["balance_infos"].at(0)["currency"].get(currency) != simdjson::SUCCESS) currency = {};
    RateLimitInfo info;
    info.subscription.notice = std::format("Balance: {}{}{}", amount, currency.empty() ? "" : " ", currency);
    bool usable = true;
    if (doc["is_available"].get(usable) == simdjson::SUCCESS && !usable) {
        info.subscription.notice += " (none available)";
    }
    return info;
}

std::shared_ptr<IAccountUsageSource> make_mimo_usage_source(AccountUsageFetcher fetcher) {
    if (fetcher) return make_cached_account_usage_source(usage_available, std::move(fetcher));
    static const auto source = make_cached_account_usage_source(usage_available, fetch_usage);
    return source;
}

} // namespace core::llm
