#include "KimiUsageClient.hpp"
#include "UsageSnapshotCache.hpp"
#include "transport/HttpHeaderUtils.hpp"
#include "core/utils/Crypto.hpp"
#include "core/utils/TimeUtils.hpp"
#include <simdjson.h>
#include <cpr/cpr.h>
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <format>
#include <utility>

namespace core::llm {
using protocols::RateLimitInfo;
using protocols::SupplementalCredits;
using protocols::UsageWindow;
namespace {
constexpr std::size_t kMaxBodyBytes = 256 * 1024;

/// A number that may arrive as a JSON number or a decimal string.
std::optional<double> number(simdjson::dom::element node, std::string_view key) {
    simdjson::dom::element value;
    if (node[key].get(value) != simdjson::SUCCESS) return std::nullopt;
    double parsed = 0;
    if (value.get(parsed) == simdjson::SUCCESS) {
        return std::isfinite(parsed) ? std::optional(parsed) : std::nullopt;
    }
    std::string_view text;
    if (value.get(text) != simdjson::SUCCESS || text.empty()) return std::nullopt;
    const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), parsed);
    if (ec != std::errc{} || end != text.data() + text.size() || !std::isfinite(parsed)) {
        return std::nullopt;
    }
    return parsed;
}

struct WindowSpec {
    std::string_view key;
    std::string_view label;
};
// limit_month_code is a share of limit_month_total (kimi-code shows it as the
// monthly row's breakdown), so it is not a window of its own.
constexpr std::array kWindows{
    WindowSpec{"limit_5h", "5h"},
    WindowSpec{"limit_7d", "7d"},
    WindowSpec{"limit_month_total", "30d"},
};

/// Fixed-point wallet amount (1e6 per cent) as cents; a non-zero sub-cent
/// amount shows as one cent, as kimi-code's fixedPointToCents does.
int64_t wallet_cents(double fixed_point) {
    const double cents = fixed_point / 1'000'000.0;
    if (cents > 0 && cents < 1) return 1;
    return static_cast<int64_t>(std::llround(cents));
}

std::string format_money(int64_t cents, std::string_view currency) {
    const auto amount = std::format("{}.{:02}", cents / 100, cents % 100);
    if (currency == "USD") return "$" + amount;
    return std::format("{} {}", amount, currency);
}

std::optional<SupplementalCredits> booster_wallet(simdjson::dom::element doc) {
    simdjson::dom::element wallet;
    simdjson::dom::element balance;
    if (doc["boosterWallet"].get(wallet) != simdjson::SUCCESS
        || wallet["balance"].get(balance) != simdjson::SUCCESS) {
        return std::nullopt;
    }
    std::string_view type;
    if (balance["type"].get(type) != simdjson::SUCCESS || type != "BOOSTER") return std::nullopt;
    const auto amount = number(balance, "amount");
    if (!amount || *amount <= 0) return std::nullopt;
    const int64_t total = wallet_cents(*amount);
    const int64_t left = wallet_cents(std::max(0.0, number(balance, "amountLeft").value_or(0.0)));
    std::string_view currency = "USD";
    for (const auto key : {"monthlyChargeLimit", "monthlyUsed"}) {
        std::string_view named;
        if (wallet[key]["currency"].get(named) == simdjson::SUCCESS && !named.empty()) {
            currency = named;
            break;
        }
    }
    return SupplementalCredits{
        .available = left > 0,
        .unlimited = false,
        .balance = std::format("{} of {} left", format_money(left, currency),
                               format_money(total, currency)),
    };
}

std::optional<simdjson::dom::element> parse(simdjson::dom::parser& parser,
                                            simdjson::padded_string& padded) {
    simdjson::dom::element doc;
    if (parser.parse(padded).get(doc) != simdjson::SUCCESS) return std::nullopt;
    return doc;
}

std::string get_body(const std::string& url, const cpr::Header& headers) {
    std::string body;
    const auto response = cpr::Get(
        cpr::Url{url}, headers,
        cpr::Timeout{5000}, cpr::ConnectTimeout{3000}, cpr::Redirect{false},
        cpr::WriteCallback{[&](std::string_view bytes, intptr_t) {
            if (bytes.size() > kMaxBodyBytes - body.size()) return false;
            body.append(bytes);
            return true;
        }});
    if (response.error.code != cpr::ErrorCode::OK || response.status_code != 200) return {};
    return body;
}

std::string trimmed_base(std::string_view base_url) {
    while (base_url.ends_with('/')) base_url.remove_suffix(1);
    return std::string(base_url);
}

/// The plan name changes only with the subscription, so it is read rarely.
UsageSnapshotCache<std::string>& plan_cache() {
    static UsageSnapshotCache<std::string> cache{std::chrono::hours(6), std::chrono::minutes(10)};
    return cache;
}

std::optional<RateLimitInfo> fetch_usage(std::string_view base_url, const cpr::Header& request_headers) {
    cpr::Header headers = request_headers;
    headers.erase("Content-Type");
    headers["Accept"] = "application/json";
    const std::string base = trimmed_base(base_url);
    auto info = parse_kimi_usages(get_body(base + "/usages", headers));
    if (!info) return std::nullopt;
    // Keyed by credential: a device id outlives a re-login and is shared by
    // every API key, so it cannot name the account. An OAuth token rotates
    // every quarter hour, which re-reads the plan at most that often.
    const auto auth = transport::find_header(headers, "Authorization");
    const std::string identity = base + "|" + core::utils::crypto::sha256_hex(auth.value_or(""));
    if (auto plan = plan_cache().get(identity, [&]() -> std::optional<std::string> {
            auto label = parse_kimi_plan_label(get_body(base + "/me", headers));
            if (label.empty()) return std::nullopt;
            return label;
        })) {
        info->subscription.tier_label = std::move(*plan);
    }
    return info;
}

class KimiUsageClient final : public IKimiUsageSource {
    UsageSnapshotCache<RateLimitInfo> cache_{std::chrono::seconds(60)};
    KimiUsageFetcher fetcher_;

public:
    explicit KimiUsageClient(KimiUsageFetcher fetcher) : fetcher_(std::move(fetcher)) {}

    std::optional<RateLimitInfo> read(std::string_view base_url, const cpr::Header& headers) override {
        const auto auth = transport::find_header(headers, "Authorization");
        if (!auth || auth->empty()) return std::nullopt;
        return cache_.get(trimmed_base(base_url) + "|" + core::utils::crypto::sha256_hex(*auth),
                          [&] { return fetcher_(base_url, headers); });
    }
};
} // namespace

std::optional<RateLimitInfo> parse_kimi_usages(std::string_view body) {
    if (body.empty() || body.size() > kMaxBodyBytes) return std::nullopt;
    simdjson::dom::parser parser;
    simdjson::padded_string padded(body);
    const auto doc = parse(parser, padded);
    if (!doc) return std::nullopt;
    simdjson::dom::element usages;
    if ((*doc)["usages"].get(usages) != simdjson::SUCCESS || !usages.is_object()) {
        return std::nullopt;
    }
    RateLimitInfo info;
    for (const auto& spec : kWindows) {
        simdjson::dom::element entry;
        if (usages[spec.key].get(entry) != simdjson::SUCCESS || !entry.is_object()) continue;
        const auto ratio = number(entry, "used_ratio");
        if (!ratio) continue;
        std::string_view reset;
        const int64_t resets_at = entry["reset_time"].get(reset) == simdjson::SUCCESS
            ? core::utils::time::parse_timestamp_or_duration(reset) : 0;
        const float used = static_cast<float>(std::clamp(*ratio, 0.0, 1.5));
        info.usage_windows.push_back(UsageWindow{
            .label = std::string(spec.label),
            .utilization = used,
            .resets_at = resets_at,
        });
        info.is_rate_limited |= used >= 1.0f;
    }
    if (info.usage_windows.empty()) return std::nullopt;
    info.subscription.supplemental_credits = booster_wallet(*doc);
    return info;
}

std::string parse_kimi_plan_label(std::string_view body) {
    if (body.empty() || body.size() > kMaxBodyBytes) return {};
    simdjson::dom::parser parser;
    simdjson::padded_string padded(body);
    const auto doc = parse(parser, padded);
    std::string_view name;
    if (!doc || (*doc)["user_level_name"].get(name) != simdjson::SUCCESS) return {};
    while (!name.empty() && name.front() == ' ') name.remove_prefix(1);
    while (!name.empty() && name.back() == ' ') name.remove_suffix(1);
    if (name.empty()) return {};
    return "Kimi " + std::string(name);
}

std::shared_ptr<IKimiUsageSource> make_kimi_usage_source(KimiUsageFetcher fetcher) {
    if (fetcher) return std::make_shared<KimiUsageClient>(std::move(fetcher));
    static const auto source = std::make_shared<KimiUsageClient>(fetch_usage);
    return source;
}

} // namespace core::llm
