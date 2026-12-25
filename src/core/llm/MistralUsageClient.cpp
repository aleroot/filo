#include "MistralUsageClient.hpp"

#include "AccountDocumentHttp.hpp"
#include "MistralEndpoints.hpp"
#include "transport/HttpHeaderUtils.hpp"
#include "core/utils/StringUtils.hpp"
#include "core/utils/TimeUtils.hpp"

#include <simdjson.h>

#include <algorithm>
#include <array>
#include <utility>

namespace core::llm {
using protocols::RateLimitInfo;
using protocols::UsageWindow;
namespace {

/// Vibe's _CHAT_PLAN_TITLES: billing's plan names as the Vibe plans are sold.
constexpr std::array<std::pair<std::string_view, std::string_view>, 5> kPlanTitles{{
    {"free", "Free"}, {"individual", "Pro"}, {"max", "Max"}, {"edu", "Student"}, {"team", "Team"},
}};

/// Billing's window names, as the status bar labels them; other windows are
/// left out, as in Vibe's /usage.
constexpr std::array<std::pair<std::string_view, std::string_view>, 1> kWindowLabels{{
    {"week", "7d"},
}};

template <std::size_t N>
[[nodiscard]] std::string_view lookup(
    const std::array<std::pair<std::string_view, std::string_view>, N>& table,
    std::string_view key) {
    const auto it = std::ranges::find(table, key, &std::pair<std::string_view, std::string_view>::first);
    return it == table.end() ? std::string_view{} : it->second;
}

[[nodiscard]] float utilization(double percentage) {
    return static_cast<float>(std::max(0.0, percentage) / 100.0);
}

/// An ISO 8601 field as unix seconds; 0 when absent, null or unreadable.
[[nodiscard]] std::int64_t timestamp(simdjson::simdjson_result<simdjson::dom::element> value) {
    std::string_view text;
    return value.get(text) == simdjson::SUCCESS
        ? core::utils::time::parse_timestamp_or_duration(text)
        : 0;
}

/// The tier label from `/billing/subscription`; empty when unreadable.
[[nodiscard]] std::string plan_label(std::string_view body, bool& payg) {
    simdjson::dom::parser parser;
    simdjson::padded_string padded(body);
    simdjson::dom::element doc;
    std::string_view plan;
    if (body.empty() || parser.parse(padded).get(doc) != simdjson::SUCCESS
        || doc["plan_name"].get(plan) != simdjson::SUCCESS || plan.empty()) {
        return {};
    }
    if (bool enabled = false; doc["vibe_payg_enabled"].get(enabled) == simdjson::SUCCESS) {
        payg = enabled;
    }
    const std::string_view title = lookup(kPlanTitles, core::utils::str::to_lower_ascii_copy(plan));
    return "Mistral Vibe " + std::string(title.empty() ? plan : title);
}

/// Adds `vibe_budget` from `/billing/budget` to @p info: false when the plan
/// has no Vibe Code allowance to measure.
bool add_budget(std::string_view body, RateLimitInfo& info, bool& payg) {
    simdjson::dom::parser parser;
    simdjson::padded_string padded(body);
    simdjson::dom::element budget;
    double used = 0;
    if (body.empty() || parser.parse(padded).get(budget) != simdjson::SUCCESS
        || budget["vibe_budget"].get(budget) != simdjson::SUCCESS
        || budget["usage_percentage"].get(used) != simdjson::SUCCESS) {
        return false;
    }
    // `included` says whether the plan has an allowance; a Billing that
    // predates it tells by `initial_budget` alone (Vibe's has_allowance).
    if (bool included = false; budget["included"].get(included) == simdjson::SUCCESS) {
        if (!included) return false;
    } else if (double initial = 0;
               budget["initial_budget"].get(initial) != simdjson::SUCCESS || initial <= 0) {
        return false;
    }
    if (bool enabled = false; budget["payg_enabled"].get(enabled) == simdjson::SUCCESS) {
        payg = enabled;
    }

    info.subscription_ends_at = timestamp(budget["reset_at"]);
    info.usage_windows.push_back(UsageWindow{
        .label = "30d", .utilization = utilization(used), .resets_at = info.subscription_ends_at});

    simdjson::dom::array windows;
    if (budget["windows"].get(windows) != simdjson::SUCCESS) return true;
    for (simdjson::dom::element window : windows) {
        std::string_view name;
        double share = 0;
        if (window["name"].get(name) != simdjson::SUCCESS
            || window["usage_percentage"].get(share) != simdjson::SUCCESS) {
            continue; // a malformed window is dropped alone, so the month still shows
        }
        if (const std::string_view label = lookup(kWindowLabels, name); !label.empty()) {
            info.usage_windows.push_back(UsageWindow{
                .label = std::string(label),
                .utilization = utilization(share),
                .resets_at = timestamp(window["resets_at"]),
            });
        }
    }
    return true;
}

std::optional<RateLimitInfo> fetch_usage(std::string_view base_url, const cpr::Header& headers) {
    return parse_mistral_billing(read_account_document(base_url, "/billing/subscription", headers),
                                 read_account_document(base_url, "/billing/budget", headers));
}

bool usage_available(std::string_view base_url, const cpr::Header& headers) {
    return is_mistral_api_base(base_url)
        && !transport::find_header(headers, "Authorization").value_or("").empty();
}

} // namespace

std::optional<RateLimitInfo> parse_mistral_billing(std::string_view subscription_body,
                                                   std::string_view budget_body) {
    RateLimitInfo info;
    bool payg = false;
    info.subscription.tier_label = plan_label(subscription_body, payg);
    const bool measured = add_budget(budget_body, info, payg);
    if (!measured && info.subscription.tier_label.empty()) return std::nullopt;
    if (!measured) return info;

    if (payg) {
        info.subscription.notice = "Pay-as-you-go is on: usage past 100% is billed.";
    } else if (info.max_window_utilization() >= 1.0F) {
        // Billing still serves 99.6%: spent only at 100% itself.
        info.is_rate_limited = true;
        info.subscription.limit_reached_reason = "Vibe Code is paused until the plan resets.";
    }
    return info;
}

std::shared_ptr<IAccountUsageSource> make_mistral_usage_source(AccountUsageFetcher fetcher) {
    if (fetcher) return make_cached_account_usage_source(usage_available, std::move(fetcher));
    static const auto source = make_cached_account_usage_source(usage_available, fetch_usage);
    return source;
}

} // namespace core::llm
