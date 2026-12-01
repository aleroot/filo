#include "ClaudeUsageResets.hpp"

#include "ClaudeCodeClient.hpp"
#include "UsageResetWire.hpp"
#include "transport/HttpHeaderUtils.hpp"
#include "core/utils/JsonUtils.hpp"

#include <simdjson.h>

#include <algorithm>
#include <chrono>
#include <format>
#include <utility>

namespace core::llm::claude {

namespace {

constexpr std::string_view kApi = "https://api.anthropic.com";
constexpr std::string_view kProgram = "cedar_ember";
using namespace usage_reset_wire;

/// Claude Code's own names for the windows a grant refills.
std::string window_name(std::string_view window) {
    if (window == "five_hour") return "5h";
    if (window == "seven_day") return "7d";
    if (window == "seven_day_overage_included") return "7d incl. extra usage";
    if (window == "seven_day_opus") return "7d Opus";
    if (window == "seven_day_sonnet") return "7d Sonnet";
    return std::string(window);
}

/// The characters Claude Code allows in a grant id, a request id and the
/// organization id it puts in the path.
bool well_formed(std::string_view value, std::size_t max, bool upper) {
    if (value.empty() || value.size() > max) return false;
    return std::ranges::all_of(value, [upper](char c) {
        return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-'
            || (upper && c >= 'A' && c <= 'Z');
    });
}

class ResetGrants final : public IUsageResets {
public:
    ResetGrants(UsageResetCredentialSource credentials, UsageResetTransport transport)
        : credentials_(std::move(credentials)), transport_(std::move(transport)) {}

    std::vector<UsageResetOffer> read() override {
        const auto credentials = read_credentials();
        if (!credentials) return {};
        const auto response = transport_({
            .method = "GET",
            .url = std::format("{}/api/oauth/usage?{}=1", kApi, kProgram),
            .headers = headers(*credentials),
        });
        if (response.status != 200) return {};
        auto offer = parse_reset_grants(response.body);
        if (!offer || offer->available <= 0) return {};
        return {std::move(*offer)};
    }

    UsageResetOutcome redeem(const UsageResetOffer& offer, std::string_view request_id) override {
        const auto credentials = read_credentials();
        if (!credentials) return {.detail = "not signed in with a Claude subscription"};
        const std::string organization = organization_of(*credentials);
        if (!well_formed(organization, 64, true)) {
            return {.detail = "the sign-in names no organization; sign in again"};
        }
        if (!well_formed(offer.claim_id, 40, false) || !well_formed(request_id, 64, true)) {
            return {.detail = "no claimable grant"};
        }
        auto request_headers = headers(*credentials);
        request_headers["Content-Type"] = "application/json";
        const auto response = transport_({
            .method = "POST",
            .url = std::format("{}/api/organizations/{}/reset_rate_limits", kApi, organization),
            .headers = std::move(request_headers),
            .body = reset_claim_body(offer.claim_id, request_id),
            .timeout = kClaimTimeout,
        });
        if (response.status == 0) return {.detail = response.error};
        return parse_reset_claim(response.status, response.body);
    }

private:
    std::optional<UsageResetCredentials> read_credentials() const {
        auto credentials = credentials_ ? credentials_() : std::nullopt;
        if (!credentials) return std::nullopt;
        const auto authorization = transport::find_header(credentials->headers, "Authorization");
        // Grants belong to the subscription: an API key has none.
        if (!authorization || !authorization->starts_with("Bearer ")) return std::nullopt;
        return credentials;
    }

    /// The organization the claim is addressed to: the sign-in's, else the
    /// one `/api/oauth/profile` names (Claude Code's own source for it).
    std::string organization_of(const UsageResetCredentials& credentials) const {
        for (const auto key : {"organization_id", "organization_uuid"}) {
            if (const auto it = credentials.properties.find(key);
                it != credentials.properties.end() && !it->second.empty()) {
                return it->second;
            }
        }
        const auto response = transport_({
            .method = "GET",
            .url = std::format("{}/api/oauth/profile", kApi),
            .headers = headers(credentials),
        });
        if (response.status != 200) return {};
        return parse_profile_organization(response.body);
    }

    /// What Claude Code sends to its account endpoints.
    static cpr::Header headers(const UsageResetCredentials& credentials) {
        cpr::Header result;
        result["Authorization"] =
            transport::find_header(credentials.headers, "Authorization").value_or("");
        result["anthropic-beta"] = std::string(kOAuthBeta);
        result["User-Agent"] = user_agent();
        result["Accept"] = "application/json";
        return result;
    }

    UsageResetCredentialSource credentials_;
    UsageResetTransport transport_;
};

} // namespace

std::optional<UsageResetOffer> parse_reset_grants(std::string_view usage_body) {
    simdjson::dom::parser parser;
    const auto doc = parse_object(parser, usage_body);
    if (!doc) return std::nullopt;
    simdjson::dom::element program;
    if ((*doc)[kProgram].get(program) != simdjson::SUCCESS || !program.is_object()) {
        return std::nullopt;
    }

    UsageResetOffer offer;
    const bool eligible = flag(program, "eligible");
    const bool cooling_down = instant(program, "cooldown_until") > now_seconds();
    const std::string_view next_id = text(program, "next_grant_id");
    std::optional<simdjson::dom::element> next;

    simdjson::dom::array grants;
    if (program["grants"].get(grants) == simdjson::SUCCESS) {
        for (const auto grant : grants) {
            if (!grant.is_object()) continue;
            const int left = count(grant, "resets_left");
            if (left <= 0) continue;
            offer.available = std::min(offer.available + left, kMaxResets);
            // Claude Code spends next_grant_id and the server refuses any
            // other; without one, the first grant with resets left.
            if (next_id.empty() ? !next : text(grant, "id") == next_id) next = grant;
        }
    }
    bool requires_limit = false;
    bool paused = false;
    if (next) {
        // A claim spends this grant only, so only its resets are usable now.
        requires_limit = flag(*next, "use_requires_limit");
        paused = flag(*next, "paused");
        if (eligible && !cooling_down && !paused && flag(*next, "usable_now")) {
            offer.usable_now = count(*next, "resets_left");
        }
        offer.claim_id = std::string(text(*next, "id"));
        offer.label = std::string(text(*next, "label"));
        offer.next_expires_at = instant(*next, "ends_at");
        simdjson::dom::array clears;
        if ((*next)["clears"].get(clears) == simdjson::SUCCESS) {
            for (const auto window : clears) {
                std::string_view name;
                if (window.get(name) != simdjson::SUCCESS) continue;
                if (!offer.clears.empty()) offer.clears += ", ";
                offer.clears += window_name(name);
            }
        }
    }
    if (offer.available > 0 && offer.usable_now == 0) {
        if (!eligible) {
            const auto reason = text(program, "ineligible_reason");
            offer.note = reason.empty() ? "not eligible" : std::format("not eligible ({})", reason);
        } else if (cooling_down) {
            offer.note = "cooling down";
        } else if (paused) {
            offer.note = "paused";
        } else if (requires_limit) {
            offer.note = "usable once you hit a limit";
        } else {
            offer.note = "not usable right now";
        }
    }
    return offer;
}

std::string parse_profile_organization(std::string_view profile_body) {
    simdjson::dom::parser parser;
    const auto doc = parse_object(parser, profile_body);
    simdjson::dom::element organization;
    if (!doc || (*doc)["organization"].get(organization) != simdjson::SUCCESS) return {};
    return std::string(text(organization, "uuid"));
}

UsageResetOutcome parse_reset_claim(long status, std::string_view body) {
    simdjson::dom::parser parser;
    const auto doc = parse_object(parser, body);
    if (status != 200 || !doc) return http_failure(status);
    const std::string_view result = text(*doc, "result");
    const std::string reason(text(*doc, "reason"));
    // A repeated request id answers already_used: that claim went through.
    if (result == "reset" || result == "already_used") return {.result = UsageResetResult::Reset};
    if (result == "not_limited") return {.result = UsageResetResult::NothingToReset, .detail = reason};
    if (result == "cooldown") {
        return {.result = UsageResetResult::Cooldown,
                .retry_at = instant(*doc, "cooldown_until"),
                .detail = reason};
    }
    if (result == "ineligible") return {.result = UsageResetResult::Ineligible, .detail = reason};
    // "unavailable" and any newer result settle the claim; no result leaves it open.
    if (result.empty()) return {.detail = "unrecognised answer"};
    return {.result = UsageResetResult::Refused,
            .detail = reason.empty() ? std::string(result) : reason};
}

std::string reset_claim_body(std::string_view grant_id, std::string_view request_id) {
    return std::format(R"({{"program":"{}","grant_id":"{}","request_id":"{}"}})", kProgram,
                       core::utils::escape_json_string(grant_id),
                       core::utils::escape_json_string(request_id));
}

std::shared_ptr<IUsageResets> make_usage_resets(std::string_view base_url,
                                                UsageResetCredentialSource credentials,
                                                UsageResetTransport transport) {
    if (!is_first_party_url(base_url)) return nullptr;
    return std::make_shared<ResetGrants>(
        std::move(credentials),
        transport ? std::move(transport) : UsageResetTransport{send_usage_reset_request});
}

} // namespace core::llm::claude
