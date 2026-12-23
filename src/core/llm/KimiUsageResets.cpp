#include "KimiUsageResets.hpp"

#include "KimiModelTraits.hpp"
#include "UsageResetWire.hpp"
#include "transport/HttpHeaderUtils.hpp"
#include "core/utils/AsciiUtils.hpp"

#include <simdjson.h>

#include <algorithm>
#include <format>
#include <utility>

namespace core::llm::kimi {

namespace {

using namespace usage_reset_wire;

constexpr std::string_view kCardsPath = "/quota-reset-cards";
constexpr std::string_view kDefaultLabel = "Quota reset card";
/// What every card restores, whatever the plan.
constexpr std::string_view kMonthlyShare = "a share of the monthly quota";
constexpr std::string_view kBusinessCodePrefix = "REASON_QUOTA_RESET_";

/// The characters a card id may carry into a URL path.
bool is_card_id(std::string_view value) {
    return !value.empty() && value.size() <= 128 && std::ranges::all_of(value, [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')
            || c == '-' || c == '_';
    });
}

std::string_view error_message(simdjson::dom::element doc) {
    for (const auto key : {"message", "error_description", "detail"}) {
        if (const auto value = text(doc, key); !value.empty()) return value;
    }
    simdjson::dom::element error;
    if (doc["error"].get(error) == simdjson::SUCCESS && error.is_object()) {
        return text(error, "message");
    }
    return text(doc, "error");
}

/// A non-success answer. Kimi's `REASON_QUOTA_RESET_*` codes settle the
/// claim with its own message; anything else is an ordinary HTTP failure.
UsageResetOutcome failure(long status, std::string_view body) {
    simdjson::dom::parser parser;
    const auto doc = parse_object(parser, body);
    const std::string_view code = doc ? error_code(*doc) : std::string_view{};
    if (!code.starts_with(kBusinessCodePrefix)) return http_failure(status, code);
    std::string message(error_message(*doc));
    if (message.empty()) message = std::string(code);
    return {.result = code == "REASON_QUOTA_RESET_NOT_PAID_MEMBER" ? UsageResetResult::Ineligible
                                                                   : UsageResetResult::Refused,
            .detail = std::move(message)};
}

/// Applies the first card's eligibility answer to every offer: it speaks for
/// the plan (may it use cards, which windows they clear).
void apply_plan_eligibility(std::vector<UsageResetOffer>& offers, std::string_view body,
                            const std::optional<UsageResetOutcome>& verdict) {
    if (!verdict) {
        if (auto clears = parse_card_clears(body); !clears.empty()) {
            for (auto& offer : offers) offer.clears = clears;
        }
        return;
    }
    switch (verdict->result) {
        case UsageResetResult::Ineligible:
            for (auto& offer : offers) {
                offer.claimable = false;
                offer.note = verdict->detail;
            }
            break;
        case UsageResetResult::NothingToReset:
            for (auto& offer : offers) offer.note = verdict->detail;
            break;
        case UsageResetResult::Refused: // That card alone.
            offers.front().claimable = false;
            offers.front().note = verdict->detail;
            break;
        default:
            break;
    }
}

class ResetCards final : public IUsageResets {
public:
    ResetCards(std::string base_url, UsageResetCredentialSource credentials,
               UsageResetTransport transport)
        : cards_url_(std::move(base_url) + std::string(kCardsPath)),
          credentials_(std::move(credentials)),
          transport_(std::move(transport)) {}

    std::vector<UsageResetOffer> read() override {
        const auto headers = request_headers();
        if (!headers) return {};
        const auto list = transport_({.method = "GET", .url = cards_url_, .headers = *headers});
        if (list.status != 200) return {};
        auto offers = parse_reset_cards(list.body);
        if (offers.empty()) return offers;

        // Like kimi-code Desktop, ask about the first card up front.
        const auto answer = eligibility(offers.front().claim_id, *headers);
        if (answer.status != 0) {
            apply_plan_eligibility(offers, answer.body,
                                   parse_card_eligibility(answer.status, answer.body));
        }
        return offers;
    }

    UsageResetOutcome redeem(const UsageResetOffer& offer,
                             [[maybe_unused]] std::string_view request_id) override {
        // Kimi takes no idempotency key. The eligibility check stands in for
        // one: a card an earlier attempt spent answers `card_used`.
        if (!is_card_id(offer.claim_id)) return {.detail = "no claimable card"};
        const auto headers = request_headers();
        if (!headers) return {.detail = "not signed in to Kimi Code"};
        const auto answer = eligibility(offer.claim_id, *headers);
        if (answer.status == 0) return {.detail = answer.error};
        if (auto verdict = parse_card_eligibility(answer.status, answer.body)) return *verdict;

        const auto response = transport_({
            .method = "POST",
            .url = std::format("{}/{}/use", cards_url_, offer.claim_id),
            .headers = *headers,
            .timeout = kClaimTimeout,
        });
        if (response.status == 0) return {.detail = response.error};
        return parse_card_use(response.status, response.body);
    }

private:
    UsageResetResponse eligibility(std::string_view card_id, const cpr::Header& headers) const {
        if (!is_card_id(card_id)) return {.error = "no claimable card"};
        return transport_({
            .method = "GET",
            .url = std::format("{}/{}/eligibility", cards_url_, card_id),
            .headers = headers,
        });
    }

    /// The subscription's own request headers (bearer token and the X-Msh-*
    /// client identity), as kimi-code sends to its account endpoints.
    std::optional<cpr::Header> request_headers() const {
        const auto credentials = credentials_ ? credentials_() : std::nullopt;
        if (!credentials) return std::nullopt;
        const auto authorization = transport::find_header(credentials->headers, "Authorization");
        if (!authorization || !authorization->starts_with("Bearer ")) return std::nullopt;
        cpr::Header headers;
        for (const auto& [name, value] : credentials->headers) {
            if (!core::utils::ascii::iequals(name, "Content-Type")) headers[name] = value;
        }
        headers["Accept"] = "application/json";
        headers["X-Language"] = "en";
        return headers;
    }

    std::string cards_url_;
    UsageResetCredentialSource credentials_;
    UsageResetTransport transport_;
};

} // namespace

std::vector<UsageResetOffer> parse_reset_cards(std::string_view list_body) {
    simdjson::dom::parser parser;
    const auto doc = parse_object(parser, list_body);
    simdjson::dom::array cards;
    if (!doc || (*doc)["available_cards"].get(cards) != simdjson::SUCCESS) return {};
    const int64_t now = now_seconds();
    std::vector<UsageResetOffer> offers;
    for (const auto card : cards) {
        if (!card.is_object() || text(card, "status") != "available") continue;
        const std::string_view id = text(card, "id");
        const int64_t expires = instant(card, "expired_at");
        if (!is_card_id(id) || (expires != 0 && expires <= now)) continue;
        const std::string_view name = text(card, "card_name");
        offers.push_back({
            .claim_id = std::string(id),
            .label = std::string(name.empty() ? kDefaultLabel : name),
            .expires_at = expires,
            .clears = std::format("5h, {}", kMonthlyShare),
        });
    }
    keep_offers(offers, true);
    return offers;
}

std::optional<UsageResetOutcome> parse_card_eligibility(long status, std::string_view body) {
    if (status != 200) return failure(status, body);
    simdjson::dom::parser parser;
    const auto doc = parse_object(parser, body);
    bool usable = false;
    if (!doc || (*doc)["usable"].get(usable) != simdjson::SUCCESS) {
        return UsageResetOutcome{.detail = "unrecognised answer"};
    }
    if (usable) return std::nullopt;
    const std::string_view reason = text(*doc, "reason");
    if (reason == "not_paid_member") {
        return UsageResetOutcome{.result = UsageResetResult::Ineligible,
                                 .detail = "the current plan cannot use reset cards"};
    }
    if (reason == "no_quota_used") {
        return UsageResetOutcome{.result = UsageResetResult::NothingToReset,
                                 .detail = "no quota has been used, so there is nothing to reset"};
    }
    if (reason == "card_expired") {
        return UsageResetOutcome{.result = UsageResetResult::Refused,
                                 .detail = "this card has expired"};
    }
    if (reason == "card_used") {
        return UsageResetOutcome{.result = UsageResetResult::Refused,
                                 .detail = "this card has already been used"};
    }
    // `processing`: a reset is under way, so whether a claim went through
    // is not known yet.
    if (reason == "processing") return UsageResetOutcome{.detail = "a reset is being processed"};
    return UsageResetOutcome{.result = UsageResetResult::Refused,
                             .detail = "not usable right now"};
}

std::string parse_card_clears(std::string_view eligibility_body) {
    simdjson::dom::parser parser;
    const auto doc = parse_object(parser, eligibility_body);
    if (!doc) return {};
    std::string clears;
    if (flag(*doc, "reset_code_5h")) clears = "5h";
    if (flag(*doc, "reset_code_7d")) clears += clears.empty() ? "7d" : ", 7d";
    if (clears.empty()) return {};
    return std::format("{}, {}", clears, kMonthlyShare);
}

UsageResetOutcome parse_card_use(long status, std::string_view body) {
    if (status != 200) return failure(status, body);
    simdjson::dom::parser parser;
    const auto doc = parse_object(parser, body);
    simdjson::dom::element card;
    // A 200 without the card may be a proxy's page: the claim is unknown.
    if (!doc || (*doc)["card"].get(card) != simdjson::SUCCESS || !card.is_object()) {
        return {.detail = "unrecognised answer"};
    }
    if (flag(*doc, "quota_refreshed")) {
        return {.result = UsageResetResult::NothingToReset,
                .detail = "the quota had already refilled on its own; the card was not spent"};
    }
    return {.result = UsageResetResult::Reset};
}

std::shared_ptr<IUsageResets> make_usage_resets(std::string_view base_url,
                                                UsageResetCredentialSource credentials,
                                                UsageResetTransport transport) {
    if (core::llm::kimi_service_for_endpoint(base_url) != core::llm::KimiService::Code) {
        return nullptr;
    }
    while (base_url.ends_with('/')) base_url.remove_suffix(1);
    return std::make_shared<ResetCards>(
        std::string(base_url), std::move(credentials),
        transport ? std::move(transport) : UsageResetTransport{send_usage_reset_request});
}

} // namespace core::llm::kimi
