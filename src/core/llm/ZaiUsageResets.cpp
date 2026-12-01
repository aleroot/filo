#include "ZaiUsageResets.hpp"

#include "UsageResetWire.hpp"
#include "transport/HttpHeaderUtils.hpp"
#include "core/utils/AsciiUtils.hpp"
#include "core/utils/JsonUtils.hpp"
#include "core/utils/TimeUtils.hpp"

#include <simdjson.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <format>
#include <optional>
#include <utility>

namespace core::llm::zai {

namespace {

using namespace usage_reset_wire;

constexpr std::array kHosts{
    std::string_view{"https://api.z.ai"},        // International.
    std::string_view{"https://open.bigmodel.cn"}, // China.
};
constexpr std::string_view kListPath = "/api/biz/customer-package-reset/list?targetType=PERSONAL";
constexpr std::string_view kUsePath = "/api/biz/customer-package-reset/use";
/// The largest record id a JSON number carries exactly (2^53).
constexpr uint64_t kMaxRecordId = uint64_t{1} << 53;

bool is_record_id(std::string_view value) {
    uint64_t number = 0;
    const auto* end = value.data() + value.size();
    const auto [stop, error] = std::from_chars(value.data(), end, number);
    return !value.empty() && value.front() != '0' && error == std::errc{} && stop == end
        && number <= kMaxRecordId;
}

/// `recordId`, sent as a number or a digit string.
std::string record_id(simdjson::dom::element card) {
    uint64_t number = 0;
    if (card["recordId"].get(number) == simdjson::SUCCESS) return std::to_string(number);
    return std::string(text(card, "recordId"));
}

/// `expireTime` is "YYYY-MM-DD HH:MM:SS" in China Standard Time on both hosts.
int64_t expiry(simdjson::dom::element card) {
    std::string value(text(card, "expireTime"));
    if (value.size() != 19 || value[10] != ' ') return 0;
    value[10] = 'T';
    return core::utils::time::parse_timestamp_or_duration(value + "+08:00");
}

/// The `{code: 200, success: true}` envelope every business answer has.
bool succeeded(simdjson::dom::element doc) {
    int64_t code = 0;
    return doc["code"].get(code) == simdjson::SUCCESS && code == 200 && flag(doc, "success");
}

std::optional<UsageResetOffer> offer_of(simdjson::dom::element data, std::string_view key,
                                        std::string_view kind, int64_t now) {
    simdjson::dom::array cards;
    if (data[key].get(cards) != simdjson::SUCCESS) return std::nullopt;
    UsageResetOffer offer{.kind = std::string(kind)};
    for (const auto card : cards) {
        if (!card.is_object() || !flag(card, "available")) continue;
        const std::string id = record_id(card);
        const int64_t expires = expiry(card);
        if (!is_record_id(id) || expires <= now) continue;
        offer.available = std::min(offer.available + 1, kMaxResets);
        // ZCode spends the card that expires first.
        if (offer.claim_id.empty() || expires < offer.next_expires_at) {
            offer.claim_id = id;
            offer.next_expires_at = expires;
        }
    }
    if (offer.available == 0) return std::nullopt;
    // The server decides whether a card applies now; ZCode offers every one.
    offer.usable_now = offer.available;
    const bool weekly = kind == kWeeklyCard;
    offer.label = weekly ? "Weekly reset card" : "5-hour reset card";
    offer.clears = weekly ? "5h, 7d" : "5h";
    return offer;
}

class ResetCards final : public IUsageResets {
public:
    ResetCards(std::string host, UsageResetCredentialSource credentials,
               UsageResetTransport transport)
        : host_(std::move(host)),
          credentials_(std::move(credentials)),
          transport_(std::move(transport)) {}

    std::vector<UsageResetOffer> read() override {
        const auto headers = request_headers();
        if (!headers) return {};
        const auto response = transport_({
            .method = "GET",
            .url = host_ + std::string(kListPath),
            .headers = *headers,
        });
        if (response.status != 200) return {};
        return parse_reset_cards(response.body);
    }

    UsageResetOutcome redeem(const UsageResetOffer& offer, std::string_view request_id) override {
        if ((offer.kind != kFiveHourCard && offer.kind != kWeeklyCard)
            || !is_record_id(offer.claim_id)) {
            return {.detail = "no claimable card"};
        }
        auto headers = request_headers();
        if (!headers) return {.detail = "not signed in with a Coding Plan API key"};
        (*headers)["Content-Type"] = "application/json";
        const auto response = transport_({
            .method = "POST",
            .url = host_ + std::string(kUsePath),
            .headers = std::move(*headers),
            .body = reset_card_use_body(offer.kind, offer.claim_id, request_id),
            .timeout = kClaimTimeout,
        });
        if (response.status == 0) return {.detail = response.error};
        return parse_reset_card_use(response.status, response.body);
    }

private:
    /// Only the plan's key travels: the business API needs nothing else.
    std::optional<cpr::Header> request_headers() const {
        const auto credentials = credentials_ ? credentials_() : std::nullopt;
        if (!credentials) return std::nullopt;
        const auto authorization = transport::find_header(credentials->headers, "Authorization");
        if (!authorization || !authorization->starts_with("Bearer ")) return std::nullopt;
        return cpr::Header{
            {"Authorization", *authorization},
            {"Accept", "application/json"},
            {"Accept-Language", "en"},
        };
    }

    std::string host_;
    UsageResetCredentialSource credentials_;
    UsageResetTransport transport_;
};

} // namespace

std::vector<UsageResetOffer> parse_reset_cards(std::string_view list_body) {
    simdjson::dom::parser parser;
    const auto doc = parse_object(parser, list_body);
    simdjson::dom::element data;
    if (!doc || !succeeded(*doc) || (*doc)["data"].get(data) != simdjson::SUCCESS
        || !data.is_object()) {
        return {};
    }
    const int64_t now = now_seconds();
    std::vector<UsageResetOffer> offers;
    for (const auto& [key, kind] : {std::pair{"fiveHourResets", kFiveHourCard},
                                    std::pair{"weekResets", kWeeklyCard}}) {
        if (auto offer = offer_of(data, key, kind, now)) offers.push_back(std::move(*offer));
    }
    return offers;
}

UsageResetOutcome parse_reset_card_use(long status, std::string_view body) {
    simdjson::dom::parser parser;
    const auto doc = parse_object(parser, body);
    if (status != 200) return http_failure(status);
    // A 200 without the envelope may be a proxy's page: the claim is unknown.
    if (!doc) return {.detail = "unrecognised answer"};
    if (succeeded(*doc)) return {.result = UsageResetResult::Reset};
    // Only Z.ai's own envelope settles the claim; any other object may be
    // an intermediary's and says nothing about the card.
    simdjson::dom::element field;
    if ((*doc)["code"].get(field) != simdjson::SUCCESS
        && (*doc)["success"].get(field) != simdjson::SUCCESS) {
        return {.detail = "unrecognised answer"};
    }
    std::string reason(text(*doc, "msg"));
    if (reason.empty()) reason = std::string(text(*doc, "message"));
    return {.result = UsageResetResult::Refused,
            .detail = reason.empty() ? std::string("refused") : std::move(reason)};
}

std::string reset_card_use_body(std::string_view reset_type, std::string_view record_id,
                                std::string_view request_id) {
    return std::format(
        R"({{"targetType":"PERSONAL","resetType":"{}","recordId":{},"requestId":"{}"}})",
        core::utils::escape_json_string(reset_type), record_id,
        core::utils::escape_json_string(request_id));
}

std::shared_ptr<IUsageResets> make_usage_resets(std::string_view base_url,
                                                UsageResetCredentialSource credentials,
                                                UsageResetTransport transport) {
    for (const auto host : kHosts) {
        // The host must end where the path begins: no look-alike domains.
        if (core::utils::ascii::istarts_with(base_url, host)
            && (base_url.size() == host.size() || base_url[host.size()] == '/')) {
            return std::make_shared<ResetCards>(
                std::string(host), std::move(credentials),
                transport ? std::move(transport) : UsageResetTransport{send_usage_reset_request});
        }
    }
    return nullptr;
}

} // namespace core::llm::zai
