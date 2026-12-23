#include "UsageResets.hpp"
#include "UsageResetWire.hpp"

#include "core/utils/TimeUtils.hpp"

#include <cpr/cpr.h>

#include <algorithm>
#include <cmath>
#include <format>
#include <functional>
#include <limits>

namespace core::llm {

UsageResetResponse send_usage_reset_request(const UsageResetRequest& request) {
    UsageResetResponse result;
    const auto write = cpr::WriteCallback{[&](std::string_view bytes, intptr_t) {
        if (bytes.size() > usage_reset_wire::kMaxBodyBytes - result.body.size()) return false;
        result.body.append(bytes);
        return true;
    }};
    const auto timeout = cpr::Timeout{request.timeout};
    const cpr::Url url{request.url};
    const cpr::Response response = request.method == "POST"
        ? cpr::Post(url, request.headers, cpr::Body{request.body}, timeout,
                    cpr::ConnectTimeout{3000}, cpr::Redirect{false}, write)
        : cpr::Get(url, request.headers, timeout, cpr::ConnectTimeout{3000},
                   cpr::Redirect{false}, write);
    if (response.error.code != cpr::ErrorCode::OK) {
        result.error = response.error.message.empty() ? std::string("request failed")
                                                      : response.error.message;
        return result;
    }
    result.status = response.status_code;
    return result;
}

namespace usage_reset_wire {

std::optional<simdjson::dom::element> parse_object(simdjson::dom::parser& parser,
                                                   std::string_view body) {
    if (body.empty() || body.size() > kMaxBodyBytes) return std::nullopt;
    simdjson::dom::element doc;
    if (parser.parse(body.data(), body.size()).get(doc) != simdjson::SUCCESS
        || !doc.is_object()) {
        return std::nullopt;
    }
    return doc;
}

std::string_view text(simdjson::dom::element node, std::string_view key) {
    std::string_view value;
    return node[key].get(value) == simdjson::SUCCESS ? value : std::string_view{};
}

std::string_view error_code(simdjson::dom::element doc) {
    for (const auto key : {"detail", "error"}) {
        simdjson::dom::element nested;
        if (doc[key].get(nested) == simdjson::SUCCESS && nested.is_object()) {
            if (const auto code = text(nested, "code"); !code.empty()) return code;
        }
    }
    return text(doc, "code");
}

bool flag(simdjson::dom::element node, std::string_view key) {
    bool value = false;
    return node[key].get(value) == simdjson::SUCCESS && value;
}

int count(simdjson::dom::element node, std::string_view key) {
    double value = 0.0;
    if (node[key].get(value) != simdjson::SUCCESS || !std::isfinite(value)) return 0;
    return static_cast<int>(std::clamp(value, 0.0, static_cast<double>(kMaxResets)));
}

int64_t instant(simdjson::dom::element node, std::string_view key) {
    const auto value = text(node, key);
    return value.empty() ? 0 : core::utils::time::parse_timestamp_or_duration(value);
}

int64_t now_seconds() {
    return std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}

void keep_offers(std::vector<UsageResetOffer>& offers, bool by_expiry, std::size_t first) {
    const auto begin = offers.begin() + static_cast<std::ptrdiff_t>(first);
    if (by_expiry) {
        constexpr auto kNever = std::numeric_limits<int64_t>::max();
        std::ranges::stable_sort(begin, offers.end(), std::less{}, [](const UsageResetOffer& offer) {
            return offer.expires_at > 0 ? offer.expires_at : kNever;
        });
    }
    if (offers.size() - first > static_cast<std::size_t>(kMaxResets)) {
        offers.resize(first + static_cast<std::size_t>(kMaxResets));
    }
}

UsageResetOutcome http_failure(long status, std::string_view code) {
    if (status == 429) return {.detail = "rate limited, try again in a minute"};
    const auto result = status >= 400 && status < 500 ? UsageResetResult::Refused
                                                      : UsageResetResult::Failed;
    if (status == 401 || status == 403) {
        return {.result = result, .detail = std::format("HTTP {}; sign in again", status)};
    }
    return {.result = result, .detail = code.empty() ? std::format("HTTP {}", status)
                                                     : std::format("HTTP {} {}", status, code)};
}

} // namespace usage_reset_wire

} // namespace core::llm
