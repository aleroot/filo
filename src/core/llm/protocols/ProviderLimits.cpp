#include "ProviderLimits.hpp"

#include "../transport/HttpHeaderUtils.hpp"
#include "core/utils/AsciiUtils.hpp"
#include "core/utils/JsonUtils.hpp"

#include <simdjson.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <limits>
#include <string>

namespace core::llm::protocols {
namespace {

struct NamedLimit {
    std::string_view name;
    LimitKind kind;
};

// Error classes from the providers' own documentation and SDKs. A quota is
// used up until someone pays or the plan resets; a rate limit passes on its own.
constexpr std::array kNamedLimits{
    // Anthropic, OpenAI, xAI, Mistral, OpenRouter and most compatible servers.
    NamedLimit{"rate_limit_error", LimitKind::RateLimit},
    NamedLimit{"rate_limit_exceeded", LimitKind::RateLimit},
    NamedLimit{"rate_limited", LimitKind::RateLimit},
    NamedLimit{"too_many_requests", LimitKind::RateLimit},
    // Moonshot (Kimi).
    NamedLimit{"rate_limit_reached_error", LimitKind::RateLimit},
    // Google (Gemini, Code Assist, Antigravity): per-minute and daily alike.
    NamedLimit{"resource_exhausted", LimitKind::RateLimit},
    // OpenAI API and ChatGPT plans (codex-rs UsageErrorBody).
    NamedLimit{"insufficient_quota", LimitKind::Quota},
    NamedLimit{"usage_limit_reached", LimitKind::Quota},
    NamedLimit{"usage_not_included", LimitKind::Quota},
    NamedLimit{"credit_balance_exhausted", LimitKind::Quota},
    NamedLimit{"organization_spend_limit_exceeded", LimitKind::Quota},
    NamedLimit{"project_spend_limit_exceeded", LimitKind::Quota},
    NamedLimit{"organization_usage_limit_exceeded", LimitKind::Quota},
    NamedLimit{"billing_hard_limit_reached", LimitKind::Quota},
    NamedLimit{"quota_exceeded", LimitKind::Quota},
    // Moonshot (Kimi): the balance or the plan is used up.
    NamedLimit{"exceeded_current_quota_error", LimitKind::Quota},
};

// Classes of a failure on the provider's side, which another attempt can
// outlive.
constexpr std::array<std::string_view, 8> kServerFailures{
    "server_error", "internal_server_error", "internal_error", "api_error",
    "overloaded_error", "service_unavailable", "unavailable", "internal",
};

/// What an error object says, whatever the provider's shape.
struct ErrorReading {
    std::string type;    ///< The first class it names (type, code or status).
    std::string message;
    std::int64_t status = 0; ///< A numeric code, when it carries an HTTP status.
    LimitKind limit = LimitKind::None;
    bool server_failure = false;
    std::int32_t retry_after = 0;
};

/// Seconds in a google.protobuf.Duration string ("30s", "1.5s"), rounded up.
[[nodiscard]] std::int32_t duration_seconds(std::string_view value) noexcept {
    if (!value.ends_with('s')) return 0;
    value.remove_suffix(1);
    double seconds = 0;
    const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), seconds);
    if (error != std::errc{} || end != value.data() + value.size() || !(seconds > 0)) return 0;
    return static_cast<std::int32_t>(
        std::min(std::ceil(seconds), static_cast<double>(std::numeric_limits<std::int32_t>::max())));
}

/// The wait a Google RetryInfo detail asks for, or 0.
[[nodiscard]] std::int32_t retry_info_seconds(simdjson::dom::object error) {
    simdjson::dom::array details;
    if (error["details"].get(details) != simdjson::SUCCESS) return 0;
    for (const auto detail : details) {
        std::string_view type;
        std::string_view delay;
        if (detail["@type"].get(type) == simdjson::SUCCESS && type.ends_with("google.rpc.RetryInfo")
            && detail["retryDelay"].get(delay) == simdjson::SUCCESS) {
            return duration_seconds(delay);
        }
    }
    return 0;
}

/// The error @p document carries — `{"error":{...}}`, `{"error":"..."}`, or
/// either as the first element of an array (Gemini without SSE framing).
[[nodiscard]] std::optional<ErrorReading> read_error(simdjson::dom::element document) {
    if (simdjson::dom::array items; document.get(items) == simdjson::SUCCESS) {
        if (items.at(0).get(document) != simdjson::SUCCESS) return std::nullopt;
    }
    const auto error = document["error"];
    if (std::string_view text; error.get(text) == simdjson::SUCCESS) {
        if (text.empty()) return std::nullopt;
        return ErrorReading{.type = "error", .message = std::string(text)};
    }
    simdjson::dom::object object;
    if (error.get(object) != simdjson::SUCCESS) return std::nullopt;

    ErrorReading reading;
    for (const auto key : {"type", "code", "status"}) {
        const auto field = object[key];
        if (std::string_view name; field.get(name) == simdjson::SUCCESS && !name.empty()) {
            if (reading.type.empty()) reading.type = name;
            reading.limit = std::max(reading.limit, classify_limit(name));
            reading.server_failure = reading.server_failure
                || std::ranges::any_of(kServerFailures, [&](std::string_view failure) {
                       return core::utils::ascii::iequals(name, failure);
                   });
        } else if (std::int64_t code = 0; field.get(code) == simdjson::SUCCESS && reading.status == 0) {
            reading.status = code;
        }
    }
    if (std::string_view message; object["message"].get(message) == simdjson::SUCCESS) {
        reading.message = message;
    }
    reading.limit = std::max(reading.limit, classify_status(static_cast<int>(reading.status)));
    reading.server_failure = reading.server_failure || reading.status >= 500;
    reading.retry_after = retry_info_seconds(object);
    return reading;
}

[[nodiscard]] std::optional<ErrorReading> read_error(std::string_view json) {
    thread_local simdjson::dom::parser parser;
    const core::utils::json::ParserRetentionGuard guard{parser};
    simdjson::padded_string padded(json);
    simdjson::dom::element document;
    if (parser.parse(padded).get(document) != simdjson::SUCCESS) return std::nullopt;
    return read_error(document);
}

} // namespace

LimitKind classify_limit(std::string_view error_class) noexcept {
    const auto* const named = std::ranges::find_if(kNamedLimits, [&](const NamedLimit& limit) {
        return core::utils::ascii::iequals(error_class, limit.name);
    });
    return named == kNamedLimits.end() ? LimitKind::None : named->kind;
}

RateLimitInfo with_limit(RateLimitInfo state, const RateLimitInfo& heard) noexcept {
    state.is_rate_limited = true;
    state.retry_after = std::max(state.retry_after, heard.retry_after);
    state.requests_reset = std::max(state.requests_reset, heard.requests_reset);
    return state;
}

std::optional<RateLimitInfo> http_error_limit(const HttpResponse& response) {
    if (response.status_code < 400) return std::nullopt;
    LimitKind limit = classify_status(response.status_code);
    std::int32_t retry_after = transport::retry_after_seconds(response.headers);
    if (const auto error = read_error(response.body)) {
        limit = std::max(limit, error->limit);
        retry_after = std::max(retry_after, error->retry_after);
    }
    if (limit == LimitKind::None) return std::nullopt;
    return RateLimitInfo{.retry_after = retry_after, .is_rate_limited = true};
}

std::optional<ParseResult> json_stream_error(std::string_view data) {
    // Most chunks never mention an error: skip parsing them a second time.
    if (data.find("\"error\"") == std::string_view::npos) return std::nullopt;
    auto error = read_error(data);
    if (!error) return std::nullopt;

    ParseResult failure;
    failure.stream_error = true;
    failure.retryable_stream_error = error->limit == LimitKind::RateLimit
        || (error->limit == LimitKind::None && error->server_failure);
    failure.rate_limit.is_rate_limited = error->limit != LimitKind::None;
    failure.rate_limit.retry_after = error->retry_after;
    failure.stream_error_type = !error->type.empty() ? std::move(error->type)
        : error->status != 0                         ? std::to_string(error->status)
                                                     : std::string("error");
    failure.stream_error_message = std::move(error->message);
    return failure;
}

} // namespace core::llm::protocols
