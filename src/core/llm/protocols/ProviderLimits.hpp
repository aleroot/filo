#pragma once

// ProviderLimits — how a provider says "you are out of requests or quota",
// read the same way for every protocol.
//
// Providers report a limit in three places: an HTTP status (429, 402 Payment
// Required), an error body naming its class (`rate_limit_error`,
// `insufficient_quota`, Google's `RESOURCE_EXHAUSTED`, ...), or an error
// object a stream sends in place of its next chunk. The transport reads the
// first two for every response (HttpStreamExchange); protocols whose stream
// can carry the third hand its data to json_stream_error. Business codes only
// one provider uses (MiniMax 2056, Z.ai 1308, DashScope token-plan codes) stay
// in that provider's protocol, which sets RateLimitInfo::is_rate_limited.

#include "ApiProtocol.hpp"

#include <cstdint>
#include <optional>
#include <string_view>

namespace core::llm::protocols {

/// What an error says about the account's limits. Ordered: a later kind is
/// the stronger statement.
enum class LimitKind : std::uint8_t {
    None,      ///< Not a limit: the request, the model or the service failed.
    RateLimit, ///< Too many requests or tokens for now; resets on its own.
    Quota,     ///< The plan, credit or spend allowance is used up.
};

/// The limit an error class names, as the providers Filo speaks spell it in
/// error.type, error.code or Google's error.status. Case-insensitive.
[[nodiscard]] LimitKind classify_limit(std::string_view error_class) noexcept;

/// The limit an HTTP status names by itself: 429 a rate limit, 402 Payment
/// Required an exhausted quota.
[[nodiscard]] constexpr LimitKind classify_status(int status) noexcept {
    return status == 429 ? LimitKind::RateLimit : status == 402 ? LimitKind::Quota : LimitKind::None;
}

/// True when @p error_class names a rate limit or an exhausted quota.
[[nodiscard]] inline bool names_rate_limit(std::string_view error_class) noexcept {
    return classify_limit(error_class) != LimitKind::None;
}

/// @p state (the provider's rate-limit state) once a response or a stream
/// reported the limit @p heard: a limit, lasting at least as long as either
/// says. A limit named in a body or a stream arrives after the headers that
/// set @p state, which alone may read as "not limited".
[[nodiscard]] RateLimitInfo with_limit(RateLimitInfo state, const RateLimitInfo& heard) noexcept;

/// The limit a failed HTTP response reports: status 429 or 402, or an error
/// body whose class names a limit. Its wait comes from Retry-After or a
/// Google RetryInfo detail. Nullopt for a success or any other failure.
[[nodiscard]] std::optional<RateLimitInfo> http_error_limit(const HttpResponse& response);

/// The error object a stream sent instead of its next chunk — `{"error":{...}}`
/// (OpenAI-compatible chat completions, Gemini, Code Assist) or
/// `{"error":"..."}` (Ollama) — as a stream failure: its class, its message,
/// the limit it names, and whether another attempt can succeed (a server
/// failure or a rate limit can, an exhausted quota cannot). Nullopt when
/// @p data is anything else.
[[nodiscard]] std::optional<ParseResult> json_stream_error(std::string_view data);

} // namespace core::llm::protocols
