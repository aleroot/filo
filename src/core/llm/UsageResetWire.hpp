#pragma once

#include "UsageResets.hpp"

#include <simdjson.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

/// Wire helpers shared by the providers' usage-reset clients. Internal to
/// core/llm: the public contract is UsageResets.hpp.
namespace core::llm::usage_reset_wire {

inline constexpr std::size_t kMaxBodyBytes = 256 * 1024;
/// Upper bound on any reset count a provider reports.
inline constexpr int kMaxResets = 1000;
/// Both official clients give a claim 25 seconds.
inline constexpr std::chrono::milliseconds kClaimTimeout = std::chrono::seconds(25);

/// @p body as a JSON object; nothing when empty, oversized or not an object.
[[nodiscard]] std::optional<simdjson::dom::element> parse_object(simdjson::dom::parser& parser,
                                                                 std::string_view body);
[[nodiscard]] std::string_view text(simdjson::dom::element node, std::string_view key);
/// The error code of a refusal: `detail.code`, `error.code` or `code`.
[[nodiscard]] std::string_view error_code(simdjson::dom::element doc);
[[nodiscard]] bool flag(simdjson::dom::element node, std::string_view key);
/// A non-negative count, clamped to kMaxResets; 0 when absent.
[[nodiscard]] int count(simdjson::dom::element node, std::string_view key);
/// A timestamp field as unix seconds; 0 when absent or unparseable.
[[nodiscard]] int64_t instant(simdjson::dom::element node, std::string_view key);
[[nodiscard]] int64_t now_seconds();

/// Keeps at most kMaxResets offers from @p first on: with @p by_expiry, the
/// ones that expire first, sorted so (one with no expiry last); otherwise the
/// first ones in their given order.
void keep_offers(std::vector<UsageResetOffer>& offers, bool by_expiry, std::size_t first = 0);

/// A claim answered with a non-success HTTP status (@p code: its error
/// code). A 4xx settles it (Refused); 429, 5xx and no status leave it open.
[[nodiscard]] UsageResetOutcome http_failure(long status, std::string_view code = {});

} // namespace core::llm::usage_reset_wire
