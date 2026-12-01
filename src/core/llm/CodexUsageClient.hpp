#pragma once

#include "UsageResets.hpp"
#include "protocols/ApiProtocol.hpp"

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace core::llm::codex {

/// Pure decoder of the ChatGPT backend's `GET /wham/usage` body, the reading
/// Codex shows in `/status`: the 5-hour and weekly windows (`rate_limit`),
/// the per-feature ones (`additional_rate_limits`, labelled like their
/// `x-<feature>-*` headers), the workspace's monthly credit limit
/// (`spend_control.individual_limit`, as "30d"), plan and credits. Business
/// workspaces metered by credits report `rate_limit: null`, so the monthly
/// limit is all they have. Malformed input yields nothing.
[[nodiscard]] std::optional<protocols::RateLimitInfo> parse_usage(std::string_view body);

/// `<...>/backend-api/wham/usage` for a ChatGPT backend base URL (the Codex
/// one is `https://chatgpt.com/backend-api/codex`); nothing for any other
/// host, so the credential never goes to an endpoint that did not ask for it.
[[nodiscard]] std::optional<std::string> usage_url(std::string_view base_url);

class IUsageSource {
public:
    virtual ~IUsageSource() = default;
    /// The usage of the account authorised by `request_headers`, read next to
    /// `base_url`.
    [[nodiscard]] virtual std::optional<protocols::RateLimitInfo> read(
        std::string_view base_url, const cpr::Header& request_headers) = 0;
};

/// One GET of `url` with `headers`, giving the body of a 200 and nothing on
/// any failure. Implementations must bound their I/O and allow concurrent calls.
using UsageTransport = std::function<std::optional<std::string>(
    std::string_view url, const cpr::Header& headers)>;

/// Defaults to one shared source over the network so protocol clones coalesce
/// reads per account. An injected transport gets an isolated cache.
[[nodiscard]] std::shared_ptr<IUsageSource> make_usage_source(UsageTransport transport = {});

// ── Rate-limit reset credits (codex-rs backend-client rate_limit_resets.rs) ──

/// The `rate_limit_reset_credits` summary of a `/wham/usage` body: nothing
/// when the field is absent or null. `applicable_available_count`, when the
/// backend sends it, is how many apply now; otherwise every one is offered
/// and the backend decides.
[[nodiscard]] std::optional<UsageResetOffer> parse_reset_credits(std::string_view usage_body);

/// Narrows @p offer with `GET /wham/rate-limit-reset-credits`: the
/// `available` credit that expires first becomes the one a claim spends.
void apply_reset_credit_details(UsageResetOffer& offer, std::string_view details_body);

/// The answer of `POST /wham/rate-limit-reset-credits/consume`.
[[nodiscard]] UsageResetOutcome parse_reset_consume(long status, std::string_view body);

/// The JSON body of a consume request; `credit_id` is omitted when empty.
[[nodiscard]] std::string reset_consume_body(std::string_view redeem_request_id,
                                             std::string_view credit_id);

/// Reset credits of the ChatGPT account next to @p base_url; nothing for any
/// host usage_url() refuses.
[[nodiscard]] std::shared_ptr<IUsageResets> make_usage_resets(
    std::string_view base_url, UsageResetCredentialSource credentials,
    UsageResetTransport transport = {});

} // namespace core::llm::codex
