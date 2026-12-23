#pragma once

#include "UsageResets.hpp"

#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

/// Kimi Code quota reset cards, as kimi-code Desktop reads and spends them
/// (packages/account/src/managed-quota-reset-cards.ts):
/// `GET {coding base}/quota-reset-cards`, then per card
/// `GET …/quota-reset-cards/{id}/eligibility` and `POST …/{id}/use`, with the
/// subscription's request headers. A card restores a share of the monthly
/// quota (named in the card) and clears the 5-hour window; on legacy plans
/// also the weekly one. Each card is its own offer.
namespace core::llm::kimi {

/// The cards of a list body that can still be spent, one offer each, the
/// first to expire first; empty when the body is not a list answer.
[[nodiscard]] std::vector<UsageResetOffer> parse_reset_cards(std::string_view list_body);

/// What an eligibility answer says about spending its card: nothing when it
/// may be spent now, otherwise the outcome a claim would have.
[[nodiscard]] std::optional<UsageResetOutcome> parse_card_eligibility(long status,
                                                                      std::string_view body);

/// The windows a card clears on this plan, from a usable eligibility
/// answer's `reset_code_5h` / `reset_code_7d`; empty when it names none.
[[nodiscard]] std::string parse_card_clears(std::string_view eligibility_body);

/// The answer of a `use` request.
[[nodiscard]] UsageResetOutcome parse_card_use(long status, std::string_view body);

/// Reset cards of the Kimi Code subscription at @p base_url; nothing for any
/// other endpoint (the public Moonshot API has none).
[[nodiscard]] std::shared_ptr<IUsageResets> make_usage_resets(
    std::string_view base_url, UsageResetCredentialSource credentials,
    UsageResetTransport transport = {});

} // namespace core::llm::kimi
