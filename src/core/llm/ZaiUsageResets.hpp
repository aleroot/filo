#pragma once

#include "UsageResets.hpp"

#include <memory>
#include <string>
#include <string_view>
#include <vector>

/// Z.ai GLM Coding Plan reset cards, as ZCode reads and spends them:
/// `GET /api/biz/customer-package-reset/list?targetType=PERSONAL` and
/// `POST /api/biz/customer-package-reset/use`, on api.z.ai or
/// open.bigmodel.cn with the plan's API key as a Bearer token. A 5-hour card
/// refills the 5-hour limit; a weekly card refills the weekly and the 5-hour
/// one. Each card is its own offer.
namespace core::llm::zai {

inline constexpr std::string_view kFiveHourCard = "FIVE_HOUR";
inline constexpr std::string_view kWeeklyCard = "WEEK";

/// The cards of a list body that can still be spent, one offer each: the
/// 5-hour cards, then the weekly ones, each the first to expire first; empty
/// when the body is not a successful answer.
[[nodiscard]] std::vector<UsageResetOffer> parse_reset_cards(std::string_view list_body);

/// The answer of a `use` request.
[[nodiscard]] UsageResetOutcome parse_reset_card_use(long status, std::string_view body);

/// The JSON body that spends card @p record_id of kind @p reset_type.
[[nodiscard]] std::string reset_card_use_body(std::string_view reset_type,
                                              std::string_view record_id,
                                              std::string_view request_id);

/// Reset cards of the Coding Plan account next to @p base_url; nothing for
/// any host but Z.ai's two regional ones.
[[nodiscard]] std::shared_ptr<IUsageResets> make_usage_resets(
    std::string_view base_url, UsageResetCredentialSource credentials,
    UsageResetTransport transport = {});

} // namespace core::llm::zai
