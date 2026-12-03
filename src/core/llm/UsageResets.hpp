#pragma once

#include <cpr/cprtypes.h>

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

/// Banked usage-limit resets of a subscription account: ChatGPT/Codex
/// "rate-limit reset credits", Claude "usage-limit reset grants" and Z.ai
/// "reset cards". A reset refills the plan's rolling windows on demand. No
/// provider documents these endpoints; their own clients (Codex `/usage`,
/// Claude Code `/limit-reset`, ZCode) are the reference.
namespace core::llm {

/// One reset the account holds, as the provider reported it. A provider that
/// lists its resets one by one gets one offer each; one that only counts them
/// gets a single offer whose `count` stands for all of them.
struct UsageResetOffer {
    std::string kind;       ///< The provider's name for this kind of reset; empty when it has one kind.
    std::string claim_id;   ///< The reset a claim spends; empty lets the provider choose.
    std::string label;      ///< The provider's title for it; empty when unnamed.
    int count = 1;          ///< Resets this entry holds (a Claude grant may hold several).
    int64_t expires_at = 0; ///< Unix seconds it expires; 0 = unknown or never.
    std::string clears;     ///< The windows it refills, e.g. "5h, 7d"; empty = unknown.
    bool claimable = true;  ///< Filo offers to spend it now.
    /// Unclaimable: why. Claimable: what the provider says that the user
    /// should read before spending it (e.g. no limit needs a reset now).
    std::string note;
};

enum class UsageResetResult {
    Reset,          ///< The limits were refilled (or this claim already was).
    NothingToReset, ///< No window needed a reset; nothing was spent.
    NoCredit,       ///< The account holds no reset any more.
    Cooldown,       ///< Refused until `retry_at`.
    Ineligible,     ///< The account may not use resets.
    Refused,        ///< The provider settled the claim without a reset.
    Failed,         ///< No definitive answer: the claim may or may not have gone through.
};

struct UsageResetOutcome {
    UsageResetResult result = UsageResetResult::Failed;
    int64_t retry_at = 0; ///< Unix seconds, for Cooldown.
    std::string detail;   ///< The provider's reason, or the HTTP failure.
};

/// What a reset request is sent with: the provider's own request headers
/// (authorization and client identity) and the credential's properties.
struct UsageResetCredentials {
    cpr::Header headers;
    std::unordered_map<std::string, std::string> properties;
};
/// Reads fresh credentials; may block to refresh a token and may throw.
using UsageResetCredentialSource = std::function<std::optional<UsageResetCredentials>()>;

struct UsageResetRequest {
    std::string method; ///< "GET" or "POST".
    std::string url;
    cpr::Header headers;
    std::string body;
    std::chrono::milliseconds timeout{5000};
};
struct UsageResetResponse {
    long status = 0; ///< 0 when the request never got an answer.
    std::string body;
    std::string error; ///< Transport error, when status is 0.
};
/// Implementations must bound their I/O.
using UsageResetTransport = std::function<UsageResetResponse(const UsageResetRequest&)>;

/// The production transport: no redirects, body capped at 256 KiB.
[[nodiscard]] UsageResetResponse send_usage_reset_request(const UsageResetRequest& request);

class IUsageResets {
public:
    virtual ~IUsageResets() = default;
    /// Every reset the account holds, the one to spend first first; empty
    /// when it holds none or the read fails. Blocks on the network.
    [[nodiscard]] virtual std::vector<UsageResetOffer> read() = 0;
    /// Spends @p offer (one reset of it when its count is larger). @p request_id is the idempotency key:
    /// a retry of the same claim must reuse it so it cannot spend twice.
    [[nodiscard]] virtual UsageResetOutcome redeem(const UsageResetOffer& offer,
                                                   std::string_view request_id) = 0;
};

} // namespace core::llm
