#pragma once
#include "protocols/RateLimitInfo.hpp"

#include <cpr/cprtypes.h>
#include <functional>
#include <memory>
#include <optional>
#include <string_view>

namespace core::llm {
/// Pure decoder. Missing or inconsistent quota is unknown, never zero usage.
/// `model` selects the view: its own `model_remains` entry when the server
/// lists one, else the shared text bucket. A weekly-only model (M4, DeepSeek-Flash) drops the
/// 5-hour window of a shared bucket, which does not meter it. Empty means the
/// pay-as-you-go default model.
[[nodiscard]] std::optional<protocols::RateLimitInfo> parse_minimax_quota(
    std::string_view body, std::string_view model = {});

class IMiniMaxUsageSource {
public:
    virtual ~IMiniMaxUsageSource() = default;
    [[nodiscard]] virtual std::optional<protocols::RateLimitInfo> read(
        std::string_view base_url, const cpr::Header& request_headers, std::string_view model) = 0;
};
/// Fetch one account's quota as seen by a model (key, model); implementations
/// must bound their network work and permit concurrent calls for different
/// accounts.
using MiniMaxQuotaFetcher = std::function<std::optional<protocols::RateLimitInfo>(
    std::string_view, std::string_view)>;

/// Defaults to a shared source so protocol clones coalesce reads per account.
/// An injected fetcher creates an isolated cache for deterministic verification.
[[nodiscard]] std::shared_ptr<IMiniMaxUsageSource> make_minimax_usage_source(
    MiniMaxQuotaFetcher fetcher = {});
} // namespace core::llm
