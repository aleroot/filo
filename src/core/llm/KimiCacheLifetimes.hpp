#pragma once
#include <chrono>
#include <cpr/cprtypes.h>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>

namespace core::llm {

using KimiCacheLifetimeTable = std::map<std::string, std::chrono::seconds, std::less<>>;

/// Decodes the `estimated_cache_duration` document of Kimi Code's
/// `/client_configs` control plane: how long each model's prompt cache
/// survives idle (kimi-code apps/kimi-code/src/utils/cache-hint-config.ts).
/// nullopt when the body is another document or names no usable lifetime.
[[nodiscard]] std::optional<KimiCacheLifetimeTable> parse_kimi_cache_lifetimes(
    std::string_view body);

/// What a Kimi Code endpoint says about its prompt cache lifetimes, shared by
/// the clones of one provider's protocol.
class KimiCacheLifetimes : public std::enable_shared_from_this<KimiCacheLifetimes> {
public:
    /// Reads the table from an endpoint with a request's own headers;
    /// implementations must bound their network work.
    using Fetcher = std::function<std::optional<KimiCacheLifetimeTable>(
        std::string_view base_url, const cpr::Header& request_headers)>;

    /// Defaults to the `/client_configs` endpoint.
    explicit KimiCacheLifetimes(Fetcher fetcher = {});

    /// Reads the table on a detached, tracked thread when none was read in the
    /// last day, as kimi-code does. A failed read keeps the previous table and
    /// is retried after ten minutes.
    void refresh_in_background(std::string_view base_url,
                               const cpr::Header& request_headers) noexcept;

    /// The lifetime the endpoint gives @p model, once read.
    [[nodiscard]] std::optional<std::chrono::seconds> find(std::string_view model) const;

private:
    Fetcher fetcher_;
    mutable std::mutex mutex_;
    KimiCacheLifetimeTable table_;
    std::chrono::steady_clock::time_point next_read_{};
};

} // namespace core::llm
