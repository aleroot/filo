#pragma once

#include <filesystem>
#include <string>

namespace core::llm::claude {

/// One cached control-plane response: the validator and body kept so a 304 or
/// a transient failure can be answered without the network.
struct CachedDocument {
    bool present = false;
    long long status = 0;
    std::string etag;
    std::string body;

    friend bool operator==(const CachedDocument&, const CachedDocument&) = default;
};

struct ControlPlaneCache {
    CachedDocument settings;
    CachedDocument policy;
};

/// Reads the cache file; a missing or malformed file is an empty cache.
[[nodiscard]] ControlPlaneCache load_cache(const std::filesystem::path& path);

/// Writes @p updates under an interprocess lock. Each document is reconciled
/// against what another process wrote since @p original was read, so a stale
/// snapshot never overwrites a newer completed update.
/// @throws std::runtime_error when the lock or the write fails.
void save_cache(const std::filesystem::path& path,
                const ControlPlaneCache& original,
                const ControlPlaneCache& updates);

} // namespace core::llm::claude
