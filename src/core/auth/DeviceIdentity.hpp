#pragma once

#include <filesystem>
#include <string>

namespace core::auth {

/**
 * @brief An install-stable anonymous device id, kept beside the credentials.
 *
 * Claude Code presents one device id per installation (its persisted
 * `userID`) in `metadata.user_id` on every request, so the id must survive
 * process restarts, renewed logins and concurrent Filo processes. The id is
 * 64 hex digits — the shape the wire carries — created on first use and
 * written with owner-only permissions under an interprocess lock.
 */
class PersistentDeviceId {
public:
    PersistentDeviceId(std::filesystem::path directory, std::string filename);

    /// The id, creating it on first call.
    [[nodiscard]] std::string get();

private:
    std::filesystem::path path_;
};

} // namespace core::auth
