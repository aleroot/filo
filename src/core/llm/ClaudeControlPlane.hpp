#pragma once

#include "core/auth/ICredentialSource.hpp"
#include "core/config/ConfigManager.hpp"
#include "core/llm/protocols/ProtocolRequest.hpp"

#include <filesystem>
#include <string_view>

namespace core::llm::claude {

/** Parses the versioned Claude Code remote-settings envelope. */
[[nodiscard]] core::config::RemoteConfiguration parse_control_plane_settings(
    std::string_view body);

/** Parses the route restrictions delivered by Claude Code's policy limits. */
[[nodiscard]] core::config::RemoteConfiguration parse_control_plane_policy(
    std::string_view body);

/**
 * Fetches both account documents through the provider-owned transport. The
 * cache is credential-scoped and is used for 304 responses or transient
 * failures; no credential is written to it.
 */
[[nodiscard]] core::config::RemoteConfiguration fetch_control_plane(
    std::string_view base_url,
    const core::auth::AuthInfo& auth,
    const protocols::ProtocolRequester& requester,
    const std::filesystem::path& cache_directory);

/**
 * Builds the ConfigManager dependency for the active first-party OAuth Claude
 * provider. Other providers, API-key sessions and custom endpoints do not
 * cause control-plane traffic.
 */
[[nodiscard]] core::config::ConfigManager::RemoteConfigLoader
make_control_plane_loader();

} // namespace core::llm::claude
