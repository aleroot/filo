#pragma once

#include "core/auth/ICredentialSource.hpp"
#include "core/config/ConfigManager.hpp"
#include "core/llm/protocols/ProtocolRequest.hpp"

#include <filesystem>
#include <functional>
#include <memory>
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
 * Claude's account control plane as a provider-neutral configuration source.
 * It applies only to the first-party OAuth Claude provider; other providers,
 * API-key sessions and custom endpoints cause no control-plane traffic.
 *
 * Credentials and transport are injected, so the source holds no knowledge of
 * how Filo stores logins or opens sockets.
 */
class ClaudeControlPlaneSource final : public core::config::IRemoteConfigSource {
public:
    /// The provider's credential source, or null when it has no login.
    using CredentialFactory = std::function<std::shared_ptr<core::auth::ICredentialSource>(
        const core::config::AppConfig&, const std::filesystem::path& config_directory)>;
    /// Performs one request to @p base_url under the provider's egress policy.
    using Transport = std::function<protocols::ProtocolResponse(
        const core::config::AppConfig&, std::string_view base_url,
        const protocols::ProtocolRequest&)>;

    ClaudeControlPlaneSource(CredentialFactory credentials, Transport transport);

    [[nodiscard]] bool applies_to(const core::config::AppConfig& config) const override;
    [[nodiscard]] core::config::RemoteConfiguration fetch(
        const core::config::AppConfig& config,
        const std::filesystem::path& config_directory) override;

private:
    CredentialFactory credentials_;
    Transport transport_;
};

/// The production source: Filo's authentication manager and provider egress.
[[nodiscard]] std::shared_ptr<core::config::IRemoteConfigSource> make_control_plane_source();

} // namespace core::llm::claude
