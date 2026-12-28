#include "ClaudeControlPlane.hpp"

#include "ClaudeCodeClient.hpp"
#include "core/auth/AuthenticationManager.hpp"
#include "core/llm/transport/ProviderEgress.hpp"

#include <atomic>

namespace core::llm::claude {

namespace {

constexpr std::string_view kClaudeOAuth = "oauth_claude";

std::string base_url_of(const core::config::ProviderConfig& provider) {
    return provider.base_url.empty() ? std::string(kFirstPartyApiUrl) : provider.base_url;
}

} // namespace

ClaudeControlPlaneSource::ClaudeControlPlaneSource(CredentialFactory credentials,
                                                   Transport transport)
    : credentials_(std::move(credentials)), transport_(std::move(transport)) {}

bool ClaudeControlPlaneSource::applies_to(const core::config::AppConfig& config) const {
    const auto provider = config.providers.find(config.default_provider);
    return provider != config.providers.end()
        && provider->second.auth_type == kClaudeOAuth
        && is_first_party_url(base_url_of(provider->second));
}

core::config::RemoteConfiguration ClaudeControlPlaneSource::cached(
    const core::config::AppConfig& config, const std::filesystem::path& config_directory) const {
    if (!applies_to(config)) return {};
    const auto credentials = credentials_(config, config_directory);
    const auto auth = credentials ? credentials->stored_auth() : std::nullopt;
    if (!auth) return {};
    return cached_control_plane(base_url_of(config.providers.at(config.default_provider)),
                                *auth, config_directory);
}

core::config::RemoteConfiguration ClaudeControlPlaneSource::fetch(
    const core::config::AppConfig& config, const std::filesystem::path& config_directory,
    std::stop_token stop) {
    if (!applies_to(config)) return {};
    const auto& provider = config.providers.at(config.default_provider);
    const auto credentials = credentials_(config, config_directory);
    if (!credentials
        || credentials->availability() == core::auth::CredentialAvailability::Missing) {
        return {};
    }
    const auto base_url = base_url_of(provider);
    const protocols::ProtocolRequester requester =
        [&](const protocols::ProtocolRequest& request) {
            return transport_(config, base_url, request, stop);
        };
    return fetch_control_plane(base_url, credentials->get_auth(), requester, config_directory);
}

std::shared_ptr<core::config::IRemoteConfigSource> make_control_plane_source() {
    return std::make_shared<ClaudeControlPlaneSource>(
        [](const core::config::AppConfig& config, const std::filesystem::path& directory) {
            auto authentication =
                core::auth::AuthenticationManager::create_with_defaults(directory.string());
            return authentication.create_credential_source(
                config.default_provider, config.providers.at(config.default_provider));
        },
        [](const core::config::AppConfig& config, std::string_view base_url,
           const protocols::ProtocolRequest& request, std::stop_token stop) {
            std::atomic_bool cancelled = false;
            const std::stop_callback cancel(stop, [&cancelled] { cancelled = true; });
            transport::ProviderEgress egress(config.default_provider, base_url, "", cancelled);
            if (const auto refusal = egress.refusal()) {
                return protocols::ProtocolResponse{.error = *refusal};
            }
            return egress.perform(request);
        });
}

} // namespace core::llm::claude
