#include "ClaudeControlPlane.hpp"

#include "ClaudeCodeClient.hpp"
#include "core/auth/AuthenticationManager.hpp"
#include "core/llm/transport/ProviderEgress.hpp"
#include "core/logging/Logger.hpp"

#include <atomic>
#include <stdexcept>

namespace core::llm::claude {

using core::config::RemoteConfiguration;

core::config::ConfigManager::RemoteConfigLoader make_control_plane_loader() {
    return [](const core::config::AppConfig& config,
              const std::filesystem::path& config_directory) -> RemoteConfiguration {
        const auto provider = config.providers.find(config.default_provider);
        if (provider == config.providers.end() || provider->second.auth_type != "oauth_claude") {
            return {};
        }
        const auto base_url = provider->second.base_url.empty()
            ? std::string(kFirstPartyApiUrl)
            : provider->second.base_url;
        if (!is_first_party_url(base_url)) return {};
        auto authentication = core::auth::AuthenticationManager::create_with_defaults(
            config_directory.string());
        auto credentials = authentication.create_credential_source(
            config.default_provider, provider->second);
        if (!credentials
            || credentials->availability() == core::auth::CredentialAvailability::Missing) {
            return {};
        }
        const auto auth = credentials->get_auth();
        std::atomic_bool cancelled = false;
        transport::ProviderEgress egress(config.default_provider, base_url, "", cancelled);
        if (egress.refusal()) throw std::runtime_error(*egress.refusal());
        const protocols::ProtocolRequester requester =
            [&](const protocols::ProtocolRequest& request) {
                return egress.perform(request);
            };
        auto result = fetch_control_plane(base_url, auth, requester, config_directory);
        for (const auto& diagnostic : result.diagnostics) {
            core::logging::info("Claude control plane: {}", diagnostic);
        }
        return result;
    };
}

} // namespace core::llm::claude
