#pragma once

#include "OidcOAuthFlow.hpp"

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace core::auth {

/**
 * Mistral account sign-in, as mistral-vibe 3.2.9's CLI performs it
 * (vibe/setup/auth/_oidc_*.py): the public CLI client at auth.mistral.ai,
 * PKCE on the registered loopback callback or the device flow, and the
 * `https://api.mistral.ai` audience.
 *
 * The ID token, not the access token, authenticates API requests, together
 * with the organization and workspace it acts in: the token names a user,
 * not a tenant, so a sign-in reads the user's workspaces and keeps the first
 * (Vibe's discover_tenant) unless VIBE_CLI_OIDC_WORKSPACE_ID or
 * VIBE_CLI_OIDC_ORGANIZATION_ID names one.
 */
class MistralOAuthFlow final : public OidcOAuthFlow {
public:
    static constexpr std::string_view kIssuer = "https://auth.mistral.ai";
    static constexpr std::string_view kClientId = "829da7e7-628f-4795-829a-8cca609c76d4";
    static constexpr std::string_view kAudience = "https://api.mistral.ai";
    /// The registration accepts only http://127.0.0.1:8766/callback.
    static constexpr int kRedirectPort = 8766;

    struct Workspace {
        std::string organization_id;
        std::string workspace_id;
        std::string name;
    };

    explicit MistralOAuthFlow(bool prefer_device_flow = false);

    [[nodiscard]] static std::vector<std::string> default_scopes();

    /// The ID token becomes the bearer and its `exp` the expiry. Throws when
    /// the response carries no ID token or a nonce other than `expected_nonce`.
    [[nodiscard]] static OAuthToken parse_token_response(
        std::string_view json,
        std::int64_t request_time_unix,
        std::string_view expected_nonce = {});

    /// The workspaces on one page of GET /v1/users/me/workspaces, in order;
    /// entries without an id or organization are kept so the page size counts.
    [[nodiscard]] static std::vector<Workspace> parse_workspaces(std::string_view json);

    /// The workspace named `workspace_id`, else (when it is empty) the first
    /// usable one.
    [[nodiscard]] static std::optional<Workspace> select_workspace(
        std::span<const Workspace> workspaces, std::string_view workspace_id);

protected:
    [[nodiscard]] OAuthToken make_token(std::string_view json,
                                        std::int64_t request_time_unix,
                                        std::string_view expected_nonce) const override;
    [[nodiscard]] OAuthToken complete_login(OAuthToken token) const override;
};

} // namespace core::auth
