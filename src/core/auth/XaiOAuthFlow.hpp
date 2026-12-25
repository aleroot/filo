#pragma once

#include "OidcOAuthFlow.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace core::auth {

/** xAI OAuth2/OIDC flow compatible with the public Grok Build client. */
class XaiOAuthFlow final : public OidcOAuthFlow {
public:
    static constexpr std::string_view kIssuer = "https://auth.x.ai";
    static constexpr std::string_view kClientId =
        "b1a00492-073a-47ea-816f-4c329264a828";
    static constexpr std::string_view kReferrer = "grok-build";

    /// @param prefer_device_flow  Force the RFC 8628 device flow instead of the
    ///                            browser/localhost flow. Useful for SSH, Docker,
    ///                            and other headless environments.
    XaiOAuthFlow();
    explicit XaiOAuthFlow(bool prefer_device_flow);
    XaiOAuthFlow(std::string issuer,
                 std::string client_id,
                 std::vector<std::string> scopes,
                 std::string referrer = std::string(kReferrer),
                 bool prefer_device_flow = false);

    [[nodiscard]] static std::vector<std::string> default_scopes();
    [[nodiscard]] static DiscoveryDocument parse_discovery_response(std::string_view json);
    [[nodiscard]] static DeviceAuthorization parse_device_authorization_response(
        std::string_view json);
    [[nodiscard]] static OAuthToken parse_token_response(
        std::string_view json,
        std::int64_t request_time_unix,
        std::string_view issuer,
        std::string_view client_id,
        std::string_view expected_nonce = {});
    [[nodiscard]] static std::string build_authorization_url(
        std::string_view authorization_endpoint,
        std::string_view client_id,
        std::string_view redirect_uri,
        const std::vector<std::string>& scopes,
        std::string_view state,
        std::string_view nonce,
        std::string_view code_challenge,
        std::string_view referrer);

protected:
    [[nodiscard]] OAuthToken make_token(std::string_view json,
                                        std::int64_t request_time_unix,
                                        std::string_view expected_nonce) const override;
};

} // namespace core::auth
