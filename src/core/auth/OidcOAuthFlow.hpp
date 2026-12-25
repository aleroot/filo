#pragma once

#include "IOAuthFlow.hpp"
#include "IOAuthTokenRevoker.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace core::auth {

/**
 * OAuth 2.0 / OIDC public-client sign-in: discovery, a PKCE browser flow on
 * a loopback callback, the RFC 8628 device flow, refresh and RFC 7009
 * revocation. Providers describe their registration in a Client and decide
 * which token of the response authenticates requests (make_token).
 */
class OidcOAuthFlow : public IOAuthFlow, public IOAuthTokenRevoker {
public:
    using Parameters = std::vector<std::pair<std::string, std::string>>;

    struct Client {
        /// The sign-in as the user knows it ("Grok", "Mistral").
        std::string product_name;
        /// Who runs the issuer, for protocol errors ("xAI", "Mistral").
        std::string vendor_name;
        std::string issuer;
        std::string client_id;
        std::vector<std::string> scopes;
        /// Extra authorization-request fields (xAI `referrer`, Mistral `audience`).
        Parameters authorization_parameters;
        /// Extra device-authorization fields.
        Parameters device_parameters;
        /// Headers on every request to the issuer.
        Parameters headers;
        /// Loopback port the registration allows; 0 takes any free port.
        int redirect_port = 0;
        /// SSH or an explicit choice: approve on another device instead of a
        /// loopback callback that cannot be reached.
        bool prefer_device_flow = false;
    };

    struct DiscoveryDocument {
        std::string authorization_endpoint;
        std::string token_endpoint;
        std::string revocation_endpoint; // optional — empty when not advertised
        // RFC 8628 device-authorization endpoint (optional — empty when the
        // issuer does not advertise device flow).
        std::string device_authorization_endpoint;
    };

    /// RFC 8628 device-authorization response.
    struct DeviceAuthorization {
        std::string device_code;
        std::string user_code;
        std::string verification_uri;
        std::string verification_uri_complete;
        int expires_in = 0;   // seconds
        int interval    = 5;  // minimum polling interval (seconds)
    };

    explicit OidcOAuthFlow(Client client);

    OAuthToken login() override;
    OAuthToken refresh(std::string_view refresh_token) override;

    /// Best-effort RFC 7009 revocation via the OIDC discovery
    /// `revocation_endpoint`, when the issuer advertises one.
    void revoke(const OAuthToken& token) override;

    [[nodiscard]] const Client& client() const noexcept { return client_; }

    /// Throws naming `vendor_name` when either required endpoint is missing.
    [[nodiscard]] static DiscoveryDocument parse_discovery_response(
        std::string_view json, std::string_view vendor_name);
    [[nodiscard]] static DeviceAuthorization parse_device_authorization_response(
        std::string_view json, std::string_view vendor_name);
    [[nodiscard]] static std::string build_authorization_url(
        std::string_view authorization_endpoint,
        std::string_view client_id,
        std::string_view redirect_uri,
        const std::vector<std::string>& scopes,
        std::string_view state,
        std::string_view nonce,
        std::string_view code_challenge,
        const Parameters& extra_parameters);
    [[nodiscard]] static std::string join_scopes(const std::vector<std::string>& scopes);

protected:
    /// The token a successful token-endpoint response gives. `expected_nonce`
    /// is empty for responses that carry no fresh nonce (device, refresh).
    [[nodiscard]] virtual OAuthToken make_token(std::string_view json,
                                                std::int64_t request_time_unix,
                                                std::string_view expected_nonce) const = 0;

    /// Account context a fresh sign-in still needs (a tenant, say); runs once
    /// per login, never on refresh.
    [[nodiscard]] virtual OAuthToken complete_login(OAuthToken token) const { return token; }

private:
    [[nodiscard]] DiscoveryDocument discover() const;
    [[nodiscard]] OAuthToken browser_login(const DiscoveryDocument& discovery);
    [[nodiscard]] OAuthToken device_login(const DiscoveryDocument& discovery);
    [[nodiscard]] DeviceAuthorization request_device_authorization(
        const DiscoveryDocument& discovery) const;
    [[nodiscard]] OAuthToken exchange_code(const DiscoveryDocument& discovery,
                                           std::string_view code,
                                           std::string_view redirect_uri,
                                           std::string_view verifier,
                                           std::string_view nonce) const;

    Client client_;
};

} // namespace core::auth
