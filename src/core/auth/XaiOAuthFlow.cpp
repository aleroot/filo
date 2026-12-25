#include "XaiOAuthFlow.hpp"

#include "IdTokenClaims.hpp"
#include "XaiGrokClientIdentity.hpp"

#include <simdjson.h>

#include <stdexcept>

namespace core::auth {
namespace {

constexpr std::string_view kVendor = "xAI";

[[nodiscard]] OidcOAuthFlow::Client xai_client(std::string issuer,
                                               std::string client_id,
                                               std::vector<std::string> scopes,
                                               std::string referrer,
                                               bool prefer_device_flow) {
    return {
        .product_name = "Grok",
        .vendor_name = std::string(kVendor),
        .issuer = std::move(issuer),
        .client_id = std::move(client_id),
        .scopes = std::move(scopes),
        .authorization_parameters = {{"referrer", std::move(referrer)}},
        .headers = {{"x-grok-client-version", std::string(xai_grok::kClientVersion)}},
        .prefer_device_flow = prefer_device_flow,
    };
}

} // namespace

XaiOAuthFlow::XaiOAuthFlow() : XaiOAuthFlow(/*prefer_device_flow=*/false) {}

XaiOAuthFlow::XaiOAuthFlow(bool prefer_device_flow)
    : XaiOAuthFlow(std::string(kIssuer),
                   std::string(kClientId),
                   default_scopes(),
                   std::string(kReferrer),
                   prefer_device_flow) {}

XaiOAuthFlow::XaiOAuthFlow(std::string issuer,
                           std::string client_id,
                           std::vector<std::string> scopes,
                           std::string referrer,
                           bool prefer_device_flow)
    : OidcOAuthFlow(xai_client(std::move(issuer), std::move(client_id),
                               std::move(scopes), std::move(referrer),
                               prefer_device_flow)) {}

std::vector<std::string> XaiOAuthFlow::default_scopes() {
    return {
        "openid",
        "profile",
        "email",
        "offline_access",
        "grok-cli:access",
        "api:access",
        "conversations:read",
        "conversations:write",
        "workspaces:read",
        "workspaces:write",
    };
}

XaiOAuthFlow::DiscoveryDocument
XaiOAuthFlow::parse_discovery_response(std::string_view json) {
    return OidcOAuthFlow::parse_discovery_response(json, kVendor);
}

XaiOAuthFlow::DeviceAuthorization
XaiOAuthFlow::parse_device_authorization_response(std::string_view json) {
    return OidcOAuthFlow::parse_device_authorization_response(json, kVendor);
}

OAuthToken XaiOAuthFlow::parse_token_response(std::string_view json,
                                               std::int64_t request_time_unix,
                                               std::string_view issuer,
                                               std::string_view client_id,
                                               std::string_view expected_nonce) {
    simdjson::dom::parser parser;
    simdjson::padded_string padded(json);
    simdjson::dom::element doc = parser.parse(padded);
    OAuthToken token;
    std::string_view value;
    std::int64_t expires_in = 0;
    std::string id_token;
    if (doc["access_token"].get_string().get(value) == simdjson::SUCCESS)
        token.access_token = std::string(value);
    if (doc["refresh_token"].get_string().get(value) == simdjson::SUCCESS)
        token.refresh_token = std::string(value);
    if (doc["token_type"].get_string().get(value) == simdjson::SUCCESS)
        token.token_type = std::string(value);
    if (doc["id_token"].get_string().get(value) == simdjson::SUCCESS)
        id_token = std::string(value);
    if (doc["expires_in"].get_int64().get(expires_in) == simdjson::SUCCESS)
        token.expires_at = request_time_unix + expires_in;
    if (token.access_token.empty()) {
        throw std::runtime_error("xAI OAuth response does not contain an access token");
    }
    if (token.expires_at == 0) token.expires_at = request_time_unix + 30 * 24 * 60 * 60;
    token.issuer = std::string(issuer);
    token.client_id = std::string(client_id);
    token.scopes = default_scopes();

    if (!id_token.empty()) {
        const auto claims = parse_id_token_claims(id_token);
        if (!expected_nonce.empty() && claims.nonce != expected_nonce) {
            throw std::runtime_error("xAI OIDC nonce mismatch");
        }
        token.user_id = claims.subject;
        token.email = claims.email;
        token.principal_type = claims.principal_type;
        token.principal_id = claims.principal_id;
        token.team_id = claims.team_id;
    }
    return token;
}

std::string XaiOAuthFlow::build_authorization_url(
    std::string_view authorization_endpoint,
    std::string_view client_id,
    std::string_view redirect_uri,
    const std::vector<std::string>& scopes,
    std::string_view state,
    std::string_view nonce,
    std::string_view code_challenge,
    std::string_view referrer) {
    return OidcOAuthFlow::build_authorization_url(
        authorization_endpoint, client_id, redirect_uri, scopes, state, nonce,
        code_challenge, {{"referrer", std::string(referrer)}});
}

OAuthToken XaiOAuthFlow::make_token(std::string_view json,
                                    std::int64_t request_time_unix,
                                    std::string_view expected_nonce) const {
    return parse_token_response(
        json, request_time_unix, client().issuer, client().client_id, expected_nonce);
}

} // namespace core::auth
