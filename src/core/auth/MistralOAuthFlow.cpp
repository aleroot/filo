#include "MistralOAuthFlow.hpp"

#include "IdTokenClaims.hpp"

#include <cpr/cpr.h>
#include <simdjson.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <utility>

namespace core::auth {
namespace {

constexpr std::string_view kVendor = "Mistral";
constexpr std::string_view kWorkspaceEnv = "VIBE_CLI_OIDC_WORKSPACE_ID";
constexpr std::string_view kOrganizationEnv = "VIBE_CLI_OIDC_ORGANIZATION_ID";
// Vibe's discovery bounds: 100 per page, at most 10 pages.
constexpr int kWorkspacePageSize = 100;
constexpr int kMaxWorkspacePages = 10;

[[nodiscard]] std::string env(std::string_view name) {
    const char* value = std::getenv(std::string(name).c_str());
    return value ? std::string(value) : std::string();
}

[[nodiscard]] OidcOAuthFlow::Client mistral_client(bool prefer_device_flow) {
    return {
        .product_name = "Mistral",
        .vendor_name = std::string(kVendor),
        .issuer = std::string(MistralOAuthFlow::kIssuer),
        .client_id = std::string(MistralOAuthFlow::kClientId),
        .scopes = MistralOAuthFlow::default_scopes(),
        .authorization_parameters = {{"audience", std::string(MistralOAuthFlow::kAudience)}},
        .device_parameters = {{"audience", std::string(MistralOAuthFlow::kAudience)}},
        .redirect_port = MistralOAuthFlow::kRedirectPort,
        .prefer_device_flow = prefer_device_flow,
    };
}

} // namespace

MistralOAuthFlow::MistralOAuthFlow(bool prefer_device_flow)
    : OidcOAuthFlow(mistral_client(prefer_device_flow)) {}

std::vector<std::string> MistralOAuthFlow::default_scopes() {
    return {"openid", "offline_access", "email", "profile"};
}

OAuthToken MistralOAuthFlow::parse_token_response(std::string_view json,
                                                  std::int64_t request_time_unix,
                                                  std::string_view expected_nonce) {
    simdjson::dom::parser parser;
    simdjson::padded_string padded(json);
    simdjson::dom::element doc = parser.parse(padded);
    std::string_view value;
    std::string id_token;
    OAuthToken token;
    if (doc["id_token"].get_string().get(value) == simdjson::SUCCESS) {
        id_token = std::string(value);
    }
    if (id_token.empty()) {
        throw std::runtime_error(
            "Mistral sign-in returned no ID token. Run `filo --auth mistral` again.");
    }
    if (doc["refresh_token"].get_string().get(value) == simdjson::SUCCESS) {
        token.refresh_token = std::string(value);
    }

    const IdTokenClaims claims = parse_id_token_claims(id_token);
    if (!expected_nonce.empty() && claims.nonce != expected_nonce) {
        throw std::runtime_error("Mistral OIDC nonce mismatch");
    }
    token.access_token = std::move(id_token);
    token.token_type = "Bearer";
    token.expires_at = claims.expires_at;
    if (std::int64_t expires_in = 0;
        token.expires_at == 0
        && doc["expires_in"].get_int64().get(expires_in) == simdjson::SUCCESS) {
        token.expires_at = request_time_unix + expires_in;
    }
    if (token.expires_at == 0) token.expires_at = request_time_unix + 3600;
    token.issuer = std::string(kIssuer);
    token.client_id = std::string(kClientId);
    token.scopes = default_scopes();
    token.user_id = claims.subject;
    token.email = claims.email;
    return token;
}

std::vector<MistralOAuthFlow::Workspace> MistralOAuthFlow::parse_workspaces(std::string_view json) {
    simdjson::dom::parser parser;
    simdjson::padded_string padded(json);
    simdjson::dom::element doc;
    simdjson::dom::array entries;
    if (parser.parse(padded).get(doc) != simdjson::SUCCESS
        || doc["workspaces"].get(entries) != simdjson::SUCCESS) {
        return {};
    }
    const auto text = [](simdjson::dom::element entry, std::string_view key) {
        std::string_view value;
        return entry[key].get(value) == simdjson::SUCCESS ? std::string(value) : std::string();
    };
    std::vector<Workspace> workspaces;
    for (simdjson::dom::element entry : entries) {
        workspaces.push_back({
            .organization_id = text(entry, "organization_id"),
            .workspace_id = text(entry, "id"),
            .name = text(entry, "name"),
        });
    }
    return workspaces;
}

std::optional<MistralOAuthFlow::Workspace> MistralOAuthFlow::select_workspace(
    std::span<const Workspace> workspaces, std::string_view workspace_id) {
    const auto it = std::ranges::find_if(workspaces, [&](const Workspace& workspace) {
        return !workspace.organization_id.empty() && !workspace.workspace_id.empty()
            && (workspace_id.empty() || workspace.workspace_id == workspace_id);
    });
    return it == workspaces.end() ? std::nullopt : std::optional(*it);
}

OAuthToken MistralOAuthFlow::make_token(std::string_view json,
                                        std::int64_t request_time_unix,
                                        std::string_view expected_nonce) const {
    return parse_token_response(json, request_time_unix, expected_nonce);
}

OAuthToken MistralOAuthFlow::complete_login(OAuthToken token) const {
    if (const std::string organization = env(kOrganizationEnv); !organization.empty()) {
        token.organization_id = organization;
        token.workspace_id = env(kWorkspaceEnv);
        return token;
    }

    const std::string wanted = env(kWorkspaceEnv);
    const std::string url = std::string(kAudience) + "/v1/users/me/workspaces";
    for (int page = 0; page < kMaxWorkspacePages; ++page) {
        const cpr::Response response = cpr::Get(
            cpr::Url{url},
            cpr::Header{{"Authorization", "Bearer " + token.access_token},
                        {"Accept", "application/json"}},
            cpr::Parameters{{"limit", std::to_string(kWorkspacePageSize)},
                            {"offset", std::to_string(page * kWorkspacePageSize)}},
            cpr::Timeout{10000});
        if (response.status_code == 401) {
            throw std::runtime_error("Mistral refused the new sign-in. Try `filo --auth mistral` again.");
        }
        if (response.status_code < 200 || response.status_code >= 300) {
            throw std::runtime_error(
                "Could not list your Mistral workspaces (HTTP "
                + std::to_string(response.status_code) + "). Retry, or set "
                + std::string(kOrganizationEnv) + ".");
        }
        const std::vector<Workspace> workspaces = parse_workspaces(response.text);
        if (auto workspace = select_workspace(workspaces, wanted)) {
            token.organization_id = std::move(workspace->organization_id);
            token.workspace_id = std::move(workspace->workspace_id);
            const std::string& label = workspace->name.empty() ? token.workspace_id : workspace->name;
            std::fprintf(stdout, "Using Mistral workspace: %s\n", label.c_str());
            std::fflush(stdout);
            return token;
        }
        if (std::cmp_less(workspaces.size(), kWorkspacePageSize)) break;
    }
    throw std::runtime_error(
        wanted.empty()
            ? "No accessible Mistral workspace found for this account. Check your "
              "membership at console.mistral.ai."
            : "Mistral workspace " + wanted + " (" + std::string(kWorkspaceEnv)
                + ") is not one this account can access.");
}

} // namespace core::auth
