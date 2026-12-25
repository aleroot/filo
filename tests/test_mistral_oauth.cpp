#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "core/auth/MistralOAuthFlow.hpp"
#include "core/auth/OAuthCredentialSource.hpp"
#include "core/auth/OAuthTokenManager.hpp"
#include "core/utils/Base64.hpp"

#include <memory>
#include <optional>
#include <span>
#include <string>

using Catch::Matchers::ContainsSubstring;
using core::auth::MistralOAuthFlow;

namespace {

[[nodiscard]] std::string jwt(std::string_view payload) {
    const auto encode = [](std::string_view text) {
        return core::utils::Base64::encode_url(std::span<const std::uint8_t>(
            reinterpret_cast<const std::uint8_t*>(text.data()), text.size()));
    };
    return encode(R"({"alg":"RS256"})") + "." + encode(payload) + ".signature";
}

class MemoryTokenStore final : public core::auth::ITokenStore {
public:
    explicit MemoryTokenStore(core::auth::OAuthToken token) : token_(std::move(token)) {}
    std::optional<core::auth::OAuthToken> load(std::string_view) override { return token_; }
    void save(std::string_view, const core::auth::OAuthToken& token) override { token_ = token; }
    void clear(std::string_view) override { token_.reset(); }

private:
    std::optional<core::auth::OAuthToken> token_;
};

class RefreshingFlow final : public core::auth::IOAuthFlow {
public:
    core::auth::OAuthToken login() override { throw std::runtime_error("unexpected login"); }
    core::auth::OAuthToken refresh(std::string_view) override {
        return MistralOAuthFlow::parse_token_response(
            R"({"id_token":")" + jwt(R"({"sub":"user","exp":4102444800})")
                + R"(","access_token":"opaque","refresh_token":"rotated"})",
            1000);
    }
};

} // namespace

TEST_CASE("Mistral sign-in uses Vibe's CLI registration", "[mistral][oauth]") {
    const MistralOAuthFlow flow;
    const auto& client = flow.client();
    CHECK(client.issuer == "https://auth.mistral.ai");
    CHECK(client.client_id == "829da7e7-628f-4795-829a-8cca609c76d4");
    CHECK(client.redirect_port == 8766);
    CHECK(MistralOAuthFlow::join_scopes(client.scopes) == "openid offline_access email profile");

    const std::string url = MistralOAuthFlow::build_authorization_url(
        "https://auth.mistral.ai/oauth2/auth", client.client_id,
        "http://127.0.0.1:8766/callback", client.scopes, "state-1", "nonce-1",
        "challenge-1", client.authorization_parameters);
    CHECK_THAT(url, ContainsSubstring("audience=https%3A%2F%2Fapi.mistral.ai"));
    CHECK_THAT(url, ContainsSubstring("redirect_uri=http%3A%2F%2F127.0.0.1%3A8766%2Fcallback"));
    CHECK_THAT(url, ContainsSubstring("code_challenge_method=S256"));
    CHECK_THAT(url, ContainsSubstring("nonce=nonce-1"));
    CHECK(client.device_parameters == client.authorization_parameters);
}

TEST_CASE("Mistral's ID token is the bearer and sets the expiry", "[mistral][oauth]") {
    const std::string id_token =
        jwt(R"({"sub":"user-7","email":"a@b.c","nonce":"n-1","exp":5000})");
    const auto token = MistralOAuthFlow::parse_token_response(
        R"({"access_token":"opaque","token_type":"bearer","expires_in":3600,)"
        R"("refresh_token":"refresh-1","id_token":")" + id_token + R"("})",
        1000, "n-1");
    CHECK(token.access_token == id_token);
    CHECK(token.token_type == "Bearer");
    CHECK(token.expires_at == 5000);
    CHECK(token.refresh_token == "refresh-1");
    CHECK(token.user_id == "user-7");
    CHECK(token.email == "a@b.c");

    CHECK_THROWS_WITH(
        MistralOAuthFlow::parse_token_response(
            R"({"id_token":")" + id_token + R"("})", 1000, "another-nonce"),
        ContainsSubstring("nonce mismatch"));
    CHECK_THROWS_WITH(
        MistralOAuthFlow::parse_token_response(R"({"access_token":"opaque"})", 1000),
        ContainsSubstring("no ID token"));

    // Without `exp`, the token endpoint's lifetime applies.
    const auto no_exp = MistralOAuthFlow::parse_token_response(
        R"({"expires_in":600,"id_token":")" + jwt(R"({"sub":"u"})") + R"("})", 1000);
    CHECK(no_exp.expires_at == 1600);
}

TEST_CASE("Mistral sign-in picks the first workspace or the one asked for",
          "[mistral][oauth][tenant]") {
    const auto page = MistralOAuthFlow::parse_workspaces(R"({"workspaces":[
        {"id":"ws-x","name":"No organization"},
        {"id":"ws-a","organization_id":"org-1","name":"Personal"},
        {"id":"ws-b","organization_id":"org-2","name":"Team"}]})");
    CHECK(page.size() == 3);
    const auto first = MistralOAuthFlow::select_workspace(page, "");
    REQUIRE(first.has_value());
    CHECK(first->workspace_id == "ws-a");
    CHECK(first->organization_id == "org-1");
    CHECK(first->name == "Personal");

    const auto chosen = MistralOAuthFlow::select_workspace(page, "ws-b");
    REQUIRE(chosen.has_value());
    CHECK(chosen->organization_id == "org-2");

    CHECK_FALSE(MistralOAuthFlow::select_workspace(page, "ws-z").has_value());
    CHECK_FALSE(MistralOAuthFlow::select_workspace(page, "ws-x").has_value());
    CHECK(MistralOAuthFlow::parse_workspaces(R"({"workspaces":[]})").empty());
    CHECK(MistralOAuthFlow::parse_workspaces("not json").empty());
}

TEST_CASE("A refreshed Mistral session keeps its tenant", "[mistral][oauth][tenant]") {
    core::auth::OAuthToken stored;
    stored.access_token = "expired-id-token";
    stored.refresh_token = "refresh-1";
    stored.expires_at = 1; // long expired
    stored.organization_id = "org-1";
    stored.workspace_id = "ws-1";

    auto manager = std::make_shared<core::auth::OAuthTokenManager>(
        "mistral", std::make_shared<RefreshingFlow>(),
        std::make_shared<MemoryTokenStore>(stored), /*allow_interactive_login=*/false);
    core::auth::OAuthCredentialSource source(manager);
    const auto auth = source.get_auth();
    CHECK_THAT(auth.headers.at("Authorization"), ContainsSubstring("Bearer ey"));
    CHECK(auth.properties.at("organization_id") == "org-1");
    CHECK(auth.properties.at("workspace_id") == "ws-1");
    CHECK(source.billing_kind() == core::auth::BillingKind::Subscription);
}
