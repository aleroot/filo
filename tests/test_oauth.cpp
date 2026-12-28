#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include "core/auth/OAuthToken.hpp"
#include "core/auth/ITokenStore.hpp"
#include "core/auth/IOAuthFlow.hpp"
#include "core/auth/ApiKeyCredentialSource.hpp"
#include "core/auth/AntigravityAppImport.hpp"
#include "core/auth/AppCredentialImport.hpp"
#include "core/auth/AuthLogin.hpp"
#include "core/auth/ChatGptAppImport.hpp"
#include "core/auth/DeviceIdentity.hpp"
#include "core/auth/AntigravityClientCredentials.hpp"
#include "core/auth/FileTokenStore.hpp"
#include "core/auth/GoogleAntigravityOAuthFlow.hpp"
#include "core/auth/GoogleCodeAssist.hpp"
#include "core/auth/GoogleOAuthCredentialSource.hpp"
#include "core/auth/GoogleOAuthFlow.hpp"

#include "core/auth/OpenAIOAuthFlow.hpp"
#include "core/auth/OAuthErrors.hpp"
#include "core/auth/OAuthTokenManager.hpp"
#include "core/auth/OAuthCredentialSource.hpp"
#include "core/auth/ClaudeOAuthFlow.hpp"
#include "core/auth/AuthenticationManager.hpp"
#include "core/auth/ApiKeyPromptStrategy.hpp"
#include "core/auth/MimoAuthenticationStrategy.hpp"
#include "core/auth/SecretInput.hpp"
#include "core/auth/StoredAppCredentialReader.hpp"
#include "core/auth/SystemKeyring.hpp"
#include "core/config/ConfigManager.hpp"
#include "core/utils/Base64.hpp"
#include "TestEnvironment.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sys/stat.h>
#include <unistd.h>
#include <fstream>
#include <optional>
#include <sstream>
#include <span>
#include <vector>

using namespace core::auth;

// ── Helpers ──────────────────────────────────────────────────────────────────

using test_support::ScopedEnvVar;

struct ScopedCinRedirect {
    explicit ScopedCinRedirect(std::istream& replacement)
        : old(std::cin.rdbuf(replacement.rdbuf())) {}

    ~ScopedCinRedirect() {
        std::cin.rdbuf(old);
    }

    std::streambuf* old;
};

static int64_t now_unix() {
    return std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}

static OAuthToken make_token(int64_t expires_offset_secs,
                              const std::string& refresh = "rt",
                              const std::string& access  = "at") {
    OAuthToken t;
    t.access_token  = access;
    t.refresh_token = refresh;
    t.token_type    = "Bearer";
    t.expires_at    = now_unix() + expires_offset_secs;
    return t;
}

// Temporary directory RAII for FileTokenStore tests
struct TempDir {
    std::string path;
    TempDir() {
        path = "/tmp/filo_oauth_test_" + std::to_string(getpid());
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

// ── Stub implementations for OAuthTokenManager tests ─────────────────────────

struct StubStore : ITokenStore {
    std::optional<OAuthToken> stored;
    int load_calls  = 0;
    int save_calls  = 0;
    int clear_calls = 0;

    std::optional<OAuthToken> load(std::string_view) override {
        ++load_calls;
        return stored;
    }
    void save(std::string_view, const OAuthToken& t) override {
        ++save_calls;
        stored = t;
    }
    void clear(std::string_view) override {
        ++clear_calls;
        stored = std::nullopt;
    }
};

struct StubFlow : IOAuthFlow {
    int         login_calls   = 0;
    int         refresh_calls = 0;
    OAuthToken  login_result;
    OAuthToken  refresh_result;
    std::optional<OAuthToken> environment;
    std::string last_refresh_token;

    OAuthToken login() override {
        ++login_calls;
        return login_result;
    }
    OAuthToken refresh(std::string_view token) override {
        ++refresh_calls;
        last_refresh_token = token;
        return refresh_result;
    }
    std::optional<OAuthToken> environment_token() const override {
        return environment;
    }
};

struct RejectedRefreshFlow : StubFlow {
    OAuthToken refresh(std::string_view) override {
        ++refresh_calls;
        throw OAuthRefreshRejected("Refresh token expired");
    }
};

// ── OAuthToken ────────────────────────────────────────────────────────────────

TEST_CASE("OAuthToken::is_valid() — future expiry", "[OAuthToken]") {
    auto t = make_token(3600);
    REQUIRE(t.is_valid());
}

TEST_CASE("OAuthToken::is_valid() — past expiry", "[OAuthToken]") {
    auto t = make_token(-60); // expired a minute ago
    REQUIRE_FALSE(t.is_valid());
}

TEST_CASE("OAuthToken::is_valid() — within 5-minute buffer", "[OAuthToken]") {
    auto t = make_token(120); // expires in 2 minutes — inside the 5-min buffer
    REQUIRE_FALSE(t.is_valid());
}

TEST_CASE("OAuthToken::is_valid() — empty access token", "[OAuthToken]") {
    OAuthToken t;
    t.expires_at = now_unix() + 3600;
    REQUIRE_FALSE(t.is_valid());
}

TEST_CASE("OAuthToken::has_refresh_token()", "[OAuthToken]") {
    OAuthToken t;
    REQUIRE_FALSE(t.has_refresh_token());
    t.refresh_token = "rt";
    REQUIRE(t.has_refresh_token());
}

TEST_CASE("OAuth refresh rejection classifier recognizes terminal grants",
          "[OAuthToken][reauthentication]") {
    CHECK(oauth_error_is_invalid_grant(
        R"({"error": "invalid_grant", "error_description": "Refresh token expired"})"));
    CHECK(oauth_error_is_invalid_grant(
        R"({"error":"expired_token","error_description":"token has been revoked"})"));
    CHECK_FALSE(oauth_error_is_invalid_grant(
        R"({"error":"temporarily_unavailable"})"));
}

// ── ApiKeyCredentialSource ────────────────────────────────────────────────────

TEST_CASE("ApiKeyCredentialSource::as_query_param — default param name", "[ApiKeyCredentialSource]") {
    auto src  = ApiKeyCredentialSource::as_query_param("my-key");
    auto auth = src->get_auth();
    REQUIRE(auth.query_params.count("key") == 1);
    REQUIRE(auth.query_params.at("key") == "my-key");
    REQUIRE(auth.headers.empty());
}

TEST_CASE("ApiKeyCredentialSource::as_query_param — custom param name", "[ApiKeyCredentialSource]") {
    auto src  = ApiKeyCredentialSource::as_query_param("k", "token");
    auto auth = src->get_auth();
    REQUIRE(auth.query_params.count("token") == 1);
    REQUIRE(auth.query_params.at("token") == "k");
}

TEST_CASE("ApiKeyCredentialSource::as_query_param omits empty values", "[ApiKeyCredentialSource]") {
    auto src  = ApiKeyCredentialSource::as_query_param("");
    auto auth = src->get_auth();
    REQUIRE(auth.query_params.empty());
}

TEST_CASE("ApiKeyCredentialSource::as_bearer", "[ApiKeyCredentialSource]") {
    auto src  = ApiKeyCredentialSource::as_bearer("secret");
    auto auth = src->get_auth();
    REQUIRE(auth.headers.count("Authorization") == 1);
    REQUIRE(auth.headers.at("Authorization") == "Bearer secret");
    REQUIRE(auth.query_params.empty());
}

TEST_CASE("ApiKeyCredentialSource::as_bearer omits empty Authorization header", "[ApiKeyCredentialSource]") {
    auto src  = ApiKeyCredentialSource::as_bearer("");
    auto auth = src->get_auth();
    REQUIRE(auth.headers.count("Authorization") == 0);
    REQUIRE(auth.query_params.empty());
}

TEST_CASE("ApiKeyCredentialSource::as_custom_header", "[ApiKeyCredentialSource]") {
    auto src  = ApiKeyCredentialSource::as_custom_header("v", "x-api-key");
    auto auth = src->get_auth();
    REQUIRE(auth.headers.count("x-api-key") == 1);
    REQUIRE(auth.headers.at("x-api-key") == "v");
    REQUIRE(auth.query_params.empty());
}

TEST_CASE("ApiKeyCredentialSource::as_custom_header omits empty header values", "[ApiKeyCredentialSource]") {
    auto src  = ApiKeyCredentialSource::as_custom_header("", "x-api-key");
    auto auth = src->get_auth();
    REQUIRE(auth.headers.count("x-api-key") == 0);
    REQUIRE(auth.query_params.empty());
}

TEST_CASE("ApiKeyCredentialSource::none does not emit auth headers", "[ApiKeyCredentialSource]") {
    auto src  = ApiKeyCredentialSource::none();
    auto auth = src->get_auth();
    REQUIRE(auth.headers.empty());
    REQUIRE(auth.query_params.empty());
}

// ── FileTokenStore ────────────────────────────────────────────────────────────

TEST_CASE("FileTokenStore — save and load round-trips all fields", "[FileTokenStore]") {
    TempDir tmp;
    FileTokenStore store(tmp.path);

    OAuthToken original = make_token(3600, "refresh123", "access456");
    original.token_type = "Bearer";
    original.device_id = "device-123";
    original.account_id = "acct_123";
    original.organization_id = "org_123";
    original.project_id = "project_123";
    original.issuer = "https://issuer.example";
    original.client_id = "public-client";
    original.user_id = "user_123";
    original.email = "user@example.com";
    original.principal_type = "team";
    original.principal_id = "principal_123";
    original.team_id = "team_123";
    store.save("google", original);

    std::ifstream persisted(tmp.path + "/oauth_google.json");
    const std::string persisted_json{
        std::istreambuf_iterator<char>{persisted},
        std::istreambuf_iterator<char>{}};
    CHECK(persisted_json.find("id_token") == std::string::npos);
    CHECK(persisted_json.find("plan_type") == std::string::npos);

    auto loaded = store.load("google");
    REQUIRE(loaded.has_value());
    REQUIRE(loaded->access_token  == "access456");
    REQUIRE(loaded->refresh_token == "refresh123");
    REQUIRE(loaded->token_type    == "Bearer");
    REQUIRE(loaded->expires_at    == original.expires_at);
    REQUIRE(loaded->device_id     == "device-123");
    REQUIRE(loaded->account_id == "acct_123");
    REQUIRE(loaded->organization_id == "org_123");
    REQUIRE(loaded->project_id == "project_123");
    REQUIRE(loaded->issuer == "https://issuer.example");
    REQUIRE(loaded->client_id == "public-client");
    REQUIRE(loaded->user_id == "user_123");
    REQUIRE(loaded->email == "user@example.com");
    REQUIRE(loaded->principal_type == "team");
    REQUIRE(loaded->principal_id == "principal_123");
    REQUIRE(loaded->team_id == "team_123");
}

TEST_CASE("FileTokenStore — load accepts legacy organization_uuid field", "[FileTokenStore]") {
    TempDir tmp;
    const std::string token_path = tmp.path + "/oauth_claude.json";

    std::ofstream out(token_path, std::ios::trunc);
    REQUIRE(out.good());
    out << R"({
  "access_token": "legacy-at",
  "refresh_token": "legacy-rt",
  "token_type": "Bearer",
  "expires_at": 9999999999,
  "organization_uuid": "org-legacy-uuid"
})";
    out.close();

    FileTokenStore store(tmp.path);
    auto loaded = store.load("claude");

    REQUIRE(loaded.has_value());
    REQUIRE(loaded->access_token == "legacy-at");
    REQUIRE(loaded->organization_id == "org-legacy-uuid");
}

TEST_CASE("FileTokenStore — save writes organization_id key", "[FileTokenStore]") {
    TempDir tmp;
    FileTokenStore store(tmp.path);

    OAuthToken token = make_token(3600, "refresh123", "access456");
    token.organization_id = "org-new-id";
    store.save("claude", token);

    std::ifstream in(tmp.path + "/oauth_claude.json");
    REQUIRE(in.good());
    const std::string raw((std::istreambuf_iterator<char>(in)),
                          std::istreambuf_iterator<char>());

    REQUIRE(raw.find("\"organization_id\"") != std::string::npos);
    REQUIRE(raw.find("\"organization_uuid\"") == std::string::npos);
}

TEST_CASE("FileTokenStore — load accepts legacy project aliases", "[FileTokenStore]") {
    TempDir tmp;
    const std::string token_path = tmp.path + "/oauth_google.json";

    std::ofstream out(token_path, std::ios::trunc);
    REQUIRE(out.good());
    out << R"({
  "access_token": "legacy-at",
  "refresh_token": "legacy-rt",
  "token_type": "Bearer",
  "expires_at": 9999999999,
  "project": "legacy-project"
})";
    out.close();

    FileTokenStore store(tmp.path);
    auto loaded = store.load("google");
    REQUIRE(loaded.has_value());
    REQUIRE(loaded->project_id == "legacy-project");
}

TEST_CASE("FileTokenStore — save/load round-trips OAuth scopes", "[FileTokenStore]") {
    TempDir tmp;
    FileTokenStore store(tmp.path);

    OAuthToken original = make_token(3600, "refresh123", "access456");
    original.scopes = {"user:profile", "user:inference", "user:file_upload"};
    store.save("claude", original);

    auto loaded = store.load("claude");
    REQUIRE(loaded.has_value());
    REQUIRE(loaded->scopes == original.scopes);
}

TEST_CASE("FileTokenStore — load returns nullopt for unknown provider", "[FileTokenStore]") {
    TempDir tmp;
    FileTokenStore store(tmp.path);
    REQUIRE_FALSE(store.load("nonexistent").has_value());
}

TEST_CASE("FileTokenStore — clear removes the token", "[FileTokenStore]") {
    TempDir tmp;
    FileTokenStore store(tmp.path);

    store.save("google", make_token(3600));
    REQUIRE(store.load("google").has_value());

    store.clear("google");
    REQUIRE_FALSE(store.load("google").has_value());
}

TEST_CASE("FileTokenStore — clear on missing file does not throw", "[FileTokenStore]") {
    TempDir tmp;
    FileTokenStore store(tmp.path);
    REQUIRE_NOTHROW(store.clear("never_saved"));
}

TEST_CASE("FileTokenStore — saved file has permissions 0600", "[FileTokenStore]") {
    TempDir tmp;
    FileTokenStore store(tmp.path);
    store.save("google", make_token(3600));

    std::string path = tmp.path + "/oauth_google.json";
    struct stat st{};
    REQUIRE(stat(path.c_str(), &st) == 0);
    REQUIRE((st.st_mode & 0777) == 0600);
}

TEST_CASE("FileTokenStore — load returns nullopt when file is corrupted", "[FileTokenStore]") {
    TempDir tmp;
    // Write garbage JSON
    std::ofstream f(tmp.path + "/oauth_google.json");
    f << "not valid json {{{{";
    f.close();

    FileTokenStore store(tmp.path);
    REQUIRE_FALSE(store.load("google").has_value());
}

TEST_CASE("FileTokenStore — save/load escapes JSON special characters in tokens", "[FileTokenStore]") {
    TempDir tmp;
    FileTokenStore store(tmp.path);

    OAuthToken original = make_token(3600);
    original.access_token = "a\"b\\c\nd";
    original.refresh_token = "r\"s\\t\nu";
    original.token_type = "Bearer\"x";

    store.save("google", original);
    auto loaded = store.load("google");

    REQUIRE(loaded.has_value());
    REQUIRE(loaded->access_token == original.access_token);
    REQUIRE(loaded->refresh_token == original.refresh_token);
    REQUIRE(loaded->token_type == original.token_type);
}

// ── GoogleOAuthFlow — static methods ─────────────────────────────────────────

TEST_CASE("GoogleOAuthFlow::build_auth_url — contains client_id", "[GoogleOAuthFlow]") {
    auto url = GoogleOAuthFlow::build_auth_url(
        "my-client-id", "http://localhost:54321/callback", {"scope1"}, "state123");
    REQUIRE(url.find("my-client-id") != std::string::npos);
}

TEST_CASE("GoogleOAuthFlow::build_auth_url — contains redirect_uri encoded", "[GoogleOAuthFlow]") {
    auto url = GoogleOAuthFlow::build_auth_url(
        "cid", "http://127.0.0.1:54321/callback", {"s"}, "st");
    // The colon and slashes in the URI must be percent-encoded
    REQUIRE(url.find("redirect_uri=") != std::string::npos);
    REQUIRE(url.find("127.0.0.1") != std::string::npos);
}

TEST_CASE("GoogleOAuthFlow::build_auth_url — contains state", "[GoogleOAuthFlow]") {
    auto url = GoogleOAuthFlow::build_auth_url("c", "http://r", {}, "my-state");
    REQUIRE(url.find("my-state") != std::string::npos);
}

TEST_CASE("GoogleOAuthFlow::build_auth_url — contains access_type=offline", "[GoogleOAuthFlow]") {
    auto url = GoogleOAuthFlow::build_auth_url("c", "http://r", {}, "s");
    REQUIRE(url.find("access_type=offline") != std::string::npos);
}

TEST_CASE("GoogleOAuthFlow::build_auth_url — includes PKCE challenge when provided",
          "[GoogleOAuthFlow]") {
    auto url = GoogleOAuthFlow::build_auth_url(
        "c",
        "https://codeassist.google.com/authcode",
        {"scope"},
        "state",
        "challenge123");
    REQUIRE(url.find("code_challenge=challenge123") != std::string::npos);
    REQUIRE(url.find("code_challenge_method=S256") != std::string::npos);
}

TEST_CASE("GoogleOAuthFlow::build_auth_url — scopes are joined and encoded", "[GoogleOAuthFlow]") {
    auto url = GoogleOAuthFlow::build_auth_url(
        "c", "http://r",
        {"https://www.googleapis.com/auth/cloud-platform",
         "https://www.googleapis.com/auth/userinfo.email"},
        "s");
    REQUIRE(url.find("scope=") != std::string::npos);
    REQUIRE(url.find("cloud-platform") != std::string::npos);
    REQUIRE(url.find("userinfo.email") != std::string::npos);
}

TEST_CASE("GoogleOAuthFlow::build_loopback_redirect_uri — preserves explicit host", "[GoogleOAuthFlow]") {
    const std::string redirect_uri =
        GoogleOAuthFlow::build_loopback_redirect_uri("localhost", 54321);
    REQUIRE(redirect_uri == "http://localhost:54321/oauth2callback");
}

TEST_CASE("GoogleOAuthFlow::build_loopback_redirect_uri — normalizes wildcard host", "[GoogleOAuthFlow]") {
    const std::string redirect_uri =
        GoogleOAuthFlow::build_loopback_redirect_uri("0.0.0.0", 54321);
    REQUIRE(redirect_uri == "http://127.0.0.1:54321/oauth2callback");
}

TEST_CASE("GoogleOAuthFlow::build_loopback_redirect_uri — supports redirect host override", "[GoogleOAuthFlow]") {
    const std::string redirect_uri =
        GoogleOAuthFlow::build_loopback_redirect_uri("0.0.0.0", 54321, "/oauth2callback", "localhost");
    REQUIRE(redirect_uri == "http://localhost:54321/oauth2callback");
}

TEST_CASE("GoogleOAuthFlow::parse_token_response — extracts access_token", "[GoogleOAuthFlow]") {
    std::string json = R"({
        "access_token": "ya29.abc",
        "refresh_token": "1//rt",
        "token_type": "Bearer",
        "expires_in": 3600
    })";
    int64_t req_time = now_unix();
    auto token = GoogleOAuthFlow::parse_token_response(json, req_time);
    REQUIRE(token.access_token  == "ya29.abc");
    REQUIRE(token.refresh_token == "1//rt");
    REQUIRE(token.token_type    == "Bearer");
}

TEST_CASE("GoogleOAuthFlow::parse_token_response — sets expires_at from expires_in", "[GoogleOAuthFlow]") {
    std::string json = R"({"access_token":"at","expires_in":3600})";
    int64_t req_time = now_unix();
    auto token = GoogleOAuthFlow::parse_token_response(json, req_time);
    REQUIRE(token.expires_at == req_time + 3600);
}

TEST_CASE("GoogleOAuthFlow::parse_token_response — throws when access_token absent", "[GoogleOAuthFlow]") {
    std::string json = R"({"error": "invalid_grant"})";
    REQUIRE_THROWS_AS(
        GoogleOAuthFlow::parse_token_response(json, now_unix()),
        std::runtime_error);
}

TEST_CASE("GoogleOAuthFlow::parse_manual_auth_input — plain code", "[GoogleOAuthFlow]") {
    const auto parsed = GoogleOAuthFlow::parse_manual_auth_input("  abc123  ");
    REQUIRE(parsed.code == "abc123");
    REQUIRE_FALSE(parsed.state.has_value());
}

TEST_CASE("GoogleOAuthFlow::parse_manual_auth_input — callback URL extracts code and state", "[GoogleOAuthFlow]") {
    const auto parsed = GoogleOAuthFlow::parse_manual_auth_input(
        "http://127.0.0.1:54321/oauth2callback?code=4%2F0AQSTgQ&state=my-state");
    REQUIRE(parsed.code == "4/0AQSTgQ");
    REQUIRE(parsed.state.has_value());
    REQUIRE(*parsed.state == "my-state");
}

TEST_CASE("GoogleOAuthFlow::parse_manual_auth_input — callback URL requires code", "[GoogleOAuthFlow]") {
    REQUIRE_THROWS_AS(
        GoogleOAuthFlow::parse_manual_auth_input(
            "http://127.0.0.1:54321/oauth2callback?state=only-state"),
        std::runtime_error);
}

// ── OAuthTokenManager ─────────────────────────────────────────────────────────

TEST_CASE("OAuthTokenManager — rechecks stored valid token without hitting flow", "[OAuthTokenManager]") {
    auto flow  = std::make_shared<StubFlow>();
    auto store = std::make_shared<StubStore>();
    store->stored = make_token(3600);

    OAuthTokenManager mgr("google", flow, store);
    auto tok = mgr.get_valid_token();

    REQUIRE(tok.access_token == "at");
    REQUIRE(flow->login_calls   == 0);
    REQUIRE(flow->refresh_calls == 0);

    // Re-read the source of truth so external logout/refresh is observable.
    int load_before = store->load_calls;
    mgr.get_valid_token();
    REQUIRE(store->load_calls == load_before + 1);
}

TEST_CASE("OAuthTokenManager — calls refresh() when token expired + has refresh_token", "[OAuthTokenManager]") {
    auto flow  = std::make_shared<StubFlow>();
    auto store = std::make_shared<StubStore>();
    store->stored = make_token(-60, "old-rt", "old-at"); // expired

    flow->refresh_result = make_token(3600, "old-rt", "new-at");

    OAuthTokenManager mgr("google", flow, store);
    auto tok = mgr.get_valid_token();

    REQUIRE(tok.access_token     == "new-at");
    REQUIRE(flow->refresh_calls  == 1);
    REQUIRE(flow->login_calls    == 0);
    REQUIRE(store->save_calls    >= 1);
}

TEST_CASE("OAuthTokenManager — calls login() when store is empty", "[OAuthTokenManager]") {
    auto flow  = std::make_shared<StubFlow>();
    auto store = std::make_shared<StubStore>();
    // store->stored is nullopt by default

    flow->login_result = make_token(3600, "rt-new", "at-new");

    OAuthTokenManager mgr("google", flow, store);
    auto tok = mgr.get_valid_token();

    REQUIRE(tok.access_token  == "at-new");
    REQUIRE(flow->login_calls == 1);
    REQUIRE(store->save_calls >= 1);
}

TEST_CASE("OAuthTokenManager — calls login() when token expired and no refresh_token", "[OAuthTokenManager]") {
    auto flow  = std::make_shared<StubFlow>();
    auto store = std::make_shared<StubStore>();
    store->stored = make_token(-60, "" /* no refresh_token */, "old-at");

    flow->login_result = make_token(3600, "new-rt", "new-at");

    OAuthTokenManager mgr("google", flow, store);
    auto tok = mgr.get_valid_token();

    REQUIRE(tok.access_token  == "new-at");
    REQUIRE(flow->login_calls == 1);
    REQUIRE(flow->refresh_calls == 0);
}

TEST_CASE("OAuthTokenManager — login() force re-login", "[OAuthTokenManager]") {
    auto flow  = std::make_shared<StubFlow>();
    auto store = std::make_shared<StubStore>();
    store->stored = make_token(3600); // valid token already stored

    flow->login_result = make_token(7200, "new-rt", "new-at");

    OAuthTokenManager mgr("google", flow, store);
    mgr.login();

    REQUIRE(flow->login_calls == 1);
    REQUIRE(store->save_calls >= 1);

    auto tok = mgr.get_valid_token();
    REQUIRE(tok.access_token == "new-at"); // uses the newly-logged-in token
}

TEST_CASE("OAuthTokenManager — logout() clears store and forces next get to login", "[OAuthTokenManager]") {
    auto flow  = std::make_shared<StubFlow>();
    auto store = std::make_shared<StubStore>();
    store->stored = make_token(3600);

    flow->login_result = make_token(3600, "fresh-rt", "fresh-at");

    OAuthTokenManager mgr("google", flow, store);
    mgr.get_valid_token(); // loads the valid stored token

    mgr.logout();
    REQUIRE(store->clear_calls == 1);
    REQUIRE_FALSE(store->stored.has_value());

    // Next call must trigger login
    mgr.get_valid_token();
    REQUIRE(flow->login_calls == 1);
}

TEST_CASE("OAuthTokenManager — force_refresh() refreshes stored token", "[OAuthTokenManager]") {
    auto flow  = std::make_shared<StubFlow>();
    auto store = std::make_shared<StubStore>();
    store->stored = make_token(-3600, "refresh-me", "expired-at");
    flow->refresh_result = make_token(3600, "new-rt", "new-at");

    OAuthTokenManager mgr("claude", flow, store);
    mgr.force_refresh();

    REQUIRE(flow->refresh_calls == 1);
    REQUIRE(store->stored.has_value());
    REQUIRE(store->stored->access_token == "new-at");
}

TEST_CASE("OAuthTokenManager — refresh preserves account_id when omitted", "[OAuthTokenManager]") {
    auto flow  = std::make_shared<StubFlow>();
    auto store = std::make_shared<StubStore>();
    OAuthToken stored = make_token(-3600, "refresh-me", "expired-at");
    stored.account_id = "acct_789";
    store->stored = stored;

    flow->refresh_result = make_token(3600, "new-rt", "new-at");

    OAuthTokenManager mgr("openai-pkce", flow, store);
    auto token = mgr.get_valid_token();

    REQUIRE(token.account_id == "acct_789");
}

TEST_CASE("OAuthTokenManager — refresh preserves organization_id when omitted", "[OAuthTokenManager]") {
    auto flow  = std::make_shared<StubFlow>();
    auto store = std::make_shared<StubStore>();
    OAuthToken stored = make_token(-3600, "refresh-me", "expired-at");
    stored.organization_id = "org_abc";
    store->stored = stored;

    flow->refresh_result = make_token(3600, "new-rt", "new-at");

    OAuthTokenManager mgr("claude", flow, store);
    auto token = mgr.get_valid_token();

    REQUIRE(token.organization_id == "org_abc");
}

TEST_CASE("OAuthTokenManager — refresh preserves project_id when omitted", "[OAuthTokenManager]") {
    auto flow  = std::make_shared<StubFlow>();
    auto store = std::make_shared<StubStore>();
    OAuthToken stored = make_token(-3600, "refresh-me", "expired-at");
    stored.project_id = "project_abc";
    store->stored = stored;

    flow->refresh_result = make_token(3600, "new-rt", "new-at");

    OAuthTokenManager mgr("google", flow, store);
    auto token = mgr.get_valid_token();

    REQUIRE(token.project_id == "project_abc");
}

TEST_CASE("OAuthTokenManager — force_refresh() refreshes an ambient token in memory",
          "[OAuthTokenManager][ClaudeOAuthFlow]") {
    auto flow = std::make_shared<StubFlow>();
    auto store = std::make_shared<StubStore>();
    store->stored = make_token(3600, "stored-refresh", "stored-access");
    flow->environment = make_token(3600, "ambient-refresh", "ambient-access");
    flow->refresh_result = make_token(3600, "rotated-refresh", "refreshed-access");

    OAuthTokenManager mgr("claude", flow, store, false);
    mgr.force_refresh();

    REQUIRE(flow->refresh_calls == 1);
    CHECK(flow->last_refresh_token == "ambient-refresh");
    CHECK(store->save_calls == 0);
    REQUIRE(store->stored.has_value());
    CHECK(store->stored->access_token == "stored-access");
    CHECK(mgr.get_valid_token().access_token == "refreshed-access");
}

TEST_CASE("OAuthTokenManager — force_refresh() throws without refresh token", "[OAuthTokenManager]") {
    auto flow  = std::make_shared<StubFlow>();
    auto store = std::make_shared<StubStore>();
    store->stored = make_token(-3600, "", "expired-at");

    OAuthTokenManager mgr("claude", flow, store);
    REQUIRE_THROWS_AS(mgr.force_refresh(), std::runtime_error);
    REQUIRE(flow->refresh_calls == 0);
}

TEST_CASE("OAuthTokenManager — rejected refresh requests provider reauthentication",
          "[OAuthTokenManager][reauthentication]") {
    auto flow = std::make_shared<RejectedRefreshFlow>();
    auto store = std::make_shared<StubStore>();
    store->stored = make_token(-3600, "expired-refresh", "expired-access");

    OAuthTokenManager manager("claude", flow, store, false);

    try {
        (void)manager.get_valid_token();
        FAIL("Expected a reauthentication request");
    } catch (const ReauthenticationRequired& error) {
        CHECK(error.provider_id() == "claude");
        CHECK_THAT(error.what(),
                   Catch::Matchers::ContainsSubstring("Refresh token expired"));
    }
    CHECK(flow->refresh_calls == 1);
    CHECK(store->save_calls == 0);
}

TEST_CASE("OAuthTokenManager — noninteractive runtime never launches login",
          "[OAuthTokenManager][reauthentication]") {
    auto flow = std::make_shared<StubFlow>();
    auto store = std::make_shared<StubStore>();
    OAuthTokenManager manager("openai-pkce", flow, store, false);

    REQUIRE_THROWS_AS(manager.get_valid_token(), ReauthenticationRequired);
    CHECK(flow->login_calls == 0);
}

// ── OAuthCredentialSource ─────────────────────────────────────────────────────

TEST_CASE("OAuthCredentialSource — returns Bearer header from manager's token", "[OAuthCredentialSource]") {
    auto flow  = std::make_shared<StubFlow>();
    auto store = std::make_shared<StubStore>();
    store->stored = make_token(3600, "rt", "my-access-token");

    auto manager = std::make_shared<OAuthTokenManager>("google", flow, store);
    OAuthCredentialSource src(manager);

    auto auth = src.get_auth();
    REQUIRE(auth.headers.count("Authorization") == 1);
    REQUIRE(auth.headers.at("Authorization") == "Bearer my-access-token");
    REQUIRE(auth.query_params.empty());
}

TEST_CASE("OAuthCredentialSource — exposes account_id property when present", "[OAuthCredentialSource]") {
    auto flow  = std::make_shared<StubFlow>();
    auto store = std::make_shared<StubStore>();
    OAuthToken token = make_token(3600, "rt", "my-openai-access-token");
    token.account_id = "acct_456";
    store->stored = token;

    auto manager = std::make_shared<OAuthTokenManager>("openai-pkce", flow, store);
    OAuthCredentialSource src(manager);

    const auto auth = src.get_auth();
    REQUIRE(auth.headers.count("chatgpt-account-id") == 0);
    REQUIRE(auth.properties.count("account_id") == 1);
    REQUIRE(auth.properties.at("account_id") == "acct_456");
}

TEST_CASE("OAuthCredentialSource — stored_auth() names an expired login without refreshing it", "[OAuthCredentialSource]") {
    auto flow  = std::make_shared<StubFlow>();
    auto store = std::make_shared<StubStore>();
    OAuthCredentialSource src(std::make_shared<OAuthTokenManager>("claude", flow, store));
    REQUIRE_FALSE(src.stored_auth().has_value());

    store->stored = make_token(-60, "old-rt", "old-at");
    store->stored->account_id = "account-1";
    const auto auth = src.stored_auth();

    REQUIRE(auth.has_value());
    REQUIRE(auth->properties.at("account_id") == "account-1");
    REQUIRE(flow->refresh_calls == 0);
    REQUIRE(flow->login_calls == 0);
}

TEST_CASE("OAuthCredentialSource — session key uses Cookie auth and org UUID header", "[OAuthCredentialSource]") {
    auto flow  = std::make_shared<StubFlow>();
    auto store = std::make_shared<StubStore>();
    store->stored = make_token(3600, "rt", "sk-ant-sid01-session-token");
    ScopedEnvVar org_uuid("CLAUDE_CODE_ORGANIZATION_UUID", "org-test-uuid");

    auto manager = std::make_shared<OAuthTokenManager>("claude", flow, store);
    OAuthCredentialSource src(manager);

    auto auth = src.get_auth();
    REQUIRE(auth.headers.count("Cookie") == 1);
    REQUIRE(auth.headers.at("Cookie") == "sessionKey=sk-ant-sid01-session-token");
    REQUIRE(auth.headers.count("X-Organization-Uuid") == 1);
    REQUIRE(auth.headers.at("X-Organization-Uuid") == "org-test-uuid");
    REQUIRE(auth.headers.count("Authorization") == 0);
    REQUIRE(auth.properties.at("oauth") == "1");
    REQUIRE(auth.properties.at("auth_mode") == "session_cookie");
}

TEST_CASE("OAuthCredentialSource — bearer token names its organization without a header",
          "[OAuthCredentialSource]") {
    ScopedEnvVar clear_env_org("CLAUDE_CODE_ORGANIZATION_UUID", "");
    auto flow  = std::make_shared<StubFlow>();
    auto store = std::make_shared<StubStore>();
    OAuthToken token = make_token(3600, "rt", "sk-ant-oat01-bearer");
    token.organization_id = "org-from-token";
    store->stored = token;

    auto manager = std::make_shared<OAuthTokenManager>("claude", flow, store);
    OAuthCredentialSource src(manager);

    auto auth = src.get_auth();
    REQUIRE(auth.headers.count("Authorization") == 1);
    REQUIRE(auth.headers.count("X-Organization-Uuid") == 0);
    REQUIRE(auth.properties.at("organization_id") == "org-from-token");
    REQUIRE(auth.properties.at("auth_mode") == "bearer");
}

TEST_CASE("OAuthCredentialSource — session key uses token organization UUID fallback", "[OAuthCredentialSource]") {
    ScopedEnvVar clear_env_org("CLAUDE_CODE_ORGANIZATION_UUID", "");
    auto flow  = std::make_shared<StubFlow>();
    auto store = std::make_shared<StubStore>();
    OAuthToken token = make_token(3600, "rt", "sk-ant-sid01-session-token");
    token.organization_id = "org-from-token";
    store->stored = token;

    auto manager = std::make_shared<OAuthTokenManager>("claude", flow, store);
    OAuthCredentialSource src(manager);

    auto auth = src.get_auth();
    REQUIRE(auth.headers.count("Cookie") == 1);
    REQUIRE(auth.headers.at("Cookie") == "sessionKey=sk-ant-sid01-session-token");
    REQUIRE(auth.headers.count("X-Organization-Uuid") == 1);
    REQUIRE(auth.headers.at("X-Organization-Uuid") == "org-from-token");
    REQUIRE(auth.properties.at("organization_id") == "org-from-token");
    REQUIRE(auth.properties.at("organization_uuid") == "org-from-token");
}

TEST_CASE("OAuthCredentialSource — environment organization UUID overrides token value", "[OAuthCredentialSource]") {
    ScopedEnvVar org_uuid("CLAUDE_CODE_ORGANIZATION_UUID", "org-from-env");
    auto flow  = std::make_shared<StubFlow>();
    auto store = std::make_shared<StubStore>();
    OAuthToken token = make_token(3600, "rt", "sk-ant-sid01-session-token");
    token.organization_id = "org-from-token";
    store->stored = token;

    auto manager = std::make_shared<OAuthTokenManager>("claude", flow, store);
    OAuthCredentialSource src(manager);

    auto auth = src.get_auth();
    REQUIRE(auth.headers.at("X-Organization-Uuid") == "org-from-env");
    REQUIRE(auth.properties.at("organization_id") == "org-from-env");
    REQUIRE(auth.properties.at("organization_uuid") == "org-from-env");
}

TEST_CASE("OAuthCredentialSource — refresh_on_auth_failure() returns true when refresh succeeds", "[OAuthCredentialSource]") {
    auto flow  = std::make_shared<StubFlow>();
    auto store = std::make_shared<StubStore>();
    store->stored = make_token(-3600, "refresh-me", "expired-at");
    flow->refresh_result = make_token(3600, "new-rt", "new-at");

    auto manager = std::make_shared<OAuthTokenManager>("claude", flow, store);
    OAuthCredentialSource src(manager);

    REQUIRE(src.refresh_on_auth_failure());
    REQUIRE(flow->refresh_calls == 1);
}

TEST_CASE("OAuthCredentialSource — missing refresh token requests reauthentication",
          "[OAuthCredentialSource][reauthentication]") {
    auto flow  = std::make_shared<StubFlow>();
    auto store = std::make_shared<StubStore>();
    store->stored = make_token(-3600, "", "expired-at");

    auto manager = std::make_shared<OAuthTokenManager>("claude", flow, store);
    OAuthCredentialSource src(manager);

    REQUIRE_THROWS_AS(src.refresh_on_auth_failure(), ReauthenticationRequired);
    REQUIRE(flow->refresh_calls == 0);
}

TEST_CASE("GoogleOAuthCredentialSource — exposes Code Assist project_id", "[GoogleOAuthCredentialSource]") {
    auto flow  = std::make_shared<StubFlow>();
    auto store = std::make_shared<StubStore>();
    OAuthToken token = make_token(3600, "rt", "my-google-access-token");
    token.project_id = "project-123";
    store->stored = token;

    auto manager = std::make_shared<OAuthTokenManager>("google", flow, store);
    GoogleOAuthCredentialSource src(manager);

    const auto auth = src.get_auth();
    REQUIRE(auth.headers.count("Authorization") == 1);
    REQUIRE(auth.headers.at("Authorization") == "Bearer my-google-access-token");
    REQUIRE(auth.properties.at("project_id") == "project-123");
}

TEST_CASE("GoogleOAuthCredentialSource — GOOGLE_CLOUD_PROJECT overrides stored project", "[GoogleOAuthCredentialSource]") {
    ScopedEnvVar project_override("GOOGLE_CLOUD_PROJECT", "env-project");
    auto flow  = std::make_shared<StubFlow>();
    auto store = std::make_shared<StubStore>();
    OAuthToken token = make_token(3600, "rt", "my-google-access-token");
    token.project_id = "stored-project";
    store->stored = token;

    auto manager = std::make_shared<OAuthTokenManager>("google", flow, store);
    GoogleOAuthCredentialSource src(manager);

    const auto auth = src.get_auth();
    REQUIRE(auth.properties.at("project_id") == "env-project");
}

TEST_CASE("Google Code Assist — parse loadCodeAssist response", "[GoogleCodeAssist]") {
    const auto parsed = google_code_assist::parse_load_code_assist_response(R"({
  "cloudaicompanionProject": "project-123",
  "allowedTiers": [
    { "id": "free-tier", "isDefault": true, "userDefinedCloudaicompanionProject": false }
  ]
})");

    REQUIRE(parsed.project_id == "project-123");
    REQUIRE(parsed.allowed_tiers.size() == 1);
    REQUIRE(parsed.allowed_tiers.front().id == "free-tier");
    REQUIRE(parsed.allowed_tiers.front().is_default);
}

TEST_CASE("Google Code Assist — current tier wins over default tier", "[GoogleCodeAssist]") {
    google_code_assist::LoadCodeAssistResponseData response;
    response.current_tier = google_code_assist::TierInfo{
        .id = "standard-tier",
        .user_defined_project = true,
        .is_default = false,
    };
    response.allowed_tiers.push_back(google_code_assist::TierInfo{
        .id = "free-tier",
        .user_defined_project = false,
        .is_default = true,
    });

    const auto tier = google_code_assist::select_onboard_tier(response);
    REQUIRE(tier.id == "standard-tier");
    REQUIRE(tier.user_defined_project);
}

TEST_CASE("Google Code Assist — Antigravity metadata mirrors the hub client",
          "[GoogleCodeAssist][antigravity]") {
    using google_code_assist::client_metadata_json;
    using google_code_assist::load_code_assist_payload;
    using google_code_assist::onboard_user_payload;

    // The native Antigravity control plane sends only `ideType` in metadata.
    CHECK(client_metadata_json("proj", "ANTIGRAVITY")
          == R"({"ideType":"ANTIGRAVITY"})");

    const std::string load = load_code_assist_payload("proj", "ANTIGRAVITY");
    // The hub loads with metadata only, even when it knows the project.
    CHECK(load == R"({"metadata":{"ideType":"ANTIGRAVITY"}})");

    // The hub onboards with tier + metadata only — no cloudaicompanionProject.
    const std::string onboard = onboard_user_payload("free-tier", "proj", "ANTIGRAVITY");
    CHECK_THAT(onboard, Catch::Matchers::ContainsSubstring(R"("tierId":"free-tier")"));
    CHECK_THAT(onboard, !Catch::Matchers::ContainsSubstring("cloudaicompanionProject"));

    // The gemini-cli shape is unchanged for other ide types.
    CHECK(client_metadata_json("proj", "IDE_UNSPECIFIED")
          == R"({"ideType":"IDE_UNSPECIFIED","platform":"PLATFORM_UNSPECIFIED","pluginType":"GEMINI","duetProject":"proj"})");
    CHECK_THAT(onboard_user_payload("legacy-tier", "proj", "IDE_UNSPECIFIED"),
               Catch::Matchers::ContainsSubstring(R"("cloudaicompanionProject":"proj")"));
}

TEST_CASE("Google Code Assist — parse onboardUser operation responses",
          "[GoogleCodeAssist][antigravity]") {
    using google_code_assist::parse_onboard_user_response;

    // Pending operation carries a pollable long-running-operation name.
    const auto pending = parse_onboard_user_response(
        R"({"name":"operations/abc-123","done":false})");
    CHECK_FALSE(pending.done);
    CHECK(pending.name == "operations/abc-123");
    CHECK(pending.project_id.empty());

    // Antigravity returns the project id as a plain string.
    const auto done_string = parse_onboard_user_response(
        R"({"name":"operations/abc-123","done":true,"response":{"cloudaicompanionProject":"project-9"}})");
    CHECK(done_string.done);
    CHECK(done_string.project_id == "project-9");

    // Older responses wrap it in an object with `id`.
    const auto done_object = parse_onboard_user_response(
        R"({"done":true,"response":{"cloudaicompanionProject":{"id":"project-7"}}})");
    CHECK(done_object.done);
    CHECK(done_object.project_id == "project-7");
    CHECK(done_object.name.empty());
}

// ── ClaudeOAuthFlow / AuthenticationManager ──────────────────────────────────

TEST_CASE("ClaudeOAuthFlow::login uses ANTHROPIC_AUTH_TOKEN", "[ClaudeOAuthFlow]") {
    ScopedEnvVar token("ANTHROPIC_AUTH_TOKEN", "test-claude-token");
    ClaudeOAuthFlow flow;
    const auto oauth = flow.login();

    REQUIRE(oauth.access_token == "test-claude-token");
    REQUIRE(oauth.token_type == "Bearer");
    REQUIRE(oauth.is_valid());
}

TEST_CASE("ClaudeOAuthFlow::login uses CLAUDE_CODE_OAUTH_TOKEN with optional scopes/refresh token", "[ClaudeOAuthFlow]") {
    ScopedEnvVar oauth_token("CLAUDE_CODE_OAUTH_TOKEN", "oauth-access-token");
    ScopedEnvVar oauth_scopes("CLAUDE_CODE_OAUTH_SCOPES", "user:profile user:inference");
    ScopedEnvVar oauth_refresh("CLAUDE_CODE_OAUTH_REFRESH_TOKEN", "oauth-refresh-token");
    ClaudeOAuthFlow flow;
    const auto oauth = flow.login();

    REQUIRE(oauth.access_token == "oauth-access-token");
    REQUIRE(oauth.refresh_token == "oauth-refresh-token");
    REQUIRE(oauth.scopes == std::vector<std::string>{"user:profile", "user:inference"});
}

TEST_CASE("ClaudeOAuthFlow::login captures organization UUID from environment tokens", "[ClaudeOAuthFlow]") {
    ScopedEnvVar oauth_token("CLAUDE_CODE_OAUTH_TOKEN", "oauth-access-token");
    ScopedEnvVar oauth_org("CLAUDE_CODE_ORGANIZATION_UUID", "org-company-uuid");
    ClaudeOAuthFlow flow;
    const auto oauth = flow.login();

    REQUIRE(oauth.access_token == "oauth-access-token");
    REQUIRE(oauth.organization_id == "org-company-uuid");
}

TEST_CASE("ClaudeOAuthFlow::login throws when token is missing", "[ClaudeOAuthFlow]") {
    ScopedEnvVar token("ANTHROPIC_AUTH_TOKEN", "");
    ClaudeOAuthFlow flow;
    REQUIRE_THROWS_AS(flow.login(), std::runtime_error);
}

TEST_CASE("AuthenticationManager login(claude) stores token and returns hints", "[AuthenticationManager]") {
    TempDir tmp;
    ScopedEnvVar token("ANTHROPIC_AUTH_TOKEN", "test-claude-token");

    auto manager = AuthenticationManager::create_with_defaults(tmp.path);
    auto result = manager.login("claude");

    REQUIRE(result.provider == "Claude");
    REQUIRE_FALSE(result.hints.empty());

    FileTokenStore store(tmp.path);
    auto saved = store.load("claude");
    REQUIRE(saved.has_value());
    REQUIRE(saved->access_token == "test-claude-token");
}

TEST_CASE("AuthenticationManager resolves oauth_claude credential source", "[AuthenticationManager]") {
    TempDir tmp;
    ScopedEnvVar token("ANTHROPIC_AUTH_TOKEN", "test-claude-token");

    auto manager = AuthenticationManager::create_with_defaults(tmp.path);
    manager.login("claude");

    core::config::ProviderConfig provider;
    provider.auth_type = "oauth_claude";
    auto cred = manager.create_credential_source("claude", provider);

    REQUIRE(cred != nullptr);
    auto auth = cred->get_auth();
    REQUIRE(auth.headers.count("Authorization") == 1);
    REQUIRE(auth.headers.at("Authorization") == "Bearer test-claude-token");
}

TEST_CASE("Claude environment token serves a run with no stored login",
          "[AuthenticationManager][ClaudeOAuthFlow]") {
    // The non-interactive path must answer from CLAUDE_CODE_OAUTH_TOKEN before
    // deciding the saved session is unusable, and must not write it to disk.
    TempDir tmp;
    ScopedEnvVar token("CLAUDE_CODE_OAUTH_TOKEN", "oauth-access-token");

    auto manager = AuthenticationManager::create_with_defaults(tmp.path);
    core::config::ProviderConfig provider;
    provider.auth_type = "oauth_claude";
    auto cred = manager.create_credential_source("claude", provider);

    REQUIRE(cred != nullptr);
    REQUIRE(cred->availability() == CredentialAvailability::Ready);
    auto auth = cred->get_auth();
    REQUIRE(auth.headers.at("Authorization") == "Bearer oauth-access-token");
    REQUIRE(auth.properties.at("device_id").size() == 64);

    auto second_manager = AuthenticationManager::create_with_defaults(tmp.path);
    auto second = second_manager.create_credential_source("claude", provider);
    REQUIRE(second != nullptr);
    CHECK(second->get_auth().properties.at("device_id") == auth.properties.at("device_id"));

    FileTokenStore store(tmp.path);
    REQUIRE_FALSE(store.load("claude").has_value());
}

TEST_CASE("AuthenticationManager login reports unknown providers", "[AuthenticationManager]") {
    TempDir tmp;
    auto manager = AuthenticationManager::create_with_defaults(tmp.path);
    REQUIRE_THROWS_AS(manager.login("unknown-provider"), std::runtime_error);
}

// ── GoogleOAuthStrategy (Google/Gemini OAuth — now Antigravity-backed) ──────
//
// Google deprecated the gemini-cli OAuth flow this used to use for
// individual / Google AI Pro / Ultra accounts, so "google" / "oauth_google"
// now sign in via the unofficial Antigravity IDE OAuth client instead. There
// is a single Gemini OAuth login provider ("google", aliased by "gemini").

TEST_CASE("AuthenticationManager exposes google as a login provider",
          "[AuthenticationManager][google]") {
    auto manager = AuthenticationManager::create_with_defaults("/tmp");
    const auto providers = manager.available_login_providers();
    REQUIRE(std::find(providers.begin(), providers.end(), "google")
            != providers.end());
    // No separate "google-antigravity" provider — "google" itself signs in
    // with the Antigravity client, and "gemini" login via --login/--auth
    // resolves to the same strategy.
    REQUIRE(std::find(providers.begin(), providers.end(), "google-antigravity")
            == providers.end());
}

TEST_CASE("AuthenticationManager resolves oauth_google credential source for gemini",
          "[AuthenticationManager][google]") {
    core::config::ProviderConfig cfg;
    cfg.auth_type = "oauth_google";

    auto manager = AuthenticationManager::create_with_defaults("/tmp");
    auto cred = manager.create_credential_source("gemini", cfg);
    REQUIRE(cred != nullptr);
}

TEST_CASE("AuthenticationManager rejects oauth_google for non-gemini providers",
          "[AuthenticationManager][google]") {
    core::config::ProviderConfig cfg;
    cfg.auth_type = "oauth_google";

    auto manager = AuthenticationManager::create_with_defaults("/tmp");
    auto cred = manager.create_credential_source("claude", cfg);
    REQUIRE(cred == nullptr);
}

TEST_CASE("AuthenticationManager treats gemini as an alias for the google login provider",
          "[AuthenticationManager][google]") {
    TempDir tmp;
    auto manager = AuthenticationManager::create_with_defaults(tmp.path);
    // "gemini" resolves to the registered "google" strategy via its
    // login_aliases() (see matches_login_provider inside
    // AuthenticationManager.cpp). logout()
    // with no stored token is a safe way to exercise dispatch without
    // performing a live OAuth login: it should resolve to the "google"
    // strategy's display name rather than throwing "unknown authentication
    // provider".
    REQUIRE(manager.logout("gemini", /*revoke_remote=*/false)
            == manager.logout("google", /*revoke_remote=*/false));
    // "antigravity" is the second alias, naming the backend it signs in to.
    REQUIRE(manager.logout("antigravity", /*revoke_remote=*/false)
            == manager.logout("google", /*revoke_remote=*/false));
}

TEST_CASE("GoogleAntigravityOAuthFlow uses distinct client credentials from gemini-cli",
          "[GoogleAntigravityOAuthFlow][google]") {
    // The Antigravity flow must never reuse gemini-cli's client identity —
    // that would defeat the purpose of keeping the two auth types isolated.
    // We can't easily reach the private client_id constant, but we can
    // verify the flow constructs without throwing and is independently
    // instantiable/revocable without a live network call for empty tokens.
    GoogleAntigravityOAuthFlow flow;
    core::auth::OAuthToken empty_token;
    REQUIRE_NOTHROW(flow.revoke(empty_token)); // no-op: nothing to revoke
}

TEST_CASE("AuthenticationManager login(zai) stores only the General API key",
          "[AuthenticationManager][zai]") {
    TempDir tmp;
    {
        std::ofstream existing(std::filesystem::path(tmp.path) / "auth_defaults.json");
        existing << R"({
            "default_provider": "claude",
            "default_model_selection": "manual",
            "providers": {
                "claude": {
                    "model": "claude-sonnet-4-6",
                    "auth_type": "oauth_claude"
                }
            }
        })";
    }

    auto manager = AuthenticationManager::create_with_defaults(tmp.path);

    std::istringstream input("test-zai-key\n");
    ScopedCinRedirect redirect(input);

    auto result = manager.login("zai");

    REQUIRE(result.provider == "Z.AI");
    REQUIRE(result.login_provider == "zai");
    REQUIRE_FALSE(result.hints.empty());

    std::ifstream file(std::filesystem::path(tmp.path) / "auth_defaults.json");
    std::ostringstream buffer;
    buffer << file.rdbuf();
    const std::string overlay = buffer.str();

    REQUIRE(overlay.find(R"("default_provider":"zai")") != std::string::npos);
    REQUIRE(overlay.find(R"("claude":{"model":"claude-sonnet-4-6","auth_type":"oauth_claude"})")
            != std::string::npos);
    REQUIRE(overlay.find(R"("zai":{"model":"glm-5.1","api_key":"test-zai-key"})")
            != std::string::npos);
    REQUIRE(overlay.find("zai-coding") == std::string::npos);
}

TEST_CASE("AuthenticationManager login(zai-coding) stores only the Coding Plan key",
          "[AuthenticationManager][zai][coding]") {
    TempDir tmp;
    auto manager = AuthenticationManager::create_with_defaults(tmp.path);

    std::istringstream input("test-coding-plan-key\n");
    ScopedCinRedirect redirect(input);

    auto result = manager.login("zai-coding");

    REQUIRE(result.provider == "Z.AI Coding Plan");
    REQUIRE(result.login_provider == "zai-coding");

    std::ifstream file(std::filesystem::path(tmp.path) / "auth_defaults.json");
    std::ostringstream buffer;
    buffer << file.rdbuf();
    const std::string overlay = buffer.str();

    REQUIRE(overlay.find(R"("default_provider":"zai-coding")") != std::string::npos);
    REQUIRE(overlay.find(
        R"("zai-coding":{"model":"glm-5.3","api_key":"test-coding-plan-key"})")
            != std::string::npos);
    REQUIRE(overlay.find(R"("zai":{"model")") == std::string::npos);
}

TEST_CASE("AuthenticationManager login(qwen-coding) configures Coding Plan API key",
          "[AuthenticationManager][qwen][coding-plan]") {
    TempDir tmp;
    auto manager = AuthenticationManager::create_with_defaults(tmp.path);

    std::istringstream input("test-coding-plan-key\n");
    ScopedCinRedirect redirect(input);
    auto result = manager.login("qwen-coding");

    REQUIRE(result.provider == "Qwen Coding Plan");
    REQUIRE(result.login_provider == "qwen-coding");

    std::ifstream file(std::filesystem::path(tmp.path) / "auth_defaults.json");
    std::ostringstream buffer;
    buffer << file.rdbuf();
    const std::string overlay = buffer.str();
    REQUIRE(overlay.find(R"("default_provider":"qwen-coding")") != std::string::npos);
    REQUIRE(overlay.find(
        R"("qwen-coding":{"model":"qwen3-coder-plus","api_key":"test-coding-plan-key"})")
        != std::string::npos);
}

TEST_CASE("AuthenticationManager login(dashscope) configures public DashScope API key",
          "[AuthenticationManager][qwen][dashscope]") {
    TempDir tmp;
    auto manager = AuthenticationManager::create_with_defaults(tmp.path);

    std::istringstream input("test-dashscope-key\n");
    ScopedCinRedirect redirect(input);
    auto result = manager.login("dashscope");

    REQUIRE(result.provider == "Qwen");
    REQUIRE(result.login_provider == "dashscope");

    std::ifstream file(std::filesystem::path(tmp.path) / "auth_defaults.json");
    std::ostringstream buffer;
    buffer << file.rdbuf();
    const std::string overlay = buffer.str();
    REQUIRE(overlay.find(R"("default_provider":"qwen")") != std::string::npos);
    REQUIRE(overlay.find(
        R"("qwen":{"model":"qwen3-max","api_key":"test-dashscope-key"})")
        != std::string::npos);
}

TEST_CASE("AuthenticationManager login(qwen) configures Token Plan API key",
          "[AuthenticationManager][qwen][token-plan]") {
    TempDir tmp;
    auto manager = AuthenticationManager::create_with_defaults(tmp.path);

    std::istringstream input("test-token-plan-key\n");
    ScopedCinRedirect redirect(input);
    auto result = manager.login("qwen");

    REQUIRE(result.provider == "Qwen Cloud Token Plan");
    REQUIRE(result.login_provider == "qwen");

    std::ifstream file(std::filesystem::path(tmp.path) / "auth_defaults.json");
    std::ostringstream buffer;
    buffer << file.rdbuf();
    const std::string overlay = buffer.str();
    REQUIRE(overlay.find(R"("default_provider":"qwen-token-plan")") != std::string::npos);
    REQUIRE(overlay.find(
        R"("qwen-token-plan":{"api_key":"test-token-plan-key"})")
        != std::string::npos);
}

TEST_CASE("MiniMax auth directly configures the selected billing relationship",
          "[AuthenticationManager][minimax][auth]") {
    for (const auto command : {"minimax", "minimax-m-plan", "minimax-api"}) {
        CAPTURE(command);
        TempDir tmp;
        auto manager = AuthenticationManager::create_with_defaults(tmp.path);
        const bool api = std::string_view(command) == "minimax-api";
        std::istringstream input(api ? "sk-api-fixture\n" : "sk-cp-fixture\n");
        ScopedCinRedirect redirect(input);
        const auto result = manager.login(command);
        CHECK(result.login_provider == (api ? "minimax-api" : "minimax"));
        CHECK(result.provider == (api ? "MiniMax API" : "MiniMax M Plan"));
        std::ifstream file(std::filesystem::path(tmp.path) / "auth_defaults.json");
        std::ostringstream buffer;
        buffer << file.rdbuf();
        const auto overlay = buffer.str();
        CHECK_THAT(overlay, Catch::Matchers::ContainsSubstring(api
            ? R"("default_provider":"minimax")" : R"("default_provider":"minimax-m-plan")"));
        CHECK_THAT(overlay, Catch::Matchers::ContainsSubstring(api
            ? R"("api_key":"sk-api-fixture")" : R"("api_key":"sk-cp-fixture")"));
        // M Plan starts on the flagship (MiniMax Code's delivered default);
        // pay-as-you-go keys start on Flash, as mmx-cli configures them.
        CHECK_THAT(overlay, Catch::Matchers::ContainsSubstring(api
            ? R"("model":"MiniMax-M3.1-Flash")" : R"("model":"MiniMax-M4")"));
    }
}

TEST_CASE("AuthenticationManager saves an existing MiMo Token Plan key for its region",
          "[AuthenticationManager][mimo][token-plan]") {
    TempDir tmp;
    {
        std::ofstream saved_model_selection(
            std::filesystem::path(tmp.path) / "model_defaults.json");
        saved_model_selection << R"({
            "default_provider": "mimo-token-plan",
            "default_model_selection": "manual",
            "providers": {
                "mimo-token-plan": { "model": "mimo-v2.6-pro" }
            }
        })";
    }
    auto manager = AuthenticationManager::create_with_defaults(tmp.path);

    std::istringstream input("2\n2\ntp-test-mimo-token-plan-key\n");
    ScopedCinRedirect redirect(input);
    const auto result = manager.login("xiaomi");

    REQUIRE(result.provider == "Xiaomi MiMo");
    REQUIRE(result.login_provider == "xiaomi");

    // Hints describe the profile that was actually selected, not a default.
    REQUIRE_FALSE(result.hints.empty());
    CHECK_THAT(result.hints.front(),
               Catch::Matchers::ContainsSubstring("'mimo-token-plan-sgp'"));
    CHECK_THAT(result.hints.front(),
               Catch::Matchers::ContainsSubstring("'mimo-v2.6-pro'"));

    std::ifstream file(std::filesystem::path(tmp.path) / "auth_defaults.json");
    std::ostringstream buffer;
    buffer << file.rdbuf();
    const std::string overlay = buffer.str();
    REQUIRE(overlay.find(
        R"("default_provider":"mimo-token-plan-sgp")") != std::string::npos);
    REQUIRE(overlay.find(
        R"("mimo-token-plan-sgp":{"model":"mimo-v2.6-pro","api_key":"tp-test-mimo-token-plan-key"})")
        != std::string::npos);
    REQUIRE(overlay.find(R"("mimo":{"model")") == std::string::npos);

    std::ifstream model_file(
        std::filesystem::path(tmp.path) / "model_defaults.json");
    std::ostringstream model_buffer;
    model_buffer << model_file.rdbuf();
    const std::string model_defaults = model_buffer.str();
    REQUIRE(model_defaults.find(
        R"("default_provider": "mimo-token-plan-sgp")") != std::string::npos);
    REQUIRE(model_defaults.find(
        R"("model": "mimo-v2.6-pro")") != std::string::npos);
}

TEST_CASE("AuthenticationManager saves an existing MiMo pay-as-you-go key",
          "[AuthenticationManager][mimo][payg]") {
    TempDir tmp;
    AuthenticationManager manager(tmp.path);
    manager.register_strategy(make_mimo_authentication_strategy());

    std::istringstream input("2\n4\nsk-test-mimo-payg-key\n");
    ScopedCinRedirect redirect(input);
    const auto result = manager.login("mimo");

    REQUIRE(result.provider == "Xiaomi MiMo");
    REQUIRE(result.login_provider == "xiaomi");

    REQUIRE_FALSE(result.hints.empty());
    CHECK_THAT(result.hints.front(),
               Catch::Matchers::ContainsSubstring("'mimo'"));
    CHECK_THAT(result.hints.front(),
               Catch::Matchers::ContainsSubstring("'mimo-v2.6-pro'"));

    std::ifstream file(std::filesystem::path(tmp.path) / "auth_defaults.json");
    std::ostringstream buffer;
    buffer << file.rdbuf();
    const std::string overlay = buffer.str();
    REQUIRE(overlay.find(R"("default_provider":"mimo")") != std::string::npos);
    REQUIRE(overlay.find(
        R"("mimo":{"model":"mimo-v2.6-pro","api_key":"sk-test-mimo-payg-key"})")
        != std::string::npos);
    REQUIRE(overlay.find(R"("mimo-token-plan":{"model")") == std::string::npos);
}

namespace {

/// Minimal strategy double for exercising registry dispatch and menus.
struct StubAuthStrategy final : IAuthStrategy {
    std::string id = "stub";
    std::vector<std::string> aliases;
    std::vector<std::string> hints = {"stub hint"};
    std::string error; // when non-empty, login throws this instead
    mutable int login_calls = 0;

    std::string_view login_provider() const noexcept override { return id; }
    std::string_view display_name() const noexcept override { return id; }
    std::vector<std::string_view> login_aliases() const override {
        std::vector<std::string_view> out;
        out.reserve(aliases.size());
        for (const std::string& alias : aliases) out.push_back(alias);
        return out;
    }
    std::string_view token_store_key() const noexcept override { return id; }
    bool supports(std::string_view,
                  std::string_view) const noexcept override {
        return false;
    }
    std::shared_ptr<ICredentialSource> create_credential_source(
        const core::config::ProviderConfig&,
        std::string_view) const override {
        return nullptr;
    }
    std::vector<std::string> login(std::string_view) const override {
        ++login_calls;
        if (!error.empty()) throw std::runtime_error(error);
        return hints;
    }
};

} // namespace

TEST_CASE("AuthenticationManager dispatches aliases declared by strategies",
          "[AuthenticationManager][alias]") {
    TempDir tmp;
    auto strategy = std::make_shared<StubAuthStrategy>();
    strategy->id = "record";
    strategy->aliases = {"rec", "rec-order"};
    AuthenticationManager manager(tmp.path);
    manager.register_strategy(strategy);

    // Matching is case-insensitive over login_provider and login_aliases.
    const auto result = manager.login("REC");
    CHECK(result.provider == "record");
    CHECK(result.login_provider == "record");
    CHECK(result.hints == std::vector<std::string>{"stub hint"});
    CHECK(strategy->login_calls == 1);

    const auto described = manager.describe_provider("rec-order");
    REQUIRE(described.has_value());
    CHECK(described->login_provider == "record");

    CHECK(manager.logout("rec", /*revoke_remote=*/false) == "record");
}

TEST_CASE("AuthenticationManager rejects unknown providers",
          "[AuthenticationManager][alias]") {
    TempDir tmp;
    auto strategy = std::make_shared<StubAuthStrategy>();
    strategy->id = "record";
    AuthenticationManager manager(tmp.path);
    manager.register_strategy(strategy);

    CHECK_THROWS_AS(manager.login("recording"), std::runtime_error);
    CHECK(strategy->login_calls == 0);
}

TEST_CASE("CompositeAuthStrategy cancels on a closed input stream",
          "[AuthenticationManager][composite][cancel]") {
    TempDir tmp;
    auto child = std::make_shared<StubAuthStrategy>();
    CompositeAuthStrategy composite(CompositeAuthStrategySpec{
        .login_provider = "combo",
        .display_name = "Combo",
        .instructions = "Pick one.",
        .choices = {AuthStrategyChoice{
            .selection = {.label = "Method one"},
            .strategy = child,
        }},
    });

    std::istringstream input(""); // EOF before the first prompt
    ScopedCinRedirect redirect(input);
    CHECK_THROWS_AS(composite.login(tmp.path), LoginCancelled);
    CHECK(child->login_calls == 0);
}

TEST_CASE("CompositeAuthStrategy stops retrying when input runs out",
          "[AuthenticationManager][composite][cancel][regression]") {
    TempDir tmp;
    auto child = std::make_shared<StubAuthStrategy>();
    child->error = "child failed";
    CompositeAuthStrategy composite(CompositeAuthStrategySpec{
        .login_provider = "combo",
        .display_name = "Combo",
        .instructions = "Pick one.",
        .choices = {AuthStrategyChoice{
            .selection = {.label = "Method one"},
            .strategy = child,
        }},
    });

    // One failing attempt, then EOF: the retry menu must terminate instead
    // of re-prompting forever on a closed stream.
    std::istringstream input("1\n");
    ScopedCinRedirect redirect(input);
    CHECK_THROWS_AS(composite.login(tmp.path), LoginCancelled);
    CHECK(child->login_calls == 1);
}

TEST_CASE("Interactive auth menus accept q as cancel",
          "[AuthenticationManager][composite][cancel]") {
    TempDir tmp;
    auto child = std::make_shared<StubAuthStrategy>();
    CompositeAuthStrategy composite(CompositeAuthStrategySpec{
        .login_provider = "combo",
        .display_name = "Combo",
        .instructions = "Pick one.",
        .choices = {AuthStrategyChoice{
            .selection = {.label = "Method one"},
            .strategy = child,
        }},
    });

    std::istringstream input("q\n");
    ScopedCinRedirect redirect(input);
    CHECK_THROWS_AS(composite.login(tmp.path), LoginCancelled);
    CHECK(child->login_calls == 0);
}

TEST_CASE("CompositeAuthStrategy returns hints from the chosen child",
          "[AuthenticationManager][composite][hints]") {
    TempDir tmp;
    auto first = std::make_shared<StubAuthStrategy>();
    first->hints = {"first hint"};
    auto second = std::make_shared<StubAuthStrategy>();
    second->hints = {"second hint"};
    CompositeAuthStrategy composite(CompositeAuthStrategySpec{
        .login_provider = "combo",
        .display_name = "Combo",
        .instructions = "Pick one.",
        .choices = {
            AuthStrategyChoice{
                .selection = {.label = "Method one"},
                .strategy = first,
            },
            AuthStrategyChoice{
                .selection = {.label = "Method two"},
                .strategy = second,
            },
        },
    });

    std::istringstream input("2\n");
    ScopedCinRedirect redirect(input);
    const auto hints = composite.login(tmp.path);
    CHECK(hints == std::vector<std::string>{"second hint"});
    CHECK(first->login_calls == 0);
    CHECK(second->login_calls == 1);
}

TEST_CASE("API key login hints describe the profile that was selected",
          "[AuthenticationManager][api_key][hints]") {
    TempDir tmp;
    AuthenticationManager manager(tmp.path);
    manager.register_strategy(std::make_shared<ApiKeyPromptStrategy>(
        ApiKeyPromptStrategySpec{
            .login_provider = "acme",
            .display_name = "Acme",
            .profiles = {
                ApiKeyLoginProfile{
                    .selection = {.label = "Region A"},
                    .provider_name = "acme-a",
                    .default_model = "acme-model-a",
                },
                ApiKeyLoginProfile{
                    .selection = {.label = "Region B"},
                    .provider_name = "acme-b",
                    .default_model = "acme-model-b",
                },
            },
        }));

    std::istringstream input("2\nsk-acme-key\n");
    ScopedCinRedirect redirect(input);
    const auto result = manager.login("acme");

    REQUIRE_FALSE(result.hints.empty());
    CHECK_THAT(result.hints.front(),
               Catch::Matchers::ContainsSubstring("'acme-b'"));
    CHECK_THAT(result.hints.front(),
               Catch::Matchers::ContainsSubstring("'acme-model-b'"));
    CHECK_THAT(result.hints.front(),
               !Catch::Matchers::ContainsSubstring("acme-a"));
}

TEST_CASE("AuthenticationManager strips bracketed paste markers from API keys",
          "[AuthenticationManager][auth][bracketed-paste]") {
    TempDir tmp;
    auto manager = AuthenticationManager::create_with_defaults(tmp.path);

    std::istringstream input("\x1b[200~sk-sp-test-token-plan-key\x1b[201~\n");
    ScopedCinRedirect redirect(input);
    manager.login("qwen");

    std::ifstream file(std::filesystem::path(tmp.path) / "auth_defaults.json");
    std::ostringstream buffer;
    buffer << file.rdbuf();
    const std::string overlay = buffer.str();

    REQUIRE(overlay.find(R"("api_key":"sk-sp-test-token-plan-key")")
            != std::string::npos);
    REQUIRE(overlay.find("\x1b[200~") == std::string::npos);
    REQUIRE(overlay.find("\x1b[201~") == std::string::npos);
}

TEST_CASE("normalize_secret_input repairs persisted bracketed-paste credentials",
          "[auth][bracketed-paste]") {
    REQUIRE(core::auth::normalize_secret_input(
                " \x1b[200~sk-sp-existing-key\x1b[201~ ")
            == "sk-sp-existing-key");
    REQUIRE(core::auth::normalize_secret_input(
                "\x1b[200~\x1b[200~nested\x1b[201~\x1b[201~")
            == "nested");
}

// ── OpenAIOAuthFlow — static pure functions ───────────────────────────────────

TEST_CASE("OpenAIOAuthFlow default constructor works without OPENAI_OAUTH_CLIENT_ID",
          "[OpenAIOAuthFlow]") {
    ScopedEnvVar client_id("OPENAI_OAUTH_CLIENT_ID", "");
    REQUIRE_NOTHROW(OpenAIOAuthFlow{});
}

TEST_CASE("OpenAIOAuthFlow::generate_code_verifier — correct length and charset", "[OpenAIOAuthFlow]") {
    const auto v = OpenAIOAuthFlow::generate_code_verifier();
    REQUIRE(v.size() >= 43u);
    REQUIRE(v.size() <= 128u);
    // RFC 7636 §4.1 allowed chars: ALPHA / DIGIT / "-" / "." / "_" / "~"
    const std::string allowed =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~";
    for (char c : v) {
        REQUIRE(allowed.find(c) != std::string::npos);
    }
}

TEST_CASE("OpenAIOAuthFlow::compute_code_challenge — RFC 7636 appendix B vector", "[OpenAIOAuthFlow]") {
    // Published test vector from RFC 7636 §B:
    //   verifier   = "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"
    //   challenge  = "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM"
    const auto challenge = OpenAIOAuthFlow::compute_code_challenge(
        "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk");
    REQUIRE(challenge == "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM");
}

TEST_CASE("OpenAIOAuthFlow::compute_code_challenge — deterministic", "[OpenAIOAuthFlow]") {
    const std::string v = "test-verifier-12345";
    REQUIRE(OpenAIOAuthFlow::compute_code_challenge(v) ==
            OpenAIOAuthFlow::compute_code_challenge(v));
}

TEST_CASE("OpenAIOAuthFlow::build_auth_url — contains PKCE parameters", "[OpenAIOAuthFlow]") {
    const auto url = OpenAIOAuthFlow::build_auth_url(
        "my-client-id",
        "http://localhost:54321/callback",
        {"openid", "email"},
        "state123",
        "challenge456",
        "https://auth.openai.com/oauth/authorize"
    );
    REQUIRE(url.find("my-client-id")          != std::string::npos);
    REQUIRE(url.find("challenge456")           != std::string::npos);
    REQUIRE(url.find("S256")                   != std::string::npos);
    REQUIRE(url.find("code_challenge_method")  != std::string::npos);
    REQUIRE(url.find("state123")               != std::string::npos);
    REQUIRE(url.find("response_type=code")     != std::string::npos);
    REQUIRE(url.find("id_token_add_organizations=true") != std::string::npos);
    REQUIRE(url.find("codex_cli_simplified_flow=true")  != std::string::npos);
    REQUIRE(url.find("originator=codex_cli_rs")       != std::string::npos);
}

TEST_CASE("OpenAIOAuthFlow::build_auth_url — redirect_uri is percent-encoded", "[OpenAIOAuthFlow]") {
    const auto url = OpenAIOAuthFlow::build_auth_url(
        "cid", "http://127.0.0.1:54321/callback", {}, "s", "c",
        "https://auth.openai.com/authorize");
    REQUIRE(url.find("redirect_uri=") != std::string::npos);
    REQUIRE(url.find("127.0.0.1")     != std::string::npos);
}

TEST_CASE("OpenAIOAuthFlow::parse_token_response — extracts all fields", "[OpenAIOAuthFlow]") {
    const std::string json = R"({
        "access_token":  "sess-abc123",
        "refresh_token": "rt-def456",
        "token_type":    "Bearer",
        "expires_in":    3600
    })";
    const int64_t t = now_unix();
    const auto token = OpenAIOAuthFlow::parse_token_response(json, t);
    REQUIRE(token.access_token  == "sess-abc123");
    REQUIRE(token.refresh_token == "rt-def456");
    REQUIRE(token.token_type    == "Bearer");
    REQUIRE(token.expires_at    == t + 3600);
}

TEST_CASE("OpenAIOAuthFlow::parse_token_response — extracts account_id from id_token claim", "[OpenAIOAuthFlow]") {
    const std::string id_token =
        "eyJhbGciOiJub25lIn0."
        "eyJodHRwczovL2FwaS5vcGVuYWkuY29tL2F1dGguY2hhdGdwdF9hY2NvdW50X2lkIjoiYWNjdF9jbGFpbSJ9."
        "sig";
    const std::string json = std::string(R"({
        "access_token": "opaque-token",
        "id_token": ")") + id_token + R"(",
        "expires_in": 3600
    })";

    const auto token = OpenAIOAuthFlow::parse_token_response(json, now_unix());
    REQUIRE(token.account_id == "acct_claim");
}

TEST_CASE("OpenAIOAuthFlow::parse_token_response — preserves required ChatGPT identity claims",
          "[OpenAIOAuthFlow]") {
    const std::string id_token =
        "eyJhbGciOiJub25lIn0."
        "eyJodHRwczovL2FwaS5vcGVuYWkuY29tL2F1dGgiOnsiY2hhdGdwdF9hY2NvdW50X2lkIjoiYWNjdF9uZXN0ZWQiLCJjaGF0Z3B0X3BsYW5fdHlwZSI6InBybyIsImNoYXRncHRfdXNlcl9pZCI6InVzZXJfbmVzdGVkIn0sImh0dHBzOi8vYXBpLm9wZW5haS5jb20vcHJvZmlsZSI6eyJlbWFpbCI6InByb0BleGFtcGxlLmNvbSJ9LCJpc3MiOiJodHRwczovL2F1dGgub3BlbmFpLmNvbSIsImV4cCI6MjAwMDAwMDAwMH0."
        "sig";
    const std::string json = std::string(R"({"access_token":"opaque","id_token":")")
        + id_token + R"("})";

    const auto token = OpenAIOAuthFlow::parse_token_response(json, 1'900'000'000);
    CHECK(token.account_id == "acct_nested");
    CHECK(token.user_id == "user_nested");
    CHECK(token.email == "pro@example.com");
    CHECK(token.issuer == "https://auth.openai.com");
    CHECK(token.expires_at == 2'000'000'000);
}

TEST_CASE("OpenAIOAuthFlow uses JSON refresh and revocation payloads",
          "[OpenAIOAuthFlow]") {
    CHECK(OpenAIOAuthFlow::build_refresh_request_body("client", "refresh\"token")
          == R"({"client_id":"client","grant_type":"refresh_token","refresh_token":"refresh\"token"})");
    CHECK(OpenAIOAuthFlow::build_revoke_request_body(
              "client", "refresh-token", "refresh_token")
          == R"({"token":"refresh-token","token_type_hint":"refresh_token","client_id":"client"})");
}

TEST_CASE("OpenAIOAuthFlow reads the nested refresh error and treats it as terminal",
          "[OpenAIOAuthFlow][reauthentication]") {
    // Verbatim shape returned by auth.openai.com for a dead refresh token.
    constexpr std::string_view body = R"({
  "error": {
    "message": "Could not validate your refresh token. Please try signing in again.",
    "type": "invalid_request_error",
    "param": null,
    "code": "invalid_refresh_token"
  }
})";
    CHECK(OpenAIOAuthFlow::error_detail(body)
          == "invalid_refresh_token: Could not validate your refresh token. "
             "Please try signing in again.");
    CHECK(OpenAIOAuthFlow::refresh_rejected(401, body));
    CHECK(OpenAIOAuthFlow::refresh_rejected(400, R"({"error":{"code":"refresh_token_reused"}})"));
    CHECK(OpenAIOAuthFlow::error_detail(R"({"error":"invalid_grant","error_description":"x"})")
          == "invalid_grant: x");
    CHECK_FALSE(OpenAIOAuthFlow::refresh_rejected(503, "upstream unavailable"));
    CHECK_FALSE(OpenAIOAuthFlow::refresh_rejected(429, R"({"error":{"code":"rate_limited"}})"));
}

TEST_CASE("OpenAIOAuthFlow::parse_token_response — extracts account_id from access token JWT", "[OpenAIOAuthFlow]") {
    const std::string access_token =
        "eyJhbGciOiJub25lIn0."
        "eyJjaGF0Z3B0X2FjY291bnRfaWQiOiJhY2N0XzEyMyJ9."
        "sig";
    const std::string json = std::string(R"({
        "access_token": ")") + access_token + R"(",
        "expires_in": 3600
    })";

    const auto token = OpenAIOAuthFlow::parse_token_response(json, now_unix());
    REQUIRE(token.account_id == "acct_123");
}

TEST_CASE("OpenAIOAuthFlow::parse_token_response — throws when access_token absent", "[OpenAIOAuthFlow]") {
    const std::string json = R"({"error": "invalid_grant"})";
    REQUIRE_THROWS_AS(
        OpenAIOAuthFlow::parse_token_response(json, now_unix()),
        std::runtime_error);
}

// ── AuthenticationManager — OpenAI integration ───────────────────────────────
TEST_CASE("AuthenticationManager resolves oauth_openai_pkce credential source", "[AuthenticationManager]") {
    TempDir tmp;

    FileTokenStore store(tmp.path);
    store.save("openai-pkce", make_token(3600, "openai-rt", "sess-openai-token"));

    auto manager = AuthenticationManager::create_with_defaults(tmp.path);
    core::config::ProviderConfig provider;
    provider.auth_type = "oauth_openai_pkce";

    auto cred = manager.create_credential_source("openai", provider);
    REQUIRE(cred != nullptr);

    const auto auth = cred->get_auth();
    REQUIRE(auth.headers.count("Authorization") == 1);
    REQUIRE(auth.headers.at("Authorization") == "Bearer sess-openai-token");
}

TEST_CASE("AuthenticationManager rejects legacy oauth_openai auth type", "[AuthenticationManager]") {
    TempDir tmp;
    auto manager = AuthenticationManager::create_with_defaults(tmp.path);

    core::config::ProviderConfig provider;
    provider.auth_type = "oauth_openai";

    auto cred = manager.create_credential_source("openai", provider);
    REQUIRE(cred == nullptr);
}

TEST_CASE("AuthenticationManager exposes openai login provider without legacy aliases", "[AuthenticationManager]") {
    TempDir tmp;
    auto manager = AuthenticationManager::create_with_defaults(tmp.path);

    const auto providers = manager.available_login_providers();
    REQUIRE(std::find(providers.begin(), providers.end(), "openai") != providers.end());
    REQUIRE(std::find(providers.begin(), providers.end(), "zai") != providers.end());
    REQUIRE(std::find(providers.begin(), providers.end(), "zai-coding") != providers.end());
    REQUIRE(std::find(providers.begin(), providers.end(), "openai-pkce") == providers.end());
    REQUIRE(std::find(providers.begin(), providers.end(), "openai-api-key") == providers.end());
}

// ── AuthenticationManager::logout ────────────────────────────────────────────
// revoke_remote=false keeps these tests offline; server-side revocation is
// covered by flow-level unit tests of the pure parsing/URL helpers.

TEST_CASE("AuthenticationManager logout clears the stored OAuth session", "[AuthenticationManager][logout]") {
    TempDir tmp;
    auto manager = AuthenticationManager::create_with_defaults(tmp.path);

    const auto seed_token = [&](std::string_view key) {
        FileTokenStore store(tmp.path);
        store.save(key, make_token(3600));
        REQUIRE(store.load(key).has_value());
    };

    SECTION("claude (no public revocation endpoint)") {
        seed_token("claude");
        REQUIRE(manager.logout("claude", /*revoke_remote=*/false) == "Claude");
        REQUIRE_FALSE(FileTokenStore(tmp.path).load("claude").has_value());
    }

    SECTION("qwen Token Plan is API-key based and has no OAuth logout") {
        REQUIRE_THROWS_WITH(
            manager.logout("qwen", /*revoke_remote=*/false),
            Catch::Matchers::ContainsSubstring("does not use a cached OAuth session"));
    }

    SECTION("kimi (no public revocation endpoint)") {
        seed_token("kimi");
        manager.logout("kimi", /*revoke_remote=*/false);
        REQUIRE_FALSE(FileTokenStore(tmp.path).load("kimi").has_value());
    }

    SECTION("google") {
        seed_token("google");
        REQUIRE(manager.logout("google", /*revoke_remote=*/false)
            == "Google / Gemini (unofficial — ToS risk)");
        REQUIRE_FALSE(FileTokenStore(tmp.path).load("google").has_value());
    }

    SECTION("openai uses the openai-pkce store key") {
        seed_token("openai-pkce");
        REQUIRE(manager.logout("openai", /*revoke_remote=*/false)
            == "OpenAI (ChatGPT login)");
        REQUIRE_FALSE(FileTokenStore(tmp.path).load("openai-pkce").has_value());
    }

    SECTION("grok accepts the x.ai alias") {
        seed_token("grok");
        REQUIRE(manager.logout("x.ai", /*revoke_remote=*/false) == "Grok");
        REQUIRE_FALSE(FileTokenStore(tmp.path).load("grok").has_value());
    }
}

TEST_CASE("AuthenticationManager logout succeeds when no session is cached", "[AuthenticationManager][logout]") {
    TempDir tmp;
    auto manager = AuthenticationManager::create_with_defaults(tmp.path);
    // No token on disk: logout is idempotent and still reports the provider.
    REQUIRE(manager.logout("claude", /*revoke_remote=*/false) == "Claude");
}

TEST_CASE("AuthenticationManager resolves recovery metadata through strategies",
          "[AuthenticationManager][reauthentication]") {
    TempDir tmp;
    const auto manager = AuthenticationManager::create_with_defaults(tmp.path);

    const auto claude = manager.describe_provider("claude");
    REQUIRE(claude.has_value());
    CHECK(claude->credential_id == "claude");
    CHECK(claude->login_provider == "claude");
    CHECK(claude->display_name == "Claude");

    const auto openai = manager.describe_provider("openai-pkce");
    REQUIRE(openai.has_value());
    CHECK(openai->credential_id == "openai-pkce");
    CHECK(openai->login_provider == "openai");
    CHECK(openai->display_name == "OpenAI (ChatGPT login)");

    // API-key setup strategies are deliberately not interactive OAuth
    // recovery targets.
    CHECK_FALSE(manager.describe_provider("qwen").has_value());
    CHECK_FALSE(manager.describe_provider("zai").has_value());
    CHECK_FALSE(manager.describe_provider("unknown").has_value());
}

TEST_CASE("OAuthTokenManager observes logout performed by another manager",
          "[OAuthTokenManager][logout]") {
    TempDir tmp;
    auto store = std::make_shared<FileTokenStore>(tmp.path);
    store->save("grok", make_token(3600));

    auto manager = std::make_shared<OAuthTokenManager>(
        "grok",
        std::make_shared<StubFlow>(),
        store,
        /*allow_interactive_login=*/false);
    REQUIRE(manager->get_valid_token().is_valid());

    FileTokenStore(tmp.path).clear("grok");
    try {
        (void)manager->get_valid_token();
        FAIL("Expected a reauthentication request after logout");
    } catch (const ReauthenticationRequired& error) {
        CHECK(error.provider_id() == "grok");
    }
}

TEST_CASE("OAuthTokenManager observes login performed by another manager",
          "[OAuthTokenManager][reauthentication]") {
    TempDir tmp;
    auto store = std::make_shared<FileTokenStore>(tmp.path);
    auto manager = std::make_shared<OAuthTokenManager>(
        "openai-pkce",
        std::make_shared<StubFlow>(),
        store,
        /*allow_interactive_login=*/false);

    REQUIRE_THROWS_AS(manager->get_valid_token(), ReauthenticationRequired);

    OAuthToken signed_in = make_token(3600);
    signed_in.access_token = "new-session-token";
    FileTokenStore(tmp.path).save("openai-pkce", signed_in);

    CHECK(manager->get_valid_token().access_token == "new-session-token");
}

TEST_CASE("AuthenticationManager logout rejects unsupported providers", "[AuthenticationManager][logout]") {
    TempDir tmp;
    auto manager = AuthenticationManager::create_with_defaults(tmp.path);
    // API-key strategies have no OAuth session to clear.
    REQUIRE_THROWS(manager.logout("zai", /*revoke_remote=*/false));
    REQUIRE_THROWS(manager.logout("does-not-exist", /*revoke_remote=*/false));
}

#include "core/auth/OAuthLoopback.hpp"
#include "core/auth/OAuthTokenEndpoint.hpp"

#include <httplib.h>

TEST_CASE("parse_oauth_token_response — standard body", "[OAuthTokenEndpoint]") {
    using namespace core::auth;
    const auto now = std::chrono::duration_cast<std::chrono::seconds>(
                         std::chrono::system_clock::now().time_since_epoch())
                         .count();
    const auto token = parse_oauth_token_response(
        R"({"access_token":"at","refresh_token":"rt","token_type":"Bearer","expires_in":120,"scope":"read write"})",
        now,
        "client-1",
        "https://issuer.example");
    CHECK(token.access_token == "at");
    CHECK(token.refresh_token == "rt");
    CHECK(token.token_type == "Bearer");
    CHECK(token.client_id == "client-1");
    CHECK(token.issuer == "https://issuer.example");
    REQUIRE(token.scopes.size() == 2);
    CHECK(token.scopes[0] == "read");
    CHECK(token.scopes[1] == "write");
    CHECK(token.expires_at == now + 120);
}

TEST_CASE("parse_oauth_token_response — error body throws", "[OAuthTokenEndpoint]") {
    using namespace core::auth;
    try {
        (void)parse_oauth_token_response(
            R"({"error":"invalid_grant","error_description":"gone"})",
            0);
        FAIL("expected throw");
    } catch (const std::exception& e) {
        CHECK_THAT(std::string(e.what()), Catch::Matchers::ContainsSubstring("invalid_grant"));
    }
}

TEST_CASE("parse_oauth_manual_auth_input — code and URL", "[OAuthLoopback]") {
    using namespace core::auth;
    const auto plain = parse_oauth_manual_auth_input("  abc123  ");
    CHECK(plain.code == "abc123");
    CHECK_FALSE(plain.state.has_value());

    const auto from_url = parse_oauth_manual_auth_input(
        "http://127.0.0.1:17890/callback?code=xyz&state=s1");
    CHECK(from_url.code == "xyz");
    REQUIRE(from_url.state.has_value());
    CHECK(*from_url.state == "s1");
}

TEST_CASE("OAuthLoopbackServer binds and exposes redirect_uri", "[OAuthLoopback]") {
    using namespace core::auth;
    OAuthLoopbackOptions opts;
    opts.fixed_port = 0;
    opts.callback_path = "/callback";
    std::unique_ptr<OAuthLoopbackServer> server;
    try {
        server = std::make_unique<OAuthLoopbackServer>(opts);
    } catch (const OAuthLoopbackBindError&) {
        SKIP("Local socket bind/listen is unavailable in this environment.");
    }
    CHECK(server->port() > 0);
    CHECK(server->redirect_uri().starts_with("http://127.0.0.1:"));
    CHECK(server->redirect_uri().ends_with("/callback"));
}

TEST_CASE("OAuth loopback accepts only the registered ChatGPT state suffix",
          "[OAuthLoopback][openai]") {
    using namespace core::auth;

    const auto serve = [](std::string_view state) {
        OAuthLoopbackOptions opts;
        opts.fixed_port = 0;
        opts.callback_path = "/auth/callback";
        opts.expected_state = "state-token";
        opts.accepted_state_suffixes = {".onboarding_entrypoint=life_sciences"};
        opts.timeout = std::chrono::seconds(2);
        auto server = std::make_unique<OAuthLoopbackServer>(opts);
        server->start();
        httplib::Client client("127.0.0.1", server->port());
        client.set_connection_timeout(1, 0);
        client.set_read_timeout(2, 0);
        const std::string path = std::string("/auth/callback?code=abc&state=")
            + std::string(state);
        auto response = client.Get(path);
        REQUIRE(response);
        auto result = server->wait();
        return std::pair{response->status, std::move(result)};
    };

    try {
        const auto accepted = serve("state-token.onboarding_entrypoint=life_sciences");
        CHECK(accepted.first == 200);
        CHECK(accepted.second.error.empty());
        CHECK(accepted.second.code == "abc");

        const auto rejected = serve("state-token.not-the-onboarding-suffix");
        CHECK(rejected.first == 400);
        CHECK_THAT(rejected.second.error,
                   Catch::Matchers::ContainsSubstring("state mismatch"));
        CHECK(rejected.second.code.empty());
    } catch (const OAuthLoopbackBindError&) {
        SKIP("Local socket bind/listen is unavailable in this environment.");
    }
}

TEST_CASE("Code Assist endpoint: Antigravity uses the daily host unless overridden",
          "[oauth][google][endpoint]") {
    ::unsetenv("CODE_ASSIST_ENDPOINT");
    using core::auth::google_code_assist::code_assist_endpoint;
    CHECK(code_assist_endpoint() == "https://cloudcode-pa.googleapis.com");
    CHECK(code_assist_endpoint("IDE_UNSPECIFIED") == "https://cloudcode-pa.googleapis.com");
    CHECK(code_assist_endpoint("ANTIGRAVITY") == "https://daily-cloudcode-pa.googleapis.com");

    ::setenv("CODE_ASSIST_ENDPOINT", "http://localhost:1234", 1);
    CHECK(code_assist_endpoint("ANTIGRAVITY") == "http://localhost:1234");
    ::unsetenv("CODE_ASSIST_ENDPOINT");
}

// ── Antigravity client credentials (native OAuth client) ────────────────────

TEST_CASE("Antigravity embeds no client identity; both halves come from configuration",
          "[oauth][antigravity][credentials]") {
    using namespace core::auth::antigravity;

    const auto defaults = default_client_credentials();
    CHECK(defaults.client_id.empty());
    CHECK(defaults.client_secret.empty());
    CHECK(defaults.source == "unset");
    CHECK_FALSE(defaults.complete());
    CHECK_FALSE(defaults.has_imported_token());

    // The client is confidential, and Google answers an incomplete pair with an
    // opaque `client_secret is missing.` or `invalid_client`, so the missing
    // configuration is reported locally and names both ways to supply it.
    CHECK_THROWS_AS(require_client_credentials(defaults, "/cfg"), std::runtime_error);
    std::string message;
    try {
        require_client_credentials(defaults, "/cfg");
    } catch (const std::runtime_error& e) {
        message = e.what();
    }
    CHECK_THAT(message, Catch::Matchers::ContainsSubstring("client_id and client_secret"));
    CHECK_THAT(message, Catch::Matchers::ContainsSubstring("GOOGLE_ANTIGRAVITY_CLIENT_ID"));
    CHECK_THAT(message, Catch::Matchers::ContainsSubstring("/cfg/antigravity.json"));

    auto configured = defaults;
    configured.client_id = "configured-id";
    CHECK_FALSE(configured.complete());
    CHECK_THROWS_AS(require_client_credentials(configured, "/cfg"), std::runtime_error);

    configured.client_secret = "configured-secret";
    CHECK(configured.complete());
    CHECK_NOTHROW(require_client_credentials(configured, "/cfg"));
}

TEST_CASE("Antigravity credentials layer env over the config file",
          "[oauth][antigravity][credentials]") {
    using namespace core::auth::antigravity;

    TempDir dir;
    const std::string path = credentials_path(dir.path);
    REQUIRE(path == dir.path + "/antigravity.json");
    {
        std::ofstream out(path);
        out << R"({"client_id":"id-from-file","client_secret":"secret-from-file",)"
               R"("refresh_token":"rt-from-file"})";
    }

    const auto from_file = load_client_credentials(dir.path);
    CHECK(from_file.client_id == "id-from-file");
    CHECK(from_file.refresh_token == "rt-from-file");
    CHECK(from_file.source == path);
    CHECK(from_file.complete());
    CHECK(from_file.client_secret == "secret-from-file");

    {
        ScopedEnvVar client_id("GOOGLE_ANTIGRAVITY_CLIENT_ID", "id-from-env");
        const auto merged = load_client_credentials(dir.path);
        CHECK(merged.client_id == "id-from-env");
        // A field the environment leaves unset keeps the file's value.
        CHECK(merged.client_secret == "secret-from-file");
        CHECK(merged.refresh_token == "rt-from-file");
        CHECK(merged.source == "env");
    }
    {
        // An empty value counts as unset, so a blank variable cannot mask the
        // file with nothing.
        ScopedEnvVar blank("GOOGLE_ANTIGRAVITY_CLIENT_ID", "");
        CHECK(load_client_credentials(dir.path).client_id == "id-from-file");
    }

    // With nothing configured there is no client to authenticate with, and the
    // caller reports that instead of letting Google reject the login.
    CHECK_FALSE(load_client_credentials("").complete());
    CHECK(load_client_credentials("").source == "unset");
    CHECK(credentials_path("").empty());
}

TEST_CASE("Antigravity login adopts an explicitly supplied access token",
          "[oauth][antigravity][credentials]") {
    using namespace core::auth::antigravity;

    ClientCredentials credentials = default_client_credentials();
    credentials.client_id = "configured-client-id";
    const auto now = now_unix();
    CHECK_FALSE(imported_token(credentials, now).has_value());

    credentials.access_token = "ya29.supplied";
    credentials.refresh_token = "rt-supplied";
    const auto token = imported_token(credentials, now);
    REQUIRE(token.has_value());
    CHECK(token->access_token == "ya29.supplied");
    CHECK(token->refresh_token == "rt-supplied");
    CHECK(token->token_type == "Bearer");
    CHECK(token->client_id == "configured-client-id");
    // Google publishes no lifetime for a pasted token, so the standard hour is
    // assumed: an expired paste falls through to a refresh or a browser login
    // instead of being replayed until the endpoint rejects it.
    CHECK(token->expires_at == now + 3600);
    CHECK(token->is_valid());
}

// ── Stored app credentials: OS keyring and source resolution ─────────────────

namespace {

/// An in-memory IKeyring that records every lookup.
struct FakeKeyring final : IKeyring {
    std::vector<std::pair<KeyringEntry, std::string>> items;
    std::string name = "the test keyring";
    /// When set, every lookup fails with this reason (store unavailable).
    std::optional<std::string> failure;
    mutable std::vector<KeyringEntry> reads;

    void put(KeyringEntry entry, std::string secret) {
        items.emplace_back(std::move(entry), std::move(secret));
    }
    std::string_view description() const noexcept override { return name; }
    std::expected<std::optional<std::string>, std::string> read(
        const KeyringEntry& entry) const override {
        reads.push_back(entry);
        if (failure.has_value()) return std::unexpected(*failure);
        for (const auto& [key, secret] : items) {
            if (key == entry) return secret;
        }
        return std::nullopt;
    }
};

/// A minimal app: `<dir>/cred.txt` holding the access token, or a keyring
/// item per directory. Exercises the shared algorithm without a real format.
class TestStoredReader final : public StoredAppCredentialReader {
public:
    TestStoredReader(std::shared_ptr<const IKeyring> keyring, std::filesystem::path home)
        : StoredAppCredentialReader(std::move(keyring)), home_(std::move(home)) {}
    std::string_view app_name() const noexcept override { return "TestApp"; }

    static KeyringEntry entry_for(const std::filesystem::path& directory) {
        return KeyringEntry{.service = "test", .account = directory.filename().string()};
    }

protected:
    std::filesystem::path default_directory() const override { return home_; }
    std::string_view file_name() const noexcept override { return "cred.txt"; }
    std::optional<KeyringEntry> keyring_entry(const std::filesystem::path& directory) const override {
        return entry_for(directory);
    }
    AppCredential parse(std::string_view payload, std::string_view origin) const override {
        AppCredential credential;
        credential.token.access_token = std::string(payload);
        credential.origin = std::string(origin);
        return credential;
    }

private:
    std::filesystem::path home_;
};

void write_text(const std::filesystem::path& path, std::string_view text) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream(path) << text;
}

} // namespace

TEST_CASE("Stored app reader prefers the keyring and falls back to the file",
          "[oauth][import][keyring]") {
    TempDir dir;
    const std::filesystem::path home = std::filesystem::path(dir.path) / "home";
    write_text(home / "cred.txt", "from-file");
    auto keyring = std::make_shared<FakeKeyring>();
    const TestStoredReader reader(keyring, home);

    // Nothing in the keyring: the file.
    CHECK(reader.read("auto").token.access_token == "from-file");

    // A keyring item wins over the file, which apps write less often.
    keyring->put(TestStoredReader::entry_for(home), "from-keyring");
    const auto imported = reader.read("");
    CHECK(imported.token.access_token == "from-keyring");
    CHECK(imported.origin == "the test keyring (service=test, account=home)");

    // `keyring` and its alias `keychain` consult the keyring alone.
    CHECK(reader.read("KEYRING").token.access_token == "from-keyring");
    CHECK(reader.read("keychain").token.access_token == "from-keyring");

    // An explicit file is read as given, without touching the keyring.
    keyring->reads.clear();
    CHECK(reader.read((home / "cred.txt").string()).token.access_token == "from-file");
    CHECK(keyring->reads.empty());
}

TEST_CASE("Stored app reader treats a directory without the file as a keyring home",
          "[oauth][import][keyring]") {
    TempDir dir;
    const std::filesystem::path home = std::filesystem::path(dir.path) / "home";
    write_text(home / "cred.txt", "default-file");
    const std::filesystem::path other = std::filesystem::path(dir.path) / "other";
    std::filesystem::create_directories(other);
    auto keyring = std::make_shared<FakeKeyring>();
    const TestStoredReader reader(keyring, home);

    // No item for that directory (an app bundle, say): auto-detection.
    CHECK(reader.read(other.string()).token.access_token == "default-file");

    // An item kept for that directory is the one meant.
    keyring->put(TestStoredReader::entry_for(other), "other-keyring");
    CHECK(reader.read(other.string()).token.access_token == "other-keyring");
}

TEST_CASE("Stored app reader names every location it tried",
          "[oauth][import][keyring]") {
    TempDir dir;
    const std::filesystem::path home = std::filesystem::path(dir.path) / "home";
    auto keyring = std::make_shared<FakeKeyring>();
    const TestStoredReader reader(keyring, home);

    CHECK_THROWS_WITH(static_cast<void>(reader.read("auto")),
                      Catch::Matchers::ContainsSubstring("Found no TestApp credential") &&
                          Catch::Matchers::ContainsSubstring("account=home) holds no such item") &&
                          Catch::Matchers::ContainsSubstring("cred.txt does not exist"));

    // A keyring that cannot be consulted says why (here: helper not installed),
    // instead of claiming it holds nothing.
    keyring->failure = "secret-tool is not installed";
    CHECK_THROWS_WITH(static_cast<void>(reader.read("auto")),
                      Catch::Matchers::ContainsSubstring(
                          "could not be read: secret-tool is not installed"));
    CHECK_THROWS_WITH(static_cast<void>(reader.read("keyring")),
                      Catch::Matchers::ContainsSubstring("secret-tool is not installed"));

    // A platform without a keyring skips it in auto and refuses `keyring` plainly.
    keyring->failure.reset();
    keyring->name.clear();
    keyring->reads.clear();
    write_text(home / "cred.txt", "from-file");
    CHECK(reader.read("auto").token.access_token == "from-file");
    CHECK(keyring->reads.empty());
    CHECK_THROWS_WITH(static_cast<void>(reader.read("keyring")),
                      Catch::Matchers::ContainsSubstring("cannot read a keyring on this platform"));
}

TEST_CASE("The system keyring reports a missing item as absent, never as a secret",
          "[oauth][import][keyring]") {
    const auto keyring = system_keyring();
    const auto result = keyring->read(
        KeyringEntry{.service = "filo-test-no-such-service", .account = "filo-test-no-such-account"});
#if defined(__APPLE__)
    CHECK_FALSE(keyring->description().empty());
    REQUIRE(result.has_value());
    CHECK_FALSE(result->has_value());
#else
    // Linux CI may lack secret-tool or a session bus; then the reason is reported.
    if (result.has_value()) {
        CHECK_FALSE(result->has_value());
    } else {
        CHECK_FALSE(result.error().empty());
    }
#endif
}

// ── Antigravity app import (`--auth google --from …`) ───────────────────────

namespace {

[[nodiscard]] std::string base64url_segment(std::string_view text) {
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(text.data());
    return core::utils::Base64::encode_url(
        std::span<const std::uint8_t>(bytes, text.size()));
}

/// An unsigned JWT whose payload carries @p claims_json, shaped like an id_token.
[[nodiscard]] std::string fake_id_token(std::string_view claims_json) {
    return base64url_segment(R"({"alg":"none","typ":"JWT"})") + "."
        + base64url_segment(claims_json) + ".signature";
}

} // namespace

TEST_CASE("Antigravity import reads the app's nested credential document",
          "[oauth][antigravity][import]") {
    using namespace core::auth::antigravity;

    const std::string id_token = fake_id_token(
        R"({"aud":"client-from-aud","email":"user@example.com","sub":"1234"})");
    const std::string payload =
        R"({"auth_method":"consumer","id_token":")" + id_token +
        R"(","token":{"access_token":"at-1","refresh_token":"rt-1",)"
        R"("token_type":"Bearer","expires_in":3599,)"
        R"("expiry":"2026-10-27T09:55:12.100199+04:00"}})";

    const auto imported = parse_app_token(payload, "test-source");
    CHECK(imported.token.access_token == "at-1");
    CHECK(imported.token.refresh_token == "rt-1");
    // The client id comes from the id_token's `aud`: the app signs in with the
    // same client Filo authenticates as.
    CHECK(imported.token.client_id == "client-from-aud");
    CHECK(imported.token.email == "user@example.com");
    CHECK(imported.token.user_id == "1234");
    CHECK(imported.origin == "test-source");
    // 09:55:12+04:00 is 05:55:12Z, fractional seconds and zone offset included.
    CHECK(imported.token.expires_at == 1793080512);
}

TEST_CASE("Antigravity import accepts the keychain wrapper, a flat document and both zone signs",
          "[oauth][antigravity][import]") {
    using namespace core::auth::antigravity;

    const std::string flat =
        R"({"access_token":"at-2","refresh_token":"rt-2","expiry":"2026-10-27T05:55:12Z"})";
    CHECK(parse_app_token(flat, "flat").token.access_token == "at-2");
    CHECK(parse_app_token(flat, "flat").token.expires_at == 1793080512);

    // The keychain stores the same JSON behind a go-keyring base64 prefix.
    const std::string wrapped = "go-keyring-base64:" + core::utils::Base64::encode(flat);
    CHECK(parse_app_token(wrapped, "keychain").token.access_token == "at-2");
    CHECK(parse_app_token(wrapped, "keychain").token.expires_at == 1793080512);

    // A zone behind UTC moves the wall clock the other way.
    const std::string negative =
        R"({"access_token":"at-3","expiry":"2026-10-27T01:55:12-04:00"})";
    CHECK(parse_app_token(negative, "negative").token.expires_at == 1793080512);

    // An absent expiry is reported as unknown rather than guessed, so the import
    // renews the token instead of storing one it knows nothing about.
    CHECK(parse_app_token(R"({"access_token":"at-4"})", "none").token.expires_at == 0);
}

TEST_CASE("Antigravity import rejects a payload that is not a usable credential",
          "[oauth][antigravity][import]") {
    using namespace core::auth::antigravity;

    CHECK_THROWS_AS(static_cast<void>(parse_app_token("not json", "broken")), std::runtime_error);
    CHECK_THROWS_AS(static_cast<void>(parse_app_token("[]", "array")), std::runtime_error);
    CHECK_THROWS_AS(static_cast<void>(parse_app_token(R"({"refresh_token":"rt"})", "no-access")),
                    std::runtime_error);
    CHECK_THROWS_AS(
        static_cast<void>(parse_app_token("go-keyring-base64:!!!not base64!!!", "bad-keyring")),
        std::runtime_error);

    // The failure has to say what is missing and where it came from.
    std::string message;
    try {
        static_cast<void>(parse_app_token(R"({"refresh_token":"rt"})", "no-access"));
    } catch (const std::runtime_error& e) {
        message = e.what();
    }
    CHECK_THAT(message, Catch::Matchers::ContainsSubstring("access_token"));
    CHECK_THAT(message, Catch::Matchers::ContainsSubstring("no-access"));
}

TEST_CASE("Antigravity import resolves a file, its directory, and reports a missing path",
          "[oauth][antigravity][import]") {
    using namespace core::auth::antigravity;

    TempDir dir;
    const std::filesystem::path gemini_dir = std::filesystem::path(dir.path) / ".gemini";
    std::filesystem::create_directories(gemini_dir);
    const auto token_file = gemini_dir / "jetski-standalone-oauth-token";
    {
        std::ofstream out(token_file);
        out << R"({"token":{"access_token":"at-dir","refresh_token":"rt-dir"}})";
    }

    // A directory holding the file resolves to it, so `--from ~/.gemini` and
    // `--from <the file itself>` both work, without consulting the keyring.
    auto keyring = std::make_shared<FakeKeyring>();
    const AppCredentialReader reader(keyring);
    CHECK(reader.read(dir.path + "/.gemini").token.access_token == "at-dir");
    CHECK(reader.read(token_file.string()).token.access_token == "at-dir");
    CHECK(reader.read(token_file.string()).token.refresh_token == "rt-dir");
    CHECK_THAT(reader.read(token_file.string()).origin,
               Catch::Matchers::ContainsSubstring("jetski-standalone-oauth-token"));
    CHECK(keyring->reads.empty());

    const auto missing = std::filesystem::path(dir.path) / "nope.json";
    CHECK_THROWS_WITH(static_cast<void>(reader.read(missing.string())),
                      Catch::Matchers::ContainsSubstring("does not exist"));
}

TEST_CASE("Antigravity import reads go-keyring's item in either encoding",
          "[oauth][antigravity][import]") {
    using namespace core::auth::antigravity;

    const std::string document = R"({"token":{"access_token":"at-ring","refresh_token":"rt"}})";
    const KeyringEntry entry{.service = "gemini", .account = "antigravity"};
    for (const std::string& stored :
         {document, "go-keyring-base64:" + core::utils::Base64::encode(document)}) {
        auto keyring = std::make_shared<FakeKeyring>();
        keyring->put(entry, stored);
        const AppCredentialReader reader(keyring);
        const auto imported = reader.read("keyring");
        CHECK(imported.token.access_token == "at-ring");
        CHECK_THAT(imported.origin, Catch::Matchers::ContainsSubstring("account=antigravity"));
    }
}

// ── ChatGPT app import (`--auth openai --from …`) ───────────────────────────

namespace {

/// The app's auth.json around an access token whose payload is @p access_claims.
[[nodiscard]] std::string chatgpt_auth_json(std::string_view access_claims) {
    const std::string id_token = fake_id_token(
        R"({"email":"dev@example.com","sub":"user-1",)"
        R"("https://api.openai.com/auth":{"chatgpt_account_id":"acct-from-id"}})");
    return R"({"auth_mode":"chatgpt","OPENAI_API_KEY":null,"tokens":{"id_token":")" + id_token +
        R"(","access_token":")" + fake_id_token(access_claims) +
        R"(","refresh_token":"rt-chatgpt","account_id":"acct-1"},)"
        R"("last_refresh":"2026-10-27T05:07:19.011783Z"})";
}

} // namespace

TEST_CASE("ChatGPT import reads the app's auth.json through the OpenAI token parser",
          "[oauth][chatgpt][import]") {
    using namespace core::auth::chatgpt;

    const auto imported = parse_auth_file(
        chatgpt_auth_json(R"({"exp":1793080512,"client_id":"app_x"})"), "~/.codex/auth.json");
    CHECK(imported.origin == "~/.codex/auth.json");
    CHECK(imported.token.refresh_token == "rt-chatgpt");
    CHECK(imported.token.account_id == "acct-1");
    CHECK(imported.token.email == "dev@example.com");
    // The expiry is the access token's own `exp` claim.
    CHECK(imported.token.expires_at == 1793080512);

    // Without any `exp` the token must not be given a guessed lifetime: it counts
    // as expired, so the import renews it before storing it.
    const auto undated = parse_auth_file(chatgpt_auth_json(R"({"sub":"user-1"})"), "undated");
    CHECK_FALSE(undated.token.is_valid());
}

TEST_CASE("ChatGPT import refuses a file without a ChatGPT sign-in",
          "[oauth][chatgpt][import]") {
    using namespace core::auth::chatgpt;

    const auto message_of = [](std::string_view payload) {
        try {
            static_cast<void>(parse_auth_file(payload, "auth-src"));
        } catch (const std::runtime_error& e) {
            return std::string(e.what());
        }
        return std::string{};
    };

    // An API-key login is named as such, and the key itself never reaches the message.
    const std::string api_key_only =
        message_of(R"({"auth_mode":"apikey","OPENAI_API_KEY":"sk-secret-value","tokens":null})");
    CHECK_THAT(api_key_only, Catch::Matchers::ContainsSubstring("API key"));
    CHECK_THAT(api_key_only, !Catch::Matchers::ContainsSubstring("sk-secret-value"));

    CHECK_THAT(message_of(R"({"tokens":{"refresh_token":"rt"}})"),
               Catch::Matchers::ContainsSubstring("access_token"));
    CHECK_THAT(message_of("not json"), Catch::Matchers::ContainsSubstring("auth-src"));
}

TEST_CASE("ChatGPT import resolves a file, a CODEX_HOME directory, a bundle and auto",
          "[oauth][chatgpt][import]") {
    using namespace core::auth::chatgpt;

    TempDir dir;
    const std::filesystem::path home = std::filesystem::path(dir.path) / "codex-home";
    std::filesystem::create_directories(home);
    {
        std::ofstream out(home / "auth.json");
        out << chatgpt_auth_json(R"({"exp":1793080512})");
    }
    const std::filesystem::path bundle = std::filesystem::path(dir.path) / "ChatGPT.app";
    std::filesystem::create_directories(bundle / "Contents");

    ScopedEnvVar home_override("CODEX_HOME", home.string());
    CHECK(codex_home() == home);

    const AppCredentialReader reader(std::make_shared<FakeKeyring>());
    CHECK(reader.read(home.string()).token.refresh_token == "rt-chatgpt");
    CHECK(reader.read((home / "auth.json").string()).token.refresh_token == "rt-chatgpt");
    // A bundle holds no user credential, so it falls back to the app's own file.
    CHECK(reader.read(bundle.string()).token.refresh_token == "rt-chatgpt");
    CHECK(reader.read("auto").token.refresh_token == "rt-chatgpt");
    CHECK(reader.read("").token.refresh_token == "rt-chatgpt");

    CHECK_THROWS_WITH(static_cast<void>(reader.read((home / "nope.json").string())),
                      Catch::Matchers::ContainsSubstring("does not exist"));
    ScopedEnvVar empty_home("CODEX_HOME", (std::filesystem::path(dir.path) / "empty").string());
    CHECK_THROWS_WITH(static_cast<void>(reader.read("auto")),
                      Catch::Matchers::ContainsSubstring("Found no ChatGPT credential"));
}

TEST_CASE("ChatGPT import finds a Codex sign-in kept in the OS keyring",
          "[oauth][chatgpt][import]") {
    using namespace core::auth::chatgpt;

    // Codex's own derivation: "cli|" + the first 16 hex digits of SHA-256 over
    // the canonical CODEX_HOME (the path as given when it does not exist).
    CHECK(keyring_entry_for("/nonexistent/filo-codex-home") ==
          KeyringEntry{.service = "Codex Auth", .account = "cli|becf5b91c28184f7"});

    // In keyring mode Codex deletes auth.json, so the directory holds no file.
    TempDir dir;
    const std::filesystem::path home = std::filesystem::path(dir.path) / "codex-home";
    std::filesystem::create_directories(home);
    auto keyring = std::make_shared<FakeKeyring>();
    keyring->put(keyring_entry_for(home), chatgpt_auth_json(R"({"exp":1793080512})"));
    const AppCredentialReader reader(keyring);

    ScopedEnvVar elsewhere("CODEX_HOME", (std::filesystem::path(dir.path) / "other").string());
    // An explicit CODEX_HOME directory selects that home's keyring item.
    const auto imported = reader.read(home.string());
    CHECK(imported.token.refresh_token == "rt-chatgpt");
    CHECK_THAT(imported.origin, Catch::Matchers::ContainsSubstring("Codex Auth"));

    ScopedEnvVar this_home("CODEX_HOME", home.string());
    CHECK(reader.read("auto").token.refresh_token == "rt-chatgpt");
    CHECK(reader.read("keyring").token.refresh_token == "rt-chatgpt");
}

// ── Shared app-import pipeline ──────────────────────────────────────────────

namespace {

struct FixedAppReader final : IAppCredentialReader {
    OAuthToken token;
    std::string_view app_name() const noexcept override { return "TestApp"; }
    AppCredential read(std::string_view) const override {
        return AppCredential{.token = token, .origin = "test-origin"};
    }
};

struct ThrowingRefreshFlow final : StubFlow {
    OAuthToken refresh(std::string_view) override {
        ++refresh_calls;
        throw std::runtime_error("no client configured.");
    }
};

[[nodiscard]] AppCredentialImport make_import(OAuthToken token,
                                              std::shared_ptr<IOAuthFlow> flow) {
    auto reader = std::make_shared<FixedAppReader>();
    reader->token = std::move(token);
    return AppCredentialImport{
        .reader = std::move(reader), .flow = std::move(flow), .warnings = {"heads up"}};
}

} // namespace

TEST_CASE("App import stores a live token as-is and carries the provider's warnings",
          "[oauth][import]") {
    auto flow = std::make_shared<StubFlow>();
    auto store = std::make_shared<StubStore>();
    OAuthToken token = make_token(7200, "rt-app", "at-app");
    token.email = "who@example.com";

    const auto report = import_app_credential(make_import(token, flow), "auto", "key", store);
    CHECK(flow->refresh_calls == 0);
    REQUIRE(store->stored.has_value());
    CHECK(store->stored->access_token == "at-app");
    CHECK_FALSE(report.renewed);
    CHECK(report.app_name == "TestApp");
    CHECK(report.origin == "test-origin");
    CHECK(report.email == "who@example.com");
    CHECK(report.expires_at == token.expires_at);
    CHECK(report.warnings == std::vector<std::string>{"heads up"});
}

TEST_CASE("App import renews an expired token before storing it", "[oauth][import]") {
    auto flow = std::make_shared<StubFlow>();
    flow->refresh_result = make_token(3600, "", "at-renewed");
    auto store = std::make_shared<StubStore>();
    OAuthToken expired = make_token(-600, "rt-app", "at-stale");
    expired.email = "who@example.com";

    const auto report = import_app_credential(make_import(expired, flow), "auto", "key", store);
    CHECK(flow->refresh_calls == 1);
    CHECK(report.renewed);
    REQUIRE(store->stored.has_value());
    CHECK(store->stored->access_token == "at-renewed");
    // The renewal inherits what the refresh response left out.
    CHECK(store->stored->refresh_token == "rt-app");
    CHECK(store->stored->email == "who@example.com");
}

TEST_CASE("A failed app import leaves the stored session untouched", "[oauth][import]") {
    auto store = std::make_shared<StubStore>();
    store->stored = make_token(3600, "rt-mine", "at-mine");

    SECTION("expired without a refresh token") {
        auto flow = std::make_shared<StubFlow>();
        CHECK_THROWS_WITH(
            static_cast<void>(import_app_credential(
                make_import(make_token(-600, "", "at-stale"), flow), "auto", "key", store)),
            Catch::Matchers::ContainsSubstring("no refresh token"));
        CHECK(flow->refresh_calls == 0);
    }
    SECTION("renewal fails") {
        auto flow = std::make_shared<ThrowingRefreshFlow>();
        std::string message;
        try {
            static_cast<void>(import_app_credential(
                make_import(make_token(-600, "rt-app", "at-stale"), flow), "auto", "key", store));
        } catch (const std::runtime_error& e) {
            message = e.what();
        }
        CHECK_THAT(message, Catch::Matchers::ContainsSubstring("TestApp credential from test-origin"));
        CHECK_THAT(message, Catch::Matchers::ContainsSubstring("no client configured. Open"));
    }
    CHECK(store->save_calls == 0);
    CHECK(store->stored->access_token == "at-mine");
}

TEST_CASE("Only providers with an installed app accept --from", "[oauth][import]") {
    TempDir dir;
    const auto manager = AuthenticationManager::create_with_defaults(dir.path);
    std::string message;
    try {
        static_cast<void>(manager.import_from_app("claude", "auto"));
    } catch (const std::runtime_error& e) {
        message = e.what();
    }
    CHECK_THAT(message, Catch::Matchers::ContainsSubstring("--from supports: google, openai"));
    CHECK_THROWS_WITH(static_cast<void>(manager.import_from_app("nonexistent", "auto")),
                      Catch::Matchers::ContainsSubstring("Unknown provider"));
}

TEST_CASE("The app import report states origin, lifetime and warnings", "[oauth][import]") {
    std::ostringstream out;
    print_app_import_report(
        AppImportReport{.app_name = "ChatGPT", .origin = "~/.codex/auth.json",
                        .email = "dev@example.com", .renewed = false,
                        .expires_at = 1000 + 3 * 86400, .warnings = {"shared sign-in"}},
        1000, out);
    CHECK(out.str() ==
          "Imported the ChatGPT sign-in of dev@example.com from ~/.codex/auth.json.\n"
          "Its access token is valid for another 3 days.\n"
          "Warning: shared sign-in\n");
}
