#include "OidcOAuthFlow.hpp"
#include "OAuthErrors.hpp"

#include "AuthBrowserLauncher.hpp"
#include "OAuthPkce.hpp"
#include "core/logging/Logger.hpp"

#include <cpr/cpr.h>
#include <httplib.h>
#include <simdjson.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace core::auth {
namespace {

[[nodiscard]] std::int64_t now_unix_seconds() {
    return std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}

/// Heuristic for SSH / remote / container sessions where a localhost browser
/// callback is unreachable. Conservative: only triggers on clear SSH markers.
[[nodiscard]] bool appears_headless() noexcept {
    if (std::getenv("SSH_CONNECTION") != nullptr) return true;
    if (std::getenv("SSH_CLIENT") != nullptr) return true;
    return false;
}

[[nodiscard]] std::string endpoint(std::string_view issuer, std::string_view path) {
    std::string result(issuer);
    while (!result.empty() && result.back() == '/') result.pop_back();
    result += path;
    return result;
}

[[nodiscard]] cpr::Header issuer_headers(const OidcOAuthFlow::Client& client) {
    cpr::Header headers{{"Accept", "application/json"}};
    for (const auto& [name, value] : client.headers) headers[name] = value;
    return headers;
}

[[nodiscard]] cpr::Payload payload(
    std::initializer_list<cpr::Pair> fields,
    const OidcOAuthFlow::Parameters& extra = {}) {
    cpr::Payload result(fields);
    for (const auto& [name, value] : extra) result.Add(cpr::Pair{name, value});
    return result;
}

struct OAuthErrorResponse {
    std::string code;
    std::string description;

    [[nodiscard]] std::string message() const {
        if (!description.empty()) return description;
        return code;
    }
};

[[nodiscard]] OAuthErrorResponse parse_oauth_error(std::string_view body) {
    OAuthErrorResponse result;
    try {
        simdjson::dom::parser parser;
        simdjson::padded_string padded(body);
        simdjson::dom::element doc = parser.parse(padded);
        std::string_view value;
        if (doc["error"].get_string().get(value) == simdjson::SUCCESS) {
            result.code = std::string(value);
        }
        if (doc["error_description"].get_string().get(value) == simdjson::SUCCESS) {
            result.description = std::string(value);
        }
    } catch (...) {
    }
    if (result.code.empty() && result.description.empty()) {
        result.description = std::string(body);
    }
    return result;
}

} // namespace

OidcOAuthFlow::OidcOAuthFlow(Client client) : client_(std::move(client)) {}

std::string OidcOAuthFlow::join_scopes(const std::vector<std::string>& scopes) {
    std::string joined;
    for (std::size_t i = 0; i < scopes.size(); ++i) {
        if (i > 0) joined.push_back(' ');
        joined += scopes[i];
    }
    return joined;
}

OidcOAuthFlow::DiscoveryDocument OidcOAuthFlow::parse_discovery_response(
    std::string_view json, std::string_view vendor_name) {
    simdjson::dom::parser parser;
    simdjson::padded_string padded(json);
    simdjson::dom::element doc = parser.parse(padded);
    DiscoveryDocument discovery;
    std::string_view value;
    if (doc["authorization_endpoint"].get_string().get(value) == simdjson::SUCCESS) {
        discovery.authorization_endpoint = std::string(value);
    }
    if (doc["token_endpoint"].get_string().get(value) == simdjson::SUCCESS) {
        discovery.token_endpoint = std::string(value);
    }
    if (doc["revocation_endpoint"].get_string().get(value) == simdjson::SUCCESS) {
        discovery.revocation_endpoint = std::string(value);
    }
    if (doc["device_authorization_endpoint"].get_string().get(value) == simdjson::SUCCESS) {
        discovery.device_authorization_endpoint = std::string(value);
    }
    if (discovery.authorization_endpoint.empty() || discovery.token_endpoint.empty()) {
        throw std::runtime_error(
            std::string(vendor_name) + " OIDC discovery response is missing endpoints");
    }
    return discovery;
}

OidcOAuthFlow::DeviceAuthorization OidcOAuthFlow::parse_device_authorization_response(
    std::string_view json, std::string_view vendor_name) {
    simdjson::dom::parser parser;
    simdjson::padded_string padded(json);
    simdjson::dom::element doc = parser.parse(padded);
    DeviceAuthorization auth;
    std::string_view sv;
    std::int64_t iv = 0;
    if (doc["device_code"].get_string().get(sv) == simdjson::SUCCESS)
        auth.device_code = std::string(sv);
    if (doc["user_code"].get_string().get(sv) == simdjson::SUCCESS)
        auth.user_code = std::string(sv);
    if (doc["verification_uri"].get_string().get(sv) == simdjson::SUCCESS)
        auth.verification_uri = std::string(sv);
    if (doc["verification_uri_complete"].get_string().get(sv) == simdjson::SUCCESS)
        auth.verification_uri_complete = std::string(sv);
    if (doc["expires_in"].get_int64().get(iv) == simdjson::SUCCESS)
        auth.expires_in = static_cast<int>(iv);
    if (doc["interval"].get_int64().get(iv) == simdjson::SUCCESS)
        auth.interval = static_cast<int>(iv);
    if (auth.device_code.empty()) {
        throw std::runtime_error(
            std::string(vendor_name) + " device-authorization response is missing device_code");
    }
    return auth;
}

std::string OidcOAuthFlow::build_authorization_url(
    std::string_view authorization_endpoint,
    std::string_view client_id,
    std::string_view redirect_uri,
    const std::vector<std::string>& scopes,
    std::string_view state,
    std::string_view nonce,
    std::string_view code_challenge,
    const Parameters& extra_parameters) {
    std::string url = std::string(authorization_endpoint)
        + (authorization_endpoint.contains('?') ? "&" : "?") + "response_type=code"
        + "&client_id=" + oauth_pkce::url_encode(client_id)
        + "&redirect_uri=" + oauth_pkce::url_encode(redirect_uri)
        + "&scope=" + oauth_pkce::url_encode(join_scopes(scopes))
        + "&code_challenge=" + oauth_pkce::url_encode(code_challenge)
        + "&code_challenge_method=S256"
        + "&state=" + oauth_pkce::url_encode(state)
        + "&nonce=" + oauth_pkce::url_encode(nonce);
    for (const auto& [name, value] : extra_parameters) {
        url += "&" + oauth_pkce::url_encode(name) + "=" + oauth_pkce::url_encode(value);
    }
    return url;
}

OidcOAuthFlow::DiscoveryDocument OidcOAuthFlow::discover() const {
    const std::string url = endpoint(client_.issuer, "/.well-known/openid-configuration");
    const cpr::Response response = cpr::Get(
        cpr::Url{url}, issuer_headers(client_), cpr::Timeout{10000});
    if (response.status_code < 200 || response.status_code >= 300) {
        throw std::runtime_error(
            client_.vendor_name + " OIDC discovery failed ("
            + std::to_string(response.status_code) + ")");
    }
    return parse_discovery_response(response.text, client_.vendor_name);
}

OAuthToken OidcOAuthFlow::exchange_code(const DiscoveryDocument& discovery,
                                        std::string_view code,
                                        std::string_view redirect_uri,
                                        std::string_view verifier,
                                        std::string_view nonce) const {
    const auto request_time = now_unix_seconds();
    const cpr::Response response = cpr::Post(
        cpr::Url{discovery.token_endpoint},
        issuer_headers(client_),
        payload({
            {"grant_type", "authorization_code"},
            {"code", std::string(code)},
            {"redirect_uri", std::string(redirect_uri)},
            {"client_id", client_.client_id},
            {"code_verifier", std::string(verifier)},
        }),
        cpr::Timeout{15000});
    if (response.status_code < 200 || response.status_code >= 300) {
        throw std::runtime_error(
            client_.vendor_name + " token exchange failed ("
            + std::to_string(response.status_code) + "): "
            + parse_oauth_error(response.text).message());
    }
    return make_token(response.text, request_time, nonce);
}

OAuthToken OidcOAuthFlow::browser_login(const DiscoveryDocument& discovery) {
    std::mutex mutex;
    std::condition_variable signal;
    bool completed = false;
    std::string received_code;
    std::string received_state;
    std::string received_error;
    httplib::Server server;
    const std::string& product = client_.product_name;

    const auto callback = [&](const httplib::Request& request, httplib::Response& response) {
        std::lock_guard lock(mutex);
        received_code = request.get_param_value("code");
        received_state = request.get_param_value("state");
        received_error = request.get_param_value("error");
        if (!received_error.empty()) {
            const std::string description = request.get_param_value("error_description");
            if (!description.empty()) received_error += ": " + description;
            response.set_content(
                "<html><body><h2>" + product + " login failed</h2>"
                "<p>Return to Filo and try again.</p></body></html>",
                "text/html");
        } else {
            response.set_content(
                "<html><body><h2>" + product + " login successful</h2>"
                "<p>You can close this tab and return to Filo.</p></body></html>",
                "text/html");
        }
        completed = true;
        signal.notify_one();
    };
    server.Get("/callback", callback);

    int port = client_.redirect_port;
    if (port == 0) {
        port = server.bind_to_any_port("127.0.0.1");
    } else if (!server.bind_to_port("127.0.0.1", port)) {
        port = -1;
    }
    if (port <= 0) {
        if (!discovery.device_authorization_endpoint.empty()) {
            // Vibe's callback_bind_error fallback: the registration allows
            // one fixed port, so a busy one cannot move elsewhere.
            core::logging::info(
                "{}: the sign-in callback port {} is busy; using device-code login.",
                product, client_.redirect_port);
            return device_login(discovery);
        }
        throw std::runtime_error(
            "Unable to bind the " + client_.vendor_name + " OAuth callback server");
    }

    const std::string redirect_uri =
        "http://127.0.0.1:" + std::to_string(port) + "/callback";
    const std::string verifier = oauth_pkce::generate_code_verifier(43);
    const std::string challenge = oauth_pkce::compute_code_challenge(verifier);
    const std::string state = oauth_pkce::generate_correlation_token();
    const std::string nonce = oauth_pkce::generate_correlation_token();
    const std::string authorization_url = build_authorization_url(
        discovery.authorization_endpoint,
        client_.client_id,
        redirect_uri,
        client_.scopes,
        state,
        nonce,
        challenge,
        client_.authorization_parameters);

    std::thread server_thread([&server] { server.listen_after_bind(); });
    std::fprintf(stdout,
        "\nSigning in with %s...\n\nOpen this URL to sign in:\n  %s\n\n",
        product.c_str(), authorization_url.c_str());
    std::fflush(stdout);
    open_browser(authorization_url);

    {
        std::unique_lock lock(mutex);
        const bool callback_received = signal.wait_for(
            lock, std::chrono::minutes(10), [&completed] { return completed; });
        server.stop();
        lock.unlock();
        if (server_thread.joinable()) server_thread.join();
        if (!callback_received) {
            throw std::runtime_error(product + " login timed out after 10 minutes");
        }
    }
    if (!received_error.empty()) {
        throw std::runtime_error(product + " login failed: " + received_error);
    }
    if (received_state != state) {
        throw std::runtime_error(client_.vendor_name + " OAuth state mismatch");
    }
    if (received_code.empty()) {
        throw std::runtime_error(
            client_.vendor_name + " OAuth callback did not contain an authorization code");
    }
    return exchange_code(discovery, received_code, redirect_uri, verifier, nonce);
}

OidcOAuthFlow::DeviceAuthorization OidcOAuthFlow::request_device_authorization(
    const DiscoveryDocument& discovery) const {
    if (discovery.device_authorization_endpoint.empty()) {
        throw std::runtime_error(
            client_.vendor_name + " issuer does not advertise a device-authorization endpoint");
    }
    const cpr::Response response = cpr::Post(
        cpr::Url{discovery.device_authorization_endpoint},
        issuer_headers(client_),
        payload({
            {"client_id", client_.client_id},
            {"scope", join_scopes(client_.scopes)},
        }, client_.device_parameters),
        cpr::Timeout{15000});
    if (response.status_code < 200 || response.status_code >= 300) {
        throw std::runtime_error(
            client_.vendor_name + " device authorization failed ("
            + std::to_string(response.status_code) + "): "
            + parse_oauth_error(response.text).message());
    }
    return parse_device_authorization_response(response.text, client_.vendor_name);
}

OAuthToken OidcOAuthFlow::device_login(const DiscoveryDocument& discovery) {
    const DeviceAuthorization auth = request_device_authorization(discovery);

    const std::string verify_url = !auth.verification_uri_complete.empty()
        ? auth.verification_uri_complete
        : auth.verification_uri;
    std::fprintf(stdout,
        "\nSigning in with %s (device flow)...\n\n"
        "Open this URL and approve the request:\n  %s\n\n"
        "When prompted, enter the code:  %s\n\n",
        client_.product_name.c_str(),
        verify_url.c_str(),
        auth.user_code.c_str());
    std::fflush(stdout);

    int interval = std::max(auth.interval, 1);
    const auto deadline = std::chrono::steady_clock::now()
        + std::chrono::seconds(auth.expires_in > 0 ? auth.expires_in : 60 * interval);
    std::string last_error;
    while (std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::seconds(interval));
        if (std::chrono::steady_clock::now() >= deadline) break;
        const auto request_time = now_unix_seconds();
        const cpr::Response response = cpr::Post(
            cpr::Url{discovery.token_endpoint},
            issuer_headers(client_),
            payload({
                {"grant_type", "urn:ietf:params:oauth:grant-type:device_code"},
                {"device_code", auth.device_code},
                {"client_id", client_.client_id},
            }),
            cpr::Timeout{15000});
        if (response.status_code >= 200 && response.status_code < 300) {
            return make_token(response.text, request_time, {});
        }
        const OAuthErrorResponse error = parse_oauth_error(response.text);
        last_error = error.message();
        if (error.code == "expired_token") {
            throw std::runtime_error(
                client_.vendor_name + " device login code expired. Please try again.");
        }
        if (error.code == "access_denied") {
            throw std::runtime_error(client_.vendor_name + " device login was denied.");
        }
        if (error.code == "slow_down" || response.status_code == 429
            || response.status_code == 0) {
            // RFC 8628 §3.5: after slow_down or a connection timeout, every
            // later request waits five seconds longer.
            interval += 5;
            continue;
        }
        // A server error may pass; any other refusal (invalid_client, say)
        // will not, so it ends the wait now.
        if (response.status_code < 500 && error.code != "authorization_pending") {
            throw std::runtime_error(
                client_.vendor_name + " device login failed (" + std::to_string(response.status_code)
                + "): " + last_error);
        }
    }
    throw std::runtime_error(client_.vendor_name + " device login timed out: " + last_error);
}

OAuthToken OidcOAuthFlow::login() {
    const auto discovery = discover();
    const bool use_device = (client_.prefer_device_flow || appears_headless())
        && !discovery.device_authorization_endpoint.empty();
    if (use_device) {
        core::logging::info(
            "{}: using device-code login (headless/SSH session or explicit override).",
            client_.product_name);
        return complete_login(device_login(discovery));
    }
    return complete_login(browser_login(discovery));
}

OAuthToken OidcOAuthFlow::refresh(std::string_view refresh_token) {
    const auto discovery = discover();
    std::string last_error;
    for (int attempt = 0; attempt < 3; ++attempt) {
        const auto request_time = now_unix_seconds();
        const cpr::Response response = cpr::Post(
            cpr::Url{discovery.token_endpoint},
            issuer_headers(client_),
            payload({
                {"grant_type", "refresh_token"},
                {"refresh_token", std::string(refresh_token)},
                {"client_id", client_.client_id},
            }),
            cpr::Timeout{15000});
        if (response.status_code >= 200 && response.status_code < 300) {
            OAuthToken token = make_token(response.text, request_time, {});
            if (token.refresh_token.empty()) token.refresh_token = std::string(refresh_token);
            return token;
        }
        const OAuthErrorResponse error = parse_oauth_error(response.text);
        last_error = error.message();
        if (error.code == "invalid_grant") {
            throw OAuthRefreshRejected::by_provider(client_.product_name);
        }
        if (error.code == "invalid_client") break;
        if (attempt < 2) {
            std::this_thread::sleep_for(std::chrono::milliseconds(200 << attempt));
        }
    }
    throw std::runtime_error(client_.vendor_name + " token refresh failed: " + last_error);
}

void OidcOAuthFlow::revoke(const OAuthToken& token) {
    // RFC 7009 revocation, best effort: only attempted when the issuer
    // advertises a revocation endpoint in its OIDC discovery document.
    const bool use_refresh = token.has_refresh_token();
    const std::string& target = use_refresh ? token.refresh_token
                                            : token.access_token;
    if (target.empty()) return;

    const auto discovery = discover();
    if (discovery.revocation_endpoint.empty()) {
        core::logging::debug(
            "{} issuer does not advertise a revocation endpoint; "
            "clearing local credentials only.", client_.vendor_name);
        return;
    }

    const cpr::Response response = cpr::Post(
        cpr::Url{discovery.revocation_endpoint},
        issuer_headers(client_),
        payload({
            {"token", target},
            {"token_type_hint", use_refresh ? "refresh_token" : "access_token"},
            {"client_id", client_.client_id},
        }),
        cpr::Timeout{15000});
    if (response.status_code < 200 || response.status_code >= 300) {
        throw std::runtime_error(
            client_.vendor_name + " token revocation failed ("
            + std::to_string(response.status_code) + "): "
            + parse_oauth_error(response.text).message());
    }
}

} // namespace core::auth
