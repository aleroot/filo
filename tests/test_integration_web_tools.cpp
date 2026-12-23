#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <httplib.h>
#include <simdjson.h>

#include "core/config/ConfigManager.hpp"
#include "core/context/SessionContext.hpp"
#include "core/tools/WebAccess.hpp"
#include "core/tools/WebBackendAdapters.hpp"
#include "core/auth/ApiKeyCredentialSource.hpp"
#include "core/llm/HttpLLMProvider.hpp"
#include "core/llm/protocols/ClaudeProtocol.hpp"
#include "core/llm/protocols/GeminiProtocol.hpp"
#include "core/llm/ClaudeModelTraits.hpp"
#include "core/tools/WebFetchTool.hpp"
#include "core/tools/ReadTool.hpp"
#include "core/policy/PolicySnapshot.hpp"
#include "core/policy/PolicyRules.hpp"
#include "core/policy/ApprovalChannel.hpp"
#include <atomic>
#include "core/workspace/Workspace.hpp"
#include "TestSessionContext.hpp"

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

using namespace core::tools;

namespace {

class ScopedServerStop {
public:
    explicit ScopedServerStop(httplib::Server& server)
        : server_(server) {}

    ~ScopedServerStop() {
        server_.stop();
    }

private:
    httplib::Server& server_;
};

class ScopedConfigReload {
public:
    ~ScopedConfigReload() {
        core::config::ConfigManager::get_instance().load(std::filesystem::current_path());
    }
};

class ScopedEnvironment {
public:
    ScopedEnvironment(const char* name, const std::string& value) : name_(name) {
        if (const char* old = std::getenv(name)) previous_ = old;
        ::setenv(name, value.c_str(), 1);
    }
    ~ScopedEnvironment() {
        if (previous_) ::setenv(name_.c_str(), previous_->c_str(), 1);
        else ::unsetenv(name_.c_str());
    }
private:
    std::string name_;
    std::optional<std::string> previous_;
};

// A policy channel that answers from a test-supplied predicate.
class ApprovalChannelStub final : public core::policy::IApprovalChannel {
public:
    std::function<bool(const core::policy::ApprovalRequest&)> decide;
    core::policy::ApprovalOutcome request(
        const core::policy::ApprovalRequest& request) override {
        ++requests;
        if (!decide || !decide(request)) return core::policy::ApprovalOutcome::denied;
        return core::policy::ApprovalOutcome::approved_once;
    }
    int requests = 0;
};

// A rule that allows one destination for the built-in web tools.
core::policy::PolicyRule allow_host(std::string host, std::uint16_t port) {
    return core::policy::PolicyRule{
        .id = "allow-" + host + ":" + std::to_string(port),
        .effect = core::policy::Effect::allow,
        .principal = core::policy::PrincipalKind::web_tool,
        .operation = core::policy::OperationKind::read,
        .host = core::policy::HostPattern::parse(host).value(),
        .port = core::policy::PortRange::exact(port),
    };
}

std::shared_ptr<core::policy::PolicySnapshot> make_policy(
    std::vector<core::policy::PolicyRule> rules,
    core::policy::Effect default_effect) {
    return std::make_shared<core::policy::PolicySnapshot>(
        core::policy::PolicySet(std::move(rules), default_effect),
        std::make_shared<core::policy::GrantStore>());
}

[[nodiscard]] core::context::SessionContext make_tool_test_context(std::string session_id = {}) {
    core::config::ConfigManager::get_instance().load(std::filesystem::current_path());
    return test_support::make_workspace_session_context(
        core::context::SessionTransport::cli,
        std::move(session_id));
}

[[nodiscard]] std::string run_web_fetch_tool(
    WebFetchTool& tool,
    const std::string& json_args,
    const core::tools::ToolInvocationContext& invocation) {
    auto run = static_cast<std::string (WebFetchTool::*)(
        const std::string&,
        const core::tools::ToolInvocationContext&)>(&WebFetchTool::execute);
    return (tool.*run)(json_args, invocation);
}

} // namespace

TEST_CASE("Claude web search uses compatible tool choice and shared client headers",
          "[integration][web][claude][fable51]") {
    httplib::Server server;
    std::vector<httplib::Request> received;
    std::mutex mutex;
    server.Post("/v1/messages", [&](const httplib::Request& request, httplib::Response& response) {
        std::lock_guard lock(mutex);
        received.push_back(request);
        response.set_content(R"({"content":[
            {"type":"web_search_tool_result","content":[{"type":"web_search_result","title":"Reference","url":"https://example.com/reference"}]},
            {"type":"text","text":"Found a reference."}]})", "application/json");
    });
    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) SKIP("Local socket bind/listen is unavailable in this environment.");
    std::jthread server_thread([&server]() { server.listen_after_bind(); });
    ScopedServerStop stop_server(server);

    const auto backend = web::make_anthropic_web_search_backend();
    const std::vector<std::string> models{
        "fable", "claude-fable-5-1", "claude-mythos-5-1", "claude-fable-5", "sonnet[1m]",
        "claude-opus-5-5", "claude-opus-5", "claude-fable-5-2", "claude-opus-5-6"};
    for (const auto& model : models) {
        auto provider = std::make_shared<core::llm::HttpLLMProvider>(
            std::format("http://127.0.0.1:{}", port),
            core::auth::ApiKeyCredentialSource::as_bearer(
                "test-oauth-token", core::auth::BillingKind::Subscription),
            model, std::make_unique<core::llm::protocols::ClaudeProtocol>(),
            core::config::ApiType::Anthropic, "claude");
        const auto response = backend->search(web::SearchRequest{.query = "reference \"quoted\""},
            ToolInvocationContext{.session_context = test_support::make_workspace_session_context(),
                                  .model_name = model, .provider = std::move(provider)});
        INFO((response ? "success" : response.error()));
        REQUIRE(response.has_value());
        REQUIRE(response->results.size() == 1);
        CHECK(response->results[0].url == "https://example.com/reference");
    }
    std::lock_guard lock(mutex);
    REQUIRE(received.size() == models.size());
    for (std::size_t i = 0; i < received.size(); ++i) {
        CAPTURE(models[i]);
        const auto& actual = received[i];
        simdjson::dom::parser parser;
        const auto doc = parser.parse(actual.body);
        const auto choice = doc["tool_choice"]["type"].get_string().value();
        const bool expect_auto =
            core::llm::protocols::claude_wire_policy(models[i])
                .forced_tool_choice_rejected;
        CHECK(choice == (expect_auto ? "auto" : "tool"));
        if (expect_auto) CHECK(doc["tool_choice"]["name"].error() == simdjson::NO_SUCH_FIELD);
        CHECK_FALSE(actual.has_header("x-anthropic-billing-header"));
        CHECK(actual.get_header_value("x-claude-code-request-class") == "main");
        CHECK_THAT(actual.body, Catch::Matchers::ContainsSubstring("x-anthropic-billing-header: cc_version=2.1.353."));
        CHECK_THAT(actual.body, !Catch::Matchers::ContainsSubstring("cch=00000;"));
        CHECK_THAT(actual.get_header_value("anthropic-beta"), Catch::Matchers::ContainsSubstring("web-search-2025-03-05"));
        CHECK_THAT(actual.get_header_value("anthropic-beta"), Catch::Matchers::ContainsSubstring("oauth-2025-04-20"));
        CHECK(actual.get_header_value("Authorization") == "Bearer test-oauth-token");
        CHECK(actual.get_header_value("Accept") == "application/json");
        CHECK_THAT(std::string(doc["messages"].at(0)["content"].get_string().value()),
                   Catch::Matchers::ContainsSubstring("Call the web_search tool"));
        if (i == 0) CHECK(doc["model"].get_string().value() == "claude-fable-5-2");
        if (i == 4) {
            CHECK(doc["model"].get_string().value() == "claude-sonnet-5-6");
            CHECK_THAT(actual.get_header_value("anthropic-beta"), Catch::Matchers::ContainsSubstring("context-1m-2025-08-07"));
        }
    }
}

TEST_CASE("Gemini API web search grounds the session model with google_search",
          "[integration][web][gemini]") {
    httplib::Server server;
    std::vector<httplib::Request> received;
    std::mutex mutex;
    server.Post(R"(/v1beta/models/([^/]+))", [&](const httplib::Request& request,
                                                 httplib::Response& response) {
        std::lock_guard lock(mutex);
        received.push_back(request);
        if (request.path.find("gemma") != std::string::npos) {
            response.status = 400;
            response.set_content(
                R"({"error":{"code":400,"message":"Search Grounding is not supported.","status":"INVALID_ARGUMENT"}})",
                "application/json");
            return;
        }
        response.set_content(R"({"candidates":[{
            "content":{"role":"model","parts":[{"text":"Rust 1.100 is out."}]},
            "groundingMetadata":{
              "groundingChunks":[{"web":{"uri":"https://blog.rust-lang.org/a","title":"Rust Blog"}}],
              "groundingSupports":[{"segment":{"text":"Rust 1.100 is out"},"groundingChunkIndices":[0]}]}}]})",
            "application/json");
    });
    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) SKIP("Local socket bind/listen is unavailable in this environment.");
    std::jthread server_thread([&server]() { server.listen_after_bind(); });
    ScopedServerStop stop_server(server);

    const auto make_context = [&](std::string model, core::config::ApiType api_type,
                                  std::string base_url) {
        auto provider = std::make_shared<core::llm::HttpLLMProvider>(
            std::move(base_url),
            core::auth::ApiKeyCredentialSource::as_query_param("test-gemini-key"),
            model, std::make_unique<core::llm::protocols::GeminiProtocol>(),
            api_type, "gemini");
        return ToolInvocationContext{.session_context = test_support::make_workspace_session_context(),
                                     .model_name = std::move(model), .provider = std::move(provider)};
    };
    const std::string base_url = std::format("http://127.0.0.1:{}/", port);
    const auto backend = web::make_gemini_web_search_backend();
    CHECK(backend->supports(make_context("gemini-2.5-flash", core::config::ApiType::Gemini, base_url)));
    CHECK_FALSE(backend->supports(make_context("gpt-5", core::config::ApiType::OpenAI, base_url)));

    const auto response = backend->search(
        web::SearchRequest{.query = "rust release", .domains = {.blocked_domains = {"spam.example"}}},
        make_context("gemini-2.5-flash", core::config::ApiType::Gemini, base_url));
    INFO((response ? "success" : response.error()));
    REQUIRE(response.has_value());
    CHECK(response->backend == "gemini-google-search");
    CHECK(response->answer == "Rust 1.100 is out.");
    REQUIRE(response->results.size() == 1);
    CHECK(response->results[0].url == "https://blog.rust-lang.org/a");
    CHECK(response->results[0].snippet == "Rust 1.100 is out");

    const auto rejected = backend->search(
        web::SearchRequest{.query = "q"},
        make_context("gemma-4", core::config::ApiType::Gemini, base_url));
    REQUIRE_FALSE(rejected.has_value());
    CHECK_THAT(rejected.error(), Catch::Matchers::ContainsSubstring("HTTP 400 on gemma-4"));
    CHECK_THAT(rejected.error(), Catch::Matchers::ContainsSubstring("Search Grounding is not supported."));

    std::lock_guard lock(mutex);
    REQUIRE(received.size() == 2);
    const auto& actual = received[0];
    CHECK(actual.path == "/v1beta/models/gemini-2.5-flash:generateContent");
    CHECK(actual.get_header_value("x-goog-api-key") == "test-gemini-key");
    CHECK_FALSE(actual.has_param("key"));
    simdjson::dom::parser parser;
    const auto doc = parser.parse(actual.body);
    simdjson::dom::object search;
    CHECK(doc["tools"].at(0)["google_search"].get(search) == simdjson::SUCCESS);
    CHECK(doc["model"].error() == simdjson::NO_SUCH_FIELD);
    CHECK_THAT(std::string(doc["contents"].at(0)["parts"].at(0)["text"].get_string().value()),
               Catch::Matchers::ContainsSubstring("rust release -site:spam.example"));
}

TEST_CASE("Claude web search retries unforced when a model rejects forced tool choice",
          "[integration][web][claude]") {
    httplib::Server server;
    std::vector<std::string> choices;
    std::mutex mutex;
    server.Post("/v1/messages", [&](const httplib::Request& request, httplib::Response& response) {
        simdjson::dom::parser parser;
        const auto doc = parser.parse(request.body);
        const std::string choice(doc["tool_choice"]["type"].get_string().value());
        std::lock_guard lock(mutex);
        choices.push_back(choice);
        if (choice != "auto") {
            response.status = 400;
            response.set_content(R"({"type":"error","error":{"type":"invalid_request_error","message":"tool_choice: type \"tool\" and \"any\" are not supported for this model."}})", "application/json");
            return;
        }
        response.set_content(R"({"content":[
            {"type":"web_search_tool_result","content":[{"type":"web_search_result","title":"Reference","url":"https://example.com/reference"}]},
            {"type":"text","text":"Found a reference."}]})", "application/json");
    });
    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) SKIP("Local socket bind/listen is unavailable in this environment.");
    std::jthread server_thread([&server]() { server.listen_after_bind(); });
    ScopedServerStop stop_server(server);

    // A new major Filo has no policy for: it is forced first, then retried.
    const std::string model = "claude-opus-6";
    REQUIRE_FALSE(core::llm::protocols::claude_wire_policy(model).forced_tool_choice_rejected);
    auto provider = std::make_shared<core::llm::HttpLLMProvider>(
        std::format("http://127.0.0.1:{}", port),
        core::auth::ApiKeyCredentialSource::as_bearer(
            "test-oauth-token", core::auth::BillingKind::Subscription),
        model, std::make_unique<core::llm::protocols::ClaudeProtocol>(),
        core::config::ApiType::Anthropic, "claude");
    const auto backend = web::make_anthropic_web_search_backend();
    const auto response = backend->search(web::SearchRequest{.query = "reference"},
        ToolInvocationContext{.session_context = test_support::make_workspace_session_context(),
                              .model_name = model, .provider = std::move(provider)});
    INFO((response ? "success" : response.error()));
    REQUIRE(response.has_value());
    REQUIRE(response->results.size() == 1);
    std::lock_guard lock(mutex);
    CHECK(choices == std::vector<std::string>{"tool", "auto"});
}

TEST_CASE("Claude web search distinguishes missing search and tool errors from empty results",
          "[integration][web][claude][fable51]") {
    std::string response_body;
    std::string expected_error;
    SECTION("Model answered without invoking search") {
        response_body = R"({"content":[{"type":"text","text":"An answer from memory."}]})";
        expected_error = "did not complete a web search";
    }
    SECTION("Search tool returned an API error") {
        response_body = R"({"content":[{"type":"web_search_tool_result","content":{"type":"web_search_tool_result_error","error_code":"max_uses_exceeded"}}]})";
        expected_error = "max_uses_exceeded";
    }
    SECTION("A completed search found no matches") {
        response_body = R"({"content":[{"type":"web_search_tool_result","content":[]}]})";
    }
    httplib::Server server;
    server.Post("/v1/messages", [&](const httplib::Request&, httplib::Response& response) {
        response.set_content(response_body, "application/json");
    });
    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) SKIP("Local socket bind/listen is unavailable in this environment.");
    std::jthread server_thread([&server]() { server.listen_after_bind(); });
    ScopedServerStop stop_server(server);
    auto provider = std::make_shared<core::llm::HttpLLMProvider>(
        std::format("http://127.0.0.1:{}", port),
        core::auth::ApiKeyCredentialSource::as_custom_header("test-key", "x-api-key"),
        "claude-fable-5-1", std::make_unique<core::llm::protocols::ClaudeProtocol>(),
        core::config::ApiType::Anthropic, "claude");
    const auto response = web::make_anthropic_web_search_backend()->search(
        web::SearchRequest{.query = "a test query"},
        ToolInvocationContext{.session_context = test_support::make_workspace_session_context(),
                              .model_name = "claude-fable-5-1", .provider = std::move(provider)});
    if (expected_error.empty()) {
        REQUIRE(response.has_value());
        CHECK(response->results.empty());
    } else {
        REQUIRE_FALSE(response.has_value());
        CHECK_THAT(response.error(), Catch::Matchers::ContainsSubstring(expected_error));
    }
}

TEST_CASE("WebFetchTool validates redirected URLs against trusted URL policy",
          "[integration][tools][web]") {
    httplib::Server server;
    bool private_endpoint_hit = false;
    server.Get("/redirect", [](const httplib::Request&, httplib::Response& res) {
        res.status = 302;
        res.set_header("Location", "/private");
    });
    server.Get("/private", [&](const httplib::Request&, httplib::Response& res) {
        private_endpoint_hit = true;
        res.set_content("private data", "text/plain");
    });

    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) {
        SKIP("Local socket bind/listen is unavailable in this environment.");
    }
    std::jthread server_thread([&server]() {
        server.listen_after_bind();
    });
    ScopedServerStop stop_server(server);

    const auto stamp = std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count());
    const auto sandbox = std::filesystem::temp_directory_path()
        / ("filo_web_fetch_redirect_policy_" + stamp);
    const auto project = sandbox / "project";
    const auto config_path = project / ".filo" / "config.json";
    std::filesystem::create_directories(config_path.parent_path());

    const std::string trusted_url =
        std::format("http://127.0.0.1:{}/redirect", port);
    {
        std::ofstream config(config_path);
        config << std::format(R"({{
            "tools": {{
                "fetch_url": {{
                    "trusted_urls": ["{}"]
                }}
            }}
        }})", trusted_url);
    }

    auto& manager = core::config::ConfigManager::get_instance();
    manager.load(project);
    ScopedConfigReload restore_config;

    WebFetchTool tool;
    const auto res = run_web_fetch_tool(
        tool,
        std::format(R"({{"url":"{}"}})", trusted_url),
        core::tools::ToolInvocationContext{
            .session_context = test_support::make_session_context(
                core::workspace::WorkspaceSnapshot{
                    .primary = project,
                    .additional = {},
                    .enforce = false,
                    .version = 1,
                },
                core::context::SessionTransport::cli,
                "web-fetch-redirect-policy"),
        });

    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring("trusted_urls"));
    REQUIRE_FALSE(private_endpoint_hit);

    std::error_code ec;
    std::filesystem::remove_all(sandbox, ec);
}

TEST_CASE("direct web fetch enforces network policy before requests and redirects",
          "[integration][tools][web][policy]") {
    using namespace core::policy;
    httplib::Server first;
    httplib::Server second;
    std::atomic<int> first_hits{0};
    std::atomic<int> second_hits{0};
    const int first_port = first.bind_to_any_port("127.0.0.1");
    const int second_port = second.bind_to_any_port("127.0.0.1");
    if (first_port <= 0 || second_port <= 0)
        SKIP("Local socket bind/listen is unavailable in this environment.");
    first.Get("/redirect", [&](const httplib::Request&, httplib::Response& response) {
        ++first_hits;
        response.status = 302;
        response.set_header("Location", std::format("http://127.0.0.1:{}/target", second_port));
    });
    second.Get("/target", [&](const httplib::Request&, httplib::Response& response) {
        ++second_hits;
        response.set_content("ok", "text/plain");
    });
    std::jthread first_thread([&] { first.listen_after_bind(); });
    std::jthread second_thread([&] { second.listen_after_bind(); });
    ScopedServerStop stop_first(first);
    ScopedServerStop stop_second(second);

    const auto backend = web::make_direct_web_fetch_backend();
    const auto url = std::format("http://127.0.0.1:{}/redirect", first_port);
    auto invocation = ToolInvocationContext{.session_context = make_tool_test_context()};

    // No channel means no decision can be made, so an asked request is denied.
    invocation.policy = std::make_shared<PolicySnapshot>(
        PolicySet({}, Effect::ask), std::make_shared<GrantStore>());
    auto response = backend->fetch(web::FetchRequest{.url = url}, invocation);
    REQUIRE_FALSE(response);
    CHECK(first_hits == 0);

    std::vector<std::uint16_t> prompted_ports;
    auto channel = std::make_shared<ApprovalChannelStub>();
    channel->decide = [&](const ApprovalRequest& actual) {
        CHECK(actual.action.flow == DataFlow::bidirectional);
        prompted_ports.push_back(actual.resource.port);
        return actual.resource.port == first_port;
    };
    invocation.policy = std::make_shared<PolicySnapshot>(
        PolicySet({}, Effect::ask), std::make_shared<GrantStore>(), channel);
    response = backend->fetch(web::FetchRequest{.url = url}, invocation);
    REQUIRE_FALSE(response);
    REQUIRE(prompted_ports.size() == 2);
    CHECK(prompted_ports[0] == first_port);
    CHECK(prompted_ports[1] == second_port);
    CHECK(first_hits == 1);
    CHECK(second_hits == 0);

    // Even a GET can send data in its URL, so an inbound-only allow must
    // not authorize it.
    auto inbound_only = allow_host("127.0.0.1", first_port);
    inbound_only.flow = DataFlow::inbound;
    invocation.policy = make_policy({inbound_only}, Effect::deny);
    response = backend->fetch(web::FetchRequest{.url = url}, invocation);
    REQUIRE_FALSE(response);
    CHECK(first_hits == 1);

    // Approval of a hostname does not authorize a private IP it resolves to.
    invocation.policy = make_policy({}, Effect::ask);
    response = backend->fetch(web::FetchRequest{
        .url = std::format("http://localhost:{}/redirect", first_port)}, invocation);
    REQUIRE_FALSE(response);
    CHECK(first_hits == 1);

    // A rule that names the address itself authorizes the connection.
    invocation.policy = make_policy({allow_host("127.0.0.1", first_port)}, Effect::ask);
    response = backend->fetch(web::FetchRequest{.url = url}, invocation);
    REQUIRE_FALSE(response);
    CHECK(first_hits == 2);
    CHECK(second_hits == 0);

    invocation.policy = make_policy({allow_host("127.0.0.1", first_port),
                                     allow_host("127.0.0.1", second_port)}, Effect::ask);
    response = backend->fetch(web::FetchRequest{.url = url}, invocation);
    REQUIRE(response);
    CHECK(response->text == "ok");
    CHECK(second_hits == 1);
}

TEST_CASE("web fetch policy treats its URL as outbound data", "[policy][network]") {
    using namespace core::policy;
    auto channel = std::make_shared<ApprovalChannelStub>();
    bool asked = false;
    channel->decide = [&](const ApprovalRequest& request) {
        asked = true;
        CHECK(request.action.operation == OperationKind::read);
        CHECK(request.action.flow == DataFlow::bidirectional);
        return false;
    };
    auto invocation = ToolInvocationContext{.session_context = make_tool_test_context()};
    invocation.policy = std::make_shared<PolicySnapshot>(
        PolicySet({}, Effect::ask), std::make_shared<GrantStore>(), channel);
    const auto backend = web::make_direct_web_fetch_backend();
    const auto response = backend->fetch(
        web::FetchRequest{.url = "https://example.com/?data=secret"}, invocation);
    CHECK_FALSE(response);
    CHECK(asked);
}

TEST_CASE("web access refuses fetch backends without policy enforcement", "[integration][web][policy]") {
    class UnmediatedBackend final : public web::IWebFetchBackend {
    public:
        mutable bool called = false;
        std::string_view name() const noexcept override { return "unmediated"; }
        bool supports(const ToolInvocationContext&) const override { return true; }
        std::expected<web::FetchResponse, std::string> fetch(
            const web::FetchRequest&, const ToolInvocationContext&) const override {
            called = true;
            return web::FetchResponse{};
        }
    };
    auto backend = std::make_shared<UnmediatedBackend>();
    web::WebAccess access({}, {backend});
    auto invocation = ToolInvocationContext{.session_context = make_tool_test_context()};
    invocation.policy = std::make_shared<core::policy::PolicySnapshot>(
        core::policy::PolicySet({}, core::policy::Effect::ask),
        std::make_shared<core::policy::GrantStore>());
    const auto result = access.fetch(web::FetchRequest{.url = "https://example.com/"}, invocation);
    CHECK_FALSE(result);
    CHECK_FALSE(backend->called);
}

TEST_CASE("network-protected fetch ignores ambient proxy configuration", "[integration][web][policy]") {
    using namespace core::policy;
    httplib::Server origin;
    httplib::Server proxy;
    std::atomic<int> origin_hits{0};
    std::atomic<int> proxy_hits{0};
    origin.Get("/target", [&](const auto&, auto& response) {
        ++origin_hits;
        response.set_content("direct", "text/plain");
    });
    proxy.Get(".*", [&](const auto&, auto& response) {
        ++proxy_hits;
        response.set_content("proxy", "text/plain");
    });
    const int origin_port = origin.bind_to_any_port("127.0.0.1");
    const int proxy_port = proxy.bind_to_any_port("127.0.0.1");
    if (origin_port <= 0 || proxy_port <= 0)
        SKIP("Local socket bind/listen is unavailable in this environment.");
    std::jthread origin_thread([&] { origin.listen_after_bind(); });
    std::jthread proxy_thread([&] { proxy.listen_after_bind(); });
    ScopedServerStop stop_origin(origin);
    ScopedServerStop stop_proxy(proxy);
    ScopedEnvironment proxy_setting("http_proxy", std::format("http://127.0.0.1:{}", proxy_port));
    ScopedEnvironment no_proxy("no_proxy", "");
    ScopedEnvironment no_proxy_upper("NO_PROXY", "");

    auto invocation = ToolInvocationContext{.session_context = make_tool_test_context()};
    invocation.policy = make_policy({allow_host("127.0.0.1", origin_port)}, Effect::ask);
    const auto result = web::make_direct_web_fetch_backend()->fetch(
        web::FetchRequest{.url = std::format("http://127.0.0.1:{}/target", origin_port)}, invocation);
    REQUIRE(result);
    CHECK(result->text == "direct");
    CHECK(origin_hits == 1);
    CHECK(proxy_hits == 0);
}

TEST_CASE("WebFetchTool returns a usable truncated result for oversized responses",
          "[integration][tools][web]") {
    httplib::Server server;
    server.Get("/large", [](const httplib::Request&, httplib::Response& res) {
        res.set_content(std::string(2 * 1024 * 1024 + 4096, 'x'), "text/plain");
    });

    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) {
        SKIP("Local socket bind/listen is unavailable in this environment.");
    }
    std::jthread server_thread([&server]() {
        server.listen_after_bind();
    });
    ScopedServerStop stop_server(server);

    WebFetchTool tool;
    const auto res = run_web_fetch_tool(
        tool,
        std::format(
            R"({{"url":"http://127.0.0.1:{}/large"}})",
            port),
        core::tools::ToolInvocationContext{
            .session_context = make_tool_test_context("web-fetch-max-bytes"),
        });

    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring(R"("truncated":true)"));
    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring(R"("content":")"));
    REQUIRE_FALSE(res.find(R"("error":)") != std::string::npos);
    REQUIRE(res.size() < 128 * 1024);
}

TEST_CASE("WebFetchTool ignores legacy max_bytes arguments", "[integration][tools][web]") {
    httplib::Server server;
    server.Get("/small", [](const httplib::Request&, httplib::Response& res) {
        res.set_content(std::string(4096, 'x'), "text/plain");
    });

    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) {
        SKIP("Local socket bind/listen is unavailable in this environment.");
    }
    std::jthread server_thread([&server]() {
        server.listen_after_bind();
    });
    ScopedServerStop stop_server(server);

    WebFetchTool tool;
    const auto res = run_web_fetch_tool(
        tool,
        std::format(
            R"({{"url":"http://127.0.0.1:{}/small","max_bytes":1024}})",
            port),
        core::tools::ToolInvocationContext{
            .session_context = make_tool_test_context("web-fetch-legacy-max-bytes"),
        });

    REQUIRE_THAT(res, Catch::Matchers::ContainsSubstring(R"("truncated":false)"));
    REQUIRE_FALSE(res.find(R"("error":)") != std::string::npos);
}

TEST_CASE("Web fetch output truncation preserves UTF-8 boundaries", "[integration][tools][web]") {
    core::tools::web::FetchResponse response{
        .text = std::string(64 * 1024 - 1, 'x') + "\xE2\x82\xACsuffix",
    };

    const auto json = core::tools::web::fetch_response_to_json(response);

    REQUIRE_THAT(json, Catch::Matchers::ContainsSubstring(R"("truncated":true)"));
    REQUIRE_FALSE(json.find("\xE2\x82\xAC") != std::string::npos);
}

TEST_CASE("Web response JSON repairs malformed external bytes",
          "[integration][tools][web][utf8]") {
    core::tools::web::FetchResponse response{
        .final_url = "https://example.com",
        .content_type = "text/plain",
        .title = std::string("bad ") + "\xc2" + " title",
        .text = std::string("bad ") + "\xc2" + " content",
        .status_code = 200,
    };

    const auto json = core::tools::web::fetch_response_to_json(response);

    REQUIRE(simdjson::validate_utf8(json));
    REQUIRE_THAT(json, Catch::Matchers::ContainsSubstring(R"(bad \ufffd title)"));
    REQUIRE_THAT(json, Catch::Matchers::ContainsSubstring(R"(bad \ufffd content)"));
}

TEST_CASE("Unified read preserves HTTP source lines and blocks redirects outside read policy",
          "[integration][tools][web][read]") {
    httplib::Server server;
    std::atomic<bool> private_hit = false;
    server.Get("/source", [](const httplib::Request&, httplib::Response& response) {
        response.set_content("alpha\r\n  beta\n", "text/plain");
    });
    server.Get("/redirect", [](const httplib::Request&, httplib::Response& response) {
        response.set_redirect("/private");
    });
    server.Get("/private", [&](const httplib::Request&, httplib::Response& response) {
        private_hit = true;
        response.set_content("private", "text/plain");
    });
    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) SKIP("Local socket bind/listen is unavailable in this environment.");
    std::jthread thread([&] { server.listen_after_bind(); });
    ScopedServerStop stop(server);
    const auto project = std::filesystem::temp_directory_path()
        / ("filo-unified-http-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(project / ".filo");
    struct Cleanup { std::filesystem::path path; ~Cleanup() { std::error_code ec; std::filesystem::remove_all(path, ec); } } cleanup{project};
    const auto base = std::format("http://127.0.0.1:{}", port);
    {
        std::ofstream config(project / ".filo/config.json");
        config << std::format(R"({{"tools":{{"read":{{"trusted_urls":["{}/source","{}/redirect"]}},"fetch_url":{{"trusted_urls":["{}"]}}}}}})", base, base, base);
    }
    core::config::ConfigManager::get_instance().load(project);
    ScopedConfigReload restore;
    ReadTool tool;
    const auto context = test_support::make_session_context({.primary = project, .enforce = true});
    auto result = tool.execute(std::format(R"({{"path":"{}/source","offset_line":2,"limit_lines":1}})", base), context);
    simdjson::dom::parser parser;
    REQUIRE(parser.parse(result).value()["content"].get_string().value() == "  beta\n");
    result = tool.execute(std::format(R"({{"path":"{}/redirect"}})", base), context);
    CHECK_THAT(result, Catch::Matchers::ContainsSubstring("trusted_urls"));
    CHECK_FALSE(private_hit.load());
}
