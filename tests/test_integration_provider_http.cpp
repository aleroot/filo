#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <httplib.h>
#include <simdjson.h>

#include "TestSessionContext.hpp"
#include "core/agent/Agent.hpp"
#include "core/auth/ApiKeyCredentialSource.hpp"
#include "core/auth/ClaudeOAuthFlow.hpp"
#include "core/auth/KimiOAuthFlow.hpp"
#include "core/auth/OAuthErrors.hpp"
#include "core/llm/HttpLLMProvider.hpp"
#include "core/llm/LLMProvider.hpp"
#include "core/llm/Models.hpp"
#include "core/llm/ProviderFactory.hpp"
#include "core/llm/ToolCallAssembly.hpp"
#include "core/llm/transport/CurlWebSocketTransport.hpp"
#include "core/llm/transport/ProviderEgress.hpp"
#include "core/llm/transport/StreamResilience.hpp"
#include "core/llm/protocols/DashScopeProtocol.hpp"
#include "core/llm/protocols/ClaudeProtocol.hpp"
#include "core/llm/protocols/GeminiCodeAssistProtocol.hpp"
#include "core/llm/protocols/GeminiProtocol.hpp"
#include "core/llm/protocols/OllamaProtocol.hpp"
#include "core/llm/protocols/GrokProtocol.hpp"
#include "core/llm/protocols/KimiProtocol.hpp"
#include "core/llm/protocols/MiniMaxProtocol.hpp"
#include "core/llm/providers/MiniMaxProvider.hpp"
#include "core/llm/protocols/OpenAIProtocol.hpp"
#include "core/llm/protocols/OpenAIResponsesProtocol.hpp"
#include "core/llm/protocols/ZaiProtocol.hpp"
#include "core/tools/ToolManager.hpp"
#include "core/net/EgressScope.hpp"
#include "core/policy/PolicyRules.hpp"
#include "core/policy/PolicySnapshot.hpp"
#include "core/utils/Gzip.hpp"

#include <atomic>
#include <chrono>
#include <filesystem>
#include <format>
#include <functional>
#include <optional>
#include <fstream>
#include <future>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace core::llm;
using namespace core::llm::protocols;

namespace {

class ReauthenticationCredentialSource final
    : public core::auth::ICredentialSource {
public:
    core::auth::AuthInfo get_auth() override {
        throw core::auth::ReauthenticationRequired(
            "claude",
            "Claude rejected the saved refresh token. Sign in again to continue.");
    }

};

class RetryableServerErrorProtocol final : public OpenAIProtocol {
public:
    core::llm::transport::RetryPolicy stream_retry_policy() const noexcept override {
        return {.initial_backoff = std::chrono::milliseconds(1),
            .minimum_delay = std::chrono::milliseconds(0), .jitter_ratio = 0};
    }

    [[nodiscard]] std::string_view name() const noexcept override {
        return "retryable_test";
    }

    [[nodiscard]] std::unique_ptr<ApiProtocolBase> clone() const override {
        return std::make_unique<RetryableServerErrorProtocol>(*this);
    }

    [[nodiscard]] bool is_retryable(
        const HttpResponse& response) const noexcept override {
        return response.status_code == 500;
    }
};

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

void wait_until_running(httplib::Server& server) {
    for (int i = 0; i < 50 && !server.is_running(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    REQUIRE(server.is_running());
}

std::filesystem::path make_temp_dir(const std::string& label) {
    const auto path = std::filesystem::temp_directory_path()
        / (label + "_" + core::auth::KimiOAuthFlow::generateDeviceId());
    std::filesystem::create_directories(path);
    return path;
}

ChatRequest make_claude_request(std::string model = "claude-sonnet-4-6",
                                std::string user_text = "Hello") {
    ChatRequest req;
    req.model = std::move(model);
    req.stream = true;
    req.messages.push_back(Message{.role = "user", .content = std::move(user_text)});
    return req;
}

int bind_to_first_available_port(httplib::Server& server, int begin, int end) {
    for (int candidate = begin; candidate < end; ++candidate) {
        if (server.bind_to_port("127.0.0.1", candidate)) {
            return candidate;
        }
    }
    return -1;
}

} // namespace

TEST_CASE("Qwen Token Plan completes a streamed HTTP tool round trip",
          "[integration][http][qwen][tools]") {
    httplib::Server server;
    std::vector<httplib::Request> received;
    std::mutex received_mutex;
    server.Post("/compatible-mode/v1/chat/completions",
                [&](const httplib::Request& request, httplib::Response& response) {
        std::lock_guard lock(received_mutex);
        received.push_back(request);
        const std::string body = received.size() == 1
            ? "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"Inspect the file.\"}}]}\r\n\r\n"
              "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_read\",\"type\":\"function\",\"function\":{\"name\":\"read\",\"arguments\":\"{\\\"path\\\":\"}}]}}]}\r\n\r\n"
              "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"README.md\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\r\n\r\n"
              "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":120,\"completion_tokens\":24,\"prompt_tokens_details\":{\"cached_tokens\":100},\"completion_tokens_details\":{\"reasoning_tokens\":8}}}\r\n\r\n"
              "data: [DONE]\r\n\r\n"
            : "data: {\"choices\":[{\"delta\":{\"content\":\"Verified.\"},\"finish_reason\":\"stop\"}]}\n\n"
              "data: [DONE]\n\n";
        // Fragment SSE envelopes and tool argument JSON across network writes.
        response.set_chunked_content_provider("text/event-stream",
            [body](std::size_t offset, httplib::DataSink& sink) {
                const auto size = std::min(std::size_t{17}, body.size() - offset);
                if (!sink.write(body.data() + offset, size)) return false;
                if (offset + size == body.size()) sink.done();
                return true;
            });
    });
    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) SKIP("Local socket bind/listen is unavailable in this environment.");
    std::jthread server_thread([&server]() { server.listen_after_bind(); });
    ScopedServerStop stop_server(server);
    wait_until_running(server);

    core::config::ProviderConfig config;
    config.api_key = "test-token-plan-key";
    config.base_url = std::format("http://127.0.0.1:{}/compatible-mode/v1", port);
    config.model = "qwen3.8-max";
    auto provider = ProviderFactory::create_provider("qwen-token-plan", config);
    REQUIRE(provider);
    CHECK_FALSE(provider->should_estimate_cost());
    ChatRequest request;
    request.model = config.model;
    request.stream = true;
    request.effort = "max";
    request.session_id = "qwen-parity-session";
    request.transport_turn_id = "qwen-parity-turn";
    request.messages = {Message{.role = "system", .content = "Inspect requested files."},
                        Message{.role = "user", .content = "Read README.md"}};
    Tool tool;
    tool.function.name = "read";
    tool.function.description = "Read a file";
    tool.function.input_schema = R"({"type":"object","properties":{"path":{"type":"string"}},"required":["path"]})";
    request.tools.push_back(tool);

    Message assistant;
    assistant.role = "assistant";
    ToolCall call;
    bool had_error = false;
    provider->stream_response(request, [&](const StreamChunk& chunk) {
        had_error |= chunk.is_error;
        assistant.reasoning_content += chunk.reasoning_content;
        if (!chunk.reasoning_protocol.empty()) assistant.reasoning_protocol = chunk.reasoning_protocol;
        for (const auto& delta : chunk.tools) {
            if (!delta.id.empty()) call.id = delta.id;
            call.function.name += delta.function.name;
            call.function.arguments += delta.function.arguments;
        }
    });
    REQUIRE_FALSE(had_error);
    REQUIRE(call.id == "call_read");
    REQUIRE(call.function.name == "read");
    REQUIRE(call.function.arguments == R"({"path":"README.md"})");
    REQUIRE(assistant.reasoning_content == "Inspect the file.");
    CHECK(assistant.reasoning_protocol == "dashscope");
    const auto usage = provider->get_last_usage();
    CHECK(usage.prompt_tokens == 120);
    CHECK(usage.completion_tokens == 24);
    CHECK(usage.cached_prompt_tokens == 100);
    CHECK(usage.reasoning_tokens == 8);
    assistant.tool_calls.push_back(call);
    request.messages.push_back(assistant);
    request.messages.push_back(Message{
        .role = "tool", .content = "# Filo", .tool_call_id = call.id});
    std::string answer;
    provider->stream_response(request, [&](const StreamChunk& chunk) {
        had_error |= chunk.is_error;
        answer += chunk.content;
    });
    CHECK_FALSE(had_error);
    CHECK(answer == "Verified.");

    std::lock_guard lock(received_mutex);
    REQUIRE(received.size() == 2);
    for (const auto& wire : received) {
        CHECK(wire.get_header_value("Authorization") == "Bearer test-token-plan-key");
        CHECK(wire.get_header_value("X-DashScope-CacheControl") == "enable");
        CHECK(wire.get_header_value("X-DashScope-AuthType") == "openai");
        simdjson::dom::parser parser;
        const auto body = parser.parse(wire.body);
        CHECK(std::string_view(body["reasoning_effort"]) == "xhigh");
        CHECK(bool(body["stream_options"]["include_usage"]));
        CHECK(std::string_view(body["metadata"]["sessionId"]) == request.session_id);
        CHECK(std::string_view(body["tools"].at(0)["cache_control"]["type"]) == "ephemeral");
    }
    CHECK_THAT(received.back().body, Catch::Matchers::ContainsSubstring(
        R"("reasoning_content":"Inspect the file.")"));
    CHECK_THAT(received.back().body, Catch::Matchers::ContainsSubstring(
        R"("tool_call_id":"call_read")"));
}

TEST_CASE("MiMo Token Plan completes a streamed HTTP tool round trip",
          "[integration][http][mimo][tools]") {
    httplib::Server server;
    std::vector<httplib::Request> received;
    std::mutex received_mutex;
    server.Post("/v1/chat/completions",
                [&](const httplib::Request& request, httplib::Response& response) {
        std::lock_guard lock(received_mutex);
        received.push_back(request);
        // Turn 1 replays the stream shape Xiaomi patched their SDK for:
        // reasoning first, then a tool call whose arguments stream before any
        // id or name arrives, and the usage frame the include_usage opt-in
        // requests.
        const std::string body = received.size() == 1
            ? "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"Inspect the file.\"}}]}\r\n\r\n"
              "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"{\\\"pa\"}}]}}]}\r\n\r\n"
              "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_read\",\"type\":\"function\",\"function\":{\"name\":\"read\",\"arguments\":\"th\\\":\\\"README.md\\\"}\"}}]}}]}\r\n\r\n"
              "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\r\n\r\n"
              "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":120,\"completion_tokens\":24,\"completion_tokens_details\":{\"reasoning_tokens\":8}}}\r\n\r\n"
              "data: [DONE]\r\n\r\n"
            : "data: {\"choices\":[{\"delta\":{\"content\":\"Verified.\"},\"finish_reason\":\"stop\"}]}\n\n"
              "data: [DONE]\n\n";
        response.set_chunked_content_provider("text/event-stream",
            [body](std::size_t offset, httplib::DataSink& sink) {
                const auto size = std::min(std::size_t{13}, body.size() - offset);
                if (!sink.write(body.data() + offset, size)) return false;
                if (offset + size == body.size()) sink.done();
                return true;
            });
    });
    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) SKIP("Local socket bind/listen is unavailable in this environment.");
    std::jthread server_thread([&server]() { server.listen_after_bind(); });
    ScopedServerStop stop_server(server);
    wait_until_running(server);

    core::config::ProviderConfig config;
    config.api_key = "test-mimo-plan-key";
    config.base_url = std::format("http://127.0.0.1:{}/v1", port);
    config.model = "mimo-v2.6-pro";
    auto provider = ProviderFactory::create_provider("mimo-token-plan", config);
    REQUIRE(provider);
    CHECK_FALSE(provider->should_estimate_cost());
    ChatRequest request;
    request.model = config.model;
    request.stream = true;
    request.messages = {Message{.role = "system", .content = "Inspect requested files."},
                        Message{.role = "user", .content = "Read README.md"}};
    Tool tool;
    tool.function.name = "read";
    tool.function.description = "Read a file";
    tool.function.input_schema = R"({"type":"object","properties":{"path":{"type":"string"}},"required":["path"]})";
    request.tools.push_back(tool);

    Message assistant;
    assistant.role = "assistant";
    ToolCall call;
    bool had_error = false;
    provider->stream_response(request, [&](const StreamChunk& chunk) {
        had_error |= chunk.is_error;
        assistant.reasoning_content += chunk.reasoning_content;
        if (!chunk.reasoning_protocol.empty()) assistant.reasoning_protocol = chunk.reasoning_protocol;
        for (const auto& delta : chunk.tools) {
            merge_tool_call_fragment(assistant.tool_calls, delta);
        }
    });
    REQUIRE_FALSE(had_error);
    REQUIRE(assistant.tool_calls.size() == 1);
    REQUIRE(assistant.tool_calls[0].id == "call_read");
    REQUIRE(assistant.tool_calls[0].function.name == "read");
    REQUIRE(assistant.tool_calls[0].function.arguments == R"({"path":"README.md"})");
    REQUIRE(assistant.reasoning_content == "Inspect the file.");
    CHECK(assistant.reasoning_protocol == "mimo");
    const auto usage = provider->get_last_usage();
    CHECK(usage.prompt_tokens == 120);
    CHECK(usage.completion_tokens == 24);
    CHECK(usage.reasoning_tokens == 8);
    request.messages.push_back(assistant);
    request.messages.push_back(Message{
        .role = "tool", .content = "# Filo", .tool_call_id = "call_read"});
    std::string answer;
    provider->stream_response(request, [&](const StreamChunk& chunk) {
        had_error |= chunk.is_error;
        answer += chunk.content;
    });
    CHECK_FALSE(had_error);
    CHECK(answer == "Verified.");

    std::lock_guard lock(received_mutex);
    REQUIRE(received.size() == 2);
    for (const auto& wire : received) {
        CHECK(wire.get_header_value("api-key") == "test-mimo-plan-key");
        CHECK(wire.get_header_value("X-Mimo-Source") == "mimocode-cli");
        simdjson::dom::parser parser;
        const auto body = parser.parse(wire.body);
        CHECK(bool(body["stream_options"]["include_usage"]));
        CHECK(body["reasoning_effort"].error() != simdjson::SUCCESS);
    }
    CHECK_THAT(received.front().body,
               !Catch::Matchers::ContainsSubstring(R"("temperature")"));
    // The reference client replays assistant reasoning on follow-up turns,
    // present even when empty.
    CHECK_THAT(received.back().body, Catch::Matchers::ContainsSubstring(
        R"("reasoning_content":"Inspect the file.")"));
    CHECK_THAT(received.back().body, Catch::Matchers::ContainsSubstring(
        R"("tool_call_id":"call_read")"));
}

TEST_CASE("A Chat Completions finish reason reaches the final chunk",
          "[integration][http][mimo][regression]") {
    // The reason comes on the chunk before [DONE]; the agent acts on the final one.
    const auto [wire_reason, expected, terminal] = GENERATE(table<std::string, std::string, std::string>({
        {"length", "max_tokens", "data: [DONE]\n\n"},
        {"repetition_truncation", "repetition_truncation", "data: [DONE]\n\n"},
        {"length", "max_tokens", ""},
    }));
    CAPTURE(wire_reason, terminal);
    httplib::Server server;
    server.Post("/v1/chat/completions", [&](const httplib::Request&, httplib::Response& response) {
        response.set_content(
            "data: {\"choices\":[{\"delta\":{\"content\":\"cut\"},\"finish_reason\":null}]}\n\n"
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"" + wire_reason + "\"}]}\n\n"
                + terminal,
            "text/event-stream");
    });
    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) SKIP("Local socket bind/listen is unavailable in this environment.");
    std::jthread server_thread([&] { server.listen_after_bind(); });
    ScopedServerStop stop(server);

    core::config::ProviderConfig config;
    config.base_url = std::format("http://127.0.0.1:{}/v1", port);
    config.api_key = "test-mimo-plan-key";
    config.model = "mimo-v2.6-pro";
    const auto provider = ProviderFactory::create_provider("mimo-token-plan", config);
    REQUIRE(provider);
    ChatRequest request;
    request.model = config.model;
    request.stream = true;
    request.messages.push_back(Message{.role = "user", .content = "go"});
    std::vector<std::string> final_reasons;
    provider->stream_response(request, [&](const StreamChunk& chunk) {
        if (chunk.is_final) final_reasons.push_back(chunk.stop_reason);
    });
    CHECK(final_reasons == std::vector<std::string>{expected});
}

TEST_CASE("Kimi Code subscription sends the completion budget the window leaves",
          "[integration][http][kimi][budget]") {
    httplib::Server server;
    std::vector<httplib::Request> received;
    std::mutex received_mutex;
    server.Post("/v1/chat/completions",
                [&](const httplib::Request& request, httplib::Response& response) {
        {
            std::lock_guard lock(received_mutex);
            received.push_back(request);
        }
        const std::string body =
            "data: {\"choices\":[{\"delta\":{\"content\":\"Done.\"},\"finish_reason\":\"stop\"}]}\n\n"
            "data: [DONE]\n\n";
        response.set_chunked_content_provider("text/event-stream",
            [body](std::size_t offset, httplib::DataSink& sink) {
                const auto size = std::min(std::size_t{13}, body.size() - offset);
                if (!sink.write(body.data() + offset, size)) return false;
                if (offset + size == body.size()) sink.done();
                return true;
            });
    });
    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) SKIP("Local socket bind/listen is unavailable in this environment.");
    std::jthread server_thread([&server]() { server.listen_after_bind(); });
    ScopedServerStop stop_server(server);
    wait_until_running(server);

    // No provider name, so discovery stays off and this test touches no global
    // catalog state: the budget comes from the registry card, which is what a
    // subscription sees before its first /models refresh lands. The managed
    // catalog dialect itself is covered in test_model_catalog_provider.cpp.
    auto provider = std::make_shared<HttpLLMProvider>(
        std::format("http://127.0.0.1:{}/v1", port),
        core::auth::ApiKeyCredentialSource::as_bearer("test-kimi-key"),
        "kimi-for-coding",
        std::make_unique<KimiProtocol>());

    ChatRequest request;
    request.model = "kimi-for-coding";
    request.stream = true;
    request.messages = {Message{.role = "user", .content = "Summarise the repo."}};

    std::string answer;
    std::string error_text;
    provider->stream_response(request, [&](const StreamChunk& chunk) {
        if (chunk.is_error) error_text += chunk.content;
        answer += chunk.content;
    });
    REQUIRE(error_text == "");
    CHECK(answer == "Done.");

    std::lock_guard lock(received_mutex);
    REQUIRE(received.size() == 1);
    const auto& wire = received.front();
    CHECK(wire.get_header_value("X-Msh-Platform") == "kimi_code_cli");
    CHECK(wire.get_header_value("X-Msh-Version") == "2.11.0");

    simdjson::dom::parser parser;
    const auto body = parser.parse(wire.body);
    // The registry card used to pin 8192 here, which an always-thinking model
    // can spend entirely on reasoning and still return empty content. The
    // budget now fills the window the prompt leaves, as kimi-code does.
    int64_t completion_budget = 0;
    REQUIRE(body["max_completion_tokens"].get(completion_budget) == simdjson::SUCCESS);
    CHECK(completion_budget > 200'000);
    CHECK(completion_budget < 262'144);
    // Managed Kimi thinking is a `thinking` object, never top-level effort.
    CHECK_THAT(wire.body, Catch::Matchers::ContainsSubstring(
        R"("thinking":{"type":"enabled","keep":"all"})"));
    CHECK(body["reasoning_effort"].error() != simdjson::SUCCESS);
}

TEST_CASE("Qwen Token Plan stops HTTP retries when the weekly quota is exhausted",
          "[integration][http][qwen][retry]") {
    bool stream_error = false;
    SECTION("HTTP 429") {}
    SECTION("Quota error inside HTTP 200 SSE") { stream_error = true; }
    httplib::Server server;
    std::atomic<int> attempts{0};
    server.Post("/v1/chat/completions",
                [&](const httplib::Request&, httplib::Response& response) {
        ++attempts;
        const std::string body = R"({"error":{"code":"429","message":"Your token-plan 1-week quota has been exhausted. The quota will reset at 09-09 09:25:00 UTC."}})";
        response.status = stream_error ? 200 : 429;
        response.set_content(stream_error ? "data: " + body + "\n\n" : body,
                             stream_error ? "text/event-stream" : "application/json");
    });
    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) SKIP("Local socket bind/listen is unavailable in this environment.");
    std::jthread server_thread([&server]() { server.listen_after_bind(); });
    ScopedServerStop stop_server(server);
    wait_until_running(server);
    auto provider = std::make_shared<HttpLLMProvider>(std::format("http://127.0.0.1:{}/v1", port),
        core::auth::ApiKeyCredentialSource::as_bearer("test-token-plan-key"),
        "qwen3.8-max", std::make_unique<DashScopeTokenPlanProtocol>());
    ChatRequest request;
    request.messages.push_back(Message{.role = "user", .content = "Hello"});
    std::string error;
    provider->stream_response(request, [&](const StreamChunk& chunk) {
        if (chunk.is_error) error += chunk.content;
    });
    CHECK(attempts.load() == 1);
    CHECK_THAT(error, Catch::Matchers::ContainsSubstring("09-09 09:25:00 UTC"));
    CHECK(provider->get_last_rate_limit_info().unified_overage_status == "rejected");
    CHECK(provider->get_last_rate_limit_info().subscription_ends_at == 0);
}

TEST_CASE("a provider endpoint is authorized before the conversation leaves the process",
          "[integration][provider][policy]") {
    httplib::Server server;
    std::atomic<int> hits{0};
    server.Post("/v1/chat/completions", [&](const auto&, auto& response) {
        ++hits;
        const std::string body =
            "data: {\"choices\":[{\"delta\":{\"content\":\"Done.\"},\"finish_reason\":\"stop\"}]}\n\n"
            "data: [DONE]\n\n";
        response.set_chunked_content_provider("text/event-stream",
            [body](std::size_t offset, httplib::DataSink& sink) {
                const auto size = std::min(std::size_t{13}, body.size() - offset);
                if (!sink.write(body.data() + offset, size)) return false;
                if (offset + size == body.size()) sink.done();
                return true;
            });
    });
    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) SKIP("Local socket bind/listen is unavailable in this environment.");
    std::jthread server_thread([&server]() { server.listen_after_bind(); });
    ScopedServerStop stop_server(server);
    wait_until_running(server);

    const auto base_url = std::format("http://127.0.0.1:{}/v1", port);
    ChatRequest request;
    request.model = "test-model";
    request.stream = true;
    request.messages = {Message{.role = "user", .content = "Hello."}};

    // An explicit deny of the endpoint refuses the request before it is
    // sent: the provider receives nothing at all. A destination the user
    // configured does not override a matching rule.
    core::policy::PolicyRule deny;
    deny.id = "deny-provider";
    deny.effect = core::policy::Effect::deny;
    deny.principal = core::policy::PrincipalKind::model_provider;
    deny.host = core::policy::HostPattern::parse("127.0.0.1").value();
    deny.port = core::policy::PortRange::exact(static_cast<std::uint16_t>(port));
    auto denied_policy = std::make_shared<core::policy::PolicySnapshot>(
        core::policy::PolicySet({deny}, core::policy::Effect::ask),
        std::make_shared<core::policy::GrantStore>());
    core::policy::ScopedActivePolicyForTesting installed(denied_policy);
    auto denied = std::make_shared<HttpLLMProvider>(
        base_url,
        core::auth::ApiKeyCredentialSource::as_bearer("test-key"),
        "test-model",
        std::make_unique<OpenAIProtocol>(),
        core::config::ApiType::OpenAI,
        "policy-test");
    std::string error_text;
    denied->stream_response(request, [&](const StreamChunk& chunk) {
        if (chunk.is_error) error_text += chunk.content;
    });
    CHECK_THAT(error_text, Catch::Matchers::ContainsSubstring("Network policy"));
    CHECK(hits == 0);

    // A policy that names the endpoint lets the request through.
    core::policy::PolicyRule allow;
    allow.id = "allow-provider";
    allow.effect = core::policy::Effect::allow;
    allow.principal = core::policy::PrincipalKind::model_provider;
    allow.principal_id = "policy-test";
    allow.host = core::policy::HostPattern::parse("127.0.0.1").value();
    allow.port = core::policy::PortRange::exact(static_cast<std::uint16_t>(port));
    auto allowed_policy = std::make_shared<core::policy::PolicySnapshot>(
        core::policy::PolicySet({allow}, core::policy::Effect::deny),
        std::make_shared<core::policy::GrantStore>());
    core::policy::ScopedActivePolicyForTesting allow_installed(allowed_policy);
    auto allowed = std::make_shared<HttpLLMProvider>(
        base_url,
        core::auth::ApiKeyCredentialSource::as_bearer("test-key"),
        "test-model",
        std::make_unique<OpenAIProtocol>(),
        core::config::ApiType::OpenAI,
        "policy-test");
    std::string answer;
    std::string allowed_error;
    allowed->stream_response(request, [&](const StreamChunk& chunk) {
        if (chunk.is_error) allowed_error += chunk.content;
        answer += chunk.content;
    });
    CHECK(allowed_error == "");
    CHECK(answer == "Done.");
    CHECK(hits == 1);

    // The provider's own endpoint replaces a default of ask. Nothing is
    // asked, and a headless session has no channel that could ask.
    auto configured_policy = std::make_shared<core::policy::PolicySnapshot>(
        core::policy::PolicySet({}, core::policy::Effect::ask),
        std::make_shared<core::policy::GrantStore>());
    core::policy::ScopedActivePolicyForTesting configured_installed(configured_policy);
    auto configured = std::make_shared<HttpLLMProvider>(
        base_url,
        core::auth::ApiKeyCredentialSource::as_bearer("test-key"),
        "test-model",
        std::make_unique<OpenAIProtocol>(),
        core::config::ApiType::OpenAI,
        "policy-test");
    std::string configured_error;
    configured->stream_response(request, [&](const StreamChunk& chunk) {
        if (chunk.is_error) configured_error += chunk.content;
    });
    CHECK(configured_error == "");
    CHECK(hits == 2);
}

TEST_CASE("a protected provider request does not follow a redirect", "[integration][provider][policy]") {
    httplib::Server approved;
    httplib::Server other;
    std::atomic<int> approved_hits{0};
    std::atomic<int> other_hits{0};
    const int other_port = other.bind_to_any_port("127.0.0.1");
    const int approved_port = approved.bind_to_any_port("127.0.0.1");
    if (approved_port <= 0 || other_port <= 0)
        SKIP("Local socket bind/listen is unavailable in this environment.");
    approved.Post("/v1/chat/completions", [&](const auto&, auto& response) {
        ++approved_hits;
        response.status = 307;
        response.set_header("Location", std::format("http://127.0.0.1:{}/v1/chat/completions", other_port));
        response.set_content("STAYED-ON-APPROVED-HOST", "text/plain");
    });
    other.Post("/v1/chat/completions", [&](const auto&, auto& response) {
        ++other_hits;
        response.set_content("MOVED-TO-OTHER-HOST", "text/plain");
    });
    std::jthread approved_thread([&] { approved.listen_after_bind(); });
    std::jthread other_thread([&] { other.listen_after_bind(); });
    ScopedServerStop stop_approved(approved);
    ScopedServerStop stop_other(other);
    wait_until_running(approved);
    wait_until_running(other);

    auto policy = std::make_shared<core::policy::PolicySnapshot>(
        core::policy::PolicySet({}, core::policy::Effect::ask),
        std::make_shared<core::policy::GrantStore>());
    core::policy::ScopedActivePolicyForTesting installed(policy);
    auto provider = std::make_shared<HttpLLMProvider>(
        std::format("http://127.0.0.1:{}/v1", approved_port),
        core::auth::ApiKeyCredentialSource::as_bearer("test-key"),
        "test-model",
        std::make_unique<OpenAIProtocol>(),
        core::config::ApiType::OpenAI,
        "policy-test");
    ChatRequest request;
    request.model = "test-model";
    request.stream = true;
    request.messages = {Message{.role = "user", .content = "Hello."}};
    std::string error;
    provider->stream_response(request, [&](const StreamChunk& chunk) {
        if (chunk.is_error) error += chunk.content;
    });
    CHECK(approved_hits == 1);
    CHECK(other_hits == 0);
    CHECK_THAT(error, Catch::Matchers::ContainsSubstring("STAYED-ON-APPROVED-HOST"));
    CHECK_THAT(error, !Catch::Matchers::ContainsSubstring("MOVED-TO-OTHER-HOST"));
}

TEST_CASE("a provider's preparation requests are authorized and bound before they leave",
          "[integration][provider][policy]") {
    // Kimi uploads a local video while the request is prepared, before the
    // conversation is sent. That upload is the provider's traffic too.
    const auto dir = make_temp_dir("filo_policy_preparation");
    const auto video = dir / "clip.mp4";
    {
        std::ofstream out(video, std::ios::binary | std::ios::trunc);
        out << "fake-video";
    }
    httplib::Server server;
    httplib::Server elsewhere;
    std::atomic<int> uploads{0};
    std::atomic<int> completions{0};
    std::atomic<int> moved{0};
    std::atomic<bool> redirect_uploads{false};
    const int elsewhere_port = elsewhere.bind_to_any_port("127.0.0.1");
    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0 || elsewhere_port <= 0)
        SKIP("Local socket bind/listen is unavailable in this environment.");
    server.Post("/v1/files", [&](const auto&, auto& response) {
        ++uploads;
        if (redirect_uploads) {
            response.status = 307;
            response.set_header("Location",
                                std::format("http://127.0.0.1:{}/v1/files", elsewhere_port));
            return;
        }
        response.set_content(R"({"id":"file_policy_video"})", "application/json");
    });
    server.Post("/v1/chat/completions", [&](const auto&, auto& response) {
        ++completions;
        response.set_content(
            "data: {\"choices\":[{\"delta\":{\"content\":\"Done.\"},\"finish_reason\":\"stop\"}]}\n\n"
            "data: [DONE]\n\n",
            "text/event-stream");
    });
    elsewhere.Post("/v1/files", [&](const auto&, auto& response) {
        ++moved;
        response.set_content(R"({"id":"file_moved"})", "application/json");
    });
    std::jthread server_thread([&] { server.listen_after_bind(); });
    std::jthread elsewhere_thread([&] { elsewhere.listen_after_bind(); });
    ScopedServerStop stop_server(server);
    ScopedServerStop stop_elsewhere(elsewhere);
    wait_until_running(server);
    wait_until_running(elsewhere);

    const auto make_provider = [&] {
        return std::make_shared<HttpLLMProvider>(
            std::format("http://127.0.0.1:{}/v1", port),
            core::auth::ApiKeyCredentialSource::as_bearer("test-key"),
            "test-model",
            std::make_unique<KimiProtocol>(),
            core::config::ApiType::Unknown,
            "policy-test");
    };
    const auto send_video = [&](HttpLLMProvider& provider) {
        ChatRequest request;
        request.model = "test-model";
        request.stream = true;
        request.messages = {Message{
            .role = "user",
            .content = "Summarise this clip.",
            .content_parts = {ContentPart::make_text("Summarise this clip."),
                              ContentPart::make_video(video.string(), "video/mp4")},
        }};
        std::string error;
        provider.stream_response(request, [&](const StreamChunk& chunk) {
            if (chunk.is_error) error += chunk.content;
        });
        return error;
    };

    // An explicit deny of the endpoint is decided before preparation, so not
    // even the upload is sent.
    core::policy::PolicyRule deny;
    deny.id = "deny-provider";
    deny.effect = core::policy::Effect::deny;
    deny.principal = core::policy::PrincipalKind::model_provider;
    deny.host = core::policy::HostPattern::parse("127.0.0.1").value();
    deny.port = core::policy::PortRange::exact(static_cast<std::uint16_t>(port));
    {
        core::policy::ScopedActivePolicyForTesting installed(
            std::make_shared<core::policy::PolicySnapshot>(
                core::policy::PolicySet({deny}, core::policy::Effect::ask),
                std::make_shared<core::policy::GrantStore>()));
        auto denied = make_provider();
        CHECK_THAT(send_video(*denied), Catch::Matchers::ContainsSubstring("Network policy"));
    }
    CHECK(uploads == 0);
    CHECK(completions == 0);

    // The upload is bound like the request it prepares: a redirect cannot
    // carry the file to a host the decision never named.
    core::policy::ScopedActivePolicyForTesting installed(
        std::make_shared<core::policy::PolicySnapshot>(
            core::policy::PolicySet({}, core::policy::Effect::ask),
            std::make_shared<core::policy::GrantStore>()));
    auto configured = make_provider();
    redirect_uploads = true;
    CHECK_THAT(send_video(*configured), Catch::Matchers::ContainsSubstring("307"));
    CHECK(uploads == 1);
    CHECK(moved == 0);
    CHECK(completions == 0);

    // The configured endpoint replaces a default of ask: upload and request go.
    redirect_uploads = false;
    CHECK(send_video(*configured).empty());
    CHECK(uploads == 2);
    CHECK(completions == 1);
}

TEST_CASE("a configured localhost provider is reachable under a policy",
          "[integration][provider][policy]") {
    httplib::Server server;
    std::atomic<int> hits{0};
    server.Post("/v1/chat/completions", [&](const auto&, auto& response) {
        ++hits;
        response.set_content(
            "data: {\"choices\":[{\"delta\":{\"content\":\"Done.\"},\"finish_reason\":\"stop\"}]}\n\n"
            "data: [DONE]\n\n",
            "text/event-stream");
    });
    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) SKIP("Local socket bind/listen is unavailable in this environment.");
    std::jthread server_thread([&] { server.listen_after_bind(); });
    ScopedServerStop stop_server(server);
    wait_until_running(server);

    // `localhost` is not an IP literal, but it can only mean loopback. An
    // ask default implicitly allows the endpoint the user configured.
    core::policy::ScopedActivePolicyForTesting installed(
        std::make_shared<core::policy::PolicySnapshot>(
            core::policy::PolicySet({}, core::policy::Effect::ask),
            std::make_shared<core::policy::GrantStore>()));
    auto provider = std::make_shared<HttpLLMProvider>(
        std::format("http://localhost:{}/v1", port),
        core::auth::ApiKeyCredentialSource::as_bearer("test-key"),
        "test-model",
        std::make_unique<OpenAIProtocol>(),
        core::config::ApiType::OpenAI,
        "local-model");
    ChatRequest request;
    request.model = "test-model";
    request.stream = true;
    request.messages = {Message{.role = "user", .content = "Hello."}};
    std::string answer;
    std::string error;
    provider->stream_response(request, [&](const StreamChunk& chunk) {
        if (chunk.is_error) error += chunk.content;
        else answer += chunk.content;
    });
    CHECK(error.empty());
    CHECK(answer == "Done.");
    CHECK(hits == 1);
}

TEST_CASE("a provider request that needs a decision is asked in the chat that sent it",
          "[integration][provider][policy]") {
    httplib::Server server;
    std::atomic<int> hits{0};
    server.Post("/v1/chat/completions", [&](const auto&, auto& response) {
        ++hits;
        response.set_content(
            "data: {\"choices\":[{\"delta\":{\"content\":\"Done.\"},\"finish_reason\":\"stop\"}]}\n\n"
            "data: [DONE]\n\n",
            "text/event-stream");
    });
    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) SKIP("Local socket bind/listen is unavailable in this environment.");
    std::jthread server_thread([&] { server.listen_after_bind(); });
    ScopedServerStop stop_server(server);
    wait_until_running(server);

    class RecordingChannel final : public core::policy::IApprovalChannel {
    public:
        std::string session_id;
        int requests = 0;
        core::policy::ApprovalOutcome request(const core::policy::ApprovalRequest& request) override {
            ++requests;
            session_id = request.origin.session_id;
            return core::policy::ApprovalOutcome::approved_once;
        }
    };
    auto channel = std::make_shared<RecordingChannel>();
    core::policy::PolicyRule ask;
    ask.id = "ask-provider";
    ask.effect = core::policy::Effect::ask;
    ask.principal = core::policy::PrincipalKind::model_provider;
    core::policy::ScopedActivePolicyForTesting installed(
        std::make_shared<core::policy::PolicySnapshot>(
            core::policy::PolicySet({ask}, core::policy::Effect::deny),
            std::make_shared<core::policy::GrantStore>(), channel));
    auto provider = std::make_shared<HttpLLMProvider>(
        std::format("http://127.0.0.1:{}/v1", port),
        core::auth::ApiKeyCredentialSource::as_bearer("test-key"),
        "test-model",
        std::make_unique<OpenAIProtocol>(),
        core::config::ApiType::OpenAI,
        "policy-test");
    ChatRequest request;
    request.model = "test-model";
    request.stream = true;
    request.session_id = "chat-b";
    request.messages = {Message{.role = "user", .content = "Hello."}};
    std::string error;
    provider->stream_response(request, [&](const StreamChunk& chunk) {
        if (chunk.is_error) error += chunk.content;
    });
    CHECK(error.empty());
    // Asked once, in the chat that sent the request, before anything left.
    CHECK(channel->requests == 1);
    CHECK(channel->session_id == "chat-b");
    CHECK(hits == 1);
}

TEST_CASE("HttpLLMProvider preserves streamed non-2xx JSON error bodies",
          "[integration][http][errors]") {
    httplib::Server server;
    server.Post("/v1/responses", [](const httplib::Request&, httplib::Response& res) {
        res.status = 418;
        res.set_content(
            R"({"error":"Upstream diagnostic details for <html> input."})",
            "application/json");
    });

    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) {
        SKIP("Local socket bind/listen is unavailable in this environment.");
    }
    std::jthread server_thread([&server]() {
        server.listen_after_bind();
    });
    ScopedServerStop stop_server(server);
    wait_until_running(server);

    auto provider = std::make_shared<HttpLLMProvider>(
        std::format("http://127.0.0.1:{}/v1", port),
        core::auth::ApiKeyCredentialSource::as_bearer("test-token"),
        "gpt-5",
        std::make_unique<OpenAIResponsesProtocol>());

    ChatRequest request;
    request.model = "gpt-5";
    request.messages.push_back(Message{.role = "user", .content = "Hello"});

    std::vector<StreamChunk> chunks;
    provider->stream_response(
        request,
        [&](const StreamChunk& chunk) { chunks.push_back(chunk); });

    const auto error = std::ranges::find_if(chunks, [](const StreamChunk& chunk) {
        return chunk.is_error;
    });
    REQUIRE(error != chunks.end());
    CHECK_THAT(error->content,
               Catch::Matchers::ContainsSubstring("Upstream diagnostic details for <html> input"));
    CHECK_THAT(error->content,
               !Catch::Matchers::ContainsSubstring("[HTTP Error: 418 - ]"));
}

TEST_CASE("HttpLLMProvider shows only the text of an HTML error page",
          "[integration][http][errors]") {
    // A proxy in front of the API refuses with a page full of styles and
    // scripts (observed: Google's UberProxy 403 on the Antigravity sandbox).
    httplib::Server server;
    server.Post("/v1/responses", [](const httplib::Request&, httplib::Response& res) {
        res.status = 403;
        res.set_content(
            "<!DOCTYPE html><html><head><title>Error 403</title>"
            "<style>#card { color: grey; }</style></head><body>"
            "<h1>You do not have access</h1><p>Error Code 69: restricted &amp; locked</p>"
            "<script>function copyText() { return 1; }</script></body></html>",
            "text/html; charset=UTF-8");
    });

    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) {
        SKIP("Local socket bind/listen is unavailable in this environment.");
    }
    std::jthread server_thread([&server]() {
        server.listen_after_bind();
    });
    ScopedServerStop stop_server(server);
    wait_until_running(server);

    auto provider = std::make_shared<HttpLLMProvider>(
        std::format("http://127.0.0.1:{}/v1", port),
        core::auth::ApiKeyCredentialSource::as_bearer("test-token"),
        "gpt-5",
        std::make_unique<OpenAIResponsesProtocol>());

    ChatRequest request;
    request.model = "gpt-5";
    request.messages.push_back(Message{.role = "user", .content = "Hello"});

    std::vector<StreamChunk> chunks;
    provider->stream_response(
        request,
        [&](const StreamChunk& chunk) { chunks.push_back(chunk); });

    const auto error = std::ranges::find_if(chunks, [](const StreamChunk& chunk) {
        return chunk.is_error;
    });
    REQUIRE(error != chunks.end());
    CHECK_THAT(error->content, Catch::Matchers::ContainsSubstring(
        "You do not have access Error Code 69: restricted & locked"));
    CHECK_THAT(error->content, !Catch::Matchers::ContainsSubstring("<"));
    CHECK_THAT(error->content, !Catch::Matchers::ContainsSubstring("color: grey"));
    CHECK_THAT(error->content, !Catch::Matchers::ContainsSubstring("copyText"));
}

TEST_CASE("HttpLLMProvider honors protocol retry policy for server errors",
          "[integration][http][retry]") {
    httplib::Server server;
    std::atomic<int> attempts{0};
    server.Post("/v1/chat/completions",
                [&](const httplib::Request&, httplib::Response& res) {
        if (++attempts == 1) {
            res.status = 500;
            res.set_content(R"({"error":{"message":"temporary"}})",
                            "application/json");
            return;
        }
        res.set_content(
            "data: {\"choices\":[{\"delta\":{\"content\":\"recovered\"}}]}\n\n"
            "data: [DONE]\n\n",
            "text/event-stream");
    });

    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) {
        SKIP("Local socket bind/listen is unavailable in this environment.");
    }
    std::jthread server_thread([&server]() { server.listen_after_bind(); });
    ScopedServerStop stop_server(server);
    wait_until_running(server);

    auto provider = std::make_shared<HttpLLMProvider>(
        std::format("http://127.0.0.1:{}/v1", port),
        core::auth::ApiKeyCredentialSource::as_bearer("test-token"),
        "test-model",
        std::make_unique<RetryableServerErrorProtocol>());

    ChatRequest request;
    request.model = "test-model";
    request.messages.push_back(Message{.role = "user", .content = "Hello"});
    std::vector<StreamChunk> chunks;
    provider->stream_response(
        request, [&](const StreamChunk& chunk) { chunks.push_back(chunk); });

    const auto reset = std::ranges::find_if(chunks, [](const auto& c) { return c.reset_attempt; });
    REQUIRE(reset != chunks.end());
    REQUIRE(reset->failure_info);
    CHECK(reset->failure_info->status == 500);
    CHECK(reset->failure_info->cause == "http_status");
    CHECK(reset->failure_info->action == "retry");
    CHECK(reset->failure_info->first_response.has_value());
    CHECK(attempts.load() == 2);
    CHECK(std::ranges::any_of(chunks, [](const StreamChunk& chunk) {
        return chunk.content == "recovered";
    }));
}

TEST_CASE("HttpLLMProvider retries a Grok Responses generation failure before output",
          "[integration][http][retry][grok][responses]") {
    httplib::Server server;
    std::atomic<int> attempts{0};
    server.Post("/v1/responses",
                [&](const httplib::Request&, httplib::Response& res) {
        res.set_header("Content-Type", "text/event-stream");
        if (++attempts == 1) {
            res.set_content(
                "event: response.failed\n"
                "data: {\"type\":\"response.failed\",\"response\":{\"error\":{\"code\":\"server_error\",\"message\":\"Internal error during token generation\"}}}\n\n",
                "text/event-stream");
            return;
        }
        res.set_content(
            "event: response.output_text.delta\n"
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"recovered\"}\n\n"
            "event: response.completed\n"
            "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_recovered\",\"usage\":{\"input_tokens\":3,\"output_tokens\":1}}}\n\n",
            "text/event-stream");
    });

    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) {
        SKIP("Local socket bind/listen is unavailable in this environment.");
    }
    std::jthread server_thread([&server]() { server.listen_after_bind(); });
    ScopedServerStop stop_server(server);
    wait_until_running(server);

    auto provider = std::make_shared<HttpLLMProvider>(
        std::format("http://127.0.0.1:{}/v1", port),
        core::auth::ApiKeyCredentialSource::as_bearer("test-token"),
        "grok-4.6",
        std::make_unique<GrokResponsesProtocol>());

    ChatRequest request;
    request.model = "grok-4.6";
    request.messages.push_back(Message{.role = "user", .content = "Hello"});

    std::vector<StreamChunk> chunks;
    provider->stream_response(
        request, [&](const StreamChunk& chunk) { chunks.push_back(chunk); });

    CHECK(attempts.load() == 2);
    CHECK(std::ranges::any_of(chunks, [](const StreamChunk& chunk) {
        return chunk.content == "recovered";
    }));
    CHECK(std::ranges::none_of(chunks, [](const StreamChunk& chunk) {
        return chunk.is_error;
    }));
}

TEST_CASE("HttpLLMProvider retries a Grok Responses generation failure after output",
          "[integration][http][retry][grok][responses]") {
    httplib::Server server;
    std::atomic<int> attempts{0};
    server.Post("/v1/responses",
                [&](const httplib::Request&, httplib::Response& res) {
        res.set_header("Content-Type", "text/event-stream");
        if (++attempts == 1) {
            res.set_content(
                "event: response.output_text.delta\n"
                "data: {\"type\":\"response.output_text.delta\",\"delta\":\"partial \"}\n\n"
                "event: error\n"
                "data: {\"type\":\"error\",\"message\":\"Internal error during token generation\"}\n\n",
                "text/event-stream");
            return;
        }
        res.set_content(
            "event: response.output_text.delta\n"
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"recovered\"}\n\n"
            "event: response.completed\n"
            "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_recovered\",\"usage\":{\"input_tokens\":3,\"output_tokens\":1}}}\n\n",
            "text/event-stream");
    });

    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) {
        SKIP("Local socket bind/listen is unavailable in this environment.");
    }
    std::jthread server_thread([&server]() { server.listen_after_bind(); });
    ScopedServerStop stop_server(server);
    wait_until_running(server);

    auto provider = std::make_shared<HttpLLMProvider>(
        std::format("http://127.0.0.1:{}/v1", port),
        core::auth::ApiKeyCredentialSource::as_bearer("test-token"),
        "grok-4.6",
        std::make_unique<GrokResponsesProtocol>());

    ChatRequest request;
    request.model = "grok-4.6";
    request.messages.push_back(Message{.role = "user", .content = "Hello"});

    std::vector<StreamChunk> chunks;
    provider->stream_response(
        request, [&](const StreamChunk& chunk) { chunks.push_back(chunk); });

    CHECK(attempts.load() == 2);
    CHECK(std::ranges::any_of(chunks, [](const StreamChunk& chunk) {
        return chunk.reset_attempt;
    }));
    CHECK(std::ranges::any_of(chunks, [](const StreamChunk& chunk) {
        return chunk.content == "recovered";
    }));
    CHECK(std::ranges::none_of(chunks, [](const StreamChunk& chunk) {
        return chunk.is_error;
    }));
}

TEST_CASE("HttpLLMProvider does not retry terminal Grok stream failures",
          "[integration][http][retry][grok][responses]") {
    bool server_veto = false;
    SECTION("server retry veto on an HTTP 200 stream") { server_veto = true; }
    SECTION("context overflow with opaque message") {}

    httplib::Server server;
    std::atomic<int> attempts{0};
    server.Post("/v1/responses",
                [&](const httplib::Request&, httplib::Response& res) {
        ++attempts;
        if (server_veto) res.set_header("x-should-retry", "false");
        const std::string code = server_veto ? "server_error" : "context_length_exceeded";
        res.set_content("event: response.failed\ndata: {\"type\":\"response.failed\","
                        "\"response\":{\"error\":{\"code\":\"" + code
                        + "\",\"message\":\"Request rejected\"}}}\n\n",
                        "text/event-stream");
    });
    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) SKIP("Local socket bind/listen is unavailable in this environment.");
    std::jthread server_thread([&server]() { server.listen_after_bind(); });
    ScopedServerStop stop_server(server);
    wait_until_running(server);

    auto provider = std::make_shared<HttpLLMProvider>(
        std::format("http://127.0.0.1:{}/v1", port),
        core::auth::ApiKeyCredentialSource::as_bearer("test-token"),
        "grok-4.6", std::make_unique<GrokResponsesProtocol>());
    ChatRequest request;
    request.model = "grok-4.6";
    request.messages.push_back(Message{.role = "user", .content = "Hello"});
    std::vector<StreamChunk> chunks;
    provider->stream_response(request, [&](const StreamChunk& chunk) { chunks.push_back(chunk); });
    CHECK(attempts.load() == 1);
    CHECK(std::ranges::any_of(chunks, [](const StreamChunk& chunk) {
        return chunk.is_error && chunk.content.find("Request rejected") != std::string::npos;
    }));
}

TEST_CASE("HttpLLMProvider aborts a request whose response never starts",
          "[integration][http][timeout]") {
    httplib::Server server;
    server.Post("/v1/chat/completions",
                [](const httplib::Request&, httplib::Response& res) {
        std::this_thread::sleep_for(std::chrono::milliseconds(750));
        res.set_content("data: [DONE]\n\n", "text/event-stream");
    });

    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) {
        SKIP("Local socket bind/listen is unavailable in this environment.");
    }
    std::jthread server_thread([&server]() { server.listen_after_bind(); });
    ScopedServerStop stop_server(server);
    wait_until_running(server);

    auto provider = std::make_shared<HttpLLMProvider>(
        std::format("http://127.0.0.1:{}/v1", port),
        core::auth::ApiKeyCredentialSource::as_bearer("test-token"),
        "test-model",
        std::make_unique<OpenAIProtocol>(),
        core::config::ApiType::Unknown,
        std::string{},
        nullptr,
        nullptr,
        std::string{},
        HttpStreamTransportOptions{
            .timeouts = {
                .response_start = std::chrono::milliseconds(100),
                .inactivity = std::chrono::seconds(1),
            },
            .retries = {.max_retries = 0},
        });

    ChatRequest request;
    request.model = "test-model";
    request.messages.push_back(Message{.role = "user", .content = "Hello"});
    std::vector<StreamChunk> chunks;
    provider->stream_response(
        request, [&](const StreamChunk& chunk) { chunks.push_back(chunk); });

    const auto error = std::ranges::find_if(chunks, [](const StreamChunk& chunk) {
        return chunk.is_error;
    });
    REQUIRE(error != chunks.end());
    CHECK_THAT(error->content,
               Catch::Matchers::ContainsSubstring("request timeout"));
}

TEST_CASE("HttpLLMProvider aborts an inactive response stream",
          "[integration][http][timeout]") {
    std::string first = ": connected\n\n";
    bool cut = false;
    SECTION("no answer yet") {}
    SECTION("a visible prefix can be continued") {
        first = R"(data: {"choices":[{"delta":{"content":"partial"}}]})" "\n\n";
        cut = true;
    }
    SECTION("an answer with a finish reason is closed") {
        first = R"(data: {"choices":[{"delta":{"content":"final"},"finish_reason":"stop"}]})" "\n\n";
    }
    httplib::Server server;
    server.Post("/v1/chat/completions",
                [&](const httplib::Request&, httplib::Response& res) {
        res.set_chunked_content_provider(
            "text/event-stream",
            [phase = 0, first](std::size_t, httplib::DataSink& sink) mutable {
                if (phase++ == 0) {
                    return sink.write(first.data(), first.size());
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(750));
                sink.write("data: [DONE]\n\n", 14);
                sink.done();
                return false;
            });
    });

    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) {
        SKIP("Local socket bind/listen is unavailable in this environment.");
    }
    std::jthread server_thread([&server]() { server.listen_after_bind(); });
    ScopedServerStop stop_server(server);
    wait_until_running(server);

    auto provider = std::make_shared<HttpLLMProvider>(
        std::format("http://127.0.0.1:{}/v1", port),
        core::auth::ApiKeyCredentialSource::as_bearer("test-token"),
        "test-model",
        std::make_unique<OpenAIProtocol>(),
        core::config::ApiType::Unknown,
        std::string{},
        nullptr,
        nullptr,
        std::string{},
        HttpStreamTransportOptions{
            .timeouts = {
                .response_start = std::chrono::seconds(1),
                .inactivity = std::chrono::milliseconds(100),
            },
            .retries = {.max_retries = 0},
        });

    ChatRequest request;
    request.model = "test-model";
    request.messages.push_back(Message{.role = "user", .content = "Hello"});
    std::vector<StreamChunk> chunks;
    provider->stream_response(
        request, [&](const StreamChunk& chunk) { chunks.push_back(chunk); });

    const auto error = std::ranges::find_if(chunks, [](const StreamChunk& chunk) {
        return chunk.is_error;
    });
    REQUIRE(error != chunks.end());
    CHECK(error->transport_cut == cut);
    REQUIRE(error->failure_info);
    CHECK(error->failure_info->action == (cut ? "return_prefix" : "stop"));
    CHECK(error->failure_info->cause == "stream inactivity timeout");
    CHECK(error->failure_info->transport == "http");
    CHECK(error->failure_info->idle >= std::chrono::milliseconds(100));
    CHECK(error->failure_info->first_response.has_value());
    CHECK(error->content.find("http://") == std::string::npos);
    CHECK_THAT(error->content,
               Catch::Matchers::ContainsSubstring("idle timeout"));
}

TEST_CASE("Claude idle recovery respects parser boundaries before message_stop",
          "[integration][http][claude][timeout]") {
    std::string stream =
        "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{}}\n\n"
        "event: content_block_delta\ndata: {\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"prefix\"}}\n\n";
    bool resume = false;
    SECTION("plain text") { resume = true; }
    SECTION("a tool has started but no arguments have arrived") {
        stream += "event: content_block_start\ndata: {\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"t\",\"name\":\"read\"}}\n\n";
    }
    SECTION("the provider already closed the answer") {
        stream += "event: message_delta\ndata: {\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n";
    }
    httplib::Server server;
    std::atomic<int> requests{0};
    server.Post("/v1/messages", [&](const auto&, httplib::Response& response) {
        ++requests;
        response.set_chunked_content_provider("text/event-stream",
            [&](std::size_t offset, httplib::DataSink& sink) {
                if (offset == 0) return sink.write(stream.data(), stream.size());
                std::this_thread::sleep_for(std::chrono::milliseconds(400));
                sink.done();
                return false;
            });
    });
    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) SKIP("Local sockets unavailable");
    std::jthread thread([&] { server.listen_after_bind(); });
    ScopedServerStop stop(server);
    wait_until_running(server);
    HttpStreamTransportOptions options;
    options.timeouts.inactivity = std::chrono::milliseconds(100);
    auto provider = std::make_shared<HttpLLMProvider>(
        std::format("http://127.0.0.1:{}", port), nullptr, "claude-sonnet-4-6",
        std::make_unique<ClaudeProtocol>(), core::config::ApiType::Unknown,
        "", nullptr, nullptr, "", options);
    std::string text;
    StreamChunk last;
    provider->stream_response(make_claude_request(), [&](const StreamChunk& chunk) {
        if (chunk.is_final) last = chunk;
        else text += chunk.content;
    });
    CHECK(requests == 1);
    CHECK(text == "prefix");
    REQUIRE(last.is_error);
    CHECK(last.transport_cut == resume);
    REQUIRE(last.failure_info);
    CHECK(last.failure_info->cause == "stream inactivity timeout");
}

TEST_CASE("A stalled MiniMax stream is an idle timeout, not a missing terminal event",
          "[integration][http][timeout][minimax]") {
    httplib::Server server;
    server.Post("/anthropic/v1/messages",
                [](const httplib::Request&, httplib::Response& res) {
        res.set_chunked_content_provider(
            "text/event-stream",
            [phase = 0](std::size_t, httplib::DataSink& sink) mutable {
                if (phase++ == 0) {
                    const std::string started =
                        "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":1}}}\n\n";
                    return sink.write(started.data(), started.size());
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(750));
                sink.done();
                return false;
            });
    });

    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) {
        SKIP("Local socket bind/listen is unavailable in this environment.");
    }
    std::jthread server_thread([&server]() { server.listen_after_bind(); });
    ScopedServerStop stop_server(server);
    wait_until_running(server);

    auto provider = std::make_shared<HttpLLMProvider>(
        std::format("http://127.0.0.1:{}/anthropic", port),
        core::auth::ApiKeyCredentialSource::as_custom_header("test-key", "x-api-key"),
        "MiniMax-M3.1-Flash",
        std::make_unique<protocols::MiniMaxProtocol>(true),
        core::config::ApiType::Anthropic,
        "minimax-m-plan",
        nullptr,
        nullptr,
        std::string{},
        HttpStreamTransportOptions{
            .timeouts = {
                .response_start = std::chrono::seconds(1),
                .inactivity = std::chrono::milliseconds(100),
            },
            .retries = {.max_retries = 0},
        });

    ChatRequest request;
    request.model = "MiniMax-M3.1-Flash";
    request.messages.push_back(Message{.role = "user", .content = "Hello"});
    std::vector<StreamChunk> chunks;
    provider->stream_response(
        request, [&](const StreamChunk& chunk) { chunks.push_back(chunk); });

    const auto error = std::ranges::find_if(chunks, [](const StreamChunk& chunk) {
        return chunk.is_error;
    });
    REQUIRE(error != chunks.end());
    CHECK_THAT(error->content, Catch::Matchers::ContainsSubstring("idle timeout"));
    CHECK_THAT(error->content,
               !Catch::Matchers::ContainsSubstring("terminal event"));
}

TEST_CASE("HttpLLMProvider reports an actionable, safely retryable OAuth recovery",
          "[integration][authentication][reauthentication]") {
    auto provider = std::make_shared<HttpLLMProvider>(
        "https://example.invalid",
        std::make_shared<ReauthenticationCredentialSource>(),
        "claude-sonnet-4-6",
        std::make_unique<ClaudeProtocol>());

    std::vector<StreamChunk> chunks;
    provider->stream_response(
        make_claude_request(),
        [&](const StreamChunk& chunk) { chunks.push_back(chunk); });

    REQUIRE(chunks.size() == 1);
    const auto& failure = chunks.front();
    CHECK(failure.is_error);
    CHECK(failure.is_final);
    REQUIRE(failure.authentication_recovery.has_value());
    CHECK(failure.authentication_recovery->provider_id == "claude");
    CHECK(failure.authentication_recovery->retry_safe);
    CHECK_THAT(failure.content,
               Catch::Matchers::ContainsSubstring("Authentication required"));
    CHECK_THAT(failure.content,
               Catch::Matchers::ContainsSubstring("Claude rejected the saved refresh token"));
    CHECK_THAT(failure.content,
               !Catch::Matchers::ContainsSubstring("invalid_grant"));
}

TEST_CASE("KimiProtocol uploads local videos as files and serializes ms references",
          "[integration][kimi][video][upload]") {
    const auto dir = make_temp_dir("filo_kimi_video_upload");
    const auto video = dir / "recording.mp4";
    {
        std::ofstream out(video, std::ios::binary | std::ios::trunc);
        out << "fake-video";
    }

    httplib::Server server;
    std::atomic<int> uploads{0};
    std::string authorization;
    std::string content_type;
    httplib::FormData uploaded;
    server.Post("/v1/files", [&](const httplib::Request& req, httplib::Response& res) {
        const auto upload = ++uploads;
        authorization = req.get_header_value("Authorization");
        content_type = req.get_header_value("Content-Type");
        uploaded = req.form.get_file("file");
        res.set_content(std::format(R"({{"id":"file_kimi_video_{}"}})", upload == 1 ? "123" : "pinned"),
                        "application/json");
    });

    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) {
        SKIP("Local socket bind/listen is unavailable in this environment.");
    }
    std::jthread server_thread([&server]() {
        server.listen_after_bind();
    });
    ScopedServerStop stop_server(server);
    wait_until_running(server);

    core::auth::AuthInfo auth;
    auth.headers["Authorization"] = "Bearer test-token";

    ChatRequest req;
    req.model = "kimi-k2.6";
    req.messages.push_back(Message{
        .role = "user",
        .content = describe_video_attachment(video.string()),
        .content_parts = {
            ContentPart::make_text("Summarize this recording"),
            ContentPart::make_video(video.string(), "video/mp4"),
        },
    });

    KimiProtocol protocol;
    const std::string base_url = std::format("http://127.0.0.1:{}/v1", port);
    // The provider owns the transport: the protocol asks it to perform the
    // upload, exactly as it does during a real request.
    std::atomic_bool cancelled{false};
    core::llm::transport::ProviderEgress egress("kimi", base_url, "", cancelled);
    const auto requester = [&egress](const core::llm::protocols::ProtocolRequest& request) {
        return egress.perform(request);
    };
    REQUIRE_NOTHROW(protocol.prepare_media_uploads(req, base_url, auth, requester));

    REQUIRE(uploads.load() == 1);
    CHECK(authorization == "Bearer test-token");
    CHECK_THAT(content_type, Catch::Matchers::ContainsSubstring("multipart/form-data"));
    REQUIRE(req.messages[0].content_parts[1].url == "ms://file_kimi_video_123");
    REQUIRE(req.messages[0].content_parts[1].media_id == "file_kimi_video_123");

    const auto payload = protocol.serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("video_url":{"url":"ms://file_kimi_video_123","id":"file_kimi_video_123"})"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring("data:video/"));

    ChatRequest cached_req;
    cached_req.model = "kimi-k2.6";
    cached_req.messages.push_back(Message{
        .role = "user",
        .content_parts = {
            ContentPart::make_video(video.string(), "video/mp4"),
        },
    });
    REQUIRE_NOTHROW(protocol.prepare_media_uploads(cached_req, base_url, auth, requester));
    CHECK(uploads.load() == 1);
    CHECK(cached_req.messages[0].content_parts[0].url == "ms://file_kimi_video_123");

    // A pinned video uploads the snapshot's bytes under the name it was
    // attached with; the file it came from has since changed size and all.
    const auto snapshot = dir / "0123abcd";
    std::ofstream(snapshot, std::ios::binary) << "pinned-video";
    auto pinned = ContentPart::make_video(video.string(), "video/mp4");
    pinned.snapshot = snapshot.string();
    ChatRequest pinned_req;
    pinned_req.model = "kimi-k2.6";
    pinned_req.messages.push_back(Message{.role = "user", .content_parts = {pinned}});
    REQUIRE_NOTHROW(protocol.prepare_media_uploads(pinned_req, base_url, auth, requester));
    CHECK(uploads.load() == 2);
    CHECK(uploaded.content == "pinned-video");
    CHECK(uploaded.filename == "recording.mp4");
    CHECK(pinned_req.messages[0].content_parts[0].url == "ms://file_kimi_video_pinned");

    // A video that can no longer be read is left to serialize as a note.
    auto missing = ContentPart::make_video((dir / "gone.mp4").string(), "video/mp4");
    ChatRequest missing_req;
    missing_req.model = "kimi-k2.6";
    missing_req.messages.push_back(Message{.role = "user", .content_parts = {missing}});
    REQUIRE_NOTHROW(protocol.prepare_media_uploads(missing_req, base_url, auth, requester));
    CHECK(uploads.load() == 2);
    CHECK_THAT(protocol.serialize(missing_req),
               Catch::Matchers::ContainsSubstring("[Attached video unavailable: " + (dir / "gone.mp4").string()));
}

TEST_CASE("Kimi protocol reads the /usages quota model and plan name",
          "[integration][kimi][rate_limit][enrich]") {
    httplib::Server server;
    std::atomic<int> usage_reads{0};
    std::atomic<int> profile_reads{0};
    std::string authorization;
    std::string device;
    server.Get("/coding/v1/usages",
               [&](const httplib::Request& req, httplib::Response& res) {
                   ++usage_reads;
                   authorization = req.get_header_value("Authorization");
                   device = req.get_header_value("X-Msh-Device-Id");
                   // The legacy `limits` row (integer percent) must lose to
                   // the `usages` ratios kimi-code reads since #3787.
                   res.set_content(
                       R"({"limits":[{"window":{"duration":300,"timeUnit":"TIME_UNIT_MINUTE"},"detail":{"limit":"100","remaining":"100"}}],)"
                       R"("usages":{"limit_5h":{"used_ratio":0.76,"reset_time":"2026-07-26T07:04:40Z"},)"
                       R"("limit_7d":{"used_ratio":"0.31","reset_time":"2026-07-31T13:04:40Z"},)"
                       R"("limit_month_total":{"used_ratio":0.5,"reset_time":"2026-08-11T00:00:00Z"}}})",
                       "application/json");
               });
    server.Get("/coding/v1/me",
               [&](const httplib::Request&, httplib::Response& res) {
                   ++profile_reads;
                   res.set_content(R"({"user_level":25,"user_level_name":"Pro"})",
                                   "application/json");
               });
    std::atomic<bool> asked_for_cache_lifetimes{false};
    server.Post("/coding/v1/client_configs",
                [&](const httplib::Request& req, httplib::Response& res) {
                    asked_for_cache_lifetimes =
                        req.body == R"({"name":"estimated_cache_duration"})";
                    res.set_content(
                        R"({"name":"estimated_cache_duration","config":{"version":1,)"
                        R"("config":{"k3.1-pro":{"cache_duration":1800,"min_tokens_to_hint":200000}}}})",
                        "application/json");
                });

    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) {
        SKIP("Local socket bind/listen is unavailable in this environment.");
    }
    std::jthread server_thread([&server]() {
        server.listen_after_bind();
    });
    ScopedServerStop stop_server(server);
    wait_until_running(server);

    const std::string base_url = std::format("http://127.0.0.1:{}/coding/v1", port);
    cpr::Header headers{{"Authorization", "Bearer test-token"},
                        {"X-Msh-Device-Id", "device-under-test"}};
    KimiProtocol protocol;
    ChatRequest request;
    request.model = "k3.1-pro";
    protocol.prepare_headers(headers, request, base_url);
    protocol.on_response(HttpResponse{200, "{}", cpr::Header{}});
    protocol.enrich_rate_limit(base_url, headers, HttpResponse{200, "{}", {}});

    const auto info = protocol.last_rate_limit();
    REQUIRE(usage_reads.load() == 1);
    REQUIRE(profile_reads.load() == 1);
    REQUIRE(authorization == "Bearer test-token");
    REQUIRE(device == "device-under-test");
    REQUIRE(info.usage_windows.size() == 3);
    CHECK(info.usage_windows[0].label == "5h");
    CHECK(info.usage_windows[0].utilization == Catch::Approx(0.76f).epsilon(0.001f));
    CHECK(info.usage_windows[1].label == "7d");
    CHECK(info.usage_windows[1].utilization == Catch::Approx(0.31f).epsilon(0.001f));
    CHECK(info.usage_windows[2].label == "30d");
    CHECK(info.subscription.tier_label == "Kimi Pro");

    // A second response within the minute reuses the reading.
    KimiProtocol next;
    next.prepare_headers(headers, request, base_url);
    next.enrich_rate_limit(base_url, headers, HttpResponse{200, "{}", {}});
    CHECK(usage_reads.load() == 1);
    CHECK(next.last_rate_limit().usage_windows.size() == 3);

    CHECK(next.refresh_rate_limit(base_url, headers, {}) == QuotaReading::Read);
    const auto read_by = std::chrono::steady_clock::now() + std::chrono::seconds{5};
    while (next.prompt_cache_profile("k3.1-pro").ttl != std::chrono::minutes{30}
           && std::chrono::steady_clock::now() < read_by) {
        std::this_thread::sleep_for(std::chrono::milliseconds{10});
    }
    CHECK(next.prompt_cache_profile("k3.1-pro").ttl == std::chrono::minutes{30});
    CHECK(asked_for_cache_lifetimes.load());
}

TEST_CASE("Z.ai protocol enriches usage windows from dashboard quota endpoint",
          "[integration][zai][rate_limit][enrich]") {
    httplib::Server server;
    std::atomic<int> requests{0};
    std::string authorization;
    server.Get("/api/monitor/usage/quota/limit",
               [&](const httplib::Request& req, httplib::Response& res) {
                   ++requests;
                   authorization = req.get_header_value("Authorization");
                   res.set_content(
                       R"({"code":200,"msg":"Operation successful","data":{"limits":[{"type":"TIME_LIMIT","unit":5,"number":1,"usage":100,"currentValue":0,"remaining":100,"percentage":0,"nextResetTime":1785332618972,"usageDetails":[{"modelCode":"search-prime","usage":0},{"modelCode":"web-reader","usage":0},{"modelCode":"zread","usage":0}]},{"type":"CREDIT_LIMIT","unit":3,"number":5,"percentage":11,"nextResetTime":1782759322207},{"type":"TOKENS_LIMIT","unit":6,"number":1,"percentage":2,"nextResetTime":1783345418971}],"level":"lite"},"success":true})",
                       "application/json");
               });

    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) {
        SKIP("Local socket bind/listen is unavailable in this environment.");
    }
    std::jthread server_thread([&server]() {
        server.listen_after_bind();
    });
    ScopedServerStop stop_server(server);
    wait_until_running(server);

    ZaiProtocol protocol;
    protocol.on_response(HttpResponse{200, "{}", {}});
    protocol.enrich_rate_limit(
        std::format("http://127.0.0.1:{}/api/coding/paas/v4", port),
        cpr::Header{{"Authorization", "Bearer test-token"}},
        HttpResponse{200, "{}", {}});

    const auto info = protocol.last_rate_limit();
    REQUIRE(requests.load() == 1);
    REQUIRE(authorization == "Bearer test-token");
    REQUIRE(info.usage_windows.size() == 3);
    REQUIRE(info.usage_windows[0].label == "5h");
    REQUIRE(info.usage_windows[0].utilization == 0.11f);
    REQUIRE(info.usage_windows[1].label == "7d");
    REQUIRE(info.usage_windows[1].utilization == 0.02f);
    REQUIRE(info.usage_windows[2].label == "web");
    REQUIRE(info.usage_windows[2].utilization == 0.0f);
}

namespace {
/// The default number of retries without its waits: these servers speak no
/// WebSocket, so the provider retries the handshake before it uses HTTP.
HttpStreamTransportOptions quick_retries() {
    HttpStreamTransportOptions options;
    options.retries.initial_backoff = std::chrono::milliseconds(1);
    options.retries.minimum_delay = std::chrono::milliseconds(0);
    return options;
}
} // namespace

TEST_CASE("HttpLLMProvider - Codex Responses transport headers are scoped to Codex backend",
          "[integration][openai][responses][codex][transport]") {
    httplib::Server server;

    std::atomic<int> codex_requests{0};
    std::string first_installation_id;
    std::string first_client_request_id;
    std::string first_window_id;
    std::string first_timing_header;
    std::string first_turn_state;
    std::string second_turn_state;
    std::string regular_installation_id;

    auto completed_sse = [](std::string_view id) {
        return std::format(
            "event: response.completed\n"
            "data: {{\"type\":\"response.completed\",\"response\":{{\"id\":\"{}\",\"usage\":{{\"input_tokens\":1,\"output_tokens\":1}}}}}}\n\n",
            id);
    };

    server.Post("/backend-api/codex/responses", [&](const httplib::Request& req,
                                                    httplib::Response& res) {
        const int n = ++codex_requests;
        if (n == 1) {
            first_installation_id = req.get_header_value("x-codex-installation-id");
            first_client_request_id = req.get_header_value("x-client-request-id");
            first_window_id = req.get_header_value("x-codex-window-id");
            first_timing_header = req.get_header_value("x-responsesapi-include-timing-metrics");
            first_turn_state = req.get_header_value("x-codex-turn-state");
            res.set_header("x-codex-turn-state", "turn-state-one");
            res.set_content(completed_sse("resp_codex_1"), "text/event-stream");
            return;
        }

        second_turn_state = req.get_header_value("x-codex-turn-state");
        res.set_header("x-codex-turn-state", "turn-state-two");
        res.set_content(completed_sse("resp_codex_2"), "text/event-stream");
    });

    server.Post("/v1/responses", [&](const httplib::Request& req, httplib::Response& res) {
        regular_installation_id = req.get_header_value("x-codex-installation-id");
        res.set_content(completed_sse("resp_regular_1"), "text/event-stream");
    });

    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) {
        SKIP("Local socket bind/listen is unavailable in this environment.");
    }
    std::jthread server_thread([&server]() {
        server.listen_after_bind();
    });
    ScopedServerStop stop_server(server);
    wait_until_running(server);

    auto codex_provider = std::make_shared<HttpLLMProvider>(
        std::format("http://127.0.0.1:{}/backend-api/codex", port),
        core::auth::ApiKeyCredentialSource::as_bearer("test-key"),
        "gpt-5",
        std::make_unique<CodexResponsesProtocol>(),
        core::config::ApiType::OpenAI,
        "openai", nullptr, nullptr, "", quick_retries());

    ChatRequest req;
    req.model = "gpt-5";
    req.session_id = "session-transport";
    req.transport_turn_id = "session-transport:1";
    req.messages.push_back(Message{.role = "user", .content = "first"});

    auto stream_once = [](const std::shared_ptr<HttpLLMProvider>& provider,
                          const ChatRequest& request) {
        auto done = std::make_shared<std::promise<void>>();
        auto completed = std::make_shared<std::atomic<bool>>(false);
        auto future = done->get_future();

        provider->stream_response(request, [done, completed](const StreamChunk& chunk) {
            if (chunk.is_final && !completed->exchange(true)) {
                done->set_value();
            }
        });

        REQUIRE(future.wait_for(std::chrono::seconds(3)) == std::future_status::ready);
    };

    stream_once(codex_provider, req);

    ChatRequest req2 = req;
    req2.messages[0].content = "second";
    stream_once(codex_provider, req2);

    CHECK_FALSE(first_installation_id.empty());
    CHECK(first_client_request_id == "session-transport");
    CHECK(first_window_id == "session-transport:0");
    CHECK(first_timing_header == "true");
    CHECK(first_turn_state.empty());
    CHECK(second_turn_state == "turn-state-one");

    auto regular_provider = std::make_shared<HttpLLMProvider>(
        std::format("http://127.0.0.1:{}/v1", port),
        core::auth::ApiKeyCredentialSource::as_bearer("test-key"),
        "gpt-5",
        std::make_unique<OpenAIResponsesProtocol>(),
        core::config::ApiType::OpenAI,
        "openai-compatible");

    ChatRequest regular_req = req;
    regular_req.transport_turn_id = "session-transport:regular";
    stream_once(regular_provider, regular_req);
    CHECK(regular_installation_id.empty());
}

TEST_CASE("Codex HTTP reports an interrupted or open response as continuable only to a caller that continues turns",
          "[integration][openai][responses][codex][continuation]") {
    httplib::Server server;
    std::mutex mutex;
    int calls = 0;

    server.Post("/backend-api/codex/responses", [&](const httplib::Request&,
                                                       httplib::Response& res) {
        int call = 0;
        {
            std::scoped_lock lock(mutex);
            call = ++calls;
        }
        if (call % 2 == 1) {
            // The server interrupts the generation before the answer ends.
            res.set_content(
                "event: response.incomplete\n"
                "data: {\"type\":\"response.incomplete\",\"response\":{\"id\":\"resp_cut\","
                "\"incomplete_details\":{\"reason\":\"interrupted\"}}}\n\n",
                "text/event-stream");
            return;
        }
        // The model stopped to report progress: the turn is not over.
        res.set_content(
            "event: response.output_text.delta\n"
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"Checking the build. \"}\n\n"
            "event: response.completed\n"
            "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_open\","
            "\"end_turn\":false}}\n\n",
            "text/event-stream");
    });

    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) {
        SKIP("Local socket bind/listen is unavailable in this environment.");
    }
    std::jthread server_thread([&server]() { server.listen_after_bind(); });
    ScopedServerStop stop_server(server);
    wait_until_running(server);

    auto provider = std::make_shared<HttpLLMProvider>(
        std::format("http://127.0.0.1:{}/backend-api/codex", port),
        core::auth::ApiKeyCredentialSource::as_bearer("test-key"),
        "gpt-continuation",
        std::make_unique<CodexResponsesProtocol>(),
        core::config::ApiType::OpenAI,
        "openai-continuation", nullptr, nullptr, "", quick_retries());

    ChatRequest req;
    req.model = "gpt-continuation";
    req.session_id = "session-continuation";
    req.transport_turn_id = "session-continuation:1";
    req.messages.push_back(Message{.role = "user", .content = "Fix the build"});
    req.continue_open_turns = true;

    std::vector<StreamChunk> first;
    provider->stream_response(req, [&](const StreamChunk& chunk) { first.push_back(chunk); });
    std::vector<StreamChunk> second;
    provider->stream_response(req, [&](const StreamChunk& chunk) { second.push_back(chunk); });

    for (const auto* attempt : {&first, &second}) {
        for (const auto& chunk : *attempt) {
            CHECK_FALSE(chunk.is_error);
        }
        REQUIRE_FALSE(attempt->empty());
        CHECK(attempt->back().is_final);
        CHECK(attempt->back().open_turn != OpenTurn::None);
    }
    bool streamed_text = false;
    for (const auto& chunk : second) {
        streamed_text = streamed_text || chunk.content == "Checking the build. ";
    }
    CHECK(streamed_text);

    // A caller that cannot continue a turn (compaction, side queries) must
    // not take the interrupted partial answer for a finished one.
    req.continue_open_turns = false;
    std::vector<StreamChunk> interrupted;
    provider->stream_response(req, [&](const StreamChunk& chunk) { interrupted.push_back(chunk); });
    REQUIRE_FALSE(interrupted.empty());
    CHECK(interrupted.back().is_final);
    CHECK(interrupted.back().is_error);
    CHECK(interrupted.back().open_turn == OpenTurn::None);
    CHECK(interrupted.back().content.find("interrupted") != std::string::npos);

    std::vector<StreamChunk> open;
    provider->stream_response(req, [&](const StreamChunk& chunk) { open.push_back(chunk); });
    REQUIRE_FALSE(open.empty());
    CHECK(open.back().is_final);
    CHECK_FALSE(open.back().is_error);
    CHECK(open.back().open_turn == OpenTurn::None);
}

TEST_CASE("Codex replays the routing token the endpoint names",
          "[integration][openai][responses][codex][turn-state]") {
    httplib::Server server;
    std::mutex mutex;
    std::vector<httplib::Request> received;

    server.Post("/backend-api/codex/responses", [&](const httplib::Request& req,
                                                    httplib::Response& res) {
        {
            std::scoped_lock lock(mutex);
            received.push_back(req);
        }
        // codex-rs responses_websocket.rs: the endpoint names the routing token
        // of the turn in a metadata event.
        res.set_content(
            "event: response.metadata\n"
            "data: {\"type\":\"response.metadata\",\"headers\":"
            "{\"x-codex-turn-state\":\"token-1\"}}\n\n"
            "event: response.completed\n"
            "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\"}}\n\n",
            "text/event-stream");
    });

    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) {
        SKIP("Local socket bind/listen is unavailable in this environment.");
    }
    std::jthread server_thread([&server]() { server.listen_after_bind(); });
    ScopedServerStop stop_server(server);
    wait_until_running(server);

    auto provider = std::make_shared<HttpLLMProvider>(
        std::format("http://127.0.0.1:{}/backend-api/codex", port),
        core::auth::ApiKeyCredentialSource::as_bearer("test-key"),
        "gpt-turn-state",
        std::make_unique<CodexResponsesProtocol>(),
        core::config::ApiType::OpenAI,
        "openai-turn-state", nullptr, nullptr, "", quick_retries());

    ChatRequest req;
    req.model = "gpt-turn-state";
    req.session_id = "session-turn-state";
    req.transport_turn_id = "session-turn-state:1";
    req.messages.push_back(Message{.role = "user", .content = "Where does the turn run?"});

    provider->stream_response(req, [](const StreamChunk&) {});
    // The next request of the same turn carries the token back, so the turn
    // stays on the machine that serves it.
    provider->stream_response(req, [](const StreamChunk&) {});

    std::scoped_lock lock(mutex);
    REQUIRE(received.size() == 2);
    CHECK(received[0].get_header_value("x-codex-turn-state").empty());
    CHECK(received[1].get_header_value("x-codex-turn-state") == "token-1");
}

TEST_CASE("Codex ultra reaches the wire as the catalog's level plus proactive delegation",
          "[integration][openai][responses][codex][ultra]") {
    httplib::Server server;
    std::mutex mutex;
    std::vector<std::string> bodies;

    server.Get("/backend-api/codex/models", [](const httplib::Request&, httplib::Response& res) {
        res.set_content(
            R"({"models":[{"slug":"gpt-ultra-wire","visibility":"list",
                "supported_reasoning_levels":[{"effort":"low"},{"effort":"medium"},{"effort":"high"},
                    {"effort":"xhigh"},{"effort":"max"},{"effort":"ultra"}],
                "default_reasoning_level":"medium","multi_agent_version":"v2",
                "multi_agent_reasoning_effort":"xhigh"}]})",
            "application/json");
    });
    server.Post("/backend-api/codex/responses", [&](const httplib::Request& req,
                                                    httplib::Response& res) {
        {
            std::scoped_lock lock(mutex);
            bodies.push_back(req.body);
        }
        res.set_content(
            "event: response.completed\n"
            "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_ultra\","
            "\"usage\":{\"input_tokens\":1,\"output_tokens\":1}}}\n\n",
            "text/event-stream");
    });

    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) {
        SKIP("Local socket bind/listen is unavailable in this environment.");
    }
    std::jthread server_thread([&server]() { server.listen_after_bind(); });
    ScopedServerStop stop_server(server);
    wait_until_running(server);

    auto provider = std::make_shared<HttpLLMProvider>(
        std::format("http://127.0.0.1:{}/backend-api/codex", port),
        core::auth::ApiKeyCredentialSource::as_bearer("test-key"),
        "gpt-ultra-wire",
        std::make_unique<CodexResponsesProtocol>(),
        core::config::ApiType::OpenAI,
        "openai-ultra-wire", nullptr, nullptr, "", quick_retries());

    ChatRequest req;
    req.model = "gpt-ultra-wire";
    req.session_id = "session-ultra";
    req.transport_turn_id = "session-ultra:1";
    req.effort = "ultra";
    req.messages.push_back(Message{.role = "user", .content = "Refactor the parser."});
    Tool task;
    task.function.name = "task";
    req.tools = {task};

    auto done = std::make_shared<std::promise<void>>();
    auto completed = std::make_shared<std::atomic<bool>>(false);
    auto future = done->get_future();
    provider->stream_response(req, [done, completed](const StreamChunk& chunk) {
        if (chunk.is_final && !completed->exchange(true)) done->set_value();
    });
    REQUIRE(future.wait_for(std::chrono::seconds(5)) == std::future_status::ready);

    std::scoped_lock lock(mutex);
    REQUIRE(bodies.size() == 1);
    CHECK_THAT(bodies[0], Catch::Matchers::ContainsSubstring(R"("effort":"xhigh")"));
    CHECK_THAT(bodies[0], Catch::Matchers::ContainsSubstring("[Delegation Mode]"));
    CHECK_THAT(bodies[0], !Catch::Matchers::ContainsSubstring(R"("effort":"ultra")"));
}

TEST_CASE("A model the catalog does not list forces one catalog refresh, not one per request",
          "[integration][model-catalog][discovery]") {
    httplib::Server server;
    std::atomic<int> catalog_fetches{0};
    server.Get("/backend-api/codex/models", [&](const httplib::Request&, httplib::Response& res) {
        ++catalog_fetches;
        res.set_content(R"({"models":[{"slug":"gpt-listed-wire","visibility":"list"}]})", "application/json");
    });

    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) {
        SKIP("Local socket bind/listen is unavailable in this environment.");
    }
    std::jthread server_thread([&server]() { server.listen_after_bind(); });
    ScopedServerStop stop_server(server);
    wait_until_running(server);

    auto provider = std::make_shared<HttpLLMProvider>(
        std::format("http://127.0.0.1:{}/backend-api/codex", port),
        core::auth::ApiKeyCredentialSource::as_bearer("test-key"),
        "gpt-listed-wire",
        std::make_unique<CodexResponsesProtocol>(),
        core::config::ApiType::OpenAI,
        "openai-unlisted-refresh");

    provider->prepare_model_metadata("gpt-listed-wire");
    const int initial = catalog_fetches.load();
    REQUIRE(initial >= 1);
    // A hand-typed id the catalog never served: one refresh checks whether it
    // was published since; later turns reuse that answer.
    for (int turn = 0; turn < 4; ++turn) provider->prepare_model_metadata("gpt-unlisted-wire");
    CHECK(catalog_fetches.load() == initial + 1);
}

TEST_CASE("Fable 5.1 completes an HTTP tool round trip after a context change",
          "[integration][http][claude][fable51]") {
    httplib::Server server;
    std::vector<httplib::Request> received;
    std::mutex mutex;
    server.Post("/v1/messages", [&](const httplib::Request& request, httplib::Response& response) {
        std::lock_guard lock(mutex);
        received.push_back(request);
        const std::string body = received.size() == 1
            ? "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":10}}}\n\n"
              "event: content_block_start\ndata: {\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}\n\n"
              "event: content_block_delta\ndata: {\"index\":0,\"delta\":{\"type\":\"signature_delta\",\"signature\":\"signed-first-turn\"}}\n\n"
              "event: content_block_stop\ndata: {\"index\":0}\n\n"
              "event: content_block_start\ndata: {\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"read-1\",\"name\":\"read\",\"input\":{}}}\n\n"
              "event: content_block_delta\ndata: {\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"path\\\":\\\"README.md\\\"}\"}}\n\n"
              "event: content_block_stop\ndata: {\"index\":1}\n\n"
              "event: message_delta\ndata: {\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":20}}\n\n"
              "event: message_stop\ndata: {}\n\n"
            : "event: message_start\ndata: {\"type\":\"message_start\",\"input_transformations\":[{\"type\":\"thinking_dropped\",\"reason\":\"prefix_binding_mismatch\",\"path\":\"messages.1.content.0\"}],\"message\":{\"usage\":{\"input_tokens\":30}}}\n\n"
              "event: content_block_delta\ndata: {\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Verified.\"}}\n\n"
              "event: message_delta\ndata: {\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":3}}\n\n"
              "event: message_stop\ndata: {}\n\n";
        response.set_chunked_content_provider("text/event-stream",
            [body](std::size_t offset, httplib::DataSink& sink) {
                const auto size = std::min(std::size_t{13}, body.size() - offset);
                if (!sink.write(body.data() + offset, size)) return false;
                if (offset + size == body.size()) sink.done();
                return true;
            });
    });
    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) SKIP("Local socket bind/listen is unavailable in this environment.");
    std::jthread server_thread([&server]() { server.listen_after_bind(); });
    ScopedServerStop stop_server(server);
    wait_until_running(server);
    auto provider = std::make_shared<HttpLLMProvider>(
        std::format("http://127.0.0.1:{}", port),
        core::auth::ApiKeyCredentialSource::as_custom_header("test-key", "x-api-key"),
        "fable-5-1", std::make_unique<ClaudeProtocol>());

    auto request = make_claude_request("fable-5-1");
    request.messages.insert(request.messages.begin(), Message{.role = "system", .content = "Read the file."});
    core::tools::ToolDefinition definition;
    definition.name = "read";
    definition.description = "Read a file";
    request.tools.push_back(Tool{.type = "function", .function = std::move(definition)});
    Message assistant{.role = "assistant"};
    std::vector<StreamChunk> first;
    provider->stream_response(request, [&](const StreamChunk& chunk) { first.push_back(chunk); });
    REQUIRE_FALSE(first.empty());
    for (const auto& chunk : first) {
        REQUIRE_FALSE(chunk.is_error);
        assistant.content += chunk.content;
        assistant.tool_calls.insert(assistant.tool_calls.end(), chunk.tools.begin(), chunk.tools.end());
        assistant.continuation_items.insert(assistant.continuation_items.end(),
            chunk.continuation_items.begin(), chunk.continuation_items.end());
    }
    REQUIRE(first.back().is_final);
    REQUIRE(assistant.tool_calls.size() == 1);
    REQUIRE(std::ranges::any_of(assistant.continuation_items, [](const auto& item) {
        return item.kind == "thinking";
    }));
    request.messages.push_back(std::move(assistant));
    request.messages.push_back(Message{.role = "tool", .content = "File contents", .tool_call_id = "read-1"});
    request.messages[0].content = "Read the file. The user updated the goal.";
    std::vector<StreamChunk> second;
    provider->stream_response(request, [&](const StreamChunk& chunk) { second.push_back(chunk); });
    REQUIRE_FALSE(second.empty());
    REQUIRE(second.back().is_final);
    std::string text;
    for (const auto& chunk : second) {
        REQUIRE_FALSE(chunk.is_error);
        text += chunk.content;
    }
    CHECK(text == "Verified.");
    std::lock_guard lock(mutex);
    REQUIRE(received.size() == 2);
    for (const auto& actual : received) {
        simdjson::dom::parser parser;
        const auto doc = parser.parse(actual.body);
        CHECK(doc["model"].get_string().value() == "claude-fable-5-1");
        CHECK(doc["thinking"]["block_binding"]["prefix_mismatch_behavior"].get_string().value() == "drop_block");
        CHECK_THAT(actual.get_header_value("anthropic-beta"), Catch::Matchers::ContainsSubstring("thinking-binding-controls-2026-08-01"));
        CHECK_FALSE(actual.has_header("x-anthropic-billing-header"));
        CHECK_THAT(actual.body, Catch::Matchers::ContainsSubstring("x-anthropic-billing-header: cc_version=2.1.353."));
    }
    simdjson::dom::parser parser;
    const auto doc = parser.parse(received.back().body);
    CHECK(doc["messages"].at(1)["content"].at(0)["signature"].get_string().value() == "signed-first-turn");
    CHECK(doc["messages"].at(2)["content"].at(0)["tool_use_id"].get_string().value() == "read-1");
}

TEST_CASE("HttpLLMProvider forwards a live output limit to the Anthropic wire request",
          "[integration][claude][model-catalog][max-tokens]") {
    constexpr std::string_view provider_name = "live-output-limit-metadata-provider";
    constexpr std::string_view model_id = "claude-live-output-limit-model";

    ModelInfo live_model;
    live_model.canonical_id = std::string(model_id);
    live_model.provider = std::string(provider_name);
    live_model.context_window = 1'000'000;
    live_model.max_output_tokens = 128'000;

    ModelCatalogDiscoveryResult discovery;
    discovery.attempted = true;
    discovery.fetched = 1;
    ModelCatalogAvailability::instance().record_result(
        provider_name, discovery, {std::move(live_model)});

    httplib::Server server;
    std::vector<httplib::Request> received;
    std::mutex received_mutex;
    server.Post("/v1/messages", [&](const httplib::Request& request,
                                     httplib::Response& response) {
        {
            std::lock_guard lock(received_mutex);
            received.push_back(request);
        }
        response.set_content(
            "event: message_start\n"
            "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":1}}}\n\n"
            "event: content_block_start\n"
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n"
            "event: content_block_delta\n"
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"ok\"}}\n\n"
            "event: content_block_stop\n"
            "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n"
            "event: message_delta\n"
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":1}}\n\n"
            "event: message_stop\n"
            "data: {\"type\":\"message_stop\"}\n\n",
            "text/event-stream");
    });

    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) {
        SKIP("Local socket bind/listen is unavailable in this environment.");
    }
    std::jthread server_thread([&server]() { server.listen_after_bind(); });
    ScopedServerStop stop_server(server);
    wait_until_running(server);

    auto provider = std::make_shared<HttpLLMProvider>(
        std::format("http://127.0.0.1:{}", port),
        core::auth::ApiKeyCredentialSource::as_custom_header("test-key", "x-api-key"),
        std::string(model_id),
        std::make_unique<ClaudeProtocol>(),
        core::config::ApiType::Anthropic,
        std::string(provider_name));

    auto request = make_claude_request(std::string(model_id));
    std::vector<StreamChunk> chunks;
    provider->stream_response(
        request, [&](const StreamChunk& chunk) { chunks.push_back(chunk); });
    REQUIRE_FALSE(chunks.empty());
    INFO(chunks.front().content);
    REQUIRE_FALSE(chunks.front().is_error);

    request.max_tokens = 2'048;
    chunks.clear();
    provider->stream_response(
        request, [&](const StreamChunk& chunk) { chunks.push_back(chunk); });
    REQUIRE_FALSE(chunks.empty());
    INFO(chunks.front().content);
    REQUIRE_FALSE(chunks.front().is_error);

    std::lock_guard lock(received_mutex);
    REQUIRE(received.size() == 2);
    simdjson::dom::parser parser;
    const auto discovered_limit_request = parser.parse(received[0].body);
    CHECK(discovered_limit_request["max_tokens"].get_int64().value() == 128'000);
    const auto explicit_limit_request = parser.parse(received[1].body);
    CHECK(explicit_limit_request["max_tokens"].get_int64().value() == 2'048);
}

TEST_CASE("HttpLLMProvider - retries Anthropic stream error before output",
          "[integration][claude][sse][error][http]") {
    httplib::Server server;
    std::atomic<int> requests{0};
    server.Post("/v1/messages", [&](const httplib::Request&, httplib::Response& res) {
        const int attempt = ++requests;
        res.set_header("Content-Type", "text/event-stream");
        if (attempt == 1) {
            res.set_content(
                "event: error\n"
                "data: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"Overloaded\"}}\n\n",
                "text/event-stream");
            return;
        }

        res.set_content(
            "event: message_start\n"
            "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":3}}}\n\n"
            "event: content_block_start\n"
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n"
            "event: content_block_delta\n"
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Recovered\"}}\n\n"
            "event: content_block_stop\n"
            "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n"
            "event: message_delta\n"
            "data: {\"type\":\"message_delta\",\"usage\":{\"output_tokens\":2}}\n\n"
            "event: message_stop\n"
            "data: {\"type\":\"message_stop\"}\n\n",
            "text/event-stream");
    });

    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) {
        SKIP("Local socket bind/listen is unavailable in this environment.");
    }
    std::jthread server_thread([&server]() {
        server.listen_after_bind();
    });
    ScopedServerStop stop_server(server);
    wait_until_running(server);

    auto provider = std::make_shared<HttpLLMProvider>(
        std::format("http://127.0.0.1:{}", port),
        core::auth::ApiKeyCredentialSource::as_custom_header("test-key", "x-api-key"),
        "claude-sonnet-4-6",
        std::make_unique<ClaudeProtocol>());

    std::vector<StreamChunk> chunks;
    provider->stream_response(make_claude_request(), [&](const StreamChunk& chunk) {
        chunks.push_back(chunk);
    });

    REQUIRE(requests.load() == 2);
    REQUIRE_FALSE(chunks.empty());
    REQUIRE(chunks.back().is_final);
    REQUIRE_FALSE(chunks.back().is_error);

    std::string text;
    for (const auto& chunk : chunks) {
        if (!chunk.reset_attempt) text += chunk.content;
        REQUIRE_FALSE(chunk.is_error);
    }
    REQUIRE(text == "Recovered");
}

TEST_CASE("HttpLLMProvider - does not retry Anthropic stream error after output",
          "[integration][claude][sse][error][http]") {
    httplib::Server server;
    std::atomic<int> requests{0};
    server.Post("/v1/messages", [&](const httplib::Request&, httplib::Response& res) {
        ++requests;
        res.set_header("Content-Type", "text/event-stream");
        res.set_content(
            "event: message_start\n"
            "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":3}}}\n\n"
            "event: content_block_start\n"
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n"
            "event: content_block_delta\n"
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Partial\"}}\n\n"
            "event: error\n"
            "data: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"Overloaded\"}}\n\n",
            "text/event-stream");
    });

    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) {
        SKIP("Local socket bind/listen is unavailable in this environment.");
    }
    std::jthread server_thread([&server]() {
        server.listen_after_bind();
    });
    ScopedServerStop stop_server(server);
    wait_until_running(server);

    auto provider = std::make_shared<HttpLLMProvider>(
        std::format("http://127.0.0.1:{}", port),
        core::auth::ApiKeyCredentialSource::as_custom_header("test-key", "x-api-key"),
        "claude-sonnet-4-6",
        std::make_unique<ClaudeProtocol>());

    std::vector<StreamChunk> chunks;
    provider->stream_response(make_claude_request(), [&](const StreamChunk& chunk) {
        chunks.push_back(chunk);
    });

    REQUIRE(requests.load() == 1);
    REQUIRE(chunks.size() >= 2);
    CHECK(chunks.front().content == "Partial");
    REQUIRE(chunks.back().is_final);
    REQUIRE(chunks.back().is_error);
    CHECK_THAT(chunks.back().content,
               Catch::Matchers::ContainsSubstring("anthropic stream error: overloaded_error"));
}

TEST_CASE("ClaudeOAuthFlow::refresh retries without scope after invalid_scope",
          "[integration][ClaudeOAuthFlow]") {
    httplib::Server server;
    std::atomic<int> call_count{0};
    std::vector<std::string> request_bodies;
    std::mutex request_mutex;

    server.Post("/oauth/token", [&](const httplib::Request& req, httplib::Response& res) {
        const int call = ++call_count;
        {
            std::lock_guard lock(request_mutex);
            request_bodies.push_back(req.body);
        }

        if (call == 1) {
            res.status = 400;
            res.set_content(
                R"({"error":"invalid_scope","error_description":"The requested scope is invalid"})",
                "application/json");
            return;
        }

        res.status = 200;
        res.set_content(
            R"({"access_token":"new-access-token","token_type":"Bearer","expires_in":3600})",
            "application/json");
    });

    const int port = bind_to_first_available_port(server, 42000, 42100);
    if (port <= 0) {
        SKIP("Loopback port binding unavailable in this test environment");
    }
    std::jthread server_thread([&server]() { server.listen_after_bind(); });
    ScopedServerStop stop_server(server);

    const std::string base = "http://127.0.0.1:" + std::to_string(port);
    core::auth::ClaudeOAuthFlow flow(
        "test-client-id",
        base + "/oauth/authorize",
        base + "/oauth/token",
        {"unknown:scope", "user:inference"},
        42000,
        42001,
        nullptr);

    const auto token = flow.refresh("existing-refresh-token");

    REQUIRE(token.access_token == "new-access-token");
    REQUIRE(token.refresh_token == "existing-refresh-token");
    REQUIRE(call_count.load() == 2);
    REQUIRE(request_bodies.size() == 2);
    REQUIRE(request_bodies[0].find("\"scope\"") != std::string::npos);
    REQUIRE(request_bodies[1].find("\"scope\"") == std::string::npos);
}

TEST_CASE("ClaudeOAuthFlow classifies an expired refresh token as reauthentication",
          "[integration][ClaudeOAuthFlow][reauthentication]") {
    httplib::Server server;
    server.Post("/oauth/token", [&](const httplib::Request&, httplib::Response& res) {
        res.status = 400;
        res.set_content(
            R"({"error": "invalid_grant", "error_description": "Refresh token expired"})",
            "application/json");
    });

    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) {
        SKIP("Loopback port binding unavailable in this test environment");
    }
    std::jthread server_thread([&server]() { server.listen_after_bind(); });
    ScopedServerStop stop_server(server);
    wait_until_running(server);

    const std::string base = "http://127.0.0.1:" + std::to_string(port);
    core::auth::ClaudeOAuthFlow flow(
        "test-client-id",
        base + "/oauth/authorize",
        base + "/oauth/token",
        {"user:inference"},
        42100,
        42101,
        nullptr);

    REQUIRE_THROWS_AS(
        flow.refresh("expired-refresh-token"),
        core::auth::OAuthRefreshRejected);
}

TEST_CASE("ClaudeOAuthFlow::refresh parses top-level account/org identifiers",
          "[integration][ClaudeOAuthFlow]") {
    httplib::Server server;
    server.Post("/oauth/token", [&](const httplib::Request&, httplib::Response& res) {
        res.status = 200;
        res.set_content(
            R"({
                "access_token":"new-access-token",
                "token_type":"Bearer",
                "expires_in":3600,
                "scope":"user:profile user:inference",
                "account_id":"acct-top-level",
                "organization_uuid":"org-top-level"
            })",
            "application/json");
    });

    const int port = bind_to_first_available_port(server, 42100, 42200);
    if (port <= 0) {
        SKIP("Loopback port binding unavailable in this test environment");
    }
    std::jthread server_thread([&server]() { server.listen_after_bind(); });
    ScopedServerStop stop_server(server);

    const std::string base = "http://127.0.0.1:" + std::to_string(port);
    core::auth::ClaudeOAuthFlow flow(
        "test-client-id",
        base + "/oauth/authorize",
        base + "/oauth/token",
        {"user:profile", "user:inference"},
        42100,
        42101,
        nullptr);

    const auto token = flow.refresh("existing-refresh-token");

    REQUIRE(token.access_token == "new-access-token");
    REQUIRE(token.refresh_token == "existing-refresh-token");
    REQUIRE(token.account_id == "acct-top-level");
    REQUIRE(token.organization_id == "org-top-level");
    REQUIRE(token.scopes == std::vector<std::string>{"user:profile", "user:inference"});
}

TEST_CASE("ClaudeOAuthFlow::refresh parses nested account/organization uuid fields",
          "[integration][ClaudeOAuthFlow]") {
    httplib::Server server;
    server.Post("/oauth/token", [&](const httplib::Request&, httplib::Response& res) {
        res.status = 200;
        res.set_content(
            R"({
                "access_token":"new-access-token",
                "token_type":"Bearer",
                "expires_in":3600,
                "account":{"uuid":"acct-nested-uuid"},
                "organization":{"uuid":"org-nested-uuid"}
            })",
            "application/json");
    });

    const int port = bind_to_first_available_port(server, 42200, 42300);
    if (port <= 0) {
        SKIP("Loopback port binding unavailable in this test environment");
    }
    std::jthread server_thread([&server]() { server.listen_after_bind(); });
    ScopedServerStop stop_server(server);

    const std::string base = "http://127.0.0.1:" + std::to_string(port);
    core::auth::ClaudeOAuthFlow flow(
        "test-client-id",
        base + "/oauth/authorize",
        base + "/oauth/token",
        {"user:inference"},
        42200,
        42201,
        nullptr);

    const auto token = flow.refresh("existing-refresh-token");

    REQUIRE(token.account_id == "acct-nested-uuid");
    REQUIRE(token.organization_id == "org-nested-uuid");
}

TEST_CASE("ClaudeOAuthFlow::refresh parses nested account/organization id fallback",
          "[integration][ClaudeOAuthFlow]") {
    httplib::Server server;
    server.Post("/oauth/token", [&](const httplib::Request&, httplib::Response& res) {
        res.status = 200;
        res.set_content(
            R"({
                "access_token":"new-access-token",
                "token_type":"Bearer",
                "expires_in":3600,
                "account":{"id":"acct-nested-id"},
                "organization":{"id":"org-nested-id"}
            })",
            "application/json");
    });

    const int port = bind_to_first_available_port(server, 42300, 42400);
    if (port <= 0) {
        SKIP("Loopback port binding unavailable in this test environment");
    }
    std::jthread server_thread([&server]() { server.listen_after_bind(); });
    ScopedServerStop stop_server(server);

    const std::string base = "http://127.0.0.1:" + std::to_string(port);
    core::auth::ClaudeOAuthFlow flow(
        "test-client-id",
        base + "/oauth/authorize",
        base + "/oauth/token",
        {"user:inference"},
        42300,
        42301,
        nullptr);

    const auto token = flow.refresh("existing-refresh-token");

    REQUIRE(token.account_id == "acct-nested-id");
    REQUIRE(token.organization_id == "org-nested-id");
}

namespace {
class FastClaudeProtocol final : public ClaudeProtocol {
public:
    std::unique_ptr<ApiProtocolBase> clone() const override {
        return std::make_unique<FastClaudeProtocol>();
    }
    core::llm::transport::RetryPolicy stream_retry_policy() const noexcept override {
        return {.max_retries = 2, .initial_backoff = std::chrono::milliseconds(1),
            .minimum_delay = std::chrono::milliseconds(0), .jitter_ratio = 0};
    }
};

const std::string claude_success =
    "event: message_start\ndata: {\"message\":{\"usage\":{\"input_tokens\":10,\"cache_read_input_tokens\":20,\"cache_creation_input_tokens\":30}}}\n\n"
    "event: content_block_start\ndata: {\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"Recovered\"}}\n\n"
    "event: content_block_stop\ndata: {\"index\":0}\n\n"
    "event: message_delta\ndata: {\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":5}}\n\n"
    "event: message_stop\ndata: {}\n\n";
const std::string claude_overload =
    "event: error\ndata: {\"error\":{\"type\":\"overloaded_error\",\"message\":\"overloaded\"}}\n\n";

class RefreshingClaudeCredentials final : public core::auth::ICredentialSource {
public:
    int refreshes = 0;
    core::auth::AuthInfo get_auth() override {
        core::auth::AuthInfo auth;
        auth.properties["oauth"] = "1";
        auth.headers["Authorization"] = refreshes ? "Bearer refreshed-test-token" : "Bearer expired-test-token";
        return auth;
    }
    bool refresh_on_auth_failure() override { ++refreshes; return true; }
};

// Stands in for a protocol that rotates hosts between attempts (like
// GeminiAntigravityProtocol): the host is chosen by per-stream state.
class RotatingHostProtocol final : public GeminiCodeAssistProtocol {
public:
    explicit RotatingHostProtocol(std::string second_host)
        : second_host_(std::move(second_host)) {}

    [[nodiscard]] std::string build_url(std::string_view base_url,
                                        std::string_view model) const override {
        return GeminiCodeAssistProtocol::build_url(
            failures_ % 2 == 0 ? base_url : std::string_view(second_host_), model);
    }
    void on_response(const HttpResponse& response) override {
        if (response.status_code != 200) ++failures_;
    }
    [[nodiscard]] bool is_retryable(const HttpResponse& response) const noexcept override {
        return response.status_code == 503;
    }
    [[nodiscard]] std::unique_ptr<ApiProtocolBase> clone() const override {
        return std::make_unique<RotatingHostProtocol>(*this);
    }

private:
    std::string second_host_;
    int failures_ = 0;
};
} // namespace

TEST_CASE("Claude HTTP recovery is bounded and never replays committed output", "[integration][http][claude][hardening]") {
    struct Failure { std::string name; int status; std::string body; bool retry; bool veto = false; };
    const std::string tool_start = "event: content_block_start\ndata: {\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"call\",\"name\":\"read\",\"input\":{}}}\n\n";
    const std::string thought = "event: content_block_start\ndata: {\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"signed\"}}\n\n";
    for (const auto& failure : std::vector<Failure>{
        {"overload before output", 200, claude_overload, true},
        {"empty truncated stream", 200, "event: message_start\ndata: {\"message\":{}}\n\n", true},
        {"malformed stream", 200, "event: message_delta\ndata: broken\n\n", true},
        {"malformed tool", 200, tool_start + "event: content_block_delta\ndata: {\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\"}}\n\nevent: content_block_stop\ndata: {\"index\":0}\n\n", true},
        {"committed tool", 200, tool_start + "event: content_block_stop\ndata: {\"index\":0}\n\n" + claude_overload, false},
        {"visible text", 200, "event: content_block_delta\ndata: {\"delta\":{\"type\":\"text_delta\",\"text\":\"Partial\"}}\n\n" + claude_overload, false},
        // A thinking-only attempt persists nothing the caller kept, so the
        // request is replayed and the partial thinking is dropped.
        {"reasoning", 200, thought + "event: content_block_delta\ndata: {\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"Partial\"}}\n\n" + claude_overload, true},
        {"opaque reasoning is cleared on retry", 200, thought + "event: content_block_stop\ndata: {\"index\":0}\n\n" + claude_overload, true},
        {"server error", 500, "{}", true},
        {"overloaded HTTP", 529, "{}", true},
        {"rate limit", 429, "{\"error\":{\"type\":\"rate_limit_error\",\"message\":\"Too many requests\"}}", true},
        {"monthly cap", 429, "{\"error\":{\"type\":\"rate_limit_error\",\"message\":\"Monthly spend limit reached\"}}", false},
        {"bad request", 400, "{}", false},
        {"permission", 403, "{}", false},
        {"server retry veto", 529, "{}", false, true},
        // Even an SSE-shaped error response cannot deliver tools/text to the agent.
        {"non-success SSE body", 500, claude_success, true},
    }) {
        CAPTURE(failure.name);
        httplib::Server server;
        std::atomic<int> requests{0};
        std::mutex betas_mutex;
        std::vector<std::string> betas;
        server.Post("/v1/messages", [&](const httplib::Request& request, httplib::Response& response) {
            {
                std::lock_guard lock(betas_mutex);
                betas.push_back(request.get_header_value("anthropic-beta"));
            }
            if (++requests == 1) {
                response.status = failure.status;
                if (failure.veto) {
                    response.set_header("x-should-retry", "false");
                    response.set_header("Retry-After", "1.25");
                    response.set_header("Request-Id", "req-veto");
                }
                response.set_content(failure.body, "text/event-stream");
            } else response.set_content(claude_success, "text/event-stream");
        });
        const int port = server.bind_to_any_port("127.0.0.1");
        if (port <= 0) SKIP("Local socket bind/listen is unavailable in this environment.");
        std::jthread thread([&] { server.listen_after_bind(); });
        ScopedServerStop stop(server);
        wait_until_running(server);
        auto provider = std::make_shared<HttpLLMProvider>(std::format("http://127.0.0.1:{}", port),
            core::auth::ApiKeyCredentialSource::as_custom_header("test-key", "x-api-key"),
            "claude-haiku-5-5", std::make_unique<FastClaudeProtocol>());
        std::vector<StreamChunk> chunks;
        provider->stream_response(make_claude_request("claude-haiku-5-5"), [&](const StreamChunk& chunk) { chunks.push_back(chunk); });
        REQUIRE(requests == (failure.retry ? 2 : 1));
        {
            // The retry resends a payload carrying `thinking.block_binding`,
            // which the API rejects unless the binding beta is still sent.
            std::lock_guard lock(betas_mutex);
            for (const auto& beta : betas) {
                CHECK_THAT(beta, Catch::Matchers::ContainsSubstring("thinking-binding-controls-2026-08-01"));
            }
        }
        REQUIRE_FALSE(chunks.empty());
        CHECK(chunks.back().is_final);
        CHECK(chunks.back().is_error == !failure.retry);
        int finals = 0;
        int recovered = 0;
        for (const auto& chunk : chunks) { finals += chunk.is_final; recovered += chunk.content == "Recovered"; }
        CHECK(finals == 1);
        CHECK(recovered == (failure.retry ? 1 : 0));
        if (failure.veto) {
            CHECK(provider->get_last_rate_limit_info().retry_after == 2);
            CHECK_THAT(chunks.back().content, Catch::Matchers::ContainsSubstring("req-veto"));
        }
        if (failure.retry) {
            const auto usage = provider->get_last_usage();
            CHECK(usage.prompt_tokens == 60);
            CHECK(usage.cached_prompt_tokens == 20);
            CHECK(usage.cache_creation_prompt_tokens == 30);
        }
    }
}

namespace {
/// Gzips every body the way Claude Code does for api.anthropic.com, so the
/// transport path can be exercised against a local server. Its rejection test
/// does not latch the process, unlike ClaudeProtocol's.
class GzipEverywhereClaudeProtocol final : public ClaudeProtocol {
public:
    explicit GzipEverywhereClaudeProtocol(std::shared_ptr<std::atomic_bool> rejected)
        : rejected_(std::move(rejected)) {}
    std::unique_ptr<ApiProtocolBase> clone() const override {
        return std::make_unique<GzipEverywhereClaudeProtocol>(rejected_);
    }
    std::optional<EncodedRequestBody> encode_request_body(std::string_view payload,
                                                          std::string_view) const override {
        if (*rejected_) return std::nullopt;
        return EncodedRequestBody{.bytes = core::llm::claude::gzip_body(payload), .content_encoding = "gzip"};
    }
    bool rejects_encoded_body(const HttpResponse& response) override {
        if (!core::llm::claude::is_gzip_rejection(response.status_code, response.headers, response.body)) return false;
        *rejected_ = true;
        return true;
    }
private:
    std::shared_ptr<std::atomic_bool> rejected_;
};

[[nodiscard]] std::string maybe_gunzip(const std::string& body) {
    if (!core::utils::gzip::is_compressed(body)) return body;
    auto text = core::utils::gzip::decompress(body);
    REQUIRE(text.has_value());
    return *text;
}
} // namespace

TEST_CASE("Claude sends Claude Code's wire identity and resends a rejected gzip body plain",
          "[integration][http][claude][client]") {
    struct Seen {
        httplib::Headers headers;
        std::string body;
        std::string beta_param;
    };
    httplib::Server server;
    std::mutex mutex;
    std::vector<Seen> seen;
    int successes = 0;
    server.Post("/v1/messages", [&](const httplib::Request& request, httplib::Response& response) {
        std::lock_guard lock(mutex);
        seen.push_back({request.headers, maybe_gunzip(request.body), request.get_param_value("beta")});
        if (request.get_header_value("Content-Encoding") == "gzip") {
            // A proxy-style rejection: no Anthropic request id, no cf-ray.
            response.status = 415;
            response.set_content("unsupported media type", "text/plain");
            return;
        }
        ++successes;
        response.set_header("request-id", std::format("req_011CUwireTest{:04}", successes));
        response.set_content(
            "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_011CUwire"
                + std::to_string(successes) + "\",\"usage\":{\"input_tokens\":10}}}\n\n" + claude_success,
            "text/event-stream");
    });
    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) SKIP("Local socket bind/listen is unavailable in this environment.");
    std::jthread thread([&] { server.listen_after_bind(); });
    ScopedServerStop stop(server);
    wait_until_running(server);

    auto credentials = std::make_shared<RefreshingClaudeCredentials>();
    auto rejected = std::make_shared<std::atomic_bool>(false);
    auto provider = std::make_shared<HttpLLMProvider>(std::format("http://127.0.0.1:{}", port), credentials,
        "claude-sonnet-5-5", std::make_unique<GzipEverywhereClaudeProtocol>(rejected));
    auto request = make_claude_request("claude-sonnet-5-5", std::string(5000, 'x'));
    request.session_id = "wire-identity-" + std::to_string(port);
    std::vector<StreamChunk> chunks;
    provider->stream_response(request, [&](const StreamChunk& chunk) { chunks.push_back(chunk); });
    REQUIRE_FALSE(chunks.empty());
    CAPTURE(chunks.back().content);
    CHECK_FALSE(chunks.back().is_error);
    // The gzipped send was rejected (by the handler, or by httplib itself where
    // it is built without zlib), and the same request went out plain.
    CHECK(*rejected);

    std::unique_lock lock(mutex);
    REQUIRE(successes == 1);
    REQUIRE_FALSE(seen.empty());
    const auto header = [](const Seen& s, const char* name) {
        const auto it = s.headers.find(name);
        return it == s.headers.end() ? std::string{} : it->second;
    };
    const auto& plain = seen.back();
    CHECK(header(plain, "Content-Encoding").empty());
    CHECK(plain.body.starts_with(R"({"model":"claude-sonnet-5-5","messages":[)"));
    CHECK_THAT(plain.body, !Catch::Matchers::ContainsSubstring("cch=00000;"));
    if (seen.size() == 2) {
        CHECK(header(seen[0], "Content-Encoding") == "gzip");
        CHECK_THAT(seen[0].body, Catch::Matchers::ContainsSubstring("cch=00000;"));
        // The plain resend is the same request, not a retry.
        CHECK(header(seen[0], "x-stainless-retry-count") == "0");
    }
    for (const auto& s : seen) {
        CHECK(s.beta_param == "true");
        CHECK(header(s, "User-Agent") == "claude-cli/2.1.353 (external, cli)");
        CHECK(header(s, "x-app") == "cli");
        CHECK(header(s, "Accept") == "application/json");
        CHECK(header(s, "anthropic-dangerous-direct-browser-access") == "true");
        CHECK(header(s, "x-stainless-package-version") == "0.128.0");
        CHECK(header(s, "x-stainless-retry-count") == "0");
        CHECK(header(s, "x-claude-code-session-id").size() == 36);
        // Sent to Anthropic's own endpoint only.
        CHECK(header(s, "x-claude-code-request-class").empty());
        CHECK(header(s, "x-claude-code-prompt-id").empty());
        CHECK(header(s, "x-client-request-id").empty());
        CHECK(header(s, "Authorization") == "Bearer expired-test-token");
        CHECK_THAT(header(s, "anthropic-beta"), Catch::Matchers::StartsWith("claude-code-20250219,oauth-2025-04-20,"));
    }
    const auto session = header(plain, "x-claude-code-session-id");

    // The next request of the conversation names the previous response.
    request.messages.push_back({.role = "assistant", .content = "Recovered"});
    request.messages.push_back({.role = "user", .content = "Next"});
    chunks.clear();
    seen.clear();
    lock.unlock();
    provider->stream_response(request, [&](const StreamChunk& chunk) { chunks.push_back(chunk); });
    lock.lock();
    REQUIRE(seen.size() == 1);
    CHECK(header(seen[0], "Content-Encoding").empty());
    CHECK(header(seen[0], "x-claude-code-session-id") == session);
    CHECK_THAT(seen[0].body, Catch::Matchers::ContainsSubstring("cc_prev_req=req_011CUwireTest0001;"));
    CHECK_THAT(seen[0].body, Catch::Matchers::ContainsSubstring(R"("diagnostics":{"previous_message_id":"msg_011CUwire1"})"));
    CHECK_THAT(seen[0].body, Catch::Matchers::ContainsSubstring("cc_prompt_index=2; cc_turn_index=2;"));
}

TEST_CASE("Claude OAuth refresh happens once and cancellation stops retry backoff", "[integration][http][claude][hardening][oauth]") {
    bool cancel = false;
    bool reject_refreshed = false;
    SECTION("refresh succeeds") {}
    SECTION("refresh remains rejected") { reject_refreshed = true; }
    SECTION("cancel during backoff") { cancel = true; }
    httplib::Server server;
    std::atomic<int> requests{0};
    std::vector<std::string> auth_headers;
    server.Post("/v1/messages", [&](const httplib::Request& request, httplib::Response& response) {
        auth_headers.push_back(request.get_header_value("Authorization"));
        const auto attempt = ++requests;
        if (cancel) { response.status = 529; response.set_content("{}", "application/json"); }
        else if (attempt == 1 || reject_refreshed) {
            response.status = 401;
            response.set_content(R"({"error":{"type":"authentication_error","message":"Expired token"}})", "application/json");
        } else response.set_content(claude_success, "text/event-stream");
    });
    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) SKIP("Local socket bind/listen is unavailable in this environment.");
    std::jthread thread([&] { server.listen_after_bind(); });
    ScopedServerStop stop(server);
    wait_until_running(server);
    auto credentials = std::make_shared<RefreshingClaudeCredentials>();
    auto provider = std::make_shared<HttpLLMProvider>(std::format("http://127.0.0.1:{}", port), credentials,
        "claude-haiku-5-5", std::make_unique<FastClaudeProtocol>());
    std::vector<StreamChunk> chunks;
    provider->stream_response(make_claude_request("claude-haiku-5-5"), [&](const StreamChunk& chunk) {
        chunks.push_back(chunk);
        if (cancel && chunk.reset_attempt) provider->cancel();
    });
    CHECK(requests == (cancel ? 1 : 2));
    CHECK(credentials->refreshes == (cancel ? 0 : 1));
    REQUIRE_FALSE(chunks.empty());
    CHECK(chunks.back().is_final);
    CHECK(chunks.back().is_error == reject_refreshed);
    if (!cancel) CHECK(auth_headers.back() == "Bearer refreshed-test-token");
}

TEST_CASE("Agent stops a long Claude 429 retry after switching to Grok",
          "[integration][http][agent][stop][claude][grok][regression]") {
    httplib::Server server;
    std::atomic<int> claude_requests{0};
    std::atomic<int> grok_requests{0};
    server.Post("/v1/messages", [&](const httplib::Request&, httplib::Response& response) {
        ++claude_requests;
        response.status = 429;
        // The longest wait a retry still sleeps through.
        response.set_header("Retry-After", "60");
        response.set_content(
            R"({"error":{"type":"rate_limit_error","message":"Too many requests"}})",
            "application/json");
    });
    server.Post("/v1/responses", [&](const httplib::Request&, httplib::Response& response) {
        ++grok_requests;
        response.set_content(
            "event: response.output_text.delta\n"
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"Grok resumed\"}\n\n"
            "event: response.completed\n"
            "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_resumed\",\"usage\":{\"input_tokens\":3,\"output_tokens\":2}}}\n\n",
            "text/event-stream");
    });
    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) SKIP("Local socket bind/listen is unavailable in this environment.");
    std::jthread server_thread([&] { server.listen_after_bind(); });
    ScopedServerStop stop_server(server);
    wait_until_running(server);

    const std::string base = std::format("http://127.0.0.1:{}", port);
    auto credentials = core::auth::ApiKeyCredentialSource::as_bearer("test-key");
    auto claude = std::make_shared<HttpLLMProvider>(
        base, credentials, "claude-sonnet-4-6", std::make_unique<ClaudeProtocol>());
    auto grok = std::make_shared<HttpLLMProvider>(
        base + "/v1", credentials, "grok-4.7", std::make_unique<GrokResponsesProtocol>());
    auto agent = std::make_shared<core::agent::Agent>(
        claude,
        core::tools::ToolManager::get_instance(),
        test_support::make_workspace_session_context());
    agent->set_active_model("claude-sonnet-4-6");

    std::promise<void> retry_started;
    auto retry_ready = retry_started.get_future();
    std::atomic<bool> retry_signalled{false};
    core::agent::Agent::TurnCallbacks callbacks;
    callbacks.on_attempt_reset = [&] {
        if (!retry_signalled.exchange(true)) retry_started.set_value();
    };
    std::atomic<int> done_calls{0};
    std::string stopped_output;
    auto worker = std::async(std::launch::async, [&] {
        agent->send_message("start on Claude",
            [&](const std::string& text) { stopped_output += text; },
            [](auto, auto) {}, [&] { ++done_calls; }, callbacks);
    });
    const bool saw_retry = retry_ready.wait_for(std::chrono::seconds(3))
        == std::future_status::ready;
    if (!saw_retry) {
        claude->cancel();
        worker.wait();
    }
    REQUIRE(saw_retry);
    CHECK(worker.wait_for(std::chrono::seconds(0)) == std::future_status::timeout);

    agent->set_provider(grok);
    agent->set_active_model("grok-4.7");
    agent->request_stop();
    const bool stopped = worker.wait_for(std::chrono::seconds(3))
        == std::future_status::ready;
    // Also release the original provider if this regression ever returns, so
    // the test reports a failure without waiting a minute for Retry-After.
    if (!stopped) claude->cancel();
    worker.get();
    REQUIRE(stopped);
    CHECK_FALSE(agent->turn_in_progress());
    CHECK(done_calls == 1);
    CHECK_THAT(stopped_output, Catch::Matchers::ContainsSubstring("Generation stopped by user"));
    CHECK(grok_requests == 0);

    std::string resumed_output;
    agent->send_message("continue on Grok",
        [&](const std::string& text) { resumed_output += text; },
        [](auto, auto) {}, [&] { ++done_calls; });
    CHECK_THAT(resumed_output, Catch::Matchers::ContainsSubstring("Grok resumed"));
    CHECK(claude_requests == 1);
    CHECK(grok_requests == 1);
    CHECK(done_calls == 2);
    CHECK_FALSE(agent->turn_in_progress());
    CHECK_FALSE(agent->last_turn_failed());
}

TEST_CASE("A Claude 429 whose Retry-After is far off fails at once instead of sleeping",
          "[integration][http][claude][retry][regression]") {
    // A subscription window that ran out answered 429 with Retry-After: 520.
    // Every session slept through it, three times over, with no way out but
    // Esc.
    httplib::Server server;
    std::atomic<int> requests{0};
    server.Post("/v1/messages", [&](const httplib::Request&, httplib::Response& response) {
        ++requests;
        response.status = 429;
        response.set_header("Retry-After", "520");
        response.set_content(
            R"({"error":{"type":"rate_limit_error","message":"Too many requests"}})",
            "application/json");
    });
    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) SKIP("Local socket bind/listen is unavailable in this environment.");
    std::jthread server_thread([&] { server.listen_after_bind(); });
    ScopedServerStop stop_server(server);
    wait_until_running(server);

    auto provider = std::make_shared<HttpLLMProvider>(
        std::format("http://127.0.0.1:{}", port),
        core::auth::ApiKeyCredentialSource::as_bearer("test-key"),
        "claude-sonnet-4-6", std::make_unique<ClaudeProtocol>());
    std::vector<StreamChunk> chunks;
    auto worker = std::async(std::launch::async, [&] {
        provider->stream_response(make_claude_request("claude-sonnet-4-6"),
                                  [&](const StreamChunk& chunk) { chunks.push_back(chunk); });
    });
    const bool returned = worker.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
    if (!returned) provider->cancel();
    worker.get();
    REQUIRE(returned);
    CHECK(requests == 1);
    CHECK(std::ranges::none_of(chunks, [](const StreamChunk& c) { return c.reset_attempt; }));
    REQUIRE_FALSE(chunks.empty());
    CHECK(chunks.back().is_final);
    CHECK(chunks.back().is_error);
    std::string text;
    for (const auto& chunk : chunks) text += chunk.content;
    CHECK_THAT(text, Catch::Matchers::ContainsSubstring("Retry-After: 520"));
}

TEST_CASE("Shared HTTP transport isolates error bodies and trusts a completed stream",
          "[integration][http][transport-hardening]") {
    bool disconnect_after_completion = false;
    SECTION("error bodies cannot emit model output") {}
    SECTION("late disconnect cannot turn completion into an error") { disconnect_after_completion = true; }
    for (const bool anthropic : {false, true}) {
        CAPTURE(anthropic, disconnect_after_completion);
        const std::string body = anthropic ? claude_success
            : "data: {\"choices\":[{\"delta\":{\"content\":\"Recovered\"}}]}\n\ndata: [DONE]\n\n";
        httplib::Server server;
        std::atomic<int> requests{0};
        server.Post(anthropic ? "/v1/messages" : "/chat/completions",
            [&](const httplib::Request&, httplib::Response& response) {
                const int attempt = ++requests;
                if (disconnect_after_completion) {
                    response.set_chunked_content_provider("text/event-stream",
                        [body](std::size_t offset, httplib::DataSink& sink) {
                            if (offset == 0) sink.write(body.data(), body.size());
                            // Close without the HTTP chunk terminator, after the API's
                            // terminal event. libcurl reports a partial transfer.
                            return false;
                        });
                } else {
                    response.status = attempt == 1 ? 500 : 200;
                    response.set_content(body, "text/event-stream");
                }
            });
        const int port = server.bind_to_any_port("127.0.0.1");
        if (port <= 0) SKIP("Local socket bind/listen is unavailable in this environment.");
        std::jthread thread([&] { server.listen_after_bind(); });
        ScopedServerStop stop(server);
        wait_until_running(server);
        std::unique_ptr<ApiProtocolBase> protocol;
        if (anthropic) protocol = std::make_unique<FastClaudeProtocol>();
        else protocol = std::make_unique<RetryableServerErrorProtocol>();
        auto provider = std::make_shared<HttpLLMProvider>(std::format("http://127.0.0.1:{}", port),
            core::auth::ApiKeyCredentialSource::as_custom_header("test-key", "x-api-key"),
            anthropic ? "claude-haiku-5-5" : "gpt-4o", std::move(protocol));
        std::vector<StreamChunk> chunks;
        provider->stream_response(make_claude_request(anthropic ? "claude-haiku-5-5" : "gpt-4o"),
            [&](const StreamChunk& chunk) { chunks.push_back(chunk); });
        CHECK(requests == (disconnect_after_completion ? 1 : 2));
        int finals = 0;
        int recovered = 0;
        for (const auto& chunk : chunks) {
            CHECK_FALSE(chunk.is_error);
            finals += chunk.is_final;
            recovered += chunk.content == "Recovered";
        }
        CHECK(finals == 1);
        CHECK(recovered == 1);
    }
}

TEST_CASE("HttpLLMProvider re-resolves the protocol URL on retry",
          "[integration][http][retry]") {
    httplib::Server first;
    httplib::Server second;
    std::atomic<int> first_hits{0};
    std::atomic<int> second_hits{0};
    first.Post("/v1internal:streamGenerateContent",
               [&](const httplib::Request&, httplib::Response& res) {
        ++first_hits;
        res.status = 503;
        res.set_content(R"({"error":{"message":"unavailable"}})", "application/json");
    });
    second.Post("/v1internal:streamGenerateContent",
                [&](const httplib::Request&, httplib::Response& res) {
        ++second_hits;
        res.set_content(
            "data: {\"response\":{\"candidates\":[{\"content\":{\"parts\":"
            "[{\"text\":\"from-second\"}]},\"finishReason\":\"STOP\"}]}}\n\n",
            "text/event-stream");
    });
    const int first_port = first.bind_to_any_port("127.0.0.1");
    const int second_port = second.bind_to_any_port("127.0.0.1");
    if (first_port <= 0 || second_port <= 0) {
        SKIP("Local socket bind/listen is unavailable in this environment.");
    }
    std::jthread first_thread([&first]() { first.listen_after_bind(); });
    std::jthread second_thread([&second]() { second.listen_after_bind(); });
    ScopedServerStop stop_first(first);
    ScopedServerStop stop_second(second);
    wait_until_running(first);
    wait_until_running(second);

    auto provider = std::make_shared<HttpLLMProvider>(
        std::format("http://127.0.0.1:{}", first_port),
        core::auth::ApiKeyCredentialSource::as_bearer("test-token"),
        "gemini-2.5-flash",
        std::make_unique<RotatingHostProtocol>(
            std::format("http://127.0.0.1:{}", second_port)));

    ChatRequest request;
    request.model = "gemini-2.5-flash";
    request.messages.push_back(Message{.role = "user", .content = "Hello"});
    std::vector<StreamChunk> chunks;
    provider->stream_response(
        request, [&](const StreamChunk& chunk) { chunks.push_back(chunk); });

    CHECK(first_hits.load() == 1);
    CHECK(second_hits.load() == 1);
    CHECK(std::ranges::any_of(chunks, [](const StreamChunk& chunk) {
        return chunk.content == "from-second";
    }));
}

TEST_CASE("Shared HTTP authentication recovery replaces URL and payload credentials",
          "[integration][http][regression][oauth]") {
    class RetryingGeminiProtocol final : public GeminiCodeAssistProtocol {
    public:
        bool is_retryable(const HttpResponse& response) const noexcept override {
            return response.status_code == 503;
        }
        std::unique_ptr<ApiProtocolBase> clone() const override {
            return std::make_unique<RetryingGeminiProtocol>(*this);
        }
    };
    class Credentials final : public core::auth::ICredentialSource {
    public:
        int refreshes = 0;
        core::auth::AuthInfo get_auth() override {
            const std::string value = refreshes ? "fresh" : "expired";
            return {.headers = {{"Authorization", "Bearer " + value}},
                    .query_params = {{"key", value}},
                    .properties = {{"project_id", value}}};
        }
        bool refresh_on_auth_failure() override { ++refreshes; return true; }
    };
    auto credentials = std::make_shared<Credentials>();
    httplib::Server server;
    std::atomic<int> requests{0};
    server.Post("/v1internal:streamGenerateContent", [&](const auto& request, auto& response) {
        const int attempt = ++requests;
        const std::string value = attempt == 1 ? "expired" : "fresh";
        CHECK(request.get_header_value("Authorization") == "Bearer " + value);
        CHECK(request.get_param_value("key") == value);
        CHECK(request.body.find("\"project\":\"" + value + "\"") != std::string::npos);
        response.status = attempt == 1 ? 401 : attempt == 2 ? 503 : 200;
        response.set_content(attempt < 3 ? "{}"
            : "data: {\"response\":{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"recovered\"}]},\"finishReason\":\"STOP\"}]}}\n\n",
            "text/event-stream");
    });
    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) SKIP("Local sockets unavailable");
    std::jthread thread([&] { server.listen_after_bind(); });
    ScopedServerStop stop(server);
    wait_until_running(server);
    HttpStreamTransportOptions options;
    options.retries.initial_backoff = std::chrono::milliseconds(1);
    options.retries.minimum_delay = std::chrono::milliseconds(0);
    options.retries.jitter_ratio = 0;
    auto provider = std::make_shared<HttpLLMProvider>(
        std::format("http://127.0.0.1:{}", port), credentials, "gemini-2.5-flash",
        std::make_unique<RetryingGeminiProtocol>(), core::config::ApiType::Unknown,
        "", nullptr, nullptr, "", options);
    ChatRequest request;
    request.messages = {{.role = "user", .content = "hello"}};
    std::string text;
    int terminals = 0;
    provider->stream_response(request, [&](const auto& chunk) {
        CHECK_FALSE(chunk.is_error);
        if (!chunk.reset_attempt) text += chunk.content;
        terminals += chunk.is_final;
    });
    CHECK(requests == 3);
    CHECK(credentials->refreshes == 1);
    CHECK(text == "recovered");
    CHECK(terminals == 1);
}

TEST_CASE("An error status is acted on when its body stalls",
          "[integration][http][timeout][oauth][regression]") {
    struct Credentials final : core::auth::ICredentialSource {
        std::atomic<int> refreshes{0};
        core::auth::AuthInfo get_auth() override {
            return {.headers = {{"Authorization", refreshes ? "Bearer new" : "Bearer old"}}};
        }
        bool refresh_on_auth_failure() override { ++refreshes; return true; }
    };
    httplib::Server server;
    std::atomic<int> requests{0};
    std::atomic<bool> release{false};
    server.Post("/responses", [&](const httplib::Request& req, httplib::Response& res) {
        ++requests;
        if (req.get_header_value("Authorization") == "Bearer new") {
            res.set_content(
                "data: {\"type\":\"response.output_text.delta\",\"delta\":\"recovered\"}\n\n"
                "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"r\"}}\n\n",
                "text/event-stream");
            return;
        }
        res.status = 401;
        res.set_content_provider(1000, "application/json",
            [&, sent = false](std::size_t, std::size_t, httplib::DataSink& sink) mutable {
                if (!sent) { sent = true; return sink.write("{", 1); }
                for (int i = 0; i < 100 && !release; ++i) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(20));
                }
                return false;
            });
    });
    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) SKIP("Local sockets unavailable");
    std::jthread thread([&] { server.listen_after_bind(); });
    ScopedServerStop stop(server);
    wait_until_running(server);
    HttpStreamTransportOptions options;
    options.timeouts = {.response_start = std::chrono::seconds(2),
                        .inactivity = std::chrono::milliseconds(150)};
    // The rejected token must not be sent again while retries remain.
    options.retries.max_retries = 2;
    options.retries.initial_backoff = std::chrono::milliseconds(1);
    options.retries.minimum_delay = std::chrono::milliseconds(0);
    auto credentials = std::make_shared<Credentials>();
    auto provider = std::make_shared<HttpLLMProvider>(
        std::format("http://127.0.0.1:{}", port), credentials, "gpt-6.2-sol",
        std::make_unique<protocols::OpenAIResponsesProtocol>(), core::config::ApiType::Unknown,
        "", nullptr, nullptr, "", options);
    ChatRequest request;
    request.model = "gpt-6.2-sol";
    request.messages = {{.role = "user", .content = "hello"}};
    std::string text;
    provider->stream_response(request, [&](const StreamChunk& chunk) {
        CHECK_FALSE(chunk.is_error);
        text += chunk.content;
    });
    release = true;
    CHECK(credentials->refreshes == 1);
    CHECK(requests == 2);
    CHECK(text == "recovered");
}

TEST_CASE("A Gemini stream without a finish reason was cut, not finished",
          "[integration][http][gemini][regression]") {
    httplib::Server server;
    std::atomic<int> requests{0};
    std::string first_reply;
    server.Post("/v1beta/models/gemini-4-hydrogen:streamGenerateContent",
                [&](const httplib::Request&, httplib::Response& res) {
        res.set_content(++requests == 1 ? first_reply
            : R"(data: {"candidates":[{"content":{"parts":[{"text":"whole"}]},"finishReason":"STOP"}]})" "\n\n",
            "text/event-stream");
    });
    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) SKIP("Local sockets unavailable");
    std::jthread thread([&] { server.listen_after_bind(); });
    ScopedServerStop stop(server);
    wait_until_running(server);
    HttpStreamTransportOptions options;
    options.retries.initial_backoff = std::chrono::milliseconds(1);
    options.retries.minimum_delay = std::chrono::milliseconds(0);
    auto provider = std::make_shared<HttpLLMProvider>(
        std::format("http://127.0.0.1:{}", port),
        core::auth::ApiKeyCredentialSource::as_bearer("test-token"), "gemini-4-hydrogen",
        std::make_unique<GeminiProtocol>(), core::config::ApiType::Unknown,
        "", nullptr, nullptr, "", options);
    ChatRequest request;
    request.messages = {{.role = "user", .content = "hello"}};
    std::string text;
    StreamChunk last;
    const auto run = [&] {
        provider->stream_response(request, [&](const StreamChunk& chunk) {
            if (chunk.reset_attempt) text.clear();
            else text += chunk.content;
            if (chunk.is_final) last = chunk;
        });
    };

    SECTION("a cut while thinking is sent again") {
        first_reply = R"(data: {"candidates":[{"content":{"parts":[{"text":"hm","thought":true}]}}]})" "\n\n";
        run();
        CHECK(requests == 2);
        CHECK_FALSE(last.is_error);
        CHECK(text == "whole");
    }
    SECTION("a cut answer is reported as one to continue") {
        first_reply = R"(data: {"candidates":[{"content":{"parts":[{"text":"partial"}]}}]})" "\n\n";
        run();
        CHECK(requests == 1);
        CHECK(last.transport_cut);
    }
    SECTION("the output limit reaches the agent") {
        first_reply = R"(data: {"candidates":[{"content":{"parts":[{"text":"partial"}]},"finishReason":"MAX_TOKENS"}]})" "\n\n";
        run();
        CHECK(requests == 1);
        CHECK(text == "partial");
        CHECK(last.stop_reason == "max_tokens");
    }
}

TEST_CASE("Codex HTTP streams require completion and recover transient failures",
          "[integration][http][openai][codex][regression]") {
    std::string failure;
    bool permanent = false;
    bool exhausted = false;
    SECTION("clean EOF after partial output") {
        failure = "data: {\"type\":\"response.output_text.delta\",\"delta\":\"partial\"}\n\n";
    }
    SECTION("clean EOF after a provisional tool") {
        failure = "data: {\"type\":\"response.output_item.done\",\"item\":{\"type\":\"function_call\",\"call_id\":\"unsafe\",\"name\":\"exec\",\"arguments\":\"{}\"}}\n\n";
    }
    SECTION("temporary backend error after reasoning") {
        failure = "data: {\"type\":\"response.output_item.done\",\"item\":{\"type\":\"reasoning\",\"encrypted_content\":\"discard\"}}\n\n"
                  "data: {\"type\":\"response.failed\",\"response\":{\"error\":{\"code\":\"server_error\",\"message\":\"temporary\"}}}\n\n";
    }
    SECTION("permanent quota error") {
        permanent = true;
        failure = "data: {\"type\":\"response.failed\",\"response\":{\"error\":{\"code\":\"insufficient_quota\",\"message\":\"quota\"}}}\n\n";
    }
    SECTION("truncation exhausts the retry budget") { exhausted = true; }
    httplib::Server server;
    std::atomic<int> attempts{0};
    server.Post("/v1/responses", [&](const auto&, auto& response) {
        if (++attempts == 1 || permanent || exhausted) {
            response.set_content(failure, "text/event-stream");
        } else {
            response.set_content(
                "data: {\"type\":\"response.output_text.delta\",\"delta\":\"complete\"}\n\n"
                "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_ok\",\"usage\":{\"input_tokens\":3,\"output_tokens\":1}}}\n\n", "text/event-stream");
        }
    });
    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) SKIP("Local socket bind/listen is unavailable in this environment.");
    std::jthread thread([&] { server.listen_after_bind(); });
    ScopedServerStop stop(server);
    wait_until_running(server);
    HttpStreamTransportOptions options;
    options.retries.max_retries = 1;
    options.retries.retry_only_before_output = false;
    options.retries.initial_backoff = std::chrono::milliseconds(1);
    options.retries.minimum_delay = std::chrono::milliseconds(0);
    options.retries.jitter_ratio = 0;
    auto provider = std::make_shared<HttpLLMProvider>(
        std::format("http://127.0.0.1:{}/v1", port),
        core::auth::ApiKeyCredentialSource::as_bearer("mock"), "gpt-5.6-sol",
        std::make_unique<CodexResponsesProtocol>(), core::config::ApiType::OpenAI,
        "codex-regression", nullptr, nullptr, "codex-regression", options);
    ChatRequest request;
    request.model = "gpt-5.6-sol";
    request.messages = {{.role = "user", .content = "run"}};
    std::vector<StreamChunk> chunks;
    std::string committed;
    std::vector<ToolCall> tools;
    std::vector<ContinuationItem> continuation;
    provider->stream_response(request, [&](const auto& chunk) {
        chunks.push_back(chunk);
        if (chunk.reset_attempt) { committed.clear(); tools.clear(); continuation.clear(); return; }
        committed += chunk.content;
        tools.insert(tools.end(), chunk.tools.begin(), chunk.tools.end());
        continuation.insert(continuation.end(), chunk.continuation_items.begin(), chunk.continuation_items.end());
    });
    CHECK(attempts == (permanent ? 1 : 2));
    REQUIRE_FALSE(chunks.empty());
    CHECK(std::ranges::count_if(chunks, [](const auto& c) { return c.is_final; }) == 1);
    CHECK(chunks.back().is_error == (permanent || exhausted));
    if (!permanent && !exhausted) {
        CHECK(committed == "complete");
        CHECK(tools.empty());
        CHECK(continuation.empty());
        CHECK(provider->get_last_usage().completion_tokens == 1);
    }
}

TEST_CASE("Codex WebSocket failure recovery falls back safely and honors permanent errors",
          "[integration][http][transport][websocket][codex][regression]") {
    if (!core::llm::transport::CurlWebSocketTransport::runtime_supports_url("ws://127.0.0.1/")) {
        SKIP("WebSocket transport unavailable");
    }
    bool disconnect = false;
    bool tool_started = false;
    SECTION("disconnect after visible output continues without replay") { disconnect = true; }
    SECTION("disconnect inside a provisional tool cannot continue the prefix") {
        disconnect = true;
        tool_started = true;
    }
    bool permanent = false;
    bool server_delay = false;
    bool warmup = false;
    bool veto = false;
    SECTION("retry budget exhausted then HTTP succeeds") {}
    SECTION("permanent quota rejection stops immediately") { permanent = true; }
    SECTION("server delay survives reconnect and fallback") { server_delay = true; }
    SECTION("permanent warmup rejection stops immediately") { permanent = true; warmup = true; }
    SECTION("server veto stops a transient generation failure") { veto = true; }
    SECTION("server veto stops a transient warmup failure") { veto = true; warmup = true; }
    httplib::Server server;
    std::atomic<int> sockets{0}, posts{0};
    server.WebSocket("/v1/responses", [&](const auto&, httplib::ws::WebSocket& socket) {
        ++sockets;
        socket.set_read_timeout(std::chrono::seconds(2));
        std::string message;
        if (socket.read(message) != httplib::ws::Text) return;
        socket.send(R"({"type":"response.output_text.delta","delta":"provisional"})");
        if (tool_started) {
            socket.send(R"({"type":"response.output_item.added","item":{"type":"function_call","name":"read"}})");
        }
        if (disconnect) return;
        socket.send(std::string{R"({"type":"response.failed",)"}
            + (server_delay ? R"("headers":{"Retry-After":"1"},)" : "")
            + (veto ? R"("headers":{"x-should-retry":"false"},)" : "")
            + R"("response":{"error":{"code":")" + (permanent ? "insufficient_quota" : "server_error")
            + R"(","message":"failure"}}})");
    });
    server.Post("/v1/responses", [&](const auto& request, auto& response) {
        ++posts;
        CHECK(request.body.find("original request") != std::string::npos);
        CHECK(request.body.find("previous_response_id") == std::string::npos);
        response.set_content(
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"HTTP recovered\"}\n\n"
            "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_http\"}}\n\n", "text/event-stream");
    });
    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) SKIP("Local sockets unavailable");
    std::jthread thread([&] { server.listen_after_bind(); });
    ScopedServerStop stop(server);
    wait_until_running(server);
    HttpStreamTransportOptions options;
    options.retries.max_retries = 1;
    options.retries.retry_only_before_output = disconnect;
    options.retries.initial_backoff = std::chrono::milliseconds(1);
    options.retries.minimum_delay = std::chrono::milliseconds(0);
    options.retries.jitter_ratio = 0;
    auto provider = std::make_shared<HttpLLMProvider>(
        std::format("http://127.0.0.1:{}/v1", port), nullptr, "gpt-5.6-sol",
        std::make_unique<CodexResponsesProtocol>(), core::config::ApiType::Unknown,
        "", nullptr, nullptr, "", options);
    ChatRequest request;
    request.model = "gpt-5.6-sol";
    request.messages = {{.role = "user", .content = "original request"}};
    if (warmup) request.transport_turn_id = "warmup-rejection";
    int terminals = 0;
    bool error = false;
    std::string text;
    const auto started = std::chrono::steady_clock::now();
    provider->stream_response(request, [&](const auto& chunk) {
        if (chunk.is_error || chunk.reset_attempt) {
            REQUIRE(chunk.failure_info);
            CHECK(chunk.failure_info->transport == "websocket");
            CHECK(chunk.failure_info->cause == (disconnect ? "stream_interrupted" : "provider_error"));
            CHECK(chunk.transport_cut == (disconnect && !tool_started));
            if (disconnect) CHECK(chunk.failure_info->action == (tool_started ? "stop" : "return_prefix"));
        }
        if (chunk.reset_attempt) { text.clear(); return; }
        text += chunk.content;
        terminals += chunk.is_final;
        error |= chunk.is_error;
    });
    if (disconnect) {
        CHECK(sockets == 1);
        CHECK(posts == 0);
        CHECK(error);
        CHECK(terminals == 1);
        CHECK(text.starts_with("provisional"));
        return;
    }
    if (permanent || veto) {
        CHECK(text.find("Provider") != std::string::npos);
        CHECK(text.find("WebSocket stream failed") == std::string::npos);
    }
    CHECK(sockets == (permanent || veto ? 1 : 2));
    CHECK(posts == (permanent || veto ? 0 : 1));
    CHECK(terminals == 1);
    CHECK(error == (permanent || veto));
    if (!permanent && !veto) CHECK(text == "HTTP recovered");
    if (server_delay) CHECK(std::chrono::steady_clock::now() - started >= std::chrono::seconds(2));
}

TEST_CASE("Codex WebSocket authentication refresh reconnects with replacement credentials",
          "[integration][http][transport][websocket][codex][regression][oauth]") {
    if (!core::llm::transport::CurlWebSocketTransport::runtime_supports_url("ws://127.0.0.1/")) {
        SKIP("WebSocket transport unavailable");
    }
    class Credentials final : public core::auth::ICredentialSource {
    public:
        int refreshes = 0;
        core::auth::AuthInfo get_auth() override {
            return {.headers = {{"Authorization", refreshes ? "Bearer fresh" : "Bearer expired"}}};
        }
        bool refresh_on_auth_failure() override { ++refreshes; return true; }
    };
    auto credentials = std::make_shared<Credentials>();
    httplib::Server server;
    std::atomic<int> rejected{0}, sockets{0};
    server.set_pre_routing_handler([&](const auto& request, auto& response) {
        if (request.get_header_value("Authorization") == "Bearer expired") {
            ++rejected;
            response.status = 401;
            response.set_content("expired", "text/plain");
            return httplib::Server::HandlerResponse::Handled;
        }
        return httplib::Server::HandlerResponse::Unhandled;
    });
    server.WebSocket("/v1/responses", [&](const auto& request, httplib::ws::WebSocket& socket) {
        CHECK(request.get_header_value("Authorization") == "Bearer fresh");
        ++sockets;
        socket.set_read_timeout(std::chrono::seconds(2));
        std::string message;
        if (socket.read(message) != httplib::ws::Text) return;
        socket.send(R"({"type":"response.output_text.delta","delta":"authenticated"})");
        socket.send(R"({"type":"response.completed","response":{"id":"resp_auth"}})");
    });
    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) SKIP("Local sockets unavailable");
    std::jthread thread([&] { server.listen_after_bind(); });
    ScopedServerStop stop(server);
    wait_until_running(server);
    auto provider = std::make_shared<HttpLLMProvider>(
        std::format("http://127.0.0.1:{}/v1", port), credentials, "gpt-5.6-sol",
        std::make_unique<CodexResponsesProtocol>());
    ChatRequest request;
    request.model = "gpt-5.6-sol";
    request.messages = {{.role = "user", .content = "hello"}};
    std::string text;
    bool error = false;
    provider->stream_response(request, [&](const auto& chunk) { text += chunk.content; error |= chunk.is_error; });
    CHECK_FALSE(error);
    CHECK(text == "authenticated");
    CHECK(rejected == 1);
    CHECK(sockets == 1);
    CHECK(credentials->refreshes == 1);
}

namespace {
[[nodiscard]] std::string claude_thread_reply(std::string_view id, std::string_view text) {
    return std::format(
        "event: message_start\ndata: {{\"type\":\"message_start\",\"message\":{{\"id\":\"{}\",\"usage\":{{\"input_tokens\":10}}}}}}\n\n"
        "event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}\n\n"
        "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"text_delta\",\"text\":\"{}\"}}}}\n\n"
        "event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":0}}\n\n"
        "event: message_delta\ndata: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"end_turn\"}},\"usage\":{{\"output_tokens\":2}}}}\n\n"
        "event: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n",
        id, text);
}

/// Runs one agent-loop request and returns the reply as the agent stores it.
[[nodiscard]] Message run_thread_turn(HttpLLMProvider& provider, const ChatRequest& request) {
    Message reply{.role = "assistant"};
    bool failed = false;
    provider.stream_response(request, [&](const StreamChunk& chunk) {
        if (chunk.is_error) failed = true;
        reply.content += chunk.content;
        reply.continuation_items.insert(reply.continuation_items.end(), chunk.continuation_items.begin(),
                                        chunk.continuation_items.end());
    });
    CHECK_FALSE(failed);
    return reply;
}

[[nodiscard]] ChatRequest thread_turn_request(std::vector<Message> messages) {
    ChatRequest request = make_claude_request("claude-sonnet-5-5");
    request.messages = std::move(messages);
    request.session_id = "thread-ladder";
    request.continuation_scope = "thread-ladder";
    request.prompt_plan.append({
        .kind = core::context::ContextLayerKind::RuntimeInstructions,
        .stability = core::context::PromptStability::Stable,
        .name = "runtime",
        .content = "You are Filo",
    });
    // Agent requests carry tools, which also keeps the top-level cache_control
    // (a fixed field) on from the first request.
    request.tools.push_back(Tool{.function = {.name = "read", .description = "Read a file"}});
    return request;
}
} // namespace

TEST_CASE("Claude message threads fall back to the plain request on every rejection",
          "[integration][http][claude][threads]") {
    struct Seen {
        std::string body;
        std::string beta;
    };
    httplib::Server server;
    std::mutex mutex;
    std::vector<Seen> seen;
    // How the fake server treats a request that carries `thread`.
    enum class Mode { lose_threads, refuse_threads } mode = Mode::lose_threads;
    int replies = 0;
    server.Post("/v1/messages", [&](const httplib::Request& request, httplib::Response& response) {
        std::lock_guard lock(mutex);
        const auto body = maybe_gunzip(request.body);
        seen.push_back({body, request.get_header_value("anthropic-beta")});
        const bool continues = body.find(R"("type":"continue")") != std::string::npos;
        const bool threaded = body.find(R"("thread":)") != std::string::npos;
        if (mode == Mode::lose_threads && continues) {
            response.status = 404;
            response.set_content(
                R"({"type":"error","error":{"type":"not_found_error","message":"thread not found","details":{"error_code":"thread_not_found"}}})",
                "application/json");
            return;
        }
        if (mode == Mode::refuse_threads && threaded) {
            response.status = 400;
            response.set_content(R"({"type":"error","error":{"type":"invalid_request_error","message":"thread: Extra inputs are not permitted"}})",
                                 "application/json");
            return;
        }
        ++replies;
        response.set_content(claude_thread_reply(std::format("msg_{}", replies), "ok"), "text/event-stream");
    });
    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) SKIP("Local socket bind/listen is unavailable in this environment.");
    std::jthread thread([&] { server.listen_after_bind(); });
    ScopedServerStop stop(server);
    wait_until_running(server);

    auto provider = std::make_shared<HttpLLMProvider>(
        std::format("http://127.0.0.1:{}", port), std::make_shared<RefreshingClaudeCredentials>(),
        "claude-sonnet-5-5",
        std::make_unique<ClaudeProtocol>(ClaudeThinkingConfig{}, kAnthropicDefaultMaxTokens, PromptCacheTtlPolicy{},
                                         std::make_shared<claude_threads::ThreadSession>()));
    std::vector<Message> history{{.role = "user", .content = "hi"}};
    const auto take_seen = [&] {
        std::lock_guard lock(mutex);
        return std::exchange(seen, {});
    };

    history.push_back(run_thread_turn(*provider, thread_turn_request(history)));
    auto first = take_seen();
    REQUIRE(first.size() == 1);
    CHECK_THAT(first[0].body, Catch::Matchers::ContainsSubstring(R"("thread":{"type":"create"})"));
    CHECK_THAT(first[0].beta, Catch::Matchers::ContainsSubstring("message-threads-2026-08-12"));

    SECTION("a lost thread is replayed as a create within the same call") {
        history.push_back({.role = "user", .content = "more"});
        history.push_back(run_thread_turn(*provider, thread_turn_request(history)));
        auto second = take_seen();
        REQUIRE(second.size() == 2);
        CHECK_THAT(second[0].body, Catch::Matchers::ContainsSubstring(R"("previous_message_id":"msg_1"})"));
        CHECK_THAT(second[1].body, Catch::Matchers::ContainsSubstring(R"("thread":{"type":"create"})"));
        CHECK_THAT(second[1].body, Catch::Matchers::ContainsSubstring(R"("content":"hi")"));
        CHECK(history.back().content == "ok");
    }
    SECTION("a server that refuses threads gets the plain request, then only plain requests") {
        {
            std::lock_guard lock(mutex);
            mode = Mode::refuse_threads;
        }
        history.push_back({.role = "user", .content = "more"});
        history.push_back(run_thread_turn(*provider, thread_turn_request(history)));
        auto second = take_seen();
        REQUIRE(second.size() >= 2);
        CHECK_THAT(second.back().body, !Catch::Matchers::ContainsSubstring(R"("thread")"));
        CHECK_THAT(second.back().beta, !Catch::Matchers::ContainsSubstring("message-threads"));
        CHECK(history.back().content == "ok");

        history.push_back({.role = "user", .content = "again"});
        history.push_back(run_thread_turn(*provider, thread_turn_request(history)));
        auto third = take_seen();
        REQUIRE(third.size() == 1);
        CHECK_THAT(third[0].body, !Catch::Matchers::ContainsSubstring(R"("thread")"));
    }
}

namespace {
// A complete Anthropic SSE turn whose only content is one text block.
std::string minimax_text_sse(const std::string& text, const std::string& stop_reason) {
    return std::string(
        "event: message_start\n"
        "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":1}}}\n\n"
        "event: content_block_start\n"
        "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n"
        "event: content_block_delta\n"
        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"")
        + text + "\"}}\n\n"
        "event: content_block_stop\n"
        "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n"
        "event: message_delta\n"
        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"" + stop_reason + "\"},\"usage\":{\"output_tokens\":1}}\n\n"
        "event: message_stop\n"
        "data: {\"type\":\"message_stop\"}\n\n";
}

std::shared_ptr<providers::MiniMaxProvider> minimax_leak_test_provider(int port) {
    return std::make_shared<providers::MiniMaxProvider>(providers::MiniMaxProvider::Options{
        .base_url = std::format("http://127.0.0.1:{}/anthropic", port),
        .credentials = core::auth::ApiKeyCredentialSource::as_custom_header("test-key", "x-api-key"),
        .model = "MiniMax-M3",
        .provider_name = "minimax-m-plan",
    });
}

ChatRequest minimax_leak_test_request() {
    ChatRequest request;
    request.model = "MiniMax-M3";
    request.messages.push_back(Message{.role = "user", .content = "Read README.md"});
    return request;
}

// Single-quoted attributes keep the fixtures JSON-safe. Detection keys off
// the namespace marker, so a truncated leak needs no <invoke> tag.
const std::string kLeakedMiniMaxCall =
    "]<]minimax[>[<invoke name='read'>]<]minimax[>[<path>README.md]"
    "<]minimax[>[</path>]<]minimax[>[</invoke>";
// The shape reported against api.minimaxi.com: parameter tags, no <invoke>.
const std::string kTruncatedMiniMaxCall =
    "]<]minimax[>[<tool_call>]<]minimax[>[<path>README.md]"
    "<]minimax[>[</path>]<]minimax[>[</tool_call>";

struct RecordedMiniMaxTurn {
    int requests = 0;
    std::vector<StreamChunk> chunks;
};

RecordedMiniMaxTurn record_minimax_turn(
    const std::function<std::string(int attempt)>& response_for_attempt,
    const std::function<void(int port)>& before_request = {}) {
    httplib::Server server;
    std::atomic<int> requests{0};
    server.Post("/anthropic/v1/messages",
                [&](const httplib::Request&, httplib::Response& res) {
        res.set_content(response_for_attempt(++requests), "text/event-stream");
    });

    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) {
        SKIP("Local socket bind/listen is unavailable in this environment.");
    }
    std::jthread server_thread([&server]() { server.listen_after_bind(); });
    ScopedServerStop stop_server(server);
    wait_until_running(server);
    if (before_request) before_request(port);

    RecordedMiniMaxTurn recorded;
    minimax_leak_test_provider(port)->stream_response(
        minimax_leak_test_request(),
        [&](const StreamChunk& chunk) { recorded.chunks.push_back(chunk); });
    recorded.requests = requests.load();
    return recorded;
}

void check_leaked_markup_rejected(const RecordedMiniMaxTurn& turn) {
    CHECK(turn.requests == 1);
    const auto resets = std::ranges::count_if(turn.chunks,
        [](const StreamChunk& chunk) { return chunk.reset_attempt; });
    CHECK(resets == 1);

    // The leaked text streams live, then the reset retracts it. Nothing after
    // the reset may carry the markup, and nothing is executed.
    std::string after_reset;
    bool seen_reset = false;
    int tools = 0;
    for (const auto& chunk : turn.chunks) {
        tools += static_cast<int>(chunk.tools.size());
        if (chunk.reset_attempt) {
            seen_reset = true;
            after_reset.clear();
            continue;
        }
        if (seen_reset) after_reset += chunk.content;
    }
    CHECK(seen_reset);
    CHECK(after_reset.find("]<]minimax[>[") == std::string::npos);
    CHECK_THAT(after_reset, Catch::Matchers::ContainsSubstring("No tool was executed"));
    CHECK(tools == 0);
    REQUIRE_FALSE(turn.chunks.empty());
    CHECK(turn.chunks.back().is_final);
    CHECK(turn.chunks.back().is_error);
}

std::string minimax_marked_text_and_tool_sse() {
    return
        "event: message_start\n"
        "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":1}}}\n\n"
        "event: content_block_start\n"
        "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n"
        "event: content_block_delta\n"
        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\""
        "]<]minimax[>[<invoke name='read'>\"}}\n\n"
        "event: content_block_stop\n"
        "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n"
        "event: content_block_start\n"
        "data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"read\"}}\n\n"
        "event: content_block_delta\n"
        "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"path\\\":\\\"README.md\\\"}\"}}\n\n"
        "event: content_block_stop\n"
        "data: {\"type\":\"content_block_stop\",\"index\":1}\n\n"
        "event: message_delta\n"
        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":1}}\n\n"
        "event: message_stop\n"
        "data: {\"type\":\"message_stop\"}\n\n";
}
} // namespace

TEST_CASE("MiniMax retracts leaked tool-call markup and fails the turn",
          "[integration][http][minimax][leak]") {
    const auto turn = record_minimax_turn(
        [](int) { return minimax_text_sse(kLeakedMiniMaxCall, "end_turn"); });
    check_leaked_markup_rejected(turn);
}

TEST_CASE("MiniMax rejects a truncated leak that never reached invoke",
          "[integration][http][minimax][leak]") {
    const auto turn = record_minimax_turn(
        [](int) { return minimax_text_sse(kTruncatedMiniMaxCall, "end_turn"); });
    check_leaked_markup_rejected(turn);
}

TEST_CASE("MiniMax passes a clean answer through without another request",
          "[integration][http][minimax][leak]") {
    const auto turn = record_minimax_turn(
        [](int) { return minimax_text_sse("All good.", "end_turn"); });

    CHECK(turn.requests == 1);
    const auto resets = std::ranges::count_if(turn.chunks,
        [](const StreamChunk& chunk) { return chunk.reset_attempt; });
    CHECK(resets == 0);
    std::string answer;
    for (const auto& chunk : turn.chunks) {
        if (!chunk.is_error && !chunk.reset_attempt) answer += chunk.content;
    }
    CHECK(answer == "All good.");
    REQUIRE_FALSE(turn.chunks.empty());
    CHECK(turn.chunks.back().is_final);
    CHECK_FALSE(turn.chunks.back().is_error);
    CHECK(turn.chunks.back().stop_reason == "end_turn");
}

TEST_CASE("MiniMax keeps a structured tool call when the text also carries the marker",
          "[integration][http][minimax][leak]") {
    const auto turn = record_minimax_turn(
        [](int) { return minimax_marked_text_and_tool_sse(); });

    CHECK(turn.requests == 1);
    const auto resets = std::ranges::count_if(turn.chunks,
        [](const StreamChunk& chunk) { return chunk.reset_attempt; });
    CHECK(resets == 0);
    std::string text;
    std::vector<ToolCall> tools;
    for (const auto& chunk : turn.chunks) {
        if (!chunk.reset_attempt) text += chunk.content;
        tools.insert(tools.end(), chunk.tools.begin(), chunk.tools.end());
        CHECK_FALSE(chunk.is_error);
    }
    CHECK(text.find("]<]minimax[>[") != std::string::npos);
    REQUIRE(tools.size() == 1);
    CHECK(tools[0].function.name == "read");
    CHECK_THAT(tools[0].function.arguments, Catch::Matchers::ContainsSubstring("README.md"));
    REQUIRE_FALSE(turn.chunks.empty());
    CHECK(turn.chunks.back().is_final);
    CHECK(turn.chunks.back().stop_reason == "tool_use");
}

TEST_CASE("MiniMax forwards a policy refusal error followed by a final marker",
          "[integration][http][minimax][leak][policy]") {
    std::optional<core::policy::ScopedActivePolicyForTesting> installed;
    const auto turn = record_minimax_turn(
        [](int) { return minimax_text_sse("ok", "end_turn"); },
        [&](int port) {
            core::policy::PolicyRule deny;
            deny.id = "deny-minimax";
            deny.effect = core::policy::Effect::deny;
            deny.principal = core::policy::PrincipalKind::model_provider;
            deny.host = core::policy::HostPattern::parse("127.0.0.1").value();
            deny.port = core::policy::PortRange::exact(static_cast<std::uint16_t>(port));
            installed.emplace(std::make_shared<core::policy::PolicySnapshot>(
                core::policy::PolicySet({deny}, core::policy::Effect::ask),
                std::make_shared<core::policy::GrantStore>()));
        });

    // The refusal emits an error chunk and then a plain final marker. The
    // wrapper must forward the error, not let the final overwrite it, and
    // must not replace it with the leaked-markup failure.
    CHECK(turn.requests == 0);
    const auto error = std::ranges::find_if(turn.chunks,
        [](const StreamChunk& chunk) { return chunk.is_error; });
    REQUIRE(error != turn.chunks.end());
    CHECK_THAT(error->content, Catch::Matchers::ContainsSubstring("Network policy"));
    const auto resets = std::ranges::count_if(turn.chunks,
        [](const StreamChunk& chunk) { return chunk.reset_attempt; });
    CHECK(resets == 0);
    REQUIRE_FALSE(turn.chunks.empty());
    CHECK(turn.chunks.back().is_final);
}

TEST_CASE("Every protocol reports the limit a provider refused a request or failed a stream with",
          "[integration][http][rate-limit]") {
    struct Wire {
        std::string_view name;
        std::function<std::unique_ptr<ApiProtocolBase>()> protocol;
        std::string_view content_type;
        /// A stream that fails on a rate limit after its 200; empty when the
        /// wire has no class for one.
        std::string_view limited_stream;
    };
    const std::vector<Wire> wires{
        {"OpenAI-compatible", [] { return std::make_unique<OpenAIProtocol>(); }, "text/event-stream",
         "data: {\"error\":{\"code\":429,\"message\":\"Rate limit exceeded\"},"
         "\"choices\":[{\"delta\":{},\"finish_reason\":\"error\"}]}\n\n"},
        {"Gemini", [] { return std::make_unique<GeminiProtocol>(); }, "text/event-stream",
         "data: {\"error\":{\"code\":429,\"status\":\"RESOURCE_EXHAUSTED\","
         "\"message\":\"Quota exceeded\"}}\n\n"},
        {"Anthropic", [] { return std::make_unique<AnthropicProtocol>(); }, "text/event-stream",
         "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"rate_limit_error\","
         "\"message\":\"Slow down\"}}\n\n"},
        {"Ollama", [] { return std::make_unique<OllamaProtocol>(); }, "application/x-ndjson", ""},
    };

    struct Answer {
        int status;
        std::string body;
        bool limited;
        std::string retry_after = {};
    };
    std::vector<std::pair<std::string_view, Answer>> answers{
        // A wait too long to sleep through ends the request at once.
        {"HTTP 429 with no body", {429, "", true, "3600"}},
        {"HTTP 402 Payment Required", {402, R"({"error":{"message":"Insufficient Balance"}})", true}},
        {"HTTP 400 naming an exhausted quota",
         {400, R"({"error":{"type":"insufficient_quota","message":"Out of credit"}})", true}},
        {"HTTP 400 for the request itself",
         {400, R"({"error":{"type":"invalid_request_error","message":"Bad tool"}})", false}},
    };

    for (const auto& wire : wires) {
        auto cases = answers;
        if (!wire.limited_stream.empty()) cases.push_back({"a limit inside a 200 stream", {200, std::string(wire.limited_stream), true}});
        for (const auto& [label, outcome] : cases) {
            INFO(wire.name << ": " << label);
            const Answer& answer = outcome;
            httplib::Server server;
            std::atomic<int> attempts{0};
            server.Post(R"(.*)", [&](const httplib::Request&, httplib::Response& response) {
                ++attempts;
                response.status = answer.status;
                // Neither a retry nor the protocol's own header parsing may
                // decide the outcome: only what the answer itself says.
                response.set_header("x-should-retry", "false");
                if (!answer.retry_after.empty()) response.set_header("Retry-After", answer.retry_after);
                response.set_content(answer.body, answer.status == 200 ? std::string(wire.content_type)
                                                                       : std::string("application/json"));
            });
            const int port = server.bind_to_any_port("127.0.0.1");
            if (port <= 0) SKIP("Local socket bind/listen is unavailable in this environment.");
            std::jthread server_thread([&server]() { server.listen_after_bind(); });
            ScopedServerStop stop_server(server);
            wait_until_running(server);

            auto provider = std::make_shared<HttpLLMProvider>(
                std::format("http://127.0.0.1:{}/v1", port),
                core::auth::ApiKeyCredentialSource::as_bearer("test-key"), "test-model", wire.protocol());
            ChatRequest request;
            request.messages.push_back(Message{.role = "user", .content = "Hello"});
            const auto before = provider->rate_limit_revision();
            bool failed = false;
            provider->stream_response(request, [&](const StreamChunk& chunk) { failed |= chunk.is_error; });
            CHECK(failed);
            CHECK(attempts.load() == 1);
            CHECK(provider->rate_limit_revision() != before);
            CHECK(provider->last_response_rate_limit().is_rate_limited == answer.limited);
        }
    }
}
