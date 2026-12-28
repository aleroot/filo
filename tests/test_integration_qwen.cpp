#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <httplib.h>
#include <simdjson.h>

#include "core/auth/ApiKeyCredentialSource.hpp"
#include "core/llm/HttpLLMProvider.hpp"
#include "core/llm/providers/QwenProvider.hpp"
#include "core/llm/ProviderFactory.hpp"
#include "core/llm/protocols/DashScopeProtocol.hpp"
#include "core/llm/protocols/OpenAIProtocol.hpp"
#include "core/tools/WebBackendAdapters.hpp"
#include "TestHttpRetries.hpp"
#include "TestSessionContext.hpp"

#include <atomic>
#include <mutex>
#include <chrono>
#include <thread>

namespace {
class QwenServer {
public:
    httplib::Server server;
    int port = 0;
    explicit QwenServer(std::string catalog_body = R"({"data":[]})") {
        server.Get("/compatible-mode/v1/models", [body = std::move(catalog_body)](const auto&, auto& response) {
            response.set_content(body, "application/json");
        });
        port = server.bind_to_any_port("127.0.0.1");
        if (port <= 0) SKIP("Local socket bind/listen is unavailable in this environment.");
        thread_ = std::jthread([&] { server.listen_after_bind(); });
        for (int i = 0; i < 100 && !server.is_running(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        REQUIRE(server.is_running());
    }
    ~QwenServer() { server.stop(); }
    std::string url() const { return "http://127.0.0.1:" + std::to_string(port) + "/compatible-mode/v1"; }
private:
    std::jthread thread_;
};

std::shared_ptr<core::llm::providers::QwenProvider> make_provider(const QwenServer& server) {
    return std::make_shared<core::llm::providers::QwenProvider>(core::llm::providers::QwenProvider::Options{
        .base_url = server.url(),
        .credentials = core::auth::ApiKeyCredentialSource::as_bearer("test-qwen-key"),
        .model = "qwen3.7-plus",
        .provider_name = "qwen-audit-fixture",
        .transport = test_support::quick_retries(),
    });
}

core::tools::ToolInvocationContext invocation(const std::shared_ptr<core::llm::LLMProvider>& provider) {
    return {.session_context = test_support::make_workspace_session_context(core::context::SessionTransport::cli),
            .model_name = "qwen3-coder-plus", .provider = provider};
}
} // namespace

TEST_CASE("Qwen hosted catalog metadata reaches complete HTTP requests on both wires",
          "[integration][qwen][regression][hosted-metadata]") {
    const bool responses = GENERATE(false, true);
    const std::string model = GENERATE("deepseek-v4.1-flash", "MiniMax-M2.5", "glm-5.3");
    const bool limited = GENERATE(false, true);
    CAPTURE(model, responses, limited);
    QwenServer fixture(R"({"data":[{"id":"deepseek-v4.1-flash"},{"id":"MiniMax-M2.5"},{"id":"glm-5.3"}]})");
    std::atomic<int> calls{0};
    std::string sent_body;
    fixture.server.Post(responses ? "/compatible-mode/v1/responses" : "/compatible-mode/v1/chat/completions",
        [&](const auto& request, auto& response) {
            sent_body = request.body;
            ++calls;
            if (responses) {
                response.set_content(
                    "data: {\"type\":\"response.output_text.delta\",\"delta\":\"Verified\"}\n\n"
                    "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"hosted-fixture\",\"status\":\"completed\",\"output\":[]}}\n\n",
                    "text/event-stream");
            } else {
                response.set_content(
                    "data: {\"choices\":[{\"delta\":{\"content\":\"Verified\"},\"finish_reason\":\"stop\"}]}\n\n"
                    "data: [DONE]\n\n", "text/event-stream");
            }
        });
    const auto provider = std::make_shared<core::llm::providers::QwenProvider>(
        core::llm::providers::QwenProvider::Options{
            .base_url = fixture.url(),
            .credentials = core::auth::ApiKeyCredentialSource::as_bearer("fixture-key"),
            .model = model,
            .provider_name = "hosted-http-" + model + (responses ? "-responses" : "-chat"),
            .context_window_limit = limited ? std::optional<int>(32'000) : std::nullopt,
            .token_plan = true,
            .responses = responses,
        });
    core::llm::ChatRequest request;
    // Exercise a configured default as well as explicit model overrides.
    if (model != "MiniMax-M2.5") request.model = model;
    request.effort = "high";
    // GLM's established default allowance must survive sparse-card
    // enrichment; MiniMax exercises a caller's explicit over-cap allowance.
    if (model != "glm-5.3") request.max_tokens = 64000;
    request.messages = {{.role = "user", .content = "Verify"}};
    std::string text;
    provider->stream_response(request, [&](const auto& chunk) {
        CHECK_FALSE(chunk.is_error);
        text += chunk.content;
    });
    REQUIRE(calls == 1);
    CHECK(text == "Verified");
    const auto info = provider->get_model_info();
    REQUIRE(info.has_value());
    const int window = limited ? 32'000 : (model == "MiniMax-M2.5" ? 196608 : 1000000);
    CHECK(info->context_window == window);
    CHECK(provider->max_context_size() == window);
    if (model == "glm-5.3") CHECK_FALSE(request.max_tokens.has_value());
    else CHECK(request.max_tokens == 64000);
    simdjson::dom::parser parser;
    const auto document = parser.parse(sent_body);
    const int64_t sent_limit = document[responses ? "max_output_tokens" : "max_tokens"].get_int64();
    if (limited) {
        // Leave room for the prompt and the 10k safety margin.
        CHECK(sent_limit > 0);
        CHECK(sent_limit <= window - 10'000 - 4096);
    } else {
        CHECK(sent_limit == (model == "MiniMax-M2.5" ? 32768 : 64000));
    }
    if (model == "glm-5.3") {
        CHECK_THAT(sent_body, Catch::Matchers::ContainsSubstring(R"("enable_thinking":true)"));
        CHECK_THAT(sent_body, !Catch::Matchers::ContainsSubstring("reasoning_effort"));
        CHECK_THAT(sent_body, !Catch::Matchers::ContainsSubstring(R"("reasoning":)"));
    }
}

TEST_CASE("Qwen HTTP preserves truncation and usage but rejects a premature EOF",
          "[integration][qwen][regression][http]") {
    QwenServer fixture;
    std::atomic<int> count{0};
    fixture.server.Post("/compatible-mode/v1/chat/completions", [&](const auto&, auto& response) {
        if (++count == 1) {
            response.set_content("data: {\"choices\":[{\"delta\":{\"content\":\"Partial\"},\"finish_reason\":\"length\"}]}\n\n"
                "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":15000,\"completion_tokens\":456}}\n\n"
                "data: [DONE]\n\n", "text/event-stream");
        } else {
            response.set_content("data: {\"choices\":[{\"delta\":{\"content\":\"Interrupted\"}}]}\n\n", "text/event-stream");
        }
    });
    auto provider = make_provider(fixture);
    core::llm::ChatRequest request;
    request.model = "qwen3.7-plus";
    request.messages = {{.role = "user", .content = "Continue"}};
    bool truncated = false;
    provider->stream_response(request, [&](const auto& chunk) {
        if (chunk.is_final) {
            truncated = chunk.stop_reason == "max_tokens";
            CHECK(provider->get_last_usage().prompt_tokens == 15000);
        }
    });
    CHECK(truncated);
    // The context estimate is the provider's own, uncalibrated: the agent
    // calibrates it per target with the reported prompt size.
    const auto estimate = provider->estimate_context_tokens(request.messages, request.model);
    CHECK(estimate < 15000);
    provider->reset_conversation_state();
    CHECK(provider->estimate_context_tokens(request.messages, request.model) == estimate);
    bool failed = false;
    provider->stream_response(request, [&](const auto& chunk) { failed = failed || chunk.is_error; });
    CHECK(failed);
    CHECK(count == 2);
}

TEST_CASE("Qwen replays a stream cut during the thinking phase",
          "[integration][qwen][regression][http][retry]") {
    QwenServer fixture;
    std::atomic<int> count{0};
    fixture.server.Post("/compatible-mode/v1/chat/completions", [&](const auto&, auto& response) {
        if (++count == 1) {
            // The gateway closed the connection after the thinking phase and
            // never sent the terminal event. The attempt delivered nothing the
            // caller kept, so it is replayed instead of failing the turn.
            response.set_content(
                "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"Thinking hard\"}}]}\n\n",
                "text/event-stream");
            return;
        }
        response.set_content(
            "data: {\"choices\":[{\"delta\":{\"content\":\"Recovered\"}}]}\n\n"
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":2}}\n\n"
            "data: [DONE]\n\n",
            "text/event-stream");
    });
    auto provider = make_provider(fixture);
    core::llm::ChatRequest request;
    request.model = "qwen3.7-plus";
    request.messages = {{.role = "user", .content = "Continue"}};
    std::string text;
    bool failed = false;
    bool reset = false;
    provider->stream_response(request, [&](const auto& chunk) {
        failed = failed || chunk.is_error;
        if (chunk.reset_attempt) {
            // The retry notice rides on the reset chunk; it is a status line,
            // not answer text.
            reset = true;
            return;
        }
        text += chunk.content;
    });
    CHECK_FALSE(failed);
    CHECK(reset);
    CHECK(count == 2);
    CHECK(text == "Recovered");
}

TEST_CASE("Qwen keeps an answer that lost its terminal event",
          "[integration][qwen][regression][http][terminal]") {
    QwenServer fixture;
    std::atomic<int> count{0};
    fixture.server.Post("/compatible-mode/v1/chat/completions", [&](const auto&, auto& response) {
        ++count;
        // The answer closed with its finish reason, but the terminal event
        // never arrived: the text is complete, and the turn says so instead
        // of calling the answer incomplete.
        response.set_content(
            "data: {\"choices\":[{\"delta\":{\"content\":\"Complete\"},\"finish_reason\":\"stop\"}]}\n\n"
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":3}}\n\n",
            "text/event-stream");
    });
    auto provider = make_provider(fixture);
    core::llm::ChatRequest request;
    request.model = "qwen3.7-plus";
    request.messages = {{.role = "user", .content = "Answer"}};
    std::string text;
    bool failed = false;
    bool cut = false;
    std::string message;
    provider->stream_response(request, [&](const auto& chunk) {
        failed = failed || chunk.is_error;
        cut = cut || chunk.transport_cut;
        if (chunk.is_error) message = chunk.content;
        if (!chunk.is_error) text += chunk.content;
    });
    CHECK(failed);
    CHECK_FALSE(cut);
    CHECK(text == "Complete");
    CHECK_THAT(message, Catch::Matchers::ContainsSubstring("the answer was already complete"));
    CHECK(count == 1);
}

TEST_CASE("Qwen reports a cut answer as continuable",
          "[integration][qwen][regression][http][terminal]") {
    QwenServer fixture;
    std::atomic<int> count{0};
    fixture.server.Post("/compatible-mode/v1/chat/completions", [&](const auto&, auto& response) {
        ++count;
        // The gateway closed the connection mid-answer: no finish reason and
        // no terminal event, with text already delivered.
        response.set_content(
            "data: {\"choices\":[{\"delta\":{\"content\":\"Half an ans\"}}]}\n\n",
            "text/event-stream");
    });
    auto provider = make_provider(fixture);
    core::llm::ChatRequest request;
    request.model = "qwen3.7-plus";
    request.messages = {{.role = "user", .content = "Answer"}};
    std::string text;
    bool failed = false;
    bool cut = false;
    provider->stream_response(request, [&](const auto& chunk) {
        failed = failed || chunk.is_error;
        cut = cut || chunk.transport_cut;
        if (!chunk.is_error) text += chunk.content;
    });
    CHECK(failed);
    CHECK(cut);
    CHECK(text == "Half an ans");
    CHECK(count == 1);
}

TEST_CASE("Coding Plan quota SSE is an error and is never shown as answer text",
          "[integration][qwen][regression][http][quota]") {
    QwenServer fixture;
    std::atomic<int> count{0};
    fixture.server.Post("/compatible-mode/v1/chat/completions", [&](const auto&, auto& response) {
        ++count;
        response.set_content("data: {\"choices\":[{\"delta\":{\"content\":\"Allocated quota exceeded\"},\"finish_reason\":\"error_finish\"}]}\n\n", "text/event-stream");
    });
    auto provider = make_provider(fixture);
    core::llm::ChatRequest request;
    request.model = "qwen3.7-plus";
    bool failed = false;
    std::string text;
    provider->stream_response(request, [&](const auto& chunk) {
        failed = failed || chunk.is_error;
        if (!chunk.is_error) text += chunk.content;
    });
    CHECK(failed);
    CHECK(text.empty());
    CHECK(count == 1);
    CHECK(provider->get_last_rate_limit_info().unified_overage_status == "rejected");
}

TEST_CASE("Qwen releases tools only after a complete valid response",
          "[integration][qwen][regression][http][tools]") {
    const bool responses = GENERATE(false, true);
    // Interrupted, malformed, and successful tool responses use the same transport.
    const int outcome = GENERATE(0, 1, 2);
    CAPTURE(responses, outcome);
    QwenServer fixture;
    fixture.server.Post(responses ? "/compatible-mode/v1/responses" : "/compatible-mode/v1/chat/completions",
        [&](const auto&, auto& response) {
            std::string body;
            if (responses) {
                body = "data: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"id\":\"fc_1\",\"call_id\":\"call_1\",\"name\":\"read\",\"arguments\":\""
                    + std::string(outcome == 1 ? "{" : "{}") + "\"}}\n\n";
                if (outcome != 0) body += "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"status\":\"completed\"}}\n\n";
            } else {
                body = "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"read\",\"arguments\":\""
                    + std::string(outcome == 1 ? "{" : "{}") + "\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n";
                if (outcome != 0) body += "data: [DONE]\n\n";
            }
            response.set_content(body, "text/event-stream");
        });
    auto provider = std::make_shared<core::llm::providers::QwenProvider>(core::llm::providers::QwenProvider::Options{
        .base_url = fixture.url(),
        .credentials = core::auth::ApiKeyCredentialSource::as_bearer("test-qwen-key"),
        .model = "qwen3-coder-plus",
        .provider_name = "qwen-tools-fixture",
        .responses = responses,
        .transport = test_support::quick_retries(),
    });
    core::llm::ChatRequest request;
    request.model = "qwen3-coder-plus";
    std::vector<core::llm::ToolCall> calls;
    bool failed = false, incomplete = false;
    provider->stream_response(request, [&](const auto& chunk) {
        failed = failed || chunk.is_error;
        incomplete = incomplete || chunk.incomplete_tool_call;
        calls.insert(calls.end(), chunk.tools.begin(), chunk.tools.end());
    });
    CHECK(failed == (outcome == 0));
    CHECK(incomplete == (outcome == 1));
    if (outcome == 2) {
        REQUIRE(calls.size() == 1);
        CHECK(calls.front().function.name == "read");
        CHECK(calls.front().function.arguments == "{}");
    } else {
        CHECK(calls.empty());
    }
}

TEST_CASE("Qwen learns a required-thinking rejection and retries exactly once",
          "[integration][qwen][regression][http][thinking]") {
    QwenServer fixture;
    std::atomic<int> count{0};
    fixture.server.Post("/compatible-mode/v1/chat/completions", [&](const auto& request, auto& response) {
        ++count;
        if (request.body.find("\"enable_thinking\":false") != std::string::npos) {
            response.status = 400;
            response.set_content(R"({"error":{"message":"enable_thinking must\u0020be true"}})", "application/json");
        } else {
            CHECK(request.body.find("\"enable_thinking\":true") != std::string::npos);
            response.set_content("data: {\"choices\":[{\"delta\":{\"content\":\"OK\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n", "text/event-stream");
        }
    });
    auto provider = make_provider(fixture);
    core::llm::ChatRequest request;
    // The legacy hybrid family sends the on/off toggle, so the endpoint can
    // reject a disabled request and the provider can turn thinking back on.
    request.model = "qwen3.7-plus";
    request.effort = "none";
    for (int i = 0; i < 2; ++i) {
        std::string text;
        provider->stream_response(request, [&](const auto& chunk) {
            CHECK_FALSE(chunk.is_error);
            text += chunk.content;
        });
        CHECK(text == "OK");
    }
    CHECK(count == 3);
    request.effort = "high";
    provider->stream_response(request, [](const auto& chunk) { CHECK_FALSE(chunk.is_error); });
    CHECK(count == 4);
}

TEST_CASE("Qwen recovers when a tiered endpoint rejects the disabled effort",
          "[integration][qwen][regression][http][thinking][tiered]") {
    QwenServer fixture;
    std::atomic<int> count{0};
    fixture.server.Post("/compatible-mode/v1/chat/completions", [&](const auto& request, auto& response) {
        ++count;
        if (request.body.find("\"reasoning_effort\":\"none\"") != std::string::npos) {
            response.status = 400;
            response.set_content(R"({"error":{"message":"reasoning_effort must\u0020be one of low, medium, xhigh"}})", "application/json");
        } else {
            CHECK(request.body.find("\"reasoning_effort\":\"low\"") != std::string::npos);
            response.set_content("data: {\"choices\":[{\"delta\":{\"content\":\"OK\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n", "text/event-stream");
        }
    });
    auto provider = make_provider(fixture);
    core::llm::ChatRequest request;
    request.model = "qwen3.8-flash";
    request.effort = "none";
    std::string text;
    provider->stream_response(request, [&](const auto& chunk) {
        CHECK_FALSE(chunk.is_error);
        text += chunk.content;
    });
    CHECK(text == "OK");
    CHECK(count == 2);
}

TEST_CASE("Qwen search retries an unsearched answer and consumes fragmented SSE",
          "[integration][qwen][regression][web]") {
    QwenServer fixture;
    std::atomic<int> count{0};
    fixture.server.Post("/compatible-mode/v1/responses", [&](const auto& request, auto& response) {
        CHECK(request.body.find("\"model\":\"qwen3.8-flash\"") != std::string::npos);
        CHECK(request.body.find("\"stream\":true") != std::string::npos);
        if (++count == 1) {
            response.set_content(R"({"status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"Unsearched narration"}]}]})", "application/json");
            return;
        }
        const std::string body =
            "event: response.output_item.done\r\ndata: {\"type\":\"response.output_item.done\",\"item\":{\"type\":\"web_search_call\",\"status\":\"completed\",\"action\":{\"sources\":[{\"url\":\"https://example.com/reference\",\"title\":\"Reference\"}]}}}\r\n\r\n"
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"Verified facts\"}\n\n"
            "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"output\":[]}}\n\n";
        response.set_chunked_content_provider("text/event-stream", [body](std::size_t offset, httplib::DataSink& sink) {
            const auto size = std::min(std::size_t{7}, body.size() - offset);
            if (!sink.write(body.data() + offset, size)) return false;
            if (offset + size == body.size()) sink.done();
            return true;
        });
    });
    const auto backend = core::tools::web::make_dashscope_web_search_backend({.model = "qwen3.8-flash"});
    const auto result = backend->search({.query = "Check facts"}, invocation(make_provider(fixture)));
    REQUIRE(result.has_value());
    CHECK(result->answer == "Verified facts");
    REQUIRE(result->results.size() == 1);
    CHECK(result->results.front().url == "https://example.com/reference");
    CHECK(count == 2);
}

TEST_CASE("Qwen factory honors an explicit Responses route with hosted tools",
          "[integration][qwen][regression][http][responses]") {
    QwenServer fixture;
    std::atomic<int> calls{0};
    fixture.server.Post("/compatible-mode/v1/responses", [&](const auto& request, auto& response) {
        ++calls;
        CHECK(request.body.find("\"input\":[") != std::string::npos);
        CHECK(request.body.find("\"type\":\"web_search\"") != std::string::npos);
        response.set_content("data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_test\"}}\n\n"
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"Verified\"}\n\n"
            "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_test\",\"status\":\"completed\",\"output\":[]}}\n\n", "text/event-stream");
    });
    core::config::ProviderConfig config;
    config.base_url = fixture.url();
    config.api_key = "test-qwen-key";
    config.model = "qwen3.8-max";
    config.wire_api = "responses";
    const auto provider = core::llm::ProviderFactory::create_provider("qwen-token-plan", config);
    REQUIRE(provider != nullptr);
    CHECK_FALSE(provider->should_estimate_cost());
    core::llm::ChatRequest request;
    request.model = config.model;
    request.messages = {{.role = "user", .content = "Verify"}};
    std::string text;
    provider->stream_response(request, [&](const auto& chunk) {
        CHECK_FALSE(chunk.is_error);
        text += chunk.content;
    });
    CHECK(text == "Verified");
    CHECK(calls == 1);
}

TEST_CASE("Qwen search refuses unsearched narration and honors cancellation",
          "[integration][qwen][regression][web]") {
    QwenServer fixture;
    std::atomic<int> count{0};
    fixture.server.Post("/compatible-mode/v1/responses", [&](const auto&, auto& response) {
        ++count;
        response.set_content(R"({"status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"Unsearched answer"}]}]})", "application/json");
    });
    const auto backend = core::tools::web::make_dashscope_web_search_backend({.timeout_ms = 1000});
    auto context = invocation(make_provider(fixture));
    const auto result = backend->search({.query = "Check facts"}, context);
    CHECK_FALSE(result.has_value());
    CHECK(count == 2);
    context.cancellation_requested = [] { return true; };
    CHECK_FALSE(backend->search({.query = "Check facts"}, context).has_value());
    CHECK(count == 2);
}

TEST_CASE("Qwen search labels a verified partial stream and bounds its timeout",
          "[integration][qwen][regression][web]") {
    QwenServer fixture;
    std::atomic<int> calls{0};
    fixture.server.Post("/compatible-mode/v1/responses", [&](const auto&, auto& response) {
        if (++calls == 1) {
            response.set_content("data: {\"type\":\"response.output_item.done\",\"item\":{\"type\":\"web_search_call\",\"status\":\"completed\",\"action\":{\"sources\":[{\"url\":\"https://example.com/source\"}]}}}\n\n"
                "data: {\"type\":\"response.output_text.delta\",\"delta\":\"Verified fragment\"}\n\n", "text/event-stream");
        } else {
            std::this_thread::sleep_for(std::chrono::milliseconds(150));
            response.set_content("{}", "application/json");
        }
    });
    const auto context = invocation(make_provider(fixture));
    // The partial stream gets a real budget: a 50 ms deadline also covers
    // connect and the round trip, which a loaded CI runner can exceed.
    const auto backend = core::tools::web::make_dashscope_web_search_backend({.model = "qwen3.8-flash", .timeout_ms = 10000});
    const auto partial = backend->search({.query = "Check facts"}, context);
    REQUIRE(partial.has_value());
    CHECK_THAT(partial->answer, Catch::Matchers::ContainsSubstring("Partial search result"));
    CHECK_THAT(partial->answer, Catch::Matchers::ContainsSubstring("Verified fragment"));
    REQUIRE(partial->results.size() == 1);
    const auto bounded = core::tools::web::make_dashscope_web_search_backend({.model = "qwen3.8-flash", .timeout_ms = 50});
    const auto started = std::chrono::steady_clock::now();
    CHECK_FALSE(bounded->search({.query = "Slow search"}, context).has_value());
    CHECK(std::chrono::steady_clock::now() - started < std::chrono::seconds(2));
    // The budget is spent before a retry; under load the request may not even
    // reach the server before it runs out.
    CHECK(calls <= 2);
}

TEST_CASE("Qwen request repair cannot loop when the repaired request also fails",
          "[integration][qwen][regression][http]") {
    QwenServer fixture;
    std::atomic<int> calls{0};
    fixture.server.Post("/compatible-mode/v1/chat/completions", [&](const auto&, auto& response) {
        ++calls;
        response.status = 400;
        response.set_content(R"({"error":{"message":"enable_thinking must be true"}})", "application/json");
    });
    const auto provider = make_provider(fixture);
    core::llm::ChatRequest request;
    request.model = "qwen3.7-plus";
    request.effort = "none";
    bool failed = false;
    provider->stream_response(request, [&](const auto& chunk) { failed = failed || chunk.is_error; });
    CHECK(failed);
    CHECK(calls == 2);
}

TEST_CASE("Qwen omits only the rejected image, then every image, naming the provider's reason",
          "[integration][qwen][regression][http][media]") {
    QwenServer fixture;
    std::vector<std::string> bodies;
    std::mutex mutex;
    fixture.server.Post("/compatible-mode/v1/chat/completions", [&](const auto& request, auto& response) {
        std::size_t call = 0;
        {
            std::lock_guard lock(mutex);
            bodies.push_back(request.body);
            call = bodies.size();
        }
        if (call < 3) {
            response.status = 400;
            response.set_content(R"({"error":{"message":"unsupported media type: image/gif"}})", "application/json");
            return;
        }
        response.set_content("data: {\"choices\":[{\"delta\":{\"content\":\"OK\"},\"finish_reason\":\"stop\"}]}\n\n"
                             "data: [DONE]\n\n", "text/event-stream");
    });
    const auto provider = make_provider(fixture);
    core::llm::ChatRequest request;
    request.model = "qwen4-max";
    core::llm::Message user{.role = "user"};
    user.content_parts.push_back(core::llm::ContentPart::make_text("Compare these."));
    for (const auto& [name, mime] : {std::pair{"/tmp/photo.jpg", "image/jpeg"}, std::pair{"/tmp/anim.gif", "image/gif"}}) {
        auto part = core::llm::ContentPart::make_image(name, mime);
        part.url = core::llm::make_data_url(mime, "AAAA");
        user.content_parts.push_back(std::move(part));
    }
    request.messages.push_back(std::move(user));
    std::string text;
    bool failed = false;
    provider->stream_response(request, [&](const auto& chunk) {
        failed = failed || chunk.is_error;
        text += chunk.content;
    });
    CHECK_FALSE(failed);
    CHECK(text == "OK");
    REQUIRE(bodies.size() == 3);
    // Second attempt: only the GIF named by the error is gone, with the reason.
    CHECK(bodies[1].find("data:image/jpeg") != std::string::npos);
    CHECK(bodies[1].find("data:image/gif") == std::string::npos);
    CHECK_THAT(bodies[1], Catch::Matchers::ContainsSubstring(
        R"([Omitted image file: \"anim.gif\". The model endpoint rejected the request with HTTP 400 (unsupported media type: image/gif))"));
    // Third attempt: everything, the latest message included.
    CHECK(bodies[2].find("data:image") == std::string::npos);
    CHECK_THAT(bodies[2], Catch::Matchers::ContainsSubstring(R"([Omitted image file: \"photo.jpg\")"));
}

TEST_CASE("Qwen still omits a rejected image after a thinking repair",
          "[integration][qwen][regression][http][media]") {
    QwenServer fixture;
    std::atomic<int> calls{0};
    std::string last_body;
    std::mutex mutex;
    fixture.server.Post("/compatible-mode/v1/chat/completions", [&](const auto& request, auto& response) {
        const int call = ++calls;
        {
            std::lock_guard lock(mutex);
            last_body = request.body;
        }
        if (call == 1) {
            response.status = 400;
            response.set_content(R"({"error":{"message":"enable_thinking must be true"}})", "application/json");
        } else if (request.body.find("data:image") != std::string::npos) {
            response.status = 400;
            response.set_content(R"({"error":{"message":"image too large"}})", "application/json");
        } else {
            response.set_content("data: {\"choices\":[{\"delta\":{\"content\":\"OK\"},\"finish_reason\":\"stop\"}]}\n\n"
                                 "data: [DONE]\n\n", "text/event-stream");
        }
    });
    const auto provider = make_provider(fixture);
    core::llm::ChatRequest request;
    request.model = "qwen3.7-plus";
    request.effort = "none";
    core::llm::Message user{.role = "user"};
    auto part = core::llm::ContentPart::make_image("/tmp/shot.png", "image/png");
    part.url = core::llm::make_data_url("image/png", "AAAA");
    user.content_parts.push_back(std::move(part));
    request.messages.push_back(std::move(user));
    std::string text;
    bool failed = false;
    provider->stream_response(request, [&](const auto& chunk) {
        failed = failed || chunk.is_error;
        text += chunk.content;
    });
    CHECK_FALSE(failed);
    CHECK(text == "OK");
    CHECK(calls == 3);
    CHECK_THAT(last_body, Catch::Matchers::ContainsSubstring("(image too large)"));
}

TEST_CASE("Qwen retracts a tagged thought that never closes and retries",
          "[integration][qwen][regression][http][thinking_tags]") {
    QwenServer fixture;
    std::atomic<int> calls{0};
    fixture.server.Post("/compatible-mode/v1/chat/completions", [&](const auto&, auto& response) {
        const bool leak = ++calls == 1;
        const std::string tagged = leak ? "<think>Second." : "<think>Second.</think>Answer";
        response.set_content(
            "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"First.\"}}]}\n\n"
            "data: {\"choices\":[{\"delta\":{\"content\":\"" + tagged
                + "\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n",
            "text/event-stream");
    });
    const auto provider = make_provider(fixture);
    core::llm::ChatRequest request;
    request.model = "qwen3.8-max";
    request.messages.push_back({"user", "hi"});
    std::string text, reasoning;
    bool failed = false, retried = false;
    provider->stream_response(request, [&](const auto& chunk) {
        failed = failed || chunk.is_error;
        if (chunk.reset_attempt) {
            // What the agent does on a reset: drop what the attempt showed.
            retried = true;
            text.clear();
            reasoning.clear();
            return;
        }
        text += chunk.content;
        reasoning += chunk.reasoning_content;
    });
    CHECK_FALSE(failed);
    CHECK(retried);
    CHECK(calls == 2);
    CHECK(text == "Answer");
    CHECK(reasoning == "First.Second.");
}

TEST_CASE("Qwen retries an answer that leaks its thinking as tags",
          "[integration][qwen][regression][http][thinking_tags]") {
    QwenServer fixture;
    std::atomic<int> calls{0};
    fixture.server.Post("/compatible-mode/v1/chat/completions", [&](const auto&, auto& response) {
        const bool leak = ++calls == 1;
        response.set_content(
            std::string("data: {\"choices\":[{\"delta\":{\"content\":\"")
                + (leak ? "<think>\\nThe user wants" : "Answer") + "\"},\"finish_reason\":\"stop\"}]}\n\n"
                "data: [DONE]\n\n",
            "text/event-stream");
    });
    const auto provider = make_provider(fixture);
    core::llm::ChatRequest request;
    request.model = "qwen4-max";
    request.messages.push_back({"user", "hi"});
    std::string text;
    bool failed = false, retried = false;
    provider->stream_response(request, [&](const auto& chunk) {
        failed = failed || chunk.is_error;
        retried = retried || chunk.reset_attempt;
        if (!chunk.reset_attempt) text += chunk.content;
    });
    CHECK_FALSE(failed);
    CHECK(retried);
    CHECK(text == "Answer");
    CHECK(calls == 2);
}

TEST_CASE("Qwen policy does not change the generic HTTP provider",
          "[integration][qwen][regression][http][isolation]") {
    QwenServer fixture;
    std::atomic<int> calls{0};
    fixture.server.Post("/compatible-mode/v1/chat/completions", [&](const auto& request, auto& response) {
        ++calls;
        CHECK(request.body.find("\"max_tokens\":131072") != std::string::npos);
        response.status = 400;
        response.set_content(R"({"error":{"message":"enable_thinking must be true"}})", "application/json");
    });
    const auto generic = std::make_shared<core::llm::HttpLLMProvider>(fixture.url(),
        core::auth::ApiKeyCredentialSource::as_bearer("test-generic-key"), "qwen3.8-flash",
        std::make_unique<core::llm::protocols::OpenAIProtocol>(), core::config::ApiType::OpenAI,
        "generic-policy-isolation");
    CHECK(dynamic_cast<const core::llm::ContextTokenEstimator*>(generic.get()) == nullptr);
    core::llm::ChatRequest request;
    request.model = "qwen3.8-flash";
    request.effort = "none";
    bool failed = false;
    generic->stream_response(request, [&](const auto& chunk) { failed = failed || chunk.is_error; });
    CHECK(failed);
    CHECK(calls == 1);
}

TEST_CASE("Qwen repair remains eligible after a transport retry notice",
          "[integration][qwen][regression][http][isolation]") {
    QwenServer fixture;
    std::atomic<int> calls{0};
    fixture.server.Post("/compatible-mode/v1/chat/completions", [&](const auto& request, auto& response) {
        const auto call = ++calls;
        if (call == 1) {
            response.status = 500;
            response.set_content(R"({"error":{"message":"Temporary failure"}})", "application/json");
        } else if (request.body.find("\"enable_thinking\":false") != std::string::npos) {
            response.status = 400;
            response.set_content(R"({"error":{"message":"enable_thinking must be true"}})", "application/json");
        } else {
            response.set_content("data: {\"choices\":[{\"delta\":{\"content\":\"OK\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n", "text/event-stream");
        }
    });
    const auto provider = make_provider(fixture);
    core::llm::ChatRequest request;
    request.model = "qwen3.7-plus";
    request.effort = "none";
    bool failed = false, retried = false;
    std::string text;
    provider->stream_response(request, [&](const auto& chunk) {
        failed = failed || chunk.is_error;
        retried = retried || chunk.reset_attempt;
        if (!chunk.reset_attempt) text += chunk.content;
    });
    CHECK_FALSE(failed);
    CHECK(retried);
    CHECK(text == "OK");
    CHECK(calls == 3);
}

TEST_CASE("Parallel Qwen forks retain policy and isolate request state",
          "[integration][qwen][regression][http][isolation]") {
    QwenServer fixture;
    fixture.server.Post("/compatible-mode/v1/chat/completions", [&](const auto& request, auto& response) {
        if (request.body.find("\"enable_thinking\":false") != std::string::npos) {
            response.status = 400;
            response.set_content(R"({"error":{"message":"enable_thinking must be true"}})", "application/json");
        } else {
            const int tokens = request.body.find("Parent") != std::string::npos ? 5000 : 15000;
            response.set_content("data: {\"choices\":[{\"delta\":{\"content\":\"OK\"},\"finish_reason\":\"stop\"}]}\n\n"
                "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":" + std::to_string(tokens)
                + ",\"completion_tokens\":5}}\n\ndata: [DONE]\n\n", "text/event-stream");
        }
    });
    const auto parent = make_provider(fixture);
    const auto fork = std::dynamic_pointer_cast<core::llm::providers::QwenProvider>(parent->fork_for_parallel_request());
    REQUIRE(fork != nullptr);
    core::llm::ChatRequest request;
    request.model = "qwen3.7-plus";
    request.effort = "none";
    request.messages = {{.role = "user", .content = "Check"}};
    auto parent_request = request;
    parent_request.effort = "high";
    parent_request.messages.front().content = "Parent";
    std::atomic<bool> failed{false};
    const auto callback = [&](const auto& chunk) { if (chunk.is_error) failed = true; };
    std::jthread parent_thread([&] { parent->stream_response(parent_request, callback); });
    std::jthread fork_thread([&] { fork->stream_response(request, callback); });
    parent_thread.join();
    fork_thread.join();
    CHECK_FALSE(failed);
    CHECK(fork->reasoning_capabilities(request.model).supports(core::llm::ReasoningCapability::Required));
    CHECK_FALSE(parent->reasoning_capabilities(request.model).supports(core::llm::ReasoningCapability::Required));
    CHECK(fork->estimate_context_tokens(request.messages, request.model)
          == parent->estimate_context_tokens(request.messages, request.model));
    const auto inherited = fork->fork_for_parallel_request();
    CHECK(inherited->reasoning_capabilities(request.model).supports(core::llm::ReasoningCapability::Required));
}
