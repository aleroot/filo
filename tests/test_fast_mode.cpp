#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "core/auth/ICredentialSource.hpp"
#include "core/budget/TokenAccounting.hpp"
#include "core/llm/ClaudeModelTraits.hpp"
#include "core/llm/FastMode.hpp"
#include "core/llm/HttpLLMProvider.hpp"
#include "core/llm/HttpStreamExchange.hpp"
#include "core/llm/Models.hpp"
#include "core/llm/protocols/ClaudeProtocol.hpp"
#include "core/llm/protocols/GrokProtocol.hpp"
#include "core/llm/protocols/OpenAIResponsesProtocol.hpp"
#include "tui/PromptComponents.hpp"

#include <httplib.h>

#include <chrono>
#include <condition_variable>
#include <format>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace core::llm;
using namespace core::llm::protocols;
using Catch::Matchers::ContainsSubstring;
using namespace std::chrono_literals;

namespace {

/// Every test starts with no remembered refusal.
struct GateReset {
    GateReset() { FastModeGate::instance().reopen(); }
    ~GateReset() { FastModeGate::instance().reopen(); }
};

ChatRequest make_request(std::string model) {
    ChatRequest request;
    request.model = std::move(model);
    request.messages.push_back(Message{.role = "user", .content = "Hello"});
    return request;
}

/// An HTTP response with the given status, body and headers, as a protocol sees it.
struct FakeResponse {
    cpr::Header headers;
    std::string body;
    int status = 200;
    [[nodiscard]] HttpResponse view() const { return {.status_code = status, .body = body, .headers = headers}; }
};

class StaticCredentialSource final : public core::auth::ICredentialSource {
public:
    core::auth::AuthInfo get_auth() override {
        core::auth::AuthInfo auth;
        auth.headers["x-api-key"] = "test-key";
        return auth;
    }
};

/// An Anthropic endpoint that answers each request with the next scripted
/// reply and records what it was sent.
class ScriptedClaudeEndpoint {
public:
    struct Reply {
        int status = 200;
        std::string body;
        std::map<std::string, std::string> headers = {};
    };

    explicit ScriptedClaudeEndpoint(std::vector<Reply> replies) : replies_(std::move(replies)) {
        server_.Post("/v1/messages", [this](const httplib::Request& request, httplib::Response& response) {
            std::lock_guard lock(mutex_);
            bodies_.push_back(request.body);
            betas_.push_back(request.get_header_value("anthropic-beta"));
            const auto& reply = replies_.at(std::min(bodies_.size(), replies_.size()) - 1);
            response.status = reply.status;
            for (const auto& [name, value] : reply.headers) response.set_header(name, value);
            response.set_content(reply.body, reply.status == 200 ? "text/event-stream" : "application/json");
        });
    }
    ~ScriptedClaudeEndpoint() { stop(); }

    [[nodiscard]] int start() {
        const int port = server_.bind_to_any_port("127.0.0.1");
        if (port > 0) thread_ = std::thread([this] { server_.listen_after_bind(); });
        return port;
    }
    void stop() {
        server_.stop();
        if (thread_.joinable()) thread_.join();
    }
    [[nodiscard]] std::vector<std::string> bodies() const {
        std::lock_guard lock(mutex_);
        return bodies_;
    }
    [[nodiscard]] std::vector<std::string> betas() const {
        std::lock_guard lock(mutex_);
        return betas_;
    }

    /// A short answer whose usage names the speed it was served at.
    [[nodiscard]] static std::string stream(std::string_view speed) {
        return std::format(
            "event: message_start\n"
            "data: {{\"type\":\"message_start\",\"message\":{{\"id\":\"m1\",\"model\":\"claude-opus-5-5\","
            "\"usage\":{{\"input_tokens\":12,\"speed\":\"{}\"}}}}}}\n\n"
            "event: content_block_start\n"
            "data: {{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}\n\n"
            "event: content_block_delta\n"
            "data: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"text_delta\",\"text\":\"Hi\"}}}}\n\n"
            "event: content_block_stop\n"
            "data: {{\"type\":\"content_block_stop\",\"index\":0}}\n\n"
            "event: message_delta\n"
            "data: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"end_turn\"}},\"usage\":{{\"output_tokens\":3}}}}\n\n"
            "event: message_stop\n"
            "data: {{\"type\":\"message_stop\"}}\n\n",
            speed);
    }

private:
    httplib::Server server_;
    std::thread thread_;
    mutable std::mutex mutex_;
    std::vector<Reply> replies_;
    std::vector<std::string> bodies_;
    std::vector<std::string> betas_;
};

/// Streams @p request and returns its final chunk.
StreamChunk stream_final(LLMProvider& provider, const ChatRequest& request) {
    std::mutex mutex;
    std::condition_variable signal;
    std::optional<StreamChunk> final_chunk;
    provider.stream_response(request, [&](const StreamChunk& chunk) {
        if (!chunk.is_final) return;
        std::lock_guard lock(mutex);
        final_chunk = chunk;
        signal.notify_all();
    });
    std::unique_lock lock(mutex);
    REQUIRE(signal.wait_for(lock, 15s, [&] { return final_chunk.has_value(); }));
    return *final_chunk;
}

} // namespace

TEST_CASE("Fast mode settings and service tiers read as speeds", "[fast-mode]") {
    CHECK(parse_speed("on") == Speed::Fast);
    CHECK(parse_speed("FAST") == Speed::Fast);
    CHECK(parse_speed("off") == Speed::Standard);
    CHECK(parse_speed("standard") == Speed::Standard);
    CHECK_FALSE(parse_speed("maybe").has_value());
    CHECK_FALSE(parse_speed("").has_value());
    CHECK(speed_setting_value(Speed::Fast) == "on");

    CHECK(speed_of_service_tier("priority") == Speed::Fast);
    CHECK(speed_of_service_tier("fast") == Speed::Fast);
    CHECK(speed_of_service_tier("default") == Speed::Standard);
    CHECK(speed_of_service_tier("flex") == Speed::Standard);
    CHECK_FALSE(speed_of_service_tier("").has_value());
}

TEST_CASE("The fast mode gate cools down, closes, and reopens", "[fast-mode]") {
    FastModeGate gate;
    const auto now = FastModeGate::Clock::now();
    const auto key = FastModeGate::key("https://api.anthropic.com", "claude-opus-5-5");
    CHECK(gate.state(key, now).open());

    gate.record(key, {.kind = FastModeRejection::Kind::Cooldown, .cooldown = 300s, .reason = "rate limited"}, now);
    CHECK_FALSE(gate.state(key, now + 299s).open());
    CHECK_THAT(gate_note(gate.state(key, now), now), ContainsSubstring("fast again in 5m"));
    // The cooldown ends on its own.
    CHECK(gate.state(key, now + 301s).open());

    // A shorter refusal never shortens a longer wait.
    gate.record(key, {.kind = FastModeRejection::Kind::Cooldown, .cooldown = 600s}, now);
    gate.record(key, {.kind = FastModeRejection::Kind::Cooldown, .cooldown = 10s}, now);
    CHECK_FALSE(gate.state(key, now + 500s).open());

    // Other models are not affected.
    CHECK(gate.state(FastModeGate::key("https://api.anthropic.com", "claude-fable-5-2"), now).open());

    // A model the provider will not serve fast stays closed until reopened.
    gate.record(key, {.kind = FastModeRejection::Kind::Unavailable, .reason = "not enabled"}, now);
    CHECK(gate.state(key, now + 24h).kind == FastModeGate::State::Kind::Closed);
    CHECK(gate_note(gate.state(key, now), now) == "not enabled");
    gate.record(key, {.kind = FastModeRejection::Kind::Cooldown, .cooldown = 1s}, now);
    CHECK(gate.state(key, now + 24h).kind == FastModeGate::State::Kind::Closed);
    gate.reopen();
    CHECK(gate.state(key, now).open());
}

TEST_CASE("Fast mode tells the user only when the speed changes", "[fast-mode]") {
    const SpeedOutcome fast{.served = Speed::Fast};
    const SpeedOutcome limited{.served = Speed::Standard, .note = "fast mode rate limit reached",
                               .cause = "fast mode rate limit reached"};

    // Not asked for: nothing to say.
    CHECK_FALSE(speed_change_notice(std::nullopt, std::nullopt, limited));
    CHECK_FALSE(speed_change_notice(Speed::Standard, fast, limited));

    CHECK_FALSE(speed_change_notice(Speed::Fast, std::nullopt, fast));
    const auto fell_back = speed_change_notice(Speed::Fast, fast, limited);
    REQUIRE(fell_back);
    CHECK_THAT(*fell_back, ContainsSubstring("standard speed — fast mode rate limit reached"));
    // The same fallback again is not repeated, though its countdown moved on.
    const SpeedOutcome cooling{.served = Speed::Standard,
                               .note = "fast mode rate limit reached; fast again in 4m",
                               .cause = "fast mode rate limit reached"};
    CHECK_FALSE(speed_change_notice(Speed::Fast, limited, cooling));
    // A different reason is.
    CHECK(speed_change_notice(Speed::Fast, limited,
                              SpeedOutcome{.served = Speed::Standard, .note = "x", .cause = "x"}));
    const auto back = speed_change_notice(Speed::Fast, limited, fast);
    REQUIRE(back);
    CHECK_THAT(*back, ContainsSubstring("back to fast"));
}

TEST_CASE("Claude fast mode follows Anthropic's availability per exact model", "[fast-mode][claude]") {
    using claude::ClaudeFastMode;
    CHECK(claude::claude_fast_mode("claude-fable-5-2") == ClaudeFastMode::Api);
    CHECK(claude::claude_fast_mode("claude-mythos-5-2") == ClaudeFastMode::Api);
    CHECK(claude::claude_fast_mode("claude-opus-5-5") == ClaudeFastMode::Api);
    CHECK(claude::claude_fast_mode("claude-opus-5-5[1m]") == ClaudeFastMode::Api);
    CHECK(claude::claude_fast_mode("opus-5.5") == ClaudeFastMode::Api);
    CHECK(claude::claude_fast_mode("claude-opus-5") == ClaudeFastMode::ApiPreview);
    CHECK(claude::claude_fast_mode("claude-opus-5-6") == ClaudeFastMode::GoogleCloudOnly);
    // The bare alias is the current Opus.
    CHECK(claude::claude_fast_mode("opus") == ClaudeFastMode::GoogleCloudOnly);
    CHECK(claude::claude_fast_mode("fable") == ClaudeFastMode::Api);
    // Fast mode is not inherited by other versions.
    for (const auto* model : {"claude-opus-5-1", "claude-opus-5-7", "claude-fable-5-1", "claude-sonnet-5-6",
                              "claude-haiku-5-5", "claude-opus-4-8", "gpt-6.2"}) {
        CAPTURE(model);
        CHECK(claude::claude_fast_mode(model) == ClaudeFastMode::None);
    }
}

TEST_CASE("Claude offers fast mode only where Anthropic serves the model fast", "[fast-mode][claude]") {
    const ClaudeProtocol protocol;
    constexpr std::string_view kApi = "https://api.anthropic.com";
    CHECK(protocol.fast_mode_support(make_request("claude-opus-5-5"), kApi).available);
    CHECK(protocol.fast_mode_support(make_request("claude-fable-5-2"), kApi).available);

    const auto opus56 = protocol.fast_mode_support(make_request("claude-opus-5-6"), kApi);
    CHECK_FALSE(opus56.available);
    CHECK_THAT(opus56.reason, ContainsSubstring("Google Cloud"));
    // A gateway may be Claude on Google Cloud, which serves Opus 5.6 fast.
    CHECK(protocol.fast_mode_support(make_request("claude-opus-5-6"), "https://gateway.example").available);

    CHECK_FALSE(protocol.fast_mode_support(make_request("claude-sonnet-5-6"), kApi).available);
}

TEST_CASE("Claude reads which refusals are about fast mode", "[fast-mode][claude]") {
    const ClaudeProtocol protocol;
    SECTION("a fast-mode rate limit cools fast mode down for at least five minutes") {
        FakeResponse response{
            .headers = {{"anthropic-fast-output-tokens-remaining", "0"}, {"retry-after", "3"}},
            .body = R"({"type":"error","error":{"type":"rate_limit_error","message":"Rate limited"}})",
            .status = 429};
        const auto rejection = protocol.fast_mode_rejection(response.view());
        REQUIRE(rejection);
        CHECK(rejection->kind == FastModeRejection::Kind::Cooldown);
        CHECK(rejection->cooldown == 300s);
    }
    SECTION("a long Retry-After is kept") {
        FakeResponse response{
            .headers = {{"retry-after", "900"}},
            .body = R"({"type":"error","error":{"type":"rate_limit_error","message":"Fast mode rate limit exceeded"}})",
            .status = 429};
        const auto rejection = protocol.fast_mode_rejection(response.view());
        REQUIRE(rejection);
        CHECK(rejection->cooldown == 900s);
    }
    SECTION("an ordinary rate limit is not fast mode's") {
        FakeResponse response{
            .body = R"({"type":"error","error":{"type":"rate_limit_error","message":"Number of requests has exceeded your rate limit"}})",
            .status = 429};
        CHECK_FALSE(protocol.fast_mode_rejection(response.view()));
    }
    SECTION("fast capacity cools fast mode down; a general overload does not") {
        FakeResponse fast{.headers = {{"anthropic-fast-output-tokens-remaining", "0"}},
                          .body = R"({"type":"error","error":{"type":"overloaded_error"}})", .status = 529};
        const auto rejection = protocol.fast_mode_rejection(fast.view());
        REQUIRE(rejection);
        CHECK(rejection->kind == FastModeRejection::Kind::Cooldown);
        CHECK(rejection->reason == "fast mode is over capacity");
        FakeResponse general{.body = R"({"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}})",
                             .status = 529};
        CHECK_FALSE(protocol.fast_mode_rejection(general.view()));
    }
    SECTION("fast mode the account does not have turns it off for the model") {
        FakeResponse response{
            .body = R"({"type":"error","error":{"type":"invalid_request_error","message":"Fast mode requires usage credits"}})",
            .status = 400};
        const auto rejection = protocol.fast_mode_rejection(response.view());
        REQUIRE(rejection);
        CHECK(rejection->kind == FastModeRejection::Kind::Unavailable);
        CHECK(rejection->reason == "Fast mode requires usage credits");
    }
    SECTION("a subscription without usage credits turns fast mode off, not down") {
        // As a Max plan answered, live, on 2026-12-22.
        FakeResponse response{
            .body = R"({"type":"error","error":{"type":"rate_limit_error","message":"Usage credits are )"
                    R"(required for fast mode.","details":{"error_code":"credits_required",)"
                    R"("can_user_purchase_credits":true,"disabled_reason":"org_level_disabled"}}})",
            .status = 429};
        const auto rejection = protocol.fast_mode_rejection(response.view());
        REQUIRE(rejection);
        CHECK(rejection->kind == FastModeRejection::Kind::Unavailable);
        CHECK(rejection->reason == "Usage credits are required for fast mode.");
    }
    SECTION("a model the plan needs credits for is not about fast mode") {
        FakeResponse response{
            .body = R"({"type":"error","error":{"type":"rate_limit_error","message":"Usage credits are )"
                    R"(required for this model.","details":{"error_code":"credits_required"}}})",
            .status = 429};
        CHECK_FALSE(protocol.fast_mode_rejection(response.view()));
    }
    SECTION("an unrelated 400 is left to the transport") {
        FakeResponse response{
            .body = R"({"type":"error","error":{"type":"invalid_request_error","message":"messages: field required"}})",
            .status = 400};
        CHECK_FALSE(protocol.fast_mode_rejection(response.view()));
    }
}

TEST_CASE("The transport settles a speed before the request is written", "[fast-mode]") {
    GateReset reset;
    const ClaudeProtocol protocol;
    constexpr std::string_view kApi = "https://api.anthropic.com";

    auto unset = make_request("claude-opus-5-5");
    CHECK(settle_speed(unset, protocol, kApi).empty());
    CHECK(unset.speed == Speed::Standard);

    auto fast = make_request("claude-opus-5-5");
    fast.speed = Speed::Fast;
    CHECK(settle_speed(fast, protocol, kApi).empty());
    CHECK(fast.speed == Speed::Fast);

    auto unsupported = make_request("claude-opus-5-6");
    unsupported.speed = Speed::Fast;
    CHECK_THAT(settle_speed(unsupported, protocol, kApi).note, ContainsSubstring("Google Cloud"));
    CHECK(unsupported.speed == Speed::Standard);

    FastModeGate::instance().record(FastModeGate::key(kApi, "claude-opus-5-5"),
                                    {.kind = FastModeRejection::Kind::Cooldown, .cooldown = 60s,
                                     .reason = "fast mode rate limit reached"});
    auto cooling = make_request("claude-opus-5-5");
    cooling.speed = Speed::Fast;
    const auto cooled = settle_speed(cooling, protocol, kApi);
    CHECK_THAT(cooled.note, ContainsSubstring("fast mode rate limit reached; fast again in"));
    // The cause leaves the countdown out, so the notice is not repeated as it ticks.
    CHECK(cooled.cause == "fast mode rate limit reached");
    CHECK(cooling.speed == Speed::Standard);
}

TEST_CASE("Claude writes the speed and the preview beta only for a fast request", "[fast-mode][claude]") {
    ClaudeProtocol protocol;
    auto request = make_request("claude-opus-5-5");
    request.speed = Speed::Fast;
    protocol.prepare_request(request);
    CHECK_THAT(protocol.serialize(request), ContainsSubstring(R"("speed":"fast")"));
    request.speed = Speed::Standard;
    CHECK_THAT(protocol.serialize(request), !ContainsSubstring(R"("speed")"));

    // Opus 5's research preview needs the beta; the generally available models do not.
    const auto betas_for = [&](std::string model, Speed speed) {
        auto preview = make_request(std::move(model));
        preview.speed = speed;
        cpr::Header headers;
        protocol.prepare_headers(headers, preview, "https://api.anthropic.com");
        return headers["anthropic-beta"];
    };
    CHECK_THAT(betas_for("claude-opus-5", Speed::Fast), ContainsSubstring(std::string(claude::kFastModeBeta)));
    CHECK_THAT(betas_for("claude-opus-5", Speed::Standard), !ContainsSubstring(std::string(claude::kFastModeBeta)));
    CHECK_THAT(betas_for("claude-opus-5-5", Speed::Fast), !ContainsSubstring(std::string(claude::kFastModeBeta)));
}

TEST_CASE("Responses endpoints ask for fast mode with the priority tier", "[fast-mode][openai]") {
    SECTION("OpenAI's own API") {
        const OfficialOpenAIResponsesProtocol protocol(true);
        auto request = make_request("gpt-6.2");
        CHECK(protocol.fast_mode_support(request, "https://api.openai.com/v1").available);
        request.speed = Speed::Fast;
        CHECK_THAT(protocol.serialize(request), ContainsSubstring(R"("service_tier":"priority")"));
        request.speed = Speed::Standard;
        CHECK_THAT(protocol.serialize(request), !ContainsSubstring("service_tier"));
    }
    SECTION("a configured priority tier is the default speed, and turning fast off overrides it") {
        const OfficialOpenAIResponsesProtocol protocol(true, "priority");
        auto request = make_request("gpt-6.2");
        CHECK(protocol.default_speed(request) == Speed::Fast);
        request.speed = Speed::Standard;
        CHECK_THAT(protocol.serialize(request), ContainsSubstring(R"("service_tier":"default")"));
    }
    SECTION("a configured flex tier stays unless fast is asked for") {
        const OfficialOpenAIResponsesProtocol protocol(true, "flex");
        auto request = make_request("gpt-6.2");
        CHECK(protocol.default_speed(request) == Speed::Standard);
        request.speed = Speed::Standard;
        CHECK_THAT(protocol.serialize(request), ContainsSubstring(R"("service_tier":"flex")"));
        request.speed = Speed::Fast;
        CHECK_THAT(protocol.serialize(request), ContainsSubstring(R"("service_tier":"priority")"));
    }
    SECTION("an unknown Responses endpoint has no known fast tier") {
        const OpenAIResponsesProtocol protocol(false);
        CHECK_FALSE(protocol.fast_mode_support(make_request("some-model"), "https://example.test/v1").available);
    }
    SECTION("xAI's priority processing") {
        const GrokResponsesProtocol protocol;
        auto request = make_request("grok-4.7");
        CHECK(protocol.fast_mode_support(request, "https://api.x.ai/v1").available);
        request.speed = Speed::Fast;
        CHECK_THAT(protocol.serialize(request), ContainsSubstring(R"("service_tier":"priority")"));
    }
    SECTION("a refusal naming the tier turns fast mode off for the model") {
        const OfficialOpenAIResponsesProtocol protocol(true);
        FakeResponse refused{
            .body = R"({"error":{"message":"service_tier 'priority' is not available for this model"}})",
            .status = 400};
        const auto rejection = protocol.fast_mode_rejection(refused.view());
        REQUIRE(rejection);
        CHECK(rejection->kind == FastModeRejection::Kind::Unavailable);
        FakeResponse other{.body = R"({"error":{"message":"Invalid input"}})", .status = 400};
        CHECK_FALSE(protocol.fast_mode_rejection(other.view()));
    }
}

TEST_CASE("Codex fast mode follows the catalog's priority tier", "[fast-mode][codex]") {
    const CodexResponsesProtocol protocol(true);
    auto request = make_request("gpt-6.3-astra");
    request.catalog_service_tiers = std::vector<std::string>{"priority"};
    CHECK(protocol.fast_mode_support(request, "https://chatgpt.com/backend-api/codex").available);
    CHECK(protocol.default_speed(request) == Speed::Standard);
    request.speed = Speed::Fast;
    CHECK_THAT(protocol.serialize(request), ContainsSubstring(R"("service_tier":"priority")"));

    // A catalog that starts the model fast, turned off.
    request.catalog_default_service_tier = "priority";
    CHECK(protocol.default_speed(request) == Speed::Fast);
    request.speed = Speed::Standard;
    CHECK_THAT(protocol.serialize(request), !ContainsSubstring("service_tier"));

    // A model the catalog lists without the tier has no fast mode.
    auto plain = make_request("codex-mini");
    plain.catalog_service_tiers = std::vector<std::string>{};
    CHECK_FALSE(protocol.fast_mode_support(plain, "https://chatgpt.com/backend-api/codex").available);
}

TEST_CASE("A fast response is priced at fast rates", "[fast-mode][budget]") {
    const TokenUsage usage{.prompt_tokens = 1'000'000, .completion_tokens = 1'000'000};
    const double standard = core::budget::estimate_usage_cost(usage, "claude-opus-5-5");
    CHECK(standard > 0.0);
    CHECK(core::budget::estimate_usage_cost(usage, "claude-opus-5-5", Speed::Fast)
          == standard * core::budget::kFastModePriceMultiplier);
}

TEST_CASE("The footer shows what fast mode actually does", "[fast-mode][tui]") {
    using tui::FastModeBadge;
    const SpeedOutcome fast{.served = Speed::Fast};
    const SpeedOutcome standard{.served = Speed::Standard, .note = "cooling down"};
    CHECK(tui::fast_mode_badge(std::nullopt, std::nullopt, true) == FastModeBadge::Hidden);
    CHECK(tui::fast_mode_badge(Speed::Standard, std::nullopt, true) == FastModeBadge::Hidden);
    // Before any response: what the model can do.
    CHECK(tui::fast_mode_badge(Speed::Fast, std::nullopt, true) == FastModeBadge::Fast);
    CHECK(tui::fast_mode_badge(Speed::Fast, std::nullopt, false) == FastModeBadge::Standard);
    // After one: what it did.
    CHECK(tui::fast_mode_badge(Speed::Fast, standard, true) == FastModeBadge::Standard);
    CHECK(tui::fast_mode_badge(Speed::Fast, fast, false) == FastModeBadge::Fast);
    // A provider that defaults to fast shows it even unasked.
    CHECK(tui::fast_mode_badge(std::nullopt, fast, false) == FastModeBadge::Fast);
}

TEST_CASE("A fast Claude request reports the speed it was served at",
          "[fast-mode][claude][http]") {
    GateReset reset;
    ScriptedClaudeEndpoint endpoint({{.body = ScriptedClaudeEndpoint::stream("fast")}});
    const int port = endpoint.start();
    REQUIRE(port > 0);
    auto provider = std::make_shared<HttpLLMProvider>("http://127.0.0.1:" + std::to_string(port),
                             std::make_shared<StaticCredentialSource>(), "claude-opus-5-5",
                             std::make_unique<ClaudeProtocol>());

    auto request = make_request("claude-opus-5-5");
    request.speed = Speed::Fast;
    const auto final_chunk = stream_final(*provider, request);
    REQUIRE(final_chunk.speed);
    CHECK(final_chunk.speed->served == Speed::Fast);
    CHECK(final_chunk.speed->note.empty());
    REQUIRE(endpoint.bodies().size() == 1);
    CHECK_THAT(endpoint.bodies().front(), ContainsSubstring(R"("speed":"fast")"));
}

TEST_CASE("A fast-mode rate limit falls back to standard speed and cools down",
          "[fast-mode][claude][http]") {
    GateReset reset;
    ScriptedClaudeEndpoint endpoint({
        {.status = 429,
         .body = R"({"type":"error","error":{"type":"rate_limit_error","message":"Rate limited"}})",
         .headers = {{"anthropic-fast-output-tokens-remaining", "0"}, {"retry-after", "2"}}},
        {.body = ScriptedClaudeEndpoint::stream("standard")},
    });
    const int port = endpoint.start();
    REQUIRE(port > 0);
    const std::string base_url = "http://127.0.0.1:" + std::to_string(port);
    auto provider = std::make_shared<HttpLLMProvider>(base_url, std::make_shared<StaticCredentialSource>(), "claude-opus-5-5",
                             std::make_unique<ClaudeProtocol>());

    auto request = make_request("claude-opus-5-5");
    request.speed = Speed::Fast;
    const auto first = stream_final(*provider, request);
    CHECK_FALSE(first.is_error);
    REQUIRE(first.speed);
    CHECK(first.speed->served == Speed::Standard);
    CHECK(first.speed->note == "fast mode rate limit reached");

    // The same request went again at once, without the speed.
    auto bodies = endpoint.bodies();
    REQUIRE(bodies.size() == 2);
    CHECK_THAT(bodies[0], ContainsSubstring(R"("speed":"fast")"));
    CHECK_THAT(bodies[1], !ContainsSubstring(R"("speed")"));

    // The next request does not ask again while the cooldown lasts.
    const auto second = stream_final(*provider, request);
    REQUIRE(second.speed);
    CHECK(second.speed->served == Speed::Standard);
    CHECK_THAT(second.speed->note, ContainsSubstring("fast again in"));
    bodies = endpoint.bodies();
    REQUIRE(bodies.size() == 3);
    CHECK_THAT(bodies[2], !ContainsSubstring(R"("speed")"));
    CHECK_FALSE(provider->fast_mode_support("claude-opus-5-5").available);
}

TEST_CASE("A response served slower than asked says so", "[fast-mode][claude][http]") {
    GateReset reset;
    ScriptedClaudeEndpoint endpoint({{.body = ScriptedClaudeEndpoint::stream("standard")}});
    const int port = endpoint.start();
    REQUIRE(port > 0);
    auto provider = std::make_shared<HttpLLMProvider>("http://127.0.0.1:" + std::to_string(port),
                             std::make_shared<StaticCredentialSource>(), "claude-opus-5-5",
                             std::make_unique<ClaudeProtocol>());
    auto request = make_request("claude-opus-5-5");
    request.speed = Speed::Fast;
    const auto final_chunk = stream_final(*provider, request);
    REQUIRE(final_chunk.speed);
    CHECK(final_chunk.speed->served == Speed::Standard);
    CHECK_THAT(final_chunk.speed->note, ContainsSubstring("standard speed"));
}
