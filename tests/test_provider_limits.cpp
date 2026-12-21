#include <catch2/catch_test_macros.hpp>

#include "core/llm/protocols/GeminiCodeAssistProtocol.hpp"
#include "core/llm/protocols/GeminiProtocol.hpp"
#include "core/llm/protocols/KimiProtocol.hpp"
#include "core/llm/protocols/MistralProtocol.hpp"
#include "core/llm/protocols/OllamaProtocol.hpp"
#include "core/llm/protocols/OpenAIProtocol.hpp"
#include "core/llm/protocols/ProviderLimits.hpp"
#include "core/llm/protocols/ZaiProtocol.hpp"

#include <string>

using namespace core::llm::protocols;

namespace {

[[nodiscard]] std::optional<RateLimitInfo> refusal(int status, std::string_view body,
                                                   const cpr::Header& headers = {}) {
    return http_error_limit(HttpResponse{status, body, headers});
}

} // namespace

TEST_CASE("Error classes name a rate limit, an exhausted quota, or neither", "[rate-limit][limits]") {
    for (const auto name : {"rate_limit_error", "rate_limit_exceeded", "Too_Many_Requests",
                            "RESOURCE_EXHAUSTED", "rate_limit_reached_error"}) {
        INFO(name);
        CHECK(classify_limit(name) == LimitKind::RateLimit);
    }
    for (const auto name : {"insufficient_quota", "usage_limit_reached", "billing_hard_limit_reached",
                            "exceeded_current_quota_error"}) {
        INFO(name);
        CHECK(classify_limit(name) == LimitKind::Quota);
    }
    for (const auto name : {"", "overloaded_error", "server_error", "invalid_request_error",
                            "rate_limit_error_extra"}) {
        INFO(name);
        CHECK(classify_limit(name) == LimitKind::None);
        CHECK_FALSE(names_rate_limit(name));
    }
}

TEST_CASE("A limit heard after the headers makes the provider's state a limit", "[rate-limit][limits]") {
    // The headers said all was well; the limit wins, and the longer of the
    // two waits holds.
    const RateLimitInfo headers{.requests_limit = 50, .requests_reset = 100, .retry_after = 5};
    const auto merged = with_limit(headers, {.requests_reset = 900, .retry_after = 2});
    CHECK(merged.is_rate_limited);
    CHECK(merged.requests_limit == 50);
    CHECK(merged.requests_reset == 900);
    CHECK(merged.retry_after == 5);
}

TEST_CASE("A refused request names a limit by its status or its error class", "[rate-limit][limits]") {
    SECTION("429 and 402 are limits whatever the body says") {
        const cpr::Header wait{{"Retry-After", "120"}};
        const auto limited = refusal(429, "", wait);
        REQUIRE(limited);
        CHECK(limited->is_rate_limited);
        CHECK(limited->retry_after == 120);
        CHECK(refusal(402, R"({"error":{"message":"Insufficient Balance"}})"));
    }
    SECTION("another status counts when its error class names a limit") {
        CHECK(refusal(400, R"({"error":{"type":"insufficient_quota"}})"));
        CHECK(refusal(403, R"({"type":"error","error":{"type":"rate_limit_error","message":"x"}})"));
        CHECK(refusal(403, R"([{"error":{"code":403,"status":"RESOURCE_EXHAUSTED"}}])"));
    }
    SECTION("Google's RetryInfo gives the wait") {
        const auto limited = refusal(429, R"({"error":{"code":429,"status":"RESOURCE_EXHAUSTED","details":[
            {"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"37.2s"}]}})");
        REQUIRE(limited);
        CHECK(limited->retry_after == 38);
    }
    SECTION("a failure of the request or the service is not a limit") {
        CHECK_FALSE(refusal(200, R"({"error":{"type":"insufficient_quota"}})"));
        CHECK_FALSE(refusal(400, R"({"error":{"type":"invalid_request_error"}})"));
        CHECK_FALSE(refusal(503, R"({"error":{"type":"overloaded_error"}})"));
        CHECK_FALSE(refusal(500, "<html>Bad gateway</html>"));
    }
}

TEST_CASE("An error object in a stream is a failure that says whether it is a limit",
          "[rate-limit][limits]") {
    SECTION("a rate limit can be retried") {
        const auto failure = json_stream_error(
            R"({"error":{"code":429,"message":"Rate limit exceeded"},"choices":[{"delta":{},"finish_reason":"error"}]})");
        REQUIRE(failure);
        CHECK(failure->stream_error);
        CHECK(failure->rate_limit.is_rate_limited);
        CHECK(failure->retryable_stream_error);
        CHECK(failure->stream_error_type == "429");
        CHECK(failure->stream_error_message == "Rate limit exceeded");
    }
    SECTION("an exhausted quota cannot") {
        const auto failure = json_stream_error(R"({"error":{"type":"insufficient_quota","message":"No credit"}})");
        REQUIRE(failure);
        CHECK(failure->rate_limit.is_rate_limited);
        CHECK_FALSE(failure->retryable_stream_error);
        CHECK(failure->stream_error_type == "insufficient_quota");
    }
    SECTION("a server failure can be retried and is no limit") {
        const auto failure = json_stream_error(R"({"error":{"code":"server_error","message":"Upstream died"}})");
        REQUIRE(failure);
        CHECK_FALSE(failure->rate_limit.is_rate_limited);
        CHECK(failure->retryable_stream_error);
    }
    SECTION("Ollama's bare message is a failure only") {
        const auto failure = json_stream_error(R"({"error":"model runner has unexpectedly stopped"})");
        REQUIRE(failure);
        CHECK_FALSE(failure->rate_limit.is_rate_limited);
        CHECK_FALSE(failure->retryable_stream_error);
        CHECK(failure->stream_error_message == "model runner has unexpectedly stopped");
    }
    SECTION("an ordinary chunk is not") {
        CHECK_FALSE(json_stream_error(R"({"choices":[{"delta":{"content":"the \"error\" was mine"}}]})"));
        CHECK_FALSE(json_stream_error(R"({"error":null,"choices":[]})"));
        CHECK_FALSE(json_stream_error("not json \"error\""));
    }
}

TEST_CASE("Every stream wire surfaces a limit the provider failed it with", "[rate-limit][limits][protocol]") {
    const auto limited = [](ApiProtocolBase&& protocol, std::string_view event) {
        const auto result = protocol.parse_event(event);
        CHECK(result.stream_error);
        return result.rate_limit.is_rate_limited || names_rate_limit(result.stream_error_type);
    };
    const std::string openai = R"(data: {"error":{"code":429,"message":"Rate limit exceeded"}})";
    CHECK(limited(OpenAIProtocol{}, openai));
    CHECK(limited(MistralProtocol{}, openai));
    CHECK(limited(KimiProtocol{}, R"(data: {"error":{"type":"exceeded_current_quota_error","message":"Out"}})"));
    const std::string google = R"(data: {"error":{"code":429,"status":"RESOURCE_EXHAUSTED","message":"Quota"}})";
    CHECK(limited(GeminiProtocol{}, google));
    CHECK(limited(GeminiCodeAssistProtocol{}, google));
    CHECK(limited(OllamaProtocol{}, R"({"error":{"code":429,"message":"weekly usage limit"}})"));
    // Z.ai names its plan limits by business code, on either wire.
    CHECK(limited(ZaiProtocol{}, R"(data: {"error":{"code":1308,"message":"Usage limit reached"}})"));
    CHECK(limited(ZaiCodingProtocol{},
                  "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"1308\",\"message\":\"Usage limit\"}}"));
    CHECK_FALSE(limited(ZaiProtocol{}, R"(data: {"error":{"code":1214,"message":"Bad request"}})"));
}
