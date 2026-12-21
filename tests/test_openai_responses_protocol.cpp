#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "core/llm/protocols/OpenAIResponsesProtocol.hpp"
#include "core/llm/protocols/ReasoningEffortRejection.hpp"
#include "core/llm/protocols/GrokProtocol.hpp"
#include "core/llm/protocols/DashScopeProtocol.hpp"
#include "core/tools/AsyncUserMessages.hpp"
#include "core/tools/CodexWebRun.hpp"
#include "core/tools/SleepTool.hpp"
#include "core/llm/CodexUsageClient.hpp"
#include "core/llm/LLMProvider.hpp"
#include "core/llm/HttpLLMProvider.hpp"
#include "core/llm/ModelRegistry.hpp"
#include "core/llm/ModelCatalogProvider.hpp"
#include "core/llm/OpenAIEndpointUtils.hpp"
#include "core/llm/PlanCreditPricing.hpp"
#include "core/llm/Models.hpp"
#include "core/utils/ClientPlatform.hpp"
#include "core/utils/Base64.hpp"

#include <chrono>
#include <filesystem>
#include <format>
#include <fstream>
#include <regex>
#include <simdjson.h>
#include <tuple>

using namespace core::llm;
using namespace core::llm::protocols;

namespace {

/// @p payload without the ids CodexResponsesProtocol gives the items it sends
/// (ResponseItemIds), for checks of the layout alone.
[[nodiscard]] std::string without_item_ids(std::string payload) {
    static const std::regex id(R"re("id":"[a-z]+_[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",)re");
    return std::regex_replace(payload, id, "");
}

} // namespace

namespace {

std::filesystem::path make_temp_image_file(std::string_view filename = "filo-responses-image.png") {
    const auto path = std::filesystem::temp_directory_path() / filename;
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << "fake-image";
    return path;
}

/// A Responses API that keeps conversations on the server (as Qwen's does):
/// the continuity bookkeeping the public OpenAI path no longer uses.
class StatefulResponsesProtocol final : public OpenAIResponsesProtocol {
public:
    [[nodiscard]] std::unique_ptr<ApiProtocolBase> clone() const override {
        auto cloned = std::make_unique<StatefulResponsesProtocol>();
        share_continuity_state_with(*cloned);
        return cloned;
    }

protected:
    [[nodiscard]] ConversationContextStrategy conversation_context_strategy() const noexcept override {
        return ConversationContextStrategy::StatefulPreviousResponse;
    }
};

/// The endpoint answers "Reply." and completes as @p response_id.
void stream_reply(ApiProtocolBase& stream, std::string_view response_id) {
    (void)stream.parse_event(R"({"type":"response.output_text.delta","delta":"Reply."})");
    (void)stream.parse_event(std::string(R"({"type":"response.completed","response":{"id":")")
                             + std::string(response_id) + R"("}})");
    stream.on_response(HttpResponse{200, "", {}});
}

} // namespace

TEST_CASE("OpenAIResponsesProtocol - build_url uses /responses endpoint",
          "[openai][responses][url]") {
    OpenAIResponsesProtocol protocol;
    REQUIRE(protocol.build_url("https://api.openai.com/v1", "gpt-5")
            == "https://api.openai.com/v1/responses");
}

TEST_CASE("OpenAIResponsesProtocol - build_url supports xAI Grok Responses endpoint",
          "[openai][responses][url][grok]") {
    OpenAIResponsesProtocol protocol;
    REQUIRE(protocol.build_url("https://api.x.ai/v1", "grok-4.5")
            == "https://api.x.ai/v1/responses");
}

TEST_CASE("OpenAIResponsesProtocol - serializer emits responses request fields",
          "[openai][responses][serializer]") {
    OpenAIResponsesProtocol protocol;

    ChatRequest req;
    req.model = "gpt-5";
    req.stream = true;
    req.messages.push_back(Message{
        .role = "system",
        .content = "You are a coding assistant."
    });
    req.messages.push_back(Message{
        .role = "user",
        .content = "Say hello."
    });
    req.max_tokens = 200;

    const std::string payload = protocol.serialize(req);

    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("model":"gpt-5")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("instructions":"You are a coding assistant.")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("input":[{"type":"message","role":"user")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("stream":true)"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("max_output_tokens":200)"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("tool_choice":"auto")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("parallel_tool_calls":false)"));
}

TEST_CASE("GPT-6.2 opens the input with the system prompt instead of caching-blind instructions",
          "[openai][responses][serializer][cache]") {
    const auto request = [](std::string model) {
        ChatRequest req;
        req.model = std::move(model);
        req.messages.push_back(Message{.role = "system", .content = "You are a coding assistant."});
        req.messages.push_back(Message{.role = "user", .content = "Say hello."});
        return req;
    };
    OpenAIResponsesProtocol protocol;
    for (const auto* model : {"gpt-6.2-sol", "gpt-6.2-astra", "gpt-6.2"}) {
        CAPTURE(model);
        const auto payload = protocol.serialize(request(model));
        CHECK_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("instructions")"));
        CHECK_THAT(payload, Catch::Matchers::ContainsSubstring(
            R"("input":[{"type":"message","role":"developer","content":[{"type":"input_text",)"
            R"("text":"You are a coding assistant."}]},{"type":"message","role":"user")"));
        CHECK_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("role":"system")"));
    }
    // GPT-6.1 caches `instructions`, and a continued response keeps them:
    // a stored response does not carry them over.
    CHECK_THAT(protocol.serialize(request("gpt-6.1-sol")),
               Catch::Matchers::ContainsSubstring(R"("instructions":"You are a coding assistant.")"));
    auto chained = request("gpt-6.2-sol");
    chained.previous_response_id = "resp_1";
    const auto continued = protocol.serialize(chained);
    CHECK_THAT(continued, Catch::Matchers::ContainsSubstring(R"("instructions":"You are a coding assistant.")"));
    CHECK_THAT(continued, !Catch::Matchers::ContainsSubstring(R"("role":"developer")"));
    // No system prompt, no empty developer message.
    ChatRequest bare;
    bare.model = "gpt-6.2-sol";
    bare.messages.push_back(Message{.role = "user", .content = "Hi."});
    CHECK_THAT(protocol.serialize(bare), Catch::Matchers::ContainsSubstring(R"("input":[{"type":"message","role":"user")"));
}

TEST_CASE("The official OpenAI API asks GPT-5.6+ for the 12-hour prompt cache when configured",
          "[openai][responses][serializer][cache]") {
    using namespace std::chrono_literals;
    ChatRequest req;
    req.model = "gpt-6.2-sol";
    req.messages.push_back(Message{.role = "user", .content = "Hi."});
    constexpr std::string_view kTwelveHours = R"("prompt_cache_options":{"mode":"implicit","ttl":"12h"})";

    const OpenAIResponsesProtocol extended(true, {}, PromptCacheTtl::Extended);
    CHECK_THAT(extended.serialize(req), Catch::Matchers::ContainsSubstring(std::string(kTwelveHours)));
    const auto profile = extended.prompt_cache_profile("gpt-6.2-sol");
    CHECK(profile.basis == PromptCacheBasis::Documented);
    CHECK(profile.ttl == 12h);
    CHECK(profile.read_cost_percent == 5);
    CHECK(profile.write_cost_percent == 250);
    CHECK_FALSE(profile.replay_renews);

    const OpenAIResponsesProtocol standard(true, {}, PromptCacheTtl::Standard);
    CHECK_THAT(standard.serialize(req), !Catch::Matchers::ContainsSubstring("prompt_cache_options"));
    CHECK(standard.prompt_cache_profile("gpt-5.6-sol").ttl == 30min);
    CHECK(standard.prompt_cache_profile("gpt-5.6-sol").read_cost_percent == 10);
    CHECK(standard.prompt_cache_profile("gpt-5.6-sol").write_cost_percent == 125);

    // Older models, and endpoints that never said they accept the field,
    // keep the estimate and send nothing.
    req.model = "gpt-5.4";
    CHECK_THAT(extended.serialize(req), !Catch::Matchers::ContainsSubstring("prompt_cache_options"));
    CHECK(extended.prompt_cache_profile("gpt-5.4").basis == PromptCacheBasis::Estimated);
    req.model = "gpt-6.2-sol";
    const OpenAIResponsesProtocol proxy;
    CHECK_THAT(proxy.serialize(req), !Catch::Matchers::ContainsSubstring("prompt_cache_options"));
    CHECK(proxy.prompt_cache_profile("gpt-6.2-sol").basis == PromptCacheBasis::Estimated);
    CHECK_THAT(CodexResponsesProtocol{}.serialize(req), !Catch::Matchers::ContainsSubstring("prompt_cache_options"));

    CHECK(parse_prompt_cache_ttl("12h") == PromptCacheTtl::Extended);
}

TEST_CASE("A prefix sent once asks the official OpenAI API not to write it",
          "[openai][responses][serializer][cache]") {
    // The summary of a conversation whose cache expired: GPT-5.6+ bill a
    // write above plain input, and explicit mode without a breakpoint writes
    // nothing (developers.openai.com/api/docs/guides/prompt-caching).
    ChatRequest req;
    req.model = "gpt-6.2-sol";
    req.messages.push_back(Message{.role = "user", .content = "Summarize."});
    req.cache_prefix = false;
    constexpr std::string_view kNoWrite = R"("prompt_cache_options":{"mode":"explicit"})";

    for (const auto ttl : {PromptCacheTtl::Standard, PromptCacheTtl::Extended}) {
        const OpenAIResponsesProtocol official(true, {}, ttl);
        const auto payload = official.serialize(req);
        CHECK_THAT(payload, Catch::Matchers::ContainsSubstring(std::string(kNoWrite)));
        CHECK_THAT(payload, !Catch::Matchers::ContainsSubstring("prompt_cache_breakpoint"));
        CHECK_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("ttl")"));
    }
    // No such field where the endpoint never said it accepts one, or on a
    // model with no write charge.
    CHECK_THAT(CodexResponsesProtocol{}.serialize(req), !Catch::Matchers::ContainsSubstring("prompt_cache_options"));
    req.model = "gpt-5.4";
    CHECK_THAT(OpenAIResponsesProtocol(true, {}, PromptCacheTtl::Standard).serialize(req),
               !Catch::Matchers::ContainsSubstring("prompt_cache_options"));
}

TEST_CASE("A refused reasoning effort is read from OpenAI-style errors",
          "[openai][responses][reasoning][rejection]") {
    const auto error = [](std::string_view message, std::string_view param = "reasoning.effort") {
        return std::format(R"({{"error":{{"message":"{}","type":"invalid_request_error","param":"{}",)"
                           R"("code":"unsupported_value"}}}})",
                           message, param);
    };
    const auto parse = [](std::string_view body, std::string_view sent = "high", int status = 400) {
        return parse_reasoning_effort_rejection(status, body, sent);
    };
    const auto xhigh = parse(error("Unsupported value: 'xhigh' is not supported with this model. "
                                   "Supported values are: 'low', 'medium', and 'high'."),
                             "xhigh");
    REQUIRE(xhigh);
    CHECK(xhigh->rejected == "xhigh");
    CHECK(xhigh->replacement == "high");
    // A value below every listed one moves up to the weakest.
    const auto none = parse(error("Unsupported value: 'none' is not supported with this model. "
                                  "Supported values are: 'low', 'medium', 'high' and 'xhigh'."),
                            "none");
    REQUIRE(none);
    CHECK(none->replacement == "low");
    // Gateways that list levels without naming the param, and say nothing
    // quoted: the sent value is the refused one.
    const auto gateway = parse(error("reasoning_effort max not supported, valid levels: low, medium", ""), "max");
    REQUIRE(gateway);
    CHECK(gateway->rejected == "max");
    CHECK(gateway->replacement == "medium");
    // No list: the effort is omitted.
    const auto bare = parse(error("Invalid reasoning.effort."), "medium");
    REQUIRE(bare);
    CHECK(bare->replacement.empty());

    CHECK_FALSE(parse(error("Unsupported value: 'xhigh'.", "temperature")));
    // Another field's error that mentions the effort as context is not about it.
    CHECK_FALSE(parse(error("temperature is unsupported when reasoning.effort is high", "temperature")));
    // Quoted supported values are not the refused one: the sent value is.
    const auto listed = parse(error("Invalid reasoning.effort; supported values: 'low', 'medium', 'high'"), "max");
    REQUIRE(listed);
    CHECK(listed->rejected == "max");
    CHECK(listed->replacement == "high");
    CHECK_FALSE(parse(error("Unsupported value: 'xhigh' for reasoning.effort."), "high", 500));
    CHECK_FALSE(parse("not json"));
    // The field, but not its value: nothing to substitute.
    CHECK_FALSE(parse(R"({"error":{"message":"reasoning.effort requires a different model",)"
                      R"("param":"reasoning.effort","code":"invalid_request"}})",
                      "high"));
    // The sent value wins over another quoted effort, and the list ends with
    // its clause.
    const auto named = parse(error("default is 'low'; reasoning.effort 'high' is unsupported; supported values: "
                                   "medium. Previously high was accepted"),
                             "high");
    REQUIRE(named);
    CHECK(named->rejected == "high");
    CHECK(named->replacement == "medium");
    CHECK_FALSE(parse(error("Invalid reasoning.effort."), ""));
    // Without a known sent value, the quoted one before the list is refused.
    const auto unknown = parse(error("Unsupported value: 'xhigh'. Supported values are: 'low' and 'high'."), "");
    REQUIRE(unknown);
    CHECK(unknown->rejected == "xhigh");
    CHECK(unknown->replacement == "high");
}

TEST_CASE("A refused reasoning effort is retried once and remembered for the model",
          "[openai][responses][reasoning][rejection]") {
    const cpr::Header no_headers;
    const std::string refused = R"({"error":{"message":"Unsupported value: 'max' is not supported with this model. )"
                                R"(Supported values are: 'low', 'medium', and 'high'.","param":"reasoning.effort"}})";
    OpenAIResponsesProtocol protocol;
    ChatRequest req;
    req.model = "gpt-5.6-sol";
    req.effort = "max";
    req.messages.push_back(Message{.role = "user", .content = "Hi."});
    protocol.prepare_request(req);
    REQUIRE_THAT(protocol.serialize(req), Catch::Matchers::ContainsSubstring(R"("effort":"max")"));

    REQUIRE(protocol.rebuilds_after_rejection(HttpResponse{400, refused, no_headers}));
    protocol.reset_attempt_state();
    CHECK_THAT(protocol.serialize(req), Catch::Matchers::ContainsSubstring(R"("effort":"high")"));

    // Later requests, on clones too, send the substitute from the start; other
    // models are untouched.
    auto clone = protocol.clone();
    auto next = req;
    clone->prepare_request(next);
    CHECK_THAT(clone->serialize(next), Catch::Matchers::ContainsSubstring(R"("effort":"high")"));
    next.model = "gpt-5.6-terra";
    CHECK_THAT(clone->serialize(next), Catch::Matchers::ContainsSubstring(R"("effort":"max")"));
    // A request that went out with the refused value before the substitute
    // was recorded rebuilds with it too.
    OpenAIResponsesProtocol concurrent;
    auto other = req;
    other.model = "gpt-5.6-luna";
    const std::string luna_refused = R"({"error":{"message":"Unsupported value: 'max'. Supported values are: )"
                                     R"('low' and 'medium'.","param":"reasoning.effort"}})";
    auto first = concurrent.clone();
    auto second = concurrent.clone();
    first->prepare_request(other);
    second->prepare_request(other);
    (void)first->serialize(other);
    (void)second->serialize(other);
    REQUIRE(first->rebuilds_after_rejection(HttpResponse{400, luna_refused, no_headers}));
    REQUIRE(second->rebuilds_after_rejection(HttpResponse{400, luna_refused, no_headers}));
    CHECK_THAT(second->serialize(other), Catch::Matchers::ContainsSubstring(R"("effort":"medium")"));

    // Conflicting answers cannot cycle: a substitute the endpoint already
    // refused becomes no effort.
    OpenAIResponsesProtocol conflicting;
    auto cyc = req;
    cyc.model = "gpt-6.1-sol";
    cyc.effort = "high";
    const auto refuse = [&](std::string_view value, std::string_view supported) {
        return std::format(R"({{"error":{{"message":"Unsupported value: '{}'. Supported values are: '{}'.",)"
                           R"("param":"reasoning.effort","code":"unsupported_value"}}}})",
                           value, supported);
    };
    conflicting.prepare_request(cyc);
    REQUIRE_THAT(conflicting.serialize(cyc), Catch::Matchers::ContainsSubstring(R"("effort":"high")"));
    REQUIRE(conflicting.rebuilds_after_rejection(HttpResponse{400, refuse("high", "low"), no_headers}));
    REQUIRE_THAT(conflicting.serialize(cyc), Catch::Matchers::ContainsSubstring(R"("effort":"low")"));
    REQUIRE(conflicting.rebuilds_after_rejection(HttpResponse{400, refuse("low", "high"), no_headers}));
    CHECK_THAT(conflicting.serialize(cyc), !Catch::Matchers::ContainsSubstring(R"("effort")"));
    // With no effort on the wire there is nothing left to substitute.
    CHECK_FALSE(conflicting.rebuilds_after_rejection(HttpResponse{400, refuse("low", "high"), no_headers}));

    // A conversation reset keeps what the endpoint said about the model.
    protocol.reset_state();
    CHECK_THAT(protocol.serialize(req), Catch::Matchers::ContainsSubstring(R"("effort":"high")"));
}

TEST_CASE("A response reporting dropped reasoning items still completes",
          "[openai][responses][stream]") {
    OpenAIResponsesProtocol protocol;
    const auto result = protocol.parse_event(
        R"({"type":"response.completed","response":{"id":"resp_1","input_transformations":[)"
        R"({"type":"reasoning_removed","reason":"prefix_mismatch"},{"type":"other","reason":"x"}]}})");
    CHECK(result.done);
    CHECK(protocol.last_response_id() == "resp_1");
}

TEST_CASE("OpenAIResponsesProtocol omits reasoning.summary on the public API",
          "[openai][responses][serializer][reasoning]") {
    OpenAIResponsesProtocol protocol;
    ChatRequest req;
    req.model = "gpt-5.6-sol";
    req.messages.push_back(Message{.role = "user", .content = "Hello."});

    const std::string payload = protocol.serialize(req);
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("reasoning")"));
}

TEST_CASE("CodexResponsesProtocol asks for an auto reasoning summary like the Codex terminal client",
          "[openai][responses][codex][serializer][reasoning]") {
    CodexResponsesProtocol protocol;
    ChatRequest req;
    req.model = "gpt-5.6-sol";
    req.messages.push_back(Message{.role = "user", .content = "Hello."});

    const std::string payload = protocol.serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("reasoning":{"summary":"auto"})"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("effort")"));
    // codex-rs ConcurrentReasoningSummaries: a summary streams with sequential cutoff.
    CHECK_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("stream_options":{"reasoning_summary_delivery":"sequential_cutoff"})"));
    req.catalog_reasoning.emplace();
    req.catalog_reasoning->summary_supported = false;
    const std::string unsupported = protocol.serialize(req);
    CHECK_THAT(unsupported, !Catch::Matchers::ContainsSubstring(R"("summary")"));
    CHECK_THAT(unsupported, !Catch::Matchers::ContainsSubstring("stream_options"));
    // Codex 0.174+ sends `auto` whatever the catalog's default summary is.
    req.catalog_reasoning->summary_supported = true;
    for (const auto* catalog_default : {"none", "detailed"}) {
        CAPTURE(catalog_default);
        req.catalog_reasoning->default_summary = catalog_default;
        CHECK_THAT(protocol.serialize(req), Catch::Matchers::ContainsSubstring(R"("summary":"auto")"));
    }
}

TEST_CASE("Codex Responses Lite carries tools in input and advertises its wire mode",
          "[openai][responses][codex][serializer]") {
    CodexResponsesProtocol protocol;
    ChatRequest req;
    req.model = "test-model";
    req.catalog_wire_protocol = "responses_lite";
    req.messages.push_back(Message{.role = "user", .content = "Hello"});
    req.tools.push_back(Tool{.function = {.name = "lookup", .description = "Look up data"}});
    const auto payload = protocol.serialize(req);
    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    REQUIRE(parser.parse(simdjson::padded_string(payload)).get(doc) == simdjson::SUCCESS);
    simdjson::dom::array input;
    REQUIRE(doc["input"].get(input) == simdjson::SUCCESS);
    REQUIRE(input.size() == 2);
    auto first = *input.begin();
    CHECK(std::string_view(first["type"]) == "additional_tools");
    CHECK(std::string_view(first["tools"].at(0)["name"]) == "functions");
    CHECK(std::string_view(first["tools"].at(0)["tools"].at(0)["name"]) == "lookup");
    CHECK(doc["tools"].error() == simdjson::NO_SUCH_FIELD);
    CHECK(std::string_view(doc["reasoning"]["context"]) == "all_turns");
    cpr::Header headers;
    protocol.prepare_headers(headers, req, "https://chatgpt.com/backend-api/codex");
    CHECK(headers.at("x-openai-internal-codex-responses-lite") == "true");
    req.transport_turn_id = "turn";
    const auto ws_payload = protocol.serialize_websocket_request(req);
    CHECK_THAT(ws_payload, Catch::Matchers::ContainsSubstring(
        R"("ws_request_header_x_openai_internal_codex_responses_lite":"true")"));
    simdjson::dom::element ws_doc;
    REQUIRE(parser.parse(simdjson::padded_string(ws_payload)).get(ws_doc) == simdjson::SUCCESS);
    ToolCall call;
    call.id = "call_1";
    call.function.name = "lookup";
    call.function.arguments = "{}";
    req.messages.push_back(Message{.role = "assistant", .tool_calls = {call}});
    req.messages.push_back(Message{.role = "tool", .content = "result", .tool_call_id = "call_1"});
    const auto replay = protocol.serialize(req);
    REQUIRE_THAT(replay, Catch::Matchers::ContainsSubstring(
        R"("name":"lookup","namespace":"functions","arguments":"{}")"));
}

TEST_CASE("CodexResponsesProtocol matches Codex stream idle and retry budgets",
          "[openai][responses][codex][timeout][retry]") {
    using namespace std::chrono_literals;
    const auto generic = OpenAIResponsesProtocol{}.stream_timeouts();
    CHECK(generic.response_start == 120s);
    CHECK(generic.inactivity == 240s);
    CHECK(OpenAIResponsesProtocol{}.stream_retry_policy().retry_only_before_output);

    const auto timeouts = CodexResponsesProtocol{}.stream_timeouts();
    CHECK(timeouts.response_start == 300s);
    CHECK(timeouts.inactivity == 300s);

    const auto retries = CodexResponsesProtocol{}.stream_retry_policy();
    CHECK(retries.max_retries == 5);
    CHECK_FALSE(retries.retry_only_before_output);
}

TEST_CASE("OpenAIResponsesProtocol - GPT-5.6 preserves max reasoning effort",
          "[openai][responses][serializer][effort]") {
    OpenAIResponsesProtocol protocol;

    ChatRequest req;
    req.model = "gpt-5.6-terra";
    req.effort = "max";
    req.messages.push_back(Message{.role = "user", .content = "Solve this."});

    const std::string payload = protocol.serialize(req);
    REQUIRE_THAT(payload,
                 Catch::Matchers::ContainsSubstring(R"("reasoning":{"effort":"max"})"));
}

TEST_CASE("OpenAIResponsesProtocol - clamps private Codex effort tiers",
          "[openai][responses][serializer][effort]") {
    OpenAIResponsesProtocol protocol;
    ChatRequest req;
    req.model = "gpt-5.6-sol";
    req.effort = "ultra";
    req.messages.push_back(Message{.role = "user", .content = "Solve this."});
    CHECK_THAT(protocol.serialize(req),
               Catch::Matchers::ContainsSubstring(R"("reasoning":{"effort":"max"})"));

    req.model = "gpt-5.6-luna";
    CHECK_THAT(protocol.serialize(req),
               Catch::Matchers::ContainsSubstring(R"("reasoning":{"effort":"max"})"));

    CodexResponsesProtocol codex;
    req.model = "gpt-5.6-sol";
    CHECK_THAT(codex.serialize(req),
               Catch::Matchers::ContainsSubstring(
                   R"("reasoning":{"effort":"max","summary":"auto"})"));

    req.model = "gpt-6.1-terra";
    CHECK_THAT(codex.serialize(req),
               Catch::Matchers::ContainsSubstring(
                   R"("reasoning":{"effort":"max","summary":"auto"})"));
    req.effort = "off";
    CHECK_THAT(codex.serialize(req),
               Catch::Matchers::ContainsSubstring(R"("reasoning":{"summary":"auto"})"));
}

TEST_CASE("HttpLLMProvider - configured effort stands in for an unset session effort",
          "[openai][responses][provider][effort]") {
    // The single seam: providers.<name>.reasoning_effort is applied to the
    // outbound request by the provider, whatever the protocol. Observed here
    // through the durable effort-update item (no network: empty provider name
    // skips catalog discovery, and the GPT-6.2 bundled seed accepts the item).
    auto make_provider = [](std::string configured) {
        return HttpLLMProvider(
            "https://chatgpt.com/backend-api/codex",
            nullptr, "gpt-6.2-sol",
            std::make_unique<CodexResponsesProtocol>(),
            core::config::ApiType::OpenAI, "", {}, {}, {}, {}, {},
            std::move(configured));
    };
    ChatRequest req;
    req.model = "gpt-6.2-sol";

    // The configured effort overrides the model's catalog default (low).
    auto configured = make_provider("high");
    auto items = configured.conversation_control_items(req);
    REQUIRE(items.size() == 1);
    CHECK(items[0].payload
          == R"({"type":"configuration_update","reasoning":{"effort":"high"}})");

    // An explicit session effort still wins over the configured effort.
    req.effort = "medium";
    items = configured.conversation_control_items(req);
    REQUIRE(items.size() == 1);
    CHECK(items[0].payload
          == R"({"type":"configuration_update","reasoning":{"effort":"medium"}})");

    // With no configured effort the catalog default applies.
    req.effort.clear();
    auto unconfigured = make_provider("");
    items = unconfigured.conversation_control_items(req);
    REQUIRE(items.size() == 1);
    CHECK(items[0].payload
          == R"({"type":"configuration_update","reasoning":{"effort":"low"}})");

    // Structured-output helper calls are exempt: the configured effort must not
    // force thinking onto their tight budgets, so the catalog default stands.
    req.response_format = {.type = ResponseFormat::Type::JsonObject};
    items = configured.conversation_control_items(req);
    REQUIRE(items.size() == 1);
    CHECK(items[0].payload
          == R"({"type":"configuration_update","reasoning":{"effort":"low"}})");
}

TEST_CASE("HttpLLMProvider - configured effort is parsed like a session selection",
          "[openai][responses][provider][effort]") {
    auto make_provider = [](std::string configured) {
        return HttpLLMProvider(
            "https://chatgpt.com/backend-api/codex",
            nullptr, "gpt-6.2-sol",
            std::make_unique<CodexResponsesProtocol>(),
            core::config::ApiType::OpenAI, "", {}, {}, {}, {}, {},
            std::move(configured));
    };
    ChatRequest req;
    req.model = "gpt-6.2-sol";
    auto payload_of = [&](const std::string& configured) {
        auto items = make_provider(configured).conversation_control_items(req);
        REQUIRE(items.size() == 1);
        return items[0].payload;
    };
    // "auto" means unset, so the catalog default (low) stands, as for session auto.
    CHECK(payload_of("auto")
          == R"({"type":"configuration_update","reasoning":{"effort":"low"}})");
    // Case and whitespace are canonicalized.
    CHECK(payload_of(" High ")
          == R"({"type":"configuration_update","reasoning":{"effort":"high"}})");
    // An unrecognized value is ignored, leaving the catalog default.
    CHECK(payload_of("bogus")
          == R"({"type":"configuration_update","reasoning":{"effort":"low"}})");
}

TEST_CASE("OpenAIResponsesProtocol - GPT-6.2 drops rejected reasoning efforts",
          "[openai][responses][serializer][effort]") {
    OpenAIResponsesProtocol protocol;
    ChatRequest req;
    req.model = "gpt-6.2-sol";
    req.messages.push_back(Message{.role = "user", .content = "Solve this."});

    req.effort = "none";
    CHECK_THAT(protocol.serialize(req),
               !Catch::Matchers::ContainsSubstring(R"("effort")"));
    req.effort = "off";
    CHECK_THAT(protocol.serialize(req),
               !Catch::Matchers::ContainsSubstring(R"("effort")"));
    req.effort = "minimal";
    CHECK_THAT(protocol.serialize(req),
               Catch::Matchers::ContainsSubstring(R"("reasoning":{"effort":"low"})"));
    req.effort = "max";
    CHECK_THAT(protocol.serialize(req),
               Catch::Matchers::ContainsSubstring(R"("reasoning":{"effort":"max"})"));
    req.effort = "ultra";
    const std::string ultra = protocol.serialize(req);
    CHECK_THAT(ultra, Catch::Matchers::ContainsSubstring(R"("reasoning":{"effort":"max"})"));
    CHECK_THAT(ultra, !Catch::Matchers::ContainsSubstring("ultra"));

    req.model = "gpt-6.2-astra";
    req.effort = "none";
    CHECK_THAT(protocol.serialize(req),
               !Catch::Matchers::ContainsSubstring(R"("effort")"));
}

TEST_CASE("OpenAIResponsesProtocol - serializer emits input_image items",
          "[openai][responses][serializer][vision]") {
    OpenAIResponsesProtocol protocol;
    const auto image = make_temp_image_file();

    ChatRequest req;
    req.model = "gpt-5";
    req.messages.push_back(Message{
        .role = "user",
        .content = describe_image_attachment(image.string()),
        .content_parts = {
            ContentPart::make_text("Read the error in this screenshot."),
            ContentPart::make_image(image.string(), "image/png"),
        },
    });

    const std::string payload = protocol.serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("type":"input_text","text":"Read the error in this screenshot.")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("type":"input_image")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring("data:image/png;base64,"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("detail")"));

    // codex-rs DEFAULT_IMAGE_DETAIL is `high`; Responses Lite clears it
    // (client_common.rs normalize_image_detail).
    CodexResponsesProtocol codex;
    REQUIRE_THAT(codex.serialize(req), Catch::Matchers::ContainsSubstring(R"(","detail":"high"})"));
    req.catalog_wire_protocol = "responses_lite";
    REQUIRE_THAT(codex.serialize(req), Catch::Matchers::ContainsSubstring(R"("type":"input_image")")
                                           && !Catch::Matchers::ContainsSubstring(R"("detail")"));
}

TEST_CASE("OpenAIResponsesProtocol - serializer replays input and chains only what the caller chained",
          "[openai][responses][serializer][continuation]") {
    OpenAIResponsesProtocol protocol(false, "priority");

    ChatRequest req;
    req.model = "gpt-5";
    req.messages.push_back(Message{
        .role = "system",
        .content = "Keep OpenAI instructions."
    });
    req.messages.push_back(Message{
        .role = "user",
        .content = "Continue the previous turn."
    });
    req.previous_response_id = "resp_prev_1";
    req.prompt_cache_key = "filo-session-1";

    const std::string payload = protocol.serialize(req);

    // Filo's own responses are store:false and the input carries the
    // conversation; an API gateway client may continue one it stored itself.
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("store":false)"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("previous_response_id":"resp_prev_1")"));
    auto stream = protocol.clone();
    stream->prepare_request(req);
    CHECK(req.previous_response_id == "resp_prev_1");
    req.previous_response_id.clear();
    CHECK_THAT(protocol.serialize(req), !Catch::Matchers::ContainsSubstring("previous_response_id"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("instructions":"Keep OpenAI instructions.")"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(
        R"("role":"system")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("prompt_cache_key":"filo-session-1")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("service_tier":"priority")"));
}

TEST_CASE("OpenAIResponsesProtocol - continuity state is shared across clones",
          "[openai][responses][continuity]") {
    StatefulResponsesProtocol owner;

    auto stream1 = owner.clone();
    ChatRequest req1;
    req1.model = "gpt-5";
    req1.messages.push_back(Message{
        .role = "user",
        .content = "First turn."
    });

    stream1->prepare_request(req1);
    REQUIRE_FALSE(req1.prompt_cache_key.empty());
    REQUIRE(req1.previous_response_id.empty());
    stream_reply(*stream1, "resp_shared_1");

    auto stream2 = owner.clone();
    ChatRequest req2;
    req2.model = "gpt-5";
    req2.messages = req1.messages;
    req2.messages.push_back(Message{.role = "assistant", .content = "Reply."});
    req2.messages.push_back(Message{
        .role = "user",
        .content = "Second turn."
    });

    stream2->prepare_request(req2);
    REQUIRE(req2.prompt_cache_key == req1.prompt_cache_key);
    REQUIRE(req2.previous_response_id == "resp_shared_1");
}

TEST_CASE("A stored response is not continued under another provider's reply",
          "[openai][responses][continuity][provider-switching]") {
    // The user rewinds to the same question and another provider answers it:
    // the conversation prefix matches the stored response, the reply does not.
    StatefulResponsesProtocol owner;
    auto first = owner.clone();
    ChatRequest asked;
    asked.model = "qwen3.8-max";
    asked.messages = {Message{.role = "user", .content = "Question."}};
    first->prepare_request(asked);
    stream_reply(*first, "resp_qwen");

    const auto next_after = [&](std::string reply) {
        auto stream = owner.clone();
        ChatRequest next = asked;
        next.messages.push_back(Message{.role = "assistant", .content = std::move(reply)});
        next.messages.push_back(Message{.role = "user", .content = "Follow-up."});
        stream->prepare_request(next);
        return next.previous_response_id;
    };
    CHECK(next_after("Another provider's answer.").empty());
    CHECK(next_after("  Reply.\n") == "resp_qwen");
}

TEST_CASE("OpenAIResponsesProtocol - session id is used as prompt cache key",
          "[openai][responses][continuity]") {
    OpenAIResponsesProtocol owner;

    auto stream = owner.clone();
    ChatRequest req;
    req.model = "gpt-5";
    req.session_id = "session-cache-key";
    req.messages.push_back(Message{
        .role = "user",
        .content = "Use the session as cache scope."
    });

    stream->prepare_request(req);

    REQUIRE(req.prompt_cache_key == "session-cache-key");
}

TEST_CASE("OpenAIResponsesProtocol - continuity is isolated by session id",
          "[openai][responses][continuity]") {
    StatefulResponsesProtocol owner;

    auto session_a = owner.clone();
    ChatRequest req_a;
    req_a.model = "gpt-5";
    req_a.session_id = "session-a";
    req_a.messages.push_back(Message{.role = "user", .content = "First session."});
    session_a->prepare_request(req_a);
    stream_reply(*session_a, "resp_session_a");

    auto session_b = owner.clone();
    ChatRequest req_b;
    req_b.model = "gpt-5";
    req_b.session_id = "session-b";
    req_b.messages.push_back(Message{.role = "user", .content = "Second session."});
    session_b->prepare_request(req_b);

    REQUIRE(req_b.prompt_cache_key == "session-b");
    REQUIRE(req_b.previous_response_id.empty());

    auto session_a_next = owner.clone();
    ChatRequest req_a_next;
    req_a_next.model = "gpt-5";
    req_a_next.session_id = "session-a";
    req_a_next.messages = req_a.messages;
    req_a_next.messages.push_back(Message{.role = "assistant", .content = "Reply."});
    req_a_next.messages.push_back(Message{.role = "user", .content = "Back to first session."});
    session_a_next->prepare_request(req_a_next);

    REQUIRE(req_a_next.prompt_cache_key == "session-a");
    REQUIRE(req_a_next.previous_response_id == "resp_session_a");
}

TEST_CASE("CodexResponsesProtocol - builds Responses websocket request",
          "[openai][responses][codex][websocket]") {
    CodexResponsesProtocol protocol;

    ChatRequest req;
    req.model = "gpt-5";
    req.session_id = "thread-123";
    req.transport_turn_id = "turn-1";
    req.messages.push_back(Message{.role = "user", .content = "hello"});
    protocol.prepare_request(req);

    cpr::Header headers{{"Content-Type", "application/json"}, {"Accept", "text/event-stream"}};
    protocol.prepare_websocket_headers(headers, req, "https://chatgpt.com/backend-api/codex");

    const auto ws_url = protocol.build_websocket_url(
        "https://chatgpt.com/backend-api/codex", req.model);
    const auto payload = protocol.serialize_websocket_request(req);
    const auto initial_connection_key =
        protocol.websocket_connection_key(ws_url, headers, req);

    REQUIRE(ws_url == "wss://chatgpt.com/backend-api/codex/responses");
    REQUIRE(headers.count("Content-Type") == 0);
    REQUIRE(headers.count("Accept") == 0);
    REQUIRE(headers.at("OpenAI-Beta") == "responses_websockets=2026-02-06");
    REQUIRE(headers.at("x-client-request-id") == "thread-123");
    REQUIRE(headers.at("x-codex-window-id") == "thread-123:0");
    REQUIRE(headers.at("originator") == "codex_cli_rs");
    REQUIRE(headers.at("session_id") == "thread-123");
    REQUIRE(headers.at("session-id") == "thread-123");
    REQUIRE(headers.at("thread-id") == "thread-123");
    REQUIRE(headers.at("version") == "0.179.0");
    // codex-rs get_codex_user_agent: the originator and version, then the
    // platform the client runs on.
    const auto& agent = headers.at("User-Agent");
    REQUIRE_THAT(agent, Catch::Matchers::StartsWith("codex_cli_rs/0.179.0 ("));
    REQUIRE_THAT(agent, Catch::Matchers::ContainsSubstring(
                            core::utils::client_platform().architecture));
    REQUIRE_THAT(agent, Catch::Matchers::ContainsSubstring(
                            core::utils::client_platform().os));
    REQUIRE_THAT(payload, Catch::Matchers::StartsWith(R"({"type":"response.create",)"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("model":"gpt-5")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("client_metadata")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("x-codex-installation-id")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("session_id":"thread-123")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("thread_id":"thread-123")"));

    protocol.observe_response_headers(
        cpr::Header{{"x-codex-turn-state", "sticky-route"}}, req);
    cpr::Header reconnect_headers{{"Content-Type", "application/json"}, {"Accept", "text/event-stream"}};
    protocol.prepare_websocket_headers(
        reconnect_headers, req, "https://chatgpt.com/backend-api/codex");

    REQUIRE(reconnect_headers.at("x-codex-turn-state") == "sticky-route");
    REQUIRE(protocol.websocket_connection_key(ws_url, reconnect_headers, req)
            == protocol.websocket_connection_key(ws_url, reconnect_headers, req));
    REQUIRE(protocol.websocket_connection_key(ws_url, reconnect_headers, req)
            == initial_connection_key);
}

TEST_CASE("CodexResponsesProtocol - HTTP replay includes system context and encrypted reasoning",
          "[openai][responses][codex][continuity]") {
    CodexResponsesProtocol protocol;
    ChatRequest req;
    req.model = "gpt-5.6-sol";
    req.previous_response_id = "stale-http-response";
    req.messages = {
        {.role = "system", .content = "Preserve this policy."},
        {.role = "user", .content = "Continue safely."},
    };

    const std::string payload = protocol.serialize(req);
    CHECK_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("instructions")"));
    CHECK_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("role":"developer","content":[{"type":"input_text","text":"Preserve this policy."}])"));
    CHECK_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("role":"system")"));
    CHECK_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("include":["reasoning.encrypted_content"])"));
    CHECK_THAT(payload, Catch::Matchers::ContainsSubstring(R"("store":false)"));
    CHECK_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("reasoning":{"summary":"auto"})"));
    CHECK_THAT(payload, !Catch::Matchers::ContainsSubstring("previous_response_id"));
}

TEST_CASE("CodexResponsesProtocol - sends each prompt layer with the role Codex gives it",
          "[openai][responses][codex][prompt]") {
    using core::context::ContextLayer;
    using core::context::ContextLayerKind;
    using core::context::PromptStability;
    CodexResponsesProtocol protocol;
    ChatRequest req;
    req.model = "gpt-6.2-sol";
    req.prompt_plan.append(ContextLayer{.kind = ContextLayerKind::RuntimeInstructions,
        .stability = PromptStability::Stable, .name = "runtime", .content = "You are Codex."});
    req.prompt_plan.append(ContextLayer{.kind = ContextLayerKind::WorkspaceFacts,
        .stability = PromptStability::Workspace, .name = "workspace",
        .content = "\n\n<environment_context>cwd</environment_context>"});
    req.prompt_plan.append(ContextLayer{.kind = ContextLayerKind::ProjectSteering,
        .stability = PromptStability::Workspace, .name = "project_steering",
        .content = "\n\n# AGENTS.md instructions for /repo"});
    req.prompt_plan.append(ContextLayer{.kind = ContextLayerKind::SkillCatalog,
        .stability = PromptStability::Workspace, .name = "skill_catalog",
        .content = "\n\n<skills_instructions>"});
    req.prompt_plan.append(ContextLayer{.kind = ContextLayerKind::Memory,
        .stability = PromptStability::Session, .name = "memory", .content = "\n\n[Memory]"});
    req.prompt_plan.append(ContextLayer{.kind = ContextLayerKind::ConversationSummary,
        .stability = PromptStability::Session, .name = "conversation_summary",
        .content = "\n\nSummary of earlier conversation context:"});
    req.prompt_plan.append(ContextLayer{.kind = ContextLayerKind::ConversationState,
        .stability = PromptStability::Dynamic, .name = "conversation_state",
        .content = "\n\nCurrent task plan"});
    req.messages = {{.role = "user", .content = "Fix it."}};

    const std::string payload = without_item_ids(protocol.serialize(req));
    const auto text = [](std::string_view value) {
        return std::format(R"({{"type":"input_text","text":"{}"}})", value);
    };
    // codex-rs: developer instructions, then the user's AGENTS.md and
    // environment in one message; Filo keeps its stable-to-dynamic order.
    CHECK_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("input":[{"type":"message","role":"developer","content":[)" + text("You are Codex.")
        + R"(]},{"type":"message","role":"user","content":[)"
        + text("<environment_context>cwd</environment_context>") + ","
        + text("# AGENTS.md instructions for /repo")
        + R"(]},{"type":"message","role":"developer","content":[)"
        + text("<skills_instructions>") + "," + text("[Memory]")
        + R"(]},{"type":"message","role":"user","content":[)"
        + text("Summary of earlier conversation context:")
        + R"(]},{"type":"message","role":"developer","content":[)" + text("Current task plan")
        + R"(]},{"type":"message","role":"user","content":[)" + text("Fix it.") + "]}"));
    CHECK_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("instructions")"));
}

TEST_CASE("CodexResponsesProtocol - parses subscription quota headers",
          "[openai][responses][codex][rate-limit]") {
    CodexResponsesProtocol protocol;
    cpr::Header headers{
        {"X-Codex-Primary-Used-Percent", "42.5"},
        {"x-codex-primary-window-minutes", "300"},
        {"x-codex-primary-reset-at", "2000000100"},
        {"x-codex-secondary-used-percent", "7"},
        {"x-codex-secondary-window-minutes", "10080"},
        {"x-codex-other-primary-used-percent", "12"},
        {"x-codex-other-primary-window-minutes", "60"},
        {"x-codex-credits-has-credits", "true"},
        {"x-codex-credits-unlimited", "false"},
        {"x-codex-credits-balance", "25.50"},
        {"x-codex-active-limit", "codex_other"},
        {"x-codex-promo-message", "Extra capacity is available"},
        {"x-codex-rate-limit-reached-type", "rate_limit_reached"},
    };

    protocol.on_response(HttpResponse{200, "", headers});
    const auto info = protocol.last_rate_limit();
    REQUIRE(info.usage_windows.size() == 3);
    CHECK(info.usage_windows[0].label == "5h");
    CHECK(info.usage_windows[0].utilization == Catch::Approx(0.425f));
    CHECK(info.usage_windows[0].resets_at == 2'000'000'100);
    CHECK(info.usage_windows[1].label == "7d");
    CHECK(info.usage_windows[2].label == "codex_other 1h");
    REQUIRE(info.subscription.supplemental_credits.has_value());
    CHECK(info.subscription.supplemental_credits->available);
    CHECK_FALSE(info.subscription.supplemental_credits->unlimited);
    CHECK(info.subscription.supplemental_credits->balance == "25.50");
    CHECK(info.subscription.notice == "Extra capacity is available");
    CHECK(info.subscription.limit_reached_reason == "rate_limit_reached");

    cpr::Header clearing_headers{
        {"x-codex-promo-message", ""},
        {"x-codex-rate-limit-reached-type", ""},
    };
    protocol.on_response(HttpResponse{200, "", clearing_headers});
    const auto cleared = protocol.last_rate_limit();
    CHECK(cleared.subscription.notice.empty());
    CHECK(cleared.subscription.limit_reached_reason.empty());
    REQUIRE(cleared.usage_windows.size() == 3);
}

TEST_CASE("CodexResponsesProtocol - merges sparse websocket quota updates",
          "[openai][responses][codex][rate-limit][websocket]") {
    CodexResponsesProtocol protocol;
    const auto parsed = protocol.parse_event(
        "event: codex.rate_limits\n"
        "data: {\"type\":\"codex.rate_limits\",\"plan_type\":\"pro\","
        "\"rate_limits\":{\"primary\":{\"used_percent\":18.5,\"window_minutes\":300,\"reset_at\":2000000200}},"
        "\"credits\":{\"has_credits\":true,\"unlimited\":false,\"balance\":\"12.00\"}}"
    );
    CHECK_FALSE(parsed.done);
    auto info = protocol.last_rate_limit();
    REQUIRE(info.usage_windows.size() == 1);
    CHECK(info.usage_windows[0].label == "5h");
    CHECK(info.subscription.tier_label == "ChatGPT pro");
    REQUIRE(info.subscription.supplemental_credits.has_value());
    CHECK(info.subscription.supplemental_credits->balance == "12.00");

    (void)protocol.parse_event(
        "event: codex.rate_limits\n"
        "data: {\"type\":\"codex.rate_limits\",\"metered_limit_name\":\"codex_other\","
        "\"rate_limits\":{\"primary\":{\"used_percent\":8,\"window_minutes\":60}}}"
    );
    info = protocol.last_rate_limit();
    REQUIRE(info.usage_windows.size() == 2);
    CHECK(info.usage_windows[0].label == "5h");
    CHECK(info.usage_windows[1].label == "codex_other 1h");
    CHECK(info.subscription.tier_label == "ChatGPT pro");
    REQUIRE(info.subscription.supplemental_credits.has_value());
    CHECK(info.subscription.supplemental_credits->balance == "12.00");

    // The HTTP completion often has no Codex quota headers. It must not erase
    // the event-delivered subscription snapshot.
    protocol.on_response(HttpResponse{200, "", {}});
    info = protocol.last_rate_limit();
    REQUIRE(info.usage_windows.size() == 2);
    CHECK(info.subscription.tier_label == "ChatGPT pro");
    REQUIRE(info.subscription.supplemental_credits.has_value());
    CHECK(info.subscription.supplemental_credits->balance == "12.00");
}

namespace {
// The shape `GET /wham/usage` returned live for a business workspace metered
// by credits (2026-10-28): no rate-limit windows, only a monthly spend limit.
constexpr std::string_view kCreditWorkspaceUsage = R"({
  "plan_type": "business",
  "rate_limit": null,
  "code_review_rate_limit": null,
  "additional_rate_limits": null,
  "credits": {"has_credits": true, "unlimited": false, "overage_limit_reached": false,
              "balance": null},
  "spend_control": {"reached": false, "individual_limit": {
      "source": "workspace_spend_controls", "unit": "credit", "limit": "2000",
      "used": "479.59", "remaining": "1520.41", "used_percent": 24,
      "remaining_percent": 76, "reset_after_seconds": 305719, "reset_at": 1793491200}},
  "rate_limit_reached_type": null,
  "promo": null
})";
} // namespace

TEST_CASE("Codex usage decodes a credit-metered workspace's monthly limit",
          "[openai][codex][usage]") {
    const auto info = codex::parse_usage(kCreditWorkspaceUsage);
    REQUIRE(info.has_value());
    REQUIRE(info->usage_windows.size() == 1);
    CHECK(info->usage_windows[0].label == "30d");
    CHECK(info->usage_windows[0].utilization == Catch::Approx(0.24f));
    CHECK(info->usage_windows[0].resets_at == 1'793'491'200);
    CHECK_FALSE(info->is_rate_limited);
    CHECK(info->subscription.tier_label == "ChatGPT business");
    REQUIRE(info->subscription.supplemental_credits.has_value());
    CHECK(info->subscription.supplemental_credits->available);
    CHECK(info->subscription.supplemental_credits->balance.empty());
}

TEST_CASE("Codex usage decodes plan windows, feature limits and limit state",
          "[openai][codex][usage]") {
    const auto info = codex::parse_usage(R"({
      "plan_type": "pro",
      "rate_limit": {"allowed": false, "limit_reached": true,
        "primary_window": {"used_percent": 100, "limit_window_seconds": 18000,
                           "reset_after_seconds": 60, "reset_at": 2000000000},
        "secondary_window": {"used_percent": 40, "limit_window_seconds": 604800,
                             "reset_after_seconds": 600, "reset_at": 2000000600}},
      "additional_rate_limits": [{"limit_name": "GPT-5.3-Codex-Spark",
        "metered_feature": "codex_bengalfox",
        "rate_limit": {"allowed": true, "limit_reached": false,
          "primary_window": {"used_percent": 5, "limit_window_seconds": 18000,
                             "reset_after_seconds": 1, "reset_at": 2000000001}}}],
      "spend_control": {"reached": false, "individual_limit": null},
      "rate_limit_reached_type": {"type": "rate_limit_reached"}
    })");
    REQUIRE(info.has_value());
    REQUIRE(info->usage_windows.size() == 3);
    CHECK(info->usage_windows[0].label == "5h");
    CHECK(info->usage_windows[0].utilization == Catch::Approx(1.0f));
    CHECK(info->usage_windows[1].label == "7d");
    CHECK(info->usage_windows[1].resets_at == 2'000'000'600);
    CHECK(info->usage_windows[2].label == "codex_bengalfox 5h");
    CHECK(info->is_rate_limited);
    CHECK(info->subscription.limit_reached_reason == "rate_limit_reached");

    CHECK_FALSE(codex::parse_usage("not json").has_value());
}

TEST_CASE("Codex usage is read only next to a ChatGPT backend",
          "[openai][codex][usage]") {
    CHECK(codex::usage_url("https://chatgpt.com/backend-api/codex/")
          == "https://chatgpt.com/backend-api/wham/usage");
    CHECK(codex::usage_url("https://chat.openai.com/backend-api/codex")
          == "https://chat.openai.com/backend-api/wham/usage");
    CHECK_FALSE(codex::usage_url("https://api.openai.com/v1").has_value());
    CHECK_FALSE(codex::usage_url("https://proxy.example/backend-api/codex").has_value());
}

TEST_CASE("CodexResponsesProtocol adds the account usage to streamed quota",
          "[openai][responses][codex][rate-limit][usage]") {
    int reads = 0;
    std::string read_url;
    cpr::Header read_headers;
    auto usage = codex::make_usage_source([&](std::string_view url, const cpr::Header& headers) {
        ++reads;
        read_url = std::string(url);
        read_headers = headers;
        return std::optional<std::string>(kCreditWorkspaceUsage);
    });
    CodexResponsesProtocol protocol(true, {}, {}, usage);
    const cpr::Header request_headers{
        {"Authorization", "Bearer token"},
        {"chatgpt-account-id", "account"},
        {"Content-Type", "application/json"},
    };

    protocol.on_response(HttpResponse{200, "", {}});
    protocol.enrich_rate_limit("https://chatgpt.com/backend-api/codex", request_headers,
                               HttpResponse{200, "", {}});
    auto info = protocol.last_rate_limit();
    CHECK(reads == 1);
    CHECK(read_url == "https://chatgpt.com/backend-api/wham/usage");
    CHECK(read_headers.at("Authorization") == "Bearer token");
    CHECK(read_headers.at("chatgpt-account-id") == "account");
    CHECK_FALSE(read_headers.contains("Content-Type"));
    REQUIRE(info.usage_windows.size() == 1);
    CHECK(info.usage_windows[0].label == "30d");
    CHECK(info.subscription.tier_label == "ChatGPT business");

    // A streamed update cannot erase the reading; its own windows come first,
    // and a clone shares the state.
    auto clone = protocol.clone();
    (void)clone->parse_event(
        "event: codex.rate_limits\n"
        "data: {\"type\":\"codex.rate_limits\",\"plan_type\":\"business\",\"rate_limits\":"
        "{\"primary\":{\"used_percent\":10,\"window_minutes\":300}}}");
    info = protocol.last_rate_limit();
    REQUIRE(info.usage_windows.size() == 2);
    CHECK(info.usage_windows[0].label == "5h");
    CHECK(info.usage_windows[1].label == "30d");

    // Readings are cached per account.
    clone->enrich_rate_limit("https://chatgpt.com/backend-api/codex", request_headers,
                             HttpResponse{200, "", {}});
    CHECK(reads == 1);
    // A transport failure skips the read.
    protocol.enrich_rate_limit("https://chatgpt.com/backend-api/codex",
                               {{"Authorization", "Bearer other"}}, HttpResponse{0, "", {}});
    CHECK(reads == 1);
}

TEST_CASE("CodexResponsesProtocol reads the account usage before any request",
          "[openai][responses][codex][rate-limit][usage][refresh]") {
    int reads = 0;
    auto usage = codex::make_usage_source([&](std::string_view, const cpr::Header&) {
        ++reads;
        return std::optional<std::string>(kCreditWorkspaceUsage);
    });
    CodexResponsesProtocol protocol(true, {}, {}, usage);

    CHECK(protocol.refresh_rate_limit("https://chatgpt.com/backend-api/codex",
                                      {{"Authorization", "Bearer token"}}, "gpt-6.2")
          == QuotaReading::Read);
    CHECK(reads == 1);
    const auto info = protocol.last_rate_limit();
    REQUIRE(info.usage_windows.size() == 1);
    CHECK(info.usage_windows[0].label == "30d");

    // Without a bearer or away from the ChatGPT backend there is nothing to read.
    CHECK(protocol.refresh_rate_limit("https://chatgpt.com/backend-api/codex", {}, {})
          == QuotaReading::Unavailable);
    CHECK(protocol.refresh_rate_limit("https://api.openai.com/v1",
                                      {{"Authorization", "Bearer token"}}, {})
          == QuotaReading::Unavailable);
    CHECK(reads == 1);

    // A protocol without a usage endpoint offers no reading.
    OpenAIResponsesProtocol generic;
    CHECK(generic.refresh_rate_limit("https://api.openai.com/v1",
                                     {{"Authorization", "Bearer token"}}, {})
          == QuotaReading::Unavailable);
}

TEST_CASE("OpenAIResponsesProtocol ignores private Codex quota headers",
          "[openai][responses][rate-limit][boundary]") {
    OpenAIResponsesProtocol protocol;
    cpr::Header headers{
        {"x-codex-primary-used-percent", "50"},
        {"x-codex-promo-message", "private"},
    };

    protocol.on_response(HttpResponse{200, "", headers});
    const auto info = protocol.last_rate_limit();
    CHECK(info.usage_windows.empty());
    CHECK_FALSE(info.subscription.has_data());
}

TEST_CASE("CodexResponsesProtocol - compresses incremental websocket input",
          "[openai][responses][codex][websocket][continuity]") {
    CodexResponsesProtocol protocol;

    ChatRequest first;
    first.model = "gpt-5";
    first.session_id = "thread-123";
    first.transport_turn_id = "turn-1";
    first.messages.push_back(Message{.role = "user", .content = "run tests"});
    protocol.prepare_request(first);

    const auto first_payload = protocol.serialize_websocket_request(first);
    REQUIRE_THAT(first_payload, Catch::Matchers::ContainsSubstring(R"("run tests")"));
    REQUIRE_THAT(without_item_ids(first_payload), Catch::Matchers::ContainsSubstring(R"("input":[{"type":"message")"));

    auto tool_call = protocol.parse_event(
        "event: response.output_item.done\n"
        "data: {\"type\":\"response.output_item.done\",\"item\":{\"type\":\"function_call\",\"call_id\":\"call_123\",\"name\":\"exec_command\",\"arguments\":\"{\\\"cmd\\\":\\\"ctest\\\"}\"}}");
    REQUIRE_FALSE(tool_call.done);

    auto completed = protocol.parse_event(
        "event: response.completed\n"
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_ws_1\",\"usage\":{\"input_tokens\":1,\"output_tokens\":1}}}");
    REQUIRE(completed.done);

    ChatRequest second = first;
    Message assistant;
    assistant.role = "assistant";
    assistant.tool_calls.push_back(ToolCall{
        .index = 0,
        .id = "call_123",
        .type = "function",
        .function = ToolCall::Function{
            .name = "exec_command",
            .arguments = R"({"cmd":"ctest"})",
        },
    });
    second.messages.push_back(assistant);
    second.messages.push_back(Message{
        .role = "tool",
        .content = R"({"ok":true})",
        .name = "exec_command",
        .tool_call_id = "call_123",
    });
    protocol.prepare_request(second);

    const auto incremental_payload = protocol.serialize_websocket_request(second);
    REQUIRE_THAT(incremental_payload, Catch::Matchers::ContainsSubstring(R"("previous_response_id":"resp_ws_1")"));
    REQUIRE_THAT(incremental_payload, Catch::Matchers::ContainsSubstring(R"("type":"function_call_output","call_id":"call_123")"));
    REQUIRE_THAT(incremental_payload, !Catch::Matchers::ContainsSubstring(R"("run tests")"));
    REQUIRE_THAT(incremental_payload, !Catch::Matchers::ContainsSubstring(R"("type":"function_call","call_id":"call_123")"));
}

TEST_CASE("Codex continues a conversation across turns on one websocket",
          "[openai][responses][codex][websocket][continuity]") {
    // codex-rs core/src/client.rs keeps the websocket session (connection,
    // last request, last response) for the whole thread: a new turn sends
    // only its new items with previous_response_id.
    CodexResponsesProtocol protocol;
    const std::string url = "wss://chatgpt.com/backend-api/codex/responses";
    const cpr::Header headers{{"Authorization", "Bearer token"}};

    ChatRequest first;
    first.model = "gpt-6.1-sol";
    first.session_id = "thread-123";
    first.continuation_scope = "thread-123";
    first.transport_turn_id = "thread-123:0";
    first.messages.push_back(Message{.role = "user", .content = "first question"});
    protocol.prepare_request(first);
    const auto first_key = protocol.websocket_connection_key(url, headers, first);

    REQUIRE(protocol.initial_websocket_request_frame(first).suppress_output);
    REQUIRE(protocol.parse_event(
        R"({"type":"response.completed","response":{"id":"resp_prewarm"}})").done);
    const auto real = protocol.next_websocket_request_frame(
        first, WebSocketRequestFrame{.payload = "x", .suppress_output = true});
    REQUIRE_THAT(real.payload, Catch::Matchers::ContainsSubstring(R"("previous_response_id":"resp_prewarm")"));
    const auto answer = protocol.parse_event(
        R"({"type":"response.output_item.done","item":{"type":"message","role":"assistant","phase":"final_answer","content":[{"type":"output_text","text":"first answer"}]}})");
    REQUIRE(protocol.parse_event(
        R"({"type":"response.completed","response":{"id":"resp_turn_1"}})").done);

    Message assistant{.role = "assistant", .content = "first answer"};
    for (const auto& chunk : answer.chunks) {
        assistant.continuation_items.insert(assistant.continuation_items.end(),
            chunk.continuation_items.begin(), chunk.continuation_items.end());
    }
    REQUIRE_FALSE(assistant.continuation_items.empty());

    ChatRequest second = first;
    second.transport_turn_id = "thread-123:1";
    second.messages.push_back(assistant);
    second.messages.push_back(Message{.role = "user", .content = "second question"});
    protocol.prepare_request(second);

    // Same socket, no second prewarm, only the new user message.
    CHECK(protocol.websocket_connection_key(url, headers, second) == first_key);
    const auto next_turn = protocol.initial_websocket_request_frame(second);
    CHECK_FALSE(next_turn.suppress_output);
    CHECK_THAT(next_turn.payload, Catch::Matchers::ContainsSubstring(R"("previous_response_id":"resp_turn_1")"));
    CHECK_THAT(next_turn.payload, Catch::Matchers::ContainsSubstring("second question"));
    CHECK_THAT(next_turn.payload, !Catch::Matchers::ContainsSubstring("first question"));
    CHECK_THAT(next_turn.payload, !Catch::Matchers::ContainsSubstring("first answer"));

    // A request sent beside the conversation (keep-warm replay, compaction)
    // has no continuation scope: its own socket and no inherited baseline.
    ChatRequest beside = second;
    beside.continuation_scope.clear();
    CHECK(protocol.websocket_connection_key(url, headers, beside) != first_key);
    const auto beside_frame = protocol.serialize_websocket_request(beside);
    CHECK_THAT(beside_frame, Catch::Matchers::ContainsSubstring("first question"));
    CHECK_THAT(beside_frame, !Catch::Matchers::ContainsSubstring("previous_response_id"));
}

TEST_CASE("Codex continues a conversation after a tool call",
          "[openai][responses][codex][websocket][continuity]") {
    // codex-rs core/src/client.rs get_incremental_items: the turn that
    // carries a tool result continues the previous response, so only the
    // result is new. The endpoint's copy of the call and the conversation's
    // copy differ by the tool namespace, which the comparison ignores.
    CodexResponsesProtocol protocol;
    const std::string url = "wss://chatgpt.com/backend-api/codex/responses";
    const cpr::Header headers{{"Authorization", "Bearer token"}};

    ChatRequest first;
    first.model = "gpt-6.1-sol";
    first.session_id = "thread-tools";
    first.continuation_scope = "thread-tools";
    first.transport_turn_id = "thread-tools:0";
    first.catalog_wire_protocol = "responses_lite";
    first.messages.push_back(Message{.role = "user", .content = "run the lookup"});
    protocol.prepare_request(first);
    const auto first_key = protocol.websocket_connection_key(url, headers, first);

    // The socket is warmed up, then the turn runs for real.
    const auto prewarm = protocol.initial_websocket_request_frame(first);
    REQUIRE(prewarm.suppress_output);
    REQUIRE(protocol.parse_event(
        R"({"type":"response.completed","response":{"id":"resp_prewarm"}})").done);
    const auto real = protocol.next_websocket_request_frame(first, prewarm);
    REQUIRE_THAT(real.payload,
                 Catch::Matchers::ContainsSubstring(R"("previous_response_id":"resp_prewarm")"));

    // The endpoint answers with a tool call.
    (void)protocol.parse_event(
        R"({"type":"response.output_item.done","item":{"type":"function_call","call_id":"call_1","name":"lookup","arguments":"{}"}})");
    REQUIRE(protocol.parse_event(
        R"({"type":"response.completed","response":{"id":"resp_tool"}})").done);

    // The conversation carries the call and its result.
    ToolCall call;
    call.id = "call_1";
    call.function.name = "lookup";
    call.function.arguments = "{}";
    ChatRequest second = first;
    second.transport_turn_id = "thread-tools:1";
    second.messages.push_back(Message{.role = "assistant", .tool_calls = {call}});
    second.messages.push_back(
        Message{.role = "tool", .content = "result", .tool_call_id = "call_1"});
    protocol.prepare_request(second);

    // Same socket, and the turn continues the previous response: only the
    // tool result is new.
    CHECK(protocol.websocket_connection_key(url, headers, second) == first_key);
    const auto next_turn = protocol.initial_websocket_request_frame(second);
    CHECK_FALSE(next_turn.suppress_output);
    CHECK_THAT(next_turn.payload,
               Catch::Matchers::ContainsSubstring(R"("previous_response_id":"resp_tool")"));
    CHECK_THAT(next_turn.payload,
               Catch::Matchers::ContainsSubstring(R"("type":"function_call_output")"));
    CHECK_THAT(next_turn.payload,
               !Catch::Matchers::ContainsSubstring(R"("type":"function_call")"));
}

TEST_CASE("Codex compacts natively with a compaction_trigger and replays the checkpoint",
          "[openai][responses][codex][native-checkpoint]") {
    CodexResponsesProtocol protocol;
    CHECK(protocol.supports_native_compaction());
    CHECK_FALSE(OpenAIResponsesProtocol{}.supports_native_compaction());

    ChatRequest req;
    req.model = "gpt-6.1-sol";
    req.session_id = "thread-compact";
    req.transport_turn_id = "thread-compact:3";
    req.messages.push_back(Message{.role = "user", .content = "fix the bug"});
    req.messages.push_back(Message{.role = "assistant", .content = "fixed"});
    req.native_compaction = true;
    protocol.prepare_request(req);

    // codex-rs compact_remote_v2_attempt.rs: the conversation, then the trigger.
    const std::string http = protocol.serialize(req);
    CHECK_THAT(http, Catch::Matchers::ContainsSubstring(
        R"("type":"output_text","text":"fixed"}]},{"type":"compaction_trigger"}])"));
    // Over the socket it is one generating request: no prewarm, no delta.
    const auto frame = protocol.initial_websocket_request_frame(req);
    CHECK_FALSE(frame.suppress_output);
    CHECK_THAT(frame.payload, Catch::Matchers::ContainsSubstring(R"({"type":"compaction_trigger"}])"));
    CHECK_THAT(frame.payload, !Catch::Matchers::ContainsSubstring("generate"));

    // The answer: one encrypted item, alias accepted, prefixed id kept.
    const auto parsed = protocol.parse_event(
        R"({"type":"response.output_item.done","item":{"type":"compaction_summary","id":"cmp_123","status":"completed","encrypted_content":"ENC=="}})");
    REQUIRE(parsed.chunks.size() == 1);
    REQUIRE(parsed.chunks[0].continuation_items.size() == 1);
    const auto checkpoint = parsed.chunks[0].continuation_items[0];
    CHECK(checkpoint.provider == "openai");
    CHECK(checkpoint.kind == kCheckpointContinuationKind);
    CHECK(checkpoint.payload == R"({"type":"compaction","id":"cmp_123","encrypted_content":"ENC=="})");
    const auto bare = protocol.parse_event(
        R"({"type":"response.output_item.done","item":{"type":"compaction","id":"opaque","encrypted_content":"E"}})");
    REQUIRE(bare.chunks.size() == 1);
    CHECK(bare.chunks[0].continuation_items[0].payload
          == R"({"type":"compaction","encrypted_content":"E"})");

    // Replayed right after the user message that carries it.
    ChatRequest next;
    next.model = req.model;
    next.session_id = req.session_id;
    Message retained{.role = "user", .content = "fix the bug"};
    retained.continuation_items.push_back(checkpoint);
    next.messages.push_back(retained);
    next.messages.push_back(Message{.role = "user", .content = "and add a test"});
    const std::string replay = without_item_ids(protocol.serialize(next));
    CHECK_THAT(replay, Catch::Matchers::ContainsSubstring(
        R"("text":"fix the bug"}]},{"type":"compaction","id":"cmp_123","encrypted_content":"ENC=="},{"type":"message","role":"user")"));
    CHECK_THAT(replay, !Catch::Matchers::ContainsSubstring("compaction_trigger"));
}

TEST_CASE("CodexResponsesProtocol - prewarm websocket request sends generate false",
          "[openai][responses][codex][websocket][prewarm]") {
    CodexResponsesProtocol protocol;

    ChatRequest req;
    req.model = "gpt-5";
    req.session_id = "thread-123";
    req.transport_turn_id = "turn-1";
    req.messages.push_back(Message{.role = "user", .content = "run tests"});
    protocol.prepare_request(req);

    const auto prewarm_frame = protocol.initial_websocket_request_frame(req);
    const auto& prewarm_payload = prewarm_frame.payload;

    REQUIRE(prewarm_frame.suppress_output);
    REQUIRE_THAT(prewarm_payload, Catch::Matchers::StartsWith(R"({"type":"response.create",)"));
    REQUIRE_THAT(prewarm_payload, Catch::Matchers::ContainsSubstring(R"("generate":false)"));
    REQUIRE_THAT(prewarm_payload, Catch::Matchers::ContainsSubstring(R"("run tests")"));
}

TEST_CASE("CodexResponsesProtocol - real websocket request can reuse prewarm response id",
          "[openai][responses][codex][websocket][prewarm][continuity]") {
    CodexResponsesProtocol protocol;

    ChatRequest req;
    req.model = "gpt-5";
    req.session_id = "thread-123";
    req.transport_turn_id = "turn-1";
    req.messages.push_back(Message{.role = "user", .content = "run tests"});
    protocol.prepare_request(req);

    [[maybe_unused]] const auto prewarm_frame =
        protocol.initial_websocket_request_frame(req);

    auto completed = protocol.parse_event(
        "event: response.completed\n"
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_prewarm_1\",\"usage\":{\"input_tokens\":1,\"output_tokens\":0}}}");
    REQUIRE(completed.done);

    const auto real_payload = protocol.serialize_websocket_request(req);

    REQUIRE_THAT(real_payload, Catch::Matchers::ContainsSubstring(R"("previous_response_id":"resp_prewarm_1")"));
    REQUIRE_THAT(real_payload, Catch::Matchers::ContainsSubstring(R"("input":[])"));
    REQUIRE_THAT(real_payload, !Catch::Matchers::ContainsSubstring(R"("generate":false)"));
    REQUIRE_THAT(real_payload, !Catch::Matchers::ContainsSubstring(R"("run tests")"));
}

TEST_CASE("CodexResponsesProtocol - abandoned websocket request does not poison incremental state",
          "[openai][responses][codex][websocket][fallback]") {
    CodexResponsesProtocol protocol;

    ChatRequest first;
    first.model = "gpt-5";
    first.session_id = "thread-123";
    first.transport_turn_id = "turn-1";
    first.messages.push_back(Message{.role = "user", .content = "run tests"});
    protocol.prepare_request(first);

    [[maybe_unused]] const auto first_payload = protocol.serialize_websocket_request(first);
    protocol.abandon_websocket_request(first);

    auto tool_call = protocol.parse_event(
        "event: response.output_item.done\n"
        "data: {\"type\":\"response.output_item.done\",\"item\":{\"type\":\"function_call\",\"call_id\":\"call_123\",\"name\":\"exec_command\",\"arguments\":\"{\\\"cmd\\\":\\\"ctest\\\"}\"}}");
    REQUIRE_FALSE(tool_call.done);

    auto completed = protocol.parse_event(
        "event: response.completed\n"
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_ws_1\",\"usage\":{\"input_tokens\":1,\"output_tokens\":1}}}");
    REQUIRE(completed.done);

    ChatRequest second = first;
    Message assistant;
    assistant.role = "assistant";
    assistant.tool_calls.push_back(ToolCall{
        .index = 0,
        .id = "call_123",
        .type = "function",
        .function = ToolCall::Function{
            .name = "exec_command",
            .arguments = R"({"cmd":"ctest"})",
        },
    });
    second.messages.push_back(assistant);
    second.messages.push_back(Message{
        .role = "tool",
        .content = R"({"ok":true})",
        .name = "exec_command",
        .tool_call_id = "call_123",
    });
    protocol.prepare_request(second);

    const auto fallback_payload = protocol.serialize_websocket_request(second);
    REQUIRE_THAT(fallback_payload, Catch::Matchers::ContainsSubstring(R"("run tests")"));
    REQUIRE_THAT(fallback_payload, Catch::Matchers::ContainsSubstring(R"("type":"function_call","call_id":"call_123")"));
    REQUIRE_THAT(fallback_payload, Catch::Matchers::ContainsSubstring(R"("type":"function_call_output","call_id":"call_123")"));
    REQUIRE_THAT(fallback_payload, !Catch::Matchers::ContainsSubstring(R"("previous_response_id":"resp_ws_1")"));
}

TEST_CASE("CodexResponsesProtocol - failed websocket terminal event clears pending state",
          "[openai][responses][codex][websocket][fallback]") {
    CodexResponsesProtocol protocol;

    ChatRequest first;
    first.model = "gpt-5";
    first.session_id = "thread-123";
    first.transport_turn_id = "turn-1";
    first.messages.push_back(Message{.role = "user", .content = "run tests"});
    protocol.prepare_request(first);

    [[maybe_unused]] const auto first_payload = protocol.serialize_websocket_request(first);

    const auto failed = protocol.parse_event(
        "event: response.failed\n"
        "data: {\"type\":\"response.failed\",\"response\":{\"error\":{\"message\":\"server failed\"}}}");
    REQUIRE(failed.done);

    auto tool_call = protocol.parse_event(
        "event: response.output_item.done\n"
        "data: {\"type\":\"response.output_item.done\",\"item\":{\"type\":\"function_call\",\"call_id\":\"call_123\",\"name\":\"exec_command\",\"arguments\":\"{\\\"cmd\\\":\\\"ctest\\\"}\"}}");
    REQUIRE_FALSE(tool_call.done);

    auto completed = protocol.parse_event(
        "event: response.completed\n"
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_ws_1\",\"usage\":{\"input_tokens\":1,\"output_tokens\":1}}}");
    REQUIRE(completed.done);

    ChatRequest second = first;
    Message assistant;
    assistant.role = "assistant";
    assistant.tool_calls.push_back(ToolCall{
        .index = 0,
        .id = "call_123",
        .type = "function",
        .function = ToolCall::Function{
            .name = "exec_command",
            .arguments = R"({"cmd":"ctest"})",
        },
    });
    second.messages.push_back(assistant);
    second.messages.push_back(Message{
        .role = "tool",
        .content = R"({"ok":true})",
        .name = "exec_command",
        .tool_call_id = "call_123",
    });
    protocol.prepare_request(second);

    const auto fallback_payload = protocol.serialize_websocket_request(second);
    REQUIRE_THAT(fallback_payload, Catch::Matchers::ContainsSubstring(R"("run tests")"));
    REQUIRE_THAT(fallback_payload, Catch::Matchers::ContainsSubstring(R"("type":"function_call","call_id":"call_123")"));
    REQUIRE_THAT(fallback_payload, Catch::Matchers::ContainsSubstring(R"("type":"function_call_output","call_id":"call_123")"));
    REQUIRE_THAT(fallback_payload, !Catch::Matchers::ContainsSubstring(R"("previous_response_id":"resp_ws_1")"));
}

TEST_CASE("OpenAIResponsesProtocol - failed HTTP response does not advance continuation id",
          "[openai][responses][continuity]") {
    OpenAIResponsesProtocol owner;

    auto stream1 = owner.clone();
    ChatRequest req1;
    req1.model = "gpt-5";
    req1.messages.push_back(Message{
        .role = "user",
        .content = "First turn."
    });
    stream1->prepare_request(req1);

    const auto completed = stream1->parse_event(
        "event: response.completed\n"
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_should_not_persist\",\"usage\":{\"input_tokens\":1,\"output_tokens\":1}}}");
    REQUIRE(completed.done);

    cpr::Header headers;
    stream1->on_response(HttpResponse{500, "internal", headers});

    auto stream2 = owner.clone();
    ChatRequest req2;
    req2.model = "gpt-5";
    req2.messages.push_back(Message{
        .role = "user",
        .content = "Second turn."
    });
    stream2->prepare_request(req2);

    REQUIRE(req2.prompt_cache_key == req1.prompt_cache_key);
    REQUIRE(req2.previous_response_id.empty());
}

TEST_CASE("OpenAIResponsesProtocol - reset_state clears shared continuity",
          "[openai][responses][continuity]") {
    OpenAIResponsesProtocol owner;

    auto stream1 = owner.clone();
    ChatRequest req1;
    req1.model = "gpt-5";
    req1.messages.push_back(Message{
        .role = "user",
        .content = "First turn."
    });

    stream1->prepare_request(req1);
    REQUIRE_FALSE(req1.prompt_cache_key.empty());
    REQUIRE(req1.previous_response_id.empty());

    const auto completed = stream1->parse_event(
        "event: response.completed\n"
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_reset_1\",\"usage\":{\"input_tokens\":1,\"output_tokens\":1}}}");
    REQUIRE(completed.done);

    cpr::Header headers;
    stream1->on_response(HttpResponse{200, "", headers});

    owner.reset_state();

    auto stream2 = owner.clone();
    ChatRequest req2;
    req2.model = "gpt-5";
    req2.messages.push_back(Message{
        .role = "user",
        .content = "Second turn."
    });

    stream2->prepare_request(req2);
    REQUIRE_FALSE(req2.prompt_cache_key.empty());
    REQUIRE(req2.prompt_cache_key != req1.prompt_cache_key);
    REQUIRE(req2.previous_response_id.empty());
}

TEST_CASE("OpenAIResponsesProtocol - serializer maps assistant tool calls and tool outputs",
          "[openai][responses][serializer][tools]") {
    OpenAIResponsesProtocol protocol;

    ChatRequest req;
    req.model = "gpt-5";
    req.messages.push_back(Message{
        .role = "user",
        .content = "run test"
    });

    Message asst;
    asst.role = "assistant";
    asst.content = "";
    asst.tool_calls.push_back(ToolCall{
        .index = 0,
        .id = "call_123",
        .type = "function",
        .function = ToolCall::Function{
            .name = "exec_command",
            .arguments = R"({"cmd":"ctest"})"
        },
    });
    req.messages.push_back(asst);

    req.messages.push_back(Message{
        .role = "tool",
        .content = R"({"ok":true})",
        .name = "exec_command",
        .tool_call_id = "call_123",
    });

    const std::string payload = protocol.serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("type":"function_call","call_id":"call_123")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("name":"exec_command")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("type":"function_call_output","call_id":"call_123")"));
}

TEST_CASE("OpenAIResponsesProtocol - parse output_text.delta event",
          "[openai][responses][sse]") {
    OpenAIResponsesProtocol protocol;

    auto result = protocol.parse_event(
        "event: response.output_text.delta\n"
        "data: {\"type\":\"response.output_text.delta\",\"delta\":\"Hello\"}");

    REQUIRE_FALSE(result.done);
    REQUIRE(result.chunks.size() == 1);
    REQUIRE(result.chunks[0].content == "Hello");
    REQUIRE_FALSE(result.chunks[0].is_final);
}

TEST_CASE("OpenAIResponsesProtocol - accepts no-space SSE separators",
          "[openai][responses][sse]") {
    OpenAIResponsesProtocol protocol;

    auto result = protocol.parse_event(
        "event:response.output_text.delta\n"
        "data:{\"type\":\"response.output_text.delta\",\"delta\":\"NoSpace\"}");

    REQUIRE_FALSE(result.done);
    REQUIRE(result.chunks.size() == 1);
    REQUIRE(result.chunks[0].content == "NoSpace");
}

TEST_CASE("OpenAIResponsesProtocol - joins multiline data payloads",
          "[openai][responses][sse]") {
    OpenAIResponsesProtocol protocol;

    auto result = protocol.parse_event(
        "event: response.output_text.delta\n"
        "data: {\"type\":\"response.output_text.delta\",\n"
        "data: \"delta\":\"Multi\"}");

    REQUIRE_FALSE(result.done);
    REQUIRE(result.chunks.size() == 1);
    REQUIRE(result.chunks[0].content == "Multi");
}

TEST_CASE("OpenAIResponsesProtocol - ignores provisional function call and parses completed item",
          "[openai][responses][sse][tools]") {
    OpenAIResponsesProtocol protocol;

    const auto added = protocol.parse_event(
        "event: response.output_item.added\n"
        "data: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"call_id\":\"call_abc\",\"name\":\"read\",\"arguments\":\"{}\",\"status\":\"in_progress\"}}");
    REQUIRE_FALSE(added.done);
    REQUIRE(added.chunks.empty());

    auto result = protocol.parse_event(
        "event: response.output_item.done\n"
        "data: {\"type\":\"response.output_item.done\",\"item\":{\"type\":\"function_call\",\"call_id\":\"call_abc\",\"name\":\"read\",\"arguments\":\"{\\\"path\\\":\\\"README.md\\\"}\"}}");

    REQUIRE_FALSE(result.done);
    REQUIRE(result.chunks.size() == 1);
    REQUIRE(result.chunks[0].tools.size() == 1);
    REQUIRE(result.chunks[0].tools[0].id == "call_abc");
    REQUIRE(result.chunks[0].tools[0].function.name == "read");
    REQUIRE(result.chunks[0].tools[0].function.arguments
            == R"({"path":"README.md"})");
}

TEST_CASE("OpenAIResponsesProtocol preserves and replays encrypted reasoning items",
          "[openai][responses][continuation]") {
    OpenAIResponsesProtocol protocol(true);
    auto parsed = protocol.parse_event(
        "event: response.output_item.done\n"
        "data: {\"type\":\"response.output_item.done\",\"item\":{\"id\":\"rs_1\",\"type\":\"reasoning\",\"encrypted_content\":\"opaque-token\",\"summary\":[]}}");

    REQUIRE(parsed.chunks.size() == 1);
    REQUIRE(parsed.chunks[0].continuation_items.size() == 1);
    const auto& item = parsed.chunks[0].continuation_items[0];
    CHECK(item.provider == "openai");
    CHECK(item.kind == "reasoning");
    CHECK_THAT(item.payload, Catch::Matchers::ContainsSubstring("opaque-token"));

    ChatRequest request;
    request.model = "gpt-5.6";
    request.messages = {
        {.role = "assistant", .continuation_items = {item}},
        {.role = "user", .content = "Continue"},
    };
    const std::string payload = protocol.serialize(request);
    CHECK_THAT(payload, Catch::Matchers::ContainsSubstring(R"("encrypted_content":"opaque-token")"));
    CHECK_THAT(payload, Catch::Matchers::ContainsSubstring(R"("include":["reasoning.encrypted_content"])"));
}

TEST_CASE("OpenAIResponsesProtocol - parse assistant message from output_item.done without deltas",
          "[openai][responses][sse]") {
    OpenAIResponsesProtocol protocol;

    auto result = protocol.parse_event(
        "event: response.output_item.done\n"
        "data: {\"type\":\"response.output_item.done\",\"item\":{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"Hello from done\"}]}}");

    REQUIRE_FALSE(result.done);
    REQUIRE(result.chunks.size() == 1);
    REQUIRE(result.chunks[0].content == "Hello from done");
}

TEST_CASE("OpenAIResponsesProtocol - parse completed usage and done",
          "[openai][responses][sse][usage]") {
    OpenAIResponsesProtocol protocol;

    auto created = protocol.parse_event(
        "event: response.created\n"
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\"}}");
    REQUIRE(created.chunks.empty());

    auto result = protocol.parse_event(
        "event: response.completed\n"
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"usage\":{\"input_tokens\":12,\"output_tokens\":5}}}");

    REQUIRE(result.done);
    REQUIRE(result.prompt_tokens == 12);
    REQUIRE(result.completion_tokens == 5);
    REQUIRE(protocol.last_response_id() == "resp_1");
}

TEST_CASE("OpenAIResponsesProtocol - completed falls back to created response id",
          "[openai][responses][sse][usage]") {
    OpenAIResponsesProtocol protocol;

    const auto created = protocol.parse_event(
        "event: response.created\n"
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_created\"}}");
    REQUIRE_FALSE(created.done);

    auto result = protocol.parse_event(
        "event: response.completed\n"
        "data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":1,\"output_tokens\":1}}}");

    REQUIRE(result.done);
    REQUIRE(protocol.last_response_id() == "resp_created");
}

TEST_CASE("OpenAIResponsesProtocol - parse output_text.done event",
          "[openai][responses][sse]") {
    OpenAIResponsesProtocol protocol;

    auto result = protocol.parse_event(
        "event: response.output_text.done\n"
        "data: {\"type\":\"response.output_text.done\",\"text\":\" world\"}");

    REQUIRE_FALSE(result.done);
    REQUIRE(result.chunks.size() == 1);
    REQUIRE(result.chunks[0].content == " world");
}

TEST_CASE("OpenAIResponsesProtocol - ignores full text snapshot after deltas",
          "[openai][responses][sse]") {
    OpenAIResponsesProtocol protocol;

    const auto delta = protocol.parse_event(
        "event: response.output_text.delta\n"
        "data: {\"type\":\"response.output_text.delta\",\"delta\":\"QWEN TOOL OK\"}");
    REQUIRE(delta.chunks.size() == 1);

    const auto done = protocol.parse_event(
        "event: response.output_text.done\n"
        "data: {\"type\":\"response.output_text.done\",\"text\":\"QWEN TOOL OK\"}");
    REQUIRE(done.chunks.empty());
}

TEST_CASE("OpenAIResponsesProtocol - parse failed event as terminal error chunk",
          "[openai][responses][sse][errors]") {
    OpenAIResponsesProtocol protocol;

    auto result = protocol.parse_event(
        "event: response.failed\n"
        "data: {\"type\":\"response.failed\",\"response\":{\"error\":{\"message\":\"Rate limit hit\"}}}");

    REQUIRE(result.done);
    REQUIRE(result.chunks.size() == 1);
    REQUIRE(result.chunks[0].is_error);
    REQUIRE(result.chunks[0].is_final);
    REQUIRE_THAT(result.chunks[0].content, Catch::Matchers::ContainsSubstring("Rate limit hit"));
}

TEST_CASE("OpenAIResponsesProtocol - parse incomplete event as terminal error chunk",
          "[openai][responses][sse][errors]") {
    OpenAIResponsesProtocol protocol;

    auto result = protocol.parse_event(
        "event: response.incomplete\n"
        "data: {\"type\":\"response.incomplete\",\"response\":{\"incomplete_details\":{\"reason\":\"max_output_tokens\"}}}");

    REQUIRE(result.done);
    REQUIRE(result.chunks.size() == 1);
    REQUIRE(result.chunks[0].is_error);
    REQUIRE(result.chunks[0].is_final);
    REQUIRE_THAT(result.chunks[0].content, Catch::Matchers::ContainsSubstring("max_output_tokens"));
}

TEST_CASE("OpenAIResponsesProtocol - an interrupted response continues the turn",
          "[openai][responses][regression][continuation]") {
    OpenAIResponsesProtocol protocol;

    const auto interrupted = protocol.parse_event(
        "event: response.incomplete\n"
        "data: {\"type\":\"response.incomplete\",\"response\":{\"id\":\"resp_cut\","
        "\"incomplete_details\":{\"reason\":\"interrupted\"},"
        "\"usage\":{\"input_tokens\":3,\"output_tokens\":2}}}");
    CHECK(interrupted.done);
    CHECK(interrupted.open_turn == OpenTurn::Interrupted);
    // Resumed with no new input.
    CHECK(interrupted.open_turn_guidance.empty());
    // A caller that cannot continue the turn gets this error instead.
    CHECK_THAT(interrupted.open_turn_error, Catch::Matchers::ContainsSubstring("interrupted"));
    CHECK_FALSE(interrupted.stream_error);
    CHECK_FALSE(interrupted.retryable_stream_error);
    for (const auto& chunk : interrupted.chunks) {
        CHECK_FALSE(chunk.is_error);
    }
    CHECK(interrupted.completion_tokens == 2);
    // The interrupted response is not a chain point for the next request.
    CHECK(protocol.last_response_id().empty());
}

TEST_CASE("OpenAIResponsesProtocol - a filtered response continues the turn",
          "[openai][responses][regression][continuation]") {
    CodexResponsesProtocol protocol;

    const auto filtered = protocol.parse_event(
        R"({"type":"response.incomplete","response":{"id":"resp_blocked",)"
        R"("incomplete_details":{"reason":"content_filter"}}})");
    CHECK(filtered.done);
    CHECK(filtered.open_turn == OpenTurn::ContentFiltered);
    CHECK_THAT(filtered.open_turn_error, Catch::Matchers::ContainsSubstring("content_filter"));
    // The model hears why before the turn goes on (codex-rs CONTENT_FILTER_GUIDANCE).
    CHECK_THAT(filtered.open_turn_guidance,
               Catch::Matchers::StartsWith("Your previous response was blocked by a content filter."));
    CHECK_FALSE(filtered.stream_error);
    for (const auto& chunk : filtered.chunks) {
        CHECK_FALSE(chunk.is_error);
    }
}

TEST_CASE("OpenAIResponsesProtocol - content-filter guidance is a developer fragment",
          "[openai][responses][continuation][content-filter]") {
    CodexResponsesProtocol protocol;
    const auto filtered = protocol.parse_event(
        R"({"type":"response.incomplete","response":{"id":"resp_blocked",)"
        R"("incomplete_details":{"reason":"content_filter"}}})");
    // codex-rs ContentFilterGuidance: role developer, the text between
    // markers on their own lines.
    REQUIRE(filtered.open_turn_guidance_item.has_value());
    const auto& native = *filtered.open_turn_guidance_item;
    CHECK(native.provider == "openai");
    CHECK(native.kind == kNativeMessageContinuationKind);
    CHECK(native.payload
          == R"({"type":"message","role":"developer","content":[{"type":"input_text","text":")"
             R"(<content_filter_guidance>\n)" + filtered.open_turn_guidance
             + R"(\n</content_filter_guidance>"}]})");

    // An interrupted turn resumes without one.
    const auto interrupted = protocol.parse_event(
        R"({"type":"response.incomplete","response":{"id":"resp_cut",)"
        R"("incomplete_details":{"reason":"interrupted"}}})");
    CHECK_FALSE(interrupted.open_turn_guidance_item.has_value());

    // The guidance message is replayed as that item, not as a user turn.
    ChatRequest req;
    req.model = "gpt-6.2-sol";
    Message guidance{.role = "user", .content = filtered.open_turn_guidance, .synthetic = true};
    guidance.continuation_items = {native};
    req.messages = {Message{.role = "user", .content = "Write the story."},
                    Message{.role = "assistant", .content = "Once"},
                    guidance};
    const auto body = protocol.serialize(req);
    CHECK_THAT(body, Catch::Matchers::ContainsSubstring(R"("role":"developer","content":[{"type":"input_text","text":"<content_filter_guidance>)"));
    CHECK_FALSE(body.contains(R"("role":"user","content":[{"type":"input_text","text":"Your previous response)"));

    // Another wire reads the portable message.
    OpenAIResponsesProtocol plain;
    guidance.continuation_items.clear();
    req.messages.back() = guidance;
    const auto plain_body = plain.serialize(req);
    CHECK_FALSE(plain_body.contains("<content_filter_guidance>"));
    CHECK_THAT(plain_body, Catch::Matchers::ContainsSubstring(R"("role":"user","content":[{"type":"input_text","text":"Your previous response)"));
}

TEST_CASE("OpenAIResponsesProtocol - the catalog's content-filter guidance replaces the bundled text",
          "[openai][responses][continuation][content-filter]") {
    CodexResponsesProtocol protocol;
    ChatRequest req;
    req.model = "gpt-6.2-sol";
    req.catalog_content_filter_guidance = "Say it cannot be done and suggest something else.";
    req.messages = {Message{.role = "user", .content = "hi"}};
    (void)protocol.serialize(req);
    const auto filtered = protocol.parse_event(
        R"({"type":"response.incomplete","response":{"id":"resp_blocked",)"
        R"("incomplete_details":{"reason":"content_filter"}}})");
    CHECK(filtered.open_turn_guidance == "Say it cannot be done and suggest something else.");
    REQUIRE(filtered.open_turn_guidance_item.has_value());
    CHECK_THAT(filtered.open_turn_guidance_item->payload,
               Catch::Matchers::ContainsSubstring("Say it cannot be done"));

    // codex-rs ResolvedModelMessages::content_filter_guidance: blank or over
    // 512 bytes keeps the bundled text.
    CodexModelCatalogProvider catalog;
    const auto parsed = catalog.parse_models_response(std::format(
        R"({{"models":[)"
        R"({{"slug":"a","model_messages":{{"content_filter_guidance":"Custom."}}}},)"
        R"({{"slug":"b","model_messages":{{"content_filter_guidance":"   "}}}},)"
        R"({{"slug":"c","model_messages":{{"content_filter_guidance":"{}"}}}}]}})",
        std::string(513, 'x')));
    REQUIRE(parsed.models.size() == 3);
    CHECK(parsed.models[0].content_filter_guidance == "Custom.");
    CHECK(parsed.models[1].content_filter_guidance.empty());
    CHECK(parsed.models[2].content_filter_guidance.empty());
}

TEST_CASE("OpenAIResponsesProtocol - end_turn false keeps the turn open",
          "[openai][responses][regression][continuation]") {
    CodexResponsesProtocol protocol;

    const auto open = protocol.parse_event(
        R"({"type":"response.completed","response":{"id":"resp_open","end_turn":false}})");
    CHECK(open.done);
    CHECK(open.open_turn == OpenTurn::Unfinished);
    // What arrived is a finished answer: no error for any caller.
    CHECK(open.open_turn_error.empty());
    CHECK_FALSE(open.stream_error);

    const auto closed = protocol.parse_event(
        R"({"type":"response.completed","response":{"id":"resp_closed","end_turn":true}})");
    CHECK(closed.done);
    CHECK(closed.open_turn == OpenTurn::None);

    const auto unset = protocol.parse_event(
        R"({"type":"response.completed","response":{"id":"resp_unset"}})");
    CHECK(unset.done);
    CHECK(unset.open_turn == OpenTurn::None);
}

TEST_CASE("OpenAIResponsesProtocol - other incomplete reasons stay errors and keep their usage",
          "[openai][responses][regression][continuation]") {
    OpenAIResponsesProtocol protocol;

    const auto result = protocol.parse_event(
        "event: response.incomplete\n"
        "data: {\"type\":\"response.incomplete\",\"response\":{\"id\":\"resp_max\","
        "\"incomplete_details\":{\"reason\":\"max_output_tokens\"},"
        "\"usage\":{\"input_tokens\":7,\"output_tokens\":5}}}");
    CHECK(result.done);
    CHECK(result.open_turn == OpenTurn::None);
    REQUIRE(result.chunks.size() == 1);
    CHECK(result.chunks[0].is_error);
    // The response was billed even though the turn ends.
    CHECK(result.prompt_tokens == 7);
    CHECK(result.completion_tokens == 5);
}

TEST_CASE("OpenAI backends ignore an error notification they do not recognize",
          "[openai][responses][regression][error-event]") {
    constexpr std::string_view kNotice =
        R"({"type":"error","code":"some_future_notice","message":"heads up"})";

    // Both of OpenAI's own backends read error events as codex-rs does.
    CodexResponsesProtocol codex;
    OfficialOpenAIResponsesProtocol official;
    for (ApiProtocolBase* protocol : {static_cast<ApiProtocolBase*>(&codex),
                                      static_cast<ApiProtocolBase*>(&official)}) {
        const auto notice = protocol->parse_event(kNotice);
        CHECK_FALSE(notice.stream_error);
        CHECK_FALSE(notice.done);
        CHECK(notice.chunks.empty());

        // A class a retry cannot fix still fails the stream, terminally.
        const auto quota = protocol->parse_event(
            R"({"type":"error","code":"insufficient_quota","message":"no quota"})");
        CHECK(quota.stream_error);
        CHECK_FALSE(quota.retryable_stream_error);

        // An overloaded server fails it, transiently.
        const auto overloaded = protocol->parse_event(
            R"({"type":"error","code":"server_is_overloaded","message":"busy"})");
        CHECK(overloaded.stream_error);
        CHECK(overloaded.retryable_stream_error);

        // So does a wrapped HTTP failure, whatever its class.
        const auto wrapped = protocol->parse_event(
            R"({"type":"error","status":503,"error":{"code":"some_future_notice","message":"down"}})");
        CHECK(wrapped.stream_error);
    }

    // Any other Responses endpoint sends an error event only to fail.
    OpenAIResponsesProtocol generic;
    const auto generic_notice = generic.parse_event(kNotice);
    CHECK(generic_notice.stream_error);
    CHECK(generic_notice.done);
}

TEST_CASE("The OpenAI API retries a failure class it does not know",
          "[openai][responses][regression][retry]") {
    OfficialOpenAIResponsesProtocol official;
    OpenAIResponsesProtocol generic;

    constexpr std::string_view kUnknown =
        R"({"type":"response.failed","response":{"error":{"code":"some_new_class","message":"oops"}}})";
    CHECK(official.parse_event(kUnknown).retryable_stream_error);
    // Other endpoints keep to the classes they are known to send.
    CHECK_FALSE(generic.parse_event(kUnknown).retryable_stream_error);

    // A rate limit states when to come back in its message.
    const auto slow = official.parse_event(
        R"({"type":"response.failed","response":{"error":{"code":"slow_down",)"
        R"("message":"Please try again in 7s."}}})");
    CHECK(slow.retryable_stream_error);
    CHECK(slow.rate_limit.retry_after == 7);

    // A class a retry cannot fix stays terminal.
    CHECK_FALSE(official.parse_event(
        R"({"type":"response.failed","response":{"error":{"code":"context_length_exceeded","message":"too long"}}})")
                    .retryable_stream_error);
}

TEST_CASE("Responses require completion and classify transient stream failures",
          "[openai][responses][regression][retry]") {
    CodexResponsesProtocol protocol;
    CHECK(protocol.requires_terminal_event());
    const auto started = protocol.parse_event(
        R"({"type":"response.created","response":{"id":"resp_start"}})");
    CHECK(started.stream_started);
    for (const auto code : {"server_error", "rate_limit_exceeded", "previous_response_not_found",
                             "websocket_connection_limit_reached", "policy_capacity_unavailable"}) {
        const auto result = protocol.parse_event(std::string{
            R"({"type":"response.failed","headers":{"Retry-After":"1.2"},"response":{"error":{"code":")"}
            + code + R"(","message":"try again"}}})");
        CHECK(result.stream_error);
        CHECK(result.retryable_stream_error);
        CHECK(result.rate_limit.retry_after == 2);
    }
    for (const auto code : {"insufficient_quota", "context_length_exceeded", "invalid_request_error",
                             "cyber_policy", "content_filter"}) {
        const auto result = protocol.parse_event(std::string{
            R"({"type":"response.failed","response":{"error":{"code":")"}
            + code + R"(","message":"do not retry"}}})");
        CHECK(result.stream_error);
        CHECK_FALSE(result.retryable_stream_error);
    }
    protocol.observe_response_headers({{"x-should-retry", "false"}}, {});
    CHECK_FALSE(protocol.parse_event(
        R"({"type":"error","error":{"code":"server_error","message":"veto"}})").retryable_stream_error);
    protocol.reset_state();
    CHECK(protocol.parse_event(
        R"({"type":"error","error":{"code":"server_error","message":"recover"}})").retryable_stream_error);

    // The HTTP stream reports errors flat: the event's own "code" is the error
    // class and its "type" is the event name. This shape used to index an
    // unbound simdjson element and crash.
    const auto flat = protocol.parse_event(
        R"({"type":"error","code":"server_error","message":"flat retry","param":null,"sequence_number":3})");
    CHECK(flat.stream_error);
    CHECK(flat.stream_error_type == "server_error");
    CHECK(flat.stream_error_message == "flat retry");
    CHECK(flat.retryable_stream_error);
    const auto flat_permanent = protocol.parse_event(
        R"({"type":"error","code":"invalid_prompt","message":"flat stop","param":null})");
    CHECK(flat_permanent.stream_error_type == "invalid_prompt");
    CHECK_FALSE(flat_permanent.retryable_stream_error);
    // A failure without a class is transient: codex-rs parse_failed_response
    // reports it as a stream error, and Stream retries with backoff.
    for (const auto* event : {R"({"type":"error","message":"no code"})",
                              R"({"type":"response.failed","response":{"status":"failed"}})",
                              R"({"type":"response.failed","response":{"error":null}})"}) {
        const auto bare = protocol.parse_event(event);
        CHECK(bare.stream_error);
        CHECK(bare.stream_error_type.empty());
        CHECK(bare.retryable_stream_error);
        CHECK(bare.done);
    }
}

TEST_CASE("Codex replay preserves phases and interleaved encrypted reasoning",
          "[openai][responses][regression][continuation][phase]") {
    CodexResponsesProtocol protocol;
    ChatRequest request;
    request.model = "gpt-5.6-sol";
    request.session_id = "phase-replay";
    request.transport_turn_id = "phase-turn";
    request.messages = {{.role = "user", .content = "inspect the project"}};
    protocol.prepare_request(request);
    (void)protocol.serialize_websocket_request(request);
    Message assistant{.role = "assistant"};
    const auto consume = [&](std::string_view event) {
        auto parsed = protocol.parse_event(event);
        for (const auto& chunk : parsed.chunks) {
            assistant.content += chunk.content;
            assistant.tool_calls.insert(assistant.tool_calls.end(), chunk.tools.begin(), chunk.tools.end());
            assistant.continuation_items.insert(assistant.continuation_items.end(),
                chunk.continuation_items.begin(), chunk.continuation_items.end());
        }
    };
    consume(R"({"type":"response.output_item.added","item":{"type":"message","role":"assistant","content":[]}})");
    consume(R"({"type":"response.output_text.delta","delta":"Inspecting."})");
    consume(R"({"type":"response.output_item.done","item":{"type":"message","role":"assistant","phase":"commentary","content":[{"type":"output_text","text":"Inspecting."}]}})");
    consume(R"({"type":"response.output_item.done","item":{"type":"reasoning","id":"rs_1","summary":[],"encrypted_content":"opaque"}})");
    consume(R"({"type":"response.output_item.done","item":{"type":"function_call","call_id":"call_read","name":"read","arguments":"{}"}})");
    consume(R"({"type":"response.output_item.added","item":{"type":"message","role":"assistant","content":[]}})");
    consume(R"({"type":"response.output_text.delta","delta":"Found it."})");
    consume(R"({"type":"response.output_item.done","item":{"type":"message","role":"assistant","phase":"partial_answer","content":[{"type":"output_text","text":"Found it."}]}})");
    consume(R"({"type":"response.completed","response":{"id":"resp_phase"}})");
    REQUIRE(assistant.content == "Inspecting.Found it.");
    REQUIRE(assistant.continuation_items.size() == 4);
    request.messages.push_back(assistant);
    request.messages.push_back({.role = "tool", .content = "contents", .tool_call_id = "call_read"});
    const auto replay = protocol.serialize(request);
    const auto commentary = replay.find(R"("phase":"commentary")");
    const auto reasoning = replay.find(R"("encrypted_content":"opaque")");
    const auto call = replay.find(R"("type":"function_call")");
    const auto partial = replay.find(R"("phase":"partial_answer")");
    REQUIRE(commentary != std::string::npos);
    REQUIRE(partial != std::string::npos);
    CHECK(commentary < reasoning);
    CHECK(reasoning < call);
    CHECK(call < partial);
    const auto incremental = protocol.serialize_websocket_request(request);
    CHECK_THAT(incremental, Catch::Matchers::ContainsSubstring(R"("previous_response_id":"resp_phase")"));
    CHECK_THAT(incremental, !Catch::Matchers::ContainsSubstring("opaque"));
    CHECK_THAT(incremental, !Catch::Matchers::ContainsSubstring("Inspecting."));
    protocol.abandon_websocket_request(request);
    const auto reconnected = protocol.serialize_websocket_request(request);
    CHECK_THAT(reconnected, !Catch::Matchers::ContainsSubstring("previous_response_id"));
    CHECK_THAT(reconnected, Catch::Matchers::ContainsSubstring("opaque"));

    SECTION("edited text invalidates stale snapshots") {
        request.messages[1].content = "Updated history";
        const auto edited = protocol.serialize(request);
        CHECK_THAT(edited, Catch::Matchers::ContainsSubstring("Updated history"));
        CHECK_THAT(edited, !Catch::Matchers::ContainsSubstring("Inspecting."));
    }
    SECTION("normalized tools invalidate stale snapshots") {
        request.messages[1].tool_calls[0].function.arguments = R"({"path":"README.md"})";
        const auto edited = protocol.serialize(request);
        CHECK_THAT(edited, Catch::Matchers::ContainsSubstring(R"(\"path\":\"README.md\")"));
    }
}

TEST_CASE("Codex request controls honor the endpoint catalog and omit unsupported sampling fields",
          "[openai][responses][codex][regression][catalog]") {
    CodexResponsesProtocol protocol;
    ChatRequest request;
    request.model = "new-catalog-model";
    request.messages = {{.role = "user", .content = "reason"}};
    request.max_tokens = 1000;
    request.temperature = 0.5;
    request.catalog_reasoning = ModelReasoningProfile{
        .effort = ReasoningCapability::Effort | ReasoningCapability::UltraEffort,
        .complete = true,
        .catalog_default_effort = "high",
        .supported_efforts = {"high", "ultra"},
    };
    auto payload = protocol.serialize(request);
    CHECK_THAT(payload, Catch::Matchers::ContainsSubstring(R"("effort":"high")"));
    CHECK_THAT(payload, !Catch::Matchers::ContainsSubstring("temperature"));
    CHECK_THAT(payload, !Catch::Matchers::ContainsSubstring("max_output_tokens"));
    request.effort = "ultra";
    CHECK_THAT(protocol.serialize(request), Catch::Matchers::ContainsSubstring(R"("effort":"high")"));
    request.catalog_reasoning->effort = request.catalog_reasoning->effort
        | ReasoningCapability::MaxEffort;
    request.catalog_reasoning->supported_efforts = {"high", "max", "ultra"};
    CHECK_THAT(protocol.serialize(request), Catch::Matchers::ContainsSubstring(R"("effort":"max")"));
    CHECK_THAT(protocol.serialize(request), !Catch::Matchers::ContainsSubstring("ultra"));
    request.effort = "low";
    CHECK_THAT(protocol.serialize(request), Catch::Matchers::ContainsSubstring(R"("effort":"high")"));
    request.catalog_reasoning->effort = {};
    request.catalog_reasoning->supported_efforts.clear();
    request.catalog_reasoning->catalog_default_effort.reset();
    CHECK_THAT(protocol.serialize(request), !Catch::Matchers::ContainsSubstring(R"("effort")"));
    CHECK_FALSE(protocol.parse_event("data: [DONE]").done);
}

TEST_CASE("Codex ultra follows the catalog's level and proactive delegation",
          "[openai][responses][codex][catalog][ultra]") {
    CodexResponsesProtocol protocol;
    ChatRequest request;
    request.model = "gpt-6.1-sol";
    request.effort = "ultra";
    request.messages = {{.role = "user", .content = "Refactor the parser."}};
    request.catalog_reasoning = ModelReasoningProfile{
        .effort = ReasoningCapability::Effort | ReasoningCapability::XHighEffort
            | ReasoningCapability::MaxEffort | ReasoningCapability::UltraEffort,
        .complete = true,
        .catalog_default_effort = "medium",
        .supported_efforts = {"low", "medium", "high", "xhigh", "max", "ultra"},
        .ultra = UltraEffortProfile{
            .effort = "xhigh", .proactive_delegation = true, .explicit_delegation = true},
    };
    Tool task;
    task.function.name = "task";
    request.tools = {task};

    const auto prepared = [&](ChatRequest req) {
        protocol.prepare_request(req);
        return protocol.serialize(req);
    };

    SECTION("the catalog's ultra level wins over max") {
        CHECK_THAT(prepared(request), Catch::Matchers::ContainsSubstring(R"("effort":"xhigh")"));
        request.catalog_reasoning->ultra->effort = "unoffered";
        CHECK_THAT(prepared(request), Catch::Matchers::ContainsSubstring(R"("effort":"max")"));
        request.catalog_reasoning->ultra.reset();
        CHECK_THAT(prepared(request), Catch::Matchers::ContainsSubstring(R"("effort":"max")"));
    }

    SECTION("a tuned model is told to delegate with the tools it has") {
        const auto payload = prepared(request);
        CHECK_THAT(payload, Catch::Matchers::ContainsSubstring("[Delegation Mode]"));
        CHECK_THAT(payload, Catch::Matchers::ContainsSubstring("do so with `task`"));
    }

    SECTION("the delegation layer is the plan's dynamic tail") {
        request.prompt_plan.append({.kind = core::context::ContextLayerKind::RuntimeInstructions,
                                    .stability = core::context::PromptStability::Stable,
                                    .name = "runtime",
                                    .content = "You are Filo."});
        ChatRequest req = request;
        protocol.prepare_request(req);
        REQUIRE(req.prompt_plan.layers().size() == 2);
        CHECK(req.prompt_plan.layers().back().name == "delegation_mode");
        CHECK(req.prompt_plan.layers().back().stability
              == core::context::PromptStability::Dynamic);
    }

    SECTION("below ultra a tuned model delegates only on request, as in codex-rs") {
        auto other = request;
        other.effort = "max";
        const auto payload = prepared(other);
        CHECK_THAT(payload, Catch::Matchers::ContainsSubstring("Delegation only on request."));
        CHECK_THAT(payload, Catch::Matchers::ContainsSubstring("Do not call `task` unless"));
        CHECK_THAT(payload, !Catch::Matchers::ContainsSubstring("Proactive delegation is active"));
        other.effort.clear();
        CHECK_THAT(prepared(other), Catch::Matchers::ContainsSubstring("Delegation only on request."));
        CHECK_THAT(prepared(request), !Catch::Matchers::ContainsSubstring("Delegation only on request."));
    }

    SECTION("no delegation text for an untuned model, a suppressed mode, or no delegation tool") {
        auto other = request;
        other.catalog_reasoning->ultra->proactive_delegation = false;
        CHECK_THAT(prepared(other), !Catch::Matchers::ContainsSubstring("[Delegation Mode]"));
        other = request;
        other.effort = "max";
        other.catalog_reasoning->ultra->explicit_delegation = false;
        CHECK_THAT(prepared(other), !Catch::Matchers::ContainsSubstring("[Delegation Mode]"));
        other = request;
        other.tools.clear();
        CHECK_THAT(prepared(other), !Catch::Matchers::ContainsSubstring("[Delegation Mode]"));
        other.effort = "max";
        CHECK_THAT(prepared(other), !Catch::Matchers::ContainsSubstring("[Delegation Mode]"));
        other = request;
        other.catalog_reasoning->ultra.reset();
        CHECK_THAT(prepared(other), !Catch::Matchers::ContainsSubstring("[Delegation Mode]"));
    }
}

TEST_CASE("Codex sends the catalog verbosity alongside any structured-output format",
          "[openai][responses][codex][catalog][verbosity]") {
    ChatRequest request;
    request.model = "gpt-6.1-terra";
    request.messages = {{.role = "user", .content = "hi"}};
    request.catalog_verbosity = "low";

    CodexResponsesProtocol codex;
    CHECK_THAT(codex.serialize(request),
               Catch::Matchers::ContainsSubstring(R"(,"text":{"verbosity":"low"})"));

    request.response_format.type = ResponseFormat::Type::JsonObject;
    const auto with_format = codex.serialize(request);
    CHECK_THAT(with_format,
               Catch::Matchers::ContainsSubstring(R"("text":{"verbosity":"low","format":{"type":"json_schema")"));
    simdjson::dom::parser parser;
    const simdjson::padded_string padded(with_format);
    CHECK(parser.parse(padded).error() == simdjson::SUCCESS);

    OpenAIResponsesProtocol public_openai;
    CHECK_THAT(public_openai.serialize(request), !Catch::Matchers::ContainsSubstring("verbosity"));
}

TEST_CASE("GPT-6.2 uses the bundled Codex deployment until the live catalog publishes one",
          "[openai][responses][codex][gpt62]") {
    CodexResponsesProtocol codex;
    ChatRequest request;
    request.model = "gpt-6.2-sol";
    request.messages = {{.role = "user", .content = "hi"}};
    request.tools.push_back(Tool{.function = {.name = "lookup", .description = "Look up data"}});

    codex.prepare_request(request);
    const auto payload = codex.serialize(request);
    // rust-v0.170.0 seed: Responses Lite, verbosity low, default effort low.
    // The terminal client asks for an `auto` summary over the seed's `none`.
    CHECK_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("reasoning":{"effort":"low","summary":"auto","context":"all_turns"})"));
    CHECK_THAT(payload, Catch::Matchers::ContainsSubstring(R"("text":{"verbosity":"low"})"));
    CHECK_THAT(payload, Catch::Matchers::ContainsSubstring(R"("type":"additional_tools")"));
    CHECK_THAT(payload, !Catch::Matchers::ContainsSubstring("service_tier"));
    simdjson::dom::parser parser;
    CHECK(parser.parse(simdjson::padded_string(payload)).error() == simdjson::SUCCESS);

    cpr::Header headers;
    codex.prepare_headers(headers, request, "https://chatgpt.com/backend-api/codex");
    CHECK(headers.at("x-openai-internal-codex-responses-lite") == "true");

    const auto effort = codex.conversation_control_items(request);
    REQUIRE(effort.size() == 1);
    CHECK(effort[0].payload
          == R"({"type":"configuration_update","reasoning":{"effort":"low"}})");

    // Ultra is xhigh on the wire, with the same durable update.
    request.effort = "ultra";
    const auto ultra = codex.serialize(request);
    CHECK_THAT(ultra, Catch::Matchers::ContainsSubstring(R"("effort":"xhigh")"));
    CHECK_THAT(ultra, !Catch::Matchers::ContainsSubstring("ultra"));
    const auto ultra_item = codex.conversation_control_items(request);
    REQUIRE(ultra_item.size() == 1);
    CHECK(ultra_item[0].payload
          == R"({"type":"configuration_update","reasoning":{"effort":"xhigh"}})");

    // A dated id still belongs to the family.
    ChatRequest dated;
    dated.model = "gpt-6.2-sol-2026-11-17";
    dated.messages = {{.role = "user", .content = "hi"}};
    codex.prepare_request(dated);
    CHECK(dated.catalog_wire_protocol == "responses_lite");
    CHECK(dated.catalog_verbosity == "low");

    // Astra shares the deployment. The public API does not.
    ChatRequest astra;
    astra.model = "gpt-6.2-astra";
    astra.messages = {{.role = "user", .content = "hi"}};
    OpenAIResponsesProtocol public_api;
    public_api.prepare_request(astra);
    CHECK_FALSE(astra.catalog_wire_protocol.has_value());
    codex.prepare_request(astra);
    CHECK(astra.catalog_wire_protocol == "responses_lite");

    // priority is offered, not the default. An unknown tier is dropped.
    ChatRequest tier = request;
    CHECK_THAT(codex.serialize(tier), !Catch::Matchers::ContainsSubstring("service_tier"));
    tier.service_tier = "priority";
    CHECK_THAT(codex.serialize(tier),
               Catch::Matchers::ContainsSubstring(R"("service_tier":"priority")"));
    tier.service_tier = "nope";
    CHECK_THAT(codex.serialize(tier), !Catch::Matchers::ContainsSubstring("service_tier"));

    // One fact from the live catalog replaces the whole seed.
    ChatRequest live;
    live.model = "gpt-6.2-sol";
    live.messages = {{.role = "user", .content = "hi"}};
    live.catalog_verbosity = "high";
    codex.prepare_request(live);
    CHECK(live.catalog_verbosity == "high");
    CHECK_FALSE(live.catalog_wire_protocol.has_value());
    CHECK_FALSE(live.catalog_supports_reasoning_effort_updates);
    CHECK(codex.conversation_control_items(live).empty());

    // The previous generation keeps its own request shape.
    ChatRequest previous;
    previous.model = "gpt-6.1-sol";
    previous.messages = {{.role = "user", .content = "hi"}};
    previous.effort = "low";
    codex.prepare_request(previous);
    CHECK_FALSE(previous.catalog_wire_protocol.has_value());
    CHECK_THAT(codex.serialize(previous),
               Catch::Matchers::ContainsSubstring(R"("summary":"auto")"));
}

TEST_CASE("Codex names a delegated worker in the header and the client metadata",
          "[openai][responses][codex][subagent]") {
    ChatRequest request;
    request.model = "gpt-6.1-sol";
    request.messages = {{.role = "user", .content = "hi"}};
    request.subagent_label = "explore";

    CodexResponsesProtocol codex;
    // codex-rs compatibility_headers and CodexResponsesMetadata::client_metadata.
    cpr::Header headers;
    codex.prepare_headers(headers, request, "https://chatgpt.com/backend-api/codex");
    CHECK(headers.at("x-openai-subagent") == "explore");
    CHECK_THAT(codex.serialize(request),
               Catch::Matchers::ContainsSubstring(R"("x-openai-subagent":"explore")"));

    // A conversation's own request names nobody.
    ChatRequest own;
    own.model = "gpt-6.1-sol";
    own.messages = {{.role = "user", .content = "hi"}};
    cpr::Header own_headers;
    codex.prepare_headers(own_headers, own, "https://chatgpt.com/backend-api/codex");
    CHECK(own_headers.count("x-openai-subagent") == 0);
    CHECK_THAT(codex.serialize(own),
               !Catch::Matchers::ContainsSubstring("x-openai-subagent"));

    // A label that is not a safe header value is dropped, as upstream drops
    // one it cannot send.
    ChatRequest unsafe_label = own;
    unsafe_label.subagent_label = "my worker";
    cpr::Header unsafe_headers;
    codex.prepare_headers(unsafe_headers, unsafe_label,
                          "https://chatgpt.com/backend-api/codex");
    CHECK(unsafe_headers.count("x-openai-subagent") == 0);
    CHECK_THAT(codex.serialize(unsafe_label),
               !Catch::Matchers::ContainsSubstring("x-openai-subagent"));

    // The WebSocket handshake carries the same header.
    cpr::Header websocket_headers;
    codex.prepare_websocket_headers(websocket_headers, request,
                                    "https://chatgpt.com/backend-api/codex");
    CHECK(websocket_headers.at("x-openai-subagent") == "explore");
}

TEST_CASE("Codex asks the endpoint to stop the response it is serving",
          "[openai][responses][codex][interrupt]") {
    CodexResponsesProtocol codex;
    // No response is known: there is nothing to stop.
    CHECK_FALSE(codex.interrupt_request("").has_value());

    // codex-rs responses_websocket.rs: the frame names the response to stop.
    const auto created = codex.parse_event(
        R"({"type":"response.created","response":{"id":"resp_123"}})");
    // The endpoint's handle for the response it is serving travels with the
    // event, so a caller can name it.
    CHECK(created.response_id == "resp_123");

    const auto frame = codex.interrupt_request(created.response_id);
    REQUIRE(frame.has_value());
    CHECK(*frame
          == R"({"type":"response.interrupt","response_id":"resp_123","mode":"discard_partial_items"})");
}

TEST_CASE("Codex gives a delegated worker its own thread",
          "[openai][responses][codex][subagent]") {
    ChatRequest request;
    request.model = "gpt-6.1-sol";
    request.session_id = "session-parent";
    request.conversation_scope = "worker:task_1";
    request.messages = {{.role = "user", .content = "hi"}};

    CodexResponsesProtocol codex;
    // codex-rs gives every subagent session its own thread id; the session
    // stays the one the worker was spawned from.
    const auto payload = codex.serialize(request);
    CHECK_THAT(payload,
               Catch::Matchers::ContainsSubstring(R"("thread_id":"worker:task_1")"));
    CHECK_THAT(payload,
               Catch::Matchers::ContainsSubstring(R"("session_id":"session-parent")"));
    CHECK_THAT(payload, Catch::Matchers::ContainsSubstring(
                            R"("x-codex-window-id":"worker:task_1:0")"));

    cpr::Header headers;
    codex.prepare_headers(headers, request, "https://chatgpt.com/backend-api/codex");
    CHECK(headers.at("thread-id") == "worker:task_1");
    CHECK(headers.at("session_id") == "session-parent");
    CHECK(headers.at("x-client-request-id") == "worker:task_1");

    // The worker keeps its own prompt cache: it never shares the one of the
    // conversation that spawned it.
    CodexResponsesProtocol state;
    ChatRequest parent;
    parent.session_id = "session-parent";
    parent.messages = {{.role = "user", .content = "hi"}};
    state.prepare_request(parent);
    CHECK(parent.prompt_cache_key == "session-parent");

    ChatRequest worker;
    worker.session_id = "session-parent";
    worker.conversation_scope = "worker:task_1";
    worker.messages = {{.role = "user", .content = "hi"}};
    state.prepare_request(worker);
    CHECK(worker.prompt_cache_key == "worker:task_1");
}

TEST_CASE("Codex names the thread that spawned a worker and the turn it serves",
          "[openai][responses][codex][subagent]") {
    ChatRequest request;
    request.model = "gpt-6.1-sol";
    request.session_id = "session-parent";
    request.conversation_scope = "worker:task_1";
    request.parent_thread_id = "session-parent";
    request.transport_turn_id = "worker:task_1:1";
    request.messages = {{.role = "user", .content = "hi"}};

    CodexResponsesProtocol codex;
    // codex-rs CodexResponsesMetadata::client_metadata and
    // compatibility_headers: the worker names the thread that owns it.
    const auto payload = codex.serialize(request);
    CHECK_THAT(payload, Catch::Matchers::ContainsSubstring(
                            R"("x-codex-parent-thread-id":"session-parent")"));
    CHECK_THAT(payload,
               Catch::Matchers::ContainsSubstring(R"("turn_id":"worker:task_1:1")"));

    cpr::Header headers;
    codex.prepare_headers(headers, request, "https://chatgpt.com/backend-api/codex");
    CHECK(headers.at("x-codex-parent-thread-id") == "session-parent");

    // A conversation the user started names no parent.
    ChatRequest own;
    own.model = "gpt-6.1-sol";
    own.session_id = "session-own";
    own.messages = {{.role = "user", .content = "hi"}};
    cpr::Header own_headers;
    codex.prepare_headers(own_headers, own, "https://chatgpt.com/backend-api/codex");
    CHECK(own_headers.count("x-codex-parent-thread-id") == 0);
    CHECK_THAT(codex.serialize(own),
               !Catch::Matchers::ContainsSubstring("x-codex-parent-thread-id"));
}

TEST_CASE("Codex client metadata is a well formed object whatever it carries",
          "[openai][responses][codex][subagent]") {
    ChatRequest request;
    request.model = "gpt-6.1-sol";
    request.session_id = "session-parent";
    request.conversation_scope = "worker:task_1";
    request.parent_thread_id = "session-parent";
    request.transport_turn_id = "worker:task_1:1";
    request.subagent_label = "explore";
    request.messages = {{.role = "user", .content = "hi"}};

    CodexResponsesProtocol codex;
    const auto payload = codex.serialize(request);

    // Every field codex-rs puts in the client metadata has to arrive as a
    // member of one object: a missing separator would make the whole request
    // unparseable for the backend.
    simdjson::dom::parser parser;
    simdjson::dom::element document;
    REQUIRE(parser.parse(payload).get(document) == simdjson::SUCCESS);
    const auto field = [&document](const char* name) -> std::string {
        std::string_view value;
        REQUIRE(document["client_metadata"][name].get_string().get(value)
                == simdjson::SUCCESS);
        return std::string(value);
    };
    CHECK(field("x-openai-subagent") == "explore");
    CHECK(field("x-codex-parent-thread-id") == "session-parent");
    CHECK(field("turn_id") == "worker:task_1:1");
    CHECK(field("thread_id") == "worker:task_1");
    CHECK(field("session_id") == "session-parent");
    CHECK(field("x-codex-window-id") == "worker:task_1:0");
    // codex-rs #68053: the originator travels in the metadata too.
    CHECK(field("originator") == "codex_cli_rs");
}

TEST_CASE("Codex keeps the routing token the endpoint names",
          "[openai][responses][codex][turn-state]") {
    ChatRequest request;
    request.model = "gpt-6.1-sol";
    request.transport_turn_id = "turn-1";
    request.messages = {{.role = "user", .content = "hi"}};

    CodexResponsesProtocol codex;
    // codex-rs responses_websocket.rs: the endpoint names the routing token
    // of the turn in a metadata event.
    const auto parsed = codex.parse_event(
        R"({"type":"response.metadata","headers":{"x-codex-turn-state":"token-1"}})");
    CHECK(parsed.turn_state == "token-1");

    // The next request of the same turn carries it back, so the turn stays on
    // the machine that serves it.
    codex.observe_turn_state(request, parsed.turn_state);
    cpr::Header headers;
    codex.prepare_headers(headers, request, "https://chatgpt.com/backend-api/codex");
    CHECK(headers.at("x-codex-turn-state") == "token-1");

    // Another turn does not carry it: the token belongs to the turn that
    // earned it.
    ChatRequest other = request;
    other.transport_turn_id = "turn-2";
    cpr::Header other_headers;
    codex.prepare_headers(other_headers, other, "https://chatgpt.com/backend-api/codex");
    CHECK(other_headers.count("x-codex-turn-state") == 0);
}

TEST_CASE("Codex reads the routing token from either metadata event",
          "[openai][responses][codex][turn-state]") {
    CodexResponsesProtocol codex;
    // The websocket names it in its own metadata event.
    CHECK(codex.parse_event(
              R"({"type":"codex.response.metadata","headers":{"x-codex-turn-state":"token-2"}})")
              .turn_state == "token-2");
    // The header name is matched the way a header is matched.
    CHECK(codex.parse_event(
              R"({"type":"response.metadata","headers":{"X-Codex-Turn-State":"token-3"}})")
              .turn_state == "token-3");
    // A header value may be a list of values.
    CHECK(codex.parse_event(
              R"({"type":"response.metadata","headers":{"x-codex-turn-state":["token-4"]}})")
              .turn_state == "token-4");
    // An event that names no token says nothing about one.
    CHECK(codex.parse_event(
              R"({"type":"response.metadata","headers":{"x-models-etag":"etag-1"}})")
              .turn_state.empty());
    CHECK(codex.parse_event(R"({"type":"response.metadata"})").turn_state.empty());
}

TEST_CASE("Codex names the turn and the tree it belongs to",
          "[openai][responses][codex][subagent]") {
    ChatRequest request;
    request.model = "gpt-6.1-sol";
    request.session_id = "session-parent";
    request.conversation_scope = "worker:task_1";
    request.parent_thread_id = "session-parent";
    request.parent_turn_id = "session-parent:3";
    request.root_turn_id = "session-parent:1";
    request.transport_turn_id = "worker:task_1:1";
    request.subagent_label = "explore";
    request.messages = {{.role = "user", .content = "hi"}};

    CodexResponsesProtocol codex;
    const auto payload = codex.serialize(request);

    // codex-rs CodexResponsesMetadata::client_metadata names the turn that
    // spawned the worker and the turn the tree starts at.
    simdjson::dom::parser parser;
    simdjson::dom::element document;
    REQUIRE(parser.parse(payload).get(document) == simdjson::SUCCESS);
    const auto field = [&document](const char* name) -> std::string {
        std::string_view value;
        REQUIRE(document["client_metadata"][name].get_string().get(value)
                == simdjson::SUCCESS);
        return std::string(value);
    };
    CHECK(field("parent_turn_id") == "session-parent:3");
    CHECK(field("root_turn_id") == "session-parent:1");

    // The turn metadata names the same turn, in the shape the backend reads.
    const std::string blob = field("x-codex-turn-metadata");
    simdjson::dom::element turn;
    REQUIRE(parser.parse(blob).get(turn) == simdjson::SUCCESS);
    const auto turn_field = [&turn](const char* name) -> std::string {
        std::string_view value;
        REQUIRE(turn[name].get_string().get(value) == simdjson::SUCCESS);
        return std::string(value);
    };
    CHECK(turn_field("turn_id") == "worker:task_1:1");
    CHECK(turn_field("thread_id") == "worker:task_1");
    CHECK(turn_field("session_id") == "session-parent");
    CHECK(turn_field("agent_name") == "explore");
    CHECK(turn_field("parent_thread_id") == "session-parent");
    CHECK(turn_field("parent_turn_id") == "session-parent:3");
    CHECK(turn_field("root_turn_id") == "session-parent:1");
    CHECK(turn_field("request_kind") == "turn");
    CHECK(turn_field("window_id") == "worker:task_1:0");
    int64_t window_number = 0;
    REQUIRE(turn["window_number"].get(window_number) == simdjson::SUCCESS);
    CHECK(window_number == 0);

    // The header carries the same thing.
    cpr::Header headers;
    codex.prepare_headers(headers, request, "https://chatgpt.com/backend-api/codex");
    CHECK(headers.at("x-codex-turn-metadata") == blob);
}

TEST_CASE("Codex says what the request is for",
          "[openai][responses][codex][turn-kind]") {
    const auto request_kind_of = [](const std::string& payload) -> std::string {
        simdjson::dom::parser parser;
        simdjson::dom::element document;
        REQUIRE(parser.parse(payload).get(document) == simdjson::SUCCESS);
        std::string_view blob;
        REQUIRE(document["client_metadata"]["x-codex-turn-metadata"]
                    .get_string().get(blob) == simdjson::SUCCESS);
        const std::string inner(blob);
        simdjson::dom::element turn;
        REQUIRE(parser.parse(inner).get(turn) == simdjson::SUCCESS);
        std::string_view kind;
        REQUIRE(turn["request_kind"].get_string().get(kind) == simdjson::SUCCESS);
        return std::string(kind);
    };

    ChatRequest request;
    request.model = "gpt-6.1-sol";
    request.transport_turn_id = "turn-1";
    request.messages = {{.role = "user", .content = "hi"}};

    CodexResponsesProtocol codex;
    // The warm-up that opens the socket is not a turn.
    ChatRequest prewarm = request;
    codex.prepare_request(prewarm);
    CHECK(request_kind_of(codex.initial_websocket_request_frame(prewarm).payload)
          == "prewarm");
    // A compaction asks the endpoint for its own checkpoint of the history.
    ChatRequest compaction = request;
    compaction.native_compaction = true;
    CHECK(request_kind_of(codex.serialize(compaction)) == "compaction");
    // A turn is a turn.
    CHECK(request_kind_of(codex.serialize(request)) == "turn");
}

TEST_CASE("Codex resolves the service tier against the catalog and hints routing",
          "[openai][responses][codex][service-tier]") {
    const auto tier_of = [](const std::string& payload) -> std::string {
        simdjson::dom::parser parser;
        const simdjson::padded_string padded(payload);
        std::string_view tier;
        if (parser.parse(padded)["service_tier"].get(tier) != simdjson::SUCCESS) return {};
        return std::string(tier);
    };
    ChatRequest req;
    req.model = "gpt-6.1-sol";
    req.session_id = "thread-tier";
    req.messages.push_back(Message{.role = "user", .content = "hello"});

    // No catalog evidence: the configured tier is sent as is.
    CodexResponsesProtocol configured(true, "priority");
    CHECK(tier_of(configured.serialize(req)) == "priority");

    // codex-rs codex-api/src/common.rs: routing fields precede the input.
    const std::string payload = configured.serialize(req);
    CHECK(payload.find(R"("service_tier")") < payload.find(R"("input")"));
    CHECK(payload.find(R"("stream")") < payload.find(R"("service_tier")"));

    cpr::Header headers;
    configured.prepare_headers(headers, req, "https://chatgpt.com/backend-api/codex");
    CHECK(headers.at("x-codex-routing-hint") == "model=gpt-6.1-sol;tier=priority");

    // The catalog offers Fast (`priority`) for this model.
    req.catalog_service_tiers = std::vector<std::string>{"priority"};
    CHECK(tier_of(configured.serialize(req)) == "priority");
    CodexResponsesProtocol unconfigured;
    CHECK(tier_of(unconfigured.serialize(req)).empty());
    cpr::Header plain;
    unconfigured.prepare_headers(plain, req, "https://chatgpt.com/backend-api/codex");
    CHECK(plain.at("x-codex-routing-hint") == "model=gpt-6.1-sol");

    // The catalog default applies only when the user chose nothing, and
    // `default` opts out of it.
    req.catalog_default_service_tier = "priority";
    CHECK(tier_of(unconfigured.serialize(req)) == "priority");
    req.service_tier = "default";
    CHECK(tier_of(unconfigured.serialize(req)).empty());

    // A tier the catalog does not offer is dropped; flex is always accepted.
    req.service_tier = "ultrafast";
    CHECK(tier_of(unconfigured.serialize(req)).empty());
    req.service_tier = "flex";
    CHECK(tier_of(unconfigured.serialize(req)) == "flex");

    // Public OpenAI keeps sending the configured value.
    OpenAIResponsesProtocol public_openai(false, "priority");
    req.service_tier.clear();
    req.catalog_service_tiers = std::vector<std::string>{};
    CHECK(tier_of(public_openai.serialize(req)) == "priority");
}

TEST_CASE("Codex records a durable reasoning-effort update when the model accepts one",
          "[openai][responses][codex][effort]") {
    CodexResponsesProtocol protocol;
    ChatRequest req;
    req.model = "gpt-6.1-sol";
    req.effort = "high";
    req.catalog_supports_reasoning_effort_updates = true;

    // codex-rs protocol/src/models/configuration_update_tests.rs: the item
    // carries the effort and nothing else.
    const auto items = protocol.conversation_control_items(req);
    REQUIRE(items.size() == 1);
    CHECK(items[0].provider == "openai");
    CHECK(items[0].kind == kReasoningEffortContinuationKind);
    CHECK(items[0].payload
          == R"({"type":"configuration_update","reasoning":{"effort":"high"}})");

    // The public API has no such item.
    CHECK(OpenAIResponsesProtocol{}.conversation_control_items(req).empty());

    // A model that does not accept the item keeps its effort on the request.
    req.catalog_supports_reasoning_effort_updates = false;
    CHECK(protocol.conversation_control_items(req).empty());

    // The catalog resolves the effort, so the update and the request agree.
    req.catalog_supports_reasoning_effort_updates = true;
    req.effort = "ultra";
    req.catalog_reasoning = ModelReasoningProfile{};
    req.catalog_reasoning->complete = true;
    req.catalog_reasoning->effort = ReasoningCapabilities{ReasoningCapability::Effort}
        | ReasoningCapability::MaxEffort;
    req.catalog_reasoning->supported_efforts = {"low", "medium", "high", "xhigh", "max"};
    req.catalog_reasoning->catalog_default_effort = "medium";
    const auto ultra = protocol.conversation_control_items(req);
    REQUIRE(ultra.size() == 1);
    CHECK(ultra[0].payload
          == R"({"type":"configuration_update","reasoning":{"effort":"max"}})");
}

TEST_CASE("Codex replays a durable effort update where the change happened",
          "[openai][responses][codex][effort][continuity]") {
    CodexResponsesProtocol protocol;
    const auto effort_item = [](std::string_view effort) {
        return ContinuationItem{
            .provider = "openai",
            .kind = std::string(kReasoningEffortContinuationKind),
            .payload = std::string(R"({"type":"configuration_update","reasoning":{"effort":")")
                + std::string(effort) + R"("}})",
        };
    };

    ChatRequest req;
    req.model = "gpt-6.1-sol";
    req.catalog_supports_reasoning_effort_updates = true;
    Message user{.role = "user", .content = "hello"};
    user.continuation_items.push_back(effort_item("high"));
    req.messages.push_back(user);

    // The item follows the message it rides on.
    CHECK_THAT(protocol.serialize(req), Catch::Matchers::ContainsSubstring(
        R"("text":"hello"}]},{"type":"configuration_update","reasoning":{"effort":"high"}})"));

    // A model that does not accept the item does not replay it.
    req.catalog_supports_reasoning_effort_updates = false;
    CHECK_THAT(protocol.serialize(req),
        !Catch::Matchers::ContainsSubstring("configuration_update"));

    // codex-rs #68979: a new conversation's baseline is never sent.
    req.catalog_supports_reasoning_effort_updates = true;
    req.messages.front().continuation_items.front().baseline = true;
    CHECK_THAT(protocol.serialize(req),
        !Catch::Matchers::ContainsSubstring("configuration_update"));
    req.messages.front().continuation_items.front().baseline = false;

    // codex-rs core/src/client.rs build_responses_request: consecutive
    // updates collapse to the last one.
    req.catalog_supports_reasoning_effort_updates = true;
    req.messages.front().continuation_items.push_back(effort_item("max"));
    const std::string collapsed = protocol.serialize(req);
    CHECK_THAT(collapsed, !Catch::Matchers::ContainsSubstring(R"("effort":"high")"));
    CHECK_THAT(collapsed, Catch::Matchers::ContainsSubstring(R"("effort":"max")"));
}

TEST_CASE("Responses retry reset preserves other session continuity and permanent quota failures",
          "[openai][responses][regression][retry][continuity]") {
    StatefulResponsesProtocol owner;
    auto stream = owner.clone();
    ChatRequest first;
    first.model = "gpt-5";
    first.session_id = "keep-session";
    first.messages = {Message{.role = "user", .content = "One."}};
    stream->prepare_request(first);
    stream_reply(*stream, "keep-response");
    const cpr::Header headers;
    stream->reset_attempt_state();
    auto resumed = owner.clone();
    ChatRequest next = first;
    next.messages.push_back(Message{.role = "assistant", .content = "Reply."});
    next.messages.push_back(Message{.role = "user", .content = "Two."});
    resumed->prepare_request(next);
    CHECK(next.previous_response_id == "keep-response");
    CHECK_FALSE(stream->is_retryable({429, R"({"error":{"code":"insufficient_quota"}})", headers}));
    CHECK(stream->is_retryable({429, R"({"error":{"code":"rate_limit_exceeded"}})", headers}));
}

TEST_CASE("ChatGPT plan limits named in error.type are final and worded like Codex",
          "[openai][responses][codex][regression][retry]") {
    // codex-rs codex-api/src/api_bridge.rs reads `error.type`; the ChatGPT
    // backend sends no `error.code` for these.
    CodexResponsesProtocol protocol;
    const cpr::Header none;
    const std::string limit =
        R"({"error":{"type":"usage_limit_reached","message":"The usage limit has been reached","plan_type":"pro"}})";
    const std::string not_included = R"({"error":{"type":"usage_not_included"}})";
    CHECK_FALSE(protocol.is_retryable({429, limit, none}));
    CHECK_FALSE(protocol.is_retryable({429, not_included, none}));
    CHECK_FALSE(protocol.is_retryable({429, R"({"error":{"code":"credit_balance_exhausted"}})", none}));
    CHECK_FALSE(protocol.is_retryable({429, R"({"error":{"type":"insufficient_quota"}})", none}));
    CHECK(protocol.is_retryable({429, R"({"error":{"type":"rate_limit_exceeded"}})", none}));

    CHECK(protocol.format_error_message({429, limit, none})
          == "[You’ve hit your usage limit. Visit https://chatgpt.com/settings/usage to purchase "
             "more credits or try again later.]");
    CHECK(protocol.format_error_message({429, not_included, none})
          == "[To use Codex with your ChatGPT plan, upgrade to Plus: https://chatgpt.com/explore/plus.]");
    // codex-rs #67964: a stronger sign-in is required; the server's words,
    // else what to do.
    CHECK(protocol.format_error_message(
              {403, R"({"error":{"code":"daybreak_red_strong_session_required"}})", none})
          == "[Sign in again with a passkey or SSO, then reconnect the app and retry.]");
    CHECK(protocol.format_error_message(
              {403, R"({"error":{"code":"daybreak_red_strong_session_required","message":"Use SSO."}})", none})
          == "[Use SSO.]");
    CHECK_FALSE(protocol.is_retryable(
        {403, R"({"error":{"code":"daybreak_red_strong_session_required"}})", none}));
    // codex-rs #66999: a gateway spend cap keeps its guidance and is final.
    const std::string spend =
        R"({"error":{"type":"usage_limit_reached","code":"spend_limit_reached","message":"Ask IT."}})";
    CHECK_FALSE(protocol.is_retryable({429, spend, none}));
    CHECK(protocol.format_error_message({429, spend, none}) == "[Ask IT.]");
    CHECK(protocol.format_error_message(
              {429, R"({"error":{"type":"usage_limit_reached","code":"spend_limit_reached","message":" "}})", none})
          == "[You've reached your spend limit. Contact your administrator for more access.]");
    CHECK(protocol.format_error_message(
              {429, R"({"error":{"type":"usage_limit_reached","plan_type":"enterprise"}})", none})
          == "[You’ve hit your usage limit. Try again later.]");
    CHECK(protocol.format_error_message(
              {429, R"({"error":{"type":"usage_limit_reached","plan_type":"free"}})", none})
          == "[You’ve hit your usage limit. Upgrade to Plus to continue using Codex "
             "(https://chatgpt.com/explore/plus), or try again later.]");
    const cpr::Header workspace{{"x-codex-rate-limit-reached-type", "workspace_member_credits_depleted"}};
    CHECK(protocol.format_error_message({429, limit, workspace})
          == "[Your workspace is out of credits. Ask your workspace owner to refill in order to continue.]");
    const cpr::Header named{{"x-codex-active-limit", "codex_other"},
                            {"x-codex-other-limit-name", "GPT-6.1-Sol"}};
    CHECK(protocol.format_error_message({429, limit, named})
          == "[You’ve hit your usage limit for GPT-6.1-Sol. Switch to another model now, or try again later.]");
    // A reset time is rendered on the local clock; a far date carries its year.
    CHECK_THAT(protocol.format_error_message(
                   {429, R"({"error":{"type":"usage_limit_reached","resets_at":4086590400}})", none}),
               Catch::Matchers::StartsWith("[You’ve hit your usage limit. Try again at ")
                   && Catch::Matchers::ContainsSubstring(", 2099 ")
                   && Catch::Matchers::EndsWith("M.]"));
    // Ordinary failures keep the generic text.
    CHECK_THAT(protocol.format_error_message({500, R"({"error":{"type":"server_error"}})", none}),
               Catch::Matchers::StartsWith("[HTTP Error: 500"));

    // The WebSocket wraps the same 429 as an `error` event (codex-rs
    // responses_websocket.rs test payload), with numeric header values.
    const auto wrapped = protocol.parse_event(
        R"({"type":"error","status":429,"error":{"type":"usage_limit_reached","message":"The usage limit has been reached","plan_type":"pro","resets_at":1738888888},"headers":{"x-codex-primary-used-percent":"100.0","x-codex-primary-window-minutes":15}})");
    CHECK(wrapped.stream_error);
    CHECK_FALSE(wrapped.retryable_stream_error);
    CHECK_THAT(wrapped.stream_error_message,
               Catch::Matchers::StartsWith("You’ve hit your usage limit. Visit https://chatgpt.com/settings/usage"));
    REQUIRE_FALSE(wrapped.chunks.empty());
    CHECK_THAT(wrapped.chunks.back().content, Catch::Matchers::ContainsSubstring("usage limit"));
    // The plan limit is a rate limit until the reset it names, so callers
    // that pass an exhausted provider over know when it comes back.
    CHECK(wrapped.rate_limit.is_rate_limited);
    CHECK(wrapped.rate_limit.requests_reset == 1738888888);
    const auto limits = protocol.last_rate_limit();
    REQUIRE(limits.usage_windows.size() == 1);
    CHECK(limits.usage_windows.front().label == "15m");
    CHECK(limits.usage_windows.front().utilization == Catch::Approx(1.0f));
}

TEST_CASE("A failed response is classified by the class the backend names",
          "[openai][responses][codex][retry]") {
    CodexResponsesProtocol codex;

    // codex-rs try_parse_retry_delay: a rate limit states when to come back
    // in its message, and the delay is a lower bound.
    const auto limited = codex.parse_event(
        R"({"type":"response.failed","response":{"error":{"code":"rate_limit_exceeded","message":"Rate limit reached. Please try again in 11.054s."}}})");
    CHECK(limited.stream_error);
    CHECK(limited.retryable_stream_error);
    CHECK(limited.rate_limit.retry_after == 12);

    // The header states the delay too, and the header wins.
    const auto with_header = codex.parse_event(
        R"({"type":"response.failed","headers":{"Retry-After":"3"},"response":{"error":{"code":"slow_down","message":"Please try again in 11.054s."}}})");
    CHECK(with_header.retryable_stream_error);
    CHECK(with_header.rate_limit.retry_after == 3);

    // A class the backend names and upstream does not know is transient.
    const auto unknown = codex.parse_event(
        R"({"type":"response.failed","response":{"error":{"code":"some_new_transient_class","message":"try later"}}})");
    CHECK(unknown.stream_error);
    CHECK(unknown.retryable_stream_error);

    // A failure without a class is transient too: codex-rs parse_failed_response
    // turns it into ApiError::Stream, which retries with backoff. A stated
    // header delay still overrides the backoff.
    const auto bare = codex.parse_event(
        R"({"type":"response.failed","headers":{"Retry-After":"2"},"response":{"error":null}})");
    CHECK(bare.stream_error);
    CHECK(bare.retryable_stream_error);
    CHECK(bare.rate_limit.retry_after == 2);

    // The WebSocket wraps an HTTP failure as an `error` event. A status without
    // a named class is a transport failure upstream retries, and the status
    // names the failure when no message does (codex-rs
    // map_wrapped_websocket_error_event, `status` aliased `status_code`).
    const auto wrapped_status = codex.parse_event(R"({"type":"error","status":503})");
    CHECK(wrapped_status.stream_error);
    CHECK(wrapped_status.retryable_stream_error);
    CHECK_THAT(wrapped_status.stream_error_message,
               Catch::Matchers::ContainsSubstring("503"));
    CHECK(codex.parse_event(R"({"type":"error","status_code":502})").retryable_stream_error);
    const auto wrapped_advice = codex.parse_event(
        R"({"type":"error","status":429,"headers":{"Retry-After":"3"}})");
    CHECK(wrapped_advice.retryable_stream_error);
    CHECK(wrapped_advice.rate_limit.retry_after == 3);
    CHECK(wrapped_advice.rate_limit.is_rate_limited);
    CHECK_FALSE(wrapped_status.rate_limit.is_rate_limited);
    // Payment Required, and a limit named only by the error's type, are
    // limits too.
    CHECK(codex.parse_event(R"({"type":"error","status":402})").rate_limit.is_rate_limited);
    CHECK(codex.parse_event(
              R"({"type":"response.failed","response":{"error":{"code":"billing_error","type":"insufficient_quota","message":"No credit"}}})")
              .rate_limit.is_rate_limited);
    // Wrapped header values may be numbers, not only strings.
    const auto numeric_advice = codex.parse_event(
        R"({"type":"error","status":429,"headers":{"Retry-After":3}})");
    CHECK(numeric_advice.retryable_stream_error);
    CHECK(numeric_advice.rate_limit.retry_after == 3);
    // A bare auth status retries like upstream: the retry re-reads credentials
    // and the HTTPS fallback recovers sign-in. Only a named denial is terminal
    // (codex-rs is_runtime_auth_denial).
    CHECK(codex.parse_event(R"({"type":"error","status":401})").retryable_stream_error);
    const auto revoked = codex.parse_event(
        R"({"type":"error","status":403,"error":{"code":"runtime_instance_revoked","message":"revoked"}})");
    CHECK(revoked.stream_error);
    CHECK_FALSE(revoked.retryable_stream_error);
    // A named terminal class wins over the wrapped status.
    const auto wrapped_quota = codex.parse_event(
        R"({"type":"error","status":503,"error":{"code":"usage_limit_reached","message":"limit"}})");
    CHECK_FALSE(wrapped_quota.retryable_stream_error);

    // The classes a retry cannot fix stay terminal.
    for (const auto* code : {"usage_limit_reached", "usage_not_included",
                              "insufficient_quota", "invalid_prompt",
                              "cyber_policy", "context_length_exceeded",
                              "invalid_request_error", "content_filter",
                              "daybreak_red_strong_session_required"}) {
        const auto terminal = codex.parse_event(std::string{
            R"({"type":"response.failed","response":{"error":{"code":")"
            + std::string(code) + R"(","message":"no"}}})"});
        CHECK(terminal.stream_error);
        CHECK_FALSE(terminal.retryable_stream_error);
    }

    // The generic Responses API keeps to the classes it knows.
    OpenAIResponsesProtocol generic;
    CHECK_FALSE(generic.parse_event(
        R"({"type":"response.failed","response":{"error":{"code":"some_new_transient_class","message":"try later"}}})")
        .retryable_stream_error);
    CHECK_FALSE(generic.parse_event(R"({"type":"error","message":"no code"})")
        .retryable_stream_error);
    CHECK(generic.parse_event(
        R"({"type":"response.failed","response":{"error":{"code":"server_error","message":"try later"}}})")
        .retryable_stream_error);
}

namespace {

[[nodiscard]] std::vector<std::string> tool_names(simdjson::dom::array tools) {
    std::vector<std::string> names;
    for (const auto tool : tools) {
        std::string_view type;
        std::string_view name;
        std::ignore = tool["type"].get(type);
        std::ignore = tool["name"].get(name);
        names.push_back(std::string(type) + "/" + std::string(name));
    }
    return names;
}

[[nodiscard]] ChatRequest code_mode_request() {
    ChatRequest req;
    req.model = "gpt-6.2-sol";
    req.messages.push_back(Message{.role = "user", .content = "Fix the build."});
    req.tools.push_back(Tool{.function = {
        .name = "read",
        .description = "Read a file.",
        .parameters = {{"path", "string", "File path.", true}},
    }});
    return req;
}

} // namespace

#ifdef FILO_ENABLE_JAVASCRIPT
TEST_CASE("A code_mode_only model is offered exec and wait in place of its tools",
          "[openai][responses][serializer][exec]") {
    OpenAIResponsesProtocol protocol;
    ChatRequest req = code_mode_request();
    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    const auto payload = protocol.serialize(req);
    REQUIRE(parser.parse(simdjson::padded_string(payload)).get(doc) == simdjson::SUCCESS);
    simdjson::dom::array tools;
    REQUIRE(doc["tools"].get(tools) == simdjson::SUCCESS);
    CHECK(tool_names(tools) == std::vector<std::string>{"custom/exec", "function/wait"});
    // The script declares the tool the model no longer sees directly.
    CHECK_THAT(std::string(std::string_view(tools.at(0)["description"])),
               Catch::Matchers::ContainsSubstring("declare const tools: { read(args: {"));
    CHECK(std::string_view(tools.at(0)["format"]["syntax"]) == "lark");
    CHECK(bool(doc["parallel_tool_calls"]));

    // A live catalog row that says `direct` wins over the curated card.
    req.catalog_tool_mode = CatalogToolMode::Direct;
    REQUIRE(parser.parse(simdjson::padded_string(protocol.serialize(req))).get(doc) == simdjson::SUCCESS);
    REQUIRE(doc["tools"].get(tools) == simdjson::SUCCESS);
    CHECK(tool_names(tools) == std::vector<std::string>{"function/read"});

    // A model trained on direct tools keeps them.
    ChatRequest direct = code_mode_request();
    direct.model = "gpt-5";
    REQUIRE(parser.parse(simdjson::padded_string(protocol.serialize(direct))).get(doc) == simdjson::SUCCESS);
    REQUIRE(doc["tools"].get(tools) == simdjson::SUCCESS);
    CHECK(tool_names(tools) == std::vector<std::string>{"function/read"});
}

#endif

#ifndef FILO_ENABLE_JAVASCRIPT
TEST_CASE("A build without JavaScript offers a code_mode_only model its tools directly",
          "[openai][responses][serializer][exec]") {
    OpenAIResponsesProtocol protocol;
    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    REQUIRE(parser.parse(simdjson::padded_string(protocol.serialize(code_mode_request()))).get(doc)
            == simdjson::SUCCESS);
    simdjson::dom::array tools;
    REQUIRE(doc["tools"].get(tools) == simdjson::SUCCESS);
    CHECK(tool_names(tools) == std::vector<std::string>{"function/read"});
}
#endif

TEST_CASE("A request without tools offers no script either",
          "[openai][responses][serializer][exec]") {
    // The final-step handoff clears the tools: the model must answer, not run code.
    OpenAIResponsesProtocol protocol;
    ChatRequest req = code_mode_request();
    req.tools.clear();
    const auto payload = protocol.serialize(req);
    CHECK_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("tools")"));
    CHECK_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("name":"exec")"));
    CHECK_THAT(payload, Catch::Matchers::ContainsSubstring(R"("parallel_tool_calls":false)"));
}

#ifdef FILO_ENABLE_JAVASCRIPT
TEST_CASE("Responses Lite carries exec and wait in the functions namespace",
          "[openai][responses][codex][serializer][exec]") {
    // codex-rs core/tests/suite/responses_lite.rs: one `functions` namespace
    // holding exec and wait, and no top-level function or custom tool.
    CodexResponsesProtocol protocol;
    ChatRequest req = code_mode_request();
    req.catalog_wire_protocol = "responses_lite";
    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    REQUIRE(parser.parse(simdjson::padded_string(protocol.serialize(req))).get(doc) == simdjson::SUCCESS);
    const auto first = doc["input"].at(0);
    CHECK(std::string_view(first["type"]) == "additional_tools");
    CHECK(std::string_view(first["tools"].at(0)["name"]) == "functions");
    simdjson::dom::array nested;
    REQUIRE(first["tools"].at(0)["tools"].get(nested) == simdjson::SUCCESS);
    CHECK(tool_names(nested) == std::vector<std::string>{"custom/exec", "function/wait"});
}

TEST_CASE("Responses Lite keeps the first exec declaration and sends catalog changes as items",
          "[openai][responses][codex][serializer][exec][tool-declarations]") {
    // codex-rs incremental_exec_tools (#68665): `functions.exec` stays as
    // first declared; changed entries and removals follow the message where
    // the catalog changed.
    CodexResponsesProtocol protocol;
    const Tool read{.function = {.name = "read", .description = "Read a file.",
                                 .parameters = {{"path", "string", "File path.", true}}}};
    const Tool grep{.function = {.name = "grep_search", .description = "Search files.",
                                 .parameters = {{"pattern", "string", "Pattern.", true}}}};
    const Tool lookup{.function = {.name = "mcp__docs__lookup", .description = "Look up docs.",
                                   .parameters = {{"topic", "string", "Topic.", true}}}};
    ChatRequest req = code_mode_request();
    req.catalog_wire_protocol = "responses_lite";
    req.tools = {read, grep};
    req.messages.front().tool_declarations = {.baseline = true, .declared = {read, grep}};
    const auto front = [&](const ChatRequest& request) {
        simdjson::dom::parser parser;
        simdjson::dom::element doc;
        REQUIRE(parser.parse(simdjson::padded_string(protocol.serialize(request))).get(doc)
                == simdjson::SUCCESS);
        return std::string(simdjson::to_string(doc["input"].at(0)));
    };
    req.tool_declarations_replayed = true;
    const std::string first_declaration = front(req);

    req.messages.push_back(Message{.role = "assistant", .content = "Looked."});
    req.messages.push_back(Message{.role = "user", .content = "Now the docs."});
    req.messages.back().tool_declarations = {.removed = {"grep_search"}, .declared = {lookup}};
    const std::string payload = protocol.serialize(req);

    // The cached front is the same request after request.
    CHECK(front(req) == first_declaration);
    CHECK_THAT(first_declaration, !Catch::Matchers::ContainsSubstring("mcp__docs__lookup"));
    const auto prompt = payload.find("Now the docs.");
    const auto update = payload.find("Use these definitions and namespace instructions with `functions.exec`.");
    const auto removal = payload.find("- Tool: tools.grep_search");
    REQUIRE(prompt != std::string::npos);
    REQUIRE(update != std::string::npos);
    REQUIRE(removal != std::string::npos);
    CHECK(prompt < update);
    CHECK(update < removal);
    CHECK_THAT(payload, Catch::Matchers::ContainsSubstring("## Namespace: functions\\n### `mcp__docs__lookup`"));
    // An unchanged tool is not declared again.
    CHECK_THAT(payload.substr(update), !Catch::Matchers::ContainsSubstring("### `read`"));

    // Without a confirmed record the request declares its tools as before.
    req.tool_declarations_replayed = false;
    CHECK_THAT(protocol.serialize(req), !Catch::Matchers::ContainsSubstring("## Namespace: functions"));
}

TEST_CASE("Responses Lite declares a changed direct tool in an additional_tools item",
          "[openai][responses][codex][serializer][tool-declarations]") {
    // codex-rs incremental_tools: the hint, then only the changed tools.
    CodexResponsesProtocol protocol;
    const Tool read{.function = {.name = "read", .description = "Read a file."}};
    const Tool lookup{.function = {.name = "lookup", .description = "Look up docs."}};
    ChatRequest req = code_mode_request();
    req.catalog_wire_protocol = "responses_lite";
    req.catalog_tool_mode = CatalogToolMode::Direct;
    req.tools = {read};
    req.tool_declarations_replayed = true;
    req.messages.front().tool_declarations = {.baseline = true, .declared = {read}};
    req.messages.push_back(Message{.role = "assistant", .content = "Read."});
    req.messages.push_back(Message{.role = "user", .content = "Look it up."});
    req.messages.back().tool_declarations = {.removed = {"read"}, .declared = {lookup}};
    const std::string payload = protocol.serialize(req);
    const auto hint = payload.find("This is an incremental tools update.");
    REQUIRE(hint != std::string::npos);
    const auto declared = payload.find(R"("type":"additional_tools")", hint);
    REQUIRE(declared != std::string::npos);
    CHECK(payload.find(R"("name":"lookup")", declared) != std::string::npos);
    CHECK_THAT(payload, Catch::Matchers::ContainsSubstring(
        "The following tools are no longer available. Do not call them:\\n- functions.read"));
}

TEST_CASE("Responses Lite declares a changed namespaced tool without an empty functions namespace",
          "[openai][responses][codex][serializer][exec][tool-declarations]") {
    // The endpoint refuses a namespace with no tool in it ("input[N].tools[0].tools:
    // empty array. Expected an array with minimum length 1"): a model switch that
    // only redefines web_run declares the web namespace alone (codex-rs
    // incremental_tools: "declarations require a member").
    CodexResponsesProtocol protocol;
    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    const Tool read{.function = {.name = "read", .description = "Read a file."}};
    const Tool web_before{.function = {.name = "web_run", .description = "Search the web, at length.",
                                       .input_schema = R"({"type":"object","properties":{}})",
                                       .verbatim_input_schema = true}};
    const Tool web_after{.function = {.name = "web_run", .description = "Search the web.",
                                      .input_schema = R"({"type":"object","properties":{}})",
                                      .verbatim_input_schema = true}};
    ChatRequest req = code_mode_request();
    req.catalog_wire_protocol = "responses_lite";
    req.tools = {read, web_before};
    req.tool_declarations_replayed = true;
    req.messages.front().tool_declarations = {.baseline = true, .declared = {read, web_before}};
    req.messages.push_back(Message{.role = "assistant", .content = "Read."});
    req.messages.push_back(Message{.role = "user", .content = "Commit and push"});
    req.messages.back().tool_declarations = {.removed = {"web_run"}, .declared = {web_after}};

    // Every `additional_tools` item of a request: the first declaration at
    // its front, then the update that follows the message which recorded the
    // change.
    const auto declarations = [&](simdjson::dom::array input) {
        std::vector<simdjson::dom::element> items;
        for (auto item : input) {
            std::string_view type;
            std::ignore = item["type"].get(type);
            if (type == "additional_tools") items.push_back(item);
        }
        return items;
    };

    simdjson::dom::array input;
    REQUIRE(parser.parse(simdjson::padded_string(protocol.serialize(req))).get(doc) == simdjson::SUCCESS);
    REQUIRE(doc["input"].get(input) == simdjson::SUCCESS);
    const auto declared = declarations(input);
    REQUIRE(declared.size() == 2);
    simdjson::dom::array first;
    REQUIRE(declared.front()["tools"].get(first) == simdjson::SUCCESS);
    REQUIRE(first.size() == 2);
    CHECK(std::string_view(first.at(0)["name"]) == "functions");
    CHECK(std::string_view(first.at(1)["name"]) == "web");
    simdjson::dom::array update;
    REQUIRE(declared.back()["tools"].get(update) == simdjson::SUCCESS);
    REQUIRE(update.size() == 1);
    CHECK(std::string_view(update.at(0)["name"]) == "web");
    simdjson::dom::array members;
    REQUIRE(update.at(0)["tools"].get(members) == simdjson::SUCCESS);
    CHECK(tool_names(members) == std::vector<std::string>{"function/run"});

    // With a direct tool declared as well, the functions namespace comes first.
    req.messages.back().tool_declarations.declared.push_back(
        Tool{.function = {.name = "send_message_to_user_async", .description = "Send a message."}});
    REQUIRE(parser.parse(simdjson::padded_string(protocol.serialize(req))).get(doc) == simdjson::SUCCESS);
    REQUIRE(doc["input"].get(input) == simdjson::SUCCESS);
    const auto both = declarations(input);
    REQUIRE(both.size() == 2);
    REQUIRE(both.back()["tools"].get(update) == simdjson::SUCCESS);
    REQUIRE(update.size() == 2);
    CHECK(std::string_view(update.at(0)["name"]) == "functions");
    CHECK(std::string_view(update.at(1)["name"]) == "web");
}

#endif

TEST_CASE("An exec call is parsed as a custom call and replayed with its output",
          "[openai][responses][parser][exec]") {
    OpenAIResponsesProtocol protocol;
    const auto parsed = protocol.parse_event(
        R"json({"type":"response.output_item.done","item":{"type":"custom_tool_call","call_id":"call_9","name":"exec","input":"text(\"hi\")"}})json");
    REQUIRE(parsed.chunks.size() == 1);
    REQUIRE(parsed.chunks[0].tools.size() == 1);
    const ToolCall call = parsed.chunks[0].tools[0];
    CHECK(call.type == "custom");
    CHECK(call.id == "call_9");
    CHECK(call.function.name == "exec");
    CHECK(call.function.arguments == R"json({"source":"text(\"hi\")"})json");

    // The provisional snapshot is not a call yet.
    CHECK(protocol.parse_event(
        R"({"type":"response.output_item.added","item":{"type":"custom_tool_call","call_id":"call_9","name":"exec","input":""}})")
              .chunks.empty());

    ChatRequest req = code_mode_request();
    req.messages.push_back(Message{.role = "assistant", .tool_calls = {call}});
    req.messages.push_back(Message{
        .role = "tool",
        .content = "Script completed\nWall time 0.1 seconds\nOutput:\nhi",
        .name = "exec",
        .tool_call_id = "call_9",
    });
    const auto payload = protocol.serialize(req);
    CHECK_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"json({"type":"custom_tool_call","call_id":"call_9","name":"exec","input":"text(\"hi\")"})json"));
    CHECK_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"({"type":"custom_tool_call_output","call_id":"call_9","output":"Script completed\nWall time 0.1 seconds\nOutput:\nhi"})"));
    CHECK_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("type":"function_call_output","call_id":"call_9")"));
}

TEST_CASE("Another vendor's Responses endpoint gets a custom call back as a function call",
          "[openai][responses][serializer][exec][regression]") {
    // A Codex session switched to Grok failed with xAI 422: invalid
    // "custom_tool_call" item: missing field `id`.
    ChatRequest req;
    req.model = "grok-4.7";
    req.messages.push_back(Message{.role = "user", .content = "go"});
    req.messages.push_back(Message{
        .role = "assistant",
        .tool_calls = {ToolCall{.id = "call_9", .type = "custom",
                                .function = {.name = "exec", .arguments = R"({"source":"go"})"}}},
    });
    req.messages.push_back(
        Message{.role = "tool", .content = "done", .name = "exec", .tool_call_id = "call_9"});

    const auto vendor = OpenAIResponsesProtocol{}.serialize(req);
    CHECK_THAT(vendor, Catch::Matchers::ContainsSubstring(
        R"({"type":"function_call","call_id":"call_9","name":"exec","arguments":"{\"source\":\"go\"}"})"));
    CHECK_THAT(vendor, Catch::Matchers::ContainsSubstring(
        R"({"type":"function_call_output","call_id":"call_9","output":"done"})"));
    CHECK_FALSE(vendor.contains("custom_tool_call"));

    const auto openai = OfficialOpenAIResponsesProtocol(true).serialize(req);
    CHECK_THAT(openai, Catch::Matchers::ContainsSubstring(
        R"({"type":"custom_tool_call","call_id":"call_9","name":"exec","input":"go"})"));
    CHECK_THAT(openai, Catch::Matchers::ContainsSubstring(
        R"({"type":"custom_tool_call_output","call_id":"call_9","output":"done"})"));
}

#ifdef FILO_ENABLE_JAVASCRIPT
TEST_CASE("A script model asks the user through Codex's request_user_input",
          "[openai][responses][serializer][exec]") {
    OpenAIResponsesProtocol protocol;
    ChatRequest req = code_mode_request();
    req.tools.push_back(Tool{.function = {.name = "AskUserQuestion", .description = "Ask."}});
    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    REQUIRE(parser.parse(simdjson::padded_string(protocol.serialize(req))).get(doc) == simdjson::SUCCESS);
    simdjson::dom::array tools;
    REQUIRE(doc["tools"].get(tools) == simdjson::SUCCESS);
    // Beside exec, never inside a script.
    CHECK(tool_names(tools)
          == std::vector<std::string>{"custom/exec", "function/wait", "function/request_user_input"});
    CHECK_THAT(std::string(std::string_view(tools.at(0)["description"])),
               !Catch::Matchers::ContainsSubstring("AskUserQuestion"));

    // The call runs as AskUserQuestion and replays under the wire name.
    const auto parsed = protocol.parse_event(
        R"json({"type":"response.output_item.done","item":{"type":"function_call","call_id":"call_q","name":"request_user_input","arguments":"{\"questions\":[]}"}})json");
    REQUIRE(parsed.chunks.size() == 1);
    REQUIRE(parsed.chunks[0].tools.size() == 1);
    const ToolCall call = parsed.chunks[0].tools[0];
    CHECK(call.function.name == "AskUserQuestion");
    req.messages.push_back(Message{.role = "assistant", .tool_calls = {call}});
    req.messages.push_back(Message{
        .role = "tool", .content = R"({"answers":{}})", .name = "AskUserQuestion",
        .tool_call_id = "call_q"});
    const auto payload = protocol.serialize(req);
    CHECK_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("type":"function_call","call_id":"call_q","name":"request_user_input")"));

    // The async user tools stay beside exec too.
    req.tools.push_back(Tool{.function = core::tools::send_message_to_user_async_definition()});
    REQUIRE(parser.parse(simdjson::padded_string(protocol.serialize(req))).get(doc) == simdjson::SUCCESS);
    REQUIRE(doc["tools"].get(tools) == simdjson::SUCCESS);
    CHECK(tool_names(tools) == std::vector<std::string>{
        "custom/exec", "function/wait", "function/request_user_input",
        "function/send_message_to_user_async"});
    CHECK_THAT(std::string(std::string_view(tools.at(0)["description"])),
               !Catch::Matchers::ContainsSubstring("send_message_to_user_async"));
    req.tools.pop_back();

    // A model with direct tools keeps Filo's name.
    req.catalog_tool_mode = CatalogToolMode::Direct;
    const auto direct = protocol.serialize(req);
    CHECK_THAT(direct, Catch::Matchers::ContainsSubstring(
        R"("type":"function_call","call_id":"call_q","name":"AskUserQuestion")"));
    CHECK_THAT(direct, !Catch::Matchers::ContainsSubstring("request_user_input"));
}

TEST_CASE("A script model reads the time and waits through Codex's clock namespace",
          "[openai][responses][serializer][exec][clock]") {
    OpenAIResponsesProtocol protocol;
    ChatRequest req = code_mode_request();
    req.tools.push_back(Tool{.function = {.name = "get_current_time", .description = "Time."}});
    req.tools.push_back(Tool{.function = core::tools::sleep_definition()});
    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    REQUIRE(parser.parse(simdjson::padded_string(protocol.serialize(req))).get(doc) == simdjson::SUCCESS);
    simdjson::dom::array tools;
    REQUIRE(doc["tools"].get(tools) == simdjson::SUCCESS);
    // codex-rs current_time.rs / sleep.rs: a `clock` namespace beside exec.
    CHECK(tool_names(tools) == std::vector<std::string>{"custom/exec", "function/wait", "namespace/clock"});
    const auto clock = tools.at(2);
    CHECK(std::string_view(clock["description"]) == "Tools for reading and waiting on time.");
    CHECK(std::string_view(clock["tools"].at(0)["name"]) == "curr_time");
    CHECK(std::string_view(clock["tools"].at(1)["name"]) == "sleep");
    // A script still reads the time under Filo's name; the wait is never scripted.
    const std::string exec_description(std::string_view(tools.at(0)["description"]));
    CHECK_THAT(exec_description, Catch::Matchers::ContainsSubstring("get_current_time"));
    CHECK_THAT(exec_description, !Catch::Matchers::ContainsSubstring("sleep("));

    // A call in the namespace runs as Filo's tool and replays as the model made it.
    for (const auto* item : {
             R"json({"type":"function_call","call_id":"call_t","namespace":"clock","name":"curr_time","arguments":"{}"})json",
             R"json({"type":"function_call","call_id":"call_t","name":"clock.curr_time","arguments":"{}"})json"}) {
        CAPTURE(item);
        const auto parsed = protocol.parse_event(
            std::string(R"({"type":"response.output_item.done","item":)") + item + "}");
        REQUIRE(parsed.chunks.size() == 1);
        REQUIRE(parsed.chunks[0].tools.size() == 1);
        CHECK(parsed.chunks[0].tools[0].function.name == "get_current_time");
    }
    ToolCall wait;
    wait.id = "call_s";
    wait.function.name = "sleep";
    wait.function.arguments = R"({"duration_ms":1000})";
    req.messages.push_back(Message{.role = "assistant", .tool_calls = {wait}});
    req.messages.push_back(Message{.role = "tool", .content = "Sleep completed.", .tool_call_id = "call_s"});
    CHECK_THAT(protocol.serialize(req), Catch::Matchers::ContainsSubstring(
        R"("type":"function_call","call_id":"call_s","name":"sleep","namespace":"clock")"));

    // Responses Lite declares the namespace beside `functions`.
    req.catalog_wire_protocol = "responses_lite";
    CodexResponsesProtocol codex;
    REQUIRE(parser.parse(simdjson::padded_string(codex.serialize(req))).get(doc) == simdjson::SUCCESS);
    simdjson::dom::array input;
    REQUIRE(doc["input"].get(input) == simdjson::SUCCESS);
    const auto declared = (*input.begin())["tools"];
    CHECK(std::string_view(declared.at(0)["name"]) == "functions");
    CHECK(std::string_view(declared.at(1)["name"]) == "clock");
}

TEST_CASE("A script model searches through Codex's web namespace",
          "[openai][responses][serializer][exec][web-run]") {
    OpenAIResponsesProtocol protocol;
    ChatRequest req = code_mode_request();
    const auto web_run = core::tools::web_run_definition("gpt-6.3-astra", false);
    req.tools.push_back(Tool{.function = web_run});
    // The backend accepts web.run only as configured: the schema goes out
    // byte for byte, in codex-rs JsonSchema key order (type first).
    CHECK_THAT(protocol.serialize(req), Catch::Matchers::ContainsSubstring(
        R"("name":"run","description":")"));
    CHECK_THAT(protocol.serialize(req), Catch::Matchers::ContainsSubstring(
        std::string(R"("strict":false,"parameters":)") + web_run.input_schema + "}"));
    CHECK(web_run.input_schema.starts_with(R"({"type":"object","properties":{"click":{"type":"array",)"));
    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    REQUIRE(parser.parse(simdjson::padded_string(protocol.serialize(req))).get(doc) == simdjson::SUCCESS);
    simdjson::dom::array tools;
    REQUIRE(doc["tools"].get(tools) == simdjson::SUCCESS);
    // codex-rs ext/web-search tool.rs: `run` in the `web` namespace.
    CHECK(tool_names(tools) == std::vector<std::string>{"custom/exec", "function/wait", "namespace/web"});
    const auto web = tools.at(2);
    CHECK(std::string_view(web["description"]) == "Tools in the web namespace.");
    CHECK(std::string_view(web["tools"].at(0)["name"]) == "run");
    CHECK_FALSE(bool(web["tools"].at(0)["strict"]));

    const auto parsed = protocol.parse_event(
        R"({"type":"response.output_item.done","item":{"type":"function_call","call_id":"call_w",)"
        R"("namespace":"web","name":"run","arguments":"{\"search_query\":[{\"q\":\"x\"}]}"}})");
    REQUIRE(parsed.chunks.size() == 1);
    REQUIRE(parsed.chunks[0].tools.size() == 1);
    CHECK(parsed.chunks[0].tools[0].function.name == "web_run");
}
#endif

// ── ChatGPT plan credits ────────────────────────────────────────────────────

TEST_CASE("The Codex rate card matches OpenAI's published credits per million tokens",
          "[codex][credits]") {
    using core::llm::PlanCreditRates;
    using core::llm::codex_standard_credit_rates;
    // learn.chatgpt.com/docs/pricing "Token rates", read 2026-12-02.
    CHECK(codex_standard_credit_rates("gpt-6.2-astra") == PlanCreditRates{200, 10, 1000});
    CHECK(codex_standard_credit_rates("gpt-6.2-sol") == PlanCreditRates{50, 2.5, 250});
    CHECK(codex_standard_credit_rates("gpt-6.1-sol") == PlanCreditRates{50, 2.5, 250});
    CHECK(codex_standard_credit_rates("gpt-6.1-terra") == PlanCreditRates{25, 1.25, 125});
    CHECK(codex_standard_credit_rates("gpt-6-astra") == PlanCreditRates{250, 25, 1250});
    CHECK(codex_standard_credit_rates("gpt-6-sol") == PlanCreditRates{50, 5, 250});
    CHECK(codex_standard_credit_rates("gpt-6-luna") == PlanCreditRates{2.5, 0.25, 12.5});
    CHECK(codex_standard_credit_rates("gpt-5.6-sol") == PlanCreditRates{100, 10, 500});
    CHECK(codex_standard_credit_rates("gpt-5.6-terra") == PlanCreditRates{50, 5, 300});
    CHECK(codex_standard_credit_rates("gpt-5.6-luna") == PlanCreditRates{5, 0.5, 30});
    // Not on the card: no guess, not even for a near name.
    CHECK_FALSE(codex_standard_credit_rates("gpt-6.2-sol-mini").has_value());
    CHECK_FALSE(codex_standard_credit_rates("claude-opus-5-5").has_value());

    // "Speed multipliers", Fast, included usage column.
    using core::llm::codex_included_usage_multiplier;
    CHECK(codex_included_usage_multiplier("gpt-6.2-sol", "") == 1.0);
    CHECK(codex_included_usage_multiplier("gpt-6.2-astra", "priority") == 2.0);
    CHECK(codex_included_usage_multiplier("gpt-6.1-terra", "priority") == 2.5);
    CHECK(codex_included_usage_multiplier("gpt-6-luna", "priority") == 2.5);
    // Unpublished pairs: no figure rather than a wrong one.
    CHECK_FALSE(codex_included_usage_multiplier("gpt-5.6-sol", "priority").has_value());
    CHECK_FALSE(codex_included_usage_multiplier("gpt-6.2-sol", "flex").has_value());
    CHECK(core::llm::codex_credit_rates("gpt-6.2-sol", "priority") == PlanCreditRates{100, 5, 500});
}

TEST_CASE("Plan credits follow the tier a Codex request is sent at",
          "[codex][credits]") {
    using core::llm::PlanCreditRates;
    using core::llm::protocols::codex_service_tier;
    // GPT-6.2's bundled deployment offers Fast without making it the default.
    CHECK(codex_service_tier("gpt-6.2-sol", "", nullptr).empty());
    CHECK(codex_service_tier("gpt-6.2-sol", "priority", nullptr) == "priority");
    // A live card that makes Fast the default.
    core::llm::ModelInfo fast_default;
    fast_default.service_tiers = std::vector<std::string>{"priority"};
    fast_default.default_service_tier = "priority";
    CHECK(codex_service_tier("gpt-6.2-sol", "", &fast_default) == "priority");
    // A tier the live card does not offer is not sent.
    core::llm::ModelInfo standard_only;
    standard_only.service_tiers = std::vector<std::string>{};
    CHECK(codex_service_tier("gpt-6.2-sol", "priority", &standard_only).empty());

    // The rates are priced only for the ChatGPT Codex backend.
    const core::llm::ProviderMetadata chatgpt{
        .provider_name = "openai-credits-test",
        .base_url = std::string(core::llm::openai_endpoint::kChatGptCodexBaseUrl) + "/"};
    CHECK(core::llm::plan_credit_rates(chatgpt, "", "gpt-6.2-sol") == PlanCreditRates{50, 2.5, 250});
    CHECK(core::llm::plan_credit_rates(chatgpt, "priority", "gpt-6.2-sol")
          == PlanCreditRates{100, 5, 500});
    const core::llm::ProviderMetadata api_key{
        .provider_name = "openai-credits-test",
        .base_url = std::string(core::llm::openai_endpoint::kPublicApiBaseUrl)};
    CHECK_FALSE(core::llm::plan_credit_rates(api_key, "", "gpt-6.2-sol").has_value());
}

namespace {

/// A RIFF/WAVE file of @p seconds of 8 kHz mono 8-bit silence.
[[nodiscard]] std::string make_wav_bytes(std::uint32_t seconds) {
    const std::uint32_t rate = 8000;
    const std::uint32_t data_size = rate * seconds;
    std::string bytes;
    const auto u32 = [&](std::uint32_t value) {
        for (int shift = 0; shift < 32; shift += 8) bytes.push_back(static_cast<char>(value >> shift));
    };
    const auto u16 = [&](std::uint16_t value) {
        bytes.push_back(static_cast<char>(value));
        bytes.push_back(static_cast<char>(value >> 8));
    };
    bytes += "RIFF";
    u32(36 + data_size);
    bytes += "WAVEfmt ";
    u32(16);
    u16(1);      // PCM
    u16(1);      // mono
    u32(rate);   // sample rate
    u32(rate);   // byte rate
    u16(1);      // block align
    u16(8);      // bits per sample
    bytes += "data";
    u32(data_size);
    bytes.append(data_size, '\x80');
    return bytes;
}

struct AudioDir {
    std::filesystem::path root;
    AudioDir() {
        root = std::filesystem::temp_directory_path()
            / std::format("filo-audio-{}", std::chrono::steady_clock::now().time_since_epoch().count());
        std::filesystem::create_directories(root);
    }
    ~AudioDir() { std::error_code ec; std::filesystem::remove_all(root, ec); }
    [[nodiscard]] std::filesystem::path write(std::string_view name, std::string_view bytes) const {
        const auto path = root / name;
        std::ofstream(path, std::ios::binary | std::ios::trunc) << bytes;
        return path;
    }
    /// A file of @p size bytes that takes no disk space.
    [[nodiscard]] std::filesystem::path sparse(std::string_view name, std::uintmax_t size) const {
        const auto path = write(name, "");
        std::filesystem::resize_file(path, size);
        return path;
    }
};

[[nodiscard]] ChatRequest audio_request(std::vector<ContentPart> parts) {
    ChatRequest req;
    req.model = "gpt-6.3-astra";
    req.messages.push_back(Message{.role = "user", .content_parts = std::move(parts)});
    return req;
}

} // namespace

TEST_CASE("OpenAIResponsesProtocol - a local recording is framed as codex-rs frames it",
          "[openai][responses][serializer][audio]") {
    AudioDir dir;
    const auto clip = dir.write("call.wav", "RIFF-clip");
    const auto memo = dir.write("memo.mp3", "ID3-memo");

    const auto req = audio_request({
        ContentPart::make_text("What is said?"),
        ContentPart::make_audio(clip.string(), "audio/wav"),
        ContentPart::make_audio(memo.string()),
    });
    const std::string expected = std::format(
        R"({{"type":"input_text","text":"What is said?"}},)"
        R"({{"type":"input_text","text":"<audio name=[Audio #1] path=\"{}\">"}},)"
        R"({{"type":"input_audio","audio_url":"data:audio/wav;base64,{}"}},)"
        R"({{"type":"input_text","text":"</audio>"}},)"
        R"({{"type":"input_text","text":"<audio name=[Audio #2] path=\"{}\">"}},)"
        R"({{"type":"input_audio","audio_url":"data:audio/mpeg;base64,{}"}},)"
        R"({{"type":"input_text","text":"</audio>"}})",
        clip.string(), core::utils::Base64::encode("RIFF-clip"),
        memo.string(), core::utils::Base64::encode("ID3-memo"));

    OpenAIResponsesProtocol protocol;
    CHECK_THAT(protocol.serialize(req), Catch::Matchers::ContainsSubstring(expected));
    CodexResponsesProtocol codex;
    CHECK_THAT(codex.serialize(req), Catch::Matchers::ContainsSubstring(expected));
}

TEST_CASE("OpenAIResponsesProtocol - an inline recording is sent without tags",
          "[openai][responses][serializer][audio]") {
    const auto req = audio_request({
        ContentPart::make_audio_url("data:audio/x-wav;base64,UklGRg=="),
    });
    const std::string payload = OpenAIResponsesProtocol{}.serialize(req);
    CHECK_THAT(payload, Catch::Matchers::ContainsSubstring(
                            R"({"type":"input_audio","audio_url":"data:audio/wav;base64,UklGRg=="})"));
    CHECK_THAT(payload, !Catch::Matchers::ContainsSubstring("<audio"));
}

TEST_CASE("OpenAIResponsesProtocol - recordings the API would refuse become notes",
          "[openai][responses][serializer][audio]") {
    AudioDir dir;

    SECTION("a missing file") {
        const auto payload = OpenAIResponsesProtocol{}.serialize(
            audio_request({ContentPart::make_audio((dir.root / "gone.wav").string())}));
        CHECK_THAT(payload, Catch::Matchers::ContainsSubstring("[Attached audio unavailable: "));
        CHECK_THAT(payload, !Catch::Matchers::ContainsSubstring("input_audio"));
    }
    SECTION("a format the API does not decode") {
        const auto flac = dir.write("song.flac", "fLaC");
        const auto payload = OpenAIResponsesProtocol{}.serialize(
            audio_request({ContentPart::make_audio(flac.string(), "audio/flac")}));
        CHECK_THAT(payload, Catch::Matchers::ContainsSubstring(std::string(kUnsupportedAudioFormatPlaceholder)));
        CHECK_THAT(payload, !Catch::Matchers::ContainsSubstring("input_audio"));
    }
    SECTION("a recording over 50 MB") {
        const auto big = dir.sparse("long.wav", kMaxLocalAudioBytes + 1);
        const auto payload = OpenAIResponsesProtocol{}.serialize(
            audio_request({ContentPart::make_audio(big.string())}));
        CHECK_THAT(payload, Catch::Matchers::ContainsSubstring(std::string(kAudioTooLargePlaceholder)));
        CHECK_THAT(payload, !Catch::Matchers::ContainsSubstring("input_audio"));
        CHECK_THAT(payload, !Catch::Matchers::ContainsSubstring("<audio"));
    }
    SECTION("recordings over the 64 MiB a request carries: the newest keep the room") {
        const std::uintmax_t size = 33ULL * 1024 * 1024;
        const auto old_clip = dir.sparse("old.wav", size);
        const auto new_clip = dir.sparse("new.wav", size);
        ChatRequest req = audio_request({ContentPart::make_audio(old_clip.string())});
        req.messages.push_back(Message{.role = "assistant", .content = "Heard it."});
        req.messages.push_back(Message{
            .role = "user", .content_parts = {ContentPart::make_audio(new_clip.string())}});

        const auto payload = OpenAIResponsesProtocol{}.serialize(req);
        CHECK_THAT(payload, Catch::Matchers::ContainsSubstring(audio_request_limit_note(kMaxRequestAudioBytes)));
        CHECK_THAT(payload, !Catch::Matchers::ContainsSubstring("old.wav"));
        CHECK_THAT(payload, Catch::Matchers::ContainsSubstring("new.wav"));
        const auto refused = payload.find(audio_request_limit_note(kMaxRequestAudioBytes));
        const auto sent = payload.find(R"("type":"input_audio")");
        REQUIRE(sent != std::string::npos);
        CHECK(refused < sent);
    }
}

TEST_CASE("Chat Completions without an audio policy sends a recording as a note",
          "[openai][serializer][audio]") {
    AudioDir dir;
    const auto clip = dir.write("call.wav", "RIFF-clip");
    auto req = audio_request({ContentPart::make_text("Listen"), ContentPart::make_audio(clip.string())});
    req.model = "gpt-4o";
    const auto payload = Serializer::serialize(req);
    CHECK_THAT(payload, Catch::Matchers::ContainsSubstring("you do not support audio input"));
    CHECK_THAT(payload, !Catch::Matchers::ContainsSubstring("audio_url"));
    CHECK_THAT(payload, !Catch::Matchers::ContainsSubstring("input_audio"));
}

TEST_CASE("Audio parts cost tokens by their length", "[audio][context]") {
    AudioDir dir;
    const auto wav = dir.write("short.wav", make_wav_bytes(3));
    std::ifstream input(wav, std::ios::binary);
    const auto seconds = wav_duration_seconds(input);
    REQUIRE(seconds.has_value());
    CHECK(*seconds == Catch::Approx(3.0));

    CHECK(estimated_audio_tokens(ContentPart::make_audio(wav.string())) == 30);
    // An inline WAV is read from its header too.
    const auto inline_wav = ContentPart::make_audio_url(
        make_data_url("audio/wav", core::utils::Base64::encode(make_wav_bytes(2))));
    CHECK(estimated_audio_tokens(inline_wav) == 20);
    // A length Filo cannot read reserves the 20 minutes one recording may last.
    const auto mp3 = dir.write("memo.mp3", "ID3-memo");
    CHECK(estimated_audio_tokens(ContentPart::make_audio(mp3.string())) == 12'000);
    CHECK(estimated_audio_tokens(ContentPart::make_audio((dir.root / "gone.wav").string()))
          == 12'000);
}

TEST_CASE("Audio input is a capability catalogs advertise", "[audio][llm][model-catalog]") {
    CHECK(model_capability_from_string("audio_input") == ModelCapability::AudioInput);
    CHECK(model_capability_from_string("audio") == ModelCapability::AudioInput);

    CodexModelCatalogProvider provider;
    const auto result = provider.parse_models_response(R"JSON({"models":[
        {"slug":"gpt-6.3-astra","visibility":"list","input_modalities":["text","image","audio"]},
        {"slug":"gpt-6.2-sol","visibility":"list","input_modalities":["text","image"]}
    ]})JSON");
    REQUIRE(result.ok());
    REQUIRE(result.models.size() == 2);
    CHECK(result.models[0].supports(ModelCapability::AudioInput));
    CHECK_FALSE(result.models[1].supports(ModelCapability::AudioInput));
}

TEST_CASE("Historical recordings degrade to text for a model without audio input",
          "[audio][multimodal]") {
    ChatRequest req = audio_request({
        ContentPart::make_text("Listen to "),
        ContentPart::make_audio("/tmp/old.wav", "audio/wav"),
    });
    req.messages.push_back(Message{.role = "assistant", .content = "Done."});
    req.messages.push_back(Message{
        .role = "user", .content_parts = {ContentPart::make_audio("/tmp/new.wav", "audio/wav")}});

    auto keep = req;
    degrade_historical_media_inputs(keep, {.images = true, .videos = true, .audio = false});
    CHECK(message_has_audio_input(keep.messages[0]));

    degrade_historical_media_inputs(req, {.images = false, .videos = false, .audio = true});
    CHECK(req.messages[0].content == "Listen to [Attached audio: /tmp/old.wav]");
    CHECK_FALSE(message_has_audio_input(req.messages[0]));
    CHECK(message_has_audio_input(req.messages[2]));  // The turn being asked keeps its recording.
    CHECK(request_has_audio_input(req));
}

namespace {

using Catch::Matchers::ContainsSubstring;

/// A request whose tool calls returned media: `a` an image, `b` a recording,
/// `c` (a custom call) an image, `d` text only.
[[nodiscard]] ChatRequest tool_media_request() {
    ChatRequest req;
    req.model = "gpt-6.3-astra";
    req.messages.push_back(Message{.role = "user", .content = "look"});
    Message calls{.role = "assistant"};
    calls.tool_calls = {
        ToolCall{.id = "a", .function = {.name = "read", .arguments = "{}"}},
        ToolCall{.id = "b", .function = {.name = "listen", .arguments = "{}"}},
        ToolCall{.id = "c", .type = "custom", .function = {.name = "apply_patch", .arguments = "x"}},
        ToolCall{.id = "d", .function = {.name = "read", .arguments = "{}"}},
    };
    req.messages.push_back(std::move(calls));
    Message a{.role = "tool", .content = "image read", .name = "read", .tool_call_id = "a"};
    a.content_parts.push_back(ContentPart::make_image_url("data:image/png;base64,iVBORw0KGgo="));
    req.messages.push_back(std::move(a));
    Message b{.role = "tool", .content = "clip", .name = "listen", .tool_call_id = "b"};
    b.content_parts.push_back(ContentPart::make_audio_url("data:audio/wav;base64,UklGRg=="));
    req.messages.push_back(std::move(b));
    Message c{.role = "tool", .content = "patched", .name = "apply_patch", .tool_call_id = "c"};
    c.content_parts.push_back(ContentPart::make_image_url("data:image/png;base64,iVBORw0KGgo="));
    req.messages.push_back(std::move(c));
    req.messages.push_back(
        Message{.role = "tool", .content = "plain", .name = "read", .tool_call_id = "d"});
    return req;
}

} // namespace

TEST_CASE("OpenAI Responses backends carry tool media inside the tool output",
          "[openai][responses][serializer][tool-media][audio]") {
    // codex-rs FunctionCallOutputPayload: text alone is a string, media an
    // array of content items.
    OfficialOpenAIResponsesProtocol api(true);
    CodexResponsesProtocol codex;
    CHECK(api.tool_result_media() == ToolResultMediaPlacement::native);
    CHECK(codex.tool_result_media() == ToolResultMediaPlacement::native);

    auto req = tool_media_request();
    fit_tool_result_media(req, api.tool_result_media());
    REQUIRE(req.messages.size() == 6); // nothing moved into a user message
    const auto body = api.serialize(req);
    CHECK_THAT(body, ContainsSubstring(
        R"({"type":"function_call_output","call_id":"a","output":[{"type":"input_text","text":"image read"},{"type":"input_image","image_url":"data:image/png;base64,iVBORw0KGgo="}]})"));
    CHECK_THAT(body, ContainsSubstring(
        R"({"type":"function_call_output","call_id":"b","output":[{"type":"input_text","text":"clip"},{"type":"input_audio","audio_url":"data:audio/wav;base64,UklGRg=="}]})"));
    CHECK_THAT(body, ContainsSubstring(
        R"({"type":"custom_tool_call_output","call_id":"c","output":[{"type":"input_text","text":"patched"},{"type":"input_image","image_url":"data:image/png;base64,iVBORw0KGgo="}]})"));
    CHECK_THAT(body, ContainsSubstring(
        R"({"type":"function_call_output","call_id":"d","output":"plain"})"));
    CHECK_FALSE(body.contains("returned by tool call"));

    auto codex_req = tool_media_request();
    fit_tool_result_media(codex_req, codex.tool_result_media());
    codex.prepare_request(codex_req);
    // The ChatGPT backend's items also carry an id, ahead of the type.
    CHECK_THAT(codex.serialize(codex_req), ContainsSubstring(
        R"("type":"function_call_output","call_id":"b","output":[{"type":"input_text","text":"clip"},{"type":"input_audio","audio_url":"data:audio/wav;base64,UklGRg=="}]})"));
}

TEST_CASE("Tool-output audio counts toward the request's audio limit",
          "[openai][responses][serializer][tool-media][audio]") {
    OfficialOpenAIResponsesProtocol api(true);
    auto req = tool_media_request();
    // An unsupported recording format is refused in the tool output too.
    req.messages[3].content_parts[0] = ContentPart::make_audio_url("data:audio/flac;base64,ZkxhQw==");
    const auto body = api.serialize(req);
    CHECK_THAT(body, ContainsSubstring(
        std::string(R"({"type":"function_call_output","call_id":"b","output":[{"type":"input_text","text":"clip"},{"type":"input_text","text":")")
        + std::string(kUnsupportedAudioFormatPlaceholder) + R"("}]})"));
}

TEST_CASE("Responses-compatible vendors keep tool media in a follow-up user message",
          "[openai][responses][tool-media]") {
    CHECK(OpenAIResponsesProtocol{}.tool_result_media() == ToolResultMediaPlacement::follow_up_user);
    CHECK(GrokResponsesProtocol{}.tool_result_media() == ToolResultMediaPlacement::follow_up_user);
    CHECK(DashScopeResponsesProtocol{}.tool_result_media() == ToolResultMediaPlacement::follow_up_user);

    GrokResponsesProtocol grok;
    auto req = tool_media_request();
    req.model = "grok-4.6";
    fit_tool_result_media(req, grok.tool_result_media());
    const auto body = grok.serialize(req);
    CHECK_THAT(body, ContainsSubstring(R"({"type":"function_call_output","call_id":"a","output":"image read"})"));
    CHECK_FALSE(body.contains(R"("output":[)"));
    CHECK_THAT(body, ContainsSubstring("returned by tool call a (read)"));
}
