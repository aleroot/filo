#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "core/auth/AuthenticationManager.hpp"
#include "core/config/ConfigManager.hpp"
#include "core/llm/LLMProvider.hpp"
#include "core/llm/ProviderFactory.hpp"
#include "core/llm/Models.hpp"
#include "core/llm/MistralUsageClient.hpp"
#include "core/llm/protocols/OpenAIProtocol.hpp"
#include "core/llm/protocols/MistralProtocol.hpp"
#include "core/version/Version.hpp"

#include <algorithm>
#include <chrono>
#include <cpr/cpr.h>
#include <memory>

using namespace core::llm;
using namespace core::llm::protocols;

// ─────────────────────────────────────────────────────────────────────────────
// ProviderFactory — creates Mistral provider
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("ProviderFactory creates a Mistral provider", "[mistral][factory]") {
    core::config::ProviderConfig config;
    config.model = "codestral-latest";
    auto provider = core::llm::ProviderFactory::create_provider("mistral", config);
    REQUIRE(provider != nullptr);
}

// ─────────────────────────────────────────────────────────────────────────────
// Mistral serialization — Mistral uses Serializer::serialize() (standard OpenAI
// wire format).  These tests confirm the format is correct for the Mistral API.
// ─────────────────────────────────────────────────────────────────────────────

static ChatRequest make_mistral_request(std::string model    = "devstral-small-latest",
                                        std::string user_text = "Hello") {
    ChatRequest req;
    req.model  = std::move(model);
    req.stream = true;
    req.messages.push_back(Message{.role = "user", .content = std::move(user_text)});
    return req;
}

TEST_CASE("Mistral serializer - model serialized correctly", "[mistral][serializer]") {
    REQUIRE_THAT(Serializer::serialize(make_mistral_request("devstral-small-latest")),
                 Catch::Matchers::ContainsSubstring(R"("model":"devstral-small-latest")"));
}

TEST_CASE("Mistral serializer - stream flag serialized", "[mistral][serializer]") {
    auto req   = make_mistral_request();
    req.stream = true;
    REQUIRE_THAT(Serializer::serialize(req),
                 Catch::Matchers::ContainsSubstring(R"("stream":true)"));
}

TEST_CASE("Mistral serializer - user message appears in payload", "[mistral][serializer]") {
    auto payload = Serializer::serialize(make_mistral_request("devstral-small-latest", "Write code"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring("Write code"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("role":"user")"));
}

TEST_CASE("Mistral serializer - system message role preserved", "[mistral][serializer]") {
    ChatRequest req;
    req.model = "devstral-small-latest";
    req.messages.push_back(Message{.role = "system", .content = "Be concise."});
    req.messages.push_back(Message{.role = "user",   .content = "Hi"});
    auto payload = Serializer::serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("role":"system")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring("Be concise."));
}

TEST_CASE("Mistral serializer - temperature included when set", "[mistral][serializer]") {
    auto req        = make_mistral_request();
    req.temperature = 0.3f;
    REQUIRE_THAT(Serializer::serialize(req),
                 Catch::Matchers::ContainsSubstring(R"("temperature")"));
}

TEST_CASE("Mistral serializer - max_tokens included when set", "[mistral][serializer]") {
    auto req       = make_mistral_request();
    req.max_tokens = 2048;
    REQUIRE_THAT(Serializer::serialize(req),
                 Catch::Matchers::ContainsSubstring(R"("max_tokens":2048)"));
}

namespace {

[[nodiscard]] std::string serialized_effort(std::string_view model, std::string_view effort) {
    MistralProtocol protocol;
    auto request = make_mistral_request(std::string(model));
    request.effort = std::string(effort);
    const std::string payload = protocol.serialize(request);
    const auto at = payload.find(R"("reasoning_effort":")");
    if (at == std::string::npos) return "<omitted>";
    const auto begin = at + std::string_view(R"("reasoning_effort":")").size();
    return payload.substr(begin, payload.find('"', begin) - begin);
}

} // namespace

TEST_CASE("Mistral Medium 3.5 takes only none or high, as in Vibe",
          "[mistral][serializer][effort]") {
    MistralProtocol protocol;
    auto high = make_mistral_request("mistral-vibe-cli-latest");
    high.effort = "max";
    high.temperature = 0.2F;
    const auto high_payload = protocol.serialize(high);
    CHECK_THAT(high_payload, Catch::Matchers::ContainsSubstring(R"("reasoning_effort":"high")"));
    CHECK_THAT(high_payload, Catch::Matchers::ContainsSubstring(R"("temperature":1)"));

    CHECK(serialized_effort("mistral-vibe-cli-latest", "low") == "none");
    CHECK(serialized_effort("mistral-medium-3.5", "medium") == "high");
    // xhigh (what `ultrathink` asks for) and ultra must raise, not drop, reasoning.
    CHECK(serialized_effort("mistral-medium-latest", "xhigh") == "high");
    CHECK(serialized_effort("mistral-medium-2604", "ultra") == "high");
    // Off goes out as none to a model known to reason (Vibe's _EFFORT_WIRE).
    CHECK(serialized_effort("mistral-vibe-cli-latest", "off") == "none");
}

TEST_CASE("Mistral Large 4 takes low, medium and high and picks its own sampling",
          "[mistral][serializer][effort]") {
    for (const char* level : {"low", "medium", "high"}) {
        CHECK(serialized_effort("mistral-large-4-0", level) == level);
    }
    CHECK(serialized_effort("mistral-large-4", "max") == "high");
    CHECK(serialized_effort("mistral-large-4-0", "xhigh") == "high");
    // It cannot stop reasoning: off is its lowest level.
    CHECK(serialized_effort("mistral-large-4-0", "off") == "low");
    // Unset is Vibe's default thinking level.
    CHECK(serialized_effort("mistral-large-4-0", "") == "high");

    MistralProtocol protocol;
    auto request = make_mistral_request("mistral-large-4-0");
    request.temperature = 0.2F;
    CHECK_THAT(protocol.serialize(request),
               !Catch::Matchers::ContainsSubstring("temperature"));
}

TEST_CASE("Mistral 5 and served third-party models round to their own levels",
          "[mistral][serializer][effort]") {
    CHECK(serialized_effort("mistral-5-flash", "medium") == "low");
    CHECK(serialized_effort("mistral-5-nano", "xhigh") == "high");
    CHECK(serialized_effort("mistral-flash-5-0", "max") == "max");
    CHECK(serialized_effort("mistral-5-flash", "ultra") == "max");
    CHECK(serialized_effort("mistral-5-flash", "off") == "low");
    CHECK(serialized_effort("zai-glm-5-4", "off") == "low");
    CHECK(serialized_effort("deepseek-v4-1-flash-1017", "xhigh") == "xhigh");
    CHECK(serialized_effort("deepseek-v4-1-flash-1017", "off") == "none");
    // A route prefix is not part of the model's name.
    CHECK(serialized_effort("mistral/mistral-large-4-0", "medium") == "medium");
}

TEST_CASE("Mistral models without reasoning get no effort",
          "[mistral][serializer][effort]") {
    for (const char* model : {"codestral-latest", "mistral-large-2512", "ministral-8b-2512"}) {
        INFO(model);
        CHECK(serialized_effort(model, "high") == "<omitted>");
    }
}

TEST_CASE("Mistral requests keep the model's per-request image count",
          "[mistral][serializer][images]") {
    MistralProtocol protocol;
    const auto with_images = [](std::string model, int count) {
        ChatRequest request = make_mistral_request(std::move(model));
        for (int i = 0; i < count; ++i) {
            request.messages.back().content_parts.push_back(ContentPart::make_image_url(
                "data:image/png;base64,aW1hZ2U" + std::to_string(i)));
        }
        return request;
    };
    const auto image_parts = [](const std::string& payload) {
        std::size_t count = 0;
        for (auto at = payload.find(R"("type":"image_url")"); at != std::string::npos;
             at = payload.find(R"("type":"image_url")", at + 1)) {
            ++count;
        }
        return count;
    };

    const std::string medium = protocol.serialize(with_images("mistral-medium-3.5", 10));
    CHECK(image_parts(medium) == 8);
    CHECK_THAT(medium, Catch::Matchers::ContainsSubstring("provider image limit"));
    // The newest images are the ones kept.
    CHECK_THAT(medium, Catch::Matchers::ContainsSubstring("aW1hZ2U9"));
    CHECK_THAT(medium, !Catch::Matchers::ContainsSubstring("aW1hZ2U0\""));

    CHECK(image_parts(protocol.serialize(with_images("mistral-large-4-0", 10))) == 10);
    // A model Filo does not know gets the count every Mistral model takes.
    CHECK(image_parts(protocol.serialize(with_images("pixtral-next", 10))) == 8);
}

TEST_CASE("Mistral tool results carry their images on the tool message",
          "[mistral][serializer][images]") {
    CHECK(MistralProtocol{}.tool_result_media() == ToolResultMediaPlacement::native);

    MistralProtocol protocol;
    ChatRequest request = make_mistral_request("mistral-large-4-0");
    request.messages.push_back(Message{
        .role = "assistant",
        .tool_calls = {{.id = "abc123XYZ", .function = {.name = "read", .arguments = "{}"}}},
    });
    Message result{.role = "tool", .content = "screenshot.png", .name = "read",
                   .tool_call_id = "abc123XYZ"};
    result.content_parts.push_back(
        ContentPart::make_image_url("data:image/png;base64,aW1hZ2U="));
    request.messages.push_back(std::move(result));

    const std::string payload = protocol.serialize(request);
    const auto tool = payload.find(R"("role":"tool")");
    REQUIRE(tool != std::string::npos);
    CHECK(payload.find(R"("type":"image_url")", tool) != std::string::npos);
}

TEST_CASE("Mistral serializer - tool definition uses OpenAI parameters format",
          "[mistral][serializer][tools]") {
    auto req = make_mistral_request();
    Tool t;
    t.function.name        = "run_code";
    t.function.description = "Execute code";
    core::tools::ToolParameter p;
    p.name     = "code";
    p.type     = "string";
    p.required = true;
    t.function.parameters.push_back(p);
    req.tools.push_back(t);
    auto payload = Serializer::serialize(req);
    // Mistral follows OpenAI format: "parameters" not "input_schema"
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("parameters")"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring("input_schema"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("required":["code"])"));
}

// ─────────────────────────────────────────────────────────────────────────────
// Mistral SSE parsing — Mistral uses the same SSE wire format as OpenAI.
// parse_openai_sse_chunk is the shared parser for both providers.
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("Mistral SSE - text content extracted via OpenAI parser", "[mistral][sse]") {
    // The Mistral streaming API returns the same SSE format as OpenAI.
    auto [content, tools, reasoning, finish_reason] = parse_openai_sse_chunk(
        R"({"choices":[{"delta":{"content":"Hello from Mistral"},"index":0}]})");
    REQUIRE(content == "Hello from Mistral");
    REQUIRE(tools.empty());
}

TEST_CASE("Mistral SSE - Vibe thinking and text blocks are preserved",
          "[mistral][sse][thinking]") {
    MistralProtocol protocol;
    const auto result = protocol.parse_event(
        "data: "
        R"({"choices":[{"delta":{"content":[{"type":"thinking","thinking":[{"type":"text","text":"reason"}]},{"type":"text","text":"answer"}]},"index":0}]})"
        "\n\n");

    REQUIRE(result.chunks.size() == 1);
    CHECK(result.chunks[0].reasoning_content == "reason");
    CHECK(result.chunks[0].reasoning_protocol == "mistral");
    CHECK(result.chunks[0].content == "answer");
}

TEST_CASE("Mistral SSE - direct reasoning content is preserved",
          "[mistral][sse][thinking]") {
    MistralProtocol protocol;
    const auto result = protocol.parse_event(
        "data: "
        R"({"choices":[{"delta":{"reasoning_content":"reason","content":"answer"},"index":0}]})"
        "\n\n");

    REQUIRE(result.chunks.size() == 1);
    CHECK(result.chunks[0].reasoning_content == "reason");
    CHECK(result.chunks[0].reasoning_protocol == "mistral");
    CHECK(result.chunks[0].content == "answer");
}

TEST_CASE("Mistral SSE - tool call extracted via OpenAI parser", "[mistral][sse][tools]") {
    auto [content, tools, reasoning, finish_reason] = parse_openai_sse_chunk(
        R"({"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_m1","type":"function","function":{"name":"search","arguments":""}}]},"index":0}]})");
    REQUIRE(tools.size() == 1);
    REQUIRE(tools[0].id   == "call_m1");
    REQUIRE(tools[0].function.name == "search");
}

TEST_CASE("Mistral SSE - finish_reason chunk is ignored", "[mistral][sse]") {
    auto [content, tools, reasoning, finish_reason] = parse_openai_sse_chunk(
        R"({"choices":[{"delta":{},"finish_reason":"stop","index":0}]})");
    REQUIRE(content.empty());
    REQUIRE(tools.empty());
}

TEST_CASE("Mistral protocol defaults reasoning models to Vibe high effort",
          "[mistral][serializer][effort]") {
    MistralProtocol protocol;
    const auto payload = protocol.serialize(
        make_mistral_request("mistral-vibe-cli-latest"));
    REQUIRE_THAT(payload,
                 Catch::Matchers::ContainsSubstring(R"("reasoning_effort":"high")"));
    REQUIRE_THAT(payload,
                 Catch::Matchers::ContainsSubstring(R"("temperature":1)"));
    REQUIRE_THAT(payload,
                 Catch::Matchers::ContainsSubstring(
                     R"("stream_options":{"include_usage":true})"));
}

TEST_CASE("Mistral protocol replays thinking as typed content blocks",
          "[mistral][serializer][thinking]") {
    MistralProtocol protocol;
    ChatRequest req;
    req.model = "mistral-vibe-cli-latest";
    req.effort = "high";
    req.messages.push_back(Message{
        .role = "assistant",
        .content = "answer",
        .reasoning_content = "reason",
        .reasoning_protocol = "mistral",
    });

    const auto payload = protocol.serialize(req);
    REQUIRE_THAT(payload,
                 Catch::Matchers::ContainsSubstring(R"("type":"thinking")"));
    REQUIRE_THAT(payload,
                 Catch::Matchers::ContainsSubstring(R"("text":"reason")"));
    REQUIRE_THAT(payload,
                 Catch::Matchers::ContainsSubstring(R"("type":"text")"));
    REQUIRE_THAT(payload,
                 Catch::Matchers::ContainsSubstring(R"("text":"answer")"));
    REQUIRE_THAT(payload,
                 !Catch::Matchers::ContainsSubstring("reasoning_content"));
}

TEST_CASE("Mistral protocol omits an empty text chunk when replaying reasoning",
          "[mistral][serializer][thinking]") {
    MistralProtocol protocol;
    ChatRequest req;
    req.model = "mistral-vibe-cli-latest";
    req.effort = "high";
    req.messages.push_back(Message{
        .role = "assistant",
        .reasoning_content = "Let me think step by step.",
        .reasoning_protocol = "mistral",
    });

    const auto payload = protocol.serialize(req);
    REQUIRE_THAT(
        payload,
        Catch::Matchers::ContainsSubstring(
            R"("content":[{"type":"thinking","thinking":[{"type":"text","text":"Let me think step by step."}]}])"));
}

TEST_CASE("Mistral protocol replays thinking to any model known to reason",
          "[mistral][serializer][thinking]") {
    MistralProtocol protocol;
    ChatRequest req;
    req.model = "mistral-vibe-cli-latest";
    req.effort = "off";
    req.messages.push_back(Message{
        .role = "assistant",
        .content = "answer",
        .reasoning_content = "earlier",
        .reasoning_protocol = "mistral",
    });
    // Vibe's takes_reasoning_input: the model reasons, whatever this turn's effort.
    REQUIRE_THAT(protocol.serialize(req),
                 Catch::Matchers::ContainsSubstring(R"("type":"thinking")"));

    // A model without reasoning rejects reasoning input.
    req.model = "mistral-large-2512";
    const auto payload = protocol.serialize(req);
    REQUIRE_THAT(payload,
                 !Catch::Matchers::ContainsSubstring(R"("type":"thinking")"));
    REQUIRE_THAT(payload,
                 Catch::Matchers::ContainsSubstring(R"("content":"answer")"));
}

TEST_CASE("Mistral protocol uses Vibe-length stream timeouts",
          "[mistral][timeout]") {
    MistralProtocol protocol;
    const auto timeouts = protocol.stream_timeouts();
    CHECK(timeouts.response_start == std::chrono::seconds(180));
    CHECK(timeouts.inactivity == std::chrono::seconds(720));
}

TEST_CASE("Mistral protocol stamps a Filo User-Agent",
          "[mistral][headers]") {
    MistralProtocol protocol;
    const auto headers = protocol.build_headers({});
    REQUIRE(headers.contains("User-Agent"));
    REQUIRE_THAT(headers.at("User-Agent"),
                 Catch::Matchers::ContainsSubstring(
                     std::string(core::version::user_agent)));
}

TEST_CASE("Mistral protocol formats subscription auth errors",
          "[mistral][errors]") {
    MistralProtocol protocol;
    const cpr::Header headers;
    const protocols::HttpResponse unauthorized{401, "{}", headers};
    REQUIRE_THAT(protocol.format_error_message(unauthorized),
                 Catch::Matchers::ContainsSubstring("filo --auth mistral"));
    REQUIRE_THAT(protocol.format_error_message(unauthorized),
                 Catch::Matchers::ContainsSubstring("MISTRAL_API_KEY"));

    const protocols::HttpResponse limited{
        429, R"({"message":"Rate limited"})", headers};
    REQUIRE_THAT(protocol.format_error_message(limited),
                 Catch::Matchers::ContainsSubstring("Rate limited"));
}

TEST_CASE("filo --auth mistral is a first-class login",
          "[mistral][auth]") {
    const auto providers =
        core::auth::AuthenticationManager::create_with_defaults("/tmp")
            .available_login_providers();
    REQUIRE(std::ranges::find(providers, std::string("mistral")) != providers.end());
    REQUIRE(std::ranges::find(providers, std::string("mistral-api")) != providers.end());
}

TEST_CASE("Mistral account sessions send the tenant the gateway needs",
          "[mistral][auth][headers]") {
    MistralProtocol protocol;
    core::auth::AuthInfo account;
    account.headers["Authorization"] = "Bearer id-token";
    account.properties = {{"oauth", "1"}, {"organization_id", "org-1"}, {"workspace_id", "ws-1"}};
    const cpr::Header headers = protocol.build_headers(account);
    CHECK(headers.at("x-external-organization-id") == "org-1");
    CHECK(headers.at("x-external-workspace-id") == "ws-1");
    CHECK(headers.at("Authorization") == "Bearer id-token");

    // An API key carries no tenant, and none comes from elsewhere.
    core::auth::AuthInfo key;
    key.headers["Authorization"] = "Bearer key";
    key.properties = {{"organization_id", "org-1"}};
    const cpr::Header key_headers = protocol.build_headers(key);
    CHECK_FALSE(key_headers.contains("x-external-organization-id"));
    CHECK_FALSE(key_headers.contains("x-external-workspace-id"));
}

// ─────────────────────────────────────────────────────────────────────────────
// Vibe plan usage — /v1/billing/subscription + /v1/billing/budget
// ─────────────────────────────────────────────────────────────────────────────

namespace {

constexpr std::string_view kProSubscription =
    R"({"plan_name":"INDIVIDUAL","vibe_payg_enabled":false})";
constexpr std::string_view kBudget = R"({"vibe_budget":{
    "usage_percentage":42.7,"included":true,"reset_at":"2027-01-01T00:00:00Z",
    "payg_enabled":null,"windows":[
        {"name":"week","usage_percentage":100,"resets_at":"2026-12-28T09:00:00Z"},
        {"name":"day","usage_percentage":3},
        {"name":"week"}]}})";

} // namespace

TEST_CASE("Mistral billing becomes the Vibe plan's month and week",
          "[mistral][usage]") {
    const auto info = parse_mistral_billing(kProSubscription, kBudget);
    REQUIRE(info);
    CHECK(info->subscription.tier_label == "Mistral Vibe Pro");
    REQUIRE(info->usage_windows.size() == 2);
    CHECK(info->usage_windows[0].label == "30d");
    CHECK(info->usage_windows[0].utilization == Catch::Approx(0.427F));
    CHECK(info->usage_windows[0].resets_at == 1798761600);
    CHECK(info->subscription_ends_at == 1798761600);
    // Only the week is shown; a malformed window is dropped alone.
    CHECK(info->usage_windows[1].label == "7d");
    CHECK(info->usage_windows[1].resets_at == 1798448400);
    // A spent week pauses Vibe Code unless pay-as-you-go covers it.
    CHECK(info->is_rate_limited);
    CHECK_FALSE(info->subscription.limit_reached_reason.empty());
}

TEST_CASE("Mistral pay-as-you-go keeps a spent plan usable", "[mistral][usage]") {
    const auto info = parse_mistral_billing(
        R"({"plan_name":"MAX","vibe_payg_enabled":true})", kBudget);
    REQUIRE(info);
    CHECK(info->subscription.tier_label == "Mistral Vibe Max");
    CHECK_FALSE(info->is_rate_limited);
    CHECK_THAT(info->subscription.notice, Catch::Matchers::ContainsSubstring("Pay-as-you-go"));
}

TEST_CASE("Mistral billing without a Vibe allowance shows only the plan",
          "[mistral][usage]") {
    // No allowance (`included` false, or an old Billing's zero initial_budget).
    for (const std::string_view budget : {
             R"({"vibe_budget":{"usage_percentage":0,"included":false}})",
             R"({"vibe_budget":{"usage_percentage":0,"initial_budget":0}})",
             R"({"vibe_budget":null})", ""}) {
        INFO(budget);
        const auto info = parse_mistral_billing(R"({"plan_name":"Scale"})", budget);
        REQUIRE(info);
        CHECK(info->subscription.tier_label == "Mistral Vibe Scale");
        CHECK(info->usage_windows.empty());
    }
    // An old Billing's positive initial_budget still means an allowance.
    const auto legacy = parse_mistral_billing(
        "", R"({"vibe_budget":{"usage_percentage":10,"initial_budget":20}})");
    REQUIRE(legacy);
    CHECK(legacy->usage_windows.size() == 1);
    // A 403 on both (a member without the permission) is no reading at all.
    CHECK_FALSE(parse_mistral_billing("", ""));
    CHECK_FALSE(parse_mistral_billing("not json", "{}"));
}

TEST_CASE("Mistral reads the plan only on its own API with a credential",
          "[mistral][usage]") {
    int reads = 0;
    const auto usage = make_mistral_usage_source([&](std::string_view, const cpr::Header&) {
        ++reads;
        return parse_mistral_billing(kProSubscription, kBudget);
    });
    constexpr std::string_view kApi = "https://api.mistral.ai/v1/";
    const cpr::Header key{{"Authorization", "Bearer token"}};

    MistralProtocol protocol(usage);
    CHECK(protocol.refresh_rate_limit(kApi, key, {}) == QuotaReading::Read);
    CHECK(protocol.last_rate_limit().usage_windows.size() == 2);
    // A clone shares the source, never a reading, so the account is not read again.
    const auto clone = protocol.clone();
    CHECK(clone->last_rate_limit().usage_windows.empty());
    CHECK(clone->refresh_rate_limit(kApi, key, {}) == QuotaReading::Read);
    CHECK(reads == 1);

    CHECK(protocol.refresh_rate_limit("https://relay.example/v1", key, {})
          == QuotaReading::Unavailable);
    CHECK(protocol.refresh_rate_limit(kApi, {}, {}) == QuotaReading::Unavailable);
    CHECK(reads == 1);

    // The reading started with a request lands beside the response's own state.
    ChatRequest request = make_mistral_request("mistral-large-4-0");
    cpr::Header headers = key;
    MistralProtocol fresh(usage);
    fresh.prepare_headers(headers, request, kApi);
    fresh.on_response(HttpResponse{429, "{}", {{"retry-after", "7"}}});
    fresh.enrich_rate_limit(kApi, headers, HttpResponse{429, "{}", {}});
    CHECK(fresh.last_rate_limit().retry_after == 7);
    CHECK(fresh.last_rate_limit().usage_windows.size() == 2);
    CHECK(fresh.last_rate_limit().subscription.tier_label == "Mistral Vibe Pro");

    // A refresh after the plan resets stops reporting the limit.
    bool spent = true;
    MistralProtocol resetting(make_cached_account_usage_source(
        [](std::string_view, const cpr::Header&) { return true; },
        [&](std::string_view, const cpr::Header&) {
            return parse_mistral_billing(
                kProSubscription,
                spent ? kBudget : R"({"vibe_budget":{"usage_percentage":1,"included":true}})");
        },
        std::chrono::seconds(0)));
    CHECK(resetting.refresh_rate_limit(kApi, key, {}) == QuotaReading::Read);
    CHECK(resetting.last_rate_limit().is_rate_limited);
    spent = false;
    CHECK(resetting.refresh_rate_limit(kApi, key, {}) == QuotaReading::Read);
    CHECK_FALSE(resetting.last_rate_limit().is_rate_limited);

    MistralProtocol failing(make_mistral_usage_source(
        [](std::string_view, const cpr::Header&) { return std::nullopt; }));
    CHECK(failing.refresh_rate_limit(kApi, key, {}) == QuotaReading::Failed);
}
