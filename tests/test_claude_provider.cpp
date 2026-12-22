#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "core/llm/protocols/ClaudeProtocol.hpp"
#include "core/llm/ClaudeModelTraits.hpp"
#include "core/llm/ClaudeBilling.hpp"
#include "core/llm/ClaudeCodeClient.hpp"
#include "core/utils/Uuid.hpp"
#include "core/utils/Gzip.hpp"
#include "core/llm/ProviderFactory.hpp"
#include "core/config/ConfigManager.hpp"
#include "core/llm/Models.hpp"
#include "core/llm/LLMProvider.hpp"
#include "core/tools/Tool.hpp"

#include <simdjson.h>

#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <tuple>
#include <utility>

using namespace core::llm;
using namespace core::llm::protocols;

namespace {

std::filesystem::path make_temp_image_file(std::string_view filename = "filo-claude-image.png") {
    const auto path = std::filesystem::temp_directory_path() / filename;
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << "fake-image";
    return path;
}

class RateLimitSnapshotProbe final : public LLMProvider {
public:
    void stream_response(const ChatRequest&,
                         std::function<void(const StreamChunk&)>) override {}

    void publish(const RateLimitInfo& info) {
        set_last_rate_limit_info(info);
    }
};

void require_valid_json(std::string_view payload) {
    simdjson::dom::parser parser;
    simdjson::padded_string json{std::string(payload)};
    simdjson::dom::element document;
    REQUIRE(parser.parse(json).get(document) == simdjson::SUCCESS);
}

} // namespace

// ─────────────────────────────────────────────────────────────────────────────
// Helpers
// ─────────────────────────────────────────────────────────────────────────────

static ChatRequest make_simple_request(std::string model    = "claude-sonnet-4-6",
                                       std::string user_text = "Hello") {
    ChatRequest req;
    req.model  = std::move(model);
    req.stream = true;
    req.messages.push_back(Message{.role = "user", .content = std::move(user_text)});
    return req;
}

namespace {

[[nodiscard]] std::string join_betas(const std::vector<std::string_view>& betas) {
    std::string out;
    for (const auto beta : betas) {
        if (!out.empty()) out += ',';
        out += beta;
    }
    return out;
}

[[nodiscard]] std::string gunzip(std::string_view bytes) {
    auto text = core::utils::gzip::decompress(bytes);
    REQUIRE(text.has_value());
    return *text;
}

/// Sets or clears environment variables for one scope and restores them.
class ScopedEnv {
public:
    ScopedEnv(std::initializer_list<std::pair<const char*, const char*>> values) {
        for (const auto& [name, value] : values) {
            const char* old = std::getenv(name);
            saved_.emplace_back(name, old ? std::optional<std::string>(old) : std::nullopt);
            if (value) ::setenv(name, value, 1);
            else ::unsetenv(name);
        }
    }
    ~ScopedEnv() {
        for (const auto& [name, value] : saved_) {
            if (value) ::setenv(name.c_str(), value->c_str(), 1);
            else ::unsetenv(name.c_str());
        }
    }
private:
    std::vector<std::pair<std::string, std::optional<std::string>>> saved_;
};

constexpr std::string_view kPerTurnMainBetas =
    "claude-code-20250219,oauth-2025-04-20,interleaved-thinking-2025-05-14,"
    "context-management-2025-06-27,prompt-caching-scope-2026-01-05,per-turn-control-2026-07-01,"
    "mid-conversation-tool-changes-2026-07-01,tool-provenance-2026-10-26,thinking-token-count-2026-05-13,"
    "advanced-tool-use-2025-11-20,"
    "mid-conversation-system-clear-at-2026-08-21,effort-2025-11-24,thinking-binding-controls-2026-08-01,"
    "thinking-display-updates-2026-08-18,extended-cache-ttl-2025-04-11,cache-diagnosis-2026-04-07";
const std::string kPerTurnToollessBetas = [] {
    std::string betas(kPerTurnMainBetas);
    const std::string_view tools_beta = "advanced-tool-use-2025-11-20,";
    betas.erase(betas.find(tools_beta), tools_beta.size());
    return betas;
}();

} // namespace

TEST_CASE("Anthropic serializer replaces malformed tool input with an object",
          "[claude][serializer][tool-call][regression]") {
    for (const auto* arguments : {"{\"path\":", "[]", "not json"}) {
        CAPTURE(arguments);
        auto request = make_simple_request();
        request.messages.clear();
        request.messages.push_back(Message{
            .role = "assistant",
            .tool_calls = {ToolCall{
                .id = "call_bad_args",
                .function = {
                    .name = "edit",
                    .arguments = arguments,
                },
            }},
        });

        const std::string payload = ClaudeSerializer::serialize(request);
        require_valid_json(payload);
        simdjson::dom::parser parser;
        const auto document = parser.parse(payload);
        simdjson::dom::object input;
        REQUIRE(document["messages"].at(0)["content"].at(0)["input"]
                    .get_object().get(input) == simdjson::SUCCESS);
        CHECK(input.size() == 0);
    }
}

TEST_CASE("Fable 5.1 requests pair binding controls with current client headers",
          "[claude][fable51][serializer][headers]") {
    for (const auto* model : {"claude-fable-5-1", "fable-5-1", "fable-5-1[1m]"}) {
        for (const auto* effort : {"", "low", "medium", "high", "xhigh", "max", "off"}) {
            CAPTURE(model, effort);
            ClaudeProtocol protocol({.enabled = true, .budget_tokens = 5000});
            auto request = make_simple_request(model);
            request.effort = effort;
            protocol.prepare_request(request);
            REQUIRE(request.model == "claude-fable-5-1");
            const auto payload = protocol.serialize(request);
            simdjson::dom::parser parser;
            const auto doc = parser.parse(payload);
            REQUIRE(doc["max_tokens"].get_int64().value() == 128000);
            REQUIRE(doc["thinking"]["type"].get_string().value() == "adaptive");
            REQUIRE(doc["thinking"]["block_binding"]["prefix_mismatch_behavior"].get_string().value()
                    == "drop_block");
            REQUIRE(doc["thinking"]["budget_tokens"].error() == simdjson::NO_SUCH_FIELD);
            REQUIRE(doc["tool_choice"].error() == simdjson::NO_SUCH_FIELD);

            core::auth::AuthInfo auth;
            auth.properties["oauth"] = "1";
            auth.headers["Authorization"] = "Bearer test-token";
            auth.headers["anthropic-beta"] = "custom-beta,thinking-binding-controls-2026-08-01";
            const auto headers = protocol.build_headers(auth);
            // Claude Code carries attribution only in the body's first system block.
            CHECK_FALSE(headers.contains("x-anthropic-billing-header"));
            CHECK(headers.at("x-claude-code-request-class") == "main");
            CHECK_THAT(payload, Catch::Matchers::ContainsSubstring("x-anthropic-billing-header: cc_version=2.1.353."));
            CHECK(headers.at("Authorization") == "Bearer test-token");
            const auto& beta = headers.at("anthropic-beta");
            const auto binding = std::string(claude::kThinkingBindingBeta);
            REQUIRE(beta.find(binding) != std::string::npos);
            CHECK(beta.find(binding, beta.find(binding) + binding.size()) == std::string::npos);
            CHECK_THAT(beta, Catch::Matchers::ContainsSubstring("oauth-2025-04-20"));
            CHECK_THAT(beta, Catch::Matchers::ContainsSubstring("custom-beta"));
            CHECK_THAT(beta, Catch::Matchers::ContainsSubstring("per-turn-control-2026-07-01"));
        }
    }
}

TEST_CASE("Fable 5.1 binding controls do not leak to other models",
          "[claude][fable51][headers][serializer]") {
    ClaudeProtocol protocol;
    auto request = make_simple_request("fable");
    protocol.prepare_request(request);
    // A later Fable point release (5.10) deliberately inherits the binding; see
    // "Anthropic wire policy comes from metadata, not from the model name".
    for (const auto* model : {"claude-fable-5", "claude-sonnet-4-6", "claude-opus-5",
                              "claude-mythos-5-1", "custom-model"}) {
        CAPTURE(model);
        request.model = model;
        protocol.prepare_request(request);
        CHECK(request.model == model);
        CHECK_THAT(protocol.serialize(request), !Catch::Matchers::ContainsSubstring("block_binding"));
        // Claude Code's per-model list difference is per-turn-control, not the binding beta.
        CHECK_THAT(protocol.build_headers({}).at("anthropic-beta"),
                   !Catch::Matchers::ContainsSubstring("per-turn-control-2026-07-01"));
    }
}

TEST_CASE("A Claude retry keeps the request-scoped beta headers",
          "[claude][headers][retry]") {
    // HttpLLMProvider resends the payload serialized for the first attempt and
    // rebuilds only the headers, so the betas that payload depends on must
    // survive reset_attempt_state(). Losing the binding beta made the API
    // reject `thinking.block_binding` with a 400 on every transport retry.
    ClaudeProtocol protocol;
    auto request = make_simple_request("claude-opus-5-5[1m]");
    protocol.prepare_request(request);
    REQUIRE_THAT(protocol.serialize(request), Catch::Matchers::ContainsSubstring("block_binding"));
    const auto before = protocol.build_headers({}).at("anthropic-beta");
    REQUIRE_THAT(before, Catch::Matchers::ContainsSubstring(std::string(claude::kThinkingBindingBeta)));
    REQUIRE_THAT(before, Catch::Matchers::ContainsSubstring("context-1m"));

    protocol.reset_attempt_state();
    CHECK(protocol.build_headers({}).at("anthropic-beta") == before);

    protocol.reset_state();
    CHECK_THAT(protocol.build_headers({}).at("anthropic-beta"),
               !Catch::Matchers::ContainsSubstring("context-1m"));
}

TEST_CASE("Fable 5.1 preserves empty signed thinking when history is edited",
          "[claude][fable51][serializer][sse]") {
    AnthropicSSEParser parser;
    parser.process_event("content_block_start",
        R"({"index":0,"content_block":{"type":"thinking","thinking":""}})");
    parser.process_event("content_block_delta",
        R"({"index":0,"delta":{"type":"signature_delta","signature":"opaque-signature"}})");
    auto block = parser.process_event("content_block_stop", R"({"index":0})");
    REQUIRE(block.continuation_items.size() == 1);

    auto request = make_simple_request("claude-fable-5-1");
    request.messages.push_back(Message{.role = "assistant", .content = "Ready.",
                                      .continuation_items = block.continuation_items});
    request.messages.push_back(Message{.role = "user", .content = "Continue."});
    // A new goal/system prompt or a semantic edit must not cause Filo to forge
    // or discard signed blocks. The server validates them with drop_block.
    request.messages.insert(request.messages.begin(), Message{.role = "system", .content = "Updated goal."});
    request.messages[1].content = "Edited earlier turn.";
    const auto payload = ClaudeSerializer::serialize(request);
    simdjson::dom::parser json;
    const auto doc = json.parse(payload);
    CHECK(doc["messages"].at(1)["content"].at(0)["thinking"].get_string().value().empty());
    CHECK(doc["messages"].at(1)["content"].at(0)["signature"].get_string().value() == "opaque-signature");
    CHECK(doc["thinking"]["block_binding"]["prefix_mismatch_behavior"].get_string().value() == "drop_block");
}

TEST_CASE("Anthropic reports dropped reasoning without losing streamed usage",
          "[claude][fable51][sse]") {
    AnthropicSSEParser parser;
    const auto result = parser.process_event("message_start", R"({
        "input_transformations":[
            {"type":"thinking_dropped","reason":"prefix_binding_mismatch","path":"messages.1.content.0"},
            {"type":"thinking_dropped","reason":"model_binding_mismatch","path":"messages.3.content.0"},
            {"type":"future_transform","reason":"prefix_binding_mismatch"}],
        "message":{"usage":{"input_tokens":12,"cache_read_input_tokens":20}}})");
    CHECK(result.stream_started);
    CHECK(result.prefix_binding_mismatches == 1);
    CHECK(result.model_binding_mismatches == 1);
    CHECK(result.input_tokens == 32);
    CHECK_FALSE(result.stream_error);
}

TEST_CASE("A response that did not match its schema is discarded whole",
          "[claude][sse][schema]") {
    AnthropicProtocol protocol;
    const auto event = [&](std::string_view type, std::string_view data) {
        return protocol.parse_event(std::format("event: {}\ndata: {}\n", type, data));
    };
    std::ignore = event("message_start", R"({"type":"message_start","message":{"usage":{"input_tokens":5}}})");
    std::ignore = event("content_block_start",
        R"({"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}})");
    std::ignore = event("content_block_delta",
        R"({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Editing."}})");
    std::ignore = event("content_block_stop", R"({"type":"content_block_stop","index":0})");
    // A strict call that matched streams out; the one after it never closes.
    std::ignore = event("content_block_start",
        R"({"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_1","name":"read","input":{}}})");
    std::ignore = event("content_block_delta",
        R"({"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"path\":\"a\"}"}})");
    std::ignore = event("content_block_stop", R"({"type":"content_block_stop","index":1})");
    std::ignore = event("content_block_start",
        R"({"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"toolu_2","name":"edit","input":{}}})");
    std::ignore = event("message_delta",
        R"({"type":"message_delta","delta":{"stop_reason":"schema_enforcement_failed","stop_details":null},"usage":{"output_tokens":9}})");
    const auto stop = event("message_stop", R"({"type":"message_stop"})");

    REQUIRE(stop.done);
    CHECK(stop.stop_reason == "schema_enforcement_failed");
    CHECK(stop.open_turn == core::llm::OpenTurn::Discarded);
    // The open call is the schema's cut, not an output limit's.
    CHECK_FALSE(stop.incomplete_tool_call);
    CHECK_THAT(stop.open_turn_error, Catch::Matchers::ContainsSubstring("schema_enforcement_failed"));
    for (const auto& chunk : stop.chunks) {
        CHECK(chunk.tools.empty());
        // Nothing of it can be replayed as the assistant's turn.
        for (const auto& item : chunk.continuation_items) CHECK(item.kind != "assistant_content");
    }
}

TEST_CASE("A held reply that did not match its schema releases nothing", "[claude][sse][schema]") {
    AnthropicSSEParser parser;
    parser.hold_until_stop(true);
    parser.process_event("content_block_start",
        R"({"index":0,"content_block":{"type":"tool_use","id":"toolu_1","name":"read","input":{}}})");
    parser.process_event("content_block_delta",
        R"({"index":0,"delta":{"type":"input_json_delta","partial_json":"{\"path\":"}})");
    // Malformed arguments would fail the stream, but the schema stop wins.
    parser.process_event("content_block_stop", R"({"index":0})");
    parser.process_event("message_delta", R"({"delta":{"stop_reason":"schema_enforcement_failed"}})");
    const auto stop = parser.process_event("message_stop", "{}");
    CHECK(stop.done);
    CHECK_FALSE(stop.stream_error);
    CHECK(stop.completed_tools.empty());
    CHECK(stop.continuation_items.empty());
    CHECK_FALSE(stop.incomplete_tool_call);
}

TEST_CASE("Later structured outputs start after Claude 5.5", "[claude][schema]") {
    for (const auto* model : {"claude-opus-5-6", "claude-sonnet-5-6", "opus", "sonnet",
                              "claude-opus-5-6[1m]", "CLAUDE-OPUS-5-6", "claude-opus-6"}) {
        CAPTURE(model);
        CHECK(claude::uses_later_structured_outputs(model));
    }
    for (const auto* model : {"claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5",
                              "claude-fable-5-2", "fable", "claude-mythos-preview",
                              "claude-opus-5", "claude-opus-4-5-20251101",
                              "claude-3-5-sonnet-20241022", "gpt-6.2", ""}) {
        CAPTURE(model);
        CHECK_FALSE(claude::uses_later_structured_outputs(model));
    }
}

static core::tools::ToolParameter make_param(std::string name,
                                                std::string type,
                                                std::string desc,
                                                bool required = true) {
    core::tools::ToolParameter p;
    p.name        = std::move(name);
    p.type        = std::move(type);
    p.description = std::move(desc);
    p.required    = required;
    return p;
}

// ─────────────────────────────────────────────────────────────────────────────
// ClaudeSerializer — basic structure
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("ClaudeSerializer - model is serialized correctly", "[claude][serializer]") {
    auto payload = ClaudeSerializer::serialize(make_simple_request("claude-opus-4-8"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("model":"claude-opus-4-8")"));
}

TEST_CASE("ClaudeSerializer - stream true is included", "[claude][serializer]") {
    auto req = make_simple_request();
    req.stream = true;
    REQUIRE_THAT(ClaudeSerializer::serialize(req), Catch::Matchers::ContainsSubstring(R"("stream":true)"));
}

TEST_CASE("ClaudeSerializer - stream false is included", "[claude][serializer]") {
    auto req = make_simple_request();
    req.stream = false;
    REQUIRE_THAT(ClaudeSerializer::serialize(req), Catch::Matchers::ContainsSubstring(R"("stream":false)"));
}

TEST_CASE("ClaudeSerializer - user message content appears in payload", "[claude][serializer]") {
    auto payload = ClaudeSerializer::serialize(make_simple_request("claude-sonnet-4-6", "Tell me a joke"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring("Tell me a joke"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("role":"user")"));
}

TEST_CASE("ClaudeSerializer - user image content becomes image blocks", "[claude][serializer][vision]") {
    const auto image = make_temp_image_file();

    ChatRequest req;
    req.model = "claude-sonnet-4-6";
    req.messages.push_back(Message{
        .role = "user",
        .content = describe_image_attachment(image.string()),
        .content_parts = {
            ContentPart::make_text("Describe this screenshot."),
            ContentPart::make_image(image.string(), "image/png"),
        },
    });

    const auto payload = ClaudeSerializer::serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("type":"image","source":{"type":"base64","media_type":"image/png")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("type":"text","text":"Describe this screenshot.")"));
}

TEST_CASE("ClaudeSerializer - pinned screenshot data URLs become base64 image blocks",
          "[claude][serializer][vision][regression]") {
    // @-mentions and drag-drop pin the bytes as a data URL and keep the path
    // so a later turn does not depend on the file. Claude's image source is
    // raw base64, not that data URL; dropping it makes the model see only the
    // path and try to Read the PNG as text.
    auto image = ContentPart::make_image(
        "/Users/alessio/Desktop/Screenshot 2026-10-05 at 21.03.51.png",
        "image/png");
    image.url = "data:image/png;base64,cG5nLWJ5dGVz";

    ChatRequest req;
    req.model = "claude-opus-5-5";
    req.messages.push_back(Message{
        .role = "user",
        .content = "Describe this screenshot.",
        .content_parts = {
            ContentPart::make_text("Describe this screenshot."),
            image,
        },
    });

    const auto payload = ClaudeSerializer::serialize(req);
    require_valid_json(payload);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("type":"image","source":{"type":"base64","media_type":"image/png","data":"cG5nLWJ5dGVz"})"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring("data:image/"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring("[Attached image unavailable"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring("Screenshot 2026-10-05"));
}

TEST_CASE("ClaudeSerializer - remote image URLs are not sent as base64 blocks",
          "[claude][serializer][vision]") {
    ChatRequest req;
    req.model = "claude-opus-5-5";
    req.messages.push_back(Message{
        .role = "user",
        .content_parts = {
            ContentPart::make_image_url("https://example.com/shot.png"),
        },
    });

    const auto payload = ClaudeSerializer::serialize(req);
    require_valid_json(payload);
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("type":"image")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring("[Attached image unavailable: https://example.com/shot.png]"));
}

TEST_CASE("ClaudeSerializer enforces the base64 image limit in replayed history",
          "[claude][serializer][vision]") {
    constexpr std::size_t limit = 10 * 1024 * 1024;
    std::size_t encoded_size = limit;
    SECTION("image at the limit is sent") {}
    SECTION("image above the limit is replaced with an explanation") {
        encoded_size += 4;
    }
    auto image = ContentPart::make_image_url(
        "data:image/png;base64," + std::string(encoded_size, 'A'));
    ChatRequest req;
    req.model = "claude-opus-5-5";
    req.messages.push_back(Message{.role = "user", .content_parts = {std::move(image)}});
    req.messages.push_back(Message{.role = "assistant", .content = "Ready."});
    req.messages.push_back(Message{.role = "user", .content = "Continue."});

    const auto payload = ClaudeSerializer::serialize(req);
    require_valid_json(payload);
    const bool has_image = payload.find(R"("type":"image")") != std::string::npos;
    const bool has_explanation = payload.find("Attached image omitted") != std::string::npos;
    CHECK(has_image == (encoded_size == limit));
    CHECK(has_explanation == (encoded_size > limit));
    CHECK_THAT(payload, Catch::Matchers::ContainsSubstring("Continue."));
}

TEST_CASE("ClaudeSerializer - image/jpg is sent as image/jpeg",
          "[claude][serializer][vision]") {
    const auto image = make_temp_image_file("filo-claude-image.jpg");
    ChatRequest req;
    req.model = "claude-opus-5-5";
    req.messages.push_back(Message{
        .role = "user",
        .content_parts = {
            ContentPart::make_image(image.string(), "image/jpg"),
        },
    });

    const auto payload = ClaudeSerializer::serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("media_type":"image/jpeg")"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(
        R"("media_type":"image/jpg")"));
}

TEST_CASE("ClaudeSerializer - max_tokens uses registered model output limit by default", "[claude][serializer]") {
    auto payload = ClaudeSerializer::serialize(make_simple_request("claude-fable-5"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("max_tokens":128000)"));
}

TEST_CASE("ClaudeSerializer - Opus 5 does not fall back to the unknown-model budget",
          "[claude][serializer][regression]") {
    const auto payload =
        ClaudeSerializer::serialize(make_simple_request("claude-opus-5"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("max_tokens":128000)"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("max_tokens":8096)"));
}

TEST_CASE("ClaudeSerializer - Opus 5.5 has the full response budget",
          "[claude][serializer][regression]") {
    auto request = make_simple_request("claude-opus-5-5");
    request.effort = "max";

    const auto payload = ClaudeSerializer::serialize(request);
    simdjson::dom::parser parser;
    const auto document = parser.parse(payload);

    REQUIRE(document["max_tokens"].get_int64().value() == 128'000);
    REQUIRE(document["output_config"]["effort"].get_string().value() == "max");
    REQUIRE(document["thinking"]["type"].get_string().value() == "adaptive");
    REQUIRE(document["thinking"]["display"].get_string().value() == "updates");
    const auto context_management = document["context_management"].value();
    const auto edits = context_management["edits"].value();
    const auto edit = edits.at(0).value();
    REQUIRE(edit["type"].get_string().value() == "clear_thinking_20251015");
    REQUIRE(edit["keep"].get_string().value() == "all");
    REQUIRE(document["thinking"]["block_binding"]["prefix_mismatch_behavior"]
                .get_string().value() == "drop_block");
    REQUIRE(document["thinking"]["budget_tokens"].error() == simdjson::NO_SUCH_FIELD);
}

TEST_CASE("Claude Opus 5.5 follows the always-on adaptive contract",
          "[claude][opus55][serializer][headers]") {
    ClaudeProtocol protocol({.enabled = true, .budget_tokens = 5000});
    for (const auto* model : {"claude-opus-5-5", "opus-5.5", "opus-5-5",
                               "claude-opus-5.5"}) {
        CAPTURE(model);
        auto request = make_simple_request(model);
        request.temperature = 0.2f;
        request.effort = "off";
        protocol.prepare_request(request);
        REQUIRE(request.model == "claude-opus-5-5");

        const auto payload = protocol.serialize(request);
        simdjson::dom::parser parser;
        const auto doc = parser.parse(payload);
        REQUIRE(doc["thinking"]["type"].get_string().value() == "adaptive");
        REQUIRE(doc["thinking"]["display"].get_string().value() == "updates");
        REQUIRE(doc["thinking"]["block_binding"]["prefix_mismatch_behavior"]
                    .get_string().value() == "drop_block");
        REQUIRE(doc["thinking"]["budget_tokens"].error() == simdjson::NO_SUCH_FIELD);
        REQUIRE(doc["output_config"]["effort"].get_string().value() == "low");
        REQUIRE(doc["temperature"].error() == simdjson::NO_SUCH_FIELD);
        REQUIRE(doc["tool_choice"].error() == simdjson::NO_SUCH_FIELD);

        const auto headers = protocol.build_headers({});
        const auto beta = headers.at("anthropic-beta");
        CHECK_THAT(beta, Catch::Matchers::ContainsSubstring(
            std::string(claude::kThinkingBindingBeta)));
        CHECK_THAT(beta, Catch::Matchers::ContainsSubstring("per-turn-control-2026-07-01"));
    }

    // Claude Opus 5 hides reasoning text by default and rejects non-default
    // sampling, so it gets the display opt-in and no temperature.
    auto opus5 = make_simple_request("claude-opus-5");
    opus5.temperature = 0.2f;
    opus5.effort = "high";
    const auto opus5_payload = ClaudeSerializer::serialize(opus5);
    CHECK_THAT(opus5_payload, !Catch::Matchers::ContainsSubstring("block_binding"));
    CHECK_THAT(opus5_payload, Catch::Matchers::ContainsSubstring(
        R"("thinking":{"type":"adaptive","display":"updates"})"));
    CHECK_THAT(opus5_payload, !Catch::Matchers::ContainsSubstring("\"temperature\""));

    // Sonnet 4.6 is a manual-budget generation: no display opt-in, and a
    // configured temperature still goes on the wire.
    auto sonnet46 = make_simple_request("claude-sonnet-4-6");
    sonnet46.temperature = 0.2f;
    const auto sonnet46_payload = ClaudeSerializer::serialize(sonnet46);
    CHECK_THAT(sonnet46_payload, !Catch::Matchers::ContainsSubstring("\"display\""));
    CHECK_THAT(sonnet46_payload, Catch::Matchers::ContainsSubstring("\"temperature\""));
    CHECK(claude_wire_policy("claude-opus-5-5").forced_tool_choice_rejected);
    CHECK_FALSE(claude_wire_policy("claude-opus-5").forced_tool_choice_rejected);
    CHECK(claude_wire_policy("claude-opus-5-5").thinking_always_on);
    CHECK_FALSE(claude_wire_policy("claude-opus-5").thinking_always_on);
}

TEST_CASE("Anthropic wire policy comes from metadata, not from the model name",
          "[claude][wire-policy]") {
    // Aliases and the context suffix resolve to the same card.
    for (const auto* alias : {"claude-opus-5-5", "opus-5-5", "opus-5.5",
                              "claude-opus-5.5", "claude-opus-5-5[1m]"}) {
        CAPTURE(alias);
        const auto policy = claude_wire_policy(alias);
        CHECK(policy.known);
        CHECK(policy.thinking_always_on);
        CHECK(policy.reasoning_text_hidden);
        CHECK(policy.reasoning_bound_to_prefix);
        CHECK(policy.fixed_sampling);
        CHECK(policy.forced_tool_choice_rejected);
        CHECK(policy.rejects_manual_thinking());
        CHECK(policy.adaptive_thinking);
        CHECK(policy.effort.supports(ReasoningCapability::XHighEffort));
        CHECK(policy.effort.supports(ReasoningCapability::MaxEffort));
    }

    // Fable 5.1 shares the bound-thinking wire, reached through its alias.
    const auto fable = claude_wire_policy("fable");
    CHECK(fable.thinking_always_on);
    CHECK(fable.reasoning_bound_to_prefix);

    // Opus 5 is adaptive but keeps forced tool choice and an unbound prefix.
    const auto opus5 = claude_wire_policy("claude-opus-5");
    CHECK(opus5.known);
    CHECK(opus5.reasoning_text_hidden);
    CHECK(opus5.fixed_sampling);
    CHECK_FALSE(opus5.thinking_always_on);
    CHECK_FALSE(opus5.reasoning_bound_to_prefix);
    CHECK_FALSE(opus5.forced_tool_choice_rejected);

    // Manual-budget generations keep sampling and show reasoning by default.
    const auto sonnet46 = claude_wire_policy("claude-sonnet-4-6");
    CHECK(sonnet46.manual_thinking);
    CHECK_FALSE(sonnet46.rejects_manual_thinking());
    CHECK_FALSE(sonnet46.fixed_sampling);
    CHECK_FALSE(sonnet46.reasoning_text_hidden);

    const auto haiku = claude_wire_policy("claude-haiku-4-5");
    CHECK(haiku.known);
    CHECK(haiku.manual_thinking);
    CHECK_FALSE(haiku.effort.supports_effort());

    // Ids with no card fall back to their generation.
    const auto opus47 = claude_wire_policy("claude-opus-4-7");
    CHECK(opus47.known);
    CHECK(opus47.adaptive_thinking);
    CHECK(opus47.fixed_sampling);
    CHECK_FALSE(opus47.reasoning_bound_to_prefix);

    const auto mythos51 = claude_wire_policy("claude-mythos-5-1");
    CHECK(mythos51.known);
    CHECK(mythos51.forced_tool_choice_rejected);
    CHECK_FALSE(mythos51.reasoning_bound_to_prefix);

    // Fable 5.2 has its own entry and 5.1's wire (forced tool choice is a 400).
    const auto fable52 = claude_wire_policy("claude-fable-5-2");
    CHECK(fable52.known);
    CHECK(fable52.thinking_always_on);
    CHECK(fable52.reasoning_bound_to_prefix);
    CHECK(fable52.forced_tool_choice_rejected);
    CHECK(claude_wire_policy("claude-mythos-5-2").forced_tool_choice_rejected);

    // An unlisted point release inherits the newest listed one in its major,
    // never an older generation that happens to be a prefix of its id.
    CHECK(claude_wire_policy("claude-fable-5-10").reasoning_bound_to_prefix);
    CHECK(claude_wire_policy("claude-fable-5-3").forced_tool_choice_rejected);
    CHECK(claude_wire_policy("claude-opus-5-8").forced_tool_choice_rejected);
    CHECK(claude_wire_policy("claude-sonnet-5-7[1m]").thinking_always_on);
    // Opus/Sonnet 5.6 are first-class and think at every effort: `/effort off`
    // maps to `low`, so nothing sends a thinking type that turns reasoning off.
    const auto opus56 = claude_wire_policy("claude-opus-5-6");
    CHECK(opus56.thinking_always_on);
    CHECK(opus56.reasoning_bound_to_prefix);
    CHECK_FALSE(opus56.between_tools_thinking);
    const auto sonnet56 = claude_wire_policy("claude-sonnet-5-6[1m]");
    CHECK(sonnet56.thinking_always_on);
    CHECK(sonnet56.reasoning_bound_to_prefix);
    CHECK_FALSE(sonnet56.between_tools_thinking);
    CHECK_FALSE(sonnet56.disabled_thinking);
    // ...and only upward: an id between two listed versions takes the lower.
    CHECK_FALSE(claude_wire_policy("claude-opus-5-1").forced_tool_choice_rejected);
    CHECK_FALSE(claude_wire_policy("claude-fable-5-0").reasoning_bound_to_prefix);
    // A dated snapshot is its version, not a newer one.
    CHECK_FALSE(claude_wire_policy("claude-opus-5-20260115").forced_tool_choice_rejected);
    CHECK(claude_wire_policy("claude-opus-5-5-20260115").forced_tool_choice_rejected);

    // Unrecognized ids stay permissive so an older deployment keeps working.
    const auto custom = claude_wire_policy("custom-deployment");
    CHECK_FALSE(custom.known);
    CHECK_FALSE(custom.rejects_manual_thinking());
    CHECK_FALSE(custom.effort.supports_effort());

    // A generation Filo has never seen degrades the same way: the request
    // stays valid and the server's own defaults apply.
    const auto future = claude_wire_policy("claude-opus-6");
    CHECK_FALSE(future.known);
    CHECK_FALSE(future.effort.supports_effort());
    CHECK_FALSE(future.fixed_sampling);
    CHECK_FALSE(future.reasoning_bound_to_prefix);

    // The provider's live catalog closes that gap: it reports effort levels
    // and thinking modes, and adaptive-only implies the two constraints every
    // adaptive generation has shared so far.
    ModelReasoningProfile live;
    live.effort = ReasoningCapability::Effort | ReasoningCapability::XHighEffort;
    live.adaptive_thinking = true;
    live.manual_thinking = false;
    live.complete = true;
    const auto live_policy = claude_wire_policy("claude-opus-6", &live);
    CHECK(live_policy.known);
    CHECK(live_policy.effort.supports(ReasoningCapability::XHighEffort));
    CHECK_FALSE(live_policy.effort.supports(ReasoningCapability::MaxEffort));
    CHECK(live_policy.reasoning_text_hidden);
    CHECK(live_policy.fixed_sampling);
    CHECK_FALSE(live_policy.reasoning_bound_to_prefix);
    CHECK_FALSE(live_policy.forced_tool_choice_rejected);
    CHECK_FALSE(live_policy.thinking_always_on);

    // An incomplete catalog report changes nothing.
    ModelReasoningProfile partial = live;
    partial.complete = false;
    CHECK_FALSE(claude_wire_policy("claude-opus-6", &partial).known);

    // Curated constraints still win over inference for a known model, and the
    // live catalog narrows what the card advertised.
    ModelReasoningProfile narrowed;
    narrowed.effort = ReasoningCapabilities{ReasoningCapability::Effort};
    narrowed.adaptive_thinking = true;
    narrowed.manual_thinking = false;
    narrowed.complete = true;
    const auto opus55_live = claude_wire_policy("claude-opus-5-5", &narrowed);
    CHECK_FALSE(opus55_live.effort.supports(ReasoningCapability::XHighEffort));
    CHECK(opus55_live.reasoning_bound_to_prefix);
    CHECK(opus55_live.thinking_always_on);
}

TEST_CASE("Claude requests honor a live catalog for a model Filo has no card for",
          "[claude][serializer][live-catalog]") {
    ModelReasoningProfile live;
    live.effort = ReasoningCapability::Effort | ReasoningCapability::XHighEffort;
    live.adaptive_thinking = true;
    live.manual_thinking = false;
    live.complete = true;

    auto request = make_simple_request("claude-opus-6");
    request.effort = "xhigh";
    request.temperature = 0.2f;
    request.catalog_reasoning = live;

    const auto payload = ClaudeSerializer::serialize(request);
    simdjson::dom::parser parser;
    const auto doc = parser.parse(payload);
    REQUIRE(doc["output_config"]["effort"].get_string().value() == "xhigh");
    REQUIRE(doc["thinking"]["type"].get_string().value() == "adaptive");
    REQUIRE(doc["thinking"]["display"].get_string().value() == "updates");
    REQUIRE(doc["temperature"].error() == simdjson::NO_SUCH_FIELD);
    // Not inferable from a catalog, so an unseen model never gets it.
    REQUIRE(doc["thinking"]["block_binding"].error() == simdjson::NO_SUCH_FIELD);

    // An unadvertised level clamps to the highest the endpoint reports.
    auto clamped = make_simple_request("claude-opus-6");
    clamped.effort = "max";
    clamped.catalog_reasoning = live;
    CHECK_THAT(ClaudeSerializer::serialize(clamped),
               Catch::Matchers::ContainsSubstring(R"("effort":"high")"));

    // Without catalog data the same id stays permissive.
    const auto bare =
        ClaudeSerializer::serialize(make_simple_request("claude-opus-6"));
    CHECK_THAT(bare, !Catch::Matchers::ContainsSubstring("output_config"));
    CHECK_THAT(bare, !Catch::Matchers::ContainsSubstring("\"thinking\""));
}

TEST_CASE("ClaudeSerializer - max_tokens honours explicit value", "[claude][serializer]") {
    auto req = make_simple_request();
    req.max_tokens = 2048;
    REQUIRE_THAT(ClaudeSerializer::serialize(req), Catch::Matchers::ContainsSubstring(R"("max_tokens":2048)"));
}

TEST_CASE("ClaudeSerializer - custom default_max_tokens respected for unknown models", "[claude][serializer]") {
    auto payload = ClaudeSerializer::serialize(make_simple_request("claude-custom-model"), 4096);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("max_tokens":4096)"));
}

TEST_CASE("ClaudeSerializer - automatic prompt caching stays off for simple one-shot requests",
          "[claude][serializer][cache]") {
    const auto payload = ClaudeSerializer::serialize(make_simple_request());
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("cache_control":)"));
}

TEST_CASE("ClaudeSerializer - automatic prompt caching enabled for tool-capable requests",
          "[claude][serializer][cache]") {
    ChatRequest req = make_simple_request();
    Tool t;
    t.function.name = "read";
    req.tools.push_back(t);

    const auto payload = ClaudeSerializer::serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("cache_control":{"type":"ephemeral"})"));
}

TEST_CASE("ClaudeSerializer - a request-local tail gets a breakpoint before it",
          "[claude][serializer][cache]") {
    ChatRequest req = make_simple_request();
    Tool t;
    t.function.name = "read";
    req.tools.push_back(t);
    ToolCall call;
    call.id = "toolu_1";
    call.function = {.name = "read", .arguments = "{}"};
    req.messages.push_back({.role = "assistant", .tool_calls = {call}});
    req.messages.push_back({.role = "tool", .content = "file contents", .tool_call_id = "toolu_1"});
    req.messages.push_back({.role = "user", .content = "Step budget: 2 tool steps left"});
    constexpr std::string_view marker = R"("cache_control":{"type":"ephemeral"})";
    const auto markers = [&](std::string_view json) {
        std::size_t count = 0;
        for (auto at = json.find(marker); at != std::string_view::npos; at = json.find(marker, at + 1)) ++count;
        return count;
    };

    // Unchanged without the hint: the automatic marker and the last tool.
    const auto plain = ClaudeSerializer::serialize(req);
    CHECK(markers(plain) == 2);
    CHECK_THAT(plain, Catch::Matchers::ContainsSubstring(R"("content":"file contents"})"));

    // The automatic marker ends on the notice, which the next request drops;
    // the tool result it does repeat gets its own breakpoint.
    req.request_local_messages = 1;
    const auto payload = ClaudeSerializer::serialize(req);
    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    REQUIRE(parser.parse(payload).get(doc) == simdjson::SUCCESS);
    CHECK(markers(payload) == 3);
    CHECK_THAT(payload, Catch::Matchers::ContainsSubstring(
        std::format(R"("content":"file contents",{}}})", marker)));
    CHECK_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"({"role":"user","content":"Step budget: 2 tool steps left"})"));

    // With the stable system prefix marked too, the request stays within
    // Anthropic's four breakpoints.
    req.prompt_plan.append({
        .kind = core::context::ContextLayerKind::RuntimeInstructions,
        .stability = core::context::PromptStability::Stable,
        .name = "runtime",
        .content = "stable runtime",
    });
    CHECK(markers(ClaudeSerializer::serialize(req)) == 4);
    req.prompt_plan = {};

    // A text message before the tail carries it as a text block.
    req.messages.erase(req.messages.end() - 3, req.messages.end() - 1);
    const auto text_anchor = ClaudeSerializer::serialize(req);
    REQUIRE(parser.parse(text_anchor).get(doc) == simdjson::SUCCESS);
    CHECK(markers(text_anchor) == 3);
    CHECK_THAT(text_anchor, Catch::Matchers::ContainsSubstring(std::format(R"(,{}}}]}})", marker)));
}

TEST_CASE("ClaudeSerializer - a prefix sent once carries no cache breakpoint",
          "[claude][serializer][cache]") {
    // The summary of a conversation whose cache expired: a write would cost
    // more than plain input, and nothing reads that prefix again.
    ChatRequest req = make_simple_request();
    Tool t;
    t.function.name = "read";
    req.tools.push_back(t);
    req.messages.push_back({"assistant", "earlier answer"});
    req.messages.push_back({"user", "summarize"});
    req.cache_prefix = false;

    REQUIRE_THAT(ClaudeSerializer::serialize(req),
                 !Catch::Matchers::ContainsSubstring(R"("cache_control")"));
}

TEST_CASE("ClaudeSerializer - caches the stable prompt-plan prefix explicitly",
          "[claude][serializer][cache]") {
    ChatRequest req = make_simple_request();
    req.prompt_plan.append({
        .kind = core::context::ContextLayerKind::RuntimeInstructions,
        .stability = core::context::PromptStability::Stable,
        .name = "runtime",
        .content = "stable runtime",
    });
    req.prompt_plan.append({
        .kind = core::context::ContextLayerKind::WorkspaceFacts,
        .stability = core::context::PromptStability::Workspace,
        .name = "workspace",
        .content = "stable workspace",
    });
    req.prompt_plan.append({
        .kind = core::context::ContextLayerKind::Memory,
        .stability = core::context::PromptStability::Session,
        .name = "memory",
        .content = "session memory",
    });
    req.prompt_plan.append({
        .kind = core::context::ContextLayerKind::ProjectFacts,
        .stability = core::context::PromptStability::Dynamic,
        .name = "project_facts",
        .content = "dynamic project facts",
    });

    const auto payload = ClaudeSerializer::serialize(req);
    require_valid_json(payload);
    const auto system_begin = payload.find(R"("system":[)");
    const auto tools_begin = payload.find(R"(,"tools":[)");
    const auto messages_begin = payload.find(R"(,"messages":[)");
    REQUIRE(system_begin != std::string::npos);
    REQUIRE(messages_begin != std::string::npos);
    const auto system_end = tools_begin == std::string::npos ? messages_begin : tools_begin;
    const auto system = payload.substr(system_begin, system_end - system_begin);

    const auto workspace = system.find("stable workspace");
    const auto cache = system.find(R"("cache_control":{"type":"ephemeral"})");
    const auto memory = system.find("session memory");
    REQUIRE(workspace != std::string::npos);
    REQUIRE(cache != std::string::npos);
    REQUIRE(memory != std::string::npos);
    CHECK(workspace < cache);
    CHECK(cache < memory);
    CHECK(system.find(R"("cache_control":{"type":"ephemeral"})", cache + 1)
          == std::string::npos);
}

TEST_CASE("ClaudeSerializer - caches the deterministic tool prefix explicitly",
          "[claude][serializer][cache]") {
    ChatRequest req = make_simple_request();
    Tool first;
    first.function.name = "read";
    Tool last;
    last.function.name = "write_file";
    req.tools = {first, last};

    const auto payload = ClaudeSerializer::serialize(req);
    require_valid_json(payload);
    // Claude Code's order puts max_tokens after tools.
    const auto tools_begin = payload.find(R"("tools":[)");
    const auto tools_end = payload.find(R"(,"max_tokens":)", tools_begin);
    REQUIRE(tools_begin != std::string::npos);
    REQUIRE(tools_end != std::string::npos);
    const auto tools = payload.substr(tools_begin, tools_end - tools_begin);

    const auto first_tool = tools.find(R"("name":"read")");
    const auto last_tool = tools.find(R"("name":"write_file")");
    const auto cache = tools.find(R"("cache_control":{"type":"ephemeral"})");
    REQUIRE(first_tool != std::string::npos);
    REQUIRE(last_tool != std::string::npos);
    REQUIRE(cache != std::string::npos);
    CHECK(first_tool < last_tool);
    CHECK(last_tool < cache);
    CHECK(tools.find(R"("cache_control":{"type":"ephemeral"})", cache + 1)
          == std::string::npos);
}

TEST_CASE("ClaudeSerializer - temperature omitted when not set", "[claude][serializer]") {
    // With effort off there is no thinking block, so temperature is not forced.
    auto req = make_simple_request();
    req.effort = "off";
    REQUIRE_THAT(ClaudeSerializer::serialize(req),
                 !Catch::Matchers::ContainsSubstring("temperature"));
}

TEST_CASE("ClaudeSerializer - effort omitted when not set", "[claude][serializer][effort]") {
    const auto payload = ClaudeSerializer::serialize(make_simple_request());
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("output_config")"));
}

TEST_CASE("ClaudeSerializer - effort serialized via output_config", "[claude][serializer][effort]") {
    auto req = make_simple_request("claude-sonnet-4-6");
    req.effort = "medium";
    const auto payload = ClaudeSerializer::serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("output_config":{"effort":"medium"})"));
}

TEST_CASE("ClaudeSerializer - effort serialized for Sonnet 5", "[claude][serializer][effort]") {
    auto req = make_simple_request("claude-sonnet-5");
    req.effort = "medium";
    const auto payload = ClaudeSerializer::serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("output_config":{"effort":"medium"})"));
}

TEST_CASE("ClaudeSerializer - effort serialized for Fable 5", "[claude][serializer][effort]") {
    auto req = make_simple_request("claude-fable-5");
    req.effort = "medium";
    const auto payload = ClaudeSerializer::serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("output_config":{"effort":"medium"})"));
}

TEST_CASE("ClaudeSerializer - xhigh effort serialized for Fable 5", "[claude][serializer][effort]") {
    auto req = make_simple_request("claude-fable-5");
    req.effort = "xhigh";
    const auto payload = ClaudeSerializer::serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("output_config":{"effort":"xhigh"})"));
}

TEST_CASE("ClaudeSerializer - effort auto/unset is treated as omitted", "[claude][serializer][effort]") {
    auto req = make_simple_request("claude-sonnet-4-6");
    req.effort = "auto";
    const auto payload = ClaudeSerializer::serialize(req);
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("output_config")"));
}

TEST_CASE("ClaudeSerializer - max effort preserved on Sonnet 4.6",
          "[claude][serializer][effort]") {
    auto req = make_simple_request("claude-sonnet-4-6");
    req.effort = "max";
    const auto payload = ClaudeSerializer::serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("output_config":{"effort":"max"})"));
}

TEST_CASE("ClaudeSerializer - max effort preserved on Sonnet 5",
          "[claude][serializer][effort]") {
    auto req = make_simple_request("claude-sonnet-5");
    req.effort = "max";
    const auto payload = ClaudeSerializer::serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("output_config":{"effort":"max"})"));
}

TEST_CASE("ClaudeSerializer - temperature present when set", "[claude][serializer]") {
    auto req = make_simple_request();
    req.temperature = 0.7f;
    REQUIRE_THAT(ClaudeSerializer::serialize(req), Catch::Matchers::ContainsSubstring(R"("temperature")"));
}

// ─────────────────────────────────────────────────────────────────────────────
// ClaudeSerializer — system message extraction
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("ClaudeSerializer - system message becomes top-level field", "[claude][serializer][system]") {
    ChatRequest req;
    req.model = "claude-sonnet-4-6";
    req.messages.push_back(Message{.role = "system", .content = "You are helpful."});
    req.messages.push_back(Message{.role = "user",   .content = "Hi"});
    const auto payload = ClaudeSerializer::serialize(req);

    const auto system_pos = payload.find(R"("system":")");
    REQUIRE(system_pos != std::string::npos);
    REQUIRE_THAT(payload,
                 Catch::Matchers::ContainsSubstring(R"("system":"x-anthropic-billing-header:)"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring("You are helpful."));
}

TEST_CASE("Claude attribution preserves all supplied system instructions", "[claude][serializer][system]") {
    ChatRequest req;
    req.model = "claude-sonnet-4-6";
    req.messages = {
        {.role = "system", .content = "Earlier project instructions."},
        {.role = "system", .content = "x-anthropic-billing-header: prefilled;"},
        {.role = "system", .content = "Later session instructions."},
        {.role = "user", .content = "Hi"}};
    const auto payload = ClaudeSerializer::serialize(req);
    CHECK_THAT(payload, Catch::Matchers::ContainsSubstring("Earlier project instructions."));
    CHECK_THAT(payload, Catch::Matchers::ContainsSubstring("Later session instructions."));
    const auto marker = payload.find("x-anthropic-billing-header:");
    REQUIRE(marker != std::string::npos);
    CHECK(payload.find("x-anthropic-billing-header:", marker + 1) == std::string::npos);
}

TEST_CASE("ClaudeSerializer - system message is NOT in messages array", "[claude][serializer][system]") {
    ChatRequest req;
    req.model = "claude-sonnet-4-6";
    req.messages.push_back(Message{.role = "system", .content = "You are helpful."});
    req.messages.push_back(Message{.role = "user",   .content = "Hi"});
    auto payload = ClaudeSerializer::serialize(req);
    // Only one system occurrence should appear (in top-level field, not in messages array)
    auto first = payload.find(R"("system":)");
    REQUIRE(first != std::string::npos);
    // Should NOT appear inside the "messages" array section
    auto messages_pos = payload.find(R"("messages":)");
    REQUIRE(messages_pos != std::string::npos);
    // The "role":"system" should not appear in the messages list
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("role":"system")"));
}

TEST_CASE("ClaudeSerializer - system field always present with attribution marker", "[claude][serializer][system]") {
    const auto payload = ClaudeSerializer::serialize(make_simple_request());
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("system":"x-anthropic-billing-header:)"));
}

TEST_CASE("ClaudeSerializer - existing attribution in system message is not duplicated", "[claude][serializer][system]") {
    ChatRequest req;
    req.model = "claude-sonnet-4-6";
    req.messages.push_back(Message{
        .role = "system",
        .content = "x-anthropic-billing-header: prefilled;\n\nYou are helpful.",
    });
    req.messages.push_back(Message{.role = "user", .content = "Hi"});

    const auto payload = ClaudeSerializer::serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("system":"x-anthropic-billing-header: prefilled;)"));

    const auto marker = payload.find("x-anthropic-billing-header:");
    REQUIRE(marker != std::string::npos);
    REQUIRE(payload.find("x-anthropic-billing-header:", marker + 1) == std::string::npos);
}

TEST_CASE("ClaudeSerializer - system message with special chars is escaped", "[claude][serializer][system]") {
    ChatRequest req;
    req.model = "claude-sonnet-4-6";
    req.messages.push_back(Message{.role = "system", .content = "Say \"hello\"."});
    req.messages.push_back(Message{.role = "user",   .content = "Hi"});
    auto payload = ClaudeSerializer::serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"(\"hello\")"));
}

// ─────────────────────────────────────────────────────────────────────────────
// ClaudeSerializer — extended thinking
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("ClaudeSerializer - thinking omitted when effort is off", "[claude][serializer][thinking]") {
    // With config thinking disabled AND effort explicitly off, no thinking block.
    ClaudeThinkingConfig cfg{.enabled = false};
    auto req = make_simple_request("claude-sonnet-4-6");
    req.effort = "off";
    REQUIRE_THAT(ClaudeSerializer::serialize(req, 8096, cfg),
                 !Catch::Matchers::ContainsSubstring("thinking"));
}

TEST_CASE("ClaudeSerializer - effort drives thinking even with budget disabled",
          "[claude][serializer][thinking][effort]") {
    // The user's single control is /effort: auto (empty) or any positive level
    // streams reasoning for effort-capable Claude models, without needing a
    // config thinking_budget. Opus uses adaptive thinking.
    ClaudeThinkingConfig cfg{.enabled = false};  // thinking_budget == 0

    // auto (empty effort) → thinking on for Sonnet 4.6 (manual thinking model).
    {
        auto req = make_simple_request("claude-sonnet-4-6");
        const auto payload = ClaudeSerializer::serialize(req, 8096, cfg);
        REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
            R"("thinking":{"type":"enabled")"));
    }
    // high effort on Opus → adaptive thinking with 2.1.353 display updates.
    {
        auto req = make_simple_request("claude-opus-4-8");
        req.effort = "high";
        const auto payload = ClaudeSerializer::serialize(req, 8096, cfg);
        REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
            R"("thinking":{"type":"adaptive","display":"updates"})"));
    }
    // off → no thinking block on Opus.
    {
        auto req = make_simple_request("claude-opus-4-8");
        req.effort = "off";
        const auto payload = ClaudeSerializer::serialize(req, 8096, cfg);
        REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("thinking")"));
    }
}

TEST_CASE("ClaudeSerializer - thinking enabled emits type enabled", "[claude][serializer][thinking]") {
    ClaudeThinkingConfig cfg{.enabled = true, .budget_tokens = 10000};
    auto payload = ClaudeSerializer::serialize(make_simple_request(), 8096, cfg);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("thinking":{"type":"enabled","budget_tokens":8095})"));
}

TEST_CASE("ClaudeSerializer - thinking budget_tokens is correct", "[claude][serializer][thinking]") {
    ClaudeThinkingConfig cfg{.enabled = true, .budget_tokens = 5000};
    auto payload = ClaudeSerializer::serialize(make_simple_request(), 8096, cfg);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring("5000"));
}

TEST_CASE("ClaudeSerializer - Fable 5 omits rejected manual thinking config", "[claude][serializer][thinking]") {
    ClaudeThinkingConfig cfg{.enabled = true, .budget_tokens = 5000};
    auto payload = ClaudeSerializer::serialize(make_simple_request("claude-fable-5"), 8096, cfg);
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("thinking":{"type":"enabled")"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("temperature":1)"));
}

TEST_CASE("ClaudeSerializer - Opus 4.8 converts thinking budget intent to adaptive thinking",
          "[claude][serializer][thinking]") {
    ClaudeThinkingConfig cfg{.enabled = true, .budget_tokens = 5000};
    auto payload = ClaudeSerializer::serialize(make_simple_request("claude-opus-4-8"), 8096, cfg);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("thinking":{"type":"adaptive","display":"updates"})"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("thinking":{"type":"enabled")"));
}

// ─────────────────────────────────────────────────────────────────────────────
// ClaudeSerializer — tools (input_schema format)
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("ClaudeSerializer - tools absent when no tools", "[claude][serializer][tools]") {
    REQUIRE_THAT(ClaudeSerializer::serialize(make_simple_request()),
                 !Catch::Matchers::ContainsSubstring(R"("tools")"));
}

TEST_CASE("ClaudeSerializer - tool uses input_schema not parameters", "[claude][serializer][tools]") {
    ChatRequest req = make_simple_request();
    Tool t;
    t.function.name        = "get_weather";
    t.function.description = "Get the weather";
    t.function.parameters.push_back(make_param("location", "string", "City name"));
    req.tools.push_back(t);
    auto payload = ClaudeSerializer::serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("input_schema")"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("parameters")"));
}

TEST_CASE("ClaudeSerializer - tool name and description appear", "[claude][serializer][tools]") {
    ChatRequest req = make_simple_request();
    Tool t;
    t.function.name        = "read";
    t.function.description = "Read a file from disk";
    req.tools.push_back(t);
    auto payload = ClaudeSerializer::serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("name":"read")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("description":"Read a file from disk")"));
}

TEST_CASE("ClaudeSerializer - tool required parameters listed", "[claude][serializer][tools]") {
    ChatRequest req = make_simple_request();
    Tool t;
    t.function.name = "shell";
    t.function.parameters.push_back(make_param("command", "string", "Shell command", true));
    t.function.parameters.push_back(make_param("timeout", "integer", "Timeout seconds", false));
    req.tools.push_back(t);
    auto payload = ClaudeSerializer::serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("required":["command"])"));
}

TEST_CASE("ClaudeSerializer - tool with no required params has empty required array", "[claude][serializer][tools]") {
    ChatRequest req = make_simple_request();
    Tool t;
    t.function.name = "ping";
    t.function.parameters.push_back(make_param("host", "string", "Host", false));
    req.tools.push_back(t);
    auto payload = ClaudeSerializer::serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("required":[])"));
}

TEST_CASE("ClaudeSerializer - multiple tools no trailing comma", "[claude][serializer][tools]") {
    ChatRequest req = make_simple_request();
    Tool t1; t1.function.name = "tool_a";
    Tool t2; t2.function.name = "tool_b";
    req.tools.push_back(t1);
    req.tools.push_back(t2);
    auto payload = ClaudeSerializer::serialize(req);
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(",]"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(",}"));
}

// ─────────────────────────────────────────────────────────────────────────────
// ClaudeSerializer — tool role messages (tool_result format)
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("ClaudeSerializer - tool role becomes user message with tool_result", "[claude][serializer][tool_result]") {
    ChatRequest req;
    req.model = "claude-sonnet-4-6";
    req.messages.push_back(Message{.role = "user", .content = "What time is it?"});
    req.messages.push_back(Message{
        .role         = "assistant",
        .content      = "",
        .tool_calls   = {ToolCall{.id = "tc_001", .type = "function",
                                   .function = {.name = "get_time", .arguments = "{}"}}}
    });
    req.messages.push_back(Message{
        .role         = "tool",
        .content      = "12:00 UTC",
        .tool_call_id = "tc_001"
    });
    auto payload = ClaudeSerializer::serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("type":"tool_result")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("tool_use_id":"tc_001")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring("12:00 UTC"));
}

TEST_CASE("ClaudeSerializer - tool role maps to user role in output", "[claude][serializer][tool_result]") {
    ChatRequest req;
    req.model = "claude-sonnet-4-6";
    req.messages.push_back(Message{.role = "tool", .content = "result", .tool_call_id = "id1"});
    auto payload = ClaudeSerializer::serialize(req);
    // The wrapper object should have role:user
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("role":"user")"));
    // The original tool role should not appear
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("role":"tool")"));
}

TEST_CASE("ClaudeSerializer - parallel tool results share the immediately following user message",
          "[claude][serializer][tool_result][regression]") {
    ChatRequest req;
    req.model = "claude-sonnet-4-6";
    req.messages.push_back(Message{.role = "user", .content = "Run both."});
    req.messages.push_back(Message{
        .role = "assistant",
        .tool_calls = {
            ToolCall{
                .id = "tc_a",
                .type = "function",
                .function = {.name = "tool_a", .arguments = "{}"},
            },
            ToolCall{
                .id = "tc_b",
                .type = "function",
                .function = {.name = "tool_b", .arguments = "{}"},
            },
        },
    });
    req.messages.push_back(Message{
        .role = "tool",
        .content = "A",
        .tool_call_id = "tc_a",
    });
    req.messages.push_back(Message{
        .role = "tool",
        .content = "B",
        .tool_call_id = "tc_b",
    });

    const auto payload = ClaudeSerializer::serialize(req);
    REQUIRE_THAT(
        payload,
        Catch::Matchers::ContainsSubstring(
            R"("content":[{"type":"tool_result","tool_use_id":"tc_a","content":"A"},{"type":"tool_result","tool_use_id":"tc_b","content":"B"}])"));
    REQUIRE_THAT(
        payload,
        !Catch::Matchers::ContainsSubstring(
            R"("tool_use_id":"tc_a","content":"A"}]},{"role":"user")"));
}

// ─────────────────────────────────────────────────────────────────────────────
// ClaudeSerializer — assistant messages with tool_calls (tool_use format)
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("ClaudeSerializer - assistant tool_calls become tool_use content blocks", "[claude][serializer][tool_use]") {
    ChatRequest req = make_simple_request();
    req.messages.push_back(Message{
        .role       = "assistant",
        .content    = "",
        .tool_calls = {ToolCall{.id = "toolu_01", .type = "function",
                                 .function = {.name = "shell", .arguments = R"({"command":"ls"})"}}}
    });
    auto payload = ClaudeSerializer::serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("type":"tool_use")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("id":"toolu_01")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("name":"shell")"));
}

TEST_CASE("ClaudeSerializer - tool_use input is raw JSON not string", "[claude][serializer][tool_use]") {
    ChatRequest req = make_simple_request();
    req.messages.push_back(Message{
        .role       = "assistant",
        .tool_calls = {ToolCall{.id = "tc", .function = {.name = "f", .arguments = R"({"k":"v"})"}}}
    });
    auto payload = ClaudeSerializer::serialize(req);
    // The JSON object must be embedded directly, not as a quoted string
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("input":{"k":"v"})"));
}

TEST_CASE("ClaudeSerializer - empty tool call arguments become empty object", "[claude][serializer][tool_use]") {
    ChatRequest req = make_simple_request();
    req.messages.push_back(Message{
        .role       = "assistant",
        .tool_calls = {ToolCall{.id = "tc", .function = {.name = "noop", .arguments = ""}}}
    });
    auto payload = ClaudeSerializer::serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("input":{})"));
}

TEST_CASE("ClaudeSerializer - assistant text + tool_call both appear", "[claude][serializer][tool_use]") {
    ChatRequest req = make_simple_request();
    req.messages.push_back(Message{
        .role       = "assistant",
        .content    = "I will call the tool.",
        .tool_calls = {ToolCall{.id = "tc", .function = {.name = "f", .arguments = "{}"}}}
    });
    auto payload = ClaudeSerializer::serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("type":"text")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring("I will call the tool."));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("type":"tool_use")"));
}

// ─────────────────────────────────────────────────────────────────────────────
// ClaudeSerializer — JSON escaping
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("ClaudeSerializer - newlines in content are escaped", "[claude][serializer][escape]") {
    auto payload = ClaudeSerializer::serialize(make_simple_request("claude-sonnet-4-6", "line1\nline2"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"(line1\nline2)"));
}

TEST_CASE("ClaudeSerializer - tabs in content are escaped", "[claude][serializer][escape]") {
    auto payload = ClaudeSerializer::serialize(make_simple_request("claude-sonnet-4-6", "col1\tcol2"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"(col1\tcol2)"));
}

TEST_CASE("ClaudeSerializer - quotes in content are escaped", "[claude][serializer][escape]") {
    auto payload = ClaudeSerializer::serialize(make_simple_request("claude-sonnet-4-6", R"(say "hi")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"(say \"hi\")"));
}

TEST_CASE("ClaudeSerializer - backslash in content is escaped", "[claude][serializer][escape]") {
    auto payload = ClaudeSerializer::serialize(make_simple_request("claude-sonnet-4-6", R"(C:\path)"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"(C:\\path)"));
}

TEST_CASE("ClaudeSerializer - malformed tool results cannot poison request JSON",
          "[claude][serializer][escape][utf8]") {
    ChatRequest req = make_simple_request();
    req.messages.push_back(Message{
        .role = "assistant",
        .tool_calls = {ToolCall{
            .id = "tool_1",
            .function = {.name = "fetch_url", .arguments = "{}"},
        }},
    });
    req.messages.push_back(Message{
        .role = "tool",
        .content = std::string("bad ") + "\xc2" + " fetch result",
        .name = "fetch_url",
        .tool_call_id = "tool_1",
    });

    const auto payload = ClaudeSerializer::serialize(req);

    REQUIRE(simdjson::validate_utf8(payload));
    // The signed body is re-serialized as JSON.stringify does, which writes
    // U+FFFD as UTF-8 rather than as an escape.
    REQUIRE_THAT(payload,
                 Catch::Matchers::ContainsSubstring("bad \xEF\xBF\xBD fetch result"));
    require_valid_json(payload);
}

// ─────────────────────────────────────────────────────────────────────────────
// ClaudeSerializer — structural validity
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("ClaudeSerializer - payload starts with { and ends with }", "[claude][serializer][structure]") {
    auto payload = ClaudeSerializer::serialize(make_simple_request());
    REQUIRE(payload.front() == '{');
    REQUIRE(payload.back() == '}');
}

TEST_CASE("ClaudeSerializer - messages array always present", "[claude][serializer][structure]") {
    ChatRequest req;
    req.model = "claude-sonnet-4-6";
    REQUIRE_THAT(ClaudeSerializer::serialize(req), Catch::Matchers::ContainsSubstring(R"("messages":[)"));
}

TEST_CASE("ClaudeSerializer - empty messages produce valid messages array", "[claude][serializer][structure]") {
    ChatRequest req;
    req.model = "claude-sonnet-4-6";
    REQUIRE_THAT(ClaudeSerializer::serialize(req), Catch::Matchers::ContainsSubstring(R"("messages":[])"));
}

TEST_CASE("ClaudeSerializer - multiple messages no trailing comma", "[claude][serializer][structure]") {
    ChatRequest req;
    req.model = "claude-sonnet-4-6";
    req.messages.push_back(Message{.role = "user", .content = "A"});
    req.messages.push_back(Message{.role = "assistant", .content = "B"});
    req.messages.push_back(Message{.role = "user", .content = "C"});
    auto payload = ClaudeSerializer::serialize(req);
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(",]"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(",}"));
}

TEST_CASE("ClaudeSerializer - known model names preserved verbatim", "[claude][serializer]") {
    for (const auto* model : {"claude-opus-5", "claude-opus-4-8", "claude-sonnet-4-6",
                               "claude-sonnet-5", "claude-fable-5",
                               "claude-haiku-4-5"}) {
        auto payload = ClaudeSerializer::serialize(make_simple_request(model));
        REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(model));
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// ClaudeProtocol headers — OAuth beta and merge behavior
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("ClaudeProtocol::build_headers adds oauth beta when oauth auth property is set", "[claude][headers]") {
    ClaudeProtocol protocol;
    core::auth::AuthInfo auth;
    auth.properties["oauth"] = "1";
    auth.headers["Authorization"] = "Bearer oauth-token";

    auto headers = protocol.build_headers(auth);

    REQUIRE(headers.count("anthropic-beta") == 1);
    REQUIRE_THAT(headers.at("anthropic-beta"), Catch::Matchers::ContainsSubstring("oauth-2025-04-20"));
    REQUIRE(headers.at("Authorization") == "Bearer oauth-token");
}

TEST_CASE("ClaudeProtocol::build_headers always includes claude-code beta header", "[claude][headers]") {
    ClaudeProtocol protocol;
    core::auth::AuthInfo auth;

    auto headers = protocol.build_headers(auth);
    REQUIRE(headers.count("anthropic-beta") == 1);
    REQUIRE_THAT(headers.at("anthropic-beta"), Catch::Matchers::ContainsSubstring("claude-code-20250219"));
}

TEST_CASE("ClaudeProtocol::build_headers merges caller anthropic-beta with internal betas", "[claude][headers]") {
    ClaudeProtocol protocol({.enabled = true, .budget_tokens = 10000});
    core::auth::AuthInfo auth;
    auth.properties["oauth"] = "1";
    auth.headers["anthropic-beta"] = "custom-beta-1";

    auto headers = protocol.build_headers(auth);
    REQUIRE(headers.count("anthropic-beta") == 1);

    const auto& merged = headers.at("anthropic-beta");
    REQUIRE_THAT(merged, Catch::Matchers::ContainsSubstring("interleaved-thinking-2025-05-14"));
    REQUIRE_THAT(merged, Catch::Matchers::ContainsSubstring("oauth-2025-04-20"));
    REQUIRE_THAT(merged, Catch::Matchers::ContainsSubstring("custom-beta-1"));
}

TEST_CASE("ClaudeProtocol::build_headers de-duplicates repeated beta names", "[claude][headers]") {
    ClaudeProtocol protocol;
    core::auth::AuthInfo auth;
    auth.properties["oauth"] = "1";
    auth.headers["anthropic-beta"] = "oauth-2025-04-20, oauth-2025-04-20";

    auto headers = protocol.build_headers(auth);
    const std::string merged = headers.at("anthropic-beta");

    std::size_t hits = 0;
    std::size_t pos = 0;
    const std::string needle = "oauth-2025-04-20";
    while ((pos = merged.find(needle, pos)) != std::string::npos) {
        ++hits;
        pos += needle.size();
    }
    REQUIRE(hits == 1);
}

TEST_CASE("ClaudeProtocol::prepare_request strips [1m] suffix and adds context beta", "[claude][headers]") {
    ClaudeProtocol protocol;
    ChatRequest req = make_simple_request("claude-sonnet-4-6[1m]");
    protocol.prepare_request(req);

    REQUIRE(req.model == "claude-sonnet-4-6");

    core::auth::AuthInfo auth;
    auto headers = protocol.build_headers(auth);
    REQUIRE(headers.count("anthropic-beta") == 1);
    REQUIRE_THAT(headers.at("anthropic-beta"), Catch::Matchers::ContainsSubstring("context-1m-2025-08-07"));
}

TEST_CASE("ClaudeProtocol::prepare_request resolves Claude alias + [1m]", "[claude][headers]") {
    ClaudeProtocol protocol;
    ChatRequest req = make_simple_request("sonnet[1m]");
    protocol.prepare_request(req);

    REQUIRE(req.model == "claude-sonnet-5-6");

    core::auth::AuthInfo auth;
    auto headers = protocol.build_headers(auth);
    REQUIRE(headers.count("anthropic-beta") == 1);
    REQUIRE_THAT(headers.at("anthropic-beta"), Catch::Matchers::ContainsSubstring("context-1m-2025-08-07"));
}

TEST_CASE("ClaudeProtocol::prepare_request resolves Opus alias to current Opus", "[claude][headers]") {
    ClaudeProtocol protocol;
    ChatRequest req = make_simple_request("opus");
    protocol.prepare_request(req);

    REQUIRE(req.model == "claude-opus-5-6");
}

TEST_CASE("ClaudeProtocol::prepare_request resolves Fable aliases to Fable 5.2", "[claude][headers]") {
    // Claude Code 2.1.321 made Fable 5.2 the default Fable; fable-5-1 stays pinned.
    for (const auto* model : {"fable", "best", "claude-fable", "FABLE", "fable[1m]"}) {
        CAPTURE(model);
        ClaudeProtocol protocol({.enabled = true, .budget_tokens = 5000});
        ChatRequest req = make_simple_request(model);
        protocol.prepare_request(req);
        REQUIRE(req.model == "claude-fable-5-2");
        const auto payload = protocol.serialize(req);
        CHECK_THAT(payload, Catch::Matchers::ContainsSubstring(
            R"("block_binding":{"prefix_mismatch_behavior":"drop_block"})"));
        CHECK_THAT(payload, !Catch::Matchers::ContainsSubstring("budget_tokens"));
    }
}

TEST_CASE("ClaudeProtocol::prepare_request resolves Haiku alias to Haiku 5.5",
          "[claude][headers]") {
    ClaudeProtocol protocol;
    ChatRequest req = make_simple_request("haiku");
    protocol.prepare_request(req);

    REQUIRE(req.model == "claude-haiku-5-5");
}

TEST_CASE("ClaudeProtocol::build_headers sends Claude Code's default list for Fable 5",
          "[claude][headers][thinking]") {
    // Claude Code keeps interleaved-thinking on every main request, adaptive-only
    // models included, whatever the thinking configuration.
    ClaudeProtocol protocol({.enabled = true, .budget_tokens = 5000});
    ChatRequest req = make_simple_request("claude-fable-5");
    protocol.prepare_request(req);

    core::auth::AuthInfo auth;
    auto headers = protocol.build_headers(auth);
    REQUIRE(headers.count("anthropic-beta") == 1);
    CHECK(headers.at("anthropic-beta") == join_betas(claude::main_request_betas("claude-fable-5", false, false, false)));
}

TEST_CASE("ClaudeProtocol::prepare_request keeps custom model case while removing [1m]", "[claude][headers]") {
    ClaudeProtocol protocol;
    ChatRequest req = make_simple_request("MyAzureDeployment[1M]");
    protocol.prepare_request(req);
    REQUIRE(req.model == "MyAzureDeployment");

    core::auth::AuthInfo auth;
    auto headers = protocol.build_headers(auth);
    REQUIRE(headers.count("anthropic-beta") == 1);
    REQUIRE_THAT(headers.at("anthropic-beta"), Catch::Matchers::ContainsSubstring("context-1m-2025-08-07"));
}

TEST_CASE("ClaudeProtocol::prepare_request does not add context beta without [1m]", "[claude][headers]") {
    ClaudeProtocol protocol;
    ChatRequest req = make_simple_request("sonnet");
    protocol.prepare_request(req);
    REQUIRE(req.model == "claude-sonnet-5-6");

    core::auth::AuthInfo auth;
    auto headers = protocol.build_headers(auth);
    REQUIRE(headers.count("anthropic-beta") == 1);
    REQUIRE_THAT(headers.at("anthropic-beta"), !Catch::Matchers::ContainsSubstring("context-1m-2025-08-07"));
}

// ─────────────────────────────────────────────────────────────────────────────
// AnthropicSSEParser — text events
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("AnthropicSSEParser - text_delta returns text", "[claude][sse]") {
    AnthropicSSEParser p;
    auto r = p.process_event("content_block_delta",
        R"({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello"}})");
    REQUIRE(r.text == "Hello");
    REQUIRE(r.completed_tools.empty());
    REQUIRE(!r.done);
}

TEST_CASE("AnthropicSSEParser - empty text_delta returns empty text", "[claude][sse]") {
    AnthropicSSEParser p;
    auto r = p.process_event("content_block_delta",
        R"({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":""}})");
    REQUIRE(r.text.empty());
}

TEST_CASE("AnthropicSSEParser - ping produces no output", "[claude][sse]") {
    AnthropicSSEParser p;
    auto r = p.process_event("ping", R"({"type":"ping"})");
    REQUIRE(r.text.empty());
    REQUIRE(r.completed_tools.empty());
    REQUIRE(!r.done);
}

TEST_CASE("AnthropicSSEParser - message_start produces no output", "[claude][sse]") {
    AnthropicSSEParser p;
    auto r = p.process_event("message_start",
        R"({"type":"message_start","message":{"id":"msg_01","model":"claude-sonnet-4-6"}})");
    REQUIRE(r.text.empty());
    REQUIRE(!r.done);
}

TEST_CASE("AnthropicSSEParser - message_start usage includes cached prompt tokens", "[claude][sse]") {
    AnthropicSSEParser p;
    auto r = p.process_event(
        "message_start",
        R"({"type":"message_start","message":{"id":"msg_01","model":"claude-sonnet-4-6","usage":{"input_tokens":1200,"cache_creation_input_tokens":300,"cache_read_input_tokens":4500}}})");
    REQUIRE(r.text.empty());
    REQUIRE(!r.done);
    REQUIRE(r.input_tokens == 6000);
}

TEST_CASE("AnthropicSSEParser - message_delta produces no output", "[claude][sse]") {
    AnthropicSSEParser p;
    auto r = p.process_event("message_delta",
        R"({"type":"message_delta","delta":{"stop_reason":"end_turn"}})");
    REQUIRE(r.text.empty());
    REQUIRE(!r.done);
    REQUIRE(r.stop_reason == "end_turn");
}

TEST_CASE("AnthropicSSEParser - message_stop sets done=true", "[claude][sse]") {
    AnthropicSSEParser p;
    auto r = p.process_event("message_stop", R"({"type":"message_stop"})");
    REQUIRE(r.done);
    REQUIRE(r.text.empty());
    REQUIRE(r.completed_tools.empty());
}

TEST_CASE("AnthropicSSEParser - content_block_start for text produces no output", "[claude][sse]") {
    AnthropicSSEParser p;
    auto r = p.process_event("content_block_start",
        R"({"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}})");
    REQUIRE(r.text.empty());
    REQUIRE(r.completed_tools.empty());
}

TEST_CASE("AnthropicSSEParser - content_block_stop without tool produces no output", "[claude][sse]") {
    AnthropicSSEParser p;
    auto r = p.process_event("content_block_stop", R"({"type":"content_block_stop","index":0})");
    REQUIRE(r.text.empty());
    REQUIRE(r.completed_tools.empty());
    REQUIRE(!r.done);
}

TEST_CASE("AnthropicSSEParser - empty json_str produces no output", "[claude][sse]") {
    AnthropicSSEParser p;
    auto r = p.process_event("content_block_delta", "");
    REQUIRE(r.text.empty());
    REQUIRE(r.completed_tools.empty());
    REQUIRE(!r.done);
}

TEST_CASE("AnthropicSSEParser - malformed JSON produces no output", "[claude][sse]") {
    AnthropicSSEParser p;
    auto r = p.process_event("content_block_delta", "{not json}");
    REQUIRE(r.text.empty());
    REQUIRE(r.completed_tools.empty());
}

TEST_CASE("AnthropicSSEParser - unknown event type produces no output", "[claude][sse]") {
    AnthropicSSEParser p;
    auto r = p.process_event("some_future_event", R"({"type":"some_future_event"})");
    REQUIRE(r.text.empty());
    REQUIRE(!r.done);
}

TEST_CASE("AnthropicSSEParser - overloaded stream error is retryable",
          "[claude][sse][error]") {
    AnthropicSSEParser p;
    auto r = p.process_event(
        "error",
        R"({"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}})");

    REQUIRE(r.stream_error);
    REQUIRE(r.retryable_stream_error);
    REQUIRE(r.error_type == "overloaded_error");
    REQUIRE(r.error_message == "Overloaded");
    REQUIRE(!r.done);
}

TEST_CASE("AnthropicSSEParser - invalid request stream error is not retryable",
          "[claude][sse][error]") {
    AnthropicSSEParser p;
    auto r = p.process_event(
        "error",
        R"({"type":"error","error":{"type":"invalid_request_error","message":"Bad request"}})");

    REQUIRE(r.stream_error);
    REQUIRE_FALSE(r.retryable_stream_error);
    REQUIRE(r.error_type == "invalid_request_error");
    REQUIRE(r.error_message == "Bad request");
    REQUIRE(!r.done);
}

// ─────────────────────────────────────────────────────────────────────────────
// AnthropicSSEParser — thinking delta (must be ignored)
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("AnthropicSSEParser - thinking_delta is mirrored to the reasoning channel",
          "[claude][sse][thinking]") {
    AnthropicSSEParser p;
    // Simulate extended thinking block
    p.process_event("content_block_start",
        R"({"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}})");
    auto r = p.process_event("content_block_delta",
        R"({"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Let me analyze..."}})");
    // Thinking is surfaced for the UI reasoning disclosure, kept out of the
    // visible answer body (text) and out of tool/stop signalling.
    REQUIRE(r.reasoning_delta == "Let me analyze...");
    REQUIRE(r.text.empty());
    REQUIRE(r.completed_tools.empty());
    REQUIRE(!r.done);
}

TEST_CASE("AnthropicSSEParser preserves thinking signatures for replay",
          "[claude][sse][thinking][continuation]") {
    AnthropicSSEParser parser;
    parser.process_event("content_block_start",
        R"({"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}})");
    parser.process_event("content_block_delta",
        R"({"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Inspect carefully"}})");
    parser.process_event("content_block_delta",
        R"({"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"signed-state"}})");
    const auto completed = parser.process_event(
        "content_block_stop", R"({"type":"content_block_stop","index":0})");

    REQUIRE(completed.continuation_items.size() == 1);
    const auto& item = completed.continuation_items[0];
    CHECK(item.provider == "anthropic");
    CHECK_THAT(item.payload, Catch::Matchers::ContainsSubstring("Inspect carefully"));
    CHECK_THAT(item.payload, Catch::Matchers::ContainsSubstring("signed-state"));

    ChatRequest request = make_simple_request();
    request.messages.insert(request.messages.begin() + 1, Message{
        .role = "assistant",
        .continuation_items = {item},
    });
    const std::string payload = ClaudeSerializer::serialize(request);
    CHECK_THAT(payload, Catch::Matchers::ContainsSubstring(R"("type":"thinking")"));
    CHECK_THAT(payload, Catch::Matchers::ContainsSubstring(R"("signature":"signed-state")"));
}

TEST_CASE("ClaudeProtocol - thinking streams as reasoning chunks while replay stays signed",
          "[claude][sse][thinking][reasoning][integration]") {
    ClaudeProtocol protocol;

    [[maybe_unused]] auto begin = protocol.parse_event(
        "event: content_block_start\n"
        "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}\n");
    auto r1 = protocol.parse_event(
        "event: content_block_delta\n"
        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"Step one. \"}}\n");
    auto r2 = protocol.parse_event(
        "event: content_block_delta\n"
        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"Step two.\"}}\n");

    // Each thinking delta surfaces exactly one reasoning chunk (display channel),
    // and never leaks into the visible answer body.
    REQUIRE(r1.chunks.size() == 1);
    REQUIRE(r1.chunks[0].reasoning_content == "Step one. ");
    REQUIRE(r1.chunks[0].reasoning_protocol == "anthropic");
    REQUIRE(r1.chunks[0].content.empty());
    REQUIRE(r2.chunks.size() == 1);
    REQUIRE(r2.chunks[0].reasoning_content == "Step two.");
    REQUIRE(r2.chunks[0].reasoning_protocol == "anthropic");

    // Signature + block-stop still yield the signed continuation item for replay.
    [[maybe_unused]] auto sig = protocol.parse_event(
        "event: content_block_delta\n"
        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"signature_delta\",\"signature\":\"sig-xyz\"}}\n");
    auto stop = protocol.parse_event(
        "event: content_block_stop\n"
        "data: {\"type\":\"content_block_stop\",\"index\":0}\n");
    bool has_continuation = false;
    for (const auto& chunk : stop.chunks) {
        if (!chunk.continuation_items.empty()) {
            has_continuation = true;
            const auto& item = chunk.continuation_items[0];
            CHECK_THAT(item.payload, Catch::Matchers::ContainsSubstring("Step one. Step two."));
            CHECK_THAT(item.payload, Catch::Matchers::ContainsSubstring("sig-xyz"));
        }
    }
    REQUIRE(has_continuation);
}

TEST_CASE("AnthropicSSEParser - text follows thinking block correctly", "[claude][sse][thinking]") {
    AnthropicSSEParser p;
    // Thinking block
    p.process_event("content_block_start",
        R"({"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}})");
    p.process_event("content_block_delta",
        R"({"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"..."}})");
    p.process_event("content_block_stop", R"({"type":"content_block_stop","index":0})");
    // Text block
    p.process_event("content_block_start",
        R"({"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}})");
    auto r = p.process_event("content_block_delta",
        R"({"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Answer"}})");
    REQUIRE(r.text == "Answer");
}

// ─────────────────────────────────────────────────────────────────────────────
// AnthropicSSEParser — tool call reassembly
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("AnthropicSSEParser - tool_use block start captures id and name", "[claude][sse][tool]") {
    AnthropicSSEParser p;
    auto r = p.process_event("content_block_start",
        R"({"type":"content_block_start","index":1,)"
        R"("content_block":{"type":"tool_use","id":"toolu_01","name":"get_weather","input":{}}})");
    // No output yet — tool not complete
    REQUIRE(r.completed_tools.empty());
    REQUIRE(r.text.empty());
}

TEST_CASE("AnthropicSSEParser - input_json_delta accumulates without output", "[claude][sse][tool]") {
    AnthropicSSEParser p;
    p.process_event("content_block_start",
        R"({"type":"content_block_start","index":1,)"
        R"("content_block":{"type":"tool_use","id":"toolu_01","name":"get_weather","input":{}}})");
    auto r = p.process_event("content_block_delta",
        R"({"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"location\":"}})");
    REQUIRE(r.completed_tools.empty());
    REQUIRE(r.text.empty());
}

TEST_CASE("AnthropicSSEParser - content_block_stop emits complete tool call", "[claude][sse][tool]") {
    AnthropicSSEParser p;
    p.process_event("content_block_start",
        R"({"type":"content_block_start","index":1,)"
        R"("content_block":{"type":"tool_use","id":"toolu_01","name":"get_weather","input":{}}})");
    p.process_event("content_block_delta",
        R"({"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"location\":"}})");
    p.process_event("content_block_delta",
        R"({"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"\"SF\"}"}})");
    auto r = p.process_event("content_block_stop", R"({"type":"content_block_stop","index":1})");
    REQUIRE(r.completed_tools.size() == 1);
    REQUIRE(r.completed_tools[0].id == "toolu_01");
    REQUIRE(r.completed_tools[0].function.name == "get_weather");
    REQUIRE(r.completed_tools[0].function.arguments == R"({"location":"SF"})");
    REQUIRE(r.completed_tools[0].type == "function");
}

TEST_CASE("AnthropicSSEParser - message_stop marks incomplete tool call",
          "[claude][sse][tool]") {
    AnthropicSSEParser p;
    p.process_event("content_block_start",
        R"({"type":"content_block_start","index":1,)"
        R"("content_block":{"type":"tool_use","id":"toolu_01","name":"get_weather","input":{}}})");
    p.process_event("content_block_delta",
        R"({"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"location\":"}})");

    auto r = p.process_event("message_stop", R"({"type":"message_stop"})");
    REQUIRE(r.done);
    REQUIRE(r.incomplete_tool_call);
    REQUIRE(r.completed_tools.empty());
}

TEST_CASE("AnthropicSSEParser - tool call index is captured", "[claude][sse][tool]") {
    AnthropicSSEParser p;
    p.process_event("content_block_start",
        R"({"type":"content_block_start","index":2,)"
        R"("content_block":{"type":"tool_use","id":"toolu_02","name":"shell","input":{}}})");
    auto r = p.process_event("content_block_stop", R"({"type":"content_block_stop","index":2})");
    REQUIRE(r.completed_tools.size() == 1);
    REQUIRE(r.completed_tools[0].index == 2);
}

TEST_CASE("AnthropicSSEParser - tool with empty arguments emits a valid empty object", "[claude][sse][tool]") {
    AnthropicSSEParser p;
    p.process_event("content_block_start",
        R"({"type":"content_block_start","index":0,)"
        R"("content_block":{"type":"tool_use","id":"tc","name":"noop","input":{}}})");
    auto r = p.process_event("content_block_stop", R"({"type":"content_block_stop","index":0})");
    REQUIRE(r.completed_tools.size() == 1);
    REQUIRE(r.completed_tools[0].function.arguments == "{}");
}

TEST_CASE("AnthropicSSEParser - two sequential tool calls reassembled correctly", "[claude][sse][tool]") {
    AnthropicSSEParser p;

    // First tool
    p.process_event("content_block_start",
        R"({"type":"content_block_start","index":1,)"
        R"("content_block":{"type":"tool_use","id":"id1","name":"tool_a","input":{}}})");
    p.process_event("content_block_delta",
        R"({"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"x\":1}"}})");
    auto r1 = p.process_event("content_block_stop", R"({"type":"content_block_stop","index":1})");
    REQUIRE(r1.completed_tools.size() == 1);
    REQUIRE(r1.completed_tools[0].function.name == "tool_a");

    // Second tool
    p.process_event("content_block_start",
        R"({"type":"content_block_start","index":2,)"
        R"("content_block":{"type":"tool_use","id":"id2","name":"tool_b","input":{}}})");
    p.process_event("content_block_delta",
        R"({"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\"y\":2}"}})");
    auto r2 = p.process_event("content_block_stop", R"({"type":"content_block_stop","index":2})");
    REQUIRE(r2.completed_tools.size() == 1);
    REQUIRE(r2.completed_tools[0].function.name == "tool_b");
    REQUIRE(r2.completed_tools[0].function.arguments == R"({"y":2})");
}

TEST_CASE("AnthropicSSEParser - state cleared after tool emitted", "[claude][sse][tool]") {
    AnthropicSSEParser p;
    p.process_event("content_block_start",
        R"({"type":"content_block_start","index":0,)"
        R"("content_block":{"type":"tool_use","id":"tc","name":"f","input":{}}})");
    p.process_event("content_block_stop", R"({"type":"content_block_stop","index":0})");
    // Second stop with no tool in progress — should produce nothing
    auto r = p.process_event("content_block_stop", R"({"type":"content_block_stop","index":0})");
    REQUIRE(r.completed_tools.empty());
}

// ─────────────────────────────────────────────────────────────────────────────
// AnthropicSSEParser — full event sequence
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("AnthropicSSEParser - full text streaming sequence", "[claude][sse][integration]") {
    AnthropicSSEParser p;
    std::string full_text;

    p.process_event("message_start",
        R"({"type":"message_start","message":{"id":"m1","model":"claude-sonnet-4-6"}})");
    p.process_event("content_block_start",
        R"({"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}})");

    for (const char* chunk : {"He", "llo", " World"}) {
        std::string json = R"({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":")" +
                           std::string(chunk) + R"("}})";
        full_text += p.process_event("content_block_delta", json).text;
    }

    p.process_event("content_block_stop", R"({"type":"content_block_stop","index":0})");
    p.process_event("message_delta",
        R"({"type":"message_delta","delta":{"stop_reason":"end_turn"}})");
    auto done = p.process_event("message_stop", R"({"type":"message_stop"})");

    REQUIRE(full_text == "Hello World");
    REQUIRE(done.done);
}

TEST_CASE("ClaudeProtocol - final usage includes cached input token fields", "[claude][sse][integration]") {
    ClaudeProtocol protocol;

    auto start = protocol.parse_event(
        "event: message_start\n"
        "data: {\"type\":\"message_start\",\"message\":{\"id\":\"m1\",\"model\":\"claude-sonnet-4-6\",\"usage\":{\"input_tokens\":500,\"cache_creation_input_tokens\":200,\"cache_read_input_tokens\":1300}}}\n");
    // The input is published as soon as it is known, so a stream stopped
    // before message_stop still reports what reading the prompt cost.
    REQUIRE(!start.done);
    REQUIRE(start.prompt_tokens == 2000);
    REQUIRE(start.cached_prompt_tokens == 1300);
    REQUIRE(start.cache_creation_prompt_tokens == 200);
    REQUIRE(start.completion_tokens == 0);

    auto delta = protocol.parse_event(
        "event: message_delta\n"
        "data: {\"type\":\"message_delta\",\"usage\":{\"output_tokens\":42}}\n");
    REQUIRE(!delta.done);

    auto stop = protocol.parse_event(
        "event: message_stop\n"
        "data: {\"type\":\"message_stop\"}\n");
    REQUIRE(stop.done);
    REQUIRE(stop.prompt_tokens == 2000);
    REQUIRE(stop.completion_tokens == 42);
}

TEST_CASE("ClaudeProtocol - final event carries stop reason from message_delta",
          "[claude][sse][integration]") {
    ClaudeProtocol protocol;

    auto delta = protocol.parse_event(
        "event: message_delta\n"
        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"max_tokens\"},\"usage\":{\"output_tokens\":8096}}\n");
    REQUIRE(!delta.done);
    REQUIRE(delta.stop_reason.empty());

    auto stop = protocol.parse_event(
        "event: message_stop\n"
        "data: {\"type\":\"message_stop\"}\n");
    REQUIRE(stop.done);
    REQUIRE(stop.stop_reason == "max_tokens");
    REQUIRE(stop.completion_tokens == 8096);
}

TEST_CASE("ClaudeProtocol surfaces a classifier refusal explanation",
          "[claude][sse][refusal]") {
    ClaudeProtocol protocol;
    auto delta = protocol.parse_event(
        "event: message_delta\n"
        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"refusal\","
        "\"stop_details\":{\"type\":\"refusal\",\"category\":\"reasoning_extraction\","
        "\"explanation\":\"This request was declined because it asked for hidden reasoning.\"}},"
        "\"usage\":{\"output_tokens\":0}}\n");
    REQUIRE(delta.chunks.size() == 1);
    CHECK(delta.chunks[0].content ==
          "This request was declined because it asked for hidden reasoning.");

    auto stop = protocol.parse_event(
        "event: message_stop\n"
        "data: {\"type\":\"message_stop\"}\n");
    REQUIRE(stop.done);
    CHECK(stop.stop_reason == "refusal");

    ClaudeProtocol category_only;
    auto category = category_only.parse_event(
        "event: message_delta\n"
        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"refusal\","
        "\"stop_details\":{\"type\":\"refusal\",\"category\":\"cyber\",\"explanation\":null}},"
        "\"usage\":{\"output_tokens\":0}}\n");
    REQUIRE(category.chunks.size() == 1);
    CHECK(category.chunks[0].content == "Request declined (cyber).");
}

TEST_CASE("ClaudeProtocol - final event reports incomplete tool call",
          "[claude][sse][integration]") {
    ClaudeProtocol protocol;

    [[maybe_unused]] auto start = protocol.parse_event(
        "event: content_block_start\n"
        "data: {\"type\":\"content_block_start\",\"index\":0,"
        "\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_01\","
        "\"name\":\"read\",\"input\":{}}}\n");
    [[maybe_unused]] auto delta = protocol.parse_event(
        "event: content_block_delta\n"
        "data: {\"type\":\"content_block_delta\",\"index\":0,"
        "\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"path\\\":\"}}\n");
    [[maybe_unused]] auto message_delta = protocol.parse_event(
        "event: message_delta\n"
        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"max_tokens\"},"
        "\"usage\":{\"output_tokens\":128000}}\n");

    auto stop = protocol.parse_event(
        "event: message_stop\n"
        "data: {\"type\":\"message_stop\"}\n");
    REQUIRE(stop.done);
    REQUIRE(stop.stop_reason == "max_tokens");
    REQUIRE(stop.incomplete_tool_call);
    REQUIRE(stop.chunks.empty());
}

TEST_CASE("ClaudeProtocol - parse_event accepts no-space SSE field separators",
          "[claude][sse][parser]") {
    ClaudeProtocol protocol;
    const auto result = protocol.parse_event(
        "event:content_block_delta\n"
        "data:{\"type\":\"content_block_delta\",\"index\":0,"
        "\"delta\":{\"type\":\"text_delta\",\"text\":\"NoSpace\"}}\n");

    REQUIRE_FALSE(result.done);
    REQUIRE(result.chunks.size() == 1);
    REQUIRE(result.chunks[0].content == "NoSpace");
}

TEST_CASE("ClaudeProtocol - parse_event accepts CRLF framing",
          "[claude][sse][parser]") {
    ClaudeProtocol protocol;
    const auto result = protocol.parse_event(
        "event: content_block_delta\r\n"
        "data: {\"type\":\"content_block_delta\",\"index\":0,"
        "\"delta\":{\"type\":\"text_delta\",\"text\":\"CRLF\"}}\r\n");

    REQUIRE_FALSE(result.done);
    REQUIRE(result.chunks.size() == 1);
    REQUIRE(result.chunks[0].content == "CRLF");
}

TEST_CASE("ClaudeProtocol - parse_event falls back to payload type when event line missing",
          "[claude][sse][parser]") {
    ClaudeProtocol protocol;
    const auto result = protocol.parse_event(
        "data: {\"type\":\"content_block_delta\",\"index\":0,"
        "\"delta\":{\"type\":\"text_delta\",\"text\":\"TypeFallback\"}}\n");

    REQUIRE_FALSE(result.done);
    REQUIRE(result.chunks.size() == 1);
    REQUIRE(result.chunks[0].content == "TypeFallback");
}

// ─────────────────────────────────────────────────────────────────────────────
// Bug-fix: Bug 1 — extended thinking forces temperature=1
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("ClaudeSerializer - thinking forces temperature to 1 when request sets other value", "[claude][serializer][thinking]") {
    ClaudeThinkingConfig cfg{.enabled = true, .budget_tokens = 10000};
    auto req = make_simple_request();
    req.temperature = 0.7f;
    auto payload = ClaudeSerializer::serialize(req, 8096, cfg);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("temperature":1)"));
    // The caller-supplied 0.7 must not appear in any form.
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring("0.7"));
}

TEST_CASE("ClaudeSerializer - thinking with no temperature still emits temperature 1", "[claude][serializer][thinking]") {
    ClaudeThinkingConfig cfg{.enabled = true, .budget_tokens = 5000};
    auto payload = ClaudeSerializer::serialize(make_simple_request(), 8096, cfg);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("temperature":1)"));
}

TEST_CASE("ClaudeSerializer - temperature without thinking is passed through unchanged", "[claude][serializer][thinking]") {
    auto req = make_simple_request();
    req.effort = "off";  // no thinking block → temperature not forced to 1
    req.temperature = 0.5f;
    auto payload = ClaudeSerializer::serialize(req);
    // Not forced to 1.
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("temperature":1)"));
    // But temperature must still be present.
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("temperature")"));
}

// ─────────────────────────────────────────────────────────────────────────────
// Bug-fix: Bug 2 — ISO 8601 rate-limit reset timestamps are parsed correctly
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("ClaudeProtocol - ISO 8601 requests_reset parses to nonzero unix timestamp", "[claude][ratelimit]") {
    ClaudeProtocol p;
    cpr::Header hdrs{
        {"anthropic-ratelimit-requests-limit",     "100"},
        {"anthropic-ratelimit-requests-remaining", "80"},
        {"anthropic-ratelimit-requests-reset",     "2025-01-15T12:00:30Z"},
    };
    p.on_response(HttpResponse{200, "", hdrs});
    auto rl = p.last_rate_limit();
    REQUIRE(rl.requests_limit == 100);
    REQUIRE(rl.requests_remaining == 80);
    // Must be a real Unix timestamp, not the broken 0 returned by the old code.
    REQUIRE(rl.requests_reset > 0);
}

TEST_CASE("ClaudeProtocol - ISO 8601 tokens_reset parses to nonzero unix timestamp", "[claude][ratelimit]") {
    ClaudeProtocol p;
    cpr::Header hdrs{
        {"anthropic-ratelimit-tokens-limit",     "50000"},
        {"anthropic-ratelimit-tokens-remaining", "40000"},
        {"anthropic-ratelimit-tokens-reset",     "2025-06-01T00:00:00Z"},
    };
    p.on_response(HttpResponse{200, "", hdrs});
    auto rl = p.last_rate_limit();
    REQUIRE(rl.tokens_limit == 50000);
    REQUIRE(rl.tokens_remaining == 40000);
    REQUIRE(rl.tokens_reset > 0);
}

TEST_CASE("LLMProvider preserves Claude usage windows across partial rate-limit snapshots",
          "[claude][ratelimit]") {
    RateLimitSnapshotProbe provider;

    RateLimitInfo initial;
    initial.requests_limit = 100;
    initial.requests_remaining = 90;
    initial.usage_windows.push_back(UsageWindow{.label = "5h", .utilization = 0.42f});
    initial.usage_windows.push_back(UsageWindow{.label = "7d", .utilization = 0.18f});
    provider.publish(initial);

    RateLimitInfo partial;
    partial.requests_limit = 100;
    partial.requests_remaining = 75;
    provider.publish(partial);

    const auto retained = provider.get_last_rate_limit_info();
    REQUIRE(retained.requests_remaining == 75);
    REQUIRE(retained.usage_windows.size() == 2);
    REQUIRE(retained.usage_windows[0].label == "5h");
    REQUIRE(retained.usage_windows[0].utilization == 0.42f);
    REQUIRE(retained.usage_windows[1].label == "7d");
    REQUIRE(retained.usage_windows[1].utilization == 0.18f);
}

TEST_CASE("LLMProvider replaces Claude usage windows when a fresh snapshot has windows",
          "[claude][ratelimit]") {
    RateLimitSnapshotProbe provider;

    RateLimitInfo initial;
    initial.usage_windows.push_back(UsageWindow{.label = "5h", .utilization = 0.42f});
    provider.publish(initial);

    RateLimitInfo fresh;
    fresh.usage_windows.push_back(UsageWindow{.label = "5h", .utilization = 0.50f});
    fresh.usage_windows.push_back(UsageWindow{.label = "7d", .utilization = 0.20f});
    provider.publish(fresh);

    const auto replaced = provider.get_last_rate_limit_info();
    REQUIRE(replaced.usage_windows.size() == 2);
    REQUIRE(replaced.usage_windows[0].utilization == 0.50f);
    REQUIRE(replaced.usage_windows[1].label == "7d");
}

// ─────────────────────────────────────────────────────────────────────────────
// Bug-fix: Bug 3 — items_schema forwarded for array tool parameters
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("ClaudeSerializer - array tool parameter emits items schema", "[claude][serializer][tools]") {
    ChatRequest req = make_simple_request();
    Tool t;
    t.function.name        = "list_files";
    t.function.description = "List files";
    auto p = make_param("extensions", "array", "File extensions to filter", false);
    p.items_schema = R"({"type":"string"})";
    t.function.parameters.push_back(std::move(p));
    req.tools.push_back(t);
    auto payload = ClaudeSerializer::serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("type":"array")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("items":{"type":"string"})"));
}

TEST_CASE("ClaudeSerializer - non-array parameter without items_schema emits no items field", "[claude][serializer][tools]") {
    ChatRequest req = make_simple_request();
    Tool t;
    t.function.name = "get_value";
    t.function.parameters.push_back(make_param("key", "string", "The key"));
    req.tools.push_back(t);
    auto payload = ClaudeSerializer::serialize(req);
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("items")"));
}

// ─────────────────────────────────────────────────────────────────────────────
// ProviderFactory — creates Claude provider
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("ProviderFactory creates a Claude provider", "[claude][factory]") {
    core::config::ProviderConfig config;
    config.model = "claude-sonnet-4-6";
    auto provider = core::llm::ProviderFactory::create_provider("claude", config);
    REQUIRE(provider != nullptr);
}

TEST_CASE("Claude 5.5 policies are valid without discovery and keep their distinct off modes",
          "[claude][hardening]") {
    for (const auto* model : {"claude-haiku-5-5", "claude-sonnet-5-5"}) {
        for (const auto* effort : {"", "auto", "low", "medium", "high", "xhigh", "max", "off"}) {
            CAPTURE(model, effort);
            auto request = make_simple_request(model);
            request.effort = effort;
            request.temperature = 0.2;
            ClaudeProtocol protocol({.enabled = true, .budget_tokens = 10000});
            protocol.prepare_request(request);
            const auto payload = protocol.serialize(request);
            simdjson::dom::parser parser;
            const auto doc = parser.parse(payload);
            CHECK(doc["max_tokens"].get_int64().value() == 128000);
            CHECK(doc["temperature"].error() == simdjson::NO_SUCH_FIELD);
            CHECK(doc["thinking"]["budget_tokens"].error() == simdjson::NO_SUCH_FIELD);
            if (request.effort == "off") {
                CHECK(doc["thinking"]["type"].get_string().value()
                    == (request.model == "claude-haiku-5-5" ? "disabled" : "between_tools"));
                CHECK(doc["thinking"]["block_binding"].error() == simdjson::NO_SUCH_FIELD);
            } else {
                CHECK(doc["thinking"]["type"].get_string().value() == "adaptive");
                CHECK(doc["thinking"]["display"].get_string().value() == "updates");
                CHECK(doc["thinking"]["block_binding"]["prefix_mismatch_behavior"].get_string().value() == "drop_block");
            }
            if (request.effort == "max" || request.effort == "xhigh") {
                CHECK(doc["output_config"]["effort"].get_string().value() == request.effort);
            }
            const auto beta = protocol.build_headers({}).at("anthropic-beta");
            // Claude Code's main list carries the binding beta even without a binding field.
            CHECK_THAT(beta, Catch::Matchers::ContainsSubstring("thinking-binding-controls-2026-08-01"));
            CHECK_THAT(beta, !Catch::Matchers::ContainsSubstring("oauth-2025-04-20"));
        }
    }
    CHECK(claude_wire_policy("claude-sonnet-5-5").forced_tool_choice_rejected);
    CHECK_FALSE(claude_wire_policy("claude-haiku-5-5").forced_tool_choice_rejected);
    for (const auto* alias : {"haiku", "haiku-5.5", "claude-haiku", "sonnet-5.5"}) {
        auto request = make_simple_request(alias);
        ClaudeProtocol protocol;
        protocol.prepare_request(request);
        CHECK(request.model == (std::string_view(alias).starts_with("sonnet")
            ? "claude-sonnet-5-5" : "claude-haiku-5-5"));
    }
    CHECK(claude_wire_policy("claude-haiku-5-5-20261007").reasoning_bound_to_prefix);
    CHECK(claude_wire_policy("claude-sonnet-5-5[1m]").between_tools_thinking);
    CHECK_FALSE(claude_wire_policy("claude-haiku-4-5").adaptive_thinking);
}

TEST_CASE("Claude replay preserves interleaved native blocks and survives edited histories",
          "[claude][hardening][continuation]") {
    AnthropicSSEParser parser;
    std::vector<ContinuationItem> items;
    const auto consume = [&](std::string_view type, std::string_view json) {
        auto result = parser.process_event(type, json);
        items.insert(items.end(), result.continuation_items.begin(), result.continuation_items.end());
        return result;
    };
    consume("content_block_start", R"({"index":0,"content_block":{"type":"text","text":"First."}})");
    consume("content_block_stop", R"({"index":0})");
    consume("content_block_start", R"({"index":1,"content_block":{"type":"thinking","thinking":"Thought","signature":"signed"}})");
    consume("content_block_stop", R"({"index":1})");
    consume("content_block_start", R"({"index":2,"content_block":{"type":"tool_use","id":"call","name":"read","input":{"path":"a"}}})");
    const auto call = consume("content_block_stop", R"({"index":2})");
    REQUIRE(call.completed_tools.size() == 1);
    consume("message_stop", R"({"type":"message_stop"})");
    auto request = make_simple_request("claude-haiku-5-5");
    request.messages.push_back(Message{.role = "assistant", .content = "First.",
        .tool_calls = call.completed_tools, .continuation_items = items});
    request.messages.push_back(Message{.role = "tool", .content = "file", .tool_call_id = "call"});
    simdjson::dom::parser json;
    const auto payload = ClaudeSerializer::serialize(request);
    const auto doc = json.parse(payload);
    CHECK(doc["messages"].at(1)["content"].at(0)["type"].get_string().value() == "text");
    CHECK(doc["messages"].at(1)["content"].at(1)["signature"].get_string().value() == "signed");
    CHECK(doc["messages"].at(1)["content"].at(2)["type"].get_string().value() == "tool_use");
    request.messages[1].content = "Edited.";
    const auto edited = ClaudeSerializer::serialize(request);
    CHECK_THAT(edited, Catch::Matchers::ContainsSubstring("Edited."));
    CHECK_THAT(edited, !Catch::Matchers::ContainsSubstring("First."));
    request.effort = "off";
    const auto disabled = ClaudeSerializer::serialize(request);
    CHECK_THAT(disabled, !Catch::Matchers::ContainsSubstring("signed"));
    CHECK_THAT(disabled, Catch::Matchers::ContainsSubstring("tool_use"));
}

TEST_CASE("Claude asks for server-side fallback on the first-party API for models that have it",
          "[claude][fallback]") {
    CHECK(claude_wire_policy("claude-fable-5-2").server_side_fallback);
    CHECK(claude_wire_policy("claude-mythos-5-1").server_side_fallback);
    CHECK(claude_wire_policy("claude-fable-5").server_side_fallback);
    CHECK(claude_wire_policy("claude-opus-5").server_side_fallback);
    CHECK(claude_wire_policy("claude-opus-5-5[1m]").server_side_fallback);
    CHECK(claude_wire_policy("claude-sonnet-5-5").server_side_fallback);
    CHECK_FALSE(claude_wire_policy("claude-haiku-5-5").server_side_fallback);
    CHECK_FALSE(claude_wire_policy("claude-sonnet-5").server_side_fallback);
    CHECK_FALSE(claude_wire_policy("claude-opus-4-8").server_side_fallback);

    const auto send = [](std::string_view model, std::string_view base_url) {
        ClaudeProtocol protocol;
        auto request = make_simple_request(std::string(model));
        protocol.prepare_request(request);
        protocol.prepare_context(request, base_url, {}, [] { return false; }, {});
        return std::pair{protocol.serialize(request), protocol.build_headers({}).at("anthropic-beta")};
    };
    const auto [body, betas] = send("claude-fable-5-2", "https://api.anthropic.com");
    CHECK_THAT(body, Catch::Matchers::ContainsSubstring(R"("fallbacks":"default")"));
    CHECK_THAT(betas, Catch::Matchers::ContainsSubstring("server-side-fallback-2026-07-01"));
    for (const auto& [model, base_url] : {std::pair{"claude-fable-5-2", "https://proxy.example/v1"},
                                          std::pair{"claude-fable-5-2", "http://api.anthropic.com"},
                                          std::pair{"claude-haiku-5-5", "https://api.anthropic.com"}}) {
        CAPTURE(model, base_url);
        const auto [plain_body, plain_betas] = send(model, base_url);
        CHECK_THAT(plain_body, !Catch::Matchers::ContainsSubstring("fallbacks"));
        CHECK_THAT(plain_betas, !Catch::Matchers::ContainsSubstring("server-side-fallback"));
    }
}

TEST_CASE("A server-side fallback mid-output hands the turn over and replays by the echo rules",
          "[claude][fallback][continuation]") {
    AnthropicSSEParser parser;
    parser.hold_until_stop(true);
    std::vector<ContinuationItem> items;
    std::vector<ToolCall> tools;
    std::string text;
    const auto consume = [&](std::string_view type, std::string_view json) {
        auto result = parser.process_event(type, json);
        CHECK_FALSE(result.stream_error);
        text += result.text;
        items.insert(items.end(), result.continuation_items.begin(), result.continuation_items.end());
        tools.insert(tools.end(), result.completed_tools.begin(), result.completed_tools.end());
        return result;
    };
    // The declining model: text, signed reasoning, a client tool call, a
    // server tool call with its result, and one left unpaired.
    consume("content_block_start", R"({"index":0,"content_block":{"type":"thinking","thinking":"Before","signature":"old"}})");
    consume("content_block_stop", R"({"index":0})");
    consume("content_block_start", R"({"index":1,"content_block":{"type":"text","text":"Partial "}})");
    consume("content_block_stop", R"({"index":1})");
    consume("content_block_start", R"({"index":2,"content_block":{"type":"tool_use","id":"declined","name":"read","input":{"path":"a"}}})");
    consume("content_block_stop", R"({"index":2})");
    consume("content_block_start", R"({"index":3,"content_block":{"type":"server_tool_use","id":"srv_paired","name":"advisor","input":{}}})");
    consume("content_block_start", R"({"index":4,"content_block":{"type":"advisor_tool_result","tool_use_id":"srv_paired","content":{"type":"advisor_result","text":"ok"}}})");
    consume("content_block_start", R"({"index":5,"content_block":{"type":"server_tool_use","id":"srv_unpaired","name":"advisor","input":{}}})");
    // Its last tool call is cut short when the turn is handed over.
    consume("content_block_start", R"({"index":6,"content_block":{"type":"tool_use","id":"cut","name":"read"}})");
    consume("content_block_delta", R"({"index":6,"delta":{"type":"input_json_delta","partial_json":"{\"pa"}})");
    consume("content_block_stop", R"({"index":6})");
    CHECK(tools.empty());
    CHECK(items.empty());

    consume("content_block_start", R"({"index":7,"content_block":{"type":"fallback","from":{"model":"claude-fable-5-2"},"to":{"model":"claude-opus-4-8"},"trigger":{"type":"refusal","category":"cyber"}}})");
    consume("content_block_stop", R"({"index":7})");
    // The fallback model continues the text, reasons and calls a tool.
    consume("content_block_start", R"({"index":8,"content_block":{"type":"text","text":"rest."}})");
    consume("content_block_stop", R"({"index":8})");
    consume("content_block_start", R"({"index":9,"content_block":{"type":"thinking","thinking":"After","signature":"new"}})");
    consume("content_block_stop", R"({"index":9})");
    consume("content_block_start", R"({"index":10,"content_block":{"type":"tool_use","id":"served","name":"read","input":{"path":"b"}}})");
    consume("content_block_stop", R"({"index":10})");
    CHECK(tools.empty());
    consume("message_delta", R"({"delta":{"stop_reason":"tool_use"}})");
    const auto stop = consume("message_stop", R"({"type":"message_stop"})");
    CHECK(stop.done);

    CHECK(text == "Partial rest.");
    REQUIRE(tools.size() == 1);
    CHECK(tools[0].id == "served");
    const auto content = std::ranges::find_if(items, [](const auto& item) { return item.kind == "assistant_content"; });
    REQUIRE(content != items.end());
    CHECK(std::ranges::count_if(items, [](const auto& item) { return item.kind == "thinking"; }) == 1);
    simdjson::dom::parser json;
    const auto blocks = json.parse(content->payload)["content"].get_array().value();
    std::vector<std::string> types;
    for (const auto block : blocks) types.emplace_back(block["type"].get_string().value());
    CHECK(types == std::vector<std::string>{"text", "server_tool_use", "advisor_tool_result", "fallback",
                                            "text", "thinking", "tool_use"});
    CHECK_THAT(content->payload, !Catch::Matchers::ContainsSubstring("declined"));
    CHECK_THAT(content->payload, !Catch::Matchers::ContainsSubstring("srv_unpaired"));
    CHECK_THAT(content->payload, !Catch::Matchers::ContainsSubstring(R"("signature":"old")"));

    // The next request echoes the turn natively, fallback block in place.
    auto request = make_simple_request("claude-fable-5-2");
    request.messages.push_back(Message{.role = "assistant", .content = text, .tool_calls = tools,
                                       .continuation_items = items});
    request.messages.push_back(Message{.role = "tool", .content = "file", .tool_call_id = "served"});
    const auto payload = ClaudeSerializer::serialize(request);
    CHECK_THAT(payload, Catch::Matchers::ContainsSubstring(R"("type":"fallback")"));
    CHECK_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("signature":"old")"));
}

TEST_CASE("A held tool call with broken arguments fails only when no fallback follows",
          "[claude][fallback][sse]") {
    AnthropicSSEParser parser;
    parser.hold_until_stop(true);
    parser.process_event("content_block_start", R"({"index":0,"content_block":{"type":"tool_use","id":"cut","name":"read"}})");
    parser.process_event("content_block_delta", R"({"index":0,"delta":{"type":"input_json_delta","partial_json":"{\"pa"}})");
    CHECK_FALSE(parser.process_event("content_block_stop", R"({"index":0})").stream_error);
    const auto stop = parser.process_event("message_stop", R"({"type":"message_stop"})");
    CHECK(stop.stream_error);
    CHECK(stop.error_type == "invalid_tool_input");
    CHECK(stop.completed_tools.empty());
}

TEST_CASE("Claude parser keeps cache accounting and clears it between attempts", "[claude][hardening][usage]") {
    ClaudeProtocol protocol;
    (void)protocol.parse_event("event: message_start\ndata: {\"message\":{\"usage\":{\"input_tokens\":100,\"cache_read_input_tokens\":300,\"cache_creation_input_tokens\":200}}}\n\n");
    (void)protocol.parse_event("event: message_delta\ndata: {\"usage\":{\"output_tokens\":42}}\n\n");
    const auto complete = protocol.parse_event("event: message_stop\ndata: {}\n\n");
    REQUIRE(complete.done);
    CHECK(complete.prompt_tokens == 600);
    CHECK(complete.cached_prompt_tokens == 300);
    CHECK(complete.cache_creation_prompt_tokens == 200);
    CHECK(complete.completion_tokens == 42);
    protocol.reset_state();
    const auto fresh = protocol.parse_event("event: message_stop\ndata: {}\n\n");
    CHECK(fresh.prompt_tokens == 0);
    CHECK(fresh.cached_prompt_tokens == 0);
    CHECK(fresh.cache_creation_prompt_tokens == 0);
}

TEST_CASE("Claude parser refuses corrupted tools and mismatched block stops", "[claude][hardening][sse]") {
    AnthropicSSEParser parser;
    parser.process_event("content_block_start", R"({"index":2,"content_block":{"type":"tool_use","id":"call","name":"read"}})");
    CHECK(parser.process_event("content_block_stop", R"({"index":1})").completed_tools.empty());
    parser.process_event("content_block_delta", R"({"index":1,"delta":{"type":"input_json_delta","partial_json":"{}"}})");
    parser.process_event("content_block_delta", R"({"index":2,"delta":{"type":"input_json_delta","partial_json":"{\"path\":"}})");
    const auto malformed = parser.process_event("content_block_stop", R"({"index":2})");
    CHECK(malformed.stream_error);
    CHECK(malformed.completed_tools.empty());
    CHECK(parser.process_event("message_delta", "not json").stream_error);
    CHECK_FALSE(parser.process_event("future_event", "not json").stream_error);
}

TEST_CASE("Claude structured outputs share output_config with effort and reject malformed schemas", "[claude][hardening][schema]") {
    auto request = make_simple_request("claude-haiku-5-5");
    request.effort = "medium";
    request.response_format = {.type = ResponseFormat::Type::JsonSchema,
        .schema = R"({"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false})"};
    const auto payload = ClaudeSerializer::serialize(request);
    simdjson::dom::parser parser;
    const auto doc = parser.parse(payload);
    CHECK(doc["output_config"]["effort"].get_string().value() == "medium");
    CHECK(doc["output_config"]["format"]["type"].get_string().value() == "json_schema");
    CHECK(doc["output_config"]["format"]["schema"]["properties"]["ok"]["type"].get_string().value() == "boolean");
    request.response_format.schema = "broken";
    CHECK_THROWS_AS(ClaudeSerializer::serialize(request), std::invalid_argument);
    request.response_format = {};
    ClaudeProtocol protocol;
    protocol.prepare_request(request);
    core::auth::AuthInfo auth;
    auth.headers["Anthropic-Beta"] = "custom-beta";
    CHECK_THAT(protocol.build_headers(auth).at("anthropic-beta"), Catch::Matchers::ContainsSubstring("custom-beta"));
}

// ─────────────────────────────────────────────────────────────────────────────
// Claude Code billing attribution. 2.1.302 values come from cortexkit/commons
// test-vectors/claude-oauth-wire (anthropic-policy 0.1.2); the 2.1.322 values
// were read from requests that binary sent to a local endpoint and stay pinned
// to that version. 2.1.353 adds a suffix captured from the installed client.
// ─────────────────────────────────────────────────────────────────────────────

namespace {

/// The body with its billing `cch` reset to the unsigned placeholder.
std::string unsigned_billing_body(std::string body) {
    const auto marker = body.find("x-anthropic-billing-header: cc_version=");
    REQUIRE(marker != std::string::npos);
    const auto token = body.find("cch=", marker);
    REQUIRE(token != std::string::npos);
    body.replace(token + 4, 5, "00000");
    return body;
}

} // namespace

TEST_CASE("Claude billing primitives match the Claude Code vectors", "[claude][billing]") {
    CHECK(std::format("{:05x}", claude::xxh64("hello world test message", 0x4d659218e32a3268ULL) & 0xFFFFFULL)
          == "cc124");
    const std::pair<std::string_view, std::string_view> suffixes[] = {
        {"Summarise the README in two sentences.", "f6a"},
        {"Find where the retry limit is configured.", "0b6"},
        {"Plan the database migration.", "0c6"},
        {"Rename the helper function and update its callers.", "73f"},
        {"What does the README say?", "0b6"},
        {"Run the unit tests and report failures.", "44d"},
        {"Extract the package name and version as JSON.", "c63"},
    };
    for (const auto& [text, suffix] : suffixes) {
        CAPTURE(text);
        CHECK(claude::version_suffix(text, "2.1.302") == suffix);
    }
    const std::pair<std::string_view, std::string_view> pinned_suffixes[] = {
        {"Summarise the README in two sentences.", "ae9"},
        {"Find where the retry limit is configured.", "6a4"},
        {"Plan the database migration.", "0b8"},
        {"Rename the helper function and update its callers.", "5bf"},
    };
    for (const auto& [text, suffix] : pinned_suffixes) {
        CAPTURE(text);
        CHECK(claude::version_suffix(text, "2.1.322") == suffix);
    }
    CHECK(claude::version_suffix("Reply with exactly OK.", "2.1.353") == "1a6");
    CHECK(claude::billing_block("Summarise the README in two sentences.")
          == "x-anthropic-billing-header: cc_version=2.1.353.959; cc_entrypoint=cli; cch=00000;");
}

TEST_CASE("Claude body signing reproduces the Claude Code 2.1.302 vectors", "[claude][billing]") {
    const std::pair<std::string_view, std::string_view> vectors[] = {
        {R"VEC({"model":"claude-opus-5-5","messages":[{"role":"user","content":[{"type":"text","text":"Find where the retry limit is configured.","cache_control":{"type":"ephemeral","ttl":"1h"}}]},{"role":"assistant","content":[{"type":"thinking","thinking":"The user wants the retry limit location.","signature":"SIGNATURE_PLACEHOLDER_0001"},{"type":"text","text":"It is set in src/config.ts as MAX_RETRIES = 3.","cache_control":{"type":"ephemeral","ttl":"1h"}}]},{"role":"user","content":[{"type":"text","text":"Raise it to 5 and explain the trade-off.","cache_control":{"type":"ephemeral","ttl":"1h"}}]}],"system":[{"type":"text","text":"x-anthropic-billing-header: cc_version=2.1.302.0b6; cc_entrypoint=cli; cch=24c5d; cc_prev_req=req_PLACEHOLDER0000000000000001; cc_prompt_id=33333333-3333-4333-8333-333333333333; cc_turn_origin=human; cc_prompt_index=2; cc_turn_index=2;"},{"type":"text","text":"You are Claude Code, Anthropic's official CLI for Claude."},{"type":"text","text":"You are an interactive CLI tool that helps users with software engineering tasks. Use the instructions below and the tools available to you to assist the user.\n\nOnly refuse if the assistant honestly cannot help with the request."},{"type":"text","text":"Environment context you are running in:\n<env>\n  Working directory: /work/demo\n  Is directory a git repo: yes\n  Platform: darwin\n  Today's date: Thu Oct 15 2026\n</env>","cache_control":{"type":"ephemeral","ttl":"1h"}}],"metadata":{"user_id":"{\"device_id\":\"0000000000000000000000000000000000000000000000000000000000000000\",\"account_uuid\":\"00000000-0000-4000-8000-000000000000\",\"session_id\":\"11111111-1111-4111-8111-111111111111\"}"},"max_tokens":32000,"thinking":{"type":"adaptive","display":"summarized","block_binding":{"prefix_mismatch_behavior":"drop_block"}},"output_config":{"effort":"high"},"diagnostics":{"previous_message_id":"msg_PLACEHOLDER0000000000000001"},"stream":true,"fallbacks":"default"})VEC", "24c5d"},
        {R"VEC({"model":"claude-sonnet-5-5","messages":[{"role":"user","content":[{"type":"text","text":"Rename the helper function and update its callers."}]}],"system":[{"type":"text","text":"x-anthropic-billing-header: cc_version=2.1.302.73f; cc_entrypoint=cli; cch=455aa; cc_prompt_id=33333333-3333-4333-8333-333333333333; cc_turn_origin=human; cc_prompt_index=1; cc_turn_index=1;"},{"type":"text","text":"You are Claude Code, Anthropic's official CLI for Claude."},{"type":"text","text":"You are an interactive CLI tool that helps users with software engineering tasks. Use the instructions below and the tools available to you to assist the user.\n\nOnly refuse if the assistant honestly cannot help with the request."},{"type":"text","text":"Environment context you are running in:\n<env>\n  Working directory: /work/demo\n  Is directory a git repo: yes\n  Platform: darwin\n  Today's date: Thu Oct 15 2026\n</env>"}],"metadata":{"user_id":"{\"device_id\":\"0000000000000000000000000000000000000000000000000000000000000000\",\"account_uuid\":\"00000000-0000-4000-8000-000000000000\",\"session_id\":\"11111111-1111-4111-8111-111111111111\"}"},"max_tokens":32000,"thinking":{"type":"between_tools"},"output_config":{"effort":"high"},"diagnostics":{"previous_message_id":null},"stream":true,"cache_control":{"type":"ephemeral","ttl":"1h"}})VEC", "455aa"},
    };
    for (const auto& [signed_body, cch] : vectors) {
        auto body = unsigned_billing_body(std::string(signed_body));
        CHECK(claude::body_signature(body) == std::string(cch));
        claude::sign_body(body);
        CHECK(body == signed_body);
    }
}

TEST_CASE("Claude body signing hashes the JSON.stringify form", "[claude][billing]") {
    // Filo writes doubles with std::to_string and may escape differently; the
    // signature is taken over the JavaScript re-serialization, without
    // max_tokens and with an empty model.
    const std::string body =
        R"({"model":"claude-x","stream":true,"max_tokens":32000,"temperature":0.200000,)"
        R"("big":1e21,"small":0.0000001,"neg":-2.50,"text":"\u00e9\u0001\/"})";
    const std::string canonical =
        "{\"model\":\"\",\"stream\":true,\"temperature\":0.2,"
        "\"big\":1e+21,\"small\":1e-7,\"neg\":-2.5,\"text\":\"\xC3\xA9\\u0001/\"}";
    CHECK(claude::body_signature(body)
          == std::format("{:05x}", claude::xxh64(canonical, 0x4d659218e32a3268ULL) & 0xFFFFFULL));
    CHECK_FALSE(claude::body_signature("not json").has_value());
}

TEST_CASE("Claude requests carry a signed Claude Code billing block", "[claude][billing][serializer]") {
    ChatRequest req;
    req.model = "claude-sonnet-4-6";
    req.temperature = 0.2;
    req.messages = {{.role = "system", .content = "You are helpful."},
                    {.role = "user", .content = "Summarise the README in two sentences."}};
    const auto payload = ClaudeSerializer::serialize(req);
    CHECK_THAT(payload, Catch::Matchers::ContainsSubstring(
        "x-anthropic-billing-header: cc_version=2.1.353.959; cc_entrypoint=cli; cch="));
    CHECK_THAT(payload, !Catch::Matchers::ContainsSubstring("cch=00000;"));
    const auto token = payload.find("cch=") + 4;
    CHECK(claude::body_signature(unsigned_billing_body(payload)) == payload.substr(token, 5));

    ChatRequest parts;
    parts.model = "claude-sonnet-4-6";
    parts.messages = {{.role = "user",
                       .content_parts = {{.type = ContentPartType::Text, .text = "<system-reminder>ctx</system-reminder>"},
                                         {.type = ContentPartType::Text, .text = "Run the unit tests and report failures."}}},
                      {.role = "assistant", .content = "Done."},
                      {.role = "user", .content = "Thanks"}};
    CHECK(claude::first_user_text(parts) == "Run the unit tests and report failures.");
    parts.messages.front().content_parts.front().text = "x <command-name>/review</command-name>";
    CHECK(claude::first_user_text(parts) == "<command-name>/review</command-name>");
}


TEST_CASE("Claude Code beta lists match the 2.1.353 capture per model", "[claude][client][headers]") {
    // Interactive 2.1.353 capture against api.anthropic.com, minus the
    // account- and host-dependent betas (afk-mode, dangerous-tool-use,
    // fine-grained-tool-streaming, server-side-fallback, fast-mode).
    for (const auto* model : {"claude-fable-5-2", "claude-mythos-5-2", "claude-fable-5-1",
                              "claude-opus-5-6", "claude-sonnet-5-6",
                              "claude-opus-5-5", "claude-sonnet-5-5",
                              "claude-opus-5-5[1m]", "claude-sonnet-5-5-20261001"}) {
        CAPTURE(model);
        CHECK(join_betas(claude::main_request_betas(model, true, false)) == kPerTurnMainBetas);
    }
    CHECK(join_betas(claude::main_request_betas("claude-haiku-5-5", true, false))
          == "oauth-2025-04-20,interleaved-thinking-2025-05-14,"
             "context-management-2025-06-27,prompt-caching-scope-2026-01-05,claude-code-20250219,"
             "per-turn-control-2026-07-01,mid-conversation-tool-changes-2026-07-01,tool-provenance-2026-10-26,"
             "thinking-token-count-2026-05-13,advanced-tool-use-2025-11-20,"
             "mid-conversation-system-clear-at-2026-08-21,effort-2025-11-24,thinking-binding-controls-2026-08-01,"
             "thinking-display-updates-2026-08-18,extended-cache-ttl-2025-04-11,cache-diagnosis-2026-04-07");
    CHECK(join_betas(claude::main_request_betas("claude-opus-4-8", true, true))
          == "claude-code-20250219,oauth-2025-04-20,interleaved-thinking-2025-05-14,"
             "context-management-2025-06-27,prompt-caching-scope-2026-01-05,mid-conversation-tool-changes-2026-07-01,"
             "tool-provenance-2026-10-26,thinking-token-count-2026-05-13,advanced-tool-use-2025-11-20,mid-conversation-system-clear-at-2026-08-21,effort-2025-11-24,"
             "thinking-binding-controls-2026-08-01,thinking-display-updates-2026-08-18,"
             "extended-cache-ttl-2025-04-11,structured-outputs-2025-12-15,cache-diagnosis-2026-04-07");
    // Without OAuth only the OAuth beta goes; a near-miss id keeps the default list.
    const auto api_key = join_betas(claude::main_request_betas("claude-fable-5-10", false, false));
    CHECK_THAT(api_key, !Catch::Matchers::ContainsSubstring("oauth-2025-04-20"));
    CHECK_THAT(api_key, !Catch::Matchers::ContainsSubstring("per-turn-control"));
    CHECK(api_key.starts_with("claude-code-20250219,interleaved-thinking-2025-05-14,"));
}

TEST_CASE("Claude requests carry Claude Code's client headers and URL", "[claude][client][headers]") {
    ClaudeProtocol protocol;
    auto request = make_simple_request("claude-sonnet-5-5");
    request.session_id = "client-headers-session";
    protocol.prepare_request(request);

    core::auth::AuthInfo auth;
    auth.properties["oauth"] = "1";
    auth.headers["Authorization"] = "Bearer test-token";
    auto headers = protocol.build_headers(auth);
    headers["Accept"] = "text/event-stream"; // What HttpLLMProvider sets before the hook.
    protocol.prepare_headers(headers, request, "https://api.anthropic.com");

    CHECK(headers.at("User-Agent") == "claude-cli/2.1.353 (external, cli)");
    CHECK(headers.at("x-app") == "cli");
    CHECK(headers.at("anthropic-dangerous-direct-browser-access") == "true");
    CHECK(headers.at("anthropic-version") == "2023-06-01");
    CHECK(headers.at("Accept") == "application/json");
    CHECK(headers.at("x-claude-code-request-class") == "main");
    CHECK(headers.at("x-claude-1p-request-class") == "main");
    CHECK(headers.at("x-claude-code-sandy-plover") == "[]");
    CHECK(headers.at("x-stainless-lang") == "js");
    CHECK(headers.at("x-stainless-package-version") == "0.128.0");
    CHECK(headers.at("x-stainless-runtime") == "node");
    CHECK(headers.at("x-stainless-runtime-version") == "v26.12.1");
    CHECK(headers.at("x-stainless-timeout") == "600");
    CHECK(headers.at("x-stainless-os") == claude::stainless_os());
    CHECK(headers.at("x-stainless-arch") == claude::stainless_arch());
    CHECK(headers.at("x-stainless-retry-count") == "0");
    CHECK(headers.at("anthropic-beta") == kPerTurnToollessBetas);

    const auto session = headers.at("x-claude-code-session-id");
    const auto prompt = headers.at("x-claude-code-prompt-id");
    const auto client_request = headers.at("x-client-request-id");
    CHECK(session.size() == 36);
    CHECK(prompt.size() == 36);
    CHECK(client_request.size() == 36);
    CHECK_THAT(protocol.serialize(request), Catch::Matchers::ContainsSubstring("cc_prompt_id=" + prompt + ";"));

    // A retry keeps the request ids and counts the attempt.
    protocol.reset_attempt_state();
    auto retry = protocol.build_headers(auth);
    protocol.prepare_headers(retry, request, "https://api.anthropic.com");
    CHECK(retry.at("x-stainless-retry-count") == "1");
    CHECK(retry.at("x-client-request-id") == client_request);
    CHECK(retry.at("x-claude-code-prompt-id") == prompt);

    // The next request of the same conversation keeps the session id, gets a
    // new client request id, and keeps the prompt id while the prompt is the same.
    ClaudeProtocol next;
    next.prepare_request(request);
    auto next_headers = next.build_headers(auth);
    next.prepare_headers(next_headers, request, "https://api.anthropic.com");
    CHECK(next_headers.at("x-claude-code-session-id") == session);
    CHECK(next_headers.at("x-claude-code-prompt-id") == prompt);
    CHECK(next_headers.at("x-client-request-id") != client_request);

    CHECK(protocol.build_url("https://api.anthropic.com", request.model)
          == "https://api.anthropic.com/v1/messages?beta=true");
    CHECK(protocol.build_url("https://proxy.example/v1", request.model)
          == "https://proxy.example/v1/messages?beta=true");
}

TEST_CASE("Claude first-party telemetry headers and metadata entrypoint follow the URL",
          "[claude][client][headers][regression]") {
    ClaudeProtocol first_party;
    auto request = make_simple_request("claude-sonnet-5-5");
    request.session_id = "first-party-identity-session";
    request.auth_properties["device_id"] = std::string(64, 'a');
    first_party.prepare_request(request);
    const auto first_party_body = first_party.serialize(request);
    CHECK_THAT(first_party_body, Catch::Matchers::ContainsSubstring(std::string(64, 'a')));
    CHECK_THAT(first_party_body, !Catch::Matchers::ContainsSubstring("cc_entrypoint\\\""));

    ClaudeProtocol custom;
    custom.prepare_request(request);
    custom.prepare_context(request, "https://proxy.example/v1", {}, {}, {});
    auto headers = custom.build_headers({});
    custom.prepare_headers(headers, request, "https://proxy.example/v1");
    CHECK(headers.count("x-claude-code-request-class") == 0);
    CHECK(headers.count("x-claude-1p-request-class") == 0);
    CHECK(headers.count("x-claude-code-sandy-plover") == 0);
    CHECK(headers.count("x-claude-code-prompt-id") == 0);
    CHECK(headers.count("x-client-request-id") == 0);
    CHECK(headers.count("x-claude-code-session-id") == 1);
    CHECK_THAT(custom.serialize(request), Catch::Matchers::ContainsSubstring(
        R"(\"cc_entrypoint\":\"cli\")"));
}

TEST_CASE("Claude advanced-tool-use beta follows the offered tools",
          "[claude][client][headers][regression]") {
    const auto with_tools = join_betas(claude::main_request_betas("claude-sonnet-5-5", true, false, true));
    const auto without_tools = join_betas(claude::main_request_betas("claude-sonnet-5-5", true, false, false));
    CHECK(with_tools == kPerTurnMainBetas);
    CHECK(without_tools == kPerTurnToollessBetas);
}

TEST_CASE("A claude_code_version_too_old rejection is retried once at the required version",
          "[claude][client][version]") {
    struct Reset {
        ~Reset() { claude::reset_adopted_version(); }
    } reset;
    const auto too_old = [](std::string_view sent, std::string_view required) {
        return std::format(
            R"({{"type":"error","error":{{"type":"invalid_request_error","message":"Claude Code {} does not )"
            R"(support this model; version {} or newer is required.","details":{{"error_code":)"
            R"("claude_code_version_too_old"}}}}}})",
            sent, required);
    };

    const cpr::Header no_headers;
    ClaudeProtocol protocol;
    auto request = make_simple_request("claude-sonnet-5-5");
    request.session_id = "version-adoption-session";
    protocol.prepare_request(request);
    core::auth::AuthInfo auth;
    auth.properties["oauth"] = "1";

    // Not the version error, an older or malformed requirement: no rebuild.
    const auto body = too_old("2.1.353", "2.1.354");
    CHECK_FALSE(protocol.rebuilds_after_rejection(HttpResponse{400, "{}", no_headers}));
    CHECK_FALSE(protocol.rebuilds_after_rejection(HttpResponse{400, too_old("2.1.353", "2.1.300"), no_headers}));
    CHECK_FALSE(protocol.rebuilds_after_rejection(HttpResponse{400, too_old("2.1.353", "2.1"), no_headers}));
    CHECK_FALSE(protocol.rebuilds_after_rejection(HttpResponse{500, body, no_headers}));
    CHECK(claude::claude_code_version() == "2.1.353");

    REQUIRE(protocol.rebuilds_after_rejection(HttpResponse{400, body, no_headers}));
    CHECK(claude::claude_code_version() == "2.1.354");
    CHECK(protocol.build_headers(auth).at("User-Agent") == "claude-cli/2.1.354 (external, cli)");
    CHECK_THAT(protocol.serialize(request), Catch::Matchers::ContainsSubstring("cc_version=2.1.354."));
    // The same rejection at the version just adopted ends the ladder.
    CHECK_FALSE(protocol.rebuilds_after_rejection(HttpResponse{400, body, no_headers}));

    // A request that went out at the stale version still retries, and adoption
    // never moves backwards.
    claude::reset_adopted_version();
    ClaudeProtocol stale;
    stale.prepare_request(request);
    CHECK(claude::adopt_required_version(too_old("2.1.353", "2.1.355"), "2.1.353"));
    CHECK(stale.rebuilds_after_rejection(HttpResponse{400, body, no_headers}));
    CHECK(claude::claude_code_version() == "2.1.355");
    // The code alone, in the message, is also recognised.
    claude::reset_adopted_version();
    CHECK(claude::adopt_required_version(
        R"({"error":{"message":"claude_code_version_too_old: version 3.0.0 or newer is required"}})", "2.1.353"));
    CHECK(claude::claude_code_version() == "3.0.0");
}

TEST_CASE("Claude billing lineage follows the Claude Code vectors", "[claude][billing][lineage]") {
    CHECK(claude::billing_block("Summarise the README in two sentences.",
                                {.prompt_id = "33333333-3333-4333-8333-333333333333", .prompt_index = 1})
          == "x-anthropic-billing-header: cc_version=2.1.353.959; cc_entrypoint=cli; cch=00000; "
             "cc_prompt_id=33333333-3333-4333-8333-333333333333; cc_turn_origin=human; cc_prompt_index=1; "
             "cc_turn_index=1;");
    CHECK(claude::billing_block("Find where the retry limit is configured.",
                                {.previous_request_id = "req_PLACEHOLDER0000000000000001",
                                 .prompt_id = "33333333-3333-4333-8333-333333333333",
                                 .prompt_index = 2})
          == "x-anthropic-billing-header: cc_version=2.1.353.626; cc_entrypoint=cli; cch=00000; "
             "cc_prev_req=req_PLACEHOLDER0000000000000001; cc_prompt_id=33333333-3333-4333-8333-333333333333; "
             "cc_turn_origin=human; cc_prompt_index=2; cc_turn_index=2;");
    // An invalid request id is dropped; no prompt id means no prompt fields.
    CHECK(claude::billing_block("short", {.previous_request_id = "req_short", .prompt_index = 3})
          == claude::billing_block("short"));
    CHECK(claude::is_valid_request_id("req_011CUabcdEFGH"));
    CHECK_FALSE(claude::is_valid_request_id("msg_011CUabcdEFGH"));
}

TEST_CASE("Claude conversations carry request lineage, metadata and diagnostics",
          "[claude][billing][lineage][serializer]") {
    auto request = make_simple_request("claude-opus-5-5");
    request.session_id = "lineage-session-" + core::utils::random_uuid_v4();
    request.auth_properties["account_id"] = "00000000-0000-4000-8000-000000000000";

    ClaudeProtocol first;
    first.prepare_request(request);
    const auto first_payload = first.serialize(request);
    simdjson::dom::parser parser;
    auto doc = parser.parse(first_payload);
    CHECK(doc["diagnostics"]["previous_message_id"].is_null());
    std::string_view user_id;
    REQUIRE(doc["metadata"]["user_id"].get(user_id) == simdjson::SUCCESS);
    simdjson::dom::parser user_parser;
    const auto identity = user_parser.parse(std::string(user_id));
    CHECK(std::string_view(identity["device_id"].get_string().value()) == claude::device_id());
    CHECK(identity["device_id"].get_string().value().size() == 64);
    CHECK(identity["account_uuid"].get_string().value() == "00000000-0000-4000-8000-000000000000");
    std::string session(identity["session_id"].get_string().value());
    CHECK_THAT(first_payload, Catch::Matchers::ContainsSubstring("cc_turn_origin=human; cc_prompt_index=1; cc_turn_index=1;"));
    CHECK_THAT(first_payload, !Catch::Matchers::ContainsSubstring("cc_prev_req="));

    // The response names the request and the message.
    const cpr::Header response_headers{{"request-id", "req_011CUlineageTest01"}};
    first.on_response({200, "", response_headers});
    (void)first.parse_event(
        "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_011CUlineage\","
        "\"type\":\"message\",\"role\":\"assistant\",\"usage\":{\"input_tokens\":1,\"output_tokens\":0}}}\n\n");

    // A follow-up for the same prompt (a tool round) keeps the prompt id.
    const auto prompt_id = [](std::string_view payload) {
        const auto start = payload.find("cc_prompt_id=") + 13;
        return std::string(payload.substr(start, 36));
    };
    request.messages.push_back({.role = "assistant", .content = "Working on it."});
    ClaudeProtocol second;
    second.prepare_request(request);
    const auto second_payload = second.serialize(request);
    CHECK_THAT(second_payload, Catch::Matchers::ContainsSubstring("cc_prev_req=req_011CUlineageTest01;"));
    CHECK(prompt_id(second_payload) == prompt_id(first_payload));
    simdjson::dom::parser second_parser;
    auto second_doc = second_parser.parse(second_payload);
    CHECK(second_doc["diagnostics"]["previous_message_id"].get_string().value() == "msg_011CUlineage");

    // A new user prompt gets a new prompt id and the next index.
    request.messages.push_back({.role = "user", .content = "And now the tests."});
    ClaudeProtocol third;
    third.prepare_request(request);
    const auto third_payload = third.serialize(request);
    CHECK(prompt_id(third_payload) != prompt_id(first_payload));
    CHECK_THAT(third_payload, Catch::Matchers::ContainsSubstring("cc_prompt_index=2; cc_turn_index=2;"));
    CHECK_THAT(third_payload, Catch::Matchers::ContainsSubstring(session));

    // A failed response is not lineage.
    third.on_response({500, "", cpr::Header{{"request-id", "req_011CUfailedRequest"}}});
    ClaudeProtocol fourth;
    fourth.prepare_request(request);
    CHECK_THAT(fourth.serialize(request), Catch::Matchers::ContainsSubstring("cc_prev_req=req_011CUlineageTest01;"));

    // 2.1.353 still identifies the device and session when OAuth did not name
    // an account; account_uuid is empty rather than dropping metadata.
    request.auth_properties.clear();
    const auto anonymous_payload = fourth.serialize(request);
    CHECK_THAT(anonymous_payload, Catch::Matchers::ContainsSubstring(R"(\"account_uuid\":\"\")"));
    CHECK_THAT(anonymous_payload, Catch::Matchers::ContainsSubstring(R"(\"session_id\":\")" + session));
}

TEST_CASE("Claude bodies go out in Claude Code's field order and stay signed", "[claude][billing][serializer]") {
    ClaudeProtocol protocol;
    auto request = make_simple_request("claude-opus-5-5");
    request.session_id = "order-session";
    request.auth_properties["account_id"] = "00000000-0000-4000-8000-000000000000";
    protocol.prepare_request(request);
    const auto payload = protocol.serialize(request);

    simdjson::dom::parser parser;
    simdjson::dom::object root = parser.parse(payload).get_object();
    std::vector<std::string> keys;
    for (const auto field : root) keys.emplace_back(field.key);
    const std::vector<std::string> order{"model", "messages", "system", "metadata", "max_tokens", "thinking",
                                         "context_management", "output_config", "diagnostics", "stream"};
    std::vector<std::ptrdiff_t> positions;
    for (const auto& key : keys) {
        const auto it = std::ranges::find(order, key);
        CHECK(it != order.end());
        positions.push_back(it - order.begin());
    }
    CHECK(std::ranges::is_sorted(positions));
    CHECK(payload.starts_with(R"({"model":"claude-opus-5-5","messages":[)"));

    const auto token = payload.find("cch=") + 4;
    CHECK(claude::body_signature(unsigned_billing_body(payload)) == payload.substr(token, 5));
}

TEST_CASE("Claude request bodies are gzipped the way Claude Code sends them", "[claude][client][gzip]") {
    ScopedEnv env{{"HTTPS_PROXY", nullptr}, {"https_proxy", nullptr}, {"HTTP_PROXY", nullptr},
                  {"http_proxy", nullptr}, {"NO_PROXY", nullptr}, {"no_proxy", nullptr},
                  {"CLAUDE_CODE_GZIP_REQUEST_BODIES", nullptr}, {"CLAUDE_CODE_CLIENT_CERT", nullptr},
                  {"CLAUDE_CODE_CLIENT_KEY", nullptr}};
    const std::string big =
        R"({"model":"m","system":[{"type":"text","text":"x-anthropic-billing-header: cc_version=2.1.302.f6a; cc_entrypoint=cli; cch=6b2d9;"}],"pad":")"
        + std::string(4096, 'a') + "\"}";
    const std::string url = "https://api.anthropic.com/v1/messages?beta=true";
    CHECK(claude::should_gzip_body(url, big));
    CHECK_FALSE(claude::should_gzip_body(url, big.substr(0, 4000)));
    CHECK_FALSE(claude::should_gzip_body("https://proxy.example/v1/messages", big));
    CHECK_FALSE(claude::should_gzip_body("http://127.0.0.1:8080/v1/messages", big));
    {
        ScopedEnv proxy{{"HTTPS_PROXY", "http://proxy.local:3128"}};
        CHECK_FALSE(claude::should_gzip_body(url, big));
        ScopedEnv bypass{{"NO_PROXY", ".anthropic.com"}};
        CHECK(claude::should_gzip_body(url, big));
    }
    {
        ScopedEnv off{{"CLAUDE_CODE_GZIP_REQUEST_BODIES", "0"}};
        CHECK_FALSE(claude::should_gzip_body(url, big));
    }

    const auto wire = claude::gzip_body(big);
    REQUIRE(wire.size() > 10);
    CHECK(static_cast<unsigned char>(wire[0]) == 0x1f);
    CHECK(static_cast<unsigned char>(wire[1]) == 0x8b);
    CHECK(static_cast<unsigned char>(wire[9]) == 0xff);
    CHECK(wire.size() < big.size() / 4);
    const auto text = gunzip(wire);
    // cch is reset (Claude Code signs only uncompressed bodies), then padding.
    std::string expected = big;
    expected.replace(expected.find("cch=6b2d9") + 4, 5, "00000");
    REQUIRE(text.starts_with(expected + "\n"));
    const auto padding = std::string_view(text).substr(expected.size() + 1);
    CHECK(padding.size() <= 256);
    CHECK(padding.find_first_not_of(" \t") == std::string_view::npos);

    ClaudeProtocol protocol;
    const auto encoded = protocol.encode_request_body(big, url);
    REQUIRE(encoded.has_value());
    CHECK(encoded->content_encoding == "gzip");
    CHECK_FALSE(protocol.encode_request_body(big, "http://127.0.0.1:9/v1/messages").has_value());
}

TEST_CASE("Claude Code recognises a rejected gzip body", "[claude][client][gzip]") {
    const cpr::Header anthropic{{"request-id", "req_011CUrejectTest"}};
    const cpr::Header cloudflare{{"cf-ray", "8f00000000000000-FRA"}};
    const cpr::Header proxy{{"server", "squid"}};
    CHECK(claude::is_gzip_rejection(415, proxy, ""));
    CHECK(claude::is_gzip_rejection(403, proxy, "Forbidden"));
    CHECK_FALSE(claude::is_gzip_rejection(500, proxy, ""));
    CHECK_FALSE(claude::is_gzip_rejection(403, anthropic, ""));
    CHECK_FALSE(claude::is_gzip_rejection(
        400, anthropic, R"({"type":"error","error":{"type":"invalid_request_error","message":"max_tokens: too large"}})"));
    CHECK(claude::is_gzip_rejection(
        400, anthropic,
        R"({"type":"error","error":{"type":"invalid_request_error","message":"The request body is not valid JSON: x"}})"));
    CHECK(claude::is_gzip_rejection(400, cloudflare, "bad json: unexpected EOF\n"));
    CHECK(claude::is_gzip_rejection(400, cloudflare, R"({"error":"bad json: invalid character 'x'","reason":"bad_json"})"));
}

TEST_CASE("ClaudeSerializer - thinking clear edit is sent only with an adaptive thinking block",
          "[claude][serializer][thinking]") {
    for (const auto* model : {"claude-haiku-5-5", "claude-sonnet-5-5"}) {
        CAPTURE(model);
        auto request = make_simple_request(model);
        request.effort = "off";
        const auto body = ClaudeSerializer::serialize(request);
        CHECK_THAT(body, !Catch::Matchers::ContainsSubstring("context_management"));
        CHECK_THAT(body, !Catch::Matchers::ContainsSubstring("adaptive"));
    }
}
