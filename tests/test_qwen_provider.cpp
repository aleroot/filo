#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "core/llm/protocols/DashScopeProtocol.hpp"
#include "core/llm/protocols/OpenAIProtocol.hpp"
#include "core/llm/protocols/QwenSubscriptionProtocol.hpp"
#include "core/llm/protocols/QwenToolSchema.hpp"
#include "core/llm/HttpLLMProvider.hpp"
#include "core/llm/ProviderFactory.hpp"
#include "core/llm/ModelRegistry.hpp"
#include "core/llm/QwenModelTraits.hpp"
#include "core/llm/providers/QwenRequestBudget.hpp"
#include "core/llm/providers/QwenProvider.hpp"
#include "core/llm/ContextTokenEstimator.hpp"
#include "core/llm/ReasoningEffortResolution.hpp"
#include "core/llm/providers/QwenModelCatalogSelector.hpp"
#include "core/config/ConfigManager.hpp"
#include "core/context/ContextMentions.hpp"
#include "core/llm/Models.hpp"
#include "core/auth/ApiKeyCredentialSource.hpp"

#include <simdjson.h>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <cstdlib>

using namespace core::llm;
using namespace core::llm::protocols;

namespace {
class QwenEnvironmentGuard {
public:
    QwenEnvironmentGuard() {
        for (const auto* key : {"QWEN_TOKEN_PLAN_API_KEY", "BAILIAN_TOKEN_PLAN_API_KEY",
                               "QWENCLOUD_TOKEN_PLAN_API_KEY", "QWENCLOUD_API_KEY",
                               "QWEN_API_KEY", "DASHSCOPE_API_KEY"}) {
            const char* old = std::getenv(key);
            saved_.emplace_back(key, old ? std::optional<std::string>(old) : std::nullopt);
            ::unsetenv(key);
        }
    }
    ~QwenEnvironmentGuard() {
        for (const auto& [key, value] : saved_) {
            if (value) ::setenv(key.c_str(), value->c_str(), 1);
            else ::unsetenv(key.c_str());
        }
    }
private:
    std::vector<std::pair<std::string, std::optional<std::string>>> saved_;
};
} // namespace

TEST_CASE("Qwen endpoint credential aliases work without replacing explicit keys",
          "[qwen][factory][regression][credentials]") {
    for (const auto& [url, alias] : {
            std::pair{"https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1", "BAILIAN_TOKEN_PLAN_API_KEY"},
            std::pair{"https://token-plan.maas.qwencloudapi.com/compatible-mode/v1", "QWENCLOUD_TOKEN_PLAN_API_KEY"},
            std::pair{"https://maas.qwencloudapi.com/compatible-mode/v1", "QWENCLOUD_API_KEY"},
            std::pair{"https://dashscope-intl.aliyuncs.com/compatible-mode/v1", "DASHSCOPE_API_KEY"}}) {
        CAPTURE(url, alias);
        QwenEnvironmentGuard guard;
        ::setenv(alias, "fixture-alias-key", 1);
        core::config::ProviderConfig config;
        config.api_type = core::config::ApiType::OpenAI;
        config.base_url = url;
        config.model = "qwen3.8-max";
        auto provider = ProviderFactory::create_provider("custom-qwen-credential-fixture", config);
        REQUIRE(provider != nullptr);
        CHECK(provider->metadata()->credential_source->get_auth().headers.at("Authorization")
              == "Bearer fixture-alias-key");
        config.api_key = "fixture-explicit-key";
        provider = ProviderFactory::create_provider("custom-qwen-credential-fixture", config);
        REQUIRE(provider != nullptr);
        CHECK(provider->metadata()->credential_source->get_auth().headers.at("Authorization")
              == "Bearer fixture-explicit-key");
    }
}

TEST_CASE("Qwen hosted metadata fills context and media limits without changing native cards",
          "[qwen][regression][hosted-metadata]") {
    const auto native_glm = *ModelRegistry::instance().lookup("glm-5.3");
    for (const auto id : {"deepseek-v4-pro", "deepseek-v4-pro-0813",
                          "deepseek-v4-flash-0731", "deepseek-v4.1-flash",
                          "deepseek-v4.1-flash-1017"}) {
        CAPTURE(id);
        const bool existed = bool(ModelRegistry::instance().lookup(id));
        core::llm::providers::QwenProvider provider({.model = id, .provider_name = "hosted-card-fixture"});
        CHECK(provider.max_context_size() == 1000000);
        const auto info = qwen_hosted_model_info(id);
        REQUIRE(info.has_value());
        CHECK(info->context_window == 1000000);
        CHECK(info->supports(ModelCapability::FunctionCalling));
        CHECK(info->supports(ModelCapability::Vision) == std::string_view(id).starts_with("deepseek-v4.1"));
        CHECK(bool(ModelRegistry::instance().lookup(id)) == existed);
    }
    CHECK(ModelRegistry::instance().lookup("glm-5.3")->capabilities == native_glm.capabilities);
    CHECK_FALSE(qwen_hosted_model_info("deepseek-v5-future"));
    CHECK_FALSE(qwen_hosted_model_info("deepseek-v4-pro-unknown"));
}

TEST_CASE("Qwen clamps the hosted MiniMax output limit across request budgets and both wires",
          "[qwen][regression][output-cap]") {
    ModelInfo live;
    live.context_window = 196608;
    live.max_output_tokens = 128000;
    for (const auto id : {"MiniMax-M2.5", "minimax-m2.5", "gateway/MiniMax-M2.5"}) {
        for (const int requested : {1000, 32768, 64000, 128000}) {
            CAPTURE(id, requested);
            ChatRequest request;
            request.model = id;
            request.max_tokens = requested;
            request.messages = {{.role = "user", .content = "Hello"}};
            const int expected = std::min(requested, 32768);
            CHECK_THAT(DashScopeProtocol{}.serialize(request), Catch::Matchers::ContainsSubstring(
                "\"max_tokens\":" + std::to_string(expected)));
            CHECK_THAT(DashScopeResponsesProtocol{}.serialize(request), Catch::Matchers::ContainsSubstring(
                "\"max_output_tokens\":" + std::to_string(expected)));
            providers::QwenRequestBudget::prepare(request, &live);
            CHECK(request.max_tokens == expected);
        }
    }
    ChatRequest native;
    native.model = "MiniMax-M2.5";
    native.max_tokens = 64000;
    CHECK_THAT(OpenAIProtocol{}.serialize(native), Catch::Matchers::ContainsSubstring(R"("max_tokens":64000)"));
    CHECK_FALSE(qwen_endpoint_output_limit("MiniMax-M3") > 0);
}

TEST_CASE("Official Qwen endpoint recognition preserves subscription billing and excludes impostors",
          "[qwen][factory][regression][endpoints]") {
    for (const auto host : {"token-plan.ap-southeast-1.maas.aliyuncs.com",
                            "token-plan.cn-beijing.maas.aliyuncs.com",
                            "token-plan.maas.qwencloudapi.com", "token-plan.maas.qianwenaiapi.com",
                            "coding.dashscope.aliyuncs.com", "coding-intl.dashscope.aliyuncs.com",
                            "maas.qwencloudapi.com", "maas.qianwenaiapi.com"}) {
        CAPTURE(host);
        core::config::ProviderConfig cfg;
        cfg.api_type = core::config::ApiType::OpenAI;
        cfg.base_url = "https://" + std::string(host) + "/compatible-mode/v1";
        cfg.model = "qwen3.8-max";
        cfg.api_key = "fixture-key";
        const auto provider = ProviderFactory::create_provider("custom-qwen-host-fixture", cfg);
        REQUIRE(std::dynamic_pointer_cast<providers::QwenProvider>(provider) != nullptr);
        CHECK(provider->metadata()->api_type == core::config::ApiType::DashScope);
        CHECK(provider->should_estimate_cost() == is_qwen_standard_endpoint(cfg.base_url));
        CHECK(provider->metadata()->base_url == cfg.base_url);
    }
    for (const auto url : {"https://token-plan.maas.qwencloudapi.com.evil.test/v1",
                           "https://evil.test/token-plan.cn-beijing.maas.aliyuncs.com/v1",
                           "https://coding.dashscope.evil.test/v1",
                           "https://token-plan.maas.qwencloudapi.com@evil.test/v1",
                           "https://api.openai.com/v1"}) {
        CAPTURE(url);
        core::config::ProviderConfig cfg;
        cfg.api_type = core::config::ApiType::OpenAI;
        cfg.base_url = url;
        cfg.model = "fixture-model";
        cfg.api_key = "fixture-key";
        const auto provider = ProviderFactory::create_provider("generic-host-fixture", cfg);
        REQUIRE(provider != nullptr);
        CHECK(std::dynamic_pointer_cast<providers::QwenProvider>(provider) == nullptr);
        CHECK(provider->metadata()->api_type == core::config::ApiType::OpenAI);
        CHECK(provider->should_estimate_cost());
    }
}

TEST_CASE("Hosted GLM controls use toggles and retain GLM-5.3 mandatory thinking on both wires",
          "[qwen][regression][thinking][glm]") {
    DashScopeProtocol chat(8192, "high");
    DashScopeResponsesProtocol responses;
    for (const auto model : {"glm-5.2", "glm-5.3", "ZHIPU/GLM-5.3"}) {
        for (const auto effort : {"none", "low", "high", "max"}) {
            CAPTURE(model, effort);
            ChatRequest request;
            request.model = model;
            request.effort = effort;
            const bool enabled = std::string_view(effort) != "none" || std::string_view(model) != "glm-5.2";
            for (const auto& body : {chat.serialize(request), responses.serialize(request)}) {
                CHECK_THAT(body, Catch::Matchers::ContainsSubstring(enabled
                    ? R"("enable_thinking":true)" : R"("enable_thinking":false)"));
                CHECK_THAT(body, !Catch::Matchers::ContainsSubstring("reasoning_effort"));
                CHECK_THAT(body, !Catch::Matchers::ContainsSubstring("thinking_budget"));
                CHECK_THAT(body, !Catch::Matchers::ContainsSubstring(R"("reasoning":)"));
            }
            CHECK_FALSE(chat.reasoning_capabilities(model).supports_effort());
            CHECK(chat.reasoning_capabilities(model).supports(ReasoningCapability::ToggleOnly));
            CHECK_FALSE(chat.clone()->reasoning_capabilities(model).supports_effort());
        }
    }
}

TEST_CASE("Qwen finish reasons survive the usage tail without changing OpenAI",
          "[qwen][regression][sse]") {
    DashScopeProtocol qwen;
    OpenAIProtocol openai;
    const std::string event = R"(data: {"choices":[{"delta":{"content":"Partial answer"},"finish_reason":"length"}]})";
    REQUIRE(qwen.parse_event(event).chunks.front().content == "Partial answer");
    (void)qwen.parse_event(R"(data: {"choices":[],"usage":{"prompt_tokens":500,"completion_tokens":32000}})");
    auto finished = qwen.parse_event("data: [DONE]");
    CHECK(finished.done);
    CHECK(finished.stop_reason == "max_tokens");
    CHECK(qwen.requires_terminal_event());
    (void)openai.parse_event(event);
    CHECK(openai.parse_event("data: [DONE]").stop_reason.empty());
    CHECK_FALSE(openai.requires_terminal_event());
    qwen.reset_state();
    CHECK(qwen.parse_event("data: [DONE]").stop_reason.empty());
}

TEST_CASE("Coding Plan catches quota SSE failures and permanent HTTP quotas",
          "[qwen][regression][sse][retry]") {
    DashScopeProtocol coding;
    const auto error = coding.parse_event(R"(data: {"choices":[{"delta":{"content":"Allocated quota exceeded"},"finish_reason":"error_finish"}]})");
    CHECK(error.stream_error);
    CHECK(error.chunks.empty());
    CHECK_FALSE(error.retryable_stream_error);
    coding.on_response({200, {}, cpr::Header{}});
    CHECK(coding.last_rate_limit().unified_overage_status == "rejected");
    const cpr::Header headers;
    const HttpResponse quota{429, R"({"error":{"code":"Throttling.AllocationQuota","message":"Allocated quota exceeded"}})", headers};
    CHECK_FALSE(coding.is_retryable(quota));
    CHECK(OpenAIProtocol{}.is_retryable(quota));
    CHECK(coding.parse_event(R"(data: {"code":"Throttling.RateQuota","message":"Requests rate limit exceeded"})").retryable_stream_error);
}

TEST_CASE("Qwen tracks incomplete parallel tool calls without leaking clone state",
          "[qwen][regression][tools]") {
    DashScopeProtocol protocol;
    (void)protocol.parse_event(R"(data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"read","arguments":"{}"}},{"index":1,"function":{"name":"write","arguments":"{\"path\":"}}]},"finish_reason":"length"}]})");
    CHECK(protocol.parse_event("data: [DONE]").incomplete_tool_call);
    CHECK_FALSE(protocol.clone()->parse_event("data: [DONE]").incomplete_tool_call);
}

TEST_CASE("A step that refuses tool calls says so only on endpoints known to honour it",
          "[qwen][tools][tool-choice]") {
    ChatRequest request;
    request.model = "qwen3.8-flash";
    request.messages = {{.role = "user", .content = "answer now"}};
    request.tools = {Tool{.function = {.name = "read", .description = "Reads."}}};
    const auto none = Catch::Matchers::ContainsSubstring(R"("tool_choice":"none")");

    CHECK_THAT(DashScopeProtocol{}.serialize(request), !none);
    request.tool_calls_refused = true;
    const auto refused = DashScopeProtocol{}.serialize(request);
    CHECK_THAT(refused, none);
    // The tools stay declared: they are part of the cached prefix.
    CHECK_THAT(refused, Catch::Matchers::ContainsSubstring(R"("name":"read")"));

    // Chat endpoints Filo has not checked, and third-party models on DashScope.
    CHECK_THAT(OpenAIProtocol{}.serialize(request), !none);
    request.model = "mimo-v2.6-pro";
    CHECK_THAT(DashScopeProtocol{}.serialize(request), !none);

    request.model = "qwen3.8-flash";
    request.tools.clear();
    CHECK_THAT(DashScopeProtocol{}.serialize(request), !none);
}

TEST_CASE("DashScope uses vendor thinking fields without forwarding Qwen metadata",
          "[qwen][regression][thinking][third-party]") {
    DashScopeProtocol protocol;
    ChatRequest request;
    request.session_id = "session";
    request.transport_turn_id = "prompt";
    request.model = "ZHIPU/GLM-5.3";
    request.effort = "none";
    const auto mandatory = protocol.serialize(request);
    CHECK_THAT(mandatory, Catch::Matchers::ContainsSubstring(R"("enable_thinking":true)"));
    CHECK_THAT(mandatory, !Catch::Matchers::ContainsSubstring("metadata"));
    CHECK_THAT(mandatory, Catch::Matchers::ContainsSubstring(R"("clear_thinking":false)"));
    request.model = "kimi-k2.5";
    request.effort = "high";
    const auto kimi = protocol.serialize(request);
    CHECK_THAT(kimi, Catch::Matchers::ContainsSubstring(R"("enable_thinking":true)"));
    CHECK_THAT(kimi, Catch::Matchers::ContainsSubstring(R"("preserve_thinking":true)"));
    request.model = "deepseek-v4-pro";
    request.effort = "low";
    CHECK_THAT(protocol.serialize(request), Catch::Matchers::ContainsSubstring(R"("reasoning_effort":"high")"));
    request.model = "qwen3-coder-plus";
    CHECK_THAT(protocol.serialize(request), !Catch::Matchers::ContainsSubstring("enable_thinking"));
    CHECK(resolve_reasoning_effort("high", protocol.reasoning_capabilities("qwen3.7-plus")).effective == "on");
    CHECK(resolve_reasoning_effort("max", protocol.reasoning_capabilities("qwen3.8-max")).effective == "xhigh");
}

TEST_CASE("DashScope relaxes tool schemas and opens undeclared objects like Qwen Code",
          "[qwen][serializer][tools]") {
    ChatRequest request;
    request.model = "qwen4-max";
    request.messages.push_back(Message{.role = "user", .content = "hi"});
    core::tools::ToolDefinition def;
    def.name = "edit";
    def.description = "Edit a file";
    def.input_schema = R"({"$schema":"https://json-schema.org/draft/2020-12/schema","type":"object",)"
        R"("properties":{"path":{"type":"string"},"limit":{"type":"integer"},)"
        R"("range":{"type":"object","properties":{"from":{"type":"integer"}},"required":["from"],)"
        R"("additionalProperties":false},)"
        R"("meta":{"type":"object","properties":{"tag":{"type":"string"}}},)"
        R"("blob":{"type":"object"},)"
        R"("additionalProperties":{"type":"object","properties":{"x":{"type":"string"}}}},)"
        R"("required":["path"],"additionalProperties":false})";
    request.tools.push_back(Tool{.type = "function", .function = def});

    simdjson::dom::parser parser;
    const std::string payload = DashScopeProtocol{}.serialize(request);
    simdjson::dom::element body;
    REQUIRE(parser.parse(payload).get(body) == simdjson::SUCCESS);
    const auto schema = body["tools"].at(0)["function"]["parameters"];
    // The closed root has optional properties: relaxed, and not re-opened,
    // because the source spelled additionalProperties out.
    CHECK(schema["additionalProperties"].error() == simdjson::NO_SUCH_FIELD);
    CHECK(schema["$schema"].error() == simdjson::NO_SUCH_FIELD);
    // Every property required: the closure stays.
    CHECK_FALSE(schema["properties"]["range"]["additionalProperties"].get_bool().value());
    // Declared properties, additionalProperties unset: written open.
    CHECK(schema["properties"]["meta"]["additionalProperties"].get_bool().value());
    // No declared properties: nothing to open.
    CHECK(schema["properties"]["blob"]["additionalProperties"].error() == simdjson::NO_SUCH_FIELD);
    // A property named like a keyword is a schema of its own.
    CHECK(schema["properties"]["additionalProperties"]["additionalProperties"].get_bool().value());
}

TEST_CASE("Qwen tool schemas that use unevaluatedProperties are never opened",
          "[qwen][serializer][tools]") {
    const std::string schema =
        R"({"type":"object","properties":{"a":{"type":"object","properties":{"b":{"type":"string"}}}},)"
        R"("unevaluatedProperties":false})";
    const auto relaxed = relax_qwen_tool_schema(schema, {.open_undeclared_objects = true});
    CHECK_THAT(relaxed, !Catch::Matchers::ContainsSubstring(R"("additionalProperties")"));
    // The keyword inside a data value is not a keyword.
    const std::string data =
        R"({"type":"object","properties":{"b":{"type":"string","default":{"unevaluatedProperties":1}}}})";
    CHECK_THAT(relax_qwen_tool_schema(data, {.open_undeclared_objects = true}),
               Catch::Matchers::ContainsSubstring(R"("additionalProperties":true)"));
    CHECK(relax_qwen_tool_schema(data) == data);
    CHECK(relax_qwen_tool_schema("not json") == "not json");
}

TEST_CASE("Qwen's 1M windows stay with Alibaba's endpoints, as in Qwen Code",
          "[qwen][context][regression]") {
    CHECK(qwen_model_window_is_commercial("qwen3.6-35b-a3b"));
    CHECK(qwen_model_window_is_commercial("qwen/qwen4-max"));
    CHECK(qwen_model_window_is_commercial("qwen3.6:35b"));
    CHECK(qwen_model_window_is_commercial("coder-model"));
    CHECK_FALSE(qwen_model_window_is_commercial("qwen3-max"));
    CHECK_FALSE(qwen_model_window_is_commercial("qwen3-coder-next"));
    CHECK_FALSE(qwen_model_window_is_commercial("qwen2.5-coder-7b"));

    CHECK(is_qwen_commercial_endpoint(""));
    CHECK(is_qwen_commercial_endpoint("https://dashscope-intl.aliyuncs.com/compatible-mode/v1"));
    CHECK(is_qwen_commercial_endpoint("https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1"));
    CHECK(is_qwen_commercial_endpoint("https://api.qwen.ai/compatible-mode/v1"));
    CHECK(is_qwen_commercial_endpoint("https://gw.example.alicloudapi.com/v1"));
    CHECK_FALSE(is_qwen_commercial_endpoint("http://localhost:1234/v1"));
    CHECK_FALSE(is_qwen_commercial_endpoint("https://openrouter.ai/api/v1"));
    CHECK_FALSE(is_qwen_commercial_endpoint("https://notdashscope.aliyuncs.com.evil.example/v1"));

    // The registry scopes the window; the provider only names its endpoint.
    CHECK(get_max_context_size("qwen3.6-35b-a3b", "http://localhost:1234/v1") == kQwenOpenWeightsContextWindow);
    CHECK(get_max_context_size("qwen3.6-35b-a3b", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1")
          == get_max_context_size("qwen3.6-35b-a3b"));
    const auto card = ModelRegistry::instance().lookup("qwen4-max");
    REQUIRE(card);
    const auto served = ModelRegistry::instance().lookup_served_at("qwen4-max", "http://localhost:1234/v1");
    REQUIRE(served);
    CHECK(served->context_window == kQwenOpenWeightsContextWindow);
    CHECK(ModelRegistry::instance().lookup_served_at("qwen4-max", "https://api.qwen.ai/v1") == card);

    core::config::ProviderConfig local;
    local.api_type = core::config::ApiType::OpenAI;
    local.api_key = "fixture";
    local.base_url = "http://localhost:1234/v1";
    local.model = "qwen3.6-35b-a3b";
    const auto served_locally = ProviderFactory::create_provider("lmstudio-qwen", local);
    REQUIRE(served_locally);
    CHECK(served_locally->max_context_size_for("qwen3.6-35b-a3b") == kQwenOpenWeightsContextWindow);
    // Other families keep their windows on the same endpoint.
    CHECK(served_locally->max_context_size_for("gpt-5.6-sol") == 1'050'000);

    // A window the user states wins.
    local.context_window = 1'000'000;
    const auto stated = ProviderFactory::create_provider("lmstudio-qwen", local);
    REQUIRE(stated);
    CHECK(stated->max_context_size_for("qwen3.6-35b-a3b") == 1'000'000);
}

TEST_CASE("Qwen4-35B takes Qwen4-Max's native effort ladder on the DashScope route",
          "[qwen][thinking][qwen4]") {
    ChatRequest request;
    request.messages.push_back(Message{.role = "user", .content = "hi"});
    const DashScopeProtocol dashscope;
    const auto sent_effort = [&](std::string model, std::string effort) {
        request.model = std::move(model);
        request.effort = std::move(effort);
        const auto payload = dashscope.serialize(request);
        const auto key = payload.find(R"("reasoning_effort":")");
        if (key == std::string::npos) return std::string();
        const auto start = key + 20;
        return payload.substr(start, payload.find('"', start) - start);
    };
    for (const auto* model : {"qwen4-35b-a3b", "qwen4-max"}) {
        CAPTURE(model);
        CHECK(sent_effort(model, "medium") == "high");
        CHECK(sent_effort(model, "high") == "high");
        CHECK(sent_effort(model, "max") == "xhigh");
        CHECK(sent_effort(model, "low") == "low");
        CHECK(sent_effort(model, "none") == "none");
    }
    // Other Qwen 4 routes keep forwarding medium.
    CHECK(sent_effort("qwen4-plus", "medium") == "medium");

    // Qwen Subscription owns its own ladder and shares the same native set.
    const QwenSubscriptionProtocol subscription;
    for (const auto* model : {"qwen4-35b-a3b", "qwen4-max"}) {
        CHECK(subscription.reasoning_capabilities(model).supports(ReasoningCapability::MapsMediumToHigh));
    }
    CHECK_FALSE(subscription.reasoning_capabilities("qwen3.8-max").supports(ReasoningCapability::MapsMediumToHigh));
}

TEST_CASE("Tiered Qwen models disable thinking with reasoning_effort",
          "[qwen][regression][thinking][tiered]") {
    DashScopeProtocol protocol;
    ChatRequest request;
    request.model = "qwen4-max-preview";
    request.effort = "off";
    const auto disabled = protocol.serialize(request);
    // The tiered family reads reasoning_effort; enable_thinking is not its
    // switch, so the toggle would leave thinking on.
    CHECK_THAT(disabled, Catch::Matchers::ContainsSubstring(R"("reasoning_effort":"none")"));
    CHECK_THAT(disabled, !Catch::Matchers::ContainsSubstring("enable_thinking"));
    request.effort = "high";
    const auto enabled = protocol.serialize(request);
    // Qwen4 keeps high as its own tier. Only the 3.8 ladder folds it into xhigh.
    CHECK_THAT(enabled, Catch::Matchers::ContainsSubstring(R"("reasoning_effort":"high")"));
    CHECK_THAT(enabled, !Catch::Matchers::ContainsSubstring("enable_thinking"));
    // The legacy hybrid family keeps the on/off toggle.
    request.model = "qwen3.7-plus";
    request.effort = "off";
    const auto legacy = protocol.serialize(request);
    CHECK_THAT(legacy, Catch::Matchers::ContainsSubstring(R"("enable_thinking":false)"));
    CHECK_THAT(legacy, !Catch::Matchers::ContainsSubstring(R"("reasoning_effort":"none")"));
}

TEST_CASE("Model Studio streams tool arguments where Qwen Code asks for it",
          "[qwen][tool-stream]") {
    for (const auto* url : {
             "https://dashscope.aliyuncs.com/compatible-mode/v1",
             "https://dashscope-intl.aliyuncs.com/compatible-mode/v1/",
             "https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1",
             "https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1/",
             "https://workspace.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1"}) {
        INFO(url);
        CHECK(is_dashscope_tool_stream_endpoint(url));
    }
    for (const auto* url : {
             "http://dashscope.aliyuncs.com/compatible-mode/v1",
             "https://coding.dashscope.aliyuncs.com/v1",
             "https://coding-intl.dashscope.aliyuncs.com/v1",
             "https://token-plan.maas.qwencloudapi.com/compatible-mode/v1",
             "https://api.qwen.ai/compatible-mode/v1",
             "https://gateway.example.com/compatible-mode/v1",
             "https://maas.aliyuncs.com.example.com/compatible-mode/v1",
             "https://dashscope.aliyuncs.com?next=/compatible-mode/v1",
             "https://dashscope.aliyuncs.com/api/v1"}) {
        INFO(url);
        CHECK_FALSE(is_dashscope_tool_stream_endpoint(url));
    }
    for (const auto* model : {"qwen4-max", "qwen3.8-max", "qwen3.8-max-0902", "qwen3.8-flash",
                              "qwen3.7-plus", "Qwen3.7-Plus"}) {
        INFO(model);
        CHECK(qwen_model_streams_tool_arguments(model));
    }
    for (const auto* model : {"qwen3-coder-plus", "qwen3.6-plus", "qwen3.8-maximal",
                              "vanchin/deepseek-v4-pro", "glm-5.3"}) {
        INFO(model);
        CHECK_FALSE(qwen_model_streams_tool_arguments(model));
    }

    ChatRequest request;
    request.model = "qwen3.8-max";
    request.stream = true;
    request.messages = {{.role = "user", .content = "hi"}};
    Tool tool;
    tool.function.name = "submit";
    request.tools = {tool};
    const auto asks = [](const ApiProtocolBase& protocol, const ChatRequest& req) {
        return protocol.serialize(req).find(R"("tool_stream":true)") != std::string::npos;
    };

    DashScopeProtocol endpoint(0, {}, DashScopeDeployment::Standard, {}, true, true);
    CHECK(asks(endpoint, request));
    CHECK(asks(*endpoint.clone(), request));
    DashScopeTokenPlanProtocol plan({.tool_stream = true});
    CHECK(asks(plan, request));
    CHECK(asks(*plan.clone(), request));
    CHECK_FALSE(asks(DashScopeProtocol{}, request));

    auto buffered = request;
    buffered.stream = false;
    CHECK_FALSE(asks(endpoint, buffered));
    auto tool_less = request;
    tool_less.tools.clear();
    CHECK_FALSE(asks(endpoint, tool_less));
    auto other_model = request;
    other_model.model = "qwen3-coder-plus";
    CHECK_FALSE(asks(endpoint, other_model));
}

TEST_CASE("DashScope names the client the way the endpoint expects",
          "[qwen][headers][identity]") {
    DashScopeProtocol protocol;
    const auto headers = protocol.build_headers({});
    // Qwen Code sends the same identity in both headers, so the endpoint can
    // tell which client it is serving. Filo names itself and the platform it
    // runs on.
    const auto& agent = headers.at("User-Agent");
    CHECK(agent == headers.at("X-DashScope-UserAgent"));
    CHECK_THAT(agent, Catch::Matchers::StartsWith("filo/"));
    CHECK_THAT(agent, Catch::Matchers::ContainsSubstring("; "));
    CHECK(headers.at("X-DashScope-CacheControl") == "enable");
    CHECK(headers.at("X-DashScope-AuthType") == "openai");
}

TEST_CASE("Qwen budgets include schemas and media and respect endpoint limits",
          "[qwen][regression][context]") {
    using core::llm::providers::QwenRequestBudget;
    ModelInfo model;
    ChatRequest request;
    request.model = "qwen3.8-flash";
    model.context_window = 16384;
    model.max_output_tokens = 131072;
    request.messages = {Message{.role = "user", .content = std::string(9000, 'x')}};
    request.messages.front().content_parts.push_back(ContentPart::make_image_url("https://example.com/image.png"));
    Tool tool;
    tool.function.name = "read";
    tool.function.description = std::string(6000, 'x');
    request.tools.push_back(tool);
    const auto estimate = QwenRequestBudget::estimate_request(request);
    CHECK(estimate > 13000);
    QwenRequestBudget::prepare(request, &model);
    REQUIRE(request.max_tokens.has_value());
    CHECK(*request.max_tokens > 0);
    CHECK(estimate + *request.max_tokens <= static_cast<std::size_t>(model.context_window));
    model.context_window = 1000000;
    request.max_tokens = 2000;
    QwenRequestBudget::prepare(request, &model);
    CHECK(request.max_tokens == 2000);
    request.max_tokens.reset();
    QwenRequestBudget::prepare(request, &model);
    CHECK(request.max_tokens == 64000);
    CHECK(get_max_context_size("qwen3-coder-next") == 262144);
    static_assert(!std::is_base_of_v<core::llm::ContextTokenEstimator, core::llm::HttpLLMProvider>);
}

TEST_CASE("Qwen budgets count the prompt plan in place of the system message",
          "[qwen][regression][context]") {
    using core::llm::providers::QwenRequestBudget;
    ChatRequest request;
    request.model = "qwen4-max";
    request.messages = {Message{.role = "system", .content = "short"},
                        Message{.role = "user", .content = "hi"}};
    const auto without_plan = QwenRequestBudget::estimate_request(request);
    request.prompt_plan.append({.kind = core::context::ContextLayerKind::RuntimeInstructions,
                                .content = std::string(300'000, 'x')});
    const auto with_plan = QwenRequestBudget::estimate_request(request);
    CHECK(with_plan >= without_plan + 99'000);
    // The system message is replaced, not counted twice.
    request.messages.front().content = std::string(300'000, 'x');
    CHECK(QwenRequestBudget::estimate_request(request) == with_plan);
}

TEST_CASE("Qwen output budgets stay bounded at integer limits", "[qwen][regression][context]") {
    using core::llm::providers::QwenRequestBudget;
    ModelInfo model;
    model.context_window = std::numeric_limits<int>::max();
    model.max_output_tokens = std::numeric_limits<int>::max();
    ChatRequest request;
    request.model = "qwen3.8-flash";
    request.max_tokens = std::numeric_limits<int>::max();
    QwenRequestBudget::prepare(request, &model);
    CHECK(request.max_tokens == model.context_window - 4096 - model.context_window / 20);

    request.max_tokens = std::numeric_limits<int>::min();
    QwenRequestBudget::prepare(request, &model);
    CHECK(request.max_tokens == 1);

    request.max_tokens = std::numeric_limits<int>::max();
    QwenRequestBudget::prepare(request, &model,
                               static_cast<std::size_t>(model.context_window) + 1);
    CHECK(request.max_tokens == 1);
}

TEST_CASE("Qwen endpoint limits yield to live metadata without changing native cards",
          "[qwen][regression][context][isolation]") {
    const auto native = ModelRegistry::instance().lookup("kimi-k2.5");
    REQUIRE(native != nullptr);
    const auto native_window = native->context_window;
    const std::string catalog = "qwen-endpoint-context-regression";
    core::llm::ModelCatalogAvailability::instance().record_result(catalog, {}, {});
    core::llm::providers::QwenProvider provider({
        .model = "kimi-k2.5",
        .provider_name = catalog,
    });
    CHECK(provider.max_context_size() == 262144);
    ModelInfo discovered;
    discovered.canonical_id = "kimi-k2.5";
    discovered.context_window = 327680;
    core::llm::ModelCatalogAvailability::instance().record_result(
        catalog, {.attempted = true, .fetched = 1}, {discovered});
    CHECK(provider.max_context_size() == 327680);
    CHECK(ModelRegistry::instance().lookup("kimi-k2.5")->context_window == native_window);
}

TEST_CASE("Token Plan respects explicit Responses routing and retains quota handling",
          "[qwen][regression][responses]") {
    DashScopeResponsesProtocol protocol({
        .enable_hosted_tools = true,
        .deployment = DashScopeDeployment::TokenPlan,
    });
    ChatRequest request;
    request.model = "qwen3.8-max";
    CHECK(protocol.build_url("https://example.com/v1", request.model) == "https://example.com/v1/responses");
    CHECK_THAT(protocol.serialize(request), Catch::Matchers::ContainsSubstring(R"({"type":"web_search"})"));
    const cpr::Header headers;
    CHECK_FALSE(protocol.is_retryable({429, R"({"error":{"code":"insufficient_quota","message":"exceeded your current quota"}})", headers}));
    CHECK(protocol.clone()->build_url("https://example.com/v1", request.model).ends_with("/responses"));
}

TEST_CASE("OpenAI-compatible Qwen plan configurations select the Qwen adapter",
          "[qwen][regression][factory]") {
    core::config::ProviderConfig config;
    config.api_type = core::config::ApiType::OpenAI;
    config.base_url = "https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1";
    config.api_key = "test-token-plan-key";
    config.model = "qwen3.8-max";
    const auto provider = core::llm::ProviderFactory::create_provider("custom-qwen-plan", config);
    REQUIRE(provider != nullptr);
    CHECK(provider->metadata()->api_type == core::config::ApiType::DashScope);
    CHECK(provider->reasoning_capabilities(config.model).supports(ReasoningCapability::XHighEffort));
    CHECK_FALSE(provider->should_estimate_cost());
}

TEST_CASE("Qwen Responses preserves output limits and SSE quota rejection",
          "[qwen][regression][responses]") {
    DashScopeResponsesProtocol protocol;
    ChatRequest request;
    request.model = "qwen3.8-max";
    request.session_id = "qwen-response-regression";
    protocol.prepare_request(request);
    const auto incomplete = protocol.parse_event(R"(data: {"type":"response.incomplete","response":{"incomplete_details":{"reason":"max_output_tokens"},"usage":{"input_tokens":12,"output_tokens":34}}})");
    CHECK(incomplete.done);
    CHECK(incomplete.stop_reason == "max_tokens");
    CHECK(incomplete.prompt_tokens == 12);
    CHECK(incomplete.chunks.empty());
    const auto failure = protocol.parse_event(R"(data: {"type":"response.failed","response":{"error":{"code":"Throttling.AllocationQuota","message":"Allocated quota exceeded"}}})");
    CHECK(failure.stream_error);
    CHECK_FALSE(failure.retryable_stream_error);
    const cpr::Header headers;
    protocol.on_response({200, {}, headers});
    CHECK(protocol.last_rate_limit().unified_overage_status == "rejected");
    protocol.reset_state();
    protocol.on_response({200, {}, headers});
    CHECK_FALSE(protocol.last_rate_limit().is_rate_limited);
    CHECK(protocol.requires_terminal_event());
    CHECK(OpenAIResponsesProtocol{}.requires_terminal_event());
}

TEST_CASE("Qwen tool buffering preserves reasoning continuation chunks",
          "[qwen][regression][responses][tools]") {
    DashScopeResponsesProtocol protocol;
    const auto reasoning = protocol.parse_event(
        R"(data: {"type":"response.output_item.done","item":{"type":"reasoning","id":"reason_1","encrypted_content":"opaque"}})");
    REQUIRE(reasoning.chunks.size() == 1);
    REQUIRE(reasoning.chunks.front().continuation_items.size() == 1);
    CHECK_THAT(reasoning.chunks.front().continuation_items.front().payload,
               Catch::Matchers::ContainsSubstring("opaque"));
}

// ─────────────────────────────────────────────────────────────────────────────
// Helpers
// ─────────────────────────────────────────────────────────────────────────────

static ChatRequest make_simple_request(std::string model     = "qwen3-coder-plus",
                                       std::string user_text = "Hello") {
    ChatRequest req;
    req.model  = std::move(model);
    req.stream = true;
    req.messages.push_back(Message{.role = "user", .content = std::move(user_text)});
    return req;
}

static core::auth::AuthInfo make_auth(std::string key = "test-dashscope-key") {
    auto src = core::auth::ApiKeyCredentialSource::as_bearer(std::move(key));
    return src->get_auth();
}

// HttpResponse holds a const cpr::Header& — helper keeps the header alive
// for the duration of the call.
struct ScopedResponse {
    int         status_code;
    std::string body_str;
    cpr::Header headers;

    [[nodiscard]] protocols::HttpResponse view() const noexcept {
        return {status_code, body_str, headers};
    }
};

static ScopedResponse make_response(int code, std::string body = "",
                                     cpr::Header hdrs = {}) {
    return {code, std::move(body), std::move(hdrs)};
}

static void require_valid_json(std::string_view payload) {
    simdjson::dom::parser parser;
    simdjson::padded_string json{std::string(payload)};
    simdjson::dom::element document;
    REQUIRE(parser.parse(json).get(document) == simdjson::SUCCESS);
}

static std::filesystem::path make_temp_qwen_image_file() {
    const auto path = std::filesystem::temp_directory_path()
        / "filo-qwen-token-plan-image.png";
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << "fake-image";
    return path;
}

static std::size_t count_occurrences(std::string_view haystack, std::string_view needle) {
    std::size_t count = 0;
    std::size_t position = 0;
    while ((position = haystack.find(needle, position)) != std::string_view::npos) {
        ++count;
        position += needle.size();
    }
    return count;
}

// ─────────────────────────────────────────────────────────────────────────────
// Token Plan quota / rate-limit surfacing
//
// The QwenCloud Token Plan inference endpoints return no rate-limit or usage
// headers, so the only provider-backed quota signal is a 429 body. These tests
// pin the honest behaviour: a 200 leaves the rate-limit snapshot empty, while a
// 429 is translated into a rate-limited snapshot (with a hard-rejection marker
// when the body indicates plan-quota exhaustion) and distinct error wording.
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("Token Plan - 200 response leaves rate-limit snapshot empty",
          "[qwen][ratelimit]") {
    DashScopeTokenPlanProtocol protocol;
    const auto resp = make_response(200, R"({"usage":{"prompt_tokens":5}})");
    protocol.on_response(resp.view());

    const auto info = protocol.last_rate_limit();
    REQUIRE(!info.is_rate_limited);
    REQUIRE(info.unified_status.empty());
    REQUIRE(info.usage_windows.empty());
    REQUIRE(info.requests_limit == 0);
    REQUIRE(info.tokens_limit == 0);
    REQUIRE(info.subscription_ends_at == 0);
}

TEST_CASE("Token Plan - quota 429 surfaces rate-limited snapshot",
          "[qwen][ratelimit]") {
    DashScopeTokenPlanProtocol protocol;
    cpr::Header headers{{"retry-after", "30"}};
    const auto resp = make_response(
        429,
        R"({"code":"Throttling.AllocationQuota","message":"Allocated quota exceeded"})",
        headers);
    protocol.on_response(resp.view());

    const auto info = protocol.last_rate_limit();
    REQUIRE(info.is_rate_limited);
    REQUIRE(info.unified_status == "rate_limited");
    REQUIRE(info.unified_overage_status == "rejected");  // hard plan-quota block
    REQUIRE(info.retry_after == 30);
    // No fabricated usage windows: real utilization is unknown.
    REQUIRE(info.usage_windows.empty());
}

TEST_CASE("Token Plan - per-minute 429 surfaces rate-limited without overage",
          "[qwen][ratelimit]") {
    DashScopeTokenPlanProtocol protocol;
    const auto resp = make_response(
        429,
        R"({"error":{"message":"Requests rate limit exceeded"}})");
    protocol.on_response(resp.view());

    const auto info = protocol.last_rate_limit();
    REQUIRE(info.is_rate_limited);
    REQUIRE(info.unified_status == "rate_limited");
    // A transient throttle is not a hard plan-quota rejection.
    REQUIRE(info.unified_overage_status.empty());
}

TEST_CASE("Token Plan - successful response clears prior 429 state",
          "[qwen][ratelimit]") {
    DashScopeTokenPlanProtocol protocol;
    const auto limited = make_response(
        429,
        R"({"code":"Throttling.AllocationQuota","message":"Allocated quota exceeded"})");
    protocol.on_response(limited.view());
    REQUIRE(protocol.last_rate_limit().is_rate_limited);

    const auto success = make_response(200, R"({"usage":{"prompt_tokens":5}})");
    protocol.on_response(success.view());

    const auto info = protocol.last_rate_limit();
    CHECK_FALSE(info.is_rate_limited);
    CHECK(info.unified_status.empty());
    CHECK(info.unified_overage_status.empty());
}

TEST_CASE("Token Plan - Throttling namespace does not imply plan exhaustion",
          "[qwen][ratelimit]") {
    for (const auto body : {
             R"({"code":"Throttling.RateQuota","message":"Requests rate limit exceeded"})",
             R"({"code":"Throttling.BurstRate","message":"Request rate increased too quickly"})",
         }) {
        DashScopeTokenPlanProtocol protocol;
        const auto resp = make_response(429, body);
        protocol.on_response(resp.view());

        const auto info = protocol.last_rate_limit();
        REQUIRE(info.is_rate_limited);
        REQUIRE(info.unified_status == "rate_limited");
        REQUIRE(info.unified_overage_status.empty());
        REQUIRE_THAT(
            protocol.format_error_message(resp.view()),
            Catch::Matchers::ContainsSubstring(
                "Request rate limit exceeded"));
    }
}

TEST_CASE("Token Plan - nested allocation error has consistent state and wording",
          "[qwen][ratelimit]") {
    DashScopeTokenPlanProtocol protocol;
    const auto resp = make_response(
        429,
        R"({"error":{"code":"insufficient_quota","message":"plan unavailable"}})");
    protocol.on_response(resp.view());

    REQUIRE(protocol.last_rate_limit().unified_overage_status == "rejected");
    REQUIRE_THAT(
        protocol.format_error_message(resp.view()),
        Catch::Matchers::ContainsSubstring("Credits quota exceeded"));
}

TEST_CASE("Token Plan - unknown 429 does not invent a recovery cause",
          "[qwen][ratelimit]") {
    DashScopeTokenPlanProtocol protocol;
    const auto resp = make_response(
        429,
        R"({"code":"UnknownThrottle","message":"temporarily unavailable"})");
    protocol.on_response(resp.view());

    REQUIRE(protocol.last_rate_limit().unified_overage_status.empty());
    const std::string message = protocol.format_error_message(resp.view());
    REQUIRE_THAT(
        message,
        Catch::Matchers::ContainsSubstring("Rate limit or quota exceeded"));
    REQUIRE_THAT(
        message,
        Catch::Matchers::ContainsSubstring("Retry with backoff"));
}

TEST_CASE("Token Plan - 429 error message distinguishes quota from rate limit",
          "[qwen][ratelimit]") {
    DashScopeTokenPlanProtocol protocol;

    const auto quota_resp = make_response(
        429,
        R"({"code":"Throttling.AllocationQuota","message":"insufficient_quota"})");
    protocol.on_response(quota_resp.view());
    const std::string quota_msg = protocol.format_error_message(quota_resp.view());
    REQUIRE_THAT(quota_msg, Catch::Matchers::ContainsSubstring("Credits quota exceeded"));
    REQUIRE_THAT(quota_msg, Catch::Matchers::ContainsSubstring("5-hour or 7-day window"));
    REQUIRE_THAT(quota_msg, Catch::Matchers::ContainsSubstring("home.qwencloud.com/token-plan"));

    const auto rpm_resp = make_response(
        429,
        R"({"error":{"message":"Requests rate limit exceeded"}})");
    protocol.on_response(rpm_resp.view());
    const std::string rpm_msg = protocol.format_error_message(rpm_resp.view());
    REQUIRE_THAT(rpm_msg, Catch::Matchers::ContainsSubstring("Request rate limit exceeded"));
    REQUIRE_THAT(rpm_msg, Catch::Matchers::ContainsSubstring("Reduce request frequency"));
}

TEST_CASE("Token Plan - allocation quota SSE errors fail fast",
          "[qwen][sse][errors][ratelimit]") {
    DashScopeTokenPlanProtocol protocol;
    const auto result = protocol.parse_event(
        "event:error\n"
        ":HTTP_STATUS/429\n"
        R"(data:{"request_id":"req-123","code":"Throttling.AllocationQuota","message":"Allocated quota exceeded"})");

    REQUIRE(result.stream_error);
    CHECK_FALSE(result.retryable_stream_error);
    CHECK(result.stream_error_type == "Throttling.AllocationQuota");
    CHECK(result.stream_error_message == "Allocated quota exceeded");
    CHECK(protocol.last_rate_limit().is_rate_limited);
    CHECK(protocol.last_rate_limit().unified_overage_status == "rejected");
}

TEST_CASE("Token Plan - transient SSE throttles remain retryable",
          "[qwen][sse][errors][retry]") {
    DashScopeTokenPlanProtocol protocol;
    const auto result = protocol.parse_event(
        "event: error\n"
        R"(data: {"code":"Throttling.RateQuota","message":"Requests rate limit exceeded"})");

    REQUIRE(result.stream_error);
    CHECK(result.retryable_stream_error);
    CHECK(protocol.last_rate_limit().is_rate_limited);
    CHECK(protocol.last_rate_limit().unified_overage_status.empty());
}

TEST_CASE("Token Plan - error_finish chunks are surfaced as stream errors",
          "[qwen][sse][errors]") {
    DashScopeTokenPlanProtocol protocol;
    const auto result = protocol.parse_event(
        R"(data: {"choices":[{"delta":{"content":"Throttling: TPM limit reached"},"finish_reason":"error_finish","index":0}]})");

    REQUIRE(result.stream_error);
    CHECK(result.retryable_stream_error);
    CHECK(result.stream_error_type == "error_finish");
    CHECK(result.stream_error_message == "Throttling: TPM limit reached");
    CHECK(result.chunks.empty());
}

TEST_CASE("Qwen catalog selector chooses the highest live server generation",
          "[qwen][model-catalog]") {
    const auto selector = core::llm::providers::make_qwen_model_catalog_selector();
    const std::vector<ModelInfo> models{
        ModelInfo{.canonical_id = "qwen3.7-plus"},
        ModelInfo{.canonical_id = "deepseek-v4-pro"},
        ModelInfo{.canonical_id = "qwen3.10-max-preview"},
        ModelInfo{.canonical_id = "qwen3.9-max"},
        ModelInfo{.canonical_id = "qwen-image-2.0"},
    };

    const auto selected = selector->select(models);
    REQUIRE(selected.ok());
    REQUIRE(selected.model == "qwen3.10-max-preview");
}

TEST_CASE("Qwen catalog selector prefers quality within one generation",
          "[qwen][model-catalog]") {
    const auto selector = core::llm::providers::make_qwen_model_catalog_selector();
    const std::vector<ModelInfo> models{
        ModelInfo{.canonical_id = "qwen3.8-plus"},
        ModelInfo{.canonical_id = "qwen3.8-max"},
    };

    const auto selected = selector->select(models);
    REQUIRE(selected.ok());
    REQUIRE(selected.model == "qwen3.8-max");
}

// ─────────────────────────────────────────────────────────────────────────────
// Serialization — basic wire format
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("DashScopeProtocol - model is serialized correctly", "[qwen][serializer]") {
    auto payload = DashScopeProtocol{}.serialize(make_simple_request("qwen3-coder-plus"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("model":"qwen3-coder-plus")"));
}

TEST_CASE("DashScopeProtocol - stream:true is emitted", "[qwen][serializer]") {
    auto req = make_simple_request();
    req.stream = true;
    REQUIRE_THAT(DashScopeProtocol{}.serialize(req),
                 Catch::Matchers::ContainsSubstring(R"("stream":true)"));
}

TEST_CASE("DashScopeProtocol - stream:false is emitted", "[qwen][serializer]") {
    auto req = make_simple_request();
    req.stream = false;
    REQUIRE_THAT(DashScopeProtocol{}.serialize(req),
                 Catch::Matchers::ContainsSubstring(R"("stream":false)"));
}

TEST_CASE("DashScopeProtocol - user message appears in payload", "[qwen][serializer]") {
    auto payload = DashScopeProtocol{}.serialize(
        make_simple_request("qwen3-coder-plus", "write a sort function"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring("write a sort function"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("role":"user")"));
}

TEST_CASE("DashScopeProtocol - empty messages list produces valid JSON", "[qwen][serializer]") {
    ChatRequest req;
    req.model  = "qwen3-coder-plus";
    req.stream = true;
    REQUIRE_THAT(DashScopeProtocol{}.serialize(req),
                 Catch::Matchers::ContainsSubstring(R"("messages":[])"));
}

TEST_CASE("DashScopeProtocol - temperature included when set", "[qwen][serializer]") {
    auto req = make_simple_request();
    req.temperature = 0.6f;
    REQUIRE_THAT(DashScopeProtocol{}.serialize(req),
                 Catch::Matchers::ContainsSubstring(R"("temperature")"));
}

TEST_CASE("DashScopeProtocol - temperature omitted when not set", "[qwen][serializer]") {
    REQUIRE_THAT(DashScopeProtocol{}.serialize(make_simple_request()),
                 !Catch::Matchers::ContainsSubstring("temperature"));
}

TEST_CASE("DashScopeProtocol - max_tokens included when set", "[qwen][serializer]") {
    auto req = make_simple_request();
    req.max_tokens = 8192;
    REQUIRE_THAT(DashScopeProtocol{}.serialize(req),
                 Catch::Matchers::ContainsSubstring(R"("max_tokens":8192)"));
}

TEST_CASE("DashScopeProtocol - stream_options with include_usage emitted for streaming",
          "[qwen][serializer]") {
    // DashScope protocol enables stream_usage by default (like Kimi).
    auto req = make_simple_request();
    req.stream = true;
    auto payload = DashScopeProtocol{}.serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("stream_options")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("include_usage":true)"));
}

TEST_CASE("DashScopeProtocol - stream_options omitted for non-streaming requests",
          "[qwen][serializer]") {
    auto req = make_simple_request();
    req.stream = false;
    REQUIRE_THAT(DashScopeProtocol{}.serialize(req),
                 !Catch::Matchers::ContainsSubstring("stream_options"));
}

// ─────────────────────────────────────────────────────────────────────────────
// Serialization — Qwen3 thinking mode
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("DashScopeProtocol - thinking fields absent when budget is zero",
          "[qwen][serializer][thinking]") {
    auto payload = DashScopeProtocol{/*thinking_budget=*/0}.serialize(make_simple_request());
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring("enable_thinking"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring("thinking_budget"));
    // Qwen Code still stamps preserve_thinking so tool turns keep the trace.
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("preserve_thinking":true)"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring("vl_high_resolution_images"));
}

TEST_CASE("DashScopeProtocol - preserve_thinking covers Coding Plan coder models",
          "[qwen][serializer][thinking][coding-plan]") {
    auto req = make_simple_request("qwen3-coder-plus");
    req.effort = "high";
    const auto payload = DashScopeProtocol(0, "high").serialize(req);
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring("enable_thinking"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("preserve_thinking":true)"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring("vl_high_resolution_images"));
}

TEST_CASE("DashScopeProtocol - vision models request high-resolution images",
          "[qwen][serializer][vision]") {
    auto payload = DashScopeProtocol(0, "high").serialize(
        make_simple_request("qwen3.5-plus"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("vl_high_resolution_images":true)"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("preserve_thinking":true)"));
    for (const auto* model : {"qwen3.7-plus", "qwen3-vl-plus", "qwen-vl-max"}) {
        CAPTURE(model);
        payload = DashScopeProtocol(0, "high").serialize(make_simple_request(model));
        REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
            R"("vl_high_resolution_images":true)"));
    }
    // qwen3.8/qwen4 understand images but ignore the flag (live Token Plan
    // probe 2026-12-13: identical image_tokens); Qwen Code's isVisionModel
    // list leaves them off, so Filo no longer stamps it there.
    for (const auto* model : {"qwen4-max", "qwen3.8-max", "qwen3.8-flash",
                              "qwen3-vl-flash", "qwen4-plus"}) {
        CAPTURE(model);
        payload = DashScopeProtocol(0, "high").serialize(make_simple_request(model));
        REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring("vl_high_resolution_images"));
    }
    payload = DashScopeProtocol(0, "high").serialize(make_simple_request("qwen4-max"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("reasoning_effort":"high")"));
}

TEST_CASE("DashScopeProtocol - preserve_thinking covers every hosted model",
          "[qwen][serializer][thinking]") {
    // Qwen Code stamps preserve_thinking on every DashScope chat request,
    // including the third-party models the endpoint hosts.
    for (const auto* model : {"glm-5.2", "deepseek-v4-pro", "MiniMax-M2.5", "kimi-k2.5"}) {
        CAPTURE(model);
        const auto payload = DashScopeProtocol(0, "high").serialize(make_simple_request(model));
        REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("preserve_thinking":true)"));
    }
}

TEST_CASE("DashScopeProtocol - hosted MiniMax-M2.5 thinks mandatorily",
          "[qwen][serializer][thinking][minimax]") {
    // Qwen Code preset: thinkingMandatory, canDisable:false — even an
    // explicit disable keeps the toggle on.
    for (const auto* effort : {"", "high", "none", "off"}) {
        CAPTURE(effort);
        auto req = make_simple_request("MiniMax-M2.5");
        req.effort = effort;
        const auto payload = DashScopeProtocol(0, "high").serialize(req);
        REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("enable_thinking":true)"));
        REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("enable_thinking":false)"));
    }
}

TEST_CASE("DashScopeProtocol - enable_thinking injected when budget > 0",
          "[qwen][serializer][thinking]") {
    auto payload = DashScopeProtocol{/*thinking_budget=*/4096}.serialize(make_simple_request("qwen3.7-plus"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("enable_thinking":true)"));
}

TEST_CASE("DashScopeProtocol - thinking_budget value injected correctly",
          "[qwen][serializer][thinking]") {
    auto payload = DashScopeProtocol{8192}.serialize(make_simple_request("qwen3.7-plus"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("thinking_budget":8192)"));
}

TEST_CASE("DashScopeProtocol - both thinking fields co-exist in the same payload",
          "[qwen][serializer][thinking]") {
    auto payload = DashScopeProtocol{16000}.serialize(make_simple_request("qwen3-max"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("enable_thinking":true)"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("thinking_budget":16000)"));
    // Sanity: the model is still in there.
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("model":"qwen3-max")"));
}

TEST_CASE("DashScopeProtocol - preserves assistant reasoning across tool turns",
          "[qwen][serializer][thinking][tools]") {
    auto req = make_simple_request("qwen3.7-plus");
    Message assistant;
    assistant.role = "assistant";
    assistant.reasoning_content = "Need to inspect the repository first.";
    assistant.tool_calls.push_back(ToolCall{
        .id = "call_1",
        .function = {.name = "read", .arguments = R"({"path":"README.md"})"},
    });
    req.messages.insert(req.messages.begin() + 1, std::move(assistant));

    const auto payload = DashScopeProtocol(0, "high").serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("reasoning_content":"Need to inspect the repository first.")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("preserve_thinking":true)"));
}

TEST_CASE("DashScopeProtocol - steering after reasoning-only assistant keeps required content",
          "[qwen][serializer][thinking][steering]") {
    auto req = make_simple_request("qwen3.7-plus", "Steer the unfinished turn");
    req.messages.insert(req.messages.begin(), Message{
        .role = "assistant",
        .reasoning_content = "I was planning the next edit.",
        .reasoning_protocol = "dashscope",
    });

    const auto payload = DashScopeProtocol(0, "high").serialize(req);
    require_valid_json(payload);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("role":"assistant","content":"","reasoning_content":"I was planning the next edit.")"));
}

TEST_CASE("DashScopeProtocol - tool-call-only assistant keeps required empty content",
          "[qwen][serializer][tools]") {
    for (const auto model : {"qwen3.7-plus", "qwen3.8-max", "coder-model"}) {
        CAPTURE(model);
        auto req = make_simple_request(model);
        Message assistant;
        assistant.role = "assistant";
        assistant.tool_calls.push_back(ToolCall{
            .id = "call_1",
            .function = {.name = "read", .arguments = R"({"path":"README.md"})"},
        });
        req.messages.insert(req.messages.begin(), std::move(assistant));

        const auto payload = DashScopeProtocol(0, "high").serialize(req);
        require_valid_json(payload);
        REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
            R"("role":"assistant","content":"","tool_calls")"));
    }
}

TEST_CASE("Token Plan replays Claude tool-only history with required empty content",
          "[qwen][token-plan][serializer][tools][cross-provider]") {
    ChatRequest req;
    req.model = "qwen3.8-max";
    req.stream = true;
    req.messages = {
        Message{.role = "user", .content = "Inspect the project."},
        Message{
            .role = "assistant",
            .tool_calls = {ToolCall{
                .id = "toolu_claude_1",
                .function = {.name = "read_file", .arguments = R"({"path":"README.md"})"},
            }, ToolCall{
                .id = "toolu_claude_2",
                .function = {.name = "grep", .arguments = R"({"pattern":"TODO"})"},
            }},
            // An Anthropic continuation may accompany a tool turn, but it is
            // deliberately not replayed through the DashScope wire format.
            .continuation_items = {ContinuationItem{
                .provider = "claude-sonnet-4-6",
                .kind = "thinking",
                .payload = R"({"type":"thinking","thinking":"inspect first"})",
            }},
        },
        Message{
            .role = "tool",
            .content = "# Filo",
            .tool_call_id = "toolu_claude_1",
        },
        Message{
            .role = "tool",
            .content = "src/main.cpp: TODO",
            .tool_call_id = "toolu_claude_2",
        },
        Message{.role = "user", .content = "Continue."},
    };

    const auto payload = DashScopeTokenPlanProtocol{}.serialize(req);
    require_valid_json(payload);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("role":"assistant","content":"","tool_calls")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("id":"toolu_claude_2")"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(
        R"("role":"assistant","content":null,"tool_calls")"));
}

TEST_CASE("Token Plan keeps third-party model tool history unchanged",
          "[qwen][token-plan][serializer][tools][third-party]") {
    ChatRequest req;
    req.model = "glm-5.2";
    req.messages = {
        Message{
            .role = "assistant",
            .tool_calls = {ToolCall{
                .id = "call_glm_1",
                .function = {.name = "read_file", .arguments = R"({"path":"README.md"})"},
            }},
        },
        Message{
            .role = "tool",
            .content = "# Filo",
            .tool_call_id = "call_glm_1",
        },
        Message{.role = "user", .content = "Continue."},
    };

    const auto payload = DashScopeTokenPlanProtocol{}.serialize(req);
    require_valid_json(payload);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("role":"assistant","content":null,"tool_calls")"));
}

TEST_CASE("DashScopeProtocol - does not replay foreign reasoning state",
          "[qwen][serializer][thinking][provenance]") {
    auto req = make_simple_request("qwen3.7-plus");
    req.messages.insert(req.messages.begin() + 1, Message{
        .role = "assistant",
        .content = "Prior answer.",
        .reasoning_content = "Kimi reasoning",
        .reasoning_protocol = "kimi",
    });

    const auto payload = DashScopeProtocol(0, "high").serialize(req);
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring("Kimi reasoning"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring("reasoning_content"));
}

TEST_CASE("DashScopeProtocol - effort can disable hybrid thinking",
          "[qwen][serializer][thinking][effort]") {
    auto req = make_simple_request("qwen3.7-plus");
    req.effort = "none";
    const auto payload = DashScopeProtocol(8192, "high").serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("enable_thinking":false)"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring("thinking_budget"));
}

TEST_CASE("DashScopeProtocol - qwen3.8 sends the native effort tier alone",
          "[qwen][serializer][thinking][effort]") {
    auto req = make_simple_request("qwen3.8-max");
    req.effort = "max";

    const auto payload = DashScopeProtocol(8192, "high").serialize(req);
    require_valid_json(payload);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("reasoning_effort":"xhigh")"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring("enable_thinking"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring("thinking_budget"));
}

TEST_CASE("DashScopeProtocol - qwen3.8-max turns thinking off with reasoning_effort none",
          "[qwen][serializer][thinking][effort]") {
    auto req = make_simple_request("qwen3.8-max");
    req.effort = "none";

    const auto payload = DashScopeProtocol(8192, "high").serialize(req);
    require_valid_json(payload);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("reasoning_effort":"none")"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring("enable_thinking"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring("thinking_budget"));
}

TEST_CASE("Token Plan normalizes Qwen 3.8 effort for aliases and Flash",
          "[qwen][serializer][thinking][effort]") {
    for (const auto model : {"qwen3.8-max", "qwen3.8-max-preview",
                             "qwen3.8-max-0902", "qwen3.8-flash"}) {
        for (const auto& [configured, expected] :
             {std::pair{"minimal", "low"}, {"low", "low"}, {"medium", "medium"},
              {"high", "xhigh"}, {"xhigh", "xhigh"}, {"max", "xhigh"},
              {" MAX ", "xhigh"}}) {
            CAPTURE(model, configured);
            auto request = make_simple_request(model);
            request.effort = configured;
            const auto payload = DashScopeTokenPlanProtocol{}.serialize(request);
            REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
                std::string(R"("reasoning_effort":")") + expected + '"'));
            CHECK_THAT(payload, !Catch::Matchers::ContainsSubstring("enable_thinking"));
            CHECK_THAT(payload, !Catch::Matchers::ContainsSubstring("thinking_budget"));
        }
    }
    auto flash = make_simple_request("qwen3.8-flash");
    flash.effort = "none";
    const auto payload = DashScopeTokenPlanProtocol{}.serialize(flash);
    // The tiered family reads reasoning_effort, so "none" is its disable and
    // the on/off toggle is not sent at all.
    CHECK_THAT(payload, Catch::Matchers::ContainsSubstring(R"("reasoning_effort":"none")"));
    CHECK_THAT(payload, !Catch::Matchers::ContainsSubstring("enable_thinking"));
}

TEST_CASE("Qwen 4 and latest-series previews take the tiered effort contract at 1M",
          "[qwen][serializer][thinking][effort][qwen4]") {
    for (const auto model : {"qwen4-max", "qwen4-plus", "qwen4.5-max",
                             "qwen-latest-series-invite-202610-m4"}) {
        CAPTURE(model);
        CHECK(get_max_context_size(model) == 1'000'000);
        CHECK(qwen_endpoint_context_window(model) == 1'000'000);

        const auto caps = DashScopeTokenPlanProtocol{}.reasoning_capabilities(model);
        CHECK(caps.supports_effort());
        CHECK(caps.supports(ReasoningCapability::Disable));
        CHECK(caps.supports(ReasoningCapability::XHighEffort));
        CHECK_FALSE(caps.supports(ReasoningCapability::MapsHighToXHigh));
        CHECK(resolve_reasoning_effort("high", caps).effective == "high");
        CHECK(resolve_reasoning_effort("max", caps).effective == "xhigh");

        const bool qwen4_max = std::string_view(model) == "qwen4-max";
        for (const auto& [configured, expected] :
             {std::pair{"minimal", "low"}, {"low", "low"},
              {"medium", qwen4_max ? "high" : "medium"},
              {"high", "high"}, {"xhigh", "xhigh"}, {"max", "xhigh"}}) {
            CAPTURE(configured);
            auto request = make_simple_request(model);
            request.effort = configured;
            const auto payload = DashScopeTokenPlanProtocol{}.serialize(request);
            require_valid_json(payload);
            CHECK_THAT(payload, Catch::Matchers::ContainsSubstring(
                std::string(R"("reasoning_effort":")") + expected + '"'));
            CHECK_THAT(payload, !Catch::Matchers::ContainsSubstring("enable_thinking"));
            CHECK_THAT(payload, Catch::Matchers::ContainsSubstring(R"("preserve_thinking":true)"));
        }
    }

    auto request = make_simple_request("qwen4-max");
    const auto responses = DashScopeResponsesProtocol({.default_effort = "high"}).serialize(request);
    require_valid_json(responses);
    CHECK_THAT(responses, Catch::Matchers::ContainsSubstring(R"("reasoning":{"effort":"high"})"));
    CHECK_THAT(responses, !Catch::Matchers::ContainsSubstring(R"("effort":"xhigh")"));
}

TEST_CASE("Qwen4-Max clamps medium to high and caps non-thinking output like Qwen Code",
          "[qwen][serializer][thinking][effort][qwen4]") {
    DashScopeProtocol chat(0, "high");
    auto request = make_simple_request("qwen4-max");
    request.effort = "medium";
    CHECK_THAT(chat.serialize(request),
               Catch::Matchers::ContainsSubstring(R"("reasoning_effort":"high")"));
    CHECK(resolve_reasoning_effort("medium", chat.reasoning_capabilities("qwen4-max")).effective
          == "high");
    // Other tiered routes still forward medium.
    auto plus = make_simple_request("qwen4-plus");
    plus.effort = "medium";
    CHECK_THAT(chat.serialize(plus),
               Catch::Matchers::ContainsSubstring(R"("reasoning_effort":"medium")"));

    request.max_tokens = 262144;
    request.effort = "high";
    CHECK_THAT(chat.serialize(request), Catch::Matchers::ContainsSubstring(R"("max_tokens":262144)"));
    request.effort = "none";
    const auto off = chat.serialize(request);
    require_valid_json(off);
    CHECK_THAT(off, Catch::Matchers::ContainsSubstring(R"("max_tokens":131072)"));
    CHECK_THAT(off, Catch::Matchers::ContainsSubstring(R"("reasoning_effort":"none")"));

    const auto responses = DashScopeResponsesProtocol({.default_effort = "high"}).serialize(request);
    require_valid_json(responses);
    CHECK_THAT(responses, Catch::Matchers::ContainsSubstring("131072"));
    CHECK_THAT(responses, !Catch::Matchers::ContainsSubstring("262144"));
}

TEST_CASE("Alibaba Model Studio forwards the full qwen3.8 effort ladder like Qwen Code",
          "[qwen][serializer][thinking][effort]") {
    const DashScopeTokenPlanProtocol alibaba({.full_effort_ladder = true});
    const DashScopeTokenPlanProtocol qwencloud;
    for (const auto model : {"qwen3.8-max", "qwen3.8-max-0902", "qwen3.8-flash"}) {
        CAPTURE(model);
        const auto caps = alibaba.reasoning_capabilities(model);
        CHECK(resolve_reasoning_effort("high", caps).effective == "high");
        CHECK(resolve_reasoning_effort("max", caps).effective == "max");
        CHECK(resolve_reasoning_effort("medium", caps).effective == "medium");
        CHECK(resolve_reasoning_effort("high", qwencloud.reasoning_capabilities(model)).effective
              == "xhigh");

        for (const auto effort : {"low", "medium", "high", "xhigh", "max"}) {
            CAPTURE(effort);
            auto request = make_simple_request(model);
            request.effort = effort;
            CHECK_THAT(alibaba.serialize(request), Catch::Matchers::ContainsSubstring(
                std::string(R"("reasoning_effort":")") + effort + '"'));
        }
        auto high = make_simple_request(model);
        high.effort = "high";
        CHECK_THAT(qwencloud.serialize(high),
                   Catch::Matchers::ContainsSubstring(R"("reasoning_effort":"xhigh")"));
        // The provider default stands for the model default, xhigh on qwen3.8.
        CHECK_THAT(alibaba.serialize(make_simple_request(model)),
                   Catch::Matchers::ContainsSubstring(R"("reasoning_effort":"xhigh")"));
    }
    // qwen4-max keeps its own ladder on every host.
    auto qwen4 = make_simple_request("qwen4-max");
    qwen4.effort = "max";
    CHECK_THAT(alibaba.serialize(qwen4),
               Catch::Matchers::ContainsSubstring(R"("reasoning_effort":"xhigh")"));
}

TEST_CASE("Kimi K3 on DashScope switches thinking with reasoning_effort only",
          "[qwen][serializer][thinking][effort]") {
    DashScopeProtocol protocol(0, "high");
    auto request = make_simple_request("kimi-k3");
    request.effort = "none";
    const auto off = protocol.serialize(request);
    require_valid_json(off);
    CHECK_THAT(off, Catch::Matchers::ContainsSubstring(R"("reasoning_effort":"none")"));
    CHECK_THAT(off, !Catch::Matchers::ContainsSubstring("enable_thinking"));

    request.effort = "low";
    const auto low = protocol.serialize(request);
    CHECK_THAT(low, Catch::Matchers::ContainsSubstring(R"("reasoning_effort":"low")"));
    CHECK_THAT(low, !Catch::Matchers::ContainsSubstring("enable_thinking"));
    CHECK_THAT(low, Catch::Matchers::ContainsSubstring(R"("preserve_thinking":true)"));
}

TEST_CASE("Token Plan preserves a Qwen 3.8 budget without competing effort",
          "[qwen][serializer][thinking][effort]") {
    DashScopeTokenPlanProtocol protocol({.thinking_budget = 4096});
    auto request = make_simple_request("qwen3.8-max");
    const auto payload = protocol.serialize(request);
    CHECK_THAT(payload, Catch::Matchers::ContainsSubstring(R"("thinking_budget":4096)"));
    CHECK_THAT(payload, !Catch::Matchers::ContainsSubstring("reasoning_effort"));
    request.effort = "low";
    const auto override_payload = protocol.serialize(request);
    CHECK_THAT(override_payload, Catch::Matchers::ContainsSubstring(R"("reasoning_effort":"low")"));
    CHECK_THAT(override_payload, !Catch::Matchers::ContainsSubstring("thinking_budget"));
}

TEST_CASE("DashScopeProtocol - streaming requests carry cache anchors and metadata",
          "[qwen][serializer][cache][metadata]") {
    ChatRequest req;
    req.model = "qwen3.7-plus";
    req.stream = true;
    req.session_id = "session-42";
    req.transport_turn_id = "prompt-7";
    req.messages = {
        Message{.role = "system", .content = "Stable instructions"},
        Message{.role = "user", .content = "Latest prompt"},
    };
    Tool first_tool;
    first_tool.function.name = "read";
    first_tool.function.description = "Read a file";
    Tool last_tool;
    last_tool.function.name = "run_command";
    last_tool.function.description = "Run a command";
    req.tools = {std::move(first_tool), std::move(last_tool)};

    const auto payload = DashScopeTokenPlanProtocol{}.serialize(req);
    require_valid_json(payload);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("metadata":{"sessionId":"session-42","promptId":"prompt-7"})"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("text":"Stable instructions","cache_control":{"type":"ephemeral"})"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("text":"Latest prompt","cache_control":{"type":"ephemeral"})"));
    const auto first_tool_position = payload.find(R"("name":"read")");
    const auto last_tool_position = payload.find(R"("name":"run_command")");
    const auto tool_cache_position = payload.find(
        R"("cache_control":{"type":"ephemeral"})", last_tool_position);
    const auto messages_position = payload.find(R"("messages")");
    REQUIRE(first_tool_position != std::string::npos);
    REQUIRE(last_tool_position != std::string::npos);
    REQUIRE(tool_cache_position != std::string::npos);
    CHECK(first_tool_position < last_tool_position);
    CHECK(last_tool_position < tool_cache_position);
    CHECK(tool_cache_position < messages_position);
}

TEST_CASE("DashScopeProtocol - the latest-message anchor skips request-local messages",
          "[qwen][serializer][cache]") {
    ChatRequest req;
    req.model = "qwen3.8-flash";
    req.stream = true;
    ToolCall call;
    call.id = "call_1";
    call.function = {.name = "read", .arguments = "{}"};
    req.messages = {
        Message{.role = "system", .content = "Stable instructions"},
        Message{.role = "user", .content = "Survey the repo"},
        Message{.role = "assistant", .tool_calls = {call}},
        Message{.role = "tool", .content = "file contents", .tool_call_id = "call_1"},
        Message{.role = "user", .content = "Step budget: 2 tool steps left"},
    };
    Tool tool;
    tool.function.name = "read";
    req.tools = {tool};
    constexpr std::string_view marker = R"(,"cache_control":{"type":"ephemeral"})";

    // Without the hint the notice is the latest message and takes the anchor.
    auto payload = DashScopeTokenPlanProtocol{}.serialize(req);
    require_valid_json(payload);
    CHECK_THAT(payload, Catch::Matchers::ContainsSubstring(
        std::format(R"("text":"Step budget: 2 tool steps left"{})", marker)));

    // The next request repeats the tool result, not the notice: the anchor
    // goes there, so the entry it writes is read again.
    req.request_local_messages = 1;
    payload = DashScopeTokenPlanProtocol{}.serialize(req);
    require_valid_json(payload);
    CHECK_THAT(payload, Catch::Matchers::ContainsSubstring(
        std::format(R"("text":"file contents"{})", marker)));
    CHECK_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"({"role":"user","content":"Step budget: 2 tool steps left"})"));
    CHECK_THAT(payload, Catch::Matchers::ContainsSubstring(
        std::format(R"("text":"Stable instructions"{})", marker)));
}

TEST_CASE("DashScopeProtocol - non-streaming cache control is system-only",
          "[qwen][serializer][cache]") {
    ChatRequest req;
    req.model = "qwen3.7-plus";
    req.stream = false;
    req.messages = {
        Message{.role = "system", .content = "Stable instructions"},
        Message{.role = "user", .content = "Latest prompt"},
    };

    const auto payload = DashScopeTokenPlanProtocol{}.serialize(req);
    require_valid_json(payload);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("text":"Stable instructions","cache_control":{"type":"ephemeral"})"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("content":"Latest prompt")"));
}

TEST_CASE("DashScopeProtocol - sends hosted GLM thinking toggle without effort or budget",
          "[qwen][serializer][thinking][token-plan]") {
    auto req = make_simple_request("glm-5.2");
    req.effort = "high";
    const auto payload = DashScopeProtocol(8192, "high").serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("enable_thinking":true)"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring("reasoning_effort"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring("thinking_budget"));
}

TEST_CASE("DashScope Responses - Token Plan payload enables native features",
          "[qwen][responses][token-plan]") {
    auto req = make_simple_request("qwen3.8-max");
    req.prompt_cache_key = "filo-session";
    req.effort = "max";

    const auto payload = DashScopeResponsesProtocol({
        .default_effort = "high",
        .enable_hosted_tools = true,
    }).serialize(req);
    require_valid_json(payload);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("reasoning":{"effort":"xhigh"})"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"({"type":"web_search"})"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"({"type":"code_interpreter"})"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"({"type":"web_extractor"})"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("store")"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring("prompt_cache_key"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("include":[])"));
}

TEST_CASE("DashScope Responses retains its hosted/local tool serialization policy",
          "[qwen][responses][token-plan][isolation]") {
    auto req = make_simple_request("qwen3.8-max");
    Tool local_tool;
    local_tool.function.name = "read";
    local_tool.function.description = "Read a file";
    req.tools.push_back(std::move(local_tool));

    const auto payload = DashScopeResponsesProtocol({
        .enable_hosted_tools = true,
    }).serialize(req);

    // Grok's collision policy must not reorder DashScope's established payload.
    const auto hosted_pos = payload.find(R"({"type":"web_search"})");
    const auto local_pos = payload.find(R"("name":"read")");
    REQUIRE(hosted_pos != std::string::npos);
    REQUIRE(local_pos != std::string::npos);
    CHECK(hosted_pos < local_pos);
}

TEST_CASE("DashScope Responses - Token Plan omits Qwen-only features for GLM",
          "[qwen][responses][token-plan][glm]") {
    auto req = make_simple_request("glm-5.2");
    req.effort = "high";
    Tool local_tool;
    local_tool.function.name = "read";
    local_tool.function.description = "Read a file";
    local_tool.function.input_schema =
        R"({"type":"object","properties":{"path":{"type":"string"}},"required":["path"]})";
    req.tools.push_back(std::move(local_tool));

    const auto payload = DashScopeResponsesProtocol({
        .default_effort = "high",
        .enable_hosted_tools = true,
    }).serialize(req);

    require_valid_json(payload);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("model":"glm-5.2")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("name":"read")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("enable_thinking":true)"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("reasoning":)"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(
        R"({"type":"web_search"})"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(
        R"({"type":"code_interpreter"})"));
}

TEST_CASE("Qwen Token Plan hosted tools are selected by model generation",
          "[qwen][responses][token-plan][traits]") {
    CHECK(core::llm::qwen_model_supports_token_plan_hosted_tools(
        "qwen3.8-max"));
    CHECK(core::llm::qwen_model_supports_token_plan_hosted_tools(
        "qwen3.7-plus"));
    CHECK(core::llm::qwen_model_supports_token_plan_hosted_tools(
        "qwen3.6-flash"));
    CHECK_FALSE(core::llm::qwen_model_supports_token_plan_hosted_tools(
        "qwen3.5-plus"));
    CHECK_FALSE(core::llm::qwen_model_supports_token_plan_hosted_tools(
        "glm-5.2"));
    CHECK_FALSE(core::llm::qwen_model_supports_token_plan_hosted_tools(
        "deepseek-v4-pro"));
}

TEST_CASE("Qwen model traits match Qwen Code",
          "[qwen][traits]") {
    CHECK_FALSE(core::llm::qwen_model_supports_high_resolution_images("qwen3-coder-plus"));
    CHECK(core::llm::qwen_model_supports_high_resolution_images("qwen3.5-plus"));
    CHECK(core::llm::qwen_model_supports_high_resolution_images("coder-model"));
    CHECK(core::llm::qwen_model_supports_high_resolution_images("qwen3-vl-plus"));
    CHECK_FALSE(core::llm::qwen_model_supports_high_resolution_images("qwen3.8-max"));
    CHECK_FALSE(core::llm::qwen_model_supports_high_resolution_images("qwen4-max"));
    CHECK_FALSE(core::llm::qwen_model_supports_high_resolution_images("qwen3-vl-flash"));
    CHECK_FALSE(core::llm::qwen_model_supports_high_resolution_images("glm-5.2"));
    CHECK_FALSE(core::llm::qwen_model_supports_high_resolution_images("qwen-image-2.0"));

    CHECK(core::llm::qwen_model_requires_nonnull_assistant_content("qwen3.8-max"));
    CHECK(core::llm::qwen_model_requires_nonnull_assistant_content("coder-model"));
    CHECK_FALSE(core::llm::qwen_model_requires_nonnull_assistant_content("glm-5.2"));

    CHECK(core::llm::qwen_model_supports_vision("qwen3.5-plus"));
    CHECK(core::llm::qwen_model_supports_vision("qwen3.6-plus"));
    CHECK(core::llm::qwen_model_supports_vision("qwen3.8-max"));
    CHECK(core::llm::qwen_model_supports_vision("qwen3-vl-plus"));
    CHECK(core::llm::qwen_model_supports_vision("qwen4-max"));
    CHECK(core::llm::qwen_model_supports_vision("qwen4-max-preview"));
    CHECK_FALSE(core::llm::qwen_model_supports_vision("qwen4-plus"));
    CHECK_FALSE(core::llm::qwen_model_supports_vision("qwen4-coder-plus"));
    CHECK_FALSE(core::llm::qwen_model_supports_vision("qwen3-coder-plus"));
    CHECK_FALSE(core::llm::qwen_model_supports_vision("qwen3.7-max"));
}

TEST_CASE("DashScope Responses - sends only incremental messages with previous response",
          "[qwen][responses][continuity]") {
    ChatRequest req;
    req.model = "qwen3.7-plus";
    req.stream = true;
    req.previous_response_id = "resp_previous";
    req.messages = {
        Message{.role = "system", .content = "Always be concise."},
        Message{.role = "user", .content = "old question"},
        Message{.role = "assistant", .content = "old answer"},
        Message{.role = "user", .content = "new question"},
    };

    const auto payload = DashScopeResponsesProtocol({
        .default_effort = "high",
        .enable_hosted_tools = false,
    }).serialize(req);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("previous_response_id":"resp_previous")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("instructions":"Always be concise.")"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(
        R"("role":"system")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring("new question"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring("old question"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring("old answer"));
}

TEST_CASE("DashScope Responses - session cache headers are enabled",
          "[qwen][responses][headers]") {
    const auto headers = DashScopeResponsesProtocol{}.build_headers(make_auth("sk-sp-test"));
    REQUIRE(headers.at("X-DashScope-Session-Cache") == "enable");
    REQUIRE(headers.at("Authorization") == "Bearer sk-sp-test");
}

// ─────────────────────────────────────────────────────────────────────────────
// Headers — DashScope-specific fields
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("DashScopeProtocol - build_headers includes X-DashScope-CacheControl",
          "[qwen][headers]") {
    DashScopeProtocol proto;
    auto headers = proto.build_headers(make_auth());
    REQUIRE(headers.count("X-DashScope-CacheControl") == 1);
    REQUIRE(headers.at("X-DashScope-CacheControl") == "enable");
}

TEST_CASE("DashScopeProtocol - build_headers includes X-DashScope-UserAgent",
          "[qwen][headers]") {
    DashScopeProtocol proto;
    auto headers = proto.build_headers(make_auth());
    REQUIRE(headers.count("X-DashScope-UserAgent") == 1);
    // Value must be non-empty; exact string may change with version bumps.
    REQUIRE(!headers.at("X-DashScope-UserAgent").empty());
}

TEST_CASE("DashScopeProtocol - build_headers includes Content-Type and Accept",
          "[qwen][headers]") {
    DashScopeProtocol proto;
    auto headers = proto.build_headers(make_auth());
    REQUIRE(headers.count("Content-Type") == 1);
    REQUIRE(headers.count("Accept") == 1);
    REQUIRE_THAT(headers.at("Content-Type"),
                 Catch::Matchers::ContainsSubstring("application/json"));
}

TEST_CASE("DashScopeProtocol - build_headers includes Authorization bearer token",
          "[qwen][headers]") {
    DashScopeProtocol proto;
    auto headers = proto.build_headers(make_auth("sk-mykey"));
    REQUIRE(headers.count("Authorization") == 1);
    REQUIRE_THAT(headers.at("Authorization"),
                 Catch::Matchers::ContainsSubstring("Bearer"));
    REQUIRE_THAT(headers.at("Authorization"),
                 Catch::Matchers::ContainsSubstring("sk-mykey"));
}

// ─────────────────────────────────────────────────────────────────────────────
// URL construction
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("DashScopeProtocol - build_url appends /chat/completions", "[qwen][url]") {
    DashScopeProtocol proto;
    const std::string base = "https://dashscope.aliyuncs.com/compatible-mode/v1";
    REQUIRE(proto.build_url(base, "qwen3-coder-plus") == base + "/chat/completions");
}

// ─────────────────────────────────────────────────────────────────────────────
// SSE parsing — standard content (no thinking)
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("DashScopeProtocol - parse_event extracts content chunk", "[qwen][sse]") {
    DashScopeProtocol proto;
    const std::string event =
        R"(data: {"choices":[{"delta":{"content":"Hello world"},"index":0}]})";
    auto result = proto.parse_event(event);
    REQUIRE(!result.done);
    REQUIRE(result.chunks.size() == 1);
    REQUIRE(result.chunks[0].content == "Hello world");
    REQUIRE(result.chunks[0].reasoning_content.empty());
}

TEST_CASE("DashScopeProtocol - parse_event accepts data prefix without a space", "[qwen][sse]") {
    DashScopeProtocol proto;
    const std::string event =
        R"(data:{"choices":[{"delta":{"content":"NoSpace"},"index":0}]})";
    auto result = proto.parse_event(event);
    REQUIRE(!result.done);
    REQUIRE(result.chunks.size() == 1);
    REQUIRE(result.chunks[0].content == "NoSpace");
}

TEST_CASE("DashScopeProtocol - parse_event accepts event envelope with CRLF", "[qwen][sse]") {
    DashScopeProtocol proto;
    const std::string event =
        "event: response.output_text.delta\r\n"
        "data: {\"choices\":[{\"delta\":{\"content\":\"CRLF\"},\"index\":0}]}\r\n";
    auto result = proto.parse_event(event);
    REQUIRE(!result.done);
    REQUIRE(result.chunks.size() == 1);
    REQUIRE(result.chunks[0].content == "CRLF");
}

TEST_CASE("DashScopeProtocol - parse_event handles [DONE] sentinel", "[qwen][sse]") {
    DashScopeProtocol proto;
    auto result = proto.parse_event("data: [DONE]");
    REQUIRE(result.done);
    REQUIRE(result.chunks.empty());
}

TEST_CASE("DashScopeProtocol - parse_event ignores malformed events", "[qwen][sse]") {
    DashScopeProtocol proto;
    auto result = proto.parse_event("not-an-sse-event");
    REQUIRE(!result.done);
    REQUIRE(result.chunks.empty());
}

TEST_CASE("DashScopeProtocol - parse_event handles empty content delta gracefully",
          "[qwen][sse]") {
    DashScopeProtocol proto;
    // Empty delta — no content, no tools, no reasoning.
    const std::string event =
        R"(data: {"choices":[{"delta":{},"index":0,"finish_reason":"stop"}]})";
    auto result = proto.parse_event(event);
    REQUIRE(!result.done);
    REQUIRE(result.chunks.empty());
}

// ─────────────────────────────────────────────────────────────────────────────
// SSE parsing — reasoning_content (Qwen3 thinking mode)
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("DashScopeProtocol - parse_event extracts reasoning_content chunk",
          "[qwen][sse][thinking]") {
    DashScopeProtocol proto{4096};
    const std::string event =
        R"(data: {"choices":[{"delta":{"reasoning_content":"Let me think..."},"index":0}]})";
    auto result = proto.parse_event(event);
    REQUIRE(!result.done);
    REQUIRE(result.chunks.size() == 1);
    bool found_reasoning = false;
    for (const auto& c : result.chunks) {
        if (!c.reasoning_content.empty()) {
            REQUIRE(c.reasoning_content == "Let me think...");
            REQUIRE(c.reasoning_protocol == "dashscope");
            found_reasoning = true;
        }
    }
    REQUIRE(found_reasoning);
}

TEST_CASE("DashScopeProtocol - parse_event emits reasoning chunk independent of budget",
          "[qwen][sse][thinking]") {
    // reasoning_content in the response is parsed regardless of thinking_budget
    // — the server controls whether it sends it; we just forward what we receive.
    DashScopeProtocol proto{0};  // budget=0, but server may still send it
    const std::string event =
        R"(data: {"choices":[{"delta":{"reasoning_content":"<thinking>step</thinking>"},"index":0}]})";
    // Reasoning that carries thinking tags makes the turn untrusted until it
    // finishes (Qwen Code holds it the same way), then it is released whole.
    auto held = proto.parse_event(event);
    CHECK(held.chunks.empty());
    auto result = proto.parse_event(
        R"(data: {"choices":[{"delta":{"content":"Done."},"finish_reason":"stop","index":0}]})");
    bool found = false;
    for (const auto& c : result.chunks)
        if (c.reasoning_content == "<thinking>step</thinking>") found = true;
    REQUIRE(found);
}

TEST_CASE("DashScopeProtocol - content and reasoning_content in separate chunks",
          "[qwen][sse][thinking]") {
    // The server sends thinking tokens before content tokens in separate SSE events.
    DashScopeProtocol proto{8192};

    const std::string think_event =
        R"(data: {"choices":[{"delta":{"reasoning_content":"Thinking..."},"index":0}]})";
    const std::string content_event =
        R"(data: {"choices":[{"delta":{"content":"Final answer"},"index":0}]})";

    auto think_result   = proto.parse_event(think_event);
    auto content_result = proto.parse_event(content_event);

    bool has_reasoning = false;
    for (const auto& c : think_result.chunks)
        if (!c.reasoning_content.empty()) has_reasoning = true;
    REQUIRE(has_reasoning);

    bool has_content = false;
    for (const auto& c : content_result.chunks)
        if (!c.content.empty()) has_content = true;
    REQUIRE(has_content);
}

// ─────────────────────────────────────────────────────────────────────────────
// SSE parsing — usage extraction
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("DashScopeProtocol - parse_event extracts token usage from stream_options chunk",
          "[qwen][sse][usage]") {
    DashScopeProtocol proto;
    const std::string event =
        R"(data: {"choices":[],"usage":{"prompt_tokens":42,"completion_tokens":17}})";
    auto result = proto.parse_event(event);
    REQUIRE(result.prompt_tokens     == 42);
    REQUIRE(result.completion_tokens == 17);
}

TEST_CASE("DashScopeProtocol - parses cached and reasoning token details",
          "[qwen][sse][usage]") {
    DashScopeProtocol proto;
    const auto result = proto.parse_event(
        R"(data: {"choices":[],"usage":{"prompt_tokens":1520,"completion_tokens":300,"prompt_tokens_details":{"cached_tokens":1480,"cache_creation_input_tokens":20},"completion_tokens_details":{"reasoning_tokens":245}}})");
    REQUIRE(result.prompt_tokens == 1520);
    REQUIRE(result.completion_tokens == 300);
    REQUIRE(result.cached_prompt_tokens == 1480);
    REQUIRE(result.cache_creation_prompt_tokens == 20);
    REQUIRE(result.reasoning_tokens == 245);
}

TEST_CASE("DashScope Responses - parses detailed Token Plan usage",
          "[qwen][responses][usage]") {
    DashScopeResponsesProtocol proto;
    const auto result = proto.parse_event(
        "event: response.completed\n"
        R"(data: {"type":"response.completed","response":{"id":"resp_1","usage":{"input_tokens":1520,"output_tokens":300,"input_tokens_details":{"cached_tokens":1480,"cache_creation_input_tokens":20},"output_tokens_details":{"reasoning_tokens":245}}}})");
    REQUIRE(result.done);
    REQUIRE(result.prompt_tokens == 1520);
    REQUIRE(result.completion_tokens == 300);
    REQUIRE(result.cached_prompt_tokens == 1480);
    REQUIRE(result.cache_creation_prompt_tokens == 20);
    REQUIRE(result.reasoning_tokens == 245);
}

TEST_CASE("DashScope Responses - does not concatenate provisional and completed tool arguments",
          "[qwen][responses][sse][tools]") {
    DashScopeResponsesProtocol protocol;

    const auto added = protocol.parse_event(
        "event: response.output_item.added\n"
        R"(data: {"type":"response.output_item.added","output_index":0,"item":{"id":"fc_1","type":"function_call","call_id":"call_1","name":"list_directory","arguments":"{}","status":"in_progress"}})");
    REQUIRE(added.chunks.empty());

    const auto done = protocol.parse_event(
        "event: response.output_item.done\n"
        R"(data: {"type":"response.output_item.done","output_index":0,"item":{"id":"fc_1","type":"function_call","call_id":"call_1","name":"list_directory","arguments":"{\"path\":\"Lampo/Prompter\"}","status":"completed"}})");
    REQUIRE(done.chunks.empty());
    const auto completed = protocol.parse_event(
        R"(data: {"type":"response.completed","response":{"id":"resp_1","status":"completed"}})");
    REQUIRE(completed.done);
    REQUIRE(completed.chunks.size() == 1);
    REQUIRE(completed.chunks.front().tools.size() == 1);
    CHECK(completed.chunks.front().tools.front().function.arguments
          == R"({"path":"Lampo/Prompter"})");
}

TEST_CASE("Token Plan follows Qwen Code's Chat Completions generation path",
          "[qwen][token-plan][routing]") {
    DashScopeTokenPlanProtocol protocol;
    const auto req = make_simple_request("qwen3.8-max");
    const auto payload = protocol.serialize(req);

    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("messages":[)"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("input":[)"));
    REQUIRE(protocol.build_url("https://example.test/v1", req.model)
            == "https://example.test/v1/chat/completions");
}

TEST_CASE("Token Plan sends local images as Chat Completions data URLs",
          "[qwen][token-plan][routing][vision]") {
    DashScopeTokenPlanProtocol protocol;
    const auto image = make_temp_qwen_image_file();

    ChatRequest req;
    req.model = "qwen3.8-max";
    req.messages.push_back(Message{
        .role = "user",
        .content = "Read the error in this screenshot.",
        .content_parts = {
            ContentPart::make_text("Read the error in this screenshot."),
            ContentPart::make_image(image.string(), "image/png"),
        },
    });

    const auto payload = protocol.serialize(req);
    require_valid_json(payload);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("messages":[)"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("type":"image_url")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring("data:image/png;base64,"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("type":"input_image")"));
    REQUIRE(protocol.build_url("https://example.test/v1", req.model)
            == "https://example.test/v1/chat/completions");
}

TEST_CASE("Token Plan replays a screenshot after its original file is removed",
          "[qwen][token-plan][routing][vision][history]") {
    const auto image = make_temp_qwen_image_file();
    const auto expanded = core::context::expand_prompt(
        "Read this screenshot @\"" + image.string() + "\".",
        std::filesystem::current_path());

    REQUIRE(expanded.content_parts.size() == 3);
    REQUIRE(expanded.content_parts[1].type == ContentPartType::Image);
    REQUIRE_THAT(expanded.content_parts[1].url,
                 Catch::Matchers::StartsWith("data:image/png;base64,"));
    std::filesystem::remove(image);

    ChatRequest req;
    req.model = "qwen3.8-max";
    req.messages.push_back(Message{
        .role = "user",
        .content = expanded.display_text,
        .content_parts = expanded.content_parts,
    });

    const std::string payload = DashScopeTokenPlanProtocol{}.serialize(req);
    require_valid_json(payload);
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("type":"image_url")"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring("ZmFrZS1pbWFnZQ=="));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring("[Attached image unavailable:"));
}

TEST_CASE("Token Plan caps replayed image history below DashScope's hard limit",
          "[qwen][token-plan][vision][history]") {
    ChatRequest req;
    req.model = "qwen3.8-max";
    Message message{.role = "user"};
    for (int i = 0; i < 251; ++i) {
        message.content_parts.push_back(
            ContentPart::make_image_url("data:image/png;base64,ZmFrZS1pbWFnZQ=="));
    }
    req.messages.push_back(std::move(message));

    const std::string payload = DashScopeTokenPlanProtocol{}.serialize(req);
    require_valid_json(payload);
    REQUIRE(count_occurrences(payload, R"("type":"image_url")") == 250);
    REQUIRE_THAT(payload,
                 Catch::Matchers::ContainsSubstring(
                     "[Attached image omitted from this request to stay within the provider image limit]"));
    REQUIRE(req.messages[0].content_parts.size() == 251);
    REQUIRE(req.messages[0].content_parts[0].type == ContentPartType::Image);
}

TEST_CASE("Token Plan routes third-party models through Chat Completions",
          "[qwen][token-plan][routing]") {
    DashScopeTokenPlanProtocol protocol;
    const auto req = make_simple_request("glm-5.2");
    const auto payload = protocol.serialize(req);

    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(R"("messages":[)"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring(R"("input":[)"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring("enable_thinking"));
    REQUIRE_THAT(payload, !Catch::Matchers::ContainsSubstring("cache_control"));
    REQUIRE_THAT(payload, Catch::Matchers::ContainsSubstring(
        R"("content":"Hello")"));
    REQUIRE(protocol.build_url("https://example.test/v1", req.model)
            == "https://example.test/v1/chat/completions");
}

TEST_CASE("Token Plan Chat route parses fragmented GLM tool arguments",
          "[qwen][token-plan][routing][tools]") {
    DashScopeTokenPlanProtocol protocol;
    auto request = make_simple_request("glm-5.2");
    protocol.prepare_request(request);

    const auto named = protocol.parse_event(
        R"(data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"ping","arguments":"{"}}]}}]})");
    REQUIRE(named.chunks.empty());

    const auto args = protocol.parse_event(
        R"(data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"value\":\"ok\"}"}}]}}]})");
    REQUIRE(args.chunks.empty());
    const auto done = protocol.parse_event("data: [DONE]");
    REQUIRE(done.chunks.size() == 1);
    REQUIRE(done.chunks.front().tools.size() == 1);
    REQUIRE(done.chunks.front().tools.front().function.name == "ping");
    REQUIRE(done.chunks.front().tools.front().function.arguments
            == R"({"value":"ok"})");
}

TEST_CASE("Token Plan does not guess reasoning controls for an unknown future model",
          "[qwen][token-plan][routing][traits]") {
    // qwen4 is no longer unknown: Qwen Code gives every qwen4 variant the
    // tiered contract, so the probe uses a generation nobody has described.
    CHECK_FALSE(DashScopeTokenPlanProtocol{}.reasoning_capabilities("qwen5-coder")
          .supports_effort());
}

// ─────────────────────────────────────────────────────────────────────────────
// Retry policy
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("DashScopeProtocol - 429 is retryable", "[qwen][retry]") {
    DashScopeProtocol proto;
    REQUIRE(proto.is_retryable(make_response(429).view()));
}

TEST_CASE("Token Plan - allocation quota HTTP failures are not retried",
          "[qwen][retry][ratelimit]") {
    DashScopeTokenPlanProtocol protocol;
    const auto quota = make_response(
        429,
        R"({"code":"Throttling.AllocationQuota","message":"Allocated quota exceeded"})");
    const auto transient = make_response(
        429,
        R"({"code":"Throttling.RateQuota","message":"Requests rate limit exceeded"})");

    CHECK_FALSE(protocol.is_retryable(quota.view()));
    CHECK(protocol.is_retryable(transient.view()));
}

TEST_CASE("Token Plan recognizes weekly quota resets without an allocation code",
          "[qwen][retry][ratelimit][sse]") {
    const std::string message = "Your token-plan 1-week quota has been exhausted. "
        "The quota will reset at 09-09 09:25:00 UTC.";
    const std::string json = R"({"error":{"code":"429","message":")" + message + R"("}})";
    for (const auto& body : {message, json}) {
        DashScopeTokenPlanProtocol protocol;
        const auto response = make_response(429, body);
        CHECK_FALSE(protocol.is_retryable(response.view()));
        protocol.on_response(response.view());
        CHECK(protocol.last_rate_limit().unified_overage_status == "rejected");
        CHECK(protocol.last_rate_limit().subscription_ends_at == 0);
        CHECK_THAT(protocol.format_error_message(response.view()),
                   Catch::Matchers::ContainsSubstring("09-09 09:25:00 UTC"));
    }
    for (const auto& event : {"data: " + json, "event: error\ndata: " + json,
         R"(data: {"choices":[{"finish_reason":"error_finish","delta":{"content":")"
             + message + R"("}}]})"}) {
        DashScopeTokenPlanProtocol protocol;
        const auto result = protocol.parse_event(event);
        CHECK(result.stream_error);
        CHECK_FALSE(result.retryable_stream_error);
        CHECK(result.stream_error_message == message);
        CHECK(protocol.last_rate_limit().unified_overage_status == "rejected");
        protocol.on_response(make_response(200).view());
        CHECK(protocol.last_rate_limit().unified_overage_status == "rejected");
        protocol.reset_state();
        protocol.on_response(make_response(200).view());
        CHECK_FALSE(protocol.last_rate_limit().is_rate_limited);
    }
}

TEST_CASE("Token Plan surfaces bare SSE API errors instead of an empty success",
          "[qwen][sse][errors]") {
    DashScopeTokenPlanProtocol protocol;
    const auto result = protocol.parse_event(
        R"(data: {"error":{"code":"InvalidApiKey","message":"Invalid API-key provided."}})");
    CHECK(result.stream_error);
    CHECK_FALSE(result.retryable_stream_error);
    CHECK(result.stream_error_type == "InvalidApiKey");
    CHECK(result.chunks.empty());
}

TEST_CASE("DashScopeProtocol - 500/502/503/504 are retryable", "[qwen][retry]") {
    DashScopeProtocol proto;
    REQUIRE(proto.is_retryable(make_response(500).view()));
    REQUIRE(proto.is_retryable(make_response(502).view()));
    REQUIRE(proto.is_retryable(make_response(503).view()));
    REQUIRE(proto.is_retryable(make_response(504).view()));
}

TEST_CASE("DashScopeProtocol - 400/401/403/404 are not retryable", "[qwen][retry]") {
    DashScopeProtocol proto;
    REQUIRE(!proto.is_retryable(make_response(400).view()));
    REQUIRE(!proto.is_retryable(make_response(401).view()));
    REQUIRE(!proto.is_retryable(make_response(403).view()));
    REQUIRE(!proto.is_retryable(make_response(404).view()));
}

// ─────────────────────────────────────────────────────────────────────────────
// Error message formatting
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("DashScopeProtocol - format_error_message 401 mentions API key", "[qwen][errors]") {
    DashScopeProtocol proto;
    auto msg = proto.format_error_message(make_response(401).view());
    REQUIRE_THAT(msg, Catch::Matchers::ContainsSubstring("401"));
    REQUIRE_THAT(msg, Catch::Matchers::ContainsSubstring("QWEN_API_KEY"));
}

TEST_CASE("DashScopeProtocol - format_error_message 429 mentions quota", "[qwen][errors]") {
    DashScopeProtocol proto;
    auto msg = proto.format_error_message(make_response(429).view());
    REQUIRE_THAT(msg, Catch::Matchers::ContainsSubstring("429"));
    // Must mention rate limit / quota.
    const bool mentions_limit = msg.find("Rate limit") != std::string::npos ||
                                msg.find("rate limit") != std::string::npos ||
                                msg.find("quota")      != std::string::npos;
    REQUIRE(mentions_limit);
}

TEST_CASE("DashScopeProtocol - format_error_message 400 includes API error code from body",
          "[qwen][errors]") {
    DashScopeProtocol proto;
    const std::string body =
        R"({"code":"InvalidParameter","message":"enable_thinking requires qwen3"})";
    auto msg = proto.format_error_message(make_response(400, body).view());
    REQUIRE_THAT(msg, Catch::Matchers::ContainsSubstring("InvalidParameter"));
    REQUIRE_THAT(msg, Catch::Matchers::ContainsSubstring("enable_thinking"));
}

TEST_CASE("DashScopeProtocol - format_error_message 500 mentions retry", "[qwen][errors]") {
    DashScopeProtocol proto;
    auto msg = proto.format_error_message(make_response(500).view());
    REQUIRE_THAT(msg, Catch::Matchers::ContainsSubstring("500"));
    REQUIRE_THAT(msg, Catch::Matchers::ContainsSubstring("retry"));
}

// ─────────────────────────────────────────────────────────────────────────────
// Protocol identity
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("DashScopeProtocol - name returns dashscope", "[qwen][identity]") {
    REQUIRE(DashScopeProtocol{}.name() == "dashscope");
}

TEST_CASE("DashScopeProtocol - clone produces an independent copy", "[qwen][identity]") {
    DashScopeProtocol original{4096};
    auto cloned = original.clone();
    REQUIRE(cloned != nullptr);
    REQUIRE(cloned->name() == "dashscope");
    // The clone is a distinct object.
    REQUIRE(cloned.get() != &original);
}

// ─────────────────────────────────────────────────────────────────────────────
// ApiType string conversion
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("ApiType::DashScope - to_string returns dashscope", "[qwen][config]") {
    REQUIRE(core::config::to_string(core::config::ApiType::DashScope) == "dashscope");
}

TEST_CASE("ApiType - api_type_from_string dashscope round-trips", "[qwen][config]") {
    REQUIRE(core::config::api_type_from_string("dashscope") ==
            core::config::ApiType::DashScope);
}

TEST_CASE("ApiType - api_type_from_string qwen alias resolves to DashScope", "[qwen][config]") {
    REQUIRE(core::config::api_type_from_string("qwen") ==
            core::config::ApiType::DashScope);
}

// ─────────────────────────────────────────────────────────────────────────────
// ProviderFactory integration
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("ProviderFactory - creates provider for qwen builtin name", "[qwen][factory]") {
    core::config::ProviderConfig cfg;
    cfg.model   = "qwen3-coder-plus";
    cfg.api_key = "sk-test";

    auto provider = core::llm::ProviderFactory::create_provider("qwen", cfg);
    REQUIRE(provider != nullptr);
}

TEST_CASE("ProviderFactory - creates DashScope provider when api_type is explicit",
          "[qwen][factory]") {
    core::config::ProviderConfig cfg;
    cfg.api_type = core::config::ApiType::DashScope;
    cfg.base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1";
    cfg.model    = "qwen3-coder-plus";
    cfg.api_key  = "sk-test";

    auto provider = core::llm::ProviderFactory::create_provider("my-qwen", cfg);
    REQUIRE(provider != nullptr);
}

TEST_CASE("ProviderFactory - qwen with thinking_budget creates provider", "[qwen][factory]") {
    core::config::ProviderConfig cfg;
    cfg.model          = "qwen3-coder-plus";
    cfg.api_key        = "sk-test";
    cfg.thinking_budget = 8192;

    auto provider = core::llm::ProviderFactory::create_provider("qwen", cfg);
    REQUIRE(provider != nullptr);
}

TEST_CASE("ProviderFactory - qwen-coding uses Coding Plan host and subscription billing",
          "[qwen][factory][coding-plan]") {
    core::config::ProviderConfig cfg;
    cfg.api_key = "sk-sp-coding";
    cfg.model = "qwen3-coder-plus";

    auto provider = core::llm::ProviderFactory::create_provider("qwen-coding", cfg);
    REQUIRE(provider != nullptr);
    REQUIRE_FALSE(provider->should_estimate_cost());
    const auto metadata = provider->metadata();
    REQUIRE(metadata.has_value());
    REQUIRE(metadata->api_type == core::config::ApiType::DashScope);
    REQUIRE(metadata->base_url == "https://coding.dashscope.aliyuncs.com/v1");
}

TEST_CASE("ProviderFactory - coding.dashscope host upgrades OpenAI api_type to DashScope",
          "[qwen][factory][coding-plan]") {
    core::config::ProviderConfig cfg;
    cfg.api_type = core::config::ApiType::OpenAI;
    cfg.base_url = "https://coding.dashscope.aliyuncs.com/v1";
    cfg.model = "qwen3-coder-plus";
    cfg.api_key = "sk-sp-coding";

    auto provider = core::llm::ProviderFactory::create_provider("company-qwen", cfg);
    REQUIRE(provider != nullptr);
    REQUIRE_FALSE(provider->should_estimate_cost());
    const auto metadata = provider->metadata();
    REQUIRE(metadata.has_value());
    REQUIRE(metadata->api_type == core::config::ApiType::DashScope);
}

TEST_CASE("ProviderFactory - Qwen Token Plan is subscription-backed Chat Completions",
          "[qwen][factory][token-plan]") {
    core::config::ProviderConfig cfg;
    cfg.api_key = "sk-sp-test";

    auto provider = core::llm::ProviderFactory::create_provider("qwen-token-plan", cfg);
    REQUIRE(provider != nullptr);
    REQUIRE_FALSE(provider->should_estimate_cost());
    const auto metadata = provider->metadata();
    REQUIRE(metadata.has_value());
    REQUIRE(metadata->default_model.empty());
    REQUIRE(metadata->base_url ==
        "https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1");
}

TEST_CASE("ProviderFactory - custom Token Plan endpoint keeps subscription billing",
          "[qwen][factory][token-plan]") {
    core::config::ProviderConfig cfg;
    cfg.api_type = core::config::ApiType::DashScope;
    cfg.base_url =
        "https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1";
    cfg.model = "qwen3.7-plus";
    cfg.api_key = "sk-sp-test";
    cfg.wire_api = "chat_completions";

    auto provider = core::llm::ProviderFactory::create_provider("company-qwen", cfg);
    REQUIRE(provider != nullptr);
    REQUIRE_FALSE(provider->should_estimate_cost());
}

TEST_CASE("ProviderFactory - Token Plan classification requires an exact URL host",
          "[qwen][factory][token-plan][security]") {
    core::config::ProviderConfig cfg;
    cfg.api_type = core::config::ApiType::DashScope;
    cfg.base_url =
        "https://example.test/token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1";
    cfg.model = "qwen3.7-plus";
    cfg.api_key = "test-key";
    cfg.wire_api = "responses";

    auto provider = core::llm::ProviderFactory::create_provider("company-qwen", cfg);
    REQUIRE(provider != nullptr);
    REQUIRE(provider->should_estimate_cost());
}

// ─────────────────────────────────────────────────────────────────────────────
// ModelRegistry — Qwen model catalog
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("ModelRegistry - qwen3-coder-plus is registered", "[qwen][registry]") {
    auto& reg = ModelRegistry::instance();
    REQUIRE(reg.has_model("qwen3-coder-plus"));
}

TEST_CASE("ModelRegistry - Token Plan featured models have first-class cards",
          "[qwen][registry][token-plan]") {
    const auto& registry = ModelRegistry::instance();
    for (const auto model : {"qwen3.8-max", "qwen3.7-max",
                             "qwen3.7-plus", "qwen3.6-plus",
                             "qwen3.6-flash"}) {
        CAPTURE(model);
        const auto info = registry.get_info(model);
        REQUIRE(info.has_value());
        REQUIRE(info->context_window == 1'000'000);
        REQUIRE(info->max_output_tokens == 64'000);
        REQUIRE(info->supports(ModelCapability::Reasoning));
        REQUIRE(info->supports(ModelCapability::FunctionCalling));
    }
}

TEST_CASE("ModelRegistry - Token Plan vision and structured-output capabilities match docs",
          "[qwen][registry][token-plan]") {
    const auto& registry = ModelRegistry::instance();
    for (const auto model : {"qwen3.7-max", "qwen3.6-flash"}) {
        CAPTURE(model);
        REQUIRE_FALSE(registry.supports(model, ModelCapability::Vision));
        REQUIRE_FALSE(registry.supports(model, ModelCapability::VideoInput));
    }
    for (const auto model : {"qwen3.8-max", "qwen3.7-plus",
                             "qwen3.6-plus", "qwen4-max"}) {
        CAPTURE(model);
        REQUIRE(registry.supports(model, ModelCapability::Vision));
        REQUIRE(registry.supports(model, ModelCapability::VideoInput));
        REQUIRE(registry.supports(model, ModelCapability::JsonMode));
    }
}

TEST_CASE("ModelRegistry - qwen3-coder-plus has 1M context window", "[qwen][registry]") {
    auto& reg  = ModelRegistry::instance();
    REQUIRE(reg.get_max_context_size("qwen3-coder-plus") == 1'000'000);
}

TEST_CASE("ModelRegistry - qwen3-coder-plus has 64K max output tokens", "[qwen][registry]") {
    auto info = ModelRegistry::instance().get_info("qwen3-coder-plus");
    REQUIRE(info.has_value());
    REQUIRE(info->max_output_tokens == 64'000);
}

TEST_CASE("ModelRegistry - qwen3-coder-plus does not advertise thinking", "[qwen][registry]") {
    REQUIRE_FALSE(ModelRegistry::instance().supports("qwen3-coder-plus", ModelCapability::Reasoning));
}

TEST_CASE("ModelRegistry - qwen3-coder-plus supports FunctionCalling", "[qwen][registry]") {
    REQUIRE(ModelRegistry::instance().supports("qwen3-coder-plus", ModelCapability::FunctionCalling));
}

TEST_CASE("ModelRegistry - qwen3-coder-plus supports PromptCaching", "[qwen][registry]") {
    REQUIRE(ModelRegistry::instance().supports("qwen3-coder-plus", ModelCapability::PromptCaching));
}

TEST_CASE("ModelRegistry - qwen3-coder-flash is a Fast tier model", "[qwen][registry]") {
    auto tier = ModelRegistry::instance().get_tier("qwen3-coder-flash");
    REQUIRE(tier.has_value());
    REQUIRE(*tier == ModelTier::Fast);
}

TEST_CASE("ModelRegistry - qwen3-max is a Powerful tier model", "[qwen][registry]") {
    auto tier = ModelRegistry::instance().get_tier("qwen3-max");
    REQUIRE(tier.has_value());
    REQUIRE(*tier == ModelTier::Powerful);
}

TEST_CASE("ModelRegistry - qwen3-max has 256K context window", "[qwen][registry]") {
    REQUIRE(ModelRegistry::instance().get_max_context_size("qwen3-max") == 256'000);
}

TEST_CASE("ModelRegistry - qwen3.5-plus supports Vision capability", "[qwen][registry]") {
    REQUIRE(ModelRegistry::instance().supports("qwen3.5-plus", ModelCapability::Vision));
}

TEST_CASE("ModelRegistry - qwen3-vl-plus supports Vision capability", "[qwen][registry]") {
    REQUIRE(ModelRegistry::instance().supports("qwen3-vl-plus", ModelCapability::Vision));
}

TEST_CASE("ModelRegistry - qwen4-max advertises the combined output cap",
          "[qwen][registry][qwen4]") {
    const auto info = ModelRegistry::instance().get_info("qwen4-max");
    REQUIRE(info.has_value());
    CHECK(info->context_window == 1'000'000);
    CHECK(info->max_output_tokens == 262'144);
    CHECK(info->max_reasoning_tokens == 131'072);
    CHECK(info->supports(ModelCapability::Vision));
    CHECK(info->supports(ModelCapability::VideoInput));
    CHECK(qwen_endpoint_output_limit("qwen4-max") == 262'144);
    CHECK(qwen_endpoint_output_limit("qwen4-plus") == 0);

    using core::llm::providers::QwenRequestBudget;
    ChatRequest request;
    request.model = "qwen4-max";
    request.messages = {Message{.role = "user", .content = "hi"}};
    QwenRequestBudget::prepare(request, &*info);
    CHECK(request.max_tokens == 262'144);
    request.max_tokens = 4'000;
    QwenRequestBudget::prepare(request, &*info);
    CHECK(request.max_tokens == 4'000);
    request.max_tokens = 300'000;
    QwenRequestBudget::prepare(request, &*info);
    CHECK(request.max_tokens == 262'144);
}

TEST_CASE("ModelRegistry - qwen3-plus alias qwen-plus-latest resolves correctly",
          "[qwen][registry]") {
    auto& reg = ModelRegistry::instance();
    REQUIRE(reg.has_model("qwen-plus-latest"));
    // Both the alias and the canonical id should have the same context window.
    REQUIRE(reg.get_max_context_size("qwen-plus-latest") ==
            reg.get_max_context_size("qwen3-plus"));
}

TEST_CASE("ModelRegistry - all Qwen models belong to provider qwen", "[qwen][registry]") {
    auto models = ModelRegistry::instance().get_by_provider("qwen");
    REQUIRE(!models.empty());
    for (const auto& m : models) {
        REQUIRE(m.provider == "qwen");
    }
}

TEST_CASE("ModelRegistry - legacy context lookup works for unknown Qwen models",
          "[qwen][registry]") {
    // A model not in the catalog falls back to the legacy prefix table.
    int size = ModelRegistry::get_max_context_size_legacy("qwen3-coder-custom-variant");
    REQUIRE(size == 1'000'000);
}
