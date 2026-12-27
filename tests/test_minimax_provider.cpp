#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <catch2/catch_approx.hpp>
#include <simdjson.h>
#include <algorithm>
#include <cstdlib>
#include <chrono>
#include <fstream>
#include <atomic>
#include <future>
#include <thread>
#include <charconv>
#include <cmath>
#include <format>
#include "core/tools/WebBackendAdapters.hpp"
#include "TestSessionContext.hpp"
#include "core/llm/protocols/AnthropicProtocol.hpp"
#include "core/llm/protocols/ClaudeProtocol.hpp"
#include "core/llm/protocols/MiniMaxProtocol.hpp"
#include "core/llm/protocols/MiniMaxPromptCache.hpp"
#include "core/llm/MiniMaxModelTraits.hpp"
#include "core/llm/MiniMaxUsageClient.hpp"
#include "core/llm/ProviderDefinition.hpp"
#include "core/llm/ProviderFactory.hpp"
#include "core/llm/ProviderCatalogGrouping.hpp"
#include "core/llm/ModelCatalogProvider.hpp"
#include "core/auth/AuthenticationManager.hpp"
#include "core/budget/TokenAccounting.hpp"
#include "core/llm/providers/MiniMaxProvider.hpp"
#include "core/llm/providers/MiniMaxRequestBudget.hpp"
#include "core/llm/HttpLLMProvider.hpp"
#include "core/auth/ApiKeyCredentialSource.hpp"
#include "core/commands/SkillTurnResolver.hpp"
#include "core/auth/ApiKeyPromptStrategy.hpp"
#include "core/auth/MiniMaxClientIdentity.hpp"
#include "core/agent/PromptCacheGuard.hpp"
#include "core/logging/Logger.hpp"

using namespace core::llm;
using namespace core::llm::protocols;
using Catch::Matchers::ContainsSubstring;

namespace {
struct MiniMaxEnv {
    std::vector<std::pair<std::string, std::optional<std::string>>> saved;
    MiniMaxEnv() {
        for (const auto name : {"MINIMAX_API_KEY", "MINIMAX_M_PLAN_API_KEY", "MINIMAX_SUBSCRIPTION_KEY"}) {
            const char* value = std::getenv(name);
            saved.push_back({name, value ? std::optional<std::string>{value} : std::nullopt});
            unsetenv(name);
        }
    }
    ~MiniMaxEnv() {
        for (const auto& [name, value] : saved) {
            if (value) setenv(name.c_str(), value->c_str(), 1); else unsetenv(name.c_str());
        }
    }
};
ChatRequest request(std::string model = "MiniMax-M3.1-Flash") {
    ChatRequest req;
    req.model = std::move(model);
    req.messages = {{.role = "system", .content = "Project instructions"}, {.role = "user", .content = "Hello"}};
    return req;
}
void valid_json(std::string_view payload) {
    simdjson::dom::parser parser;
    simdjson::padded_string padded(payload);
    simdjson::dom::element doc;
    REQUIRE(parser.parse(padded).get(doc) == simdjson::SUCCESS);
}
class UsageFixture final : public IMiniMaxUsageSource {
public:
    int reads = 0;
    std::string model;
    std::optional<RateLimitInfo> read(std::string_view, const cpr::Header&, std::string_view requested) override {
        ++reads;
        model = requested;
        RateLimitInfo info;
        info.usage_windows.push_back({"5h", 0.25F, 100});
        return info;
    }
};
}

TEST_CASE("Messages defaults are neutral even when a Claude model is named", "[anthropic-neutral][minimax]") {
    AnthropicProtocol protocol;
    auto req = request("sonnet[1m]");
    req.effort = "max";
    protocol.prepare_request(req);
    CHECK(req.model == "sonnet[1m]");
    const auto payload = protocol.serialize(req);
    valid_json(payload);
    CHECK_THAT(payload, ContainsSubstring("Project instructions"));
    for (const auto field : {"billing", "claude-code", "cache_control", "thinking", "output_config"}) CHECK_THAT(payload, !ContainsSubstring(field));
    core::auth::AuthInfo auth;
    auth.headers["x-api-key"] = "neutral-key";
    auth.properties["oauth"] = "1";
    const auto headers = protocol.build_headers(auth);
    CHECK(headers.at("x-api-key") == "neutral-key");
    CHECK_FALSE(headers.contains("x-anthropic-billing-header"));
    CHECK_FALSE(headers.contains("anthropic-beta"));
    CHECK(protocol.reasoning_capabilities("claude-opus-5").empty());
    CHECK_FALSE(protocol.accepts_legacy_continuation());
    CHECK(protocol.build_url("https://example.test/anthropic/v1/", {}) == "https://example.test/anthropic/v1/messages");
    CHECK(protocol.build_url("https://example.test/anthropic/v1/messages", {}) == "https://example.test/anthropic/v1/messages");
    CHECK(dynamic_cast<ClaudeProtocol*>(protocol.clone().get()) == nullptr);
}

TEST_CASE("Provider factory selects vendor policy independently of Messages wire type", "[minimax][factory]") {
    core::config::ProviderConfig config;
    config.api_key = "fixture-key";
    auto plan = ProviderFactory::create_provider("minimax-m-plan", config);
    auto api = ProviderFactory::create_provider("minimax", config);
    REQUIRE(plan); REQUIRE(api);
    CHECK_FALSE(plan->should_estimate_cost());
    CHECK(api->should_estimate_cost());
    // M Plan starts on M4 (400k working window); the API key on Flash (1M).
    CHECK(plan->max_context_size() == kMiniMaxM4ContextWindow);
    CHECK(api->max_context_size() == kMiniMaxContextWindow);
    CHECK(plan->reasoning_capabilities(kMiniMaxDefaultModel).supports(ReasoningCapability::Required));
    const auto fork = plan->fork_for_parallel_request();
    REQUIRE(fork);
    CHECK_FALSE(fork->should_estimate_cost());
    CHECK(fork->reasoning_capabilities(kMiniMaxDefaultModel).supports(ReasoningCapability::Required));
    const auto* definition = find_builtin_provider_definition("minimax-m-plan-work");
    REQUIRE(definition);
    CHECK(definition->billing_kind == core::auth::BillingKind::Subscription);
    CHECK(definition->env_vars[0] == "MINIMAX_M_PLAN_API_KEY");
    CHECK(definition->env_vars[1] == "MINIMAX_SUBSCRIPTION_KEY");
    CHECK_FALSE(find_builtin_provider_definition("minimaximum"));
}

TEST_CASE("Claude routing recognizes native hosts independently of URL path and case", "[claude][factory]") {
    core::config::ProviderConfig config;
    config.api_key = "fixture";
    config.api_type = core::config::ApiType::Anthropic;
    constexpr auto model = "claude-opus-4-7-20990101";
    for (const auto url : {"https://api.anthropic.com/", "https://api.anthropic.com/v1",
                           "https://API.ANTHROPIC.COM/v1/messages"}) {
        CAPTURE(url);
        config.base_url = url;
        const auto provider = ProviderFactory::create_provider("custom-claude", config);
        REQUIRE(provider);
        CHECK_FALSE(provider->reasoning_capabilities(model).empty());
    }
    config.base_url = "https://api.anthropic.com.example.test/v1";
    const auto generic = ProviderFactory::create_provider("custom-messages", config);
    REQUIRE(generic);
    CHECK(generic->reasoning_capabilities(model).empty());
}

TEST_CASE("MiniMax keeps required thinking and all supported effort levels", "[minimax][reasoning]") {
    MiniMaxProtocol protocol(true);
    for (const auto effort : {"low", "medium", "high", "xhigh", "max", "none", "off", "auto", ""}) {
        CAPTURE(effort);
        auto req = request(); req.effort = effort;
        protocol.prepare_request(req);
        const auto payload = protocol.serialize(req);
        valid_json(payload);
        CHECK_THAT(payload, ContainsSubstring(R"("thinking":{"type":"adaptive"})"));
        for (const auto field : {"billing", "temperature", "budget_tokens", "block_binding", "display", "service_tier"}) CHECK_THAT(payload, !ContainsSubstring(field));
        // No selection leaves the effort to the server, as MiniMax Code does.
        if (std::string(effort).empty() || std::string(effort) == "auto") {
            CHECK_THAT(payload, !ContainsSubstring("output_config"));
            continue;
        }
        const std::string expected = std::string(effort) == "off" || std::string(effort) == "none" ? "low" : effort;
        CHECK_THAT(payload, ContainsSubstring("\"effort\":\"" + expected + "\""));
    }
    auto m3 = request("MiniMax-M3");
    MiniMaxProtocol api;
    api.prepare_request(m3);
    CHECK_THAT(api.serialize(m3), ContainsSubstring(R"("thinking":{"type":"adaptive"})"));
    CHECK_THAT(api.serialize(m3), !ContainsSubstring("output_config"));
    m3.effort = "high";
    CHECK_THAT(api.serialize(m3), ContainsSubstring(R"("type":"adaptive")"));
    CHECK_THAT(api.serialize(m3), !ContainsSubstring("output_config"));
    for (const auto effort : {"auto", "default", "unset", "on"}) {
        m3.effort = effort;
        CHECK_THAT(api.serialize(m3), ContainsSubstring(R"("thinking":{"type":"adaptive"})"));
        CHECK_THAT(api.serialize(m3), !ContainsSubstring("output_config"));
    }
    for (const auto effort : {" OFF ", "none", " disabled "}) {
        m3.effort = effort;
        CHECK_THAT(api.serialize(m3), !ContainsSubstring("thinking"));
    }
    // M Plan serves both curated models; only their thinking policies differ.
    CHECK_NOTHROW(protocol.prepare_request(m3));
}

TEST_CASE("MiniMax M4 always thinks and sends max effort unless another is chosen", "[minimax][m4][reasoning]") {
    // MiniMax Code's delivered catalog: forced_on, effort_options low..max,
    // default_effort max. The docs ask for the default to be sent explicitly.
    for (const bool subscription : {true, false}) {
        CAPTURE(subscription);
        MiniMaxProtocol protocol(subscription);
        for (const auto effort : {"", "auto", "default"}) {
            CAPTURE(effort);
            auto req = request("minimax-m4"); req.effort = effort;
            protocol.prepare_request(req);
            CHECK(req.model == "MiniMax-M4");
            const auto payload = protocol.serialize(req);
            valid_json(payload);
            CHECK_THAT(payload, ContainsSubstring(R"("thinking":{"type":"adaptive"})"));
            CHECK_THAT(payload, ContainsSubstring(R"("output_config":{"effort":"max"})"));
            for (const auto field : {"temperature", "budget_tokens", "disabled"}) CHECK_THAT(payload, !ContainsSubstring(field));
        }
        for (const auto effort : {"low", "medium", "high", "xhigh", "max"}) {
            auto req = request("MiniMax-M4"); req.effort = effort;
            protocol.prepare_request(req);
            CHECK_THAT(protocol.serialize(req), ContainsSubstring("\"effort\":\"" + std::string(effort) + "\""));
        }
        // Disabling returns 400 ("requires adaptive thinking"): never send it.
        for (const auto effort : {"off", "none"}) {
            auto req = request("MiniMax-M4"); req.effort = effort;
            protocol.prepare_request(req);
            const auto payload = protocol.serialize(req);
            CHECK_THAT(payload, ContainsSubstring(R"("thinking":{"type":"adaptive"})"));
            CHECK_THAT(payload, ContainsSubstring(R"("effort":"low")"));
        }
    }
    // A provider-level default still wins over the catalog default (the
    // provider seam stands it into req.effort).
    MiniMaxProtocol configured(true);
    auto req = request("MiniMax-M4");
    req.effort = "high";
    configured.prepare_request(req);
    CHECK_THAT(configured.serialize(req), ContainsSubstring(R"("effort":"high")"));
    // Thinking counts toward max_tokens, so a short budget lowers the default.
    MiniMaxProtocol plan(true);
    auto small = request("MiniMax-M4"); small.max_tokens = 4096;
    plan.prepare_request(small);
    CHECK_THAT(plan.serialize(small), ContainsSubstring(R"("effort":"low")"));
    const auto caps = plan.reasoning_capabilities("MiniMax-M4");
    CHECK(caps.supports(ReasoningCapability::Required));
    CHECK(caps.supports(ReasoningCapability::MaxEffort));
    CHECK(caps.supports(ReasoningCapability::XHighEffort));
    CHECK_FALSE(caps.supports(ReasoningCapability::Disable));
}

TEST_CASE("MiniMax M4 works at 400k and opts into 1M like MiniMax Code", "[minimax][m4][catalog]") {
    const auto info = minimax_model_info("MiniMax-M4");
    REQUIRE(info);
    CHECK(info->context_window == kMiniMaxM4ContextWindow);
    CHECK(info->max_context_window == kMiniMaxContextWindow);
    CHECK(info->max_output_tokens == kMiniMaxOutputLimit);
    CHECK(info->supports(ModelCapability::Vision));
    CHECK(info->reasoning.catalog_default_effort == std::optional<std::string>("max"));
    CHECK(is_minimax_plan_model("MiniMax-M4"));
    CHECK(is_minimax_weekly_only_model("minimax-m4"));
    CHECK_FALSE(is_minimax_weekly_only_model(kMiniMaxDefaultModel));
    CHECK(minimax_working_context_window("MiniMax-M4") == 400000);
    CHECK(minimax_working_context_window("MiniMax-M4", 1000000) == 1000000);
    // MiniMax's 512K guidance for M4 in other tools stays selectable.
    CHECK(minimax_working_context_window("MiniMax-M4", 512000) == 512000);
    CHECK(minimax_working_context_window("MiniMax-M3", 400000) == 400000);
    CHECK(minimax_working_context_window("MiniMax-M4", 300000) == 400000);
    CHECK_NOTHROW(MiniMaxProtocol(true, {}, 400000));
    CHECK_THROWS(MiniMaxProtocol(true, {}, 300000));
    MiniMaxProtocol plan(true);
    const auto result = plan.model_catalog("minimax-m-plan")->parse_models_response(
        R"({"data":[{"id":"MiniMax-M4"},{"id":"MiniMax-M3.1-Flash"}]})");
    REQUIRE(result.ok());
    const auto m4 = std::ranges::find_if(result.models, [](const auto& model) {
        return model.canonical_id == "MiniMax-M4";
    });
    REQUIRE(m4 != result.models.end());
    CHECK(m4->context_window == kMiniMaxM4ContextWindow);
    CHECK(m4->provider == "minimax-m-plan");
    const auto wide = MiniMaxProtocol(true, {}, kMiniMaxContextWindow).model_catalog("minimax-m-plan")
        ->parse_models_response(R"({"data":[{"id":"MiniMax-M4"}]})");
    REQUIRE(wide.models.size() == 1);
    CHECK(wide.models.front().context_window == kMiniMaxContextWindow);
    auto registry = ModelRegistry::instance().lookup("MiniMax-M4");
    REQUIRE(registry);
    CHECK(registry->provider == "minimax");
}

TEST_CASE("MiniMax M4-Highspeed is M4 on pay-as-you-go only", "[minimax][m4][catalog]") {
    const auto info = minimax_model_info("minimax-m4-highspeed");
    REQUIRE(info);
    CHECK(info->canonical_id == "MiniMax-M4-Highspeed");
    CHECK(info->context_window == kMiniMaxM4ContextWindow);
    CHECK(info->reasoning.catalog_default_effort == std::optional<std::string>("max"));
    CHECK(info->supports(ModelCapability::VideoInput));
    CHECK_FALSE(is_minimax_plan_model("MiniMax-M4-Highspeed"));
    const TokenUsage cold{.prompt_tokens = 1'000'000, .completion_tokens = 1'000'000};
    CHECK(core::budget::estimate_usage_cost(cold, "MiniMax-M4-Highspeed") == Catch::Approx(7.80));
    constexpr std::string_view listing = R"({"data":[{"id":"MiniMax-M4"},{"id":"MiniMax-M4-Highspeed"}]})";
    CHECK(MiniMaxProtocol(false).model_catalog("minimax")->parse_models_response(listing).models.size() == 2);
    CHECK(MiniMaxProtocol(true).model_catalog("minimax-m-plan")->parse_models_response(listing).models.size() == 1);
    MiniMaxProtocol api(false);
    auto req = request("MiniMax-M4-Highspeed");
    api.prepare_request(req);
    const auto payload = api.serialize(req);
    CHECK_THAT(payload, ContainsSubstring(R"("model":"MiniMax-M4-Highspeed")"));
    CHECK_THAT(payload, ContainsSubstring(R"("effort":"max")"));
}

TEST_CASE("MiniMax DeepSeek-Flash thinks at the server default and takes no video", "[minimax][deepseek-flash]") {
    // The delivered catalog's second model: forced_on, effort options low..max
    // plus `default`, default_effort default, 400k working window, text and
    // image modalities only.
    for (const bool subscription : {true, false}) {
        CAPTURE(subscription);
        MiniMaxProtocol protocol(subscription);
        for (const auto effort : {"", "auto", "default"}) {
            CAPTURE(effort);
            auto req = request("deepseek-flash"); req.effort = effort;
            protocol.prepare_request(req);
            CHECK(req.model == "DeepSeek-Flash");
            const auto payload = protocol.serialize(req);
            valid_json(payload);
            CHECK_THAT(payload, ContainsSubstring(R"("thinking":{"type":"adaptive"})"));
            CHECK_THAT(payload, !ContainsSubstring("output_config"));
        }
        for (const auto effort : {"low", "medium", "high", "xhigh", "max"}) {
            auto req = request("DeepSeek-Flash"); req.effort = effort;
            protocol.prepare_request(req);
            CHECK_THAT(protocol.serialize(req), ContainsSubstring("\"effort\":\"" + std::string(effort) + "\""));
        }
        // Disabling returns 400 ("requires adaptive thinking"): never send it.
        auto off = request("DeepSeek-Flash"); off.effort = "off";
        protocol.prepare_request(off);
        const auto payload = protocol.serialize(off);
        CHECK_THAT(payload, ContainsSubstring(R"("thinking":{"type":"adaptive"})"));
        CHECK_THAT(payload, ContainsSubstring(R"("effort":"low")"));
    }
    const auto info = minimax_model_info("DeepSeek-Flash");
    REQUIRE(info);
    CHECK(info->context_window == kMiniMaxM4ContextWindow);
    CHECK(info->max_context_window == kMiniMaxContextWindow);
    CHECK(info->max_output_tokens == kMiniMaxOutputLimit);
    CHECK(info->supports(ModelCapability::Vision));
    CHECK_FALSE(info->supports(ModelCapability::VideoInput));
    CHECK_FALSE(info->reasoning.catalog_default_effort.has_value());
    CHECK(is_minimax_plan_model("deepseek-flash"));
    CHECK(is_minimax_weekly_only_model("DeepSeek-Flash"));
    CHECK(minimax_working_context_window("DeepSeek-Flash") == 400000);
    CHECK(minimax_working_context_window("DeepSeek-Flash", 1000000) == 1000000);
    CHECK(minimax_working_context_window("DeepSeek-Flash", 300000) == 400000);
    // A video part becomes a note, never a video block.
    MiniMaxProtocol plan(true);
    auto video = request("DeepSeek-Flash");
    video.messages.back().content_parts = {
        ContentPart::make_video_url("https://example.test/clip.mp4")};
    plan.prepare_request(video);
    const auto payload = plan.serialize(video);
    valid_json(payload);
    CHECK_THAT(payload, !ContainsSubstring(R"("type":"video")"));
    // The plan catalog keeps it in the delivered order and drops retired names.
    const auto result = plan.model_catalog("minimax-m-plan")->parse_models_response(
        R"({"data":[{"id":"MiniMax-M4"},{"id":"DeepSeek-Flash"},{"id":"MiniMax-M3.1-Flash"},{"id":"MiniMax-M2.7"}]})");
    REQUIRE(result.ok());
    REQUIRE(result.models.size() == 3);
    CHECK(result.models[1].canonical_id == "DeepSeek-Flash");
    CHECK(result.models[1].context_window == kMiniMaxM4ContextWindow);
    CHECK(result.models[1].provider == "minimax-m-plan");
    const auto registry = ModelRegistry::instance().lookup("DeepSeek-Flash");
    REQUIRE(registry);
    CHECK(registry->provider == "minimax");
}

TEST_CASE("MiniMax context-window refusals are recognized, other invalid params are not",
          "[minimax][errors][overflow]") {
    MiniMaxProtocol protocol(true);
    const cpr::Header headers;
    const HttpResponse overflow{400,
        R"json({"type":"error","error":{"type":"invalid_request_error","message":"invalid params, context window exceeds limit (2013)"}})json",
        headers};
    CHECK(protocol.is_context_overflow(overflow));
    const HttpResponse unknown_model{400,
        R"json({"type":"error","error":{"type":"invalid_request_error","message":"invalid params, unknown model 'X' (2013)"}})json",
        headers};
    CHECK_FALSE(protocol.is_context_overflow(unknown_model));
}

TEST_CASE("MiniMax pay-as-you-go cost estimates use the list prices and cache reads", "[minimax][accounting]") {
    const TokenUsage cold{.prompt_tokens = 1'000'000, .completion_tokens = 1'000'000};
    const TokenUsage warm{.prompt_tokens = 1'000'000, .completion_tokens = 0, .cached_prompt_tokens = 1'000'000};
    CHECK(core::budget::estimate_usage_cost(cold, "MiniMax-M4") == Catch::Approx(3.90));
    CHECK(core::budget::estimate_usage_cost(warm, "MiniMax-M4") == Catch::Approx(0.05));
    CHECK(core::budget::estimate_usage_cost(cold, "MiniMax-M3.1-Flash") == Catch::Approx(0.75));
    CHECK(core::budget::estimate_usage_cost(warm, "MiniMax-M3.1-Flash") == Catch::Approx(0.015));
    CHECK(core::budget::estimate_usage_cost(cold, "DeepSeek-Flash") == Catch::Approx(1.50));
    CHECK(core::budget::estimate_usage_cost(warm, "DeepSeek-Flash") == Catch::Approx(0.006));
    CHECK(core::budget::context_window_for_model("MiniMax-M4") == kMiniMaxM4ContextWindow);
}

TEST_CASE("MiniMax M4 quota ignores the 5-hour window it does not consume", "[minimax][m4][quota]") {
    // Go, Explore and Build meter M4 on the weekly window only.
    constexpr std::string_view shared = R"({"model_remains":[{"model_name":"general","current_interval_remaining_percent":0,"current_interval_status":2,"current_weekly_remaining_percent":60}]})";
    const auto m4 = parse_minimax_quota(shared, "MiniMax-M4");
    REQUIRE(m4); REQUIRE(m4->usage_windows.size() == 1);
    CHECK(m4->usage_windows.front().label == "7d");
    CHECK_FALSE(m4->is_rate_limited);
    const auto flash = parse_minimax_quota(shared, kMiniMaxDefaultModel);
    REQUIRE(flash); CHECK(flash->usage_windows.size() == 2); CHECK(flash->is_rate_limited);
    CHECK(parse_minimax_quota(shared)->is_rate_limited);
    // The model's own entry is the server's word, ahead of the shared bucket.
    const auto own = parse_minimax_quota(R"({"model_remains":[{"model_name":"general","current_weekly_remaining_percent":10},{"model_name":"MiniMax-M4","current_weekly_remaining_percent":80}]})", "MiniMax-M4");
    REQUIRE(own); REQUIRE(own->usage_windows.size() == 1);
    CHECK(own->usage_windows.front().utilization < 0.21F);
    // A shared bucket with only a 5-hour window says nothing about M4.
    CHECK_FALSE(parse_minimax_quota(R"({"model_remains":[{"model_name":"general","current_interval_remaining_percent":50}]})", "MiniMax-M4"));

    // Reads are cached per account and model; the protocol asks for the model in flight.
    std::vector<std::string> fetched;
    const auto source = make_minimax_usage_source([&](std::string_view, std::string_view model) {
        fetched.emplace_back(model);
        return parse_minimax_quota(shared, model);
    });
    const cpr::Header key{{"x-api-key", "account"}};
    REQUIRE(source->read(kMiniMaxBaseUrl, key, "minimax-m4"));
    REQUIRE(source->read(kMiniMaxBaseUrl, key, "MiniMax-M4"));
    REQUIRE(source->read(kMiniMaxBaseUrl, key, {}));
    CHECK(fetched == std::vector<std::string>{"MiniMax-M4", std::string(kMiniMaxDefaultModel)});
    auto usage = std::make_shared<UsageFixture>();
    MiniMaxProtocol plan(true, usage);
    auto req = request("MiniMax-M4");
    plan.prepare_request(req);
    plan.enrich_rate_limit(kMiniMaxBaseUrl, key, {200, {}, key});
    CHECK(usage->model == "MiniMax-M4");
}

TEST_CASE("MiniMax reads the plan quota for the selected model before any request",
          "[minimax][usage][refresh]") {
    auto usage = std::make_shared<UsageFixture>();
    MiniMaxProtocol plan(true, usage), api(false, usage);
    const cpr::Header headers;
    CHECK(api.refresh_rate_limit(kMiniMaxBaseUrl, headers, "MiniMax-M4")
          == QuotaReading::Unavailable);
    CHECK(usage->reads == 0);
    CHECK(plan.refresh_rate_limit(kMiniMaxBaseUrl, headers, "MiniMax-M4") == QuotaReading::Read);
    CHECK(usage->reads == 1);
    CHECK(usage->model == "MiniMax-M4");
    REQUIRE(plan.last_rate_limit().usage_windows.size() == 1);
}

TEST_CASE("MiniMax quota readings follow each attempt and never hold up a failed request", "[minimax][usage]") {
    struct SlowUsage final : IMiniMaxUsageSource {
        std::atomic<int> reads{0};
        std::atomic<bool> done{false};
        std::chrono::milliseconds delay;
        explicit SlowUsage(std::chrono::milliseconds d) : delay(d) {}
        std::optional<RateLimitInfo> read(std::string_view, const cpr::Header&, std::string_view) override {
            const int n = ++reads;
            std::this_thread::sleep_for(delay);
            done = true;
            RateLimitInfo info; info.requests_remaining = n;
            return info;
        }
    };
    const cpr::Header key{{"x-api-key", "sk-cp-fixture"}};
    auto req = request("MiniMax-M4");

    SECTION("a retry reports the reading taken for it, not the first attempt's") {
        auto usage = std::make_shared<SlowUsage>(std::chrono::milliseconds(0));
        MiniMaxProtocol plan(true, usage);
        cpr::Header headers = key;
        plan.prepare_headers(headers, req, kMiniMaxBaseUrl);
        for (int i = 0; i < 400 && usage->reads == 0; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(5));
        plan.prepare_headers(headers, req, kMiniMaxBaseUrl);
        plan.enrich_rate_limit(kMiniMaxBaseUrl, headers, {200, {}, headers});
        CHECK(usage->reads == 2);
        CHECK(plan.last_rate_limit().requests_remaining == 2);
    }
    SECTION("dropping a request leaves its reading to finish on its own") {
        auto usage = std::make_shared<SlowUsage>(std::chrono::milliseconds(1500));
        const auto started = std::chrono::steady_clock::now();
        {
            MiniMaxProtocol plan(true, usage);
            cpr::Header headers = key;
            plan.prepare_headers(headers, req, kMiniMaxBaseUrl);
        }
        CHECK(std::chrono::steady_clock::now() - started < std::chrono::milliseconds(500));
        // The worker owns the source and still finishes its reading.
        for (int i = 0; i < 1000 && !usage->done; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        CHECK(usage->done.load());
        CHECK(usage->reads == 1);
    }
}

TEST_CASE("MiniMax marks MiniMax Code's prompt-cache breakpoints", "[minimax][cache]") {
    constexpr std::string_view marker = R"("cache_control":{"type":"ephemeral"})";
    const auto markers = [&](std::string_view json) {
        std::size_t count = 0;
        for (auto at = json.find(marker); at != std::string_view::npos; at = json.find(marker, at + 1)) ++count;
        return count;
    };
    const auto marked = [&](simdjson::dom::element block) { return markers(simdjson::to_string(block)) == 1; };
    MiniMaxProtocol protocol;
    auto req = request("MiniMax-M3");
    Tool read, write;
    read.function.name = "read";
    write.function.name = "write_file";
    req.tools = {read, write};
    req.messages.push_back({.role = "assistant", .content = "Which file?"});
    req.messages.push_back({.role = "user", .content_parts = {ContentPart::make_text("a"), ContentPart::make_text("b")}});
    protocol.prepare_request(req);

    auto payload = protocol.serialize(req);
    simdjson::dom::parser parser;
    simdjson::padded_string padded(payload);
    simdjson::dom::object doc;
    REQUIRE(parser.parse(padded).get_object().get(doc) == simdjson::SUCCESS);
    CHECK(markers(payload) == 3);
    CHECK(doc["cache_control"].error() == simdjson::NO_SUCH_FIELD);
    CHECK(marked(doc["system"].at(0)));
    CHECK_FALSE(marked(doc["tools"].at(0)));
    CHECK(marked(doc["tools"].at(1)));
    // As in MiniMax Code, tool arguments stream as they are generated.
    for (const auto tool : doc["tools"].get_array()) {
        bool eager = false;
        CHECK(tool["eager_input_streaming"].get(eager) == simdjson::SUCCESS);
        CHECK(eager);
    }
    CHECK_FALSE(marked(doc["messages"].at(0)));
    CHECK_FALSE(marked(doc["messages"].at(2)["content"].at(0)));
    CHECK(marked(doc["messages"].at(2)["content"].at(1)));

    // Plain-string user content becomes a text block that can carry the marker.
    req.messages.resize(2);
    req.tools.clear();
    payload = protocol.serialize(req);
    padded = simdjson::padded_string(payload);
    REQUIRE(parser.parse(padded).get_object().get(doc) == simdjson::SUCCESS);
    CHECK(markers(payload) == 2);
    CHECK(simdjson::to_string(doc["messages"].at(0)["content"])
          == R"([{"type":"text","text":"Hello","cache_control":{"type":"ephemeral"}}])");

    // An agent step ends in tool results: the last one carries the marker.
    ToolCall call;
    call.id = "toolu_1";
    call.function = {.name = "read", .arguments = "{}"};
    req.messages.push_back({.role = "assistant", .tool_calls = {call, call}});
    req.messages.push_back({.role = "tool", .content = "first", .tool_call_id = "toolu_1"});
    req.messages.push_back({.role = "tool", .content = "second", .tool_call_id = "toolu_1"});
    payload = protocol.serialize(req);
    padded = simdjson::padded_string(payload);
    REQUIRE(parser.parse(padded).get_object().get(doc) == simdjson::SUCCESS);
    CHECK(markers(payload) == 2);
    CHECK_FALSE(marked(doc["messages"].at(2)["content"].at(0)));
    CHECK(marked(doc["messages"].at(2)["content"].at(1)));

    // A request-local notice after them is skipped: the tool results keep
    // the marker, since the next request repeats them and not the notice.
    req.messages.push_back({.role = "user", .content = "Step budget: 2 tool steps left"});
    req.request_local_messages = 1;
    payload = protocol.serialize(req);
    padded = simdjson::padded_string(payload);
    REQUIRE(parser.parse(padded).get_object().get(doc) == simdjson::SUCCESS);
    CHECK(markers(payload) == 2);
    CHECK(marked(doc["messages"].at(2)["content"].at(1)));
    CHECK(simdjson::to_string(doc["messages"].at(3)["content"]) == R"("Step budget: 2 tool steps left")");
    req.messages.pop_back();
    req.request_local_messages = 0;

    // A trailing assistant turn is not user history and stays unmarked.
    req.messages.push_back({.role = "assistant", .content = "Prefill"});
    CHECK(markers(protocol.serialize(req)) == 1);

    // A payload that does not parse is sent as it is, without markers.
    std::string truncated = R"({"system":[{"type":"text","text":"a"}],"messages":[)";
    const std::string original = truncated;
    add_minimax_cache_breakpoints(truncated, 0);
    CHECK(truncated == original);
}

TEST_CASE("MiniMax M4 uses its observed cache lifetime conservatively", "[minimax][cache]") {
    using core::agent::PromptCacheGuard;
    const MiniMaxProtocol protocol;
    const auto m4 = protocol.prompt_cache_profile("MiniMax-M4");
    CHECK(m4.ttl == std::chrono::minutes{9});
    CHECK(m4.basis == PromptCacheBasis::Estimated);
    CHECK_FALSE(PromptCacheGuard::can_keep_warm(m4));
    CHECK(protocol.prompt_cache_profile("MiniMax-M3").ttl == kEstimatedPromptCacheTtl);
    CHECK(protocol.prompt_cache_profile(kMiniMaxDefaultModel).ttl == kEstimatedPromptCacheTtl);
    const auto now = std::chrono::system_clock::now();
    const core::agent::PromptCacheState state{
        .last_exchange_at = now - std::chrono::minutes{6},
        .context_tokens = 155'000,
        .profile = m4,
    };
    CHECK_FALSE(PromptCacheGuard{{}}.should_confirm_send(PromptCacheGuard::assess(state, now)));
}

TEST_CASE("MiniMax rejects mismatched key types and leaves unknown formats usable", "[minimax][auth]") {
    MiniMaxProtocol plan(true), api;
    core::auth::AuthInfo auth;
    auth.headers["x-api-key"] = "sk-api-fixture";
    CHECK_THROWS(plan.build_headers(auth));
    CHECK_NOTHROW(api.build_headers(auth));
    auth.headers["x-api-key"] = "sk-cp-fixture";
    CHECK_THROWS(api.build_headers(auth));
    CHECK_NOTHROW(plan.build_headers(auth));
    auth.headers["x-api-key"] = "future-format-fixture";
    CHECK_NOTHROW(plan.build_headers(auth));
    auto manager = core::auth::AuthenticationManager::create_with_defaults("/tmp");
    const auto logins = manager.available_login_providers();
    for (const auto name : {"minimax", "minimax-api"}) CHECK(std::ranges::find(logins, name) != logins.end());
}

TEST_CASE("MiniMax subscription credentials never fall back to a metered key", "[minimax][auth]") {
    MiniMaxEnv environment;
    setenv("MINIMAX_API_KEY", "metered-fixture", 1);
    core::config::ProviderConfig config;
    auto plan = ProviderFactory::create_provider("minimax-m-plan", config); REQUIRE(plan);
    REQUIRE(plan->metadata());
    CHECK(plan->metadata()->credential_source->availability() == core::auth::CredentialAvailability::Missing);
    setenv("MINIMAX_SUBSCRIPTION_KEY", "alias-fixture", 1);
    plan = ProviderFactory::create_provider("minimax-m-plan", config);
    CHECK(plan->metadata()->credential_source->get_auth().headers.at("x-api-key") == "alias-fixture");
    setenv("MINIMAX_M_PLAN_API_KEY", "canonical-fixture", 1);
    plan = ProviderFactory::create_provider("minimax-m-plan", config);
    CHECK(plan->metadata()->credential_source->get_auth().headers.at("x-api-key") == "canonical-fixture");
    config.api_key = "configured-fixture";
    plan = ProviderFactory::create_provider("minimax-m-plan", config);
    CHECK(plan->metadata()->credential_source->get_auth().headers.at("x-api-key") == "configured-fixture");
    CHECK_FALSE(core::tools::web::make_anthropic_web_search_backend()->supports({.session_context = test_support::make_workspace_session_context(), .provider = plan}));
    config.base_url = "https://api.minimax.io/anthropic/v1/messages/";
    plan = ProviderFactory::create_provider("minimax-m-plan", config);
    CHECK(plan->metadata()->base_url == kMiniMaxBaseUrl);
}

TEST_CASE("MiniMax sparse discovery preserves curated limits and separate plan identity", "[minimax][catalog]") {
    MiniMaxProtocol plan(true), api;
    const auto catalog = plan.model_catalog("minimax-m-plan");
    const auto result = catalog->parse_models_response(R"({"data":[{"id":"MiniMax-M3.1-Flash"},{"id":"MiniMax-M3.1-Flash-Preview"},{"id":"MiniMax-M3"},{"id":"MiniMax-M2.7"}]})");
    REQUIRE(result.ok()); REQUIRE(result.models.size() == 2);
    // Retired M2.x names never reach the picker: the service reroutes them.
    CHECK(std::ranges::none_of(result.models, [](const auto& model) {
        return model.canonical_id.starts_with("MiniMax-M2");
    }));
    const auto flash = std::ranges::find_if(result.models, [](const auto& model) {
        return model.canonical_id == kMiniMaxDefaultModel;
    });
    REQUIRE(flash != result.models.end());
    CHECK(flash->context_window == kMiniMaxContextWindow);
    CHECK(flash->max_context_window == kMiniMaxContextWindow);
    CHECK(flash->max_output_tokens == kMiniMaxOutputLimit);
    CHECK(flash->provider == "minimax-m-plan");
    CHECK(flash->supports(ModelCapability::Vision));
    // JSON-object output passes request validation; schemas are refused by the protocol.
    CHECK(flash->supports(ModelCapability::JsonMode));
    const auto m3 = std::ranges::find_if(result.models, [](const auto& model) {
        return model.canonical_id == "MiniMax-M3";
    });
    REQUIRE(m3 != result.models.end());
    // M3's working default stays under the 512k usage boundary unless the
    // user opts into the 1M window. The model can still serve 1M.
    CHECK(m3->context_window == kMiniMaxConservativeContextWindow);
    CHECK(m3->max_context_window == kMiniMaxContextWindow);
    const auto wide = MiniMaxProtocol(true, {}, kMiniMaxContextWindow).model_catalog("minimax-m-plan");
    const auto widened = wide->parse_models_response(R"({"data":[{"id":"MiniMax-M3"}]})");
    REQUIRE(widened.models.size() == 1);
    CHECK(widened.models[0].context_window == kMiniMaxContextWindow);
    const auto narrow = MiniMaxProtocol(true, {}, kMiniMaxConservativeContextWindow)
                            .model_catalog("minimax-m-plan");
    const auto narrowed = narrow->parse_models_response(R"({"data":[{"id":"MiniMax-M3.1-Flash"}]})");
    REQUIRE(narrowed.models.size() == 1);
    CHECK(narrowed.models[0].context_window == kMiniMaxConservativeContextWindow);
    const std::vector<std::string> providers{"minimax", "minimax-m-plan"};
    const auto group = provider_catalog_group_for("minimax-m-plan", providers);
    REQUIRE(group.sources.size() == 2);
    const auto* source = group.find_source("minimax-m-plan"); REQUIRE(source);
    CHECK(source->includes_registry_model("MiniMax-M3.1-Flash"));
    CHECK(source->includes_registry_model("MiniMax-M3"));
    CHECK(provider_catalog_selection_key("minimax", kMiniMaxDefaultModel)
          != provider_catalog_selection_key("minimax-m-plan", kMiniMaxDefaultModel));
}

TEST_CASE("MiniMax budgets complete context without speculative overflow rejection", "[minimax][budget]") {
    MiniMaxProtocol protocol(true);
    auto req = request();
    req.max_tokens = 999999;
    protocol.prepare_request(req);
    CHECK(req.max_tokens == kMiniMaxOutputLimit);
    req.messages.back().content = std::string(2800000, 'a');
    protocol.prepare_request(req);
    providers::MiniMaxRequestBudget::prepare(req, kMiniMaxContextWindow);
    REQUIRE(req.max_tokens.has_value());
    CHECK(*req.max_tokens < kMiniMaxOutputLimit);
    req.messages.back().content = std::string(3200000, 'a');
    CHECK_NOTHROW(providers::MiniMaxRequestBudget::prepare(req, kMiniMaxContextWindow));
    CHECK(req.max_tokens == 1024);
    req.max_tokens = 256;
    providers::MiniMaxRequestBudget::prepare(req, kMiniMaxContextWindow);
    CHECK(req.max_tokens == 256);
    req = request(); req.response_format.type = ResponseFormat::Type::JsonSchema;
    CHECK_THROWS(protocol.prepare_request(req));
    // Reader and review turns ask for JSON objects and validate them locally.
    req = request(); req.response_format.type = ResponseFormat::Type::JsonObject;
    CHECK_NOTHROW(protocol.prepare_request(req));
    valid_json(protocol.serialize(req));
}

TEST_CASE("MiniMax estimates one logical native assistant reply without opaque signatures", "[minimax][budget]") {
    const std::string signature(300000, 's');
    Message normalized{
        .role = "assistant",
        .content = "Visible answer",
        .tool_calls = {{.id = "call", .type = "function",
                        .function = {.name = "read", .arguments = R"({"path":"a"})"}}},
        .reasoning_content = "Reasoning text",
    };
    Message native = normalized;
    native.continuation_items = {
        {.provider = "anthropic", .kind = "thinking",
         .payload = R"json({"type":"thinking","thinking":"Reasoning text","signature":")json"
             + signature + R"json("})json"},
        {.provider = "anthropic", .kind = "assistant_content",
         .payload = R"json({"content":[{"type":"thinking","thinking":"Reasoning text","signature":")json"
             + signature + R"json("},{"type":"text","text":"Visible answer"},{"type":"tool_use","id":"call","name":"read","input":{"path":"a"}}]})json"},
    };

    CHECK(providers::MiniMaxRequestBudget::estimate_history({&native, 1})
          == providers::MiniMaxRequestBudget::estimate_history({&normalized, 1}));
    Message replay = normalized;
    replay.continuation_items = {native.continuation_items.front()};
    CHECK(providers::MiniMaxRequestBudget::estimate_history({&replay, 1})
          == providers::MiniMaxRequestBudget::estimate_history({&normalized, 1}));
}

TEST_CASE("MiniMax count failure keeps diagnostics and admits the fallback budget", "[minimax][budget]") {
    auto& logger = core::logging::Logger::get_instance();
    logger.set_min_level(core::logging::Level::Info);
    logger.enable_timestamps(false);
    std::vector<std::string> lines;
    std::vector<std::string> owners;
    logger.use_callback_sink(
        [&](core::logging::Level, std::string line, std::string owner) {
            lines.push_back(std::move(line));
            owners.push_back(std::move(owner));
        });

    MiniMaxProtocol protocol(true);
    auto req = request("MiniMax-M4");
    req.messages.back().content = std::string(1300000, 'a');
    protocol.prepare_request(req);
    std::optional<ProtocolRequest> observed;
    {
        const core::logging::LogSessionScope session("minimax-session");
        protocol.prepare_context(req, kMiniMaxBaseUrl, {}, [] { return false; },
            [&](const ProtocolRequest& count_request) {
                observed = count_request;
                return ProtocolResponse{
                    .status_code = 503,
                    .body = R"({"base_resp":{"status_code":1039,"status_msg":"do not log this"}})",
                };
            });
    }

    logger.clear_callback_sink();
    logger.enable_timestamps(true);
    REQUIRE(observed.has_value());
    CHECK(observed->timeout == std::chrono::milliseconds{3000});
    CHECK(req.max_tokens == 1024);
    REQUIRE(lines.size() == 1);
    CHECK_THAT(lines.front(), ContainsSubstring("HTTP 503, error 1039"));
    CHECK_THAT(lines.front(), !ContainsSubstring("do not log this"));
    CHECK(owners.front() == "minimax-session");
}

TEST_CASE("MiniMax estimates CJK per character and other text per three characters", "[minimax][budget]") {
    using providers::MiniMaxRequestBudget;
    CHECK(MiniMaxRequestBudget::estimate_text("") == 0);
    CHECK(MiniMaxRequestBudget::estimate_text("abc") == 1);
    CHECK(MiniMaxRequestBudget::estimate_text("abcd") == 2);
    CHECK(MiniMaxRequestBudget::estimate_text("\xE4\xBD\xA0\xE5\xA5\xBD") == 2);      // 你好
    CHECK(MiniMaxRequestBudget::estimate_text("\xEC\x95\x88") == 1);                   // 안 (Hangul)
    CHECK(MiniMaxRequestBudget::estimate_text("\xF0\xA0\x80\x80") == 1);               // U+20000
    CHECK(MiniMaxRequestBudget::estimate_text("\xC3\xA9\xC3\xA9\xC3\xA9") == 1);       // ééé
    CHECK(MiniMaxRequestBudget::estimate_text("\xE4\xBD") == 1);                       // truncated, no overrun
    // Prose and code no longer count at two bytes per token, which made
    // compaction start at roughly two thirds of its configured threshold.
    const std::vector<Message> history{{.role = "user", .content = std::string(300000, 'a')}};
    CHECK(MiniMaxRequestBudget::estimate_history(history) == 100000 + 8 + 4096);
}

TEST_CASE("MiniMax lowers thinking effort when the output budget is short", "[minimax][reasoning]") {
    CHECK(minimax_effort_ceiling(1024) == "low");
    CHECK(minimax_effort_ceiling(4096) == "low");
    CHECK(minimax_effort_ceiling(8192) == "medium");
    CHECK(minimax_effort_ceiling(32768) == "high");
    CHECK(minimax_effort_ceiling(32769).empty());
    MiniMaxProtocol protocol(true);
    const auto effort_for = [&](std::optional<int> max_tokens, std::string effort) {
        auto req = request(); req.max_tokens = max_tokens;
        // The provider seam stands the configured "max" in when the turn names none.
        req.effort = effort.empty() ? std::string("max") : std::move(effort);
        protocol.prepare_request(req);
        return protocol.serialize(req);
    };
    CHECK_THAT(effort_for(1400, ""), ContainsSubstring(R"("effort":"low")"));
    CHECK_THAT(effort_for(2048, "xhigh"), ContainsSubstring(R"("effort":"low")"));
    CHECK_THAT(effort_for(10000, "max"), ContainsSubstring(R"("effort":"medium")"));
    CHECK_THAT(effort_for(30000, "max"), ContainsSubstring(R"("effort":"high")"));
    CHECK_THAT(effort_for(10000, "low"), ContainsSubstring(R"("effort":"low")"));
    CHECK_THAT(effort_for(std::nullopt, ""), ContainsSubstring(R"("effort":"max")"));
    MiniMaxProtocol unset(true);
    const auto server_default = [&](std::optional<int> max_tokens) {
        auto req = request(); req.max_tokens = max_tokens;
        unset.prepare_request(req);
        return unset.serialize(req);
    };
    CHECK_THAT(server_default(std::nullopt), !ContainsSubstring("output_config"));
    CHECK_THAT(server_default(std::nullopt), ContainsSubstring(R"("thinking":{"type":"adaptive"})"));
    CHECK_THAT(server_default(10000), ContainsSubstring(R"("effort":"medium")"));
    MiniMaxProtocol api;
    auto m3 = request("MiniMax-M3"); m3.effort = "high"; m3.max_tokens = 1400;
    api.prepare_request(m3);
    CHECK_THAT(api.serialize(m3), !ContainsSubstring("thinking"));
    m3.max_tokens = 8192;
    CHECK_THAT(api.serialize(m3), ContainsSubstring(R"("thinking":{"type":"adaptive"})"));
}

TEST_CASE("MiniMax identifies itself as MiniMax Code on its own-key path", "[minimax][identity]") {
    namespace identity = core::auth::minimax_code;
    MiniMaxProtocol plan(true);
    core::auth::AuthInfo auth;
    auth.headers["x-api-key"] = "sk-cp-fixture";
    auto headers = plan.build_headers(auth);
    // minimax-code's product identity replaces the Anthropic SDK default on
    // own keys; MiniMaxAgent belongs to the managed-login backend only.
    CHECK(headers.at("User-Agent") == "MiniMaxCode");
    CHECK(headers.at("Accept") == "application/json");
    CHECK(headers.at("anthropic-version") == "2023-06-01");
    CHECK(headers.at("anthropic-dangerous-direct-browser-access") == "true");
    CHECK(headers.at("X-Stainless-Lang") == "js");
    CHECK(headers.at("X-Stainless-Package-Version") == "0.91.1");
    CHECK(headers.at("X-Stainless-Runtime") == "node");
    CHECK(headers.at("X-Stainless-Retry-Count") == "0");
    CHECK(headers.at("X-Stainless-Timeout") == "1200");
    CHECK(headers.at("X-Stainless-OS") == identity::sdk_platform_os());
    CHECK(headers.at("X-Stainless-Arch") == identity::sdk_platform_arch());
    CHECK(headers.at("X-Mavis-Agent-Id") == "main");
    CHECK(headers.at("X-Mavis-Session-Id") == identity::process_session_id());
    CHECK(headers.at("x-api-key") == "sk-cp-fixture");
    int offset = 1;
    const auto& zone = headers.at("X-Mavis-Timezone-Offset");
    REQUIRE(std::from_chars(zone.data(), zone.data() + zone.size(), offset).ec == std::errc{});
    CHECK(offset % 60 == 0);
    CHECK(std::abs(offset) <= 14 * 3600);
    auto req = request(); req.session_id = "session-1";
    plan.prepare_headers(headers, req, kMiniMaxBaseUrl);
    CHECK(headers.at("X-Mavis-Session-Id") == "session-1");
    for (const auto field : {"anthropic-beta", "x-anthropic-billing-header", "Authorization"}) CHECK_FALSE(headers.contains(field));
}

TEST_CASE("MiniMax retries plan rate limits on a seconds-scale schedule", "[minimax][errors]") {
    const auto policy = MiniMaxProtocol(true).stream_retry_policy();
    CHECK(policy.max_retries == 10);
    CHECK(policy.initial_backoff == std::chrono::seconds(5));
    CHECK(policy.maximum_backoff == std::chrono::seconds(30));
    CHECK(policy.max_elapsed == std::chrono::seconds(300));
    CHECK(policy.retry_only_before_output);
    CHECK(MiniMaxProtocol(true).clone()->stream_retry_policy() == policy);
    const auto timeouts = MiniMaxProtocol(true).stream_timeouts();
    CHECK(timeouts.response_start == std::chrono::seconds(600));
    CHECK(timeouts.inactivity == std::chrono::seconds(3600));
    CHECK(timeouts.max_lifetime == std::chrono::milliseconds::zero());
    CHECK(MiniMaxProtocol(true).stream_over_http1());
    CHECK_FALSE(AnthropicProtocol{}.stream_over_http1());
}

TEST_CASE("MiniMax image input supports native URL sources", "[minimax][vision]") {
    MiniMaxProtocol protocol(true);
    auto req = request();
    req.messages.back().content_parts = {
        ContentPart::make_image_url("https://example.test/diagram.png"),
        ContentPart::make_image_url("https://example.test/screenshot.png")};
    protocol.prepare_request(req);
    const auto payload = protocol.serialize(req); valid_json(payload);
    CHECK_THAT(payload, ContainsSubstring(R"("type":"url","url":"https://example.test/diagram.png")"));
    CHECK_THAT(payload, ContainsSubstring(R"("type":"url","url":"https://example.test/screenshot.png")"));
    CHECK(providers::MiniMaxRequestBudget::estimate_request(req) >= 30000);
}

TEST_CASE("MiniMax context configuration survives forks and supplies compaction estimates", "[minimax][budget]") {
    core::config::ProviderConfig config;
    config.context_window = 1000000;
    config.api_key = "fixture";
    const auto provider = ProviderFactory::create_provider("minimax-m-plan", config);
    REQUIRE(provider);
    CHECK(provider->max_context_size() == 1000000);
    const auto fork = provider->fork_for_parallel_request(); REQUIRE(fork);
    CHECK(fork->max_context_size() == 1000000);
    const auto estimator = dynamic_cast<const ContextTokenEstimator*>(fork.get()); REQUIRE(estimator);
    CHECK(estimator->estimate_context_tokens(request().messages, "MiniMax-M3")
        == providers::MiniMaxRequestBudget::estimate_history(request().messages)
            - providers::MiniMaxRequestBudget::kEnvelopeTokens);
    CHECK(core::budget::context_window_for_model("MiniMax-M3.1-Flash") == kMiniMaxContextWindow);
    CHECK(core::budget::context_window_for_model("MiniMax-M3") == kMiniMaxConservativeContextWindow);
    core::config::ProviderConfig m3_config;
    m3_config.api_key = "fixture";
    m3_config.model = "MiniMax-M3";
    const auto m3 = ProviderFactory::create_provider("minimax-m-plan", m3_config);
    REQUIRE(m3);
    CHECK(m3->max_context_size() == kMiniMaxConservativeContextWindow);
    CHECK(m3->max_context_size_for("MiniMax-M3.1-Flash") == kMiniMaxContextWindow);
    // The explicit 1M above is an opt-in, so this provider serves M3 at 1M too.
    CHECK(provider->max_context_size_for("MiniMax-M3") == kMiniMaxContextWindow);
    m3_config.context_window = kMiniMaxContextWindow;
    const auto m3_wide = ProviderFactory::create_provider("minimax-m-plan", m3_config);
    REQUIRE(m3_wide);
    CHECK(m3_wide->max_context_size() == kMiniMaxContextWindow);
    config.context_window = 999999;
    CHECK_THROWS(ProviderFactory::create_provider("minimax-m-plan", config));
    config.api_type = core::config::ApiType::Anthropic;
    CHECK(core::commands::detail::provider_family_key("minimax-m-plan", config) == "minimax");
    CHECK(core::commands::detail::provider_family_key("claude", config) == "anthropic");
}

TEST_CASE("MiniMax login profiles reject the other commercial key before saving", "[minimax][auth]") {
    const core::auth::ApiKeyLoginProfile profile{
        .provider_name = "minimax-m-plan", .default_model = "MiniMax-M3.1-Flash",
        .rejected_key_prefixes = {"sk-api-"}};
    CHECK_THROWS(core::auth::save_api_key_profile("/tmp/filo-minimax-rejected-profile", profile, "sk-api-fixture"));
}

TEST_CASE("MiniMax preserves ordered reasoning and tools with cache-aware usage", "[minimax][sse]") {
    MiniMaxProtocol protocol(true);
    std::vector<ContinuationItem> continuation;
    const std::vector<std::string> events{
        R"({"type":"message_start","message":{"usage":{"input_tokens":10,"cache_read_input_tokens":100}}})",
        R"({"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}})",
        R"({"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Reason"}})",
        R"({"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"signed"}})",
        R"({"type":"content_block_stop","index":0})",
        R"({"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"call","name":"read","input":{}}})",
        R"({"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"path\":\"a\"}"}})",
        R"({"type":"content_block_stop","index":1})",
        R"({"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":20}})",
        R"({"type":"message_stop"})"};
    ParseResult final;
    for (const auto& event : events) {
        auto result = protocol.parse_event("data: " + event);
        REQUIRE_FALSE(result.stream_error);
        for (const auto& chunk : result.chunks) for (const auto& item : chunk.continuation_items) continuation.push_back(item);
        if (result.done) final = result;
    }
    CHECK(final.done); CHECK(final.prompt_tokens == 110); CHECK(final.cached_prompt_tokens == 100);
    CHECK(final.completion_tokens == 20); CHECK(final.stop_reason == "tool_use");
    auto req = request();
    Message assistant{.role = "assistant"}; assistant.continuation_items = continuation;
    assistant.tool_calls.push_back({.id = "call", .type = "function", .function = {.name = "read", .arguments = R"({"path":"a"})"}});
    req.messages.push_back(assistant);
    req.messages.push_back({.role = "tool", .content = "File content", .tool_call_id = "call"});
    const auto payload = protocol.serialize(req); valid_json(payload);
    CHECK_THAT(payload, ContainsSubstring(R"("thinking":"Reason","signature":"signed")"));
    CHECK_THAT(payload, ContainsSubstring(R"("type":"tool_result","tool_use_id":"call")"));
    CHECK(payload.find("Reason") < payload.find("\"type\":\"tool_use\""));
}

TEST_CASE("MiniMax sends inline video as a video block and omits other formats", "[minimax][vision]") {
    MiniMaxProtocol protocol;
    auto req = request();
    req.messages.back().content_parts = {
        ContentPart::make_video_url("https://example.test/clip.mp4"),
        ContentPart::make_video_url("data:video/mp4;base64,AAAA"),
        ContentPart::make_video_url("data:video/webm;base64,AAAA"),
    };
    protocol.prepare_request(req);
    const auto payload = protocol.serialize(req);
    valid_json(payload);
    CHECK_THAT(payload, ContainsSubstring(R"("type":"video","source":{"type":"url","url":"https://example.test/clip.mp4"})"));
    CHECK_THAT(payload, ContainsSubstring(R"("type":"video","source":{"type":"base64","media_type":"video/mp4","data":"AAAA"})"));
    CHECK_THAT(payload, ContainsSubstring("Video omitted"));
    CHECK_THAT(payload, !ContainsSubstring("video/webm"));
}

TEST_CASE("MiniMax video input passes provider validation only for video models", "[minimax][vision]") {
    // The wire sends video for the M-family models, so the provider's
    // capability gate must admit it; DeepSeek-Flash takes text and images only.
    const auto creds = core::auth::ApiKeyCredentialSource::as_bearer("fixture-key");
    for (const auto model : {"MiniMax-M4", "MiniMax-M3.1-Flash", "MiniMax-M3"}) {
        CAPTURE(model);
        HttpLLMProvider provider(std::string(kMiniMaxBaseUrl), creds, model,
                                 std::make_unique<MiniMaxProtocol>(true));
        auto req = request(model);
        req.messages.back().content_parts = {
            ContentPart::make_video_url("https://example.test/clip.mp4")};
        CHECK(provider.validate_request(req).empty());
    }
    HttpLLMProvider provider(std::string(kMiniMaxBaseUrl), creds, "DeepSeek-Flash",
                             std::make_unique<MiniMaxProtocol>(true));
    auto req = request("DeepSeek-Flash");
    req.messages.back().content_parts = {
        ContentPart::make_video_url("https://example.test/clip.mp4")};
    const auto errors = provider.validate_request(req);
    REQUIRE_FALSE(errors.empty());
    CHECK_THAT(errors.front(), ContainsSubstring("video"));
}

TEST_CASE("MiniMax rejects a finished stream that never reported stop_reason", "[minimax][sse]") {
    MiniMaxProtocol protocol;
    const auto start = protocol.parse_event(
        "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":1}}}\n\n");
    CHECK_FALSE(start.stream_error);
    const auto stop = protocol.parse_event("data: {\"type\":\"message_stop\"}\n\n");
    CHECK(stop.stream_error);
    CHECK(stop.retryable_stream_error);
    CHECK_FALSE(stop.done);
    CHECK_THAT(stop.stream_error_message, ContainsSubstring("stop_reason"));
    protocol.reset_state();
    const auto lone = protocol.parse_event("data: {\"type\":\"message_stop\"}\n\n");
    CHECK_FALSE(lone.stream_error);
    CHECK(lone.done);
}

TEST_CASE("MiniMax business errors distinguish exhaustion from transient rate limits", "[minimax][errors]") {
    MiniMaxProtocol protocol(true);
    const cpr::Header headers;
    for (const auto code : {2056, 2057, 2061, 2067, 2068, 2069, 2013, 2049}) {
        const auto body = "{\"error\":{\"code\":" + std::to_string(code) + ",\"message\":\"fixture\"}}";
        CHECK_FALSE(protocol.is_retryable({429, body, headers}));
        const auto event = protocol.parse_event("event: error\ndata: " + body);
        CHECK(event.stream_error); CHECK_FALSE(event.retryable_stream_error);
    }
    const std::string body = R"JSON({"error":{"type":"rate_limit_error","message":"M Plan rate limit reached (2062)"}})JSON";
    CHECK(protocol.is_retryable({429, body, headers}));
    CHECK(protocol.parse_event("event: error\ndata: " + body).retryable_stream_error);
    CHECK_FALSE(protocol.is_retryable({503, {}, {{"x-should-retry", "false"}}}));
    protocol.on_response({429, {}, {{"Retry-After", "1.5"}}});
    CHECK(protocol.last_rate_limit().retry_after == 2);
    CHECK(protocol.last_rate_limit().is_rate_limited);
    CHECK_FALSE(protocol.is_retryable({429,
        R"({"error":{"code":2056,"message":"Exhausted"},"base_resp":{"status_code":0,"status_msg":"success"}})", headers}));
    CHECK_THAT(protocol.format_error_message({429,
        R"JSON({"error":{"message":"Rate limit reached (2062garbage)"}})JSON", headers}),
        ContainsSubstring("MiniMax error 429"));
    CHECK_FALSE(protocol.is_retryable({429,
        R"({"base_resp":{"status_code":"2056","status_msg":"Exhausted"}})", headers}));
    CHECK_THAT(protocol.format_error_message({401, R"({"type":"error","error":{"type":"authentication_error","message":"invalid key"}})", headers}),
        ContainsSubstring("filo --auth minimax"));
    CHECK_THAT(protocol.format_error_message({400, R"({"base_resp":{"status_code":1026,"status_msg":"input new_sensitive"}})", headers}),
        ContainsSubstring("content filter"));
    CHECK(minimax_error_code(R"({"base_resp":{"status_code":0,"status_msg":"success"}})") == 0);
    CHECK(minimax_error_code(R"({"base_resp":{"status_code":1004,"status_msg":"unauthorized"}})") == 1004);
    CHECK(minimax_error_code("not json") == 0);
}

TEST_CASE("MiniMax plan limits are rate limits however they arrive", "[minimax][errors][rate-limit]") {
    MiniMaxProtocol protocol(true);
    const cpr::Header headers;
    // In the stream: the exchange records the limit the event names.
    for (const auto code : {2056, 2067, 2062}) {
        const auto body = std::format(R"({{"error":{{"code":{},"message":"fixture"}}}})", code);
        INFO(code);
        CHECK(protocol.parse_event("event: error\ndata: " + body).rate_limit.is_rate_limited);
    }
    // A rejected parameter is not a limit.
    CHECK_FALSE(protocol.parse_event(R"(event: error
data: {"error":{"code":2013,"message":"invalid params"}})").rate_limit.is_rate_limited);

    // As an HTTP error body, whatever its status.
    protocol.on_response({400, R"({"base_resp":{"status_code":2056,"status_msg":"Exhausted"}})", headers});
    CHECK(protocol.last_rate_limit().is_rate_limited);
    protocol.on_response({400, R"({"base_resp":{"status_code":2013,"status_msg":"invalid"}})", headers});
    CHECK_FALSE(protocol.last_rate_limit().is_rate_limited);
}

TEST_CASE("MiniMax quota uses explicit remaining percentages and validates unknown data", "[minimax][quota]") {
    const auto info = parse_minimax_quota(R"({"base_resp":{"status_code":0},"model_remains":[{"model_name":"general","current_interval_remaining_percent":75.5,"current_interval_usage_count":999,"end_time":1790000000000,"current_weekly_remaining_percent":0,"weekly_end_time":1790100000000}]})");
    REQUIRE(info); REQUIRE(info->usage_windows.size() == 2);
    CHECK(info->usage_windows[0].utilization > 0.244F);
    CHECK(info->usage_windows[0].utilization < 0.246F);
    CHECK(info->usage_windows[0].resets_at == 1790000000);
    CHECK(info->is_rate_limited);
    CHECK_FALSE(parse_minimax_quota(R"({"model_remains":[]})"));
    CHECK_FALSE(parse_minimax_quota("invalid"));
    CHECK_FALSE(parse_minimax_quota(std::string(256 * 1024 + 1, ' ')));
    CHECK_FALSE(parse_minimax_quota(R"({"base_resp":{"status_code":2062},"current_interval_remaining_percent":50})"));
    CHECK_FALSE(parse_minimax_quota(R"({"current_interval_remaining_percent":-1})"));
    CHECK_FALSE(parse_minimax_quota(R"({"current_interval_remaining_percent":101})"));
    CHECK_FALSE(parse_minimax_quota(R"({"current_interval_remaining_percent":"invalid","current_interval_total_count":100,"current_interval_usage_count":100})"));
    const auto huge_reset = parse_minimax_quota(R"({"current_interval_remaining_percent":50,"end_time":1e100})");
    REQUIRE(huge_reset);
    CHECK(huge_reset->usage_windows.front().resets_at == 0);
    const auto legacy = parse_minimax_quota(R"({"model_remains":[{"model_name":"MiniMax-M*","current_interval_total_count":100,"current_interval_usage_count":75}]})");
    REQUIRE(legacy); CHECK(legacy->usage_windows.front().utilization == 0.25F);
    CHECK_FALSE(parse_minimax_quota(R"({"current_interval_total_count":0,"current_interval_usage_count":0})"));
    CHECK_FALSE(parse_minimax_quota(R"({"current_interval_status":3,"current_interval_remaining_percent":0})"));
    // Status 2 is authoritative exhaustion; a boost is reported, not folded in.
    const auto exhausted = parse_minimax_quota(R"({"model_remains":[{"model_name":"general","current_interval_status":1,"current_interval_remaining_percent":40,"current_weekly_status":2,"current_weekly_remaining_percent":3,"weekly_boost_permille":1500}]})");
    REQUIRE(exhausted); REQUIRE(exhausted->usage_windows.size() == 2);
    CHECK(exhausted->usage_windows[1].label == "7d");
    CHECK(exhausted->usage_windows[1].utilization == 1.0F);
    CHECK(exhausted->is_rate_limited);
    CHECK(exhausted->subscription.notice == "Weekly quota boosted to 150%");
    const auto unboosted = parse_minimax_quota(R"({"current_interval_remaining_percent":50,"weekly_boost_permille":1000})");
    REQUIRE(unboosted); CHECK(unboosted->subscription.notice.empty()); CHECK_FALSE(unboosted->is_rate_limited);
    MiniMaxProtocol protocol;
    const cpr::Header headers;
    CHECK_FALSE(protocol.is_retryable({429, R"({"error":{"code":"2056","message":"usage exhausted"}})", headers}));
}

TEST_CASE("MiniMax quota reads the text-model entry whatever the server names it", "[minimax][quota]") {
    const auto entry = [](std::string_view name, int remaining) {
        return std::format(R"({{"model_name":"{}","current_interval_remaining_percent":{}}})", name, remaining);
    };
    const auto remaining = [](const std::string& body) {
        const auto info = parse_minimax_quota(body);
        REQUIRE(info);
        REQUIRE_FALSE(info->usage_windows.empty());
        return std::lround(100.0F - info->usage_windows.front().utilization * 100.0F);
    };
    const auto remains = [](std::initializer_list<std::string> entries) {
        std::string body = R"({"model_remains":[)";
        for (const auto& item : entries) body += (body.ends_with('[') ? "" : ",") + item;
        return body + "]}";
    };
    // Concrete text-model ids, as the official CLI's fixtures use.
    CHECK(remaining(remains({entry("MiniMax-M3", 61)})) == 61);
    CHECK(remaining(remains({entry("MiniMax-M2", 62)})) == 62);
    // Media buckets never stand in for the text quota, even when listed first.
    CHECK(remaining(remains({entry("video", 1), entry("MiniMax-Music-2", 2), entry("speech-hd", 3),
                             entry("MiniMax-M3", 64)})) == 64);
    CHECK_FALSE(parse_minimax_quota(remains({entry("video", 1), entry("image-01", 2)})));
    // The plan model's own entry wins over shared buckets, which win over other ids.
    CHECK(remaining(remains({entry("MiniMax-M3", 10), entry("MiniMax-M*", 20), entry("general", 30),
                             entry("MiniMax-M3.1-Flash", 40)})) == 40);
    CHECK(remaining(remains({entry("MiniMax-M3", 10), entry("MiniMax-M*", 20), entry("general", 30)})) == 30);
    CHECK(remaining(remains({entry("MiniMax-M3", 10), entry("MiniMax-M*", 20)})) == 20);
    // A bucket with no limited window (not in plan / unlimited) yields to the next.
    CHECK(remaining(remains({R"({"model_name":"general","current_interval_status":3,"current_weekly_status":3})",
                             entry("MiniMax-M3", 70)})) == 70);
}

TEST_CASE("MiniMax quota labels each window from the server's own bounds", "[minimax][quota]") {
    const auto labels = [](std::string_view fields) {
        const auto info = parse_minimax_quota(std::format(
            R"({{"current_interval_remaining_percent":50,"current_weekly_remaining_percent":50{}}})", fields));
        REQUIRE(info);
        REQUIRE(info->usage_windows.size() == 2);
        return std::pair{info->usage_windows[0].label, info->usage_windows[1].label};
    };
    constexpr int64_t hour = 3'600'000, day = 24 * hour, start = 1'790'000'000'000;
    // Without bounds the documented 5-hour and weekly windows are assumed.
    CHECK(labels("") == std::pair<std::string, std::string>{"5h", "7d"});
    CHECK(labels(std::format(R"(,"start_time":{},"end_time":{},"weekly_start_time":{},"weekly_end_time":{})",
                             start, start + 5 * hour, start, start + 7 * day))
          == std::pair<std::string, std::string>{"5h", "7d"});
    // A changed plan is labelled truthfully; millisecond jitter is absorbed.
    CHECK(labels(std::format(R"(,"start_time":{},"end_time":{},"weekly_start_time":{},"weekly_end_time":{})",
                             start, start + 4 * hour - 1, start, start + day + 999))
          == std::pair<std::string, std::string>{"4h", "1d"});
    // Inverted or absurd bounds keep the documented length.
    CHECK(labels(std::format(R"(,"start_time":{},"end_time":{},"weekly_start_time":{},"weekly_end_time":{})",
                             start + hour, start, start, start + 400 * day))
          == std::pair<std::string, std::string>{"5h", "7d"});
}

TEST_CASE("MiniMax plan endpoints accept the official base URL with trailing slashes only", "[minimax][quota]") {
    CHECK(is_official_minimax_base_url(kMiniMaxBaseUrl));
    CHECK(is_official_minimax_base_url("https://api.minimax.io/anthropic/"));
    CHECK(is_official_minimax_base_url("https://api.minimax.io/anthropic//"));
    CHECK_FALSE(is_official_minimax_base_url("https://api.minimax.io/anthropic/v1"));
    CHECK_FALSE(is_official_minimax_base_url("https://api.minimax.io"));
    CHECK_FALSE(is_official_minimax_base_url("http://api.minimax.io/anthropic"));
    CHECK_FALSE(is_official_minimax_base_url("https://api.minimax.io.proxy.example/anthropic"));
    CHECK_FALSE(is_official_minimax_base_url("https://proxy.example/anthropic"));
    CHECK_FALSE(is_official_minimax_base_url(""));
    int reads = 0;
    const auto source = make_minimax_usage_source([&](std::string_view, std::string_view) -> std::optional<RateLimitInfo> {
        ++reads;
        return RateLimitInfo{};
    });
    CHECK(source->read("https://api.minimax.io/anthropic/", {{"x-api-key", "account"}}, {}));
    CHECK(reads == 1);
}

TEST_CASE("MiniMax usage enrichment is subscription-only and shared across clones", "[minimax][quota]") {
    auto usage = std::make_shared<UsageFixture>();
    MiniMaxProtocol plan(true, usage), api(false, usage);
    const cpr::Header headers;
    api.enrich_rate_limit({}, headers, {200, {}, headers});
    CHECK(usage->reads == 0);
    auto clone = plan.clone();
    clone->enrich_rate_limit({}, headers, {200, {}, headers});
    CHECK(usage->reads == 1);
    REQUIRE(clone->last_rate_limit().usage_windows.size() == 1);
    CHECK(plan.last_rate_limit().usage_windows.empty());
    clone->reset_state();
    CHECK(clone->last_rate_limit().usage_windows.empty());
    CHECK_FALSE(make_minimax_usage_source()->read("https://proxy.example/anthropic", {{"x-api-key", "fixture"}}, {}));
}

TEST_CASE("MiniMax quota reads coalesce per account without blocking other accounts", "[minimax][quota][parallel]") {
    std::promise<void> entered, release;
    auto entered_future = entered.get_future();
    auto released = release.get_future().share();
    std::atomic<int> reads_a{0}, reads_b{0};
    const auto source = make_minimax_usage_source([&](std::string_view key, std::string_view) -> std::optional<RateLimitInfo> {
        if (key == "account-a") {
            if (reads_a.fetch_add(1) == 0) entered.set_value();
            released.wait();
        } else {
            ++reads_b;
        }
        RateLimitInfo info;
        info.subscription.tier_label = std::string(key);
        return info;
    });
    const auto read = [&](std::string_view account) {
        return source->read(kMiniMaxBaseUrl, {{"x-api-key", std::string(account)}}, {});
    };
    auto first = std::async(std::launch::async, [&] { return read("account-a"); });
    CHECK(entered_future.wait_for(std::chrono::seconds(2)) == std::future_status::ready);
    auto same_account = std::async(std::launch::async, [&] { return read("account-a"); });
    auto other_account = std::async(std::launch::async, [&] { return read("account-b"); });
    const bool independent = other_account.wait_for(std::chrono::seconds(2)) == std::future_status::ready;
    release.set_value(); // Always unblock workers before assertions can end the test.
    CHECK(independent);
    const auto a = first.get(), a_again = same_account.get(), b = other_account.get();
    REQUIRE(a); REQUIRE(a_again); REQUIRE(b);
    CHECK(a->subscription.tier_label == "account-a");
    CHECK(a_again->subscription.tier_label == "account-a");
    CHECK(b->subscription.tier_label == "account-b");
    CHECK(read("account-a").has_value());
    CHECK(reads_a == 1);
    CHECK(reads_b == 1);
    CHECK_FALSE(source->read("https://proxy.example/anthropic", {{"x-api-key", "account-c"}}, {}));
    CHECK(reads_b == 1);
}

TEST_CASE("MiniMax quota failures stay unknown and are cached", "[minimax][quota]") {
    int reads = 0;
    const auto source = make_minimax_usage_source([&](std::string_view, std::string_view) -> std::optional<RateLimitInfo> {
        ++reads;
        throw std::runtime_error("Quota unavailable");
    });
    for (int attempt = 0; attempt < 2; ++attempt) {
        CHECK_FALSE(source->read(kMiniMaxBaseUrl, {{"x-api-key", "account"}}, {}));
    }
    CHECK(reads == 1);
    CHECK_FALSE(source->read(kMiniMaxBaseUrl, {}, {}));
    CHECK(reads == 1);
}

TEST_CASE("MiniMax plan search serves only the official subscription endpoint", "[minimax][web]") {
    MiniMaxEnv environment;
    using namespace core::tools::web;
    core::config::ProviderConfig config;
    config.api_key = "sk-cp-fixture";
    const auto backend = make_minimax_web_search_backend();
    const auto context = [](std::shared_ptr<LLMProvider> provider) {
        return core::tools::ToolInvocationContext{
            .session_context = test_support::make_workspace_session_context(), .provider = std::move(provider)};
    };
    CHECK(backend->supports(context(ProviderFactory::create_provider("minimax-m-plan", config))));
    CHECK(backend->supports(context(ProviderFactory::create_provider("minimax-m-plan-work", config))));
    config.api_key = "sk-api-fixture";
    CHECK_FALSE(backend->supports(context(ProviderFactory::create_provider("minimax", config))));
    config.api_key = "sk-cp-fixture";
    config.base_url = "https://proxy.example/anthropic";
    CHECK_FALSE(backend->supports(context(ProviderFactory::create_provider("minimax-m-plan", config))));
    CHECK_FALSE(backend->supports(context(nullptr)));
}

TEST_CASE("MiniMax plan search maps organic hits, limits and domain filters", "[minimax][web]") {
    using namespace core::tools::web;
    SearchRequest request{.query = "filo \"agent\"", .limit = 2};
    CHECK(minimax_web_search_request_json(request) == R"({"q":"filo \"agent\""})");
    const std::string body = R"({"organic":[
        {"title":"One","link":"https://docs.example.com/a","snippet":"First","date":"2026-01-02"},
        {"title":"Two","link":"https://blocked.example.org/b","snippet":"Second"},
        {"title":"Three","link":"https://example.com/c","snippet":"Third"},
        {"title":"Four","link":"https://example.com/d","snippet":"Fourth"}],
        "base_resp":{"status_code":0,"status_msg":"success"}})";
    auto response = parse_minimax_web_search_response(body, request);
    REQUIRE(response); REQUIRE(response->results.size() == 2);
    CHECK(response->backend == "minimax-plan-search");
    CHECK(response->results[0].url == "https://docs.example.com/a");
    CHECK(response->results[0].snippet == "2026-01-02 — First");
    CHECK(response->results[1].title == "Two");
    request.limit = 10;
    request.domains.blocked_domains = {"example.org"};
    response = parse_minimax_web_search_response(body, request);
    REQUIRE(response); CHECK(response->results.size() == 3);
    request.domains = {.allowed_domains = {"https://Example.com/"}};
    response = parse_minimax_web_search_response(body, request);
    REQUIRE(response); REQUIRE(response->results.size() == 3);
    CHECK(response->results[0].title == "One");
    const auto failed = parse_minimax_web_search_response(
        R"({"base_resp":{"status_code":1004,"status_msg":"login fail"}})", request);
    REQUIRE_FALSE(failed);
    CHECK_THAT(failed.error(), ContainsSubstring("MiniMax error 1004"));
    CHECK_THAT(failed.error(), ContainsSubstring("login fail"));
    CHECK_FALSE(parse_minimax_web_search_response("{", request));
    const auto empty = parse_minimax_web_search_response(R"({"organic":[]})", request);
    REQUIRE(empty); CHECK(empty->results.empty());
}

TEST_CASE("MiniMax detects tool-call markup leaked as plain text", "[minimax][leak]") {
    using core::llm::providers::minimax_leaked_tool_call_markup;
    const std::string ns = "]<]minimax[>[";

    // The incident shape (session 7cdbc826): every structural tag carries the
    // M3 namespace marker, and the closer of <limit_lines> is malformed.
    const std::string incident = ns + "<invoke name=\"read\">" + ns + "<limit_lines>110"
        + ns + "</limit_line>" + ns + "<offset_line>180" + ns + "</offset_line>"
        + ns + "<path>Lampo/Settings/SettingsProvider.swift" + ns + "</path>"
        + ns + "</invoke>";
    CHECK(minimax_leaked_tool_call_markup(incident));

    // A complete call wrapped in <tool_call> is the same failure.
    const std::string wrapped = ns + "<tool_call>" + ns + "<invoke name='read'>"
        + ns + "<path>README.md</path>" + ns + "</invoke>" + ns + "</tool_call>";
    CHECK(minimax_leaked_tool_call_markup(wrapped));

    // Public leaks often never reach <invoke>. The namespace marker is the
    // fault; requiring a second token drops these.
    CHECK(minimax_leaked_tool_call_markup(
        ns + "<tool_call>" + ns + "<path>main.rs" + ns + "</path>" + ns + "</tool_call>"));
    CHECK(minimax_leaked_tool_call_markup(
        ns + "</content>" + ns + "<path>/tmp/plan.py" + ns + "</path>"));
    // A stray prefix is the same token. It is not ordinary prose.
    CHECK(minimax_leaked_tool_call_markup(ns));

    CHECK_FALSE(minimax_leaked_tool_call_markup(""));
    CHECK_FALSE(minimax_leaked_tool_call_markup("I will read the file next."));
    CHECK_FALSE(minimax_leaked_tool_call_markup("The parser expects <invoke name='read'> tags."));
    // Legacy M2 markup uses a different grammar and is not this failure.
    CHECK_FALSE(minimax_leaked_tool_call_markup(
        "<minimax:tool_call><invoke name='read'></minimax:tool_call>"));
}
