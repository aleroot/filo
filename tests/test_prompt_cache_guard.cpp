#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "PromptCacheTestSupport.hpp"
#include "TestSessionContext.hpp"
#include "core/agent/Agent.hpp"
#include "core/agent/PromptCacheGuard.hpp"
#include "core/agent/PromptCacheTracker.hpp"
#include "core/config/ConfigManager.hpp"
#include "core/llm/LLMProvider.hpp"
#include "core/llm/PromptCacheCalibration.hpp"
#include "core/llm/PromptCacheProfile.hpp"
#include "core/llm/protocols/ClaudeProtocol.hpp"
#include "core/llm/protocols/DashScopeProtocol.hpp"
#include "core/llm/protocols/GeminiProtocol.hpp"
#include "core/llm/protocols/KimiProtocol.hpp"
#include "core/llm/protocols/OllamaProtocol.hpp"
#include "core/llm/protocols/OpenAIProtocol.hpp"
#include "core/llm/protocols/OpenAIResponsesProtocol.hpp"
#include "core/llm/protocols/OpenAIUsage.hpp"
#include "core/session/ExecutionJournal.hpp"
#include "core/tools/ToolManager.hpp"
#include "core/utils/DetachedWorkTracker.hpp"

#include <simdjson.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <format>
#include <future>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace std::chrono_literals;
using Catch::Matchers::ContainsSubstring;
using core::agent::PromptCacheAssessment;
using core::agent::PromptCacheGuard;
using core::agent::PromptCacheGuardSettings;
using core::agent::PromptCacheState;
using core::agent::PromptCacheWarmth;
using core::llm::PromptCacheBasis;
using core::llm::PromptCacheProfile;

namespace {

using Clock = std::chrono::system_clock;

const Clock::time_point kT0 = Clock::time_point{} + std::chrono::hours{24 * 365 * 50};

PromptCacheState heavy_state(PromptCacheProfile profile = PromptCacheProfile::documented(5min, true)) {
    return PromptCacheState{
        .last_exchange_at = kT0,
        .context_tokens = 486'000,
        .profile = profile,
    };
}

std::size_t count_of(const std::string& haystack, std::string_view needle) {
    std::size_t count = 0;
    for (auto pos = haystack.find(needle); pos != std::string::npos;
         pos = haystack.find(needle, pos + needle.size())) {
        ++count;
    }
    return count;
}

} // namespace

// ── Pure policy ─────────────────────────────────────────────────────────────

TEST_CASE("PromptCacheGuard tracks nothing without a remote cache or an exchange",
          "[prompt-cache][guard]") {
    auto state = heavy_state(PromptCacheProfile::none());
    CHECK(PromptCacheGuard::assess(state, kT0 + 1h).warmth == PromptCacheWarmth::Untracked);

    state = heavy_state();
    state.last_exchange_at.reset();
    CHECK(PromptCacheGuard::assess(state, kT0 + 1h).warmth == PromptCacheWarmth::Untracked);
}

TEST_CASE("PromptCacheGuard ages a cache by wall-clock idle time",
          "[prompt-cache][guard]") {
    const auto state = heavy_state();

    const auto warm = PromptCacheGuard::assess(state, kT0 + 4min);
    CHECK(warm.warmth == PromptCacheWarmth::Warm);
    CHECK(warm.idle == 4min);
    CHECK(warm.remaining == 1min);

    const auto at_expiry = PromptCacheGuard::assess(state, kT0 + 5min);
    CHECK(at_expiry.expired());
    CHECK(at_expiry.remaining == 0s);

    // A clock stepped backwards reads as just used, never as expired.
    const auto rewound = PromptCacheGuard::assess(state, kT0 - 10min);
    CHECK(rewound.warmth == PromptCacheWarmth::Warm);
    CHECK(rewound.idle == 0s);
}

TEST_CASE("PromptCacheGuard asks before a send only over an expired heavy cache",
          "[prompt-cache][guard]") {
    const PromptCacheGuard guard{PromptCacheGuardSettings{.min_context_tokens = 100'000}};
    auto state = heavy_state();

    CHECK(guard.should_confirm_send(PromptCacheGuard::assess(state, kT0 + 2h)));
    CHECK_FALSE(guard.should_confirm_send(PromptCacheGuard::assess(state, kT0 + 1min)));

    state.context_tokens = 99'999;
    CHECK_FALSE(guard.should_confirm_send(PromptCacheGuard::assess(state, kT0 + 2h)));

    const PromptCacheGuard disabled{PromptCacheGuardSettings{.min_context_tokens = 0}};
    CHECK_FALSE(disabled.should_confirm_send(PromptCacheGuard::assess(heavy_state(), kT0 + 2h)));
}

TEST_CASE("PromptCacheGuard places the expiry notice inside the cache lifetime",
          "[prompt-cache][guard]") {
    const PromptCacheGuard guard{PromptCacheGuardSettings{
        .min_context_tokens = 100'000, .notice_lead = 60s}};

    const auto deadlines = guard.deadlines(heavy_state());
    REQUIRE(deadlines.has_value());
    CHECK(deadlines->expiry == kT0 + 5min);
    CHECK(deadlines->notice == kT0 + 4min);

    SECTION("a lead that does not fit the lifetime disables the notice") {
        const PromptCacheGuard long_lead{PromptCacheGuardSettings{
            .min_context_tokens = 100'000, .notice_lead = 5min}};
        CHECK_FALSE(long_lead.deadlines(heavy_state()).has_value());
    }
    SECTION("a zero lead disables the notice") {
        const PromptCacheGuard off{PromptCacheGuardSettings{
            .min_context_tokens = 100'000, .notice_lead = 0s}};
        CHECK_FALSE(off.deadlines(heavy_state()).has_value());
    }
    SECTION("a light session gets no notice") {
        auto light = heavy_state();
        light.context_tokens = 10'000;
        CHECK_FALSE(guard.deadlines(light).has_value());
    }
}

TEST_CASE("An unset notice lead scales with the cache lifetime", "[prompt-cache][guard]") {
    const PromptCacheGuard automatic{PromptCacheGuardSettings{}};
    REQUIRE_FALSE(automatic.settings().notice_lead.has_value());

    // A 5-minute cache keeps the minute it always had.
    const auto five_minutes = automatic.deadlines(heavy_state());
    REQUIRE(five_minutes.has_value());
    CHECK(five_minutes->notice == kT0 + 4min);

    // A 1-hour cache is noticed at 54 minutes idle (90% of its lifetime).
    const auto one_hour = automatic.deadlines(heavy_state(PromptCacheProfile::documented(1h, true)));
    REQUIRE(one_hour.has_value());
    CHECK(one_hour->notice == kT0 + 54min);
    CHECK(one_hour->expiry == kT0 + 1h);

    // A configured lead is taken as is, whatever the lifetime.
    const PromptCacheGuard fixed{PromptCacheGuardSettings{.notice_lead = 30s}};
    CHECK(fixed.deadlines(heavy_state(PromptCacheProfile::documented(1h, true)))->notice
          == kT0 + 1h - 30s);
}

TEST_CASE("Only a replay-renewable cache can be kept warm", "[prompt-cache][guard]") {
    CHECK(PromptCacheGuard::can_keep_warm(PromptCacheProfile::documented(5min, true)));
    CHECK_FALSE(PromptCacheGuard::can_keep_warm(PromptCacheProfile::documented(5min, false)));
    CHECK_FALSE(PromptCacheGuard::can_keep_warm(PromptCacheProfile::estimated(5min)));
    CHECK_FALSE(PromptCacheGuard::can_keep_warm(PromptCacheProfile::none()));
}

TEST_CASE("Automatic keep-warm stops where a cold write would have been cheaper",
          "[prompt-cache][guard]") {
    using core::agent::PromptCacheKeepWarm;
    const auto claude = PromptCacheProfile::documented(5min, true).with_costs(10, 125);
    const auto claude_1h = PromptCacheProfile::documented(1h, true).with_costs(10, 200);
    CHECK(PromptCacheGuard::break_even_replays(claude) == 11);
    CHECK(PromptCacheGuard::break_even_replays(claude_1h) == 19);
    // No replay, or no prices to weigh it against: never automatic.
    CHECK(PromptCacheGuard::break_even_replays(PromptCacheProfile::documented(5min, true)) == 0);
    CHECK(PromptCacheGuard::break_even_replays(
              PromptCacheProfile::documented(5min, false).with_costs(10, 125)) == 0);
    CHECK(PromptCacheGuard::break_even_replays(
              PromptCacheProfile::estimated(core::llm::kEstimatedPromptCacheTtl)) == 0);
    CHECK(PromptCacheGuard::keep_warm_budget(PromptCacheProfile::documented(5min, true), 50) == 0);
    // A replay that costs almost as much as the write is capped by break-even
    // whatever the depth.
    CHECK(PromptCacheGuard::keep_warm_budget(
              PromptCacheProfile::documented(5min, true).with_costs(50, 125), 50) == 1);

    const auto assessed = [](const PromptCacheProfile& profile, int turns) {
        return core::agent::PromptCacheAssessment{.conversation_turns = turns, .profile = profile};
    };
    const PromptCacheGuard ask{PromptCacheGuardSettings{}};
    const PromptCacheGuard automatic{PromptCacheGuardSettings{.keep_warm = PromptCacheKeepWarm::Auto}};
    CHECK_FALSE(ask.should_keep_warm(assessed(claude, 20), 0));
    CHECK(automatic.should_keep_warm(assessed(claude, 20), 0));
    CHECK(automatic.should_keep_warm(assessed(claude, 20), 4));
    CHECK_FALSE(automatic.should_keep_warm(assessed(claude, 20), 5));
}

TEST_CASE("Automatic keep-warm sends fewer replays the less likely a return is",
          "[prompt-cache][guard]") {
    // Claude 5.5 prices: break-even would allow 24 five-minute replays and 39
    // hourly ones; how deep the conversation is decides instead.
    const auto five_minutes = PromptCacheProfile::documented(5min, true).with_costs(5, 125);
    const auto one_hour = PromptCacheProfile::documented(1h, true).with_costs(5, 200);
    REQUIRE(PromptCacheGuard::break_even_replays(five_minutes) == 24);
    REQUIRE(PromptCacheGuard::break_even_replays(one_hour) == 39);

    CHECK(PromptCacheGuard::keep_warm_budget(five_minutes, 1) == 2);
    CHECK(PromptCacheGuard::keep_warm_budget(five_minutes, 6) == 2);
    CHECK(PromptCacheGuard::keep_warm_budget(five_minutes, 7) == 3);
    CHECK(PromptCacheGuard::keep_warm_budget(five_minutes, 10) == 3);
    CHECK(PromptCacheGuard::keep_warm_budget(five_minutes, 11) == 5);
    CHECK(PromptCacheGuard::keep_warm_budget(five_minutes, 300) == 5);

    CHECK(PromptCacheGuard::keep_warm_budget(one_hour, 3) == 0);
    CHECK(PromptCacheGuard::keep_warm_budget(one_hour, 4) == 1);
    CHECK(PromptCacheGuard::keep_warm_budget(one_hour, 10) == 1);
    CHECK(PromptCacheGuard::keep_warm_budget(one_hour, 11) == 2);
}

TEST_CASE("Prompt cache guard settings come from the configuration", "[prompt-cache][config]") {
    core::config::AppConfig config;
    const auto defaults = core::agent::prompt_cache_guard_settings(config);
    CHECK(defaults.min_context_tokens == PromptCacheGuardSettings{}.min_context_tokens);
    CHECK(defaults.notice_lead == PromptCacheGuardSettings{}.notice_lead);
    CHECK_FALSE(defaults.notice_lead.has_value());
    CHECK(defaults.keep_warm == core::agent::PromptCacheKeepWarm::Ask);

    config.prompt_cache_guard_tokens = 0;
    config.prompt_cache_notice_seconds = 120;
    const auto tuned = core::agent::prompt_cache_guard_settings(config);
    CHECK_FALSE(tuned.enabled());
    CHECK(tuned.notice_lead == 120s);

    config.prompt_cache_keep_warm = "auto";
    CHECK(core::agent::prompt_cache_guard_settings(config).keep_warm
          == core::agent::PromptCacheKeepWarm::Auto);
    config.prompt_cache_keep_warm = "sometimes";
    CHECK(core::agent::prompt_cache_guard_settings(config).keep_warm
          == core::agent::PromptCacheKeepWarm::Ask);
}

// ── Calibration ─────────────────────────────────────────────────────────────

TEST_CASE("Calibration extends an estimated lifetime after a hit beyond it",
          "[prompt-cache][calibration]") {
    core::llm::PromptCacheCalibration calibration;
    const auto key = core::llm::PromptCacheCalibration::key("openai", "gpt-5");
    const auto estimated = PromptCacheProfile::estimated(5min);

    calibration.observe(key, 40min, {.prompt_tokens = 200'000, .cached_prompt_tokens = 199'000});
    const auto refined = calibration.refine(key, estimated);
    CHECK(refined.ttl == 40min);
    CHECK(refined.basis == PromptCacheBasis::Observed);

    SECTION("a documented lifetime is the provider's contract and never moves") {
        const auto documented = PromptCacheProfile::documented(5min, true);
        CHECK(calibration.refine(key, documented) == documented);
    }
    SECTION("other providers and models learn nothing from it") {
        const auto other = core::llm::PromptCacheCalibration::key("openai", "gpt-4.1");
        CHECK(calibration.refine(other, estimated) == estimated);
    }
}

TEST_CASE("Calibration ignores misses and tiny prompts", "[prompt-cache][calibration]") {
    core::llm::PromptCacheCalibration calibration;
    const auto key = core::llm::PromptCacheCalibration::key("grok", "grok-4");
    const auto estimated = PromptCacheProfile::estimated(5min);

    // A miss says nothing about the lifetime: providers evict best-effort.
    calibration.observe(key, 2min, {.prompt_tokens = 200'000, .cached_prompt_tokens = 0});
    // Only the system prompt survived: not a hit of the conversation.
    calibration.observe(key, 30min, {.prompt_tokens = 200'000, .cached_prompt_tokens = 4'000});
    // Too small to be cached at all.
    calibration.observe(key, 30min, {.prompt_tokens = 500, .cached_prompt_tokens = 500});

    CHECK(calibration.refine(key, estimated) == estimated);
}

// ── Protocols ───────────────────────────────────────────────────────────────

TEST_CASE("prompt_cache_ttl accepts the documented spellings", "[prompt-cache][config]") {
    using core::llm::PromptCacheTtl;
    CHECK(core::llm::parse_prompt_cache_ttl("") == PromptCacheTtl::Standard);
    CHECK(core::llm::parse_prompt_cache_ttl("5m") == PromptCacheTtl::Standard);
    CHECK(core::llm::parse_prompt_cache_ttl("1H") == PromptCacheTtl::Extended);
    CHECK(core::llm::parse_prompt_cache_ttl("extended") == PromptCacheTtl::Extended);
    CHECK_FALSE(core::llm::parse_prompt_cache_ttl("24h").has_value());
}

TEST_CASE("Each protocol reports the cache it asks for", "[prompt-cache][protocol]") {
    using namespace core::llm::protocols;
    using core::llm::PromptCacheTtl;
    using core::llm::PromptCacheTtlPolicy;

    const auto claude = ClaudeProtocol{}.prompt_cache_profile("claude-sonnet-4-6");
    CHECK(claude == PromptCacheProfile::documented(5min, true).with_costs(10, 125));

    const auto extended = PromptCacheTtlPolicy::uniform(PromptCacheTtl::Extended);
    const auto claude_1h = ClaudeProtocol{{}, kAnthropicDefaultMaxTokens, extended}
        .prompt_cache_profile("claude-sonnet-4-6");
    CHECK(claude_1h == PromptCacheProfile::documented(1h, true).with_costs(10, 200));
    // The lifetime survives the per-request clone.
    const auto cloned = ClaudeProtocol{{}, kAnthropicDefaultMaxTokens, extended}.clone();
    CHECK(cloned->prompt_cache_profile("claude-sonnet-4-6") == claude_1h);
    // The profile is the conversation's, whatever short-lived requests use.
    const auto subscription = PromptCacheTtlPolicy{
        .conversation = PromptCacheTtl::Extended, .auxiliary = PromptCacheTtl::Standard};
    CHECK(ClaudeProtocol{{}, kAnthropicDefaultMaxTokens, subscription}
              .prompt_cache_profile("claude-sonnet-4-6") == claude_1h);

    // Prices come from the model card: the 5.5 generation reads its cache at
    // 0.05x input. A model Filo has no card for keeps Anthropic's 0.1x/1.25x.
    CHECK(ClaudeProtocol{}.prompt_cache_profile("claude-opus-5-5")
          == PromptCacheProfile::documented(5min, true).with_costs(5, 125));
    CHECK(ClaudeProtocol{{}, kAnthropicDefaultMaxTokens, extended}.prompt_cache_profile("claude-opus-5-5")
          == PromptCacheProfile::documented(1h, true).with_costs(5, 200));
    CHECK(ClaudeProtocol{}.prompt_cache_profile("claude-unknown-9")
          == PromptCacheProfile::documented(5min, true).with_costs(10, 125));

    // OpenAI documents no fixed lifetime, and a Responses replay would chain
    // the conversation onto itself through previous_response_id: estimated,
    // and never kept warm by replay.
    const auto openai = PromptCacheProfile::estimated(core::llm::kEstimatedPromptCacheTtl);
    CHECK(OpenAIProtocol{}.prompt_cache_profile("gpt-5") == openai);
    CHECK(OpenAIResponsesProtocol{}.prompt_cache_profile("gpt-5") == openai);
    // The ChatGPT backend takes Responses Lite tool changes as items; its
    // catalog says which models are Lite.
    auto codex = openai;
    codex.continuation_reads = true;
    codex.tool_changes_in_conversation = true;
    CHECK(CodexResponsesProtocol{}.prompt_cache_profile("gpt-5-codex") == codex);
    CHECK_FALSE(PromptCacheGuard::can_keep_warm(openai));
    CHECK(PromptCacheGuard::can_keep_warm(claude));

    // Alibaba documents its explicit cache for Qwen's own models: five
    // minutes, restarted by a hit, so a waiting turn can keep it warm.
    const auto qwen = PromptCacheProfile::documented(5min, true).with_costs(10, 125);
    CHECK(DashScopeProtocol{}.prompt_cache_profile("qwen4-max") == qwen);
    CHECK(DashScopeTokenPlanProtocol{}.prompt_cache_profile("qwen3.8-flash") == qwen);
    CHECK(PromptCacheGuard::in_turn_renewal_budget(qwen) == 11);
    CHECK(DashScopeTokenPlanProtocol{}.prompt_cache_profile("glm-5.2") == openai);
    CHECK_FALSE(OllamaProtocol{}.prompt_cache_profile("llama3").remote());
}

TEST_CASE("The one-hour Claude cache marks every breakpoint with the same lifetime",
          "[prompt-cache][protocol][claude]") {
    using namespace core::llm::protocols;
    core::llm::ChatRequest request;
    request.model = "claude-sonnet-4-6";
    request.messages = {
        {.role = "system", .content = "You are helpful."},
        {.role = "user", .content = "first"},
        {.role = "assistant", .content = "reply"},
        {.role = "user", .content = "second"},
    };
    request.tools.push_back(core::llm::Tool{.function = {.name = "read", .description = "Read"}});

    const auto standard = ClaudeSerializer::serialize(request);
    CHECK(count_of(standard, R"("ttl":"1h")") == 0);
    REQUIRE(count_of(standard, R"("cache_control":{"type":"ephemeral"})") > 0);

    const auto extended = ClaudeSerializer::serialize(
        request, kAnthropicDefaultMaxTokens, {}, core::llm::PromptCacheTtl::Extended);
    CHECK(count_of(extended, R"("cache_control":{"type":"ephemeral"})") == 0);
    CHECK(count_of(extended, R"("cache_control":{"type":"ephemeral","ttl":"1h"})")
          == count_of(standard, R"("cache_control":{"type":"ephemeral"})"));
}

TEST_CASE("A subscription conversation asks for the hour; its short-lived requests do not",
          "[prompt-cache][protocol][claude]") {
    using namespace core::llm::protocols;
    using core::llm::PromptCacheScope;
    using core::llm::PromptCacheTtl;
    const ClaudeProtocol protocol{
        {}, kAnthropicDefaultMaxTokens,
        core::llm::PromptCacheTtlPolicy{.conversation = PromptCacheTtl::Extended,
                                        .auxiliary = PromptCacheTtl::Standard}};
    core::llm::ChatRequest request;
    request.model = "claude-sonnet-4-6";
    request.messages = {
        {.role = "system", .content = "You are helpful."},
        {.role = "user", .content = "first"},
        {.role = "assistant", .content = "reply"},
        {.role = "user", .content = "second"},
    };
    request.tools.push_back(core::llm::Tool{.function = {.name = "read", .description = "Read"}});

    // Unmarked requests (subagents, compaction, titles) are Auxiliary.
    CHECK(request.prompt_cache_scope == PromptCacheScope::Auxiliary);
    const auto auxiliary = protocol.serialize(request);
    CHECK(count_of(auxiliary, R"("ttl":"1h")") == 0);
    CHECK(count_of(auxiliary, R"("cache_control":{"type":"ephemeral"})") > 0);

    request.prompt_cache_scope = PromptCacheScope::Conversation;
    const auto conversation = protocol.serialize(request);
    CHECK(count_of(conversation, R"("cache_control":{"type":"ephemeral"})") == 0);
    CHECK(count_of(conversation, R"("cache_control":{"type":"ephemeral","ttl":"1h"})") > 0);
}

TEST_CASE("Cache hits are read from every usage dialect", "[prompt-cache][usage]") {
    using namespace core::llm::protocols;

    SECTION("Gemini cachedContentTokenCount") {
        const auto usage = extract_gemini_usage_metadata(
            R"({"usageMetadata":{"promptTokenCount":9000,"candidatesTokenCount":10,"cachedContentTokenCount":8000}})");
        CHECK(usage.prompt_tokens == 9000);
        CHECK(usage.cached_prompt_tokens == 8000);
    }

    const auto parse = [](std::string_view json) {
        simdjson::dom::parser parser;
        simdjson::padded_string padded(json);
        simdjson::dom::object usage;
        REQUIRE(parser.parse(padded).get_object().get(usage) == simdjson::SUCCESS);
        ParseResult result;
        REQUIRE(parse_openai_usage(usage, result));
        return result;
    };
    SECTION("DeepSeek prompt_cache_hit_tokens") {
        const auto result = parse(
            R"({"prompt_tokens":5000,"completion_tokens":5,"prompt_cache_hit_tokens":4800,"prompt_cache_miss_tokens":200})");
        CHECK(result.cached_prompt_tokens == 4800);
    }
    SECTION("Moonshot top-level cached_tokens") {
        const auto result = parse(R"({"prompt_tokens":5000,"completion_tokens":5,"cached_tokens":4096})");
        CHECK(result.cached_prompt_tokens == 4096);
    }
    SECTION("Moonshot cache_write_tokens") {
        const auto result = parse(
            R"({"prompt_tokens":5000,"completion_tokens":5,"prompt_tokens_details":{"cached_tokens":4000,"cache_write_tokens":900}})");
        CHECK(result.cached_prompt_tokens == 4000);
        CHECK(result.cache_creation_prompt_tokens == 900);
    }
    SECTION("OpenAI details win over vendor fallbacks") {
        const auto result = parse(
            R"({"prompt_tokens":5000,"completion_tokens":5,"prompt_tokens_details":{"cached_tokens":3072},"cached_tokens":1})");
        CHECK(result.cached_prompt_tokens == 3072);
    }
}

// ── Tracker ─────────────────────────────────────────────────────────────────

TEST_CASE("PromptCacheTracker follows the cache the conversation last used",
          "[prompt-cache][tracker]") {
    using core::agent::PromptCacheTracker;
    core::llm::PromptCacheCalibration calibration;
    PromptCacheTracker tracker{calibration};
    auto claude = std::make_shared<test_support::CachingProvider>(PromptCacheProfile::documented(5min, true));
    auto request = std::make_shared<const core::llm::ChatRequest>();
    const auto exchange = [&](std::shared_ptr<core::llm::LLMProvider> provider,
                              Clock::time_point at,
                              std::shared_ptr<const core::llm::ChatRequest> sent) {
        return PromptCacheTracker::Exchange{
            .provider = std::move(provider),
            .provider_name = "caching",
            .model = "cache-model",
            .started_at = at,
            .request = std::move(sent),
            .usage = {.prompt_tokens = 120'000, .cached_prompt_tokens = 119'000},
        };
    };

    CHECK_FALSE(tracker.state(claude, "cache-model", 0).last_exchange_at.has_value());
    tracker.record(exchange(claude, kT0, request));

    const auto state = tracker.state(claude, "cache-model", 1'000);
    CHECK(state.last_exchange_at == kT0);
    CHECK(state.context_tokens == 120'000);  // the larger of reported and estimated
    CHECK(tracker.state(claude, "cache-model", 150'000).context_tokens == 150'000);
    CHECK_FALSE(tracker.state(claude, "other-model", 0).last_exchange_at.has_value());

    SECTION("a replay renews only the request it replayed") {
        const auto replay = tracker.replay();
        REQUIRE(replay.has_value());
        CHECK(replay->request == request);
        CHECK(replay->provider == claude);

        tracker.renewed(std::make_shared<const core::llm::ChatRequest>(), kT0 + 2min);
        CHECK(tracker.state(claude, "cache-model", 0).last_exchange_at == kT0);
        tracker.renewed(request, kT0 + 3min);
        CHECK(tracker.state(claude, "cache-model", 0).last_exchange_at == kT0 + 3min);
    }

    SECTION("a provider that a replay does not renew keeps no request to replay") {
        auto openai = std::make_shared<test_support::CachingProvider>(
            PromptCacheProfile::estimated(core::llm::kEstimatedPromptCacheTtl));
        tracker.record(exchange(openai, kT0 + 1min, request));
        CHECK_FALSE(tracker.replay().has_value());
        CHECK(tracker.state(openai, "cache-model", 0).last_exchange_at == kT0 + 1min);
    }

    SECTION("a provider whose cache a continuation reads keeps the request") {
        auto profile = PromptCacheProfile::estimated(core::llm::kEstimatedPromptCacheTtl);
        profile.continuation_reads = true;
        CHECK_FALSE(PromptCacheGuard::can_keep_warm(profile));
        auto gemini = std::make_shared<test_support::CachingProvider>(profile);
        tracker.record(exchange(gemini, kT0 + 1min, request));
        REQUIRE(tracker.replay().has_value());
        CHECK(tracker.replay()->request == request);
    }

    SECTION("a provider without a billed cache clears the tracking") {
        auto local = std::make_shared<test_support::CachingProvider>(PromptCacheProfile::none());
        tracker.record(exchange(local, kT0 + 1min, request));
        CHECK_FALSE(tracker.state(claude, "cache-model", 0).last_exchange_at.has_value());
        CHECK_FALSE(tracker.replay().has_value());
    }

    SECTION("reset forgets everything") {
        tracker.reset();
        CHECK_FALSE(tracker.state(claude, "cache-model", 0).last_exchange_at.has_value());
        CHECK_FALSE(tracker.replay().has_value());
    }
}

TEST_CASE("PromptCacheTracker restores a resumed session without a request to replay",
          "[prompt-cache][tracker]") {
    using core::agent::PromptCacheTracker;
    core::llm::PromptCacheCalibration calibration;
    PromptCacheTracker tracker{calibration};
    auto claude = std::make_shared<test_support::CachingProvider>(PromptCacheProfile::documented(5min, true));

    tracker.restore(kT0, claude, "caching", "cache-model");
    CHECK(tracker.state(claude, "cache-model", 200'000).last_exchange_at == kT0);
    // The earlier process's request is gone; only a new turn can be replayed.
    CHECK_FALSE(tracker.replay().has_value());

    auto local = std::make_shared<test_support::CachingProvider>(PromptCacheProfile::none());
    tracker.restore(kT0, local, "local", "cache-model");
    CHECK_FALSE(tracker.state(local, "cache-model", 200'000).last_exchange_at.has_value());
}

TEST_CASE("Kimi renewals protect an existing five-minute prefix after requesting one hour",
          "[prompt-cache][tracker][kimi]") {
    const auto profile = core::llm::protocols::KimiProtocol{
        core::llm::PromptCacheTtl::Extended}.prompt_cache_profile("kimi-k3");
    auto provider = std::make_shared<test_support::CachingProvider>(profile);
    core::llm::PromptCacheCalibration calibration;
    core::agent::PromptCacheTracker tracker{calibration};
    tracker.restore(kT0, provider, "kimi", "kimi-k3");
    const auto state = tracker.state(provider, "kimi-k3", 200'000);
    const PromptCacheGuard guard{PromptCacheGuardSettings{
        .keep_warm = core::agent::PromptCacheKeepWarm::Auto}};

    const auto deadlines = guard.deadlines(state);
    REQUIRE(deadlines.has_value());
    CHECK(deadlines->notice == kT0 + 4min);
    CHECK(deadlines->expiry == kT0 + 5min);
    CHECK(guard.should_confirm_send(PromptCacheGuard::assess(state, kT0 + 6min)));
    // A prefix locked to the cheaper write tier cannot justify the 1h tier's
    // larger automatic replay budget.
    CHECK(PromptCacheGuard::break_even_replays(profile) == 9);
    const core::agent::PromptCacheAssessment deep{.conversation_turns = 300, .profile = profile};
    CHECK(guard.should_keep_warm(deep, 4));
    CHECK_FALSE(guard.should_keep_warm(deep, 5));
}

// ── Agent bookkeeping ───────────────────────────────────────────────────────

TEST_CASE("Agent records when the conversation last used the provider cache",
          "[prompt-cache][agent]") {
    auto provider = std::make_shared<test_support::CachingProvider>(PromptCacheProfile::documented(5min, true));
    auto agent = test_support::make_prompt_cache_agent(provider);
    CHECK_FALSE(agent->prompt_cache_state().last_exchange_at.has_value());

    const auto before = Clock::now();
    test_support::send_prompt_and_wait(agent, "hello");
    const auto state = agent->prompt_cache_state();
    REQUIRE(state.last_exchange_at.has_value());
    CHECK(*state.last_exchange_at >= before);
    CHECK(*state.last_exchange_at <= Clock::now());
    CHECK(state.profile == PromptCacheProfile::documented(5min, true));
    CHECK(state.context_tokens >= 2'000);
    CHECK(state.conversation_turns == 1);
    // A changed plan reaches the next turn as a synthetic user message.
    REQUIRE(agent->add_todo("Check the cache").has_value());
    test_support::send_prompt_and_wait(agent, "and again");
    REQUIRE(std::ranges::any_of(agent->get_history(), [](const core::llm::Message& message) {
        return message.role == "user" && message.synthetic;
    }));
    // Only the user's own prompts count, not the context Filo adds.
    CHECK(agent->prompt_cache_state().conversation_turns == 2);

    SECTION("a provider switch leaves the old cache's age behind") {
        agent->set_provider(std::make_shared<test_support::CachingProvider>(PromptCacheProfile::documented(5min, true)));
        CHECK_FALSE(agent->prompt_cache_state().last_exchange_at.has_value());
    }
    SECTION("clearing the conversation forgets its cache") {
        agent->clear_history();
        CHECK_FALSE(agent->prompt_cache_state().last_exchange_at.has_value());
    }
}

TEST_CASE("Agent does not track a provider without a billed cache", "[prompt-cache][agent]") {
    auto agent = test_support::make_prompt_cache_agent(std::make_shared<test_support::CachingProvider>(PromptCacheProfile::none()));
    test_support::send_prompt_and_wait(agent, "hello");
    CHECK_FALSE(agent->prompt_cache_state().last_exchange_at.has_value());
}

TEST_CASE("A resumed session seeds its cache age only for the same provider and model",
          "[prompt-cache][agent]") {
    auto agent = test_support::make_prompt_cache_agent(std::make_shared<test_support::CachingProvider>(PromptCacheProfile::documented(5min, true)));
    const auto two_hours_ago = Clock::now() - 2h;

    agent->restore_prompt_cache_activity(two_hours_ago, "other", "cache-model");
    CHECK_FALSE(agent->prompt_cache_state().last_exchange_at.has_value());
    agent->restore_prompt_cache_activity(two_hours_ago, "caching", "other-model");
    CHECK_FALSE(agent->prompt_cache_state().last_exchange_at.has_value());

    agent->restore_prompt_cache_activity(two_hours_ago, "caching", "cache-model");
    const auto state = agent->prompt_cache_state();
    REQUIRE(state.last_exchange_at.has_value());
    CHECK(PromptCacheGuard::assess(state, Clock::now()).expired());
}

TEST_CASE("Compact-then continues either way and leaves no cache to track",
          "[prompt-cache][agent]") {
    auto agent = test_support::make_prompt_cache_agent(std::make_shared<test_support::CachingProvider>(PromptCacheProfile::documented(5min, true)));
    test_support::send_prompt_and_wait(agent, "hello");
    REQUIRE(agent->prompt_cache_state().last_exchange_at.has_value());

    std::promise<bool> finished;
    auto compacted = finished.get_future();
    agent->compact_history_then({}, [&finished](bool applied) { finished.set_value(applied); });
    REQUIRE(compacted.wait_for(5s) == std::future_status::ready);
    CHECK(compacted.get());
    CHECK_FALSE(agent->prompt_cache_state().last_exchange_at.has_value());
}

TEST_CASE("Compacting before a send reports whether the prompt may go out",
          "[prompt-cache][agent][compaction]") {
    using SendCompaction = core::agent::Agent::SendCompaction;
    auto provider = std::make_shared<test_support::CachingProvider>(PromptCacheProfile::documented(5min, true));
    auto agent = test_support::make_prompt_cache_agent(provider);
    test_support::send_prompt_and_wait(agent, "hello");

    SECTION("a stop left over from an earlier turn is not one for this prompt") {
        agent->request_stop();
        CHECK(agent->compact_before_send({}) == SendCompaction::Compacted);
        CHECK(agent->get_context_summary().find("ok") != std::string::npos);
    }
    SECTION("a stop while the summary is written withholds the prompt and keeps the summary") {
        // The first status line is emitted on the compaction's own thread,
        // before its request: the user presses Esc while it compacts.
        bool stopped = false;
        const auto result = agent->compact_before_send([&](const std::string&) {
            if (!stopped) {
                stopped = true;
                agent->request_stop();
            }
        });
        CHECK(result == SendCompaction::Stopped);
        CHECK(agent->get_context_summary().find("ok") != std::string::npos);
    }
    SECTION("a summary that cannot be written leaves the conversation as it was") {
        provider->reply_with_tool_call();
        CHECK(agent->compact_before_send({}) == SendCompaction::NotCompacted);
        CHECK(agent->get_context_summary().empty());
    }
}

TEST_CASE("Every compaction attempt is journaled with its outcome and cost",
          "[prompt-cache][agent][compaction][journal]") {
    using SendCompaction = core::agent::Agent::SendCompaction;
    const auto root = std::filesystem::temp_directory_path()
        / std::format("filo-compaction-journal-{}", std::random_device{}());
    auto journal = std::make_shared<core::session::ExecutionJournal>(root);
    auto provider = std::make_shared<test_support::CachingProvider>(PromptCacheProfile::documented(5min, true));
    auto agent = test_support::make_prompt_cache_agent(provider);
    agent->set_execution_journal(journal);
    test_support::send_prompt_and_wait(agent, "hello");

    const auto attempts = [&] {
        std::vector<std::string> found;
        for (const auto& record : journal->records("prompt-cache-session")) {
            if (record.find(R"("event":"compaction_attempt")") != std::string::npos) found.push_back(record);
        }
        return found;
    };

    provider->reply_with_tool_call();
    REQUIRE(agent->compact_before_send({}) == SendCompaction::NotCompacted);
    auto recorded = attempts();
    REQUIRE(recorded.size() == 1);
    CHECK_THAT(recorded[0], ContainsSubstring(R"("reason":"manual")"));
    CHECK_THAT(recorded[0], ContainsSubstring(R"("outcome":"failed")"));
    CHECK_THAT(recorded[0], ContainsSubstring("called a tool"));
    CHECK_THAT(recorded[0], ContainsSubstring(R"("continued_cached_request":true)"));
    CHECK_THAT(recorded[0], ContainsSubstring(R"("prompt_tokens":2000)"));

    agent->record_cold_cache_decision(
        PromptCacheGuard::assess(agent->prompt_cache_state(), Clock::now()),
        "not_compacted", "cancel", 1500ms);
    bool decision = false;
    for (const auto& record : journal->records("prompt-cache-session")) {
        if (record.find(R"("event":"cold_cache_decision")") == std::string::npos) continue;
        decision = true;
        CHECK_THAT(record, ContainsSubstring(R"("question":"not_compacted")"));
        CHECK_THAT(record, ContainsSubstring(R"("choice":"cancel")"));
        CHECK_THAT(record, ContainsSubstring(R"("decided_after_ms":1500)"));
    }
    CHECK(decision);

    std::filesystem::remove_all(root);
}

TEST_CASE("A manual compaction between turns reads the conversation from the warm cache",
          "[prompt-cache][agent][compaction]") {
    auto provider = std::make_shared<test_support::CachingProvider>(PromptCacheProfile::documented(5min, true));
    auto agent = test_support::make_prompt_cache_agent(provider);
    test_support::send_prompt_and_wait(agent, "hello");

    std::promise<bool> finished;
    auto compacted = finished.get_future();
    agent->compact_history_then({}, [&finished](bool applied) { finished.set_value(applied); });
    REQUIRE(compacted.wait_for(5s) == std::future_status::ready);
    REQUIRE(compacted.get());

    // The summary request is the cached request unchanged, its answer, then
    // the instruction: a standalone summary prompt would re-read the whole
    // conversation at full price, which defeats compacting before a switch.
    const auto requests = provider->requests();
    REQUIRE(requests.size() == 2);
    const auto& cached = requests[0];
    const auto& summary = requests[1];
    REQUIRE(summary.messages.size() == cached.messages.size() + 2);
    for (std::size_t i = 0; i < cached.messages.size(); ++i) {
        CHECK(summary.messages[i].content == cached.messages[i].content);
    }
    CHECK(summary.messages[cached.messages.size()].content == "ok");
    CHECK(summary.tools.size() == cached.tools.size());
    CHECK(summary.continuation_scope.empty());
    CHECK(summary.cache_prefix);  // it reads the warm prefix back
    CHECK(agent->get_context_summary().find("ok") != std::string::npos);
}

TEST_CASE("An automatic compaction reads the conversation from the warm cache",
          "[prompt-cache][agent][compaction]") {
    auto provider = std::make_shared<test_support::CachingProvider>(PromptCacheProfile::documented(5min, true));
    auto agent = test_support::make_prompt_cache_agent(provider);
    const auto settle = [] {
        REQUIRE(core::utils::DetachedWorkTracker::instance().wait_for_idle(5s));
    };
    const auto continues = [](const core::llm::ChatRequest& summary,
                              const core::llm::ChatRequest& cached, std::size_t since) {
        REQUIRE(summary.messages.size() == cached.messages.size() + since + 1);
        for (std::size_t i = 0; i < cached.messages.size(); ++i) {
            CHECK(summary.messages[i].content == cached.messages[i].content);
        }
        CHECK(summary.tools.size() == cached.tools.size());
        CHECK(summary.cache_prefix);
        CHECK_THAT(summary.messages.back().content, ContainsSubstring("[Filo checkpoint request]"));
    };

    SECTION("before a prompt") {
        test_support::send_prompt_and_wait(agent, "hello");
        agent->set_auto_compact_threshold(1);
        test_support::send_prompt_and_wait(agent, "next");
        settle();
        const auto requests = provider->requests();
        REQUIRE(requests.size() >= 3);
        continues(requests[1], requests[0], 1);
    }
    SECTION("between a turn's steps, once its tool calls have results") {
        provider->support_mid_turn_compaction();
        agent->set_auto_compact_threshold(1);
        provider->reply_with_tool_call(1);
        test_support::send_prompt_and_wait(agent, "hello");
        settle();
        const auto requests = provider->requests();
        REQUIRE(requests.size() >= 3);
        continues(requests[1], requests[0], 2);
        CHECK(requests[1].messages[requests[0].messages.size() + 1].role == "tool");
    }
    SECTION("a tool call instead of a summary is asked again without tools") {
        test_support::send_prompt_and_wait(agent, "hello");
        agent->set_auto_compact_threshold(1);
        provider->reply_with_tool_call(1);
        test_support::send_prompt_and_wait(agent, "next");
        settle();
        const auto requests = provider->requests();
        REQUIRE(requests.size() >= 4);
        continues(requests[1], requests[0], 1);
        CHECK(requests[2].tools.empty());
        CHECK_FALSE(requests[2].cache_prefix);
        CHECK(agent->get_context_summary().find("ok") != std::string::npos);
    }
}

TEST_CASE("A summary of an expired cache continues the conversation without writing it",
          "[prompt-cache][agent][compaction]") {
    // A one-second cache that this process saw expire: a resumed session's
    // seeded age has no request to continue.
    auto provider = std::make_shared<test_support::CachingProvider>(PromptCacheProfile::documented(1s, true));
    auto agent = test_support::make_prompt_cache_agent(provider);
    test_support::send_prompt_and_wait(agent, "hello");
    std::this_thread::sleep_for(1100ms);
    REQUIRE(PromptCacheGuard::assess(agent->prompt_cache_state(), Clock::now()).expired());

    REQUIRE(agent->compact_before_send({}) == core::agent::Agent::SendCompaction::Compacted);
    const auto requests = provider->requests();
    REQUIRE(requests.size() == 2);
    // Still the conversation as it ran, so the summary sees all of it...
    CHECK(requests[1].messages.size() == requests[0].messages.size() + 2);
    // ...but a prefix nothing will read again is not paid for as a cache write.
    CHECK_FALSE(requests[1].cache_prefix);
}

namespace {

/// A provider that compacts natively when asked: a native_compaction request
/// answers with one opaque checkpoint item, anything else with "ok".
class CheckpointingProvider final : public core::llm::LLMProvider {
public:
    struct Log {
        std::mutex mutex;
        std::vector<core::llm::ChatRequest> requests;
    };

    explicit CheckpointingProvider(bool native,
                                   PromptCacheProfile profile = PromptCacheProfile::documented(5min, true),
                                   std::shared_ptr<Log> log = std::make_shared<Log>())
        : native_(native), profile_(profile), log_(std::move(log)) {}

    void stream_response(const core::llm::ChatRequest& request,
                         std::function<void(const core::llm::StreamChunk&)> callback) override {
        {
            std::lock_guard lock(log_->mutex);
            log_->requests.push_back(request);
        }
        if (request.native_compaction) {
            core::llm::StreamChunk chunk;
            chunk.continuation_items.push_back({
                .provider = "openai",
                .kind = std::string(core::llm::kCheckpointContinuationKind),
                .payload = R"({"type":"compaction","encrypted_content":"opaque"})",
            });
            callback(chunk);
        } else {
            callback(core::llm::StreamChunk::make_content("ok"));
        }
        callback(core::llm::StreamChunk::make_final());
    }

    [[nodiscard]] core::llm::ProviderCapabilities capabilities() const override {
        return {.supports_parallel_requests = true, .supports_native_compaction = native_};
    }
    [[nodiscard]] PromptCacheProfile prompt_cache_profile(std::string_view) const noexcept override {
        return profile_;
    }
    [[nodiscard]] std::shared_ptr<core::llm::LLMProvider> fork_for_parallel_request() const override {
        return std::make_shared<CheckpointingProvider>(native_, profile_, log_);
    }
    [[nodiscard]] std::vector<core::llm::ChatRequest> requests() const {
        std::lock_guard lock(log_->mutex);
        return log_->requests;
    }

private:
    bool native_;
    PromptCacheProfile profile_;
    std::shared_ptr<Log> log_;
};

[[nodiscard]] std::size_t checkpoints_in(const std::vector<core::llm::Message>& messages) {
    std::size_t count = 0;
    for (const auto& message : messages) {
        for (const auto& item : message.continuation_items) {
            count += item.kind == core::llm::kCheckpointContinuationKind;
        }
    }
    return count;
}

} // namespace

TEST_CASE("Compaction keeps the provider's own checkpoint beside the portable summary",
          "[agent][compaction][native-checkpoint]") {
    bool native = true;
    auto profile = PromptCacheProfile::documented(5min, true);
    SECTION("provider compacts natively") {}
    SECTION("provider is the ChatGPT backend") {
        profile = core::llm::protocols::CodexResponsesProtocol{}.prompt_cache_profile("gpt-6.3-astra");
    }
    SECTION("provider cannot compact natively") { native = false; }
    auto provider = std::make_shared<CheckpointingProvider>(native, profile);
    auto agent = test_support::make_prompt_cache_agent(provider);
    test_support::send_prompt_and_wait(agent, "hello");

    std::promise<bool> finished;
    auto compacted = finished.get_future();
    agent->compact_history_then({}, [&finished](bool applied) { finished.set_value(applied); });
    REQUIRE(compacted.wait_for(5s) == std::future_status::ready);
    REQUIRE(compacted.get());

    auto requests = provider->requests();
    const auto native_requests = std::ranges::count_if(requests, [](const auto& request) {
        return request.native_compaction;
    });
    const auto history = agent->get_history();
    if (!native) {
        CHECK(native_requests == 0);
        CHECK(checkpoints_in(history) == 0);
        return;
    }

    // The conversation exactly as the provider read it, plus its answer,
    // sent beside the conversation.
    REQUIRE(native_requests == 1);
    const auto native_request = *std::ranges::find_if(requests, [](const auto& request) {
        return request.native_compaction;
    });
    CHECK(native_request.continuation_scope.empty());
    REQUIRE(native_request.messages.size() >= 2);
    CHECK(native_request.messages.back().role == "assistant");
    CHECK(native_request.messages.back().content == "ok");

    // The checkpoint rides on the last retained user message, and the next
    // request carries it there.
    CHECK(checkpoints_in(history) == 1);
    const auto last_user = std::ranges::find_if(history.rbegin(), history.rend(),
        [](const auto& message) { return message.role == "user"; });
    REQUIRE(last_user != history.rend());
    CHECK(checkpoints_in({*last_user}) == 1);

    test_support::send_prompt_and_wait(agent, "next");
    requests = provider->requests();
    CHECK_FALSE(requests.back().native_compaction);
    CHECK(checkpoints_in(requests.back().messages) == 1);
    // The checkpoint replaces Filo's summary: sending both would repeat the
    // condensed conversation on every request (codex-rs sends the checkpoint
    // and the retained user messages only).
    std::string system_text;
    for (const auto& layer : requests.back().prompt_plan.layers()) system_text += layer.content;
    for (const auto& message : requests.back().messages) {
        if (message.role == "system") system_text += message.content;
    }
    CHECK(system_text.find("Summary of earlier conversation context") == std::string::npos);
}

TEST_CASE("Without a checkpoint the compacted conversation carries Filo's summary",
          "[agent][compaction][native-checkpoint]") {
    auto provider = std::make_shared<CheckpointingProvider>(false);
    auto agent = test_support::make_prompt_cache_agent(provider);
    test_support::send_prompt_and_wait(agent, "hello");
    std::promise<bool> finished;
    auto compacted = finished.get_future();
    agent->compact_history_then({}, [&finished](bool applied) { finished.set_value(applied); });
    REQUIRE(compacted.wait_for(5s) == std::future_status::ready);
    REQUIRE(compacted.get());

    test_support::send_prompt_and_wait(agent, "next");
    const auto requests = provider->requests();
    std::string system_text;
    for (const auto& layer : requests.back().prompt_plan.layers()) system_text += layer.content;
    for (const auto& message : requests.back().messages) {
        if (message.role == "system") system_text += message.content;
    }
    CHECK(system_text.find("Summary of earlier conversation context") != std::string::npos);
}

TEST_CASE("Keeping the cache warm replays the last request beside the conversation",
          "[prompt-cache][agent]") {
    auto provider = std::make_shared<test_support::CachingProvider>(PromptCacheProfile::documented(5min, true));
    auto agent = test_support::make_prompt_cache_agent(provider);
    test_support::send_prompt_and_wait(agent, "hello");
    const auto first_exchange = *agent->prompt_cache_state().last_exchange_at;
    const auto history_before = agent->get_history();

    std::promise<core::agent::Agent::PromptCacheRefresh> done;
    auto refreshed = done.get_future();
    agent->refresh_prompt_cache_async(
        [&done](core::agent::Agent::PromptCacheRefresh result) { done.set_value(std::move(result)); });
    REQUIRE(refreshed.wait_for(5s) == std::future_status::ready);
    const auto result = refreshed.get();

    CHECK(result.refreshed);
    CHECK(result.usage.cached_prompt_tokens == 1'900);
    const auto requests = provider->requests();
    REQUIRE(requests.size() == 2);
    CHECK(requests[1].messages.size() == requests[0].messages.size());
    CHECK(requests[1].messages.back().content == requests[0].messages.back().content);
    // The conversation itself is untouched; only the cache age moved.
    CHECK(agent->get_history().size() == history_before.size());
    CHECK(*agent->prompt_cache_state().last_exchange_at >= first_exchange);
}

TEST_CASE("A cache that a replay does not renew is never replayed", "[prompt-cache][agent]") {
    auto profile = PromptCacheProfile::documented(5min, false);
    // A request kept to be continued is not one to send again.
    profile.continuation_reads = GENERATE(false, true);
    auto agent = test_support::make_prompt_cache_agent(std::make_shared<test_support::CachingProvider>(profile));
    test_support::send_prompt_and_wait(agent, "hello");

    std::promise<core::agent::Agent::PromptCacheRefresh> done;
    auto refreshed = done.get_future();
    agent->refresh_prompt_cache_async(
        [&done](core::agent::Agent::PromptCacheRefresh result) { done.set_value(std::move(result)); });
    REQUIRE(refreshed.wait_for(5s) == std::future_status::ready);
    const auto result = refreshed.get();
    CHECK_FALSE(result.refreshed);
    CHECK_FALSE(result.error.empty());
}

// ── Idle compaction ─────────────────────────────────────────────────────────

namespace {

bool summarize_idle(const std::shared_ptr<core::agent::Agent>& agent) {
    std::promise<bool> finished;
    auto prepared = finished.get_future();
    agent->summarize_idle_async({}, [&finished](bool ok) { finished.set_value(ok); });
    REQUIRE(prepared.wait_for(5s) == std::future_status::ready);
    return prepared.get();
}

} // namespace

TEST_CASE("IdleSummary hands out a summary only for the revision it describes",
          "[prompt-cache][idle-compaction]") {
    core::agent::IdleSummary slot;
    REQUIRE(slot.begin(7));
    CHECK_FALSE(slot.begin(7));  // one write at a time
    slot.keep(7, {.text = "summary"});
    slot.finish();
    CHECK(slot.holds(7));
    CHECK_FALSE(slot.begin(7));  // already kept for this revision
    CHECK_FALSE(slot.holds(8));

    SECTION("a stale take empties the slot") {
        CHECK_FALSE(slot.take(8).has_value());
        CHECK_FALSE(slot.holds(7));
    }
    SECTION("a current take hands it over once") {
        const auto summary = slot.take(7);
        REQUIRE(summary.has_value());
        CHECK(summary->text == "summary");
        CHECK_FALSE(slot.take(7).has_value());
    }
    SECTION("a new revision starts a new write") {
        CHECK(slot.begin(8));
        CHECK_FALSE(slot.holds(7));
    }
}

TEST_CASE("An idle summary continues the cached request and leaves the history alone",
          "[prompt-cache][agent][idle-compaction]") {
    auto provider = std::make_shared<test_support::CachingProvider>(PromptCacheProfile::documented(1h, true));
    auto agent = test_support::make_prompt_cache_agent(provider);
    test_support::send_prompt_and_wait(agent, "hello");
    const auto history_before = agent->get_history();
    const auto first_exchange = *agent->prompt_cache_state().last_exchange_at;

    REQUIRE(summarize_idle(agent));
    CHECK(agent->has_idle_summary());
    CHECK(agent->get_history().size() == history_before.size());

    const auto requests = provider->requests();
    REQUIRE(requests.size() == 2);
    const auto& cached = requests[0];
    const auto& summary = requests[1];
    // The cached request unchanged, then its answer, then the instruction:
    // the provider reads the conversation from its cache.
    REQUIRE(summary.messages.size() == cached.messages.size() + 2);
    for (std::size_t i = 0; i < cached.messages.size(); ++i) {
        CHECK(summary.messages[i].role == cached.messages[i].role);
        CHECK(summary.messages[i].content == cached.messages[i].content);
    }
    CHECK(summary.messages[cached.messages.size()].role == "assistant");
    CHECK(summary.messages[cached.messages.size()].content == "ok");
    CHECK(summary.messages.back().role == "user");
    CHECK_THAT(summary.messages.back().content,
               Catch::Matchers::ContainsSubstring("continuation checkpoint"));
    CHECK(summary.tools.size() == cached.tools.size());
    CHECK(summary.prompt_cache_scope == cached.prompt_cache_scope);
    CHECK(summary.continuation_scope.empty());
    // Reading the cache renewed it.
    CHECK(*agent->prompt_cache_state().last_exchange_at >= first_exchange);

    SECTION("it replaces the history only when used") {
        REQUIRE(agent->use_idle_summary());
        CHECK_FALSE(agent->has_idle_summary());
        CHECK(agent->get_context_summary().find("ok") != std::string::npos);
        // A compaction starts a new prefix: nothing is left to track.
        CHECK_FALSE(agent->prompt_cache_state().last_exchange_at.has_value());
        CHECK_FALSE(agent->use_idle_summary());
    }
    SECTION("a later turn makes it stale") {
        test_support::send_prompt_and_wait(agent, "again");
        CHECK_FALSE(agent->has_idle_summary());
        const auto history_after_turn = agent->get_history().size();
        CHECK_FALSE(agent->use_idle_summary());
        CHECK(agent->get_history().size() == history_after_turn);
    }
    SECTION("it is written once per idle spell") {
        CHECK_FALSE(summarize_idle(agent));
        CHECK(provider->requests().size() == 2);
    }
    SECTION("dropping it keeps the conversation") {
        agent->drop_idle_summary();
        CHECK_FALSE(agent->has_idle_summary());
        CHECK_FALSE(agent->use_idle_summary());
        CHECK(agent->get_history().size() == history_before.size());
    }
}

TEST_CASE("No idle summary is kept when one cannot be written from the cache",
          "[prompt-cache][agent][idle-compaction]") {
    SECTION("the cache cannot be replayed") {
        auto agent = test_support::make_prompt_cache_agent(
            std::make_shared<test_support::CachingProvider>(PromptCacheProfile::documented(5min, false)));
        test_support::send_prompt_and_wait(agent, "hello");
        CHECK_FALSE(summarize_idle(agent));
        CHECK_FALSE(agent->has_idle_summary());
    }
    SECTION("the model calls a tool instead of summarizing") {
        auto provider = std::make_shared<test_support::CachingProvider>(PromptCacheProfile::documented(1h, true));
        auto agent = test_support::make_prompt_cache_agent(provider);
        test_support::send_prompt_and_wait(agent, "hello");
        const auto history_before = agent->get_history().size();
        provider->reply_with_tool_call();
        CHECK_FALSE(summarize_idle(agent));
        CHECK_FALSE(agent->has_idle_summary());
        CHECK(agent->get_history().size() == history_before);
    }
    SECTION("there was no exchange yet") {
        auto agent = test_support::make_prompt_cache_agent(
            std::make_shared<test_support::CachingProvider>(PromptCacheProfile::documented(1h, true)));
        CHECK_FALSE(summarize_idle(agent));
    }
}

TEST_CASE("Compact-while-idle needs a replayable cache", "[prompt-cache][guard][idle-compaction]") {
    using core::agent::PromptCacheKeepWarm;
    const PromptCacheGuard compact{PromptCacheGuardSettings{.keep_warm = PromptCacheKeepWarm::Compact}};
    CHECK(compact.should_compact_idle(PromptCacheProfile::documented(1h, true)));
    CHECK_FALSE(compact.should_compact_idle(PromptCacheProfile::documented(1h, false)));
    CHECK_FALSE(compact.should_compact_idle(PromptCacheProfile::estimated(5min)));
    // Compacting is not renewing: no automatic renewal budget applies.
    CHECK_FALSE(compact.should_keep_warm(core::agent::PromptCacheAssessment{
        .conversation_turns = 20,
        .profile = PromptCacheProfile::documented(5min, true).with_costs(10, 125)}, 0));
    CHECK_FALSE(PromptCacheGuard{PromptCacheGuardSettings{}}.should_compact_idle(
        PromptCacheProfile::documented(1h, true)));

    core::config::AppConfig config;
    config.prompt_cache_keep_warm = "compact";
    CHECK(core::agent::prompt_cache_guard_settings(config).keep_warm == PromptCacheKeepWarm::Compact);
    for (const auto mode : {PromptCacheKeepWarm::Ask, PromptCacheKeepWarm::Auto, PromptCacheKeepWarm::Compact}) {
        config.prompt_cache_keep_warm = std::string(core::agent::prompt_cache_keep_warm_token(mode));
        CHECK(core::agent::prompt_cache_guard_settings(config).keep_warm == mode);
    }
}

// ── Switching models ────────────────────────────────────────────────────────

TEST_CASE("A switch costs a rewrite only while the current cache is warm",
          "[prompt-cache][guard][switch]") {
    using core::agent::PromptCacheAssessment;
    using core::agent::PromptCacheVisit;
    using core::agent::PromptCacheWarmth;
    using core::agent::SwitchCacheCost;
    using core::agent::estimate_switch;
    const PromptCacheAssessment warm{.warmth = PromptCacheWarmth::Warm};
    const PromptCacheAssessment cold{.warmth = PromptCacheWarmth::Expired};

    const auto rewrite = estimate_switch(warm, std::nullopt, 160'000, kT0);
    CHECK(rewrite.cost == SwitchCacheCost::Rewrite);
    CHECK(rewrite.resend_tokens == 160'000);
    // Expired, or nothing cached yet: the next request pays in full anyway.
    CHECK(estimate_switch(cold, std::nullopt, 160'000, kT0).cost == SwitchCacheCost::Free);
    CHECK(estimate_switch(PromptCacheAssessment{}, std::nullopt, 160'000, kT0).cost
          == SwitchCacheCost::Free);

    // Back to a model whose cache of this conversation is still warm: only
    // what it missed is sent uncached.
    const PromptCacheVisit visited{.last_used = kT0 - 2min, .ttl = 5min, .cached_tokens = 150'000};
    const auto back = estimate_switch(warm, visited, 160'000, kT0);
    CHECK(back.cost == SwitchCacheCost::Warm);
    CHECK(back.resend_tokens == 10'000);
    CHECK(back.remaining == 3min);
    // Once that cache expired it is a rewrite like any other.
    CHECK(estimate_switch(warm, visited, 160'000, kT0 + 4min).cost == SwitchCacheCost::Rewrite);
}

TEST_CASE("Agent remembers each model's cache so a switch back is recognised as warm",
          "[prompt-cache][agent][switch]") {
    auto first = std::make_shared<test_support::CachingProvider>(PromptCacheProfile::documented(1h, true));
    auto agent = test_support::make_prompt_cache_agent(first);
    test_support::send_prompt_and_wait(agent, "hello");

    using core::agent::SwitchCacheCost;
    // Nothing has been sent to the other model: switching re-sends it all.
    CHECK(agent->switch_cache_estimate("other", "other-model").cost == SwitchCacheCost::Rewrite);

    auto second = std::make_shared<test_support::CachingProvider>(PromptCacheProfile::documented(5min, true));
    agent->set_provider(second);
    agent->set_active_provider_name("other");
    agent->set_active_model("other-model");
    test_support::send_prompt_and_wait(agent, "on the other model");

    // The first model still holds the conversation up to where it left.
    const auto back = agent->switch_cache_estimate("caching", "cache-model");
    CHECK(back.cost == SwitchCacheCost::Warm);
    CHECK(back.remaining > 50min);

    SECTION("a rewritten history forgets every cache") {
        agent->clear_history();
        CHECK(agent->switch_cache_estimate("caching", "cache-model").cost == SwitchCacheCost::Free);
    }
}
