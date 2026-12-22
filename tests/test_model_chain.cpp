#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "core/config/ConfigManager.hpp"
#include "core/config/ModelChain.hpp"
#include "core/llm/LLMProvider.hpp"
#include "core/llm/routing/ModelChainHealth.hpp"
#include "core/llm/routing/ModelChainWalk.hpp"

#include <string>
#include <vector>

using namespace core::config;
using Catch::Matchers::ContainsSubstring;

namespace {

[[nodiscard]] std::vector<std::string> labels(const ModelChain& chain) {
    std::vector<std::string> out;
    for (const auto& candidate : chain.candidates) {
        out.push_back(candidate.usable() ? candidate.label() : "!" + candidate.problem);
    }
    return out;
}

[[nodiscard]] AppConfig providers() {
    AppConfig config;
    config.providers["openai"].model = "gpt-6";
    config.providers["minimax"].model = "MiniMax-M3.1-Flash";
    config.providers["claude"].model = "claude-opus-5";
    config.providers["bare"].model = "";
    return config;
}

constexpr ConversationModel kOpenAI{.provider = "openai", .model = "gpt-6"};
constexpr ConversationModel kClaude{.provider = "claude", .model = "claude-opus-5"};

} // namespace

TEST_CASE("Nothing configured runs on the conversation's model", "[model-chain]") {
    const auto chain = resolve_model_chain(providers(), "code-review", {}, kOpenAI);
    CHECK(labels(chain) == std::vector<std::string>{"openai · gpt-6"});
    CHECK(chain.candidates.front().conversation);
    CHECK_FALSE(chain.candidates.front().reasoning_effort.has_value());
}

TEST_CASE("The chain is the choice, its alternatives, then the conversation", "[model-chain]") {
    const ModelPreference preference{
        .primary = {.provider = "openai", .model = "gpt-6.1-terra", .reasoning_effort = "medium"},
        .alternatives = {{.provider = "minimax", .reasoning_effort = "high"}, {.model = "gpt-6-luna"}},
    };
    const auto chain = resolve_model_chain(providers(), "code-review", preference, kClaude);
    CHECK(labels(chain) == std::vector<std::string>{
        "openai · gpt-6.1-terra", "minimax · MiniMax-M3.1-Flash", "claude · gpt-6-luna",
        "claude · claude-opus-5"});
    // An alternative's own effort wins; without one it takes the profile's;
    // the conversation closing the chain runs at the caller's default.
    CHECK(chain.candidates[0].reasoning_effort == std::optional<std::string>("medium"));
    CHECK(chain.candidates[1].reasoning_effort == std::optional<std::string>("high"));
    CHECK(chain.candidates[2].reasoning_effort == std::optional<std::string>("medium"));
    CHECK_FALSE(chain.candidates[3].reasoning_effort.has_value());
    CHECK(chain.candidates[3].conversation);
}

TEST_CASE("avoid_conversation moves the conversation's models last", "[model-chain]") {
    ModelPreference preference{
        .primary = {.provider = "openai", .model = "gpt-6.1-terra"},
        .alternatives = {{.provider = "minimax"}},
        .avoid = AvoidConversation::Provider,
    };

    SECTION("provider: an OpenAI conversation is reviewed by MiniMax first") {
        const auto chain = resolve_model_chain(providers(), "code-review", preference, kOpenAI);
        CHECK(labels(chain) == std::vector<std::string>{
            "minimax · MiniMax-M3.1-Flash", "openai · gpt-6.1-terra", "openai · gpt-6"});
        CHECK_FALSE(chain.candidates[0].avoided);
        CHECK(chain.candidates[1].avoided);
        CHECK(chain.candidates[2].avoided);
    }
    SECTION("provider: another conversation keeps the configured order") {
        const auto chain = resolve_model_chain(providers(), "code-review", preference, kClaude);
        CHECK(labels(chain) == std::vector<std::string>{
            "openai · gpt-6.1-terra", "minimax · MiniMax-M3.1-Flash", "claude · claude-opus-5"});
    }
    SECTION("model: only the very model the conversation runs on moves") {
        preference.avoid = AvoidConversation::Model;
        const auto chain = resolve_model_chain(
            providers(), "code-review", preference, {.provider = "openai", .model = "gpt-6.1-terra"});
        CHECK(labels(chain) == std::vector<std::string>{
            "minimax · MiniMax-M3.1-Flash", "openai · gpt-6.1-terra"});
        CHECK(chain.candidates[1].conversation);
    }
    SECTION("every choice avoided still leaves them in order") {
        preference.alternatives = {{.provider = "openai", .model = "gpt-6-luna"}};
        const auto chain = resolve_model_chain(providers(), "code-review", preference, kOpenAI);
        CHECK(labels(chain) == std::vector<std::string>{
            "openai · gpt-6.1-terra", "openai · gpt-6-luna", "openai · gpt-6"});
    }
}

TEST_CASE("A choice that names no model stays in place as a problem", "[model-chain]") {
    const ModelPreference preference{
        .primary = {.provider = "bare"},
        .alternatives = {{.provider = "minimax"}, {.provider = "bare"}},
    };
    const auto chain = resolve_model_chain(providers(), "explore", preference, kOpenAI);
    REQUIRE(chain.candidates.size() == 4);
    CHECK_FALSE(chain.candidates[0].usable());
    CHECK_THAT(chain.candidates[0].problem, ContainsSubstring("subagents.explore.model"));
    CHECK_THAT(chain.candidates[2].problem, ContainsSubstring("subagents.explore.alternatives[1].model"));
    REQUIRE(chain.first_usable() != nullptr);
    CHECK(chain.first_usable()->label() == "minimax · MiniMax-M3.1-Flash");
    CHECK_THAT(chain.problems(), ContainsSubstring("Provider 'bare' has no model"));
}

TEST_CASE("Repeated models are tried once", "[model-chain]") {
    const ModelPreference preference{
        .primary = {.provider = "openai", .model = "gpt-6"},
        .alternatives = {{.provider = "minimax"}, {.provider = "minimax", .model = "MiniMax-M3.1-Flash"}},
    };
    const auto chain = resolve_model_chain(providers(), "general", preference, kOpenAI);
    CHECK(labels(chain) == std::vector<std::string>{"openai · gpt-6", "minimax · MiniMax-M3.1-Flash"});
}

TEST_CASE("Without a conversation only the configured choices remain", "[model-chain]") {
    const ModelPreference preference{
        .primary = {.model = "gpt-6"},
        .alternatives = {{.provider = "minimax"}},
    };
    const auto chain = resolve_model_chain(providers(), "general", preference, {});
    REQUIRE(chain.candidates.size() == 2);
    CHECK_THAT(chain.candidates[0].problem, ContainsSubstring("no provider"));
    CHECK(chain.candidates[1].label() == "minimax · MiniMax-M3.1-Flash");
    CHECK(resolve_model_chain(providers(), "general", {}, {}).candidates.empty());
}

TEST_CASE("A candidate the caller finds unavailable is skipped, but never the conversation",
          "[model-chain]") {
    const ModelPreference preference{
        .primary = {.provider = "minimax"},
        .alternatives = {{.provider = "claude", .model = "claude-sonnet-5-5"}, {.provider = "openai"}},
    };
    const CandidateCheck cooling = [](const ModelCandidate& candidate) {
        return candidate.provider == "claude" || candidate.provider == "openai"
            ? candidate.provider + " is rate limited."
            : std::string();
    };
    const auto chain = resolve_model_chain(providers(), "code-review", preference, kOpenAI, cooling);
    REQUIRE(chain.candidates.size() == 3);
    CHECK(chain.candidates[0].usable());
    CHECK(chain.candidates[1].problem == "claude is rate limited.");
    // openai · gpt-6 is the conversation's own model: it keeps its place.
    CHECK(chain.candidates[2].conversation);
    CHECK(chain.candidates[2].usable());
}

TEST_CASE("A preference describes what it adds to its own choice", "[model-chain]") {
    CHECK(describe_fallbacks({}).empty());
    const ModelPreference preference{
        .alternatives = {{.provider = "minimax", .model = "MiniMax-M3.1-Flash"}, {.provider = "claude"}},
        .avoid = AvoidConversation::Provider,
    };
    CHECK(describe_fallbacks(preference)
          == "then minimax · MiniMax-M3.1-Flash, claude · its default model; "
             "avoids the conversation's provider");
    CHECK(describe(ModelChoice{}) == "Conversation's model");
    CHECK(parse_avoid_conversation("model") == AvoidConversation::Model);
    CHECK_FALSE(parse_avoid_conversation("Model").has_value());
}

TEST_CASE("A provider that reported a rate limit is skipped until it resets", "[model-chain]") {
    using namespace core::llm::routing;
    constexpr std::string_view kProvider = "model-chain-health-test";
    const ModelCandidate candidate{.provider = std::string(kProvider), .model = "m"};
    const auto cooldowns = model_chain_cooldowns();
    CHECK(cooldowns(candidate).empty());

    observe_model_chain_provider(kProvider, core::llm::protocols::RateLimitInfo{
                                                .retry_after = 3600, .is_rate_limited = true});
    const auto reason = cooldowns(candidate);
    CHECK_THAT(reason, ContainsSubstring("model-chain-health-test is rate limited"));
    CHECK_THAT(reason, ContainsSubstring("resumes in 59m") || ContainsSubstring("resumes in 1h 00m"));
    CHECK_THAT(model_chain_skip_reason(candidate),
               ContainsSubstring("model-chain-health-test is rate limited"));

    // A run that heard nothing (a transport failure) neither starts nor ends one.
    observe_model_chain_provider(kProvider, std::nullopt);
    CHECK_FALSE(cooldowns(candidate).empty());

    // Whether a run stopped at a limit is its own report's to say, not the
    // cooldown another run left.
    CHECK(model_chain_run_limit(kProvider, std::nullopt).empty());
    CHECK(model_chain_run_limit(kProvider, core::llm::protocols::RateLimitInfo{}).empty());
    CHECK_THAT(model_chain_run_limit(kProvider, core::llm::protocols::RateLimitInfo{.is_rate_limited = true}),
               ContainsSubstring("model-chain-health-test is rate limited"));

    // The conversation's own model is never passed over.
    ModelCandidate conversation = candidate;
    conversation.conversation = true;
    CHECK(model_chain_skip_reason(conversation).empty());

    // A normal answer ends the cooldown.
    observe_model_chain_provider(kProvider, core::llm::protocols::RateLimitInfo{});
    CHECK(cooldowns(candidate).empty());
}

// ── ModelChainWalk ──────────────────────────────────────────────────────────

namespace {

using core::llm::routing::ChainAttempt;
using core::llm::routing::ChainRecord;
using core::llm::routing::ChainStep;
using core::llm::routing::ChainTurn;
using core::llm::routing::walk_model_chain;

[[nodiscard]] ModelChain chain_of(std::initializer_list<ModelCandidate> candidates) {
    return ModelChain{.candidates = std::vector<ModelCandidate>(candidates)};
}

struct ClearCooldown {
    std::string provider;
    ~ClearCooldown() { core::llm::routing::model_chain_health().observe_success(provider, {}); }
};

} // namespace

TEST_CASE("A walk runs the work down the chain until a model finishes it", "[model-chain][walk]") {
    std::vector<std::string> tried;
    std::vector<std::string> whys;
    const auto record = walk_model_chain(
        chain_of({{.provider = "walk-a", .model = "a1"},
                  {.provider = "walk-missing", .model = "", .problem = "Provider 'walk-missing' has no model."},
                  {.provider = "walk-b", .model = "b1"},
                  {.provider = "walk-c", .model = "c1"},
                  {.provider = "walk-d", .model = "d1"}}),
        [&](const ChainTurn& turn) {
            tried.push_back(turn.candidate.label());
            whys.push_back(turn.why);
            if (turn.candidate.provider == "walk-a") return ChainAttempt::unavailable("signed out");
            if (turn.candidate.provider == "walk-b") return ChainAttempt::hand_off("2 files failed");
            return ChainAttempt::done();
        });

    // The model that finished is the last one tried; the one after it never ran.
    CHECK(tried == std::vector<std::string>{"walk-a · a1", "walk-b · b1", "walk-c · c1"});
    // Each model is told why the work reached it.
    CHECK(whys.front().empty());
    CHECK(whys[1] == "walk-a · a1: signed out; Provider 'walk-missing' has no model.");
    CHECK(whys[2] == "walk-b · b1: 2 files failed");

    REQUIRE(record.worker() != nullptr);
    CHECK(record.worker()->model == "walk-c · c1");
    CHECK(record.fell_back());
    CHECK_FALSE(record.interrupted);
    CHECK(record.passed_over()
          == "walk-a · a1: signed out; Provider 'walk-missing' has no model.; walk-b · b1: 2 files failed");
    REQUIRE(record.steps.size() == 4);
    CHECK(record.steps[0].kind == ChainStep::Kind::Unavailable);
    CHECK(record.steps[1].kind == ChainStep::Kind::Skipped);
    CHECK(record.steps[2].kind == ChainStep::Kind::Ran);
    CHECK(record.steps[2].handed_off);
    CHECK_FALSE(record.steps[3].handed_off);
}

TEST_CASE("A walk whose first model finishes reports no fallback", "[model-chain][walk]") {
    const auto record = walk_model_chain(chain_of({{.provider = "walk-first", .model = "m"},
                                                   {.provider = "walk-second", .model = "m"}}),
                                         [](const ChainTurn& turn) {
                                             CHECK_FALSE(turn.falling_back);
                                             CHECK(turn.has_successor);
                                             return ChainAttempt::done();
                                         });
    REQUIRE(record.worker() != nullptr);
    CHECK(record.worker()->model == "walk-first · m");
    CHECK_FALSE(record.fell_back());
    CHECK(record.passed_over().empty());
}

TEST_CASE("A run out of quota takes its provider's later models with it", "[model-chain][walk][rate-limit]") {
    const ClearCooldown clear{"walk-plan"};
    std::vector<std::string> tried;
    const auto record = walk_model_chain(
        chain_of({{.provider = "walk-plan", .model = "big"},
                  {.provider = "walk-plan", .model = "flash"},
                  {.provider = "walk-conversation", .model = "m", .conversation = true}}),
        [&](const ChainTurn& turn) {
            tried.push_back(turn.candidate.label());
            if (turn.candidate.provider == "walk-plan") {
                // The walk records the run's own report: the provider cools down.
                return ChainAttempt::hand_off("out of quota",
                                              core::llm::protocols::RateLimitInfo{.retry_after = 3600,
                                                                                  .is_rate_limited = true});
            }
            CHECK_FALSE(turn.has_successor);
            return ChainAttempt::done();
        });

    CHECK(tried == std::vector<std::string>{"walk-plan · big", "walk-conversation · m"});
    CHECK_THAT(record.passed_over(), ContainsSubstring("walk-plan · flash: walk-plan is rate limited"));
    CHECK_FALSE(core::llm::routing::model_chain_cooldown("walk-plan").empty());
}

TEST_CASE("Work handed on only at a limit stays with a model that heard none", "[model-chain][walk][rate-limit]") {
    const ClearCooldown clear{"walk-limited"};
    const auto run = [](std::optional<core::llm::protocols::RateLimitInfo> heard) {
        int runs = 0;
        auto record = walk_model_chain(
            chain_of({{.provider = "walk-limited", .model = "m"}, {.provider = "walk-next", .model = "m"}}),
            [&](const ChainTurn& turn) {
                ++runs;
                if (turn.candidate.provider == "walk-next") return ChainAttempt::done();
                return ChainAttempt::hand_off_if_limited("stopped partway", heard);
            });
        return std::pair{runs, std::move(record)};
    };

    // A failure that is not a limit is the work's outcome.
    const auto [plain_runs, plain] = run(core::llm::protocols::RateLimitInfo{});
    CHECK(plain_runs == 1);
    CHECK_FALSE(plain.fell_back());

    const auto [limited_runs, limited] = run(core::llm::protocols::RateLimitInfo{.is_rate_limited = true});
    CHECK(limited_runs == 2);
    CHECK(limited.fell_back());
    CHECK_THAT(limited.passed_over(),
               ContainsSubstring("walk-limited · m: stopped partway (walk-limited is rate limited"));
}

TEST_CASE("A walk stopped before the next model runs nothing more", "[model-chain][walk]") {
    bool stop = false;
    int runs = 0;
    const auto record = walk_model_chain(
        chain_of({{.provider = "walk-stop-a", .model = "m"}, {.provider = "walk-stop-b", .model = "m"}}),
        [&](const ChainTurn&) {
            ++runs;
            stop = true;
            return ChainAttempt::hand_off("failed");
        },
        [&] { return stop; });
    CHECK(runs == 1);
    CHECK(record.interrupted);
    REQUIRE(record.worker() != nullptr);
    CHECK(record.worker()->model == "walk-stop-a · m");
}

TEST_CASE("A walk nobody could take names every reason", "[model-chain][walk]") {
    const auto record = walk_model_chain(
        chain_of({{.provider = "walk-none-a", .model = "m"}, {.provider = "walk-none-b", .model = "m"}}),
        [](const ChainTurn&) { return ChainAttempt::unavailable("not signed in"); });
    CHECK(record.worker() == nullptr);
    CHECK_FALSE(record.fell_back());
    CHECK(record.passed_over() == "walk-none-a · m: not signed in; walk-none-b · m: not signed in");
}
