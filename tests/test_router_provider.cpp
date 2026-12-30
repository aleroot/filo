#include <catch2/catch_test_macros.hpp>
#include <simdjson.h>

#include "core/llm/providers/RouterProvider.hpp"
#include "core/llm/routing/CacheAffinity.hpp"
#include "core/llm/routing/PolicyLoader.hpp"
#include "core/llm/routing/RouterEngine.hpp"
#include "core/llm/ProviderManager.hpp"
#include "core/llm/Models.hpp"
#include "core/budget/BudgetTracker.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <format>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

using namespace core::llm;
using namespace core::llm::routing;
using namespace core::llm::providers;
using namespace std::chrono_literals;

// ─── Mock provider ────────────────────────────────────────────────────────────

// How a failing mock surfaces its failure.  Real HttpLLMProvider-based
// providers end exhausted retries with a terminal error chunk (they never
// throw), so ErrorChunk mode reproduces the production failure shape.
enum class FailureMode {
    Throw,      // Throws std::runtime_error (legacy mock behaviour).
    ErrorChunk, // Emits a terminal StreamChunk::make_error().
};

// Succeeds after `fail_count` failures.
// retryable=true  → "503 Service Unavailable"
// retryable=false → "401 authentication failed"
class MockProvider final : public LLMProvider {
public:
    explicit MockProvider(int fail_count = 0,
                          bool retryable = true,
                          std::string success_text = "ok",
                          bool should_estimate_cost = true,
                          bool is_local = false,
                          core::llm::protocols::RateLimitInfo rate_limit_info = {},
                          FailureMode failure_mode = FailureMode::Throw)
        : fail_count_(fail_count)
        , retryable_(retryable)
        , success_text_(std::move(success_text))
        , should_estimate_cost_(should_estimate_cost)
        , is_local_(is_local)
        , rate_limit_info_(std::move(rate_limit_info))
        , failure_mode_(failure_mode) {
        set_last_rate_limit_info(rate_limit_info_);
    }

    void stream_response(
        const ChatRequest&,
        std::function<void(const StreamChunk&)> callback) override {
        ++call_count_;
        if (call_count_ <= fail_count_) {
            if (failure_mode_ == FailureMode::ErrorChunk) {
                callback(StreamChunk::make_error(retryable_
                    ? "\n[503 Service Unavailable]"
                    : "\n[401 authentication failed]"));
                return;
            }
            if (retryable_) {
                throw std::runtime_error("503 Service Unavailable");
            } else {
                throw std::runtime_error("401 authentication failed");
            }
        }
        set_last_usage(100, 50);
        set_last_rate_limit_info(rate_limit_info_);
        core::llm::StreamChunk chunk;
        chunk.content = success_text_;
        chunk.is_final = true;
        callback(chunk);
    }

    [[nodiscard]] bool should_estimate_cost() const override { return should_estimate_cost_; }
    [[nodiscard]] PromptCacheProfile prompt_cache_profile(std::string_view) const noexcept override {
        return cache_ttl.count() > 0 ? PromptCacheProfile::documented(cache_ttl, true)
                                     : PromptCacheProfile::none();
    }
    /// Lifetime of the billed cache this provider reports; zero = none.
    std::chrono::seconds cache_ttl{0};
    [[nodiscard]] ProviderCapabilities capabilities() const override {
        return ProviderCapabilities{.supports_tool_calls = true, .is_local = is_local_};
    }

    int call_count() const { return call_count_.load(); }

private:
    int fail_count_;
    bool retryable_;
    std::string success_text_;
    bool should_estimate_cost_;
    bool is_local_;
    core::llm::protocols::RateLimitInfo rate_limit_info_;
    FailureMode failure_mode_;
    std::atomic<int> call_count_{0};
};

// ─── Fixture ──────────────────────────────────────────────────────────────────

// Each test uses a unique namespace prefix for provider names to avoid
// cross-test contamination in the global ProviderManager singleton.
struct RouterFixture {
    std::shared_ptr<RouterEngine> engine;
    std::unordered_map<std::string, std::string> default_models;

    // providers: map from name → mock provider.  Names must be globally unique.
    RouterFixture(const std::string& router_json,
                  std::unordered_map<std::string, std::shared_ptr<MockProvider>> providers) {
        simdjson::dom::parser parser;
        simdjson::dom::element doc = parser.parse(router_json);
        simdjson::dom::object router_obj;
        if (doc.get(router_obj) != simdjson::SUCCESS)
            throw std::runtime_error("bad router json in fixture");

        RouterConfig config;
        std::string error;
        if (!parse_router_config(router_obj, config, error))
            throw std::runtime_error("parse_router_config: " + error);

        core::llm::ProviderDescriptorSet avail;
        auto& pm = ProviderManager::get_instance();
        for (auto& [name, prov] : providers) {
            pm.register_provider(name, prov);
            avail.insert({name, false});
            default_models[name] = name + "-default-model";
        }

        engine = std::make_shared<RouterEngine>(std::move(config), std::move(avail));
    }

    RouterProvider make_router() {
        return RouterProvider(ProviderManager::get_instance(), engine, default_models);
    }
};

// Collect all response text from a RouterProvider call.
static std::string collect(RouterProvider& rp, const std::string& prompt = "test") {
    ChatRequest req;
    Message msg;
    msg.role    = "user";
    msg.content = prompt;
    req.messages.push_back(std::move(msg));

    std::string result;
    rp.stream_response(req, [&](const StreamChunk& chunk) {
        result += chunk.content;
    });
    return result;
}

static core::llm::protocols::RateLimitInfo make_rate_limit(
    int requests_limit,
    int requests_remaining,
    int tokens_limit,
    int tokens_remaining,
    std::vector<core::llm::protocols::UsageWindow> windows = {},
    bool is_rate_limited = false,
    int retry_after = 0) {
    core::llm::protocols::RateLimitInfo info;
    info.requests_limit = requests_limit;
    info.requests_remaining = requests_remaining;
    info.tokens_limit = tokens_limit;
    info.tokens_remaining = tokens_remaining;
    info.usage_windows = std::move(windows);
    info.is_rate_limited = is_rate_limited;
    info.retry_after = retry_after;
    return info;
}

// ─── Tests ────────────────────────────────────────────────────────────────────

TEST_CASE("RouterProvider: success on first try", "[router_provider]") {
    auto prov = std::make_shared<MockProvider>(0, true, "first-ok");
    RouterFixture f(R"({
        "enabled": true, "default_policy": "p",
        "policies": { "p": { "strategy": "fallback",
            "defaults": [{ "provider": "rp_t1_prov", "model": "m", "retries": 0 }]
        }}
    })", {{"rp_t1_prov", prov}});
    auto router = f.make_router();

    REQUIRE(collect(router) == "first-ok");
    REQUIRE(prov->call_count() == 1);
}

TEST_CASE("RouterProvider: falls back to second candidate when first always fails", "[router_provider]") {
    auto primary   = std::make_shared<MockProvider>(99, true,  "never");
    auto secondary = std::make_shared<MockProvider>(0,  true,  "secondary-ok");

    RouterFixture f(R"({
        "enabled": true, "default_policy": "p",
        "policies": { "p": { "strategy": "fallback",
            "defaults": [
                { "provider": "rp_t2_primary",   "model": "m1", "retries": 0 },
                { "provider": "rp_t2_secondary", "model": "m2", "retries": 0 }
            ]
        }}
    })", {{"rp_t2_primary", primary}, {"rp_t2_secondary", secondary}});
    auto router = f.make_router();

    REQUIRE(collect(router) == "secondary-ok");
    REQUIRE(primary->call_count()   == 1);
    REQUIRE(secondary->call_count() == 1);
}

TEST_CASE("RouterProvider: retries candidate up to its retry count", "[router_provider]") {
    // Fails on calls 1 and 2, succeeds on call 3.
    auto prov = std::make_shared<MockProvider>(2, true, "eventual-ok");

    RouterFixture f(R"({
        "enabled": true, "default_policy": "p",
        "policies": { "p": { "strategy": "fallback",
            "defaults": [{ "provider": "rp_t3_flaky", "model": "m", "retries": 2 }]
        }}
    })", {{"rp_t3_flaky", prov}});
    auto router = f.make_router();

    REQUIRE(collect(router) == "eventual-ok");
    REQUIRE(prov->call_count() == 3); // 2 failures + 1 success
}

TEST_CASE("RouterProvider: non-retryable auth error skips remaining retries immediately", "[router_provider]") {
    auto bad_auth  = std::make_shared<MockProvider>(99, false, "never");
    auto secondary = std::make_shared<MockProvider>(0,  true,  "backup-ok");

    RouterFixture f(R"({
        "enabled": true, "default_policy": "p",
        "policies": { "p": { "strategy": "fallback",
            "defaults": [
                { "provider": "rp_t4_badauth",   "model": "m1", "retries": 5 },
                { "provider": "rp_t4_secondary", "model": "m2", "retries": 0 }
            ]
        }}
    })", {{"rp_t4_badauth", bad_auth}, {"rp_t4_secondary", secondary}});
    auto router = f.make_router();

    REQUIRE(collect(router) == "backup-ok");
    // bad-auth called once (non-retryable skips retry loop)
    REQUIRE(bad_auth->call_count()  == 1);
    REQUIRE(secondary->call_count() == 1);
}

TEST_CASE("RouterProvider: all candidates fail emits error message", "[router_provider]") {
    auto p1 = std::make_shared<MockProvider>(99, true, "");
    auto p2 = std::make_shared<MockProvider>(99, true, "");

    RouterFixture f(R"({
        "enabled": true, "default_policy": "p",
        "policies": { "p": { "strategy": "fallback",
            "defaults": [
                { "provider": "rp_t5_p1", "model": "m1", "retries": 0 },
                { "provider": "rp_t5_p2", "model": "m2", "retries": 0 }
            ]
        }}
    })", {{"rp_t5_p1", p1}, {"rp_t5_p2", p2}});
    auto router = f.make_router();

    const auto result = collect(router);
    REQUIRE(result.starts_with("\n[Router error:"));
    REQUIRE(result.find("all candidates failed") != std::string::npos);
}

TEST_CASE("RouterProvider: retries exhausted then falls through to next candidate", "[router_provider]") {
    // prov1 always fails; retries=1 → called twice.  prov2 succeeds.
    auto prov1 = std::make_shared<MockProvider>(99, true, "never");
    auto prov2 = std::make_shared<MockProvider>(0,  true, "prov2-ok");

    RouterFixture f(R"({
        "enabled": true, "default_policy": "p",
        "policies": { "p": { "strategy": "fallback",
            "defaults": [
                { "provider": "rp_t6_p1", "model": "m1", "retries": 1 },
                { "provider": "rp_t6_p2", "model": "m2", "retries": 0 }
            ]
        }}
    })", {{"rp_t6_p1", prov1}, {"rp_t6_p2", prov2}});
    auto router = f.make_router();

    REQUIRE(collect(router) == "prov2-ok");
    REQUIRE(prov1->call_count() == 2); // 1 initial + 1 retry
    REQUIRE(prov2->call_count() == 1);
}

TEST_CASE("RouterProvider: last_route_summary reflects routed provider", "[router_provider]") {
    auto prov = std::make_shared<MockProvider>(0, true, "success");

    RouterFixture f(R"({
        "enabled": true, "default_policy": "p",
        "policies": { "p": { "strategy": "fallback",
            "defaults": [{ "provider": "rp_t7_myprov", "model": "mymodel", "retries": 0 }]
        }}
    })", {{"rp_t7_myprov", prov}});
    auto router = f.make_router();

    collect(router);
    const auto summary = router.last_route_summary();
    REQUIRE(summary.find("rp_t7_myprov") != std::string::npos);
}

TEST_CASE("RouterProvider: routed local providers remain non-billable", "[router_provider]") {
    auto local = std::make_shared<MockProvider>(0, true, "local-ok", false);

    RouterFixture f(R"({
        "enabled": true, "default_policy": "p",
        "policies": { "p": { "strategy": "fallback",
            "defaults": [{ "provider": "rp_t7_local", "model": "local-model", "retries": 0 }]
        }}
    })", {{"rp_t7_local", local}});
    auto router = f.make_router();

    REQUIRE(collect(router) == "local-ok");
    REQUIRE_FALSE(router.should_estimate_cost());
}

TEST_CASE("RouterProvider: three-provider chain - cost-effective fallback", "[router_provider]") {
    // Requesty's documented use-case: cheap → mid → expensive
    auto cheap    = std::make_shared<MockProvider>(99, true, "never");
    auto mid      = std::make_shared<MockProvider>(99, true, "never");
    auto expensive = std::make_shared<MockProvider>(0,  true, "expensive-ok");

    RouterFixture f(R"({
        "enabled": true, "default_policy": "p",
        "policies": { "p": { "strategy": "fallback",
            "defaults": [
                { "provider": "rp_t8_cheap",     "model": "cheap-mini", "retries": 0 },
                { "provider": "rp_t8_mid",        "model": "mid-model",  "retries": 0 },
                { "provider": "rp_t8_expensive",  "model": "exp-model",  "retries": 0 }
            ]
        }}
    })", {{"rp_t8_cheap", cheap}, {"rp_t8_mid", mid}, {"rp_t8_expensive", expensive}});
    auto router = f.make_router();

    REQUIRE(collect(router) == "expensive-ok");
    REQUIRE(cheap->call_count()    == 1);
    REQUIRE(mid->call_count()      == 1);
    REQUIRE(expensive->call_count() == 1);
}

TEST_CASE("RouterProvider: guardrails max_session_cost_usd skips remote and falls back to local",
          "[router_provider][guardrails]") {
    auto& budget = core::budget::BudgetTracker::get_instance();
    budget.reset_session();
    budget.record(TokenUsage{.prompt_tokens = 200000, .completion_tokens = 200000, .total_tokens = 400000},
                  "gpt-4o",
                  true);

    auto remote = std::make_shared<MockProvider>(0, true, "remote-ok", true, false);
    auto local  = std::make_shared<MockProvider>(0, true, "local-ok", false, true);

    RouterFixture f(R"({
        "enabled": true,
        "default_policy": "p",
        "guardrails": { "max_session_cost_usd": 1.0 },
        "policies": {
            "p": {
                "strategy": "fallback",
                "defaults": [
                    { "provider": "rp_guard_cost_remote", "model": "gpt-4o" },
                    { "provider": "rp_guard_cost_local",  "model": "qwen-local" }
                ]
            }
        }
    })", {{"rp_guard_cost_remote", remote}, {"rp_guard_cost_local", local}});
    auto router = f.make_router();

    REQUIRE(collect(router) == "local-ok");
    REQUIRE(remote->call_count() == 0);
    REQUIRE(local->call_count() == 1);
    REQUIRE_FALSE(router.should_estimate_cost());

    budget.reset_session();
}

TEST_CASE("RouterProvider: guardrails request reserve triggers fallback", "[router_provider][guardrails]") {
    auto remote = std::make_shared<MockProvider>(
        0,
        true,
        "remote-ok",
        true,
        false,
        make_rate_limit(100, 5, 0, 0));
    auto local  = std::make_shared<MockProvider>(0, true, "local-ok", false, true);

    RouterFixture f(R"({
        "enabled": true,
        "default_policy": "p",
        "guardrails": { "min_requests_remaining_ratio": 0.20 },
        "policies": {
            "p": {
                "strategy": "fallback",
                "defaults": [
                    { "provider": "rp_guard_req_remote", "model": "gpt-4o" },
                    { "provider": "rp_guard_req_local",  "model": "qwen-local" }
                ]
            }
        }
    })", {{"rp_guard_req_remote", remote}, {"rp_guard_req_local", local}});
    auto router = f.make_router();

    REQUIRE(collect(router) == "local-ok");
    REQUIRE(remote->call_count() == 0);
    REQUIRE(local->call_count() == 1);
    REQUIRE(router.last_guardrail_summary().find("rp_guard_req_remote") != std::string::npos);
}

TEST_CASE("RouterProvider: guardrails unified window reserve triggers fallback", "[router_provider][guardrails]") {
    auto remote = std::make_shared<MockProvider>(
        0,
        true,
        "remote-ok",
        true,
        false,
        make_rate_limit(0,
                        0,
                        0,
                        0,
                        {core::llm::protocols::UsageWindow{"5h", 0.85f},
                         core::llm::protocols::UsageWindow{"7d", 0.30f}}));
    auto local  = std::make_shared<MockProvider>(0, true, "local-ok", false, true);

    RouterFixture f(R"({
        "enabled": true,
        "default_policy": "p",
        "guardrails": { "min_window_remaining_ratio": 0.20 },
        "policies": {
            "p": {
                "strategy": "fallback",
                "defaults": [
                    { "provider": "rp_guard_window_remote", "model": "gpt-4o" },
                    { "provider": "rp_guard_window_local",  "model": "qwen-local" }
                ]
            }
        }
    })", {{"rp_guard_window_remote", remote}, {"rp_guard_window_local", local}});
    auto router = f.make_router();

    REQUIRE(collect(router) == "local-ok");
    REQUIRE(remote->call_count() == 0);
    REQUIRE(local->call_count() == 1);
}

TEST_CASE("RouterProvider: guardrails token reserve triggers fallback", "[router_provider][guardrails]") {
    auto remote = std::make_shared<MockProvider>(
        0,
        true,
        "remote-ok",
        true,
        false,
        make_rate_limit(0, 0, 100000, 5000));
    auto local  = std::make_shared<MockProvider>(0, true, "local-ok", false, true);

    RouterFixture f(R"({
        "enabled": true,
        "default_policy": "p",
        "guardrails": { "min_tokens_remaining_ratio": 0.20 },
        "policies": {
            "p": {
                "strategy": "fallback",
                "defaults": [
                    { "provider": "rp_guard_tok_remote", "model": "gpt-4o" },
                    { "provider": "rp_guard_tok_local",  "model": "qwen-local" }
                ]
            }
        }
    })", {{"rp_guard_tok_remote", remote}, {"rp_guard_tok_local", local}});
    auto router = f.make_router();

    REQUIRE(collect(router) == "local-ok");
    REQUIRE(remote->call_count() == 0);
    REQUIRE(local->call_count() == 1);
    REQUIRE(router.last_guardrail_summary().find("token reserve") != std::string::npos);
}

TEST_CASE("RouterProvider: guardrails rate-limited candidate is skipped before dispatch",
          "[router_provider][guardrails]") {
    auto remote = std::make_shared<MockProvider>(
        0,
        true,
        "remote-ok",
        true,
        false,
        make_rate_limit(100, 80, 100000, 70000, {}, true, 15));
    auto local  = std::make_shared<MockProvider>(0, true, "local-ok", false, true);

    RouterFixture f(R"({
        "enabled": true,
        "default_policy": "p",
        "guardrails": { "min_requests_remaining_ratio": 0.10 },
        "policies": {
            "p": {
                "strategy": "fallback",
                "defaults": [
                    { "provider": "rp_guard_rl_remote", "model": "gpt-4o" },
                    { "provider": "rp_guard_rl_local",  "model": "qwen-local" }
                ]
            }
        }
    })", {{"rp_guard_rl_remote", remote}, {"rp_guard_rl_local", local}});
    auto router = f.make_router();

    REQUIRE(collect(router) == "local-ok");
    REQUIRE(remote->call_count() == 0);
    REQUIRE(local->call_count() == 1);
    REQUIRE(router.last_guardrail_summary().find("retry_after=15s") != std::string::npos);
}

TEST_CASE("RouterProvider: local providers are exempt from guardrails by default",
          "[router_provider][guardrails]") {
    auto local = std::make_shared<MockProvider>(
        0,
        true,
        "local-ok",
        false,
        true,
        make_rate_limit(100, 1, 100000, 100, {{"5h", 0.99f}}, true, 30));
    auto remote = std::make_shared<MockProvider>(0, true, "remote-ok", true, false);

    RouterFixture f(R"({
        "enabled": true,
        "default_policy": "p",
        "guardrails": {
            "min_requests_remaining_ratio": 0.50,
            "min_tokens_remaining_ratio": 0.50,
            "min_window_remaining_ratio": 0.50
        },
        "policies": {
            "p": {
                "strategy": "fallback",
                "defaults": [
                    { "provider": "rp_guard_local_exempt", "model": "qwen-local" },
                    { "provider": "rp_guard_local_remote", "model": "gpt-4o" }
                ]
            }
        }
    })", {{"rp_guard_local_exempt", local}, {"rp_guard_local_remote", remote}});
    auto router = f.make_router();

    REQUIRE(collect(router) == "local-ok");
    REQUIRE(local->call_count() == 1);
    REQUIRE(remote->call_count() == 0);
    REQUIRE(router.last_guardrail_summary().empty());
}

TEST_CASE("RouterProvider: enforce_on_local applies guardrails to local providers",
          "[router_provider][guardrails]") {
    auto local = std::make_shared<MockProvider>(
        0,
        true,
        "local-ok",
        false,
        true,
        make_rate_limit(0, 0, 0, 0, {{"5h", 0.95f}}));
    auto remote = std::make_shared<MockProvider>(0, true, "remote-ok", true, false);

    RouterFixture f(R"({
        "enabled": true,
        "default_policy": "p",
        "guardrails": {
            "min_window_remaining_ratio": 0.10,
            "enforce_on_local": true
        },
        "policies": {
            "p": {
                "strategy": "fallback",
                "defaults": [
                    { "provider": "rp_guard_local_enforced", "model": "qwen-local" },
                    { "provider": "rp_guard_local_remote2", "model": "gpt-4o" }
                ]
            }
        }
    })", {{"rp_guard_local_enforced", local}, {"rp_guard_local_remote2", remote}});
    auto router = f.make_router();

    REQUIRE(collect(router) == "remote-ok");
    REQUIRE(local->call_count() == 0);
    REQUIRE(remote->call_count() == 1);
    REQUIRE(router.last_guardrail_summary().find("rp_guard_local_enforced") != std::string::npos);
}

TEST_CASE("RouterProvider: guardrails block all candidates with explicit error",
          "[router_provider][guardrails]") {
    auto remote = std::make_shared<MockProvider>(
        0,
        true,
        "remote-ok",
        true,
        false,
        make_rate_limit(100, 2, 0, 0));

    RouterFixture f(R"({
        "enabled": true,
        "default_policy": "p",
        "guardrails": { "min_requests_remaining_ratio": 0.25 },
        "policies": {
            "p": {
                "strategy": "fallback",
                "defaults": [
                    { "provider": "rp_guard_all_blocked", "model": "gpt-4o" }
                ]
            }
        }
    })", {{"rp_guard_all_blocked", remote}});
    auto router = f.make_router();

    const auto result = collect(router);
    REQUIRE(result.find("Guardrails blocked") != std::string::npos);
    REQUIRE(result.find("blocked by guardrails") != std::string::npos);
    REQUIRE(remote->call_count() == 0);
}

TEST_CASE("RouterProvider: forwards routed provider rate-limit snapshot for UI", "[router_provider][rate_limit]") {
    auto remote = std::make_shared<MockProvider>(
        0,
        true,
        "remote-ok",
        true,
        false,
        make_rate_limit(120, 60, 200000, 150000, {{"5h", 0.40f}}));

    RouterFixture f(R"({
        "enabled": true,
        "default_policy": "p",
        "policies": {
            "p": {
                "strategy": "fallback",
                "defaults": [
                    { "provider": "rp_ratelimit_remote", "model": "gpt-4o" }
                ]
            }
        }
    })", {{"rp_ratelimit_remote", remote}});
    auto router = f.make_router();

    REQUIRE(collect(router) == "remote-ok");
    const auto rate_limit = router.get_last_rate_limit_info();
    REQUIRE(rate_limit.requests_limit == 120);
    REQUIRE(rate_limit.requests_remaining == 60);
    REQUIRE(rate_limit.tokens_limit == 200000);
    REQUIRE(rate_limit.tokens_remaining == 150000);
    REQUIRE(rate_limit.usage_windows.size() == 1);
    REQUIRE(rate_limit.usage_windows[0].label == "5h");
}

TEST_CASE("RouterProvider: route summary includes guardrail fallback note on success",
          "[router_provider][guardrails]") {
    auto remote = std::make_shared<MockProvider>(
        0,
        true,
        "remote-ok",
        true,
        false,
        make_rate_limit(100, 1, 0, 0));
    auto local = std::make_shared<MockProvider>(0, true, "local-ok", false, true);

    RouterFixture f(R"({
        "enabled": true,
        "default_policy": "p",
        "guardrails": { "min_requests_remaining_ratio": 0.20 },
        "policies": {
            "p": {
                "strategy": "fallback",
                "defaults": [
                    { "provider": "rp_guard_summary_remote", "model": "gpt-4o" },
                    { "provider": "rp_guard_summary_local", "model": "qwen-local" }
                ]
            }
        }
    })", {{"rp_guard_summary_remote", remote}, {"rp_guard_summary_local", local}});
    auto router = f.make_router();

    REQUIRE(collect(router) == "local-ok");
    const std::string summary = router.last_route_summary();
    REQUIRE(summary.find("guardrail fallback") != std::string::npos);
    REQUIRE(summary.find("rp_guard_summary_remote") != std::string::npos);
}

TEST_CASE("RouterProvider: guardrail summary clears on later non-guardrail success",
          "[router_provider][guardrails]") {
    auto& budget = core::budget::BudgetTracker::get_instance();
    budget.reset_session();
    budget.record(TokenUsage{.prompt_tokens = 200000, .completion_tokens = 200000, .total_tokens = 400000},
                  "gpt-4o",
                  true);

    auto remote = std::make_shared<MockProvider>(0, true, "remote-ok", true, false);
    auto local  = std::make_shared<MockProvider>(0, true, "local-ok", false, true);

    RouterFixture f(R"({
        "enabled": true,
        "default_policy": "p",
        "guardrails": { "max_session_cost_usd": 1.0 },
        "policies": {
            "p": {
                "strategy": "fallback",
                "defaults": [
                    { "provider": "rp_guard_clear_remote", "model": "gpt-4o" },
                    { "provider": "rp_guard_clear_local",  "model": "qwen-local" }
                ]
            }
        }
    })", {{"rp_guard_clear_remote", remote}, {"rp_guard_clear_local", local}});
    auto router = f.make_router();

    REQUIRE(collect(router) == "local-ok");
    REQUIRE_FALSE(router.last_guardrail_summary().empty());

    budget.reset_session(); // remove spend pressure

    REQUIRE(collect(router) == "remote-ok");
    REQUIRE(router.last_guardrail_summary().empty());

    budget.reset_session();
}

// ─── Provider health + failover ───────────────────────────────────────────────

TEST_CASE("RouterProvider: terminal error chunk triggers fallback to next candidate",
          "[router_provider][failover]") {
    // HttpLLMProvider-based providers never throw; they end exhausted retries
    // with a terminal error chunk.  The router must treat that as a candidate
    // failure and fall back instead of reporting a dead turn.
    auto primary = std::make_shared<MockProvider>(99, true, "never", true, false,
                                                  core::llm::protocols::RateLimitInfo{},
                                                  FailureMode::ErrorChunk);
    auto secondary = std::make_shared<MockProvider>(0, true, "secondary-ok");

    RouterFixture f(R"({
        "enabled": true, "default_policy": "p",
        "policies": { "p": { "strategy": "fallback",
            "defaults": [
                { "provider": "rp_fo_chunk_primary",   "model": "m1", "retries": 0 },
                { "provider": "rp_fo_chunk_secondary", "model": "m2", "retries": 0 }
            ]
        }}
    })", {{"rp_fo_chunk_primary", primary}, {"rp_fo_chunk_secondary", secondary}});
    auto router = f.make_router();

    REQUIRE(collect(router) == "secondary-ok");
    REQUIRE(primary->call_count() == 1);
    REQUIRE(secondary->call_count() == 1);
}

TEST_CASE("RouterProvider: rate-limited candidate skips futile retries",
          "[router_provider][failover]") {
    // A hard 429 with retry_after=3600s must not be retried moments later by
    // the per-candidate backoff loop; the cooldown owns the timing.
    auto limited = std::make_shared<MockProvider>(
        99, true, "never", true, false,
        make_rate_limit(0, 0, 0, 0, {}, true, 3600));
    auto backup = std::make_shared<MockProvider>(0, true, "backup-ok");

    RouterFixture f(R"({
        "enabled": true, "default_policy": "p",
        "policies": { "p": { "strategy": "fallback",
            "defaults": [
                { "provider": "rp_fo_rl_limited", "model": "m1", "retries": 2 },
                { "provider": "rp_fo_rl_backup",  "model": "m2", "retries": 0 }
            ]
        }}
    })", {{"rp_fo_rl_limited", limited}, {"rp_fo_rl_backup", backup}});
    auto router = f.make_router();

    REQUIRE(collect(router) == "backup-ok");
    CHECK(limited->call_count() == 1); // one probe, no futile retries
    REQUIRE(backup->call_count() == 1);
}

TEST_CASE("RouterProvider: cooldown from a 429 persists across requests",
          "[router_provider][failover]") {
    auto primary = std::make_shared<MockProvider>(
        1, true, "primary-ok", true, false,
        make_rate_limit(0, 0, 0, 0, {}, true, 3600));
    auto secondary = std::make_shared<MockProvider>(0, true, "secondary-ok");

    RouterFixture f(R"({
        "enabled": true, "default_policy": "p",
        "policies": { "p": { "strategy": "fallback",
            "defaults": [
                { "provider": "rp_fo_persist_primary",   "model": "m1", "retries": 0 },
                { "provider": "rp_fo_persist_secondary", "model": "m2", "retries": 0 }
            ]
        }}
    })", {{"rp_fo_persist_primary", primary}, {"rp_fo_persist_secondary", secondary}});
    auto router = f.make_router();

    // First request: primary 429s once → cooldown → secondary serves.
    REQUIRE(collect(router) == "secondary-ok");
    REQUIRE(primary->call_count() == 1);

    // Second request: primary is still cooling down and is skipped entirely.
    REQUIRE(collect(router) == "secondary-ok");
    CHECK(primary->call_count() == 1);
    REQUIRE(secondary->call_count() == 2);
}

TEST_CASE("RouterProvider: exhaustion error lists provider cooldowns",
          "[router_provider][failover]") {
    auto p1 = std::make_shared<MockProvider>(
        99, true, "", true, false, make_rate_limit(0, 0, 0, 0, {}, true, 3600));
    auto p2 = std::make_shared<MockProvider>(
        99, true, "", true, false, make_rate_limit(0, 0, 0, 0, {}, true, 7200));

    RouterFixture f(R"({
        "enabled": true, "default_policy": "p",
        "policies": { "p": { "strategy": "fallback",
            "defaults": [
                { "provider": "rp_fo_note_a", "model": "m1", "retries": 0 },
                { "provider": "rp_fo_note_b", "model": "m2", "retries": 0 }
            ]
        }}
    })", {{"rp_fo_note_a", p1}, {"rp_fo_note_b", p2}});
    auto router = f.make_router();

    const auto result = collect(router);
    REQUIRE(result.starts_with("\n[Router error:"));
    REQUIRE(result.find("all candidates failed") != std::string::npos);
    REQUIRE(result.find("Provider cooldowns:") != std::string::npos);
    REQUIRE(result.find("rate limited") != std::string::npos);
}

TEST_CASE("RouterProvider: wait-on-exhaustion parks until reset then resumes",
          "[router_provider][failover]") {
    // Fails once with a 1-second rate limit, then recovers.  With the wait
    // policy enabled the turn parks ~1s and finishes without user action.
    auto primary = std::make_shared<MockProvider>(
        1, true, "recovered-ok", true, false,
        make_rate_limit(0, 0, 0, 0, {}, true, 1));

    RouterFixture f(R"({
        "enabled": true, "default_policy": "p",
        "failover": {
            "on_exhaustion": "wait",
            "max_wait_seconds": 15,
            "reset_margin_seconds": 0
        },
        "policies": { "p": { "strategy": "fallback",
            "defaults": [ { "provider": "rp_fo_wait_primary", "model": "m", "retries": 0 } ]
        }}
    })", {{"rp_fo_wait_primary", primary}});
    auto router = f.make_router();

    const auto result = collect(router);
    CHECK(result.find("[Failover]") != std::string::npos);
    CHECK(result.find("recovered-ok") != std::string::npos);
    REQUIRE(primary->call_count() == 2); // failed probe + post-reset retry
}

TEST_CASE("RouterProvider: wait budget exceeded fails with reset info",
          "[router_provider][failover]") {
    auto primary = std::make_shared<MockProvider>(
        99, true, "never", true, false,
        make_rate_limit(0, 0, 0, 0, {}, true, 3600));

    RouterFixture f(R"({
        "enabled": true, "default_policy": "p",
        "failover": {
            "on_exhaustion": "wait",
            "max_wait_seconds": 5,
            "reset_margin_seconds": 0
        },
        "policies": { "p": { "strategy": "fallback",
            "defaults": [ { "provider": "rp_fo_budget_primary", "model": "m", "retries": 0 } ]
        }}
    })", {{"rp_fo_budget_primary", primary}});
    auto router = f.make_router();

    const auto result = collect(router);
    REQUIRE(result.starts_with("\n[Router error:"));
    REQUIRE(result.find("wait budget") != std::string::npos);
    REQUIRE(primary->call_count() == 1);
}

TEST_CASE("RouterProvider: cancel aborts a wait-for-reset park",
          "[router_provider][failover]") {
    auto primary = std::make_shared<MockProvider>(
        99, true, "never", true, false,
        make_rate_limit(0, 0, 0, 0, {}, true, 3600));

    RouterFixture f(R"({
        "enabled": true, "default_policy": "p",
        "failover": { "on_exhaustion": "wait" },
        "policies": { "p": { "strategy": "fallback",
            "defaults": [ { "provider": "rp_fo_cancel_primary", "model": "m", "retries": 0 } ]
        }}
    })", {{"rp_fo_cancel_primary", primary}});
    auto router = f.make_router();

    std::thread canceller([&router] {
        std::this_thread::sleep_for(300ms);
        router.cancel();
    });

    std::string result;
    bool saw_error = false;
    ChatRequest req;
    Message msg;
    msg.role    = "user";
    msg.content = "test";
    req.messages.push_back(std::move(msg));
    const auto started_at = std::chrono::steady_clock::now();
    router.stream_response(req, [&](const StreamChunk& chunk) {
        result += chunk.content;
        saw_error = saw_error || chunk.is_error;
    });
    const auto elapsed = std::chrono::steady_clock::now() - started_at;
    canceller.join();

    CHECK(result.find("[Failover]") != std::string::npos); // parked visibly
    CHECK_FALSE(saw_error);                                 // cancelled, not failed
    CHECK(elapsed < 5s);
    REQUIRE(primary->call_count() == 1);
}

// ─── Prompt-cache affinity ───────────────────────────────────────────────────

TEST_CASE("Cached route ordering keeps a turn on one provider and a warm cache in use",
          "[router_provider][prompt-cache]") {
    using core::llm::routing::CacheAffinity;
    using core::llm::routing::prefer_cached_route;
    using namespace std::chrono_literals;
    const auto now = std::chrono::system_clock::now();
    const auto chain = [] {
        return std::vector<RouteDecision>{
            {.provider = "fast", .model = "f", .retries = 2},
            {.provider = "deep", .model = "d"},
        };
    };
    const auto order = [](const std::vector<RouteDecision>& routes) {
        std::string out;
        for (const auto& route : routes) out += route.provider + " ";
        return out;
    };

    SECTION("a warm cache listed by the rule goes first in a later turn") {
        auto routes = chain();
        prefer_cached_route(routes, {.provider = "deep", .model = "d", .turn = "t1",
                                     .last_used = now - 2min, .ttl = 5min}, "t2", now);
        CHECK(order(routes) == "deep fast ");
    }
    SECTION("an expired cache leaves a later turn to the rule") {
        auto routes = chain();
        prefer_cached_route(routes, {.provider = "deep", .model = "d", .turn = "t1",
                                     .last_used = now - 6min, .ttl = 5min}, "t2", now);
        CHECK(order(routes) == "fast deep ");
    }
    SECTION("a rule that no longer lists the warm route wins in a later turn") {
        auto routes = chain();
        prefer_cached_route(routes, {.provider = "other", .model = "o", .turn = "t1",
                                     .last_used = now - 1min, .ttl = 5min}, "t2", now);
        CHECK(order(routes) == "fast deep ");
    }
    SECTION("the same model on another provider is another cache") {
        auto routes = chain();
        prefer_cached_route(routes, {.provider = "deep", .model = "f", .turn = "t1",
                                     .last_used = now - 1min, .ttl = 5min}, "t2", now);
        CHECK(order(routes) == "fast deep ");
    }
    SECTION("within a turn the route is pinned even when the rule dropped it") {
        auto routes = chain();
        prefer_cached_route(routes, {.provider = "other", .model = "o", .turn = "t1",
                                     .last_used = now - 1h, .ttl = 0s}, "t1", now);
        CHECK(order(routes) == "other fast deep ");
        CHECK(routes.front().model == "o");
        CHECK(routes.front().retries == 2);  // a transient error is retried, not switched
    }
    SECTION("no turn id never counts as the same turn") {
        auto routes = chain();
        prefer_cached_route(routes, {.provider = "other", .model = "o",
                                     .last_used = now, .ttl = 0s}, "", now);
        CHECK(order(routes) == "fast deep ");
    }
}

TEST_CASE("RouterProvider: a turn stays on its provider when tool results change the matched rule",
          "[router_provider][prompt-cache]") {
    auto chat = std::make_shared<MockProvider>(0, true, "chat");
    auto tools = std::make_shared<MockProvider>(0, true, "tools");
    RouterFixture f(R"({
        "enabled": true, "default_policy": "p",
        "policies": { "p": { "strategy": "fallback",
            "defaults": [{ "provider": "rp_aff_chat", "model": "c" }],
            "rules": [{ "name": "tool-heavy", "priority": 10, "strategy": "fallback",
                "when": { "needs_tool_history": true },
                "candidates": [{ "provider": "rp_aff_tools", "model": "t" }] }]
        }}
    })", {{"rp_aff_chat", chat}, {"rp_aff_tools", tools}});
    auto router = f.make_router();

    const auto send = [&](std::string turn, bool with_tool_result) {
        ChatRequest request;
        request.conversation_scope = "conversation";
        request.transport_turn_id = std::move(turn);
        request.messages.push_back({.role = "user", .content = "do it"});
        if (with_tool_result) {
            request.messages.push_back({.role = "assistant", .tool_calls = {
                {.index = 0, .id = "c1", .function = {.name = "read", .arguments = "{}"}}}});
            request.messages.push_back({.role = "tool", .content = "{}", .tool_call_id = "c1"});
        }
        std::string text;
        router.stream_response(request, [&](const StreamChunk& chunk) { text += chunk.content; });
        return text;
    };

    // The first step matches no rule; its tool step would match tool-heavy.
    CHECK(send("turn-1", false) == "chat");
    CHECK(send("turn-1", true) == "chat");
    CHECK(tools->call_count() == 0);
    // A new turn with no warm cache to protect follows the rule again.
    CHECK(send("turn-2", true) == "tools");

    SECTION("a warm cache keeps the next turn where it is when the rule allows it") {
        // Same policy, but the chat provider bills a cache and is listed as a
        // tool-heavy fallback.
        auto cached = std::make_shared<MockProvider>(0, true, "cached");
        cached->cache_ttl = std::chrono::minutes{5};
        auto other = std::make_shared<MockProvider>(0, true, "other");
        RouterFixture g(R"({
            "enabled": true, "default_policy": "p",
            "policies": { "p": { "strategy": "fallback",
                "defaults": [{ "provider": "rp_aff_cached", "model": "c" }],
                "rules": [{ "name": "tool-heavy", "priority": 10, "strategy": "fallback",
                    "when": { "needs_tool_history": true },
                    "candidates": [{ "provider": "rp_aff_other", "model": "o" },
                                   { "provider": "rp_aff_cached", "model": "c" }] }]
            }}
        })", {{"rp_aff_cached", cached}, {"rp_aff_other", other}});
        auto warm_router = g.make_router();
        ChatRequest first;
        first.conversation_scope = "warm";
        first.transport_turn_id = "a";
        first.messages.push_back({.role = "user", .content = "start"});
        warm_router.stream_response(first, [](const StreamChunk&) {});
        auto next = first;
        next.transport_turn_id = "b";
        next.messages.push_back({.role = "tool", .content = "{}", .tool_call_id = "x"});
        std::string text;
        warm_router.stream_response(next, [&](const StreamChunk& chunk) { text += chunk.content; });
        CHECK(text == "cached");
        CHECK(other->call_count() == 0);
        // Clearing the conversation releases it.
        warm_router.reset_conversation_state();
        text.clear();
        warm_router.stream_response(next, [&](const StreamChunk& chunk) { text += chunk.content; });
        CHECK(text == "other");
    }
}

TEST_CASE("RouterProvider: smart routing judges the prompt, not the size of the conversation",
          "[router_provider][smart]") {
    auto fast = std::make_shared<MockProvider>(0, true, "fast");
    auto powerful = std::make_shared<MockProvider>(0, true, "powerful");
    RouterFixture f(R"({
        "enabled": true, "default_policy": "p",
        "policies": { "p": { "strategy": "smart",
            "defaults": [{ "provider": "rp_smart_powerful", "model": "p", "tier": "powerful" },
                         { "provider": "rp_smart_fast", "model": "f", "tier": "fast" }]
        }}
    })", {{"rp_smart_fast", fast}, {"rp_smart_powerful", powerful}});
    auto router = f.make_router();

    // A long agent session: a large system prompt, many turns, tool results.
    ChatRequest request;
    request.messages.push_back({.role = "system", .content = std::string(40'000, 's')});
    for (int turn = 0; turn < 12; ++turn) {
        request.messages.push_back({.role = "user", .content = "look at the parser"});
        request.messages.push_back({.role = "assistant", .tool_calls = {
            {.index = 0, .id = "c", .function = {.name = "read", .arguments = "{}"}}}});
        request.messages.push_back({.role = "tool", .content = std::string(8'000, 't'), .tool_call_id = "c"});
    }
    request.messages.push_back({.role = "user", .content = "ok, thanks"});

    std::string text;
    router.stream_response(request, [&](const StreamChunk& chunk) { text += chunk.content; });
    CHECK(text == "fast");
    CHECK(powerful->call_count() == 0);
}

// ─── Classifier model ─────────────────────────────────────────────────────────

namespace {

/// A classifier model: answers every request with @p answer, or, when told
/// to stall, waits until cancelled. A forkable one forks into itself, so a
/// test sees what the router does to the instance it owns.
class ClassifierMock final : public LLMProvider,
                             public std::enable_shared_from_this<ClassifierMock> {
public:
    explicit ClassifierMock(std::string answer, bool stall = false, bool forkable = false)
        : answer_(std::move(answer)), stall_(stall), forkable_(forkable) {}

    void stream_response(const ChatRequest& request,
                         std::function<void(const StreamChunk&)> callback) override {
        std::unique_lock lock(mutex_);
        requests_.push_back(request);
        asked_.notify_all();
        if (stall_) {
            cancelled_signal_.wait(lock, [&] { return cancels_ > 0; });
            lock.unlock();
            callback(StreamChunk::make_error("cancelled"));
            return;
        }
        lock.unlock();
        callback(StreamChunk::make_content(answer_));
        callback(StreamChunk::make_final());
    }

    void cancel() override {
        std::lock_guard lock(mutex_);
        ++cancels_;
        cancelled_signal_.notify_all();
    }

    [[nodiscard]] std::shared_ptr<LLMProvider> fork_for_parallel_request() const override {
        if (!forkable_) return {};
        return std::const_pointer_cast<ClassifierMock>(shared_from_this());
    }

    [[nodiscard]] std::vector<ChatRequest> requests() const {
        std::lock_guard lock(mutex_);
        return requests_;
    }

    [[nodiscard]] int cancels() const {
        std::lock_guard lock(mutex_);
        return cancels_;
    }

    void wait_until_asked() {
        std::unique_lock lock(mutex_);
        asked_.wait(lock, [&] { return !requests_.empty(); });
    }

private:
    std::string answer_;
    bool stall_;
    bool forkable_;
    mutable std::mutex mutex_;
    std::condition_variable cancelled_signal_;
    std::condition_variable asked_;
    int cancels_ = 0;
    std::vector<ChatRequest> requests_;
};

/// A policy with a powerful and a fast candidate, all named after @p prefix,
/// whose classifier model is "<prefix>_classifier".
std::string smart_policy_with_classifier(std::string_view prefix,
                                         std::string_view strategy = "smart",
                                         int timeout_ms = 10'000) {
    return std::format(R"({{
        "enabled": true, "default_policy": "p",
        "classifier": {{ "provider": "{0}_classifier", "model": "judge", "timeout_ms": {2},
                         "max_tokens": 8 }},
        "policies": {{ "p": {{ "strategy": "{1}", "defaults": [
            {{ "provider": "{0}_powerful", "model": "p", "tier": "powerful" }},
            {{ "provider": "{0}_fast", "model": "f", "tier": "fast" }} ] }} }}
    }})", prefix, strategy, timeout_ms);
}

// The keyword classifier rates this prompt Powerful.
constexpr std::string_view kHardLookingPrompt =
    "Design the architecture of a distributed system and do a root cause analysis";

} // namespace

TEST_CASE("RouterProvider: the classifier model picks the tier once per turn",
          "[router_provider][classifier]") {
    auto fast = std::make_shared<MockProvider>(0, true, "fast");
    auto powerful = std::make_shared<MockProvider>(0, true, "powerful");
    auto classifier = std::make_shared<ClassifierMock>("fast");
    ProviderManager::get_instance().register_provider("rp_cls_classifier", classifier);
    RouterFixture f(smart_policy_with_classifier("rp_cls"),
                    {{"rp_cls_fast", fast}, {"rp_cls_powerful", powerful}});
    auto router = f.make_router();

    ChatRequest request;
    request.conversation_scope = "conversation";
    request.transport_turn_id = "turn-1";
    request.messages.push_back({.role = "user", .content = "start"});
    request.messages.push_back({.role = "assistant", .content = "Plan: rename one variable."});
    request.messages.push_back({.role = "user", .content = std::string(kHardLookingPrompt)});
    const auto send = [&] {
        std::string text;
        router.stream_response(request, [&](const StreamChunk& chunk) { text += chunk.content; });
        return text;
    };

    CHECK(send() == "fast");
    CHECK(router.last_route_summary().find("rp_cls_classifier/judge: fast") != std::string::npos);
    // A tool step of the same turn does not ask again.
    request.messages.push_back({.role = "assistant", .tool_calls = {
        {.index = 0, .id = "c1", .function = {.name = "read", .arguments = "{}"}}}});
    request.messages.push_back({.role = "tool", .content = "{}", .tool_call_id = "c1"});
    CHECK(send() == "fast");

    const auto asked = classifier->requests();
    REQUIRE(asked.size() == 1);
    CHECK(asked[0].model == "judge");
    CHECK(asked[0].max_tokens == 8);
    const std::string& shown = asked[0].messages.back().content;
    CHECK(shown.find("Plan: rename one variable.") != std::string::npos);
    CHECK(shown.find(kHardLookingPrompt) != std::string::npos);

    // The next turn asks again.
    request.transport_turn_id = "turn-2";
    CHECK(send() == "fast");
    CHECK(classifier->requests().size() == 2);
}

TEST_CASE("RouterProvider: without a usable classifier answer the keyword classifier routes",
          "[router_provider][classifier]") {
    auto fast = std::make_shared<MockProvider>(0, true, "fast");
    auto powerful = std::make_shared<MockProvider>(0, true, "powerful");

    SECTION("the classifier answers the user instead of naming a tier") {
        auto classifier = std::make_shared<ClassifierMock>("Sure! Here is the design...");
        ProviderManager::get_instance().register_provider("rp_clsbad_classifier", classifier);
        RouterFixture f(smart_policy_with_classifier("rp_clsbad"),
                        {{"rp_clsbad_fast", fast}, {"rp_clsbad_powerful", powerful}});
        auto router = f.make_router();
        CHECK(collect(router, std::string(kHardLookingPrompt)) == "powerful");
        CHECK(classifier->requests().size() == 1);
    }

    SECTION("a classifier instance the router made is cancelled when it is too slow") {
        auto classifier = std::make_shared<ClassifierMock>("fast", /*stall=*/true, /*forkable=*/true);
        ProviderManager::get_instance().register_provider("rp_clsslow_classifier", classifier);
        RouterFixture f(smart_policy_with_classifier("rp_clsslow", "smart", 50),
                        {{"rp_clsslow_fast", fast}, {"rp_clsslow_powerful", powerful}});
        auto router = f.make_router();
        const auto started = std::chrono::steady_clock::now();
        CHECK(collect(router, std::string(kHardLookingPrompt)) == "powerful");
        CHECK(std::chrono::steady_clock::now() - started < std::chrono::seconds{5});
        CHECK(classifier->cancels() == 1);
    }

    SECTION("a shared classifier instance is never cancelled: others may be using it") {
        auto classifier = std::make_shared<ClassifierMock>("fast", /*stall=*/true);
        ProviderManager::get_instance().register_provider("rp_clsshared_classifier", classifier);
        RouterFixture f(smart_policy_with_classifier("rp_clsshared", "smart", 50),
                        {{"rp_clsshared_fast", fast}, {"rp_clsshared_powerful", powerful}});
        auto router = f.make_router();
        CHECK(collect(router, std::string(kHardLookingPrompt)) == "powerful");
        CHECK(classifier->cancels() == 0);
        classifier->cancel(); // let the abandoned request finish
    }

    SECTION("the policy never reads a tier, so the classifier is not asked") {
        auto classifier = std::make_shared<ClassifierMock>("fast");
        ProviderManager::get_instance().register_provider("rp_clsfb_classifier", classifier);
        RouterFixture f(smart_policy_with_classifier("rp_clsfb", "fallback"),
                        {{"rp_clsfb_fast", fast}, {"rp_clsfb_powerful", powerful}});
        auto router = f.make_router();
        CHECK(collect(router, "anything") == "powerful");
        CHECK(classifier->requests().empty());
    }
}

TEST_CASE("RouterProvider: a stop during classification ends the turn without a request",
          "[router_provider][classifier]") {
    auto fast = std::make_shared<MockProvider>(0, true, "fast");
    auto powerful = std::make_shared<MockProvider>(0, true, "powerful");
    auto classifier = std::make_shared<ClassifierMock>("fast", /*stall=*/true, /*forkable=*/true);
    ProviderManager::get_instance().register_provider("rp_clsstop_classifier", classifier);
    RouterFixture f(smart_policy_with_classifier("rp_clsstop", "smart", 30'000),
                    {{"rp_clsstop_fast", fast}, {"rp_clsstop_powerful", powerful}});
    auto router = f.make_router();

    std::string text;
    std::thread turn([&] { text = collect(router, "hello there"); });
    classifier->wait_until_asked();
    router.cancel();
    turn.join(); // well before the 30 s classifier timeout

    CHECK(text.empty());
    CHECK(fast->call_count() == 0);
    CHECK(powerful->call_count() == 0);
}

TEST_CASE("RouterProvider: a classifier named only by its provider asks that provider's model",
          "[router_provider][classifier]") {
    // The shape of a local llama.cpp classifier: a configured provider name,
    // no model, a small answer cap, and an instance that cannot be forked.
    auto fast = std::make_shared<MockProvider>(0, true, "fast");
    auto powerful = std::make_shared<MockProvider>(0, true, "powerful");
    auto local = std::make_shared<ClassifierMock>("fast");
    ProviderManager::get_instance().register_provider("rp_clslocal_qwen", local);
    RouterFixture f(R"({
        "enabled": true, "default_policy": "p",
        "classifier": { "provider": "rp_clslocal_qwen", "max_tokens": 8 },
        "policies": { "p": { "strategy": "smart", "defaults": [
            { "provider": "rp_clslocal_powerful", "model": "p", "tier": "powerful" },
            { "provider": "rp_clslocal_fast", "model": "f", "tier": "fast" } ] } }
    })", {{"rp_clslocal_fast", fast}, {"rp_clslocal_powerful", powerful}});
    f.default_models["rp_clslocal_qwen"] = "qwen2.5-coder-7b-instruct";
    auto router = f.make_router();

    CHECK(collect(router, std::string(kHardLookingPrompt)) == "fast");
    const auto asked = local->requests();
    REQUIRE(asked.size() == 1);
    CHECK(asked[0].model == "qwen2.5-coder-7b-instruct");
    CHECK(asked[0].max_tokens == 8);
    CHECK(router.last_route_summary().find("rp_clslocal_qwen/qwen2.5-coder-7b-instruct: fast")
          != std::string::npos);
}

// ─── Quota-aware ordering (prefer_remaining_quota) ───────────────────────────

namespace {

/// A subscription window @p used_fraction spent, resetting @p resets_in
/// from now.
core::llm::protocols::RateLimitInfo window_quota(float used_fraction,
                                                 std::chrono::seconds resets_in) {
    const auto resets = std::chrono::system_clock::now() + resets_in;
    return make_rate_limit(0, 0, 0, 0,
                           {{.label = "5h",
                             .utilization = used_fraction,
                             .resets_at = std::chrono::duration_cast<std::chrono::seconds>(
                                              resets.time_since_epoch())
                                              .count()}});
}

} // namespace

TEST_CASE("RouterProvider: prefer_remaining_quota tries the fullest provider first",
          "[router_provider][quota]") {
    auto spent = std::make_shared<MockProvider>(0, true, "spent-ok");
    auto full  = std::make_shared<MockProvider>(0, true, "full-ok");
    RouterFixture f(R"({
        "enabled": true, "default_policy": "p",
        "prefer_remaining_quota": true,
        "policies": { "p": { "strategy": "fallback",
            "defaults": [
                { "provider": "rp_quota1_spent", "model": "m", "retries": 0 },
                { "provider": "rp_quota1_full",  "model": "m", "retries": 0 }
            ]
        }}
    })", {{"rp_quota1_spent", spent}, {"rp_quota1_full", full}});

    // Prime the shared health registry the way observed headers would.
    auto health = std::make_shared<ProviderHealthRegistry>();
    const auto now = ProviderHealthRegistry::Clock::now();
    health->observe_rate_limit("rp_quota1_spent", window_quota(0.95f, std::chrono::hours(100)), now);
    health->observe_rate_limit("rp_quota1_full", window_quota(0.10f, std::chrono::hours(100)), now);
    RouterProvider router(ProviderManager::get_instance(), f.engine, f.default_models, false, health);

    REQUIRE(collect(router) == "full-ok");
    CHECK(full->call_count() == 1);
    CHECK(spent->call_count() == 0);
}

TEST_CASE("RouterProvider: without prefer_remaining_quota the policy order stands",
          "[router_provider][quota]") {
    auto spent = std::make_shared<MockProvider>(0, true, "spent-ok");
    auto full  = std::make_shared<MockProvider>(0, true, "full-ok");
    RouterFixture f(R"({
        "enabled": true, "default_policy": "p",
        "policies": { "p": { "strategy": "fallback",
            "defaults": [
                { "provider": "rp_quota2_spent", "model": "m", "retries": 0 },
                { "provider": "rp_quota2_full",  "model": "m", "retries": 0 }
            ]
        }}
    })", {{"rp_quota2_spent", spent}, {"rp_quota2_full", full}});

    auto health = std::make_shared<ProviderHealthRegistry>();
    const auto now = ProviderHealthRegistry::Clock::now();
    health->observe_rate_limit("rp_quota2_spent", window_quota(0.95f, std::chrono::hours(100)), now);
    health->observe_rate_limit("rp_quota2_full", window_quota(0.10f, std::chrono::hours(100)), now);
    RouterProvider router(ProviderManager::get_instance(), f.engine, f.default_models, false, health);

    REQUIRE(collect(router) == "spent-ok");
    CHECK(spent->call_count() == 1);
    CHECK(full->call_count() == 0);
}

TEST_CASE("RouterProvider: quota order follows the latest observed headers",
          "[router_provider][quota]") {
    // Each mock reports its own remaining quota on every success.
    auto spent = std::make_shared<MockProvider>(0, true, "spent-ok", true, false,
                                                window_quota(0.95f, std::chrono::hours(100)));
    auto full  = std::make_shared<MockProvider>(0, true, "full-ok", true, false,
                                                window_quota(0.10f, std::chrono::hours(100)));
    RouterFixture f(R"({
        "enabled": true, "default_policy": "p",
        "prefer_remaining_quota": true,
        "policies": { "p": { "strategy": "fallback",
            "defaults": [
                { "provider": "rp_quota3_full",  "model": "m", "retries": 0 },
                { "provider": "rp_quota3_spent", "model": "m", "retries": 0 }
            ]
        }}
    })", {{"rp_quota3_spent", spent}, {"rp_quota3_full", full}});
    auto health = std::make_shared<ProviderHealthRegistry>();
    // The spent provider reported once; the full one never did, so it goes
    // after it despite the policy order: unknown quota may be money.
    health->observe_success("rp_quota3_spent", window_quota(0.95f, std::chrono::hours(100)));
    RouterProvider router(ProviderManager::get_instance(), f.engine, f.default_models, false, health);
    REQUIRE(collect(router) == "spent-ok");

    // Once the full provider reports (here: primed as its headers would),
    // it drains first.
    health->observe_success("rp_quota3_full", window_quota(0.10f, std::chrono::hours(100)));
    REQUIRE(collect(router) == "full-ok");
    CHECK(spent->call_count() == 1);
    CHECK(full->call_count() == 1);
}

TEST_CASE("RouterProvider: a spend deadline orders by quota and keeps expiring leftovers first",
          "[router_provider][quota]") {
    auto weekly = std::make_shared<MockProvider>(0, true, "weekly-ok");
    auto expiring = std::make_shared<MockProvider>(0, true, "expiring-ok");
    RouterFixture f(R"({
        "enabled": true, "default_policy": "p",
        "policies": { "p": { "strategy": "fallback",
            "defaults": [
                { "provider": "rp_quota4_weekly",   "model": "m", "retries": 0 },
                { "provider": "rp_quota4_expiring", "model": "m", "retries": 0 }
            ]
        }}
    })", {{"rp_quota4_weekly", weekly}, {"rp_quota4_expiring", expiring}});
    auto health = std::make_shared<ProviderHealthRegistry>();
    const auto now = ProviderHealthRegistry::Clock::now();
    // More left on the weekly window, but the other one's leftover is lost
    // at its reset, which comes before the deadline.
    health->observe_rate_limit("rp_quota4_weekly", window_quota(0.10f, std::chrono::hours(100)), now);
    health->observe_rate_limit("rp_quota4_expiring", window_quota(0.60f, std::chrono::hours(2)), now);
    core::llm::routing::set_quota_spend_deadline(now + std::chrono::hours(6));
    RouterProvider router(ProviderManager::get_instance(), f.engine, f.default_models, false, health);
    const auto first = collect(router);
    core::llm::routing::set_quota_spend_deadline(std::nullopt);
    CHECK(first == "expiring-ok");

    // Without the deadline (and the opt-in), the policy order stands.
    REQUIRE(collect(router) == "weekly-ok");
}

TEST_CASE("RouterProvider: a spend deadline waits for a reset only when it comes before it",
          "[router_provider][quota]") {
    auto only = std::make_shared<MockProvider>(0, true, "only-ok");
    RouterFixture f(R"({
        "enabled": true, "default_policy": "p",
        "policies": { "p": { "strategy": "fallback",
            "defaults": [ { "provider": "rp_quota5_only", "model": "m", "retries": 0 } ]
        }}
    })", {{"rp_quota5_only", only}});
    auto health = std::make_shared<ProviderHealthRegistry>();
    const auto now = ProviderHealthRegistry::Clock::now();
    health->observe_rate_limit("rp_quota5_only", make_rate_limit(0, 0, 0, 0, {}, true, 3600), now);
    core::llm::routing::set_quota_spend_deadline(now + std::chrono::minutes(30));
    RouterProvider router(ProviderManager::get_instance(), f.engine, f.default_models, false, health);
    const auto text = collect(router);
    core::llm::routing::set_quota_spend_deadline(std::nullopt);
    CHECK(text.find("after the work deadline") != std::string::npos);
    CHECK(only->call_count() == 0);
}
