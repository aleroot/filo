#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>

#include "core/llm/routing/ModelTierClassifier.hpp"
#include "core/llm/routing/PolicyLoader.hpp"
#include "core/llm/routing/ResponseSpeed.hpp"
#include "core/llm/routing/RouterEngine.hpp"

#include <simdjson.h>

#include <chrono>
#include <string_view>
#include <unordered_set>
#include <utility>

namespace {

core::llm::routing::RouterConfig parse_router_from_json(const std::string& json) {
    simdjson::dom::parser parser;
    simdjson::dom::element doc = parser.parse(json);

    simdjson::dom::object router_obj;
    REQUIRE(doc.get(router_obj) == simdjson::SUCCESS);

    core::llm::routing::RouterConfig config;
    std::string error;
    REQUIRE(core::llm::routing::parse_router_config(router_obj, config, error));
    return config;
}

core::llm::ProviderDescriptorSet providers(
    std::initializer_list<std::string_view> names) {
    core::llm::ProviderDescriptorSet descriptors;
    for (const auto name : names) {
        descriptors.insert({std::string(name), false});
    }
    return descriptors;
}

core::llm::ProviderDescriptorSet providers_with_locality(
    std::initializer_list<std::pair<std::string_view, bool>> entries) {
    core::llm::ProviderDescriptorSet descriptors;
    for (const auto& [name, is_local] : entries) {
        descriptors.insert({std::string(name), is_local});
    }
    return descriptors;
}

/// A reply whose first output came after @p first_ms and that streamed
/// @p tokens output tokens until @p total_ms.
core::llm::routing::ResponseTiming reply(int first_ms, int total_ms, int tokens) {
    return {
        .first_output = std::chrono::milliseconds{first_ms},
        .total = std::chrono::milliseconds{total_ms},
        .output_tokens = tokens,
    };
}

} // namespace

// ─── Policy loader ────────────────────────────────────────────────────────────

TEST_CASE("Router policy loader parses reflected JSON schema", "[routing][config]") {
    const std::string json = R"({
        "enabled": true,
        "default_policy": "demo",
        "policies": {
            "demo": {
                "strategy": "load_balance",
                "defaults": [
                    { "provider": "alpha", "model": "alpha-fast", "weight": 90 },
                    { "provider": "beta",  "model": "beta-pro",  "weight": 10 }
                ],
                "rules": [
                    {
                        "name": "debug",
                        "priority": 5,
                        "strategy": "fallback",
                        "when": { "any_keywords": ["debug", "root cause"] },
                        "candidates": [
                            { "provider": "beta", "model": "beta-pro", "retries": 1 }
                        ]
                    }
                ]
            }
        }
    })";

    const auto config = parse_router_from_json(json);
    REQUIRE(config.enabled);
    REQUIRE(config.default_policy == "demo");
    REQUIRE(config.policies.contains("demo"));

    const auto& policy = config.policies.at("demo");
    REQUIRE(policy.defaults.size() == 2);
    REQUIRE(policy.defaults[0].provider == "alpha");
    REQUIRE(policy.rules.size() == 1);
    REQUIRE(policy.rules[0].when.any_keywords.size() == 2);
    REQUIRE(policy.rules[0].candidates[0].retries == 1);
}

TEST_CASE("Router policy loader accepts models alias for defaults", "[routing][config]") {
    const std::string json = R"({
        "enabled": true,
        "default_policy": "p",
        "policies": {
            "p": {
                "strategy": "fallback",
                "models": [
                    { "provider": "x", "model": "x-fast" }
                ]
            }
        }
    })";

    const auto config = parse_router_from_json(json);
    REQUIRE(config.policies.at("p").defaults.size() == 1);
    REQUIRE(config.policies.at("p").defaults[0].provider == "x");
}

TEST_CASE("Router policy loader parses tier pins and auto classifier config", "[routing][config]") {
    const std::string json = R"({
        "enabled": true,
        "default_policy": "smart",
        "auto_classifier": {
            "quality_bias": 0.9,
            "fast_token_threshold": 256,
            "powerful_token_threshold": 4096,
            "escalation_turn_threshold": 4
        },
        "policies": {
            "smart": {
                "strategy": "smart",
                "defaults": [
                    { "provider": "local", "model": "qwen-local", "tier": "FAST" },
                    { "provider": "remote", "model": "gpt-5.4", "tier": "powerful" }
                ]
            }
        }
    })";

    const auto config = parse_router_from_json(json);
    REQUIRE(config.auto_classifier.quality_bias == Catch::Approx(0.9));
    REQUIRE(config.auto_classifier.fast_token_threshold == 256);
    REQUIRE(config.auto_classifier.powerful_token_threshold == 4096);
    REQUIRE(config.auto_classifier.escalation_turn_threshold == 4);
    REQUIRE(config.has_auto_classifier_overrides);

    const auto& defaults = config.policies.at("smart").defaults;
    REQUIRE(defaults.size() == 2);
    REQUIRE(defaults[0].tier == "fast");
    REQUIRE(defaults[1].tier == "powerful");
}

TEST_CASE("Router policy loader parses structural scoring config", "[routing][config]") {
    const std::string json = R"({
        "enabled": true,
        "default_policy": "smart",
        "scoring": {
            "mode": "structural",
            "weights": {
                "word_count": 4.0,
                "reasoning_term_count": 5.0,
                "constraint_term_count": 2.0
            }
        },
        "policies": {
            "smart": {
                "strategy": "smart",
                "defaults": [
                    { "provider": "local", "model": "local-fast", "tier": "fast" },
                    { "provider": "remote", "model": "remote-power", "tier": "powerful" }
                ]
            }
        }
    })";

    const auto config = parse_router_from_json(json);
    REQUIRE_FALSE(config.has_auto_classifier_overrides);
    REQUIRE(config.has_scoring_overrides);
    REQUIRE(config.auto_classifier.scoring.mode == core::llm::routing::ComplexityScoringMode::StructuralOnly);
    REQUIRE(config.auto_classifier.scoring.weights[
        static_cast<std::size_t>(core::llm::routing::ComplexityFeature::WordCount)] == Catch::Approx(4.0));
    REQUIRE(config.auto_classifier.scoring.weights[
        static_cast<std::size_t>(core::llm::routing::ComplexityFeature::ReasoningTermCount)] == Catch::Approx(5.0));
    REQUIRE(config.auto_classifier.scoring.weights[
        static_cast<std::size_t>(core::llm::routing::ComplexityFeature::ConstraintTermCount)] == Catch::Approx(2.0));
}

TEST_CASE("merge_router_config overlays policies and toggles enabled", "[routing][config]") {
    using namespace core::llm::routing;

    RouterConfig base;
    base.enabled = false;
    base.default_policy = "base-policy";
    PolicyDefinition base_pol;
    base_pol.name = "base-policy";
    base.policies["base-policy"] = std::move(base_pol);

    RouterConfig overlay;
    overlay.enabled = true;
    overlay.has_enabled_override = true;
    overlay.default_policy = "new-policy";
    PolicyDefinition new_pol;
    new_pol.name = "new-policy";
    overlay.policies["new-policy"] = std::move(new_pol);

    merge_router_config(base, overlay);

    REQUIRE(base.enabled);
    REQUIRE(base.default_policy == "new-policy");
    REQUIRE(base.policies.contains("base-policy")); // original kept
    REQUIRE(base.policies.contains("new-policy"));  // new one added
}

TEST_CASE("A router layer that does not mention enabled keeps the base setting", "[routing][config]") {
    using namespace core::llm::routing;

    // How ConfigManager reads a user layer: parsed on an empty config, then
    // merged onto the built-in one.
    const auto layer = [](const std::string& json) {
        simdjson::dom::parser parser;
        simdjson::dom::element doc = parser.parse(json);
        simdjson::dom::object router_obj;
        REQUIRE(doc.get(router_obj) == simdjson::SUCCESS);
        RouterConfig overlay;
        std::string error;
        REQUIRE(parse_router_config(router_obj, overlay, error, RouterConfig{}));
        return overlay;
    };
    const std::string policy = R"("policies": { "mine": { "defaults": [{ "provider": "x" }] } })";

    RouterConfig base = make_default_router_config();
    merge_router_config(base, layer("{ \"default_policy\": \"mine\", " + policy + " }"));
    CHECK(base.enabled);
    CHECK(base.default_policy == "mine");

    merge_router_config(base, layer("{ \"enabled\": false }"));
    CHECK_FALSE(base.enabled);
}

TEST_CASE("merge_router_config overlays auto classifier only when explicitly configured", "[routing][config]") {
    auto base = parse_router_from_json(R"({
        "enabled": true,
        "default_policy": "base",
        "auto_classifier": { "quality_bias": 0.2 },
        "policies": {
            "base": { "strategy": "fallback", "defaults": [{ "provider": "a", "model": "a" }] }
        }
    })");

    const auto overlay_without_classifier = parse_router_from_json(R"({
        "enabled": true,
        "default_policy": "base",
        "policies": {
            "base": { "strategy": "fallback", "defaults": [{ "provider": "b", "model": "b" }] }
        }
    })");
    merge_router_config(base, overlay_without_classifier);
    REQUIRE(base.auto_classifier.quality_bias == Catch::Approx(0.2));

    const auto overlay_with_classifier = parse_router_from_json(R"({
        "enabled": true,
        "default_policy": "base",
        "auto_classifier": { "quality_bias": 0.75 },
        "policies": {
            "base": { "strategy": "fallback", "defaults": [{ "provider": "b", "model": "b" }] }
        }
    })");
    merge_router_config(base, overlay_with_classifier);
    REQUIRE(base.auto_classifier.quality_bias == Catch::Approx(0.75));
}

TEST_CASE("merge_router_config overlays scoring without resetting classifier settings", "[routing][config]") {
    auto base = parse_router_from_json(R"({
        "enabled": true,
        "default_policy": "base",
        "auto_classifier": {
            "quality_bias": 0.2,
            "fast_token_threshold": 123,
            "powerful_token_threshold": 456,
            "escalation_turn_threshold": 3
        },
        "policies": {
            "base": { "strategy": "fallback", "defaults": [{ "provider": "a", "model": "a" }] }
        }
    })");

    const auto overlay = parse_router_from_json(R"({
        "enabled": true,
        "default_policy": "base",
        "scoring": {
            "mode": "structural",
            "weights": {
                "word_count": 4.0
            }
        },
        "policies": {
            "base": { "strategy": "fallback", "defaults": [{ "provider": "b", "model": "b" }] }
        }
    })");

    merge_router_config(base, overlay);

    REQUIRE(base.auto_classifier.quality_bias == Catch::Approx(0.2));
    REQUIRE(base.auto_classifier.fast_token_threshold == 123);
    REQUIRE(base.auto_classifier.powerful_token_threshold == 456);
    REQUIRE(base.auto_classifier.escalation_turn_threshold == 3);
    REQUIRE(base.auto_classifier.scoring.mode == core::llm::routing::ComplexityScoringMode::StructuralOnly);
    REQUIRE(base.auto_classifier.scoring.weights[
        static_cast<std::size_t>(core::llm::routing::ComplexityFeature::WordCount)] == Catch::Approx(4.0));
}

TEST_CASE("Router policy loader parses guardrails and clamps ratios", "[routing][config]") {
    const std::string json = R"({
        "enabled": true,
        "default_policy": "p",
        "guardrails": {
            "max_session_cost_usd": 2.5,
            "min_requests_remaining_ratio": 0.20,
            "min_tokens_remaining_ratio": -1.0,
            "min_window_remaining_ratio": 1.25,
            "enforce_on_local": true
        },
        "policies": {
            "p": {
                "strategy": "fallback",
                "defaults": [{ "provider": "x", "model": "x" }]
            }
        }
    })";

    const auto config = parse_router_from_json(json);
    REQUIRE(config.guardrails.has_value());
    REQUIRE(config.guardrails->max_session_cost_usd == Catch::Approx(2.5));
    REQUIRE(config.guardrails->min_requests_remaining_ratio == Catch::Approx(0.20f));
    REQUIRE(config.guardrails->min_tokens_remaining_ratio == Catch::Approx(0.0f));
    REQUIRE(config.guardrails->min_window_remaining_ratio == Catch::Approx(1.0f));
    REQUIRE(config.guardrails->enforce_on_local);
}

TEST_CASE("merge_router_config preserves guardrails when overlay omits them", "[routing][config]") {
    using namespace core::llm::routing;

    RouterConfig base;
    base.enabled = true;
    base.default_policy = "base";
    base.guardrails = RouterGuardrails{
        .max_session_cost_usd = 3.0,
        .min_requests_remaining_ratio = 0.10f,
    };
    PolicyDefinition base_pol;
    base_pol.name = "base";
    base.policies["base"] = std::move(base_pol);

    RouterConfig overlay;
    overlay.enabled = true;
    overlay.default_policy = "base";
    PolicyDefinition overlay_pol;
    overlay_pol.name = "base";
    overlay.policies["base"] = std::move(overlay_pol);

    merge_router_config(base, overlay);

    REQUIRE(base.guardrails.has_value());
    REQUIRE(base.guardrails->max_session_cost_usd == Catch::Approx(3.0));
    REQUIRE(base.guardrails->min_requests_remaining_ratio == Catch::Approx(0.10f));
}

TEST_CASE("Router policy loader accepts spend_limits alias for guardrails", "[routing][config]") {
    const std::string json = R"({
        "enabled": true,
        "default_policy": "p",
        "spend_limits": {
            "max_session_cost_usd": 4.2,
            "min_tokens_remaining_ratio": 0.15
        },
        "policies": {
            "p": {
                "strategy": "fallback",
                "defaults": [{ "provider": "x", "model": "x" }]
            }
        }
    })";

    const auto config = parse_router_from_json(json);
    REQUIRE(config.guardrails.has_value());
    REQUIRE(config.guardrails->max_session_cost_usd == Catch::Approx(4.2));
    REQUIRE(config.guardrails->min_tokens_remaining_ratio == Catch::Approx(0.15f));
}

TEST_CASE("Router policy loader accepts limits alias for guardrails", "[routing][config]") {
    const std::string json = R"({
        "enabled": true,
        "default_policy": "p",
        "limits": {
            "min_window_remaining_ratio": 0.25
        },
        "policies": {
            "p": {
                "strategy": "fallback",
                "defaults": [{ "provider": "x", "model": "x" }]
            }
        }
    })";

    const auto config = parse_router_from_json(json);
    REQUIRE(config.guardrails.has_value());
    REQUIRE(config.guardrails->min_window_remaining_ratio == Catch::Approx(0.25f));
}

TEST_CASE("make_default_router_config returns valid smart-code policy", "[routing][config]") {
    using namespace core::llm::routing;
    const auto config = make_default_router_config();
    REQUIRE(config.enabled);
    REQUIRE(config.default_policy == "smart-code");
    REQUIRE(config.policies.contains("smart-code"));
    const auto& policy = config.policies.at("smart-code");
    REQUIRE(!policy.defaults.empty());
    REQUIRE(!policy.rules.empty());
}

TEST_CASE("RouterEngine exposes configured guardrails", "[routing][engine]") {
    auto config = parse_router_from_json(R"({
        "enabled": true,
        "default_policy": "p",
        "guardrails": {
            "max_session_cost_usd": 2.0,
            "min_requests_remaining_ratio": 0.20
        },
        "policies": {
            "p": {
                "strategy": "fallback",
                "defaults": [{ "provider": "fast", "model": "fast-model" }]
            }
        }
    })");

    core::llm::routing::RouterEngine engine(
        std::move(config),
        providers({"fast"}));

    const auto guardrails = engine.guardrails();
    REQUIRE(guardrails.has_value());
    REQUIRE(guardrails->max_session_cost_usd == Catch::Approx(2.0));
    REQUIRE(guardrails->min_requests_remaining_ratio == Catch::Approx(0.20f));
}

// ─── Rule conditions ──────────────────────────────────────────────────────────

TEST_CASE("Router engine applies rule matching before defaults", "[routing][engine]") {
    const std::string json = R"({
        "enabled": true,
        "default_policy": "smart",
        "policies": {
            "smart": {
                "strategy": "load_balance",
                "defaults": [
                    { "provider": "fast", "model": "fast-model", "weight": 1 }
                ],
                "rules": [
                    {
                        "name": "deep-debug",
                        "priority": 10,
                        "strategy": "fallback",
                        "when": { "any_keywords": ["debug", "trace"] },
                        "candidates": [
                            { "provider": "pro", "model": "pro-model" }
                        ]
                    }
                ]
            }
        }
    })";

    auto config = parse_router_from_json(json);
    core::llm::routing::RouterEngine engine(
        std::move(config),
        providers({"fast", "pro"}));

    const auto deep = engine.route({
        .prompt = "Please debug this failing integration trace",
        .has_tool_messages = false,
    });
    REQUIRE(deep.provider == "pro");
    REQUIRE(deep.rule == "deep-debug");

    const auto simple = engine.route({
        .prompt = "Format this json",
        .has_tool_messages = false,
    });
    REQUIRE(simple.provider == "fast");
}

TEST_CASE("Rule condition: all_keywords requires every keyword to be present", "[routing][engine]") {
    const std::string json = R"({
        "enabled": true,
        "default_policy": "p",
        "policies": {
            "p": {
                "strategy": "fallback",
                "defaults": [{ "provider": "default", "model": "default-model" }],
                "rules": [
                    {
                        "name": "both",
                        "priority": 10,
                        "strategy": "fallback",
                        "when": { "all_keywords": ["migrate", "postgres"] },
                        "candidates": [{ "provider": "specialist", "model": "spec-model" }]
                    }
                ]
            }
        }
    })";

    auto config = parse_router_from_json(json);
    core::llm::routing::RouterEngine engine(
        std::move(config),
        providers({"default", "specialist"}));

    // Only one keyword present → default
    const auto r1 = engine.route({.prompt = "how do I migrate this code?", .has_tool_messages = false});
    REQUIRE(r1.provider == "default");

    // Both keywords present → specialist
    const auto r2 = engine.route({.prompt = "migrate the postgres database schema", .has_tool_messages = false});
    REQUIRE(r2.provider == "specialist");
}

TEST_CASE("Rule condition: needs_tool_history matches only when tool messages present", "[routing][engine]") {
    const std::string json = R"({
        "enabled": true,
        "default_policy": "p",
        "policies": {
            "p": {
                "strategy": "fallback",
                "defaults": [{ "provider": "default", "model": "default-model" }],
                "rules": [
                    {
                        "name": "tool-mode",
                        "priority": 10,
                        "strategy": "fallback",
                        "when": { "needs_tool_history": true },
                        "candidates": [{ "provider": "tool-specialist", "model": "ts-model" }]
                    }
                ]
            }
        }
    })";

    auto config = parse_router_from_json(json);
    core::llm::routing::RouterEngine engine(
        std::move(config),
        providers({"default", "tool-specialist"}));

    const auto no_tools = engine.route({.prompt = "hello world", .has_tool_messages = false});
    REQUIRE(no_tools.provider == "default");

    const auto with_tools = engine.route({.prompt = "hello world", .has_tool_messages = true});
    REQUIRE(with_tools.provider == "tool-specialist");
}

TEST_CASE("Rule condition: min_prompt_chars triggers on long prompts", "[routing][engine]") {
    const std::string json = R"({
        "enabled": true,
        "default_policy": "p",
        "policies": {
            "p": {
                "strategy": "fallback",
                "defaults": [{ "provider": "fast", "model": "fast-model" }],
                "rules": [
                    {
                        "name": "long",
                        "priority": 10,
                        "strategy": "fallback",
                        "when": { "min_prompt_chars": 50 },
                        "candidates": [{ "provider": "powerful", "model": "pow-model" }]
                    }
                ]
            }
        }
    })";

    auto config = parse_router_from_json(json);
    core::llm::routing::RouterEngine engine(
        std::move(config),
        providers({"fast", "powerful"}));

    const auto short_p = engine.route({.prompt = "short", .has_tool_messages = false});
    REQUIRE(short_p.provider == "fast");

    const std::string long_prompt(60, 'x');
    const auto long_p = engine.route({.prompt = long_prompt, .has_tool_messages = false});
    REQUIRE(long_p.provider == "powerful");
}

TEST_CASE("Rule condition: max_prompt_chars triggers on short prompts", "[routing][engine]") {
    const std::string json = R"({
        "enabled": true,
        "default_policy": "p",
        "policies": {
            "p": {
                "strategy": "fallback",
                "defaults": [{ "provider": "default", "model": "default-model" }],
                "rules": [
                    {
                        "name": "quick",
                        "priority": 10,
                        "strategy": "fallback",
                        "when": { "max_prompt_chars": 20 },
                        "candidates": [{ "provider": "nano", "model": "nano-model" }]
                    }
                ]
            }
        }
    })";

    auto config = parse_router_from_json(json);
    core::llm::routing::RouterEngine engine(
        std::move(config),
        providers({"default", "nano"}));

    const auto short_p = engine.route({.prompt = "hi", .has_tool_messages = false});
    REQUIRE(short_p.provider == "nano");

    const std::string long_prompt(30, 'x');
    const auto long_p = engine.route({.prompt = long_prompt, .has_tool_messages = false});
    REQUIRE(long_p.provider == "default");
}

TEST_CASE("Rule priority: lower number wins when multiple rules match", "[routing][engine]") {
    const std::string json = R"({
        "enabled": true,
        "default_policy": "p",
        "policies": {
            "p": {
                "strategy": "fallback",
                "defaults": [{ "provider": "default", "model": "default-model" }],
                "rules": [
                    {
                        "name": "low-priority",
                        "priority": 50,
                        "strategy": "fallback",
                        "when": { "any_keywords": ["code"] },
                        "candidates": [{ "provider": "code-generic", "model": "cg-model" }]
                    },
                    {
                        "name": "high-priority",
                        "priority": 5,
                        "strategy": "fallback",
                        "when": { "any_keywords": ["code"] },
                        "candidates": [{ "provider": "code-specialist", "model": "cs-model" }]
                    }
                ]
            }
        }
    })";

    auto config = parse_router_from_json(json);
    core::llm::routing::RouterEngine engine(
        std::move(config),
        providers({"default", "code-generic", "code-specialist"}));

    const auto r = engine.route({.prompt = "write some code", .has_tool_messages = false});
    REQUIRE(r.provider == "code-specialist");
    REQUIRE(r.rule == "high-priority");
}

// ─── Strategy tests ───────────────────────────────────────────────────────────

TEST_CASE("Router load_balance decisions are deterministic per prompt", "[routing][engine]") {
    const std::string json = R"({
        "enabled": true,
        "default_policy": "dist",
        "policies": {
            "dist": {
                "strategy": "load_balance",
                "defaults": [
                    { "provider": "a", "model": "a-fast", "weight": 70 },
                    { "provider": "b", "model": "b-fast", "weight": 30 }
                ]
            }
        }
    })";

    auto config = parse_router_from_json(json);
    core::llm::routing::RouterEngine engine(
        std::move(config),
        providers({"a", "b"}));

    const auto r1 = engine.route({.prompt = "small task", .has_tool_messages = false});
    const auto r2 = engine.route({.prompt = "small task", .has_tool_messages = false});
    REQUIRE(r1.provider == r2.provider);
    REQUIRE(r1.model == r2.model);
}

TEST_CASE("Router latency strategy prefers lower-latency candidate", "[routing][engine]") {
    const std::string json = R"({
        "enabled": true,
        "default_policy": "lat",
        "policies": {
            "lat": {
                "strategy": "latency",
                "defaults": [
                    { "provider": "slow", "model": "slow-model" },
                    { "provider": "fast", "model": "fast-model" }
                ]
            }
        }
    })";

    auto config = parse_router_from_json(json);
    core::llm::routing::RouterEngine engine(
        std::move(config),
        providers({"slow", "fast"}));

    engine.record_response({.policy = "lat", .provider = "slow", .model = "slow-model"}, reply(80, 2080, 100));
    engine.record_response({.policy = "lat", .provider = "fast", .model = "fast-model"}, reply(40, 1040, 100));

    const auto decision = engine.route({.prompt = "quick check", .has_tool_messages = false});
    REQUIRE(decision.provider == "fast");
}

TEST_CASE("Router latency strategy does not mistake a long reply for a slow provider", "[routing][engine][speed]") {
    const std::string json = R"({
        "enabled": true,
        "default_policy": "lat",
        "policies": {
            "lat": {
                "strategy": "latency",
                "defaults": [
                    { "provider": "slow", "model": "slow-model" },
                    { "provider": "fast", "model": "fast-model" }
                ]
            }
        }
    })";

    core::llm::routing::RouterEngine engine(
        parse_router_from_json(json),
        providers({"slow", "fast"}));

    // "fast" waits less and writes twice as fast, but its last reply was a
    // long patch (41s); "slow" last answered with a short tool call (2.8s).
    engine.record_response({.policy = "lat", .provider = "fast", .model = "fast-model"},
                           reply(600, 600 + 2000 * 20, 2000));
    engine.record_response({.policy = "lat", .provider = "slow", .model = "slow-model"},
                           reply(800, 800 + 50 * 40, 50));

    const auto decision = engine.route({.prompt = "quick check", .has_tool_messages = false});
    REQUIRE(decision.provider == "fast");
    REQUIRE(decision.reason.find("predicted for a typical reply") != std::string::npos);
}

TEST_CASE("ResponseSpeed predicts a typical reply from first output and generation rate", "[routing][speed]") {
    using core::llm::routing::ResponseSpeed;

    ResponseSpeed speed;
    speed.observe(reply(100, 1100, 100)); // 10 ms per token after 100 ms

    REQUIRE(speed.predicted_ms() == Catch::Approx(100.0 + ResponseSpeed::kTypicalOutputTokens * 10.0));
}

TEST_CASE("ResponseSpeed has no prediction until a rate was streamed", "[routing][speed]") {
    using core::llm::routing::ResponseSpeed;

    SECTION("the provider reported no output tokens") {
        ResponseSpeed speed;
        speed.observe(reply(100, 1100, 0));
        REQUIRE_FALSE(speed.predicted_ms().has_value());
    }
    SECTION("the reply arrived in one piece") {
        ResponseSpeed speed;
        speed.observe(reply(900, 900, 300));
        REQUIRE_FALSE(speed.predicted_ms().has_value());
    }
    SECTION("the request took no measurable time") {
        ResponseSpeed speed;
        speed.observe(reply(0, 0, 300));
        REQUIRE_FALSE(speed.predicted_ms().has_value());
    }
}

TEST_CASE("ResponseSpeed weighs its rate by tokens, so a burst barely moves it", "[routing][speed]") {
    using core::llm::routing::ResponseSpeed;

    ResponseSpeed speed;
    speed.observe(reply(0, 2000 * 20, 2000)); // 20 ms per token
    speed.observe(reply(0, 10, 40));          // a tool call flushed in one burst

    // Averaging per-reply rates would report ~15 ms per token.
    const double ms_per_token = *speed.predicted_ms() / ResponseSpeed::kTypicalOutputTokens;
    REQUIRE(ms_per_token == Catch::Approx(20.0).epsilon(0.01));
}

TEST_CASE("Router smart strategy: complex prompt routes to quality model", "[routing][engine]") {
    const std::string json = R"({
        "enabled": true,
        "default_policy": "sm",
        "policies": {
            "sm": {
                "strategy": "smart",
                "defaults": [
                    { "provider": "nano", "model": "nano-mini-fast" },
                    { "provider": "pro",  "model": "pro-reasoning" }
                ]
            }
        }
    })";

    auto config = parse_router_from_json(json);
    core::llm::routing::RouterEngine engine(
        std::move(config),
        providers({"nano", "pro"}));

    // Long prompt with complexity keywords → should pick "pro-reasoning" (high quality score)
    const std::string complex_prompt =
        "Please do a full architecture review and root cause analysis of the production "
        "incident affecting our multi-region database migration. We need a detailed reasoning "
        "chain covering each component, the cascading failures, and a remediation design.";

    const auto r = engine.route({.prompt = complex_prompt, .has_tool_messages = true});
    REQUIRE(r.provider == "pro");
}

TEST_CASE("Router smart strategy: simple prompt routes to fast model via latency", "[routing][engine]") {
    const std::string json = R"({
        "enabled": true,
        "default_policy": "sm",
        "policies": {
            "sm": {
                "strategy": "smart",
                "defaults": [
                    { "provider": "nano", "model": "nano-mini" },
                    { "provider": "pro",  "model": "pro-reasoning" }
                ]
            }
        }
    })";

    auto config = parse_router_from_json(json);
    core::llm::routing::RouterEngine engine(
        std::move(config),
        providers({"nano", "pro"}));

    // Seed latency: nano is faster
    engine.record_response({.policy = "sm", .provider = "nano", .model = "nano-mini"}, reply(40, 840, 100));
    engine.record_response({.policy = "sm", .provider = "pro",  .model = "pro-reasoning"}, reply(400, 4400, 100));

    // Short, simple prompt → iterative path → picks lowest latency
    const auto r = engine.route({.prompt = "rename this variable", .has_tool_messages = false});
    REQUIRE(r.provider == "nano");
}

TEST_CASE("Router smart strategy: fast-tier prompts prefer local candidates", "[routing][engine]") {
    const std::string json = R"({
        "enabled": true,
        "default_policy": "sm",
        "policies": {
            "sm": {
                "strategy": "smart",
                "defaults": [
                    { "provider": "local",  "model": "qwen-local" },
                    { "provider": "remote", "model": "gpt-5.4" }
                ]
            }
        }
    })";

    auto config = parse_router_from_json(json);
    core::llm::routing::RouterEngine engine(
        std::move(config),
        providers_with_locality({{"local", true}, {"remote", false}}));

    // Even if remote has better measured latency, fast-tier requests should stay local.
    engine.record_response({.policy = "sm", .provider = "local",  .model = "qwen-local"}, reply(200, 4200, 100));
    engine.record_response({.policy = "sm", .provider = "remote", .model = "gpt-5.4"}, reply(30, 530, 100));

    const auto decision = engine.route({.prompt = "hi", .has_tool_messages = false});
    REQUIRE(decision.provider == "local");
    REQUIRE(decision.reason.find("local-first") != std::string::npos);
}

// ─── Unavailable providers ────────────────────────────────────────────────────

TEST_CASE("Router skips unavailable candidates and falls back to next", "[routing][engine]") {
    const std::string json = R"({
        "enabled": true,
        "default_policy": "p",
        "policies": {
            "p": {
                "strategy": "fallback",
                "defaults": [
                    { "provider": "unavailable", "model": "u-model" },
                    { "provider": "available",   "model": "a-model" }
                ]
            }
        }
    })";

    auto config = parse_router_from_json(json);
    // Only "available" is registered
    core::llm::routing::RouterEngine engine(
        std::move(config),
        providers({"available"}));

    const auto r = engine.route({.prompt = "do something", .has_tool_messages = false});
    REQUIRE(r.provider == "available");
}

// ─── Policy switching ─────────────────────────────────────────────────────────

TEST_CASE("set_active_policy switches routing behaviour", "[routing][engine]") {
    const std::string json = R"({
        "enabled": true,
        "default_policy": "alpha-policy",
        "policies": {
            "alpha-policy": {
                "strategy": "fallback",
                "defaults": [{ "provider": "alpha", "model": "alpha-model" }]
            },
            "beta-policy": {
                "strategy": "fallback",
                "defaults": [{ "provider": "beta", "model": "beta-model" }]
            }
        }
    })";

    auto config = parse_router_from_json(json);
    core::llm::routing::RouterEngine engine(
        std::move(config),
        providers({"alpha", "beta"}));

    REQUIRE(engine.active_policy() == "alpha-policy");
    auto r1 = engine.route({.prompt = "task", .has_tool_messages = false});
    REQUIRE(r1.provider == "alpha");

    REQUIRE(engine.set_active_policy("beta-policy"));
    REQUIRE(engine.active_policy() == "beta-policy");
    auto r2 = engine.route({.prompt = "task", .has_tool_messages = false});
    REQUIRE(r2.provider == "beta");

    REQUIRE_FALSE(engine.set_active_policy("non-existent-policy"));
    REQUIRE(engine.active_policy() == "beta-policy"); // unchanged
}

TEST_CASE("forked router policy is isolated from its source", "[routing][engine][threads]") {
    const std::string json = R"({
        "enabled": true,
        "default_policy": "alpha-policy",
        "policies": {
            "alpha-policy": {
                "strategy": "fallback",
                "defaults": [{ "provider": "alpha", "model": "alpha-model" }]
            },
            "beta-policy": {
                "strategy": "fallback",
                "defaults": [{ "provider": "beta", "model": "beta-model" }]
            }
        }
    })";

    auto config = parse_router_from_json(json);
    core::llm::routing::RouterEngine source(
        std::move(config), providers({"alpha", "beta"}));
    auto fork = source.fork();

    REQUIRE(fork);
    REQUIRE(fork->set_active_policy("beta-policy"));
    CHECK(source.active_policy() == "alpha-policy");
    CHECK(fork->active_policy() == "beta-policy");
    CHECK(source.route({.prompt = "task"}).provider == "alpha");
    CHECK(fork->route({.prompt = "task"}).provider == "beta");
}

// ─── route_chain ──────────────────────────────────────────────────────────────

TEST_CASE("route_chain returns all candidates in fallback order", "[routing][chain]") {
    const std::string json = R"({
        "enabled": true,
        "default_policy": "p",
        "policies": {
            "p": {
                "strategy": "fallback",
                "defaults": [
                    { "provider": "primary",   "model": "p-model",   "retries": 2 },
                    { "provider": "secondary", "model": "s-model",   "retries": 1 },
                    { "provider": "tertiary",  "model": "t-model",   "retries": 0 }
                ]
            }
        }
    })";

    auto config = parse_router_from_json(json);
    core::llm::routing::RouterEngine engine(
        std::move(config),
        providers({"primary", "secondary", "tertiary"}));

    const auto chain = engine.route_chain({.prompt = "any task", .has_tool_messages = false});
    REQUIRE(chain.size() == 3);
    REQUIRE(chain[0].provider == "primary");
    REQUIRE(chain[0].retries  == 2);
    REQUIRE(chain[1].provider == "secondary");
    REQUIRE(chain[1].retries  == 1);
    REQUIRE(chain[2].provider == "tertiary");
    REQUIRE(chain[2].retries  == 0);
}

TEST_CASE("route_chain: selected candidate is first, rest are fallback tail", "[routing][chain]") {
    const std::string json = R"({
        "enabled": true,
        "default_policy": "p",
        "policies": {
            "p": {
                "strategy": "latency",
                "defaults": [
                    { "provider": "slow",   "model": "slow-model" },
                    { "provider": "medium", "model": "med-model"  },
                    { "provider": "fast",   "model": "fast-model" }
                ]
            }
        }
    })";

    auto config = parse_router_from_json(json);
    core::llm::routing::RouterEngine engine(
        std::move(config),
        providers({"slow", "medium", "fast"}));

    engine.record_response({.policy = "p", .provider = "slow",   .model = "slow-model"}, reply(200, 5200, 100));
    engine.record_response({.policy = "p", .provider = "medium", .model = "med-model"},  reply(100, 2100, 100));
    engine.record_response({.policy = "p", .provider = "fast",   .model = "fast-model"}, reply(50, 1050, 100));

    const auto chain = engine.route_chain({.prompt = "any", .has_tool_messages = false});
    REQUIRE(!chain.empty());
    // The latency winner should be first
    REQUIRE(chain[0].provider == "fast");
    // All three should appear in the chain
    REQUIRE(chain.size() == 3);
}

TEST_CASE("route_chain: policy defaults appended after rule candidates", "[routing][chain]") {
    const std::string json = R"({
        "enabled": true,
        "default_policy": "p",
        "policies": {
            "p": {
                "strategy": "fallback",
                "defaults": [{ "provider": "default-prov", "model": "d-model" }],
                "rules": [
                    {
                        "name": "keyword-rule",
                        "priority": 10,
                        "strategy": "fallback",
                        "when": { "any_keywords": ["special"] },
                        "candidates": [{ "provider": "specialist", "model": "spec-model" }]
                    }
                ]
            }
        }
    })";

    auto config = parse_router_from_json(json);
    core::llm::routing::RouterEngine engine(
        std::move(config),
        providers({"specialist", "default-prov"}));

    const auto chain = engine.route_chain({.prompt = "do something special", .has_tool_messages = false});
    // chain[0] = specialist (matched rule), chain[1] = default-prov (last-resort default)
    REQUIRE(chain.size() == 2);
    REQUIRE(chain[0].provider == "specialist");
    REQUIRE(chain[1].provider == "default-prov");
}

TEST_CASE("route_chain: retries field propagated from candidate config", "[routing][chain]") {
    const std::string json = R"({
        "enabled": true,
        "default_policy": "p",
        "policies": {
            "p": {
                "strategy": "fallback",
                "defaults": [
                    { "provider": "a", "model": "a-model", "retries": 3 },
                    { "provider": "b", "model": "b-model", "retries": 0 }
                ]
            }
        }
    })";

    auto config = parse_router_from_json(json);
    core::llm::routing::RouterEngine engine(
        std::move(config),
        providers({"a", "b"}));

    const auto chain = engine.route_chain({.prompt = "task", .has_tool_messages = false});
    REQUIRE(chain.size() == 2);
    REQUIRE(chain[0].retries == 3);
    REQUIRE(chain[1].retries == 0);
}

TEST_CASE("route_chain: empty when no providers available", "[routing][chain]") {
    const std::string json = R"({
        "enabled": true,
        "default_policy": "p",
        "policies": {
            "p": {
                "strategy": "fallback",
                "defaults": [{ "provider": "ghost", "model": "ghost-model" }]
            }
        }
    })";

    auto config = parse_router_from_json(json);
    // "ghost" is not registered
    core::llm::routing::RouterEngine engine(
        std::move(config),
        providers({"some-other-provider"}));

    const auto chain = engine.route_chain({.prompt = "task", .has_tool_messages = false});
    REQUIRE(chain.empty());
}

// ─── Failover config ──────────────────────────────────────────────────────────

TEST_CASE("Router policy loader parses failover config", "[routing][config]") {
    const std::string json = R"({
        "enabled": true,
        "default_policy": "p",
        "policies": { "p": { "defaults": [{ "provider": "x" }] } },
        "failover": {
            "on_exhaustion": "wait",
            "max_wait_seconds": 1200,
            "reset_margin_seconds": 30
        }
    })";
    const auto config = parse_router_from_json(json);
    REQUIRE(config.has_failover_overrides);
    REQUIRE(config.failover.wait_on_exhaustion);
    CHECK(config.failover.max_wait_seconds == 1200);
    CHECK(config.failover.reset_margin_seconds == 30);
}

TEST_CASE("Router policy loader failover defaults", "[routing][config]") {
    const auto config = parse_router_from_json(R"({
        "enabled": false,
        "policies": { "p": { "defaults": [{ "provider": "x" }] } }
    })");
    CHECK_FALSE(config.has_failover_overrides);
    CHECK_FALSE(config.failover.wait_on_exhaustion); // opt-in
    CHECK(config.failover.max_wait_seconds == 0);    // unlimited when waiting
    CHECK(config.failover.reset_margin_seconds == 60);
}

TEST_CASE("Router policy loader rejects invalid failover values", "[routing][config]") {
    const std::string json = R"({
        "enabled": true,
        "default_policy": "p",
        "policies": { "p": { "defaults": [{ "provider": "x" }] } },
        "failover": { "on_exhaustion": "explode" }
    })";
    simdjson::dom::parser parser;
    simdjson::dom::element doc = parser.parse(json);
    simdjson::dom::object router_obj;
    REQUIRE(doc.get(router_obj) == simdjson::SUCCESS);

    core::llm::routing::RouterConfig config;
    std::string error;
    CHECK_FALSE(core::llm::routing::parse_router_config(router_obj, config, error));
    CHECK(error.find("on_exhaustion") != std::string::npos);
}

TEST_CASE("Router policy loader clamps failover durations", "[routing][config]") {
    const auto config = parse_router_from_json(R"({
        "enabled": false,
        "failover": {
            "on_exhaustion": "wait",
            "max_wait_seconds": -5,
            "reset_margin_seconds": 99999
        }
    })");
    REQUIRE(config.failover.wait_on_exhaustion);
    CHECK(config.failover.max_wait_seconds == 0);
    CHECK(config.failover.reset_margin_seconds == 3600);
}

TEST_CASE("merge_router_config preserves failover when overlay omits it", "[routing][config]") {
    auto base = parse_router_from_json(R"({
        "enabled": true,
        "default_policy": "p",
        "policies": { "p": { "defaults": [{ "provider": "x" }] } },
        "failover": { "on_exhaustion": "wait", "max_wait_seconds": 600 }
    })");
    auto overlay = parse_router_from_json(R"({
        "enabled": false,
        "failover": {}
    })");
    REQUIRE(overlay.has_failover_overrides); // section present but empty

    merge_router_config(base, overlay);
    // An explicitly present-but-empty failover resets to defaults...
    CHECK(base.failover.wait_on_exhaustion == false);

    // ...while a missing section leaves the base policy untouched.
    auto base2 = parse_router_from_json(R"({
        "enabled": true,
        "policies": { "p": { "defaults": [{ "provider": "x" }] } },
        "failover": { "on_exhaustion": "wait", "max_wait_seconds": 600 }
    })");
    auto overlay2 = parse_router_from_json(R"({ "enabled": false })");
    CHECK_FALSE(overlay2.has_failover_overrides);

    merge_router_config(base2, overlay2);
    CHECK(base2.failover.wait_on_exhaustion);
    CHECK(base2.failover.max_wait_seconds == 600);
}

TEST_CASE("Router policy loader parses prefer_remaining_quota", "[routing][config]") {
    const auto config = parse_router_from_json(R"({
        "enabled": true,
        "default_policy": "p",
        "policies": { "p": { "defaults": [{ "provider": "x" }] } },
        "prefer_remaining_quota": true
    })");
    CHECK(config.prefer_remaining_quota);
    CHECK(config.has_prefer_remaining_quota_override);

    const auto defaults = parse_router_from_json(R"({
        "enabled": false,
        "policies": { "p": { "defaults": [{ "provider": "x" }] } }
    })");
    CHECK_FALSE(defaults.prefer_remaining_quota); // opt-in
    CHECK_FALSE(defaults.has_prefer_remaining_quota_override);
}

TEST_CASE("merge_router_config preserves prefer_remaining_quota when overlay omits it", "[routing][config]") {
    auto base = parse_router_from_json(R"({
        "enabled": true,
        "policies": { "p": { "defaults": [{ "provider": "x" }] } },
        "prefer_remaining_quota": true
    })");
    auto overlay = parse_router_from_json(R"({ "enabled": false })");
    merge_router_config(base, overlay);
    CHECK(base.prefer_remaining_quota);

    // An explicit value overrides, in either direction.
    auto overlay2 = parse_router_from_json(R"({ "prefer_remaining_quota": false })");
    merge_router_config(base, overlay2);
    CHECK_FALSE(base.prefer_remaining_quota);
}

// ─── Classifier model ─────────────────────────────────────────────────────────

namespace {

/// The error parse_router_config reports for @p classifier_json, or empty.
std::string classifier_config_error(const std::string& classifier_json) {
    const std::string json = R"({ "enabled": true, "default_policy": "p",
        "policies": { "p": { "defaults": [{ "provider": "x" }] } },
        "classifier": )" + classifier_json + "}";
    simdjson::dom::parser parser;
    simdjson::dom::element doc = parser.parse(json);
    simdjson::dom::object router_obj;
    REQUIRE(doc.get(router_obj) == simdjson::SUCCESS);
    core::llm::routing::RouterConfig config;
    std::string error;
    if (core::llm::routing::parse_router_config(router_obj, config, error)) return {};
    return error;
}

} // namespace

TEST_CASE("Router policy loader reads the classifier model", "[routing][config][classifier]") {
    const auto config = parse_router_from_json(R"({
        "enabled": true, "default_policy": "p",
        "policies": { "p": { "defaults": [{ "provider": "x" }] } },
        "classifier": { "provider": "openai", "model": "gpt-6-luna", "timeout_ms": 4000 }
    })");
    REQUIRE(config.classifier.has_value());
    CHECK(config.classifier->provider == "openai");
    CHECK(config.classifier->model == "gpt-6-luna");
    CHECK(config.classifier->timeout == std::chrono::milliseconds{4000});
    CHECK_FALSE(config.classifier->max_tokens.has_value());

    // A local model: its configured provider name, a cap on the answer.
    const auto local = parse_router_from_json(R"({
        "enabled": true, "default_policy": "p",
        "policies": { "p": { "defaults": [{ "provider": "x" }] } },
        "classifier": { "provider": "local-qwen", "max_tokens": 8 }
    })");
    REQUIRE(local.classifier.has_value());
    CHECK(local.classifier->model.empty());
    CHECK(local.classifier->max_tokens == 8);
    CHECK(classifier_config_error(R"({ "provider": "p", "max_tokens": 0 })").find("max_tokens") != std::string::npos);

    CHECK(classifier_config_error(R"({ "model": "m" })").find("'provider' is required") != std::string::npos);
    CHECK(classifier_config_error(R"({ "provider": "router" })").find("cannot classify for itself") != std::string::npos);
    CHECK(classifier_config_error(R"({ "provider": "p", "timeout_ms": 0 })").find("timeout_ms") != std::string::npos);
    CHECK(classifier_config_error(R"({ "provider": "p", "modle": "m" })").find("unknown field 'modle'") != std::string::npos);
    CHECK(classifier_config_error(R"("openai")").find("must be an object") != std::string::npos);
}

TEST_CASE("merge_router_config keeps the classifier unless the overlay sets one", "[routing][config][classifier]") {
    core::llm::routing::RouterConfig base;
    base.classifier = core::llm::routing::ModelClassifierConfig{.provider = "openai"};
    core::llm::routing::merge_router_config(base, core::llm::routing::RouterConfig{});
    REQUIRE(base.classifier.has_value());
    CHECK(base.classifier->provider == "openai");

    core::llm::routing::RouterConfig overlay;
    overlay.classifier = core::llm::routing::ModelClassifierConfig{.provider = "claude"};
    core::llm::routing::merge_router_config(base, overlay);
    CHECK(base.classifier->provider == "claude");
}

TEST_CASE("A classifier answer routes only when it is exactly one tier", "[routing][classifier]") {
    using core::llm::routing::parse_tier_answer;
    using core::llm::routing::Tier;

    CHECK(parse_tier_answer("powerful") == Tier::Powerful);
    CHECK(parse_tier_answer(" Fast.\n") == Tier::Fast);
    CHECK(parse_tier_answer("**`balanced`**") == Tier::Balanced);
    // Recorded: the model answered the user's message instead.
    CHECK_FALSE(parse_tier_answer("yes. for apple/xcode-specific questions, try the forums").has_value());
    CHECK_FALSE(parse_tier_answer("fast or balanced").has_value());
    CHECK_FALSE(parse_tier_answer("").has_value());
}

TEST_CASE("The classifier request shows the prompt and the reply it answers, bounded", "[routing][classifier]") {
    const auto request = core::llm::routing::tier_classification_request(
        "ok, proceed", std::string(5000, 'x') + "Plan: refactor the router.");
    REQUIRE(request.messages.size() == 2);
    CHECK(request.messages[0].role == "system");
    const std::string& user = request.messages[1].content;
    CHECK(user.find("Plan: refactor the router.") != std::string::npos);
    CHECK(user.find("User message:\nok, proceed") != std::string::npos);
    CHECK(user.size() < 2000); // only the end of the previous reply

    // A cut never splits a character: three-byte euro signs against a
    // 4000-byte cap, which a plain byte cut would end one byte into a sign.
    std::string euros;
    for (int i = 0; i < 2000; ++i) euros += "\xE2\x82\xAC";
    const auto bounded = core::llm::routing::tier_classification_request(euros, "");
    const std::string& text = bounded.messages[1].content;
    const std::string body = text.substr(text.find('\n') + 1);
    CHECK(body.size() == 3999);
    CHECK(static_cast<unsigned char>(body.back()) == 0xAC);
}

TEST_CASE("The smart strategy follows the classifier model's tier", "[routing][engine][classifier]") {
    core::llm::routing::RouterEngine engine(
        parse_router_from_json(R"({
            "enabled": true, "default_policy": "sm",
            "policies": { "sm": { "strategy": "smart", "defaults": [
                { "provider": "big", "model": "big-model", "tier": "powerful" },
                { "provider": "small", "model": "small-model", "tier": "fast" } ] } }
        })"),
        providers({"big", "small"}));

    // The keyword classifier rates this prompt Powerful.
    const std::string prompt = "Design the architecture of a distributed system and do a root cause analysis";
    CHECK(engine.route({.prompt = prompt}).provider == "big");

    const auto decision = engine.route({
        .prompt = prompt,
        .classified = core::llm::routing::ClassifiedTier{
            .tier = core::llm::routing::Tier::Fast, .by = "openai/gpt-6-luna"},
    });
    CHECK(decision.provider == "small");
    CHECK(decision.reason.find("openai/gpt-6-luna: fast") != std::string::npos);
}
