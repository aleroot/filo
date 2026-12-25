#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>

#include "core/llm/ModelRegistry.hpp"
#include "core/llm/ClaudeModelTraits.hpp"
#include "core/llm/HttpLLMProvider.hpp"
#include "core/llm/protocols/OpenAIProtocol.hpp"
#include "core/auth/ApiKeyCredentialSource.hpp"

#include <algorithm>
#include <atomic>
#include <memory>
#include <optional>
#include <thread>
#include <vector>

using namespace core::llm;

// =============================================================================
// Phase 1: Basic Registry Tests (Backward Compatibility)
// =============================================================================

TEST_CASE("ModelRegistry - Legacy API returns correct context sizes for known models", "[llm][registry]") {
    // Kimi (via new registry)
    REQUIRE(get_max_context_size("kimi-k3") == 1048576);
    REQUIRE(get_max_context_size("k3") == 1048576);
    REQUIRE(get_max_context_size("k3-256k") == 262144);
    // Moonshot prices the whole K2 series at a 262,144-token window; the
    // "256K" in its model guide is that same figure rounded.
    REQUIRE(get_max_context_size("kimi-k3.1-pro") == 1048576);
    REQUIRE(get_max_context_size("kimi-k3.1-pro-highspeed") == 1048576);
    REQUIRE(get_max_context_size("kimi-k2.7-code") == 262144);
    REQUIRE(get_max_context_size("kimi-k2.6") == 262144);
    REQUIRE(get_max_context_size("kimi-k2.5") == 262144);
    REQUIRE(get_max_context_size("kimi-for-coding") == 262144);
    
    // Anthropic (via new registry)
    REQUIRE(get_max_context_size("claude-fable-5") == 1000000);
    REQUIRE(get_max_context_size("claude-sonnet-5") == 1000000);
    REQUIRE(get_max_context_size("claude-haiku-4-5") == 200000);
    REQUIRE(get_max_context_size("fable") == 1000000);
    REQUIRE(get_max_context_size("sonnet") == 1000000);
    REQUIRE(get_max_context_size("haiku") == 1000000);
    REQUIRE(get_max_context_size("claude-sonnet-4-6[1m]") == 1000000);
    REQUIRE(get_max_context_size("sonnet[1m]") == 1000000);
    REQUIRE(get_max_context_size("opus") == 1000000);
    
    // OpenAI (via new registry)
    REQUIRE(get_max_context_size("gpt-5.6-sol") == 1050000);
    REQUIRE(get_max_context_size("gpt-6.2-sol") == 500000);
    REQUIRE(get_max_context_size("gpt-6.2") == 500000);
    REQUIRE(get_max_context_size("gpt-6.2-astra") == 272000);
    // A dated snapshot is not a curated id. Astra's prefix precedes the
    // generation, and the generation precedes the 272k GPT-6 fallback.
    REQUIRE(get_max_context_size("gpt-6.2-sol-2026-11-17") == 500000);
    REQUIRE(get_max_context_size("gpt-6.2-astra-2026-11-17") == 272000);
    REQUIRE(get_max_context_size("gpt-5.6") == 1050000);
    REQUIRE(get_max_context_size("gpt-5.6-terra") == 1050000);
    REQUIRE(get_max_context_size("gpt-5.6-luna") == 1050000);
    REQUIRE(get_max_context_size("gpt-5") == 400000);
    REQUIRE(get_max_context_size("gpt-5.4") == 200000);
    REQUIRE(get_max_context_size("gpt-4o") == 128000);
    REQUIRE(get_max_context_size("gpt-4o-mini") == 128000);
    REQUIRE(get_max_context_size("o1") == 200000);
    REQUIRE(get_max_context_size("o3-mini") == 200000);
    
    // Gemini (via new registry)
    REQUIRE(get_max_context_size("gemini-3.1-pro-preview") == 1048576);
    REQUIRE(get_max_context_size("gemini-3-flash-preview") == 1048576);
    REQUIRE(get_max_context_size("gemini-2.5-pro") == 1048576);
    REQUIRE(get_max_context_size("gemini-2.5-flash-lite") == 1048576);
    REQUIRE(get_max_context_size("gemini-2.0-flash") == 1048576);
    REQUIRE(get_max_context_size("gemini-1.5-pro") == 2097152);
    
    // Grok (via new registry + aliases)
    REQUIRE(get_max_context_size("grok-4.7") == 500000);
    REQUIRE(get_max_context_size("grok-4-7") == 500000);
    REQUIRE(get_max_context_size("grok-4.6") == 500000);
    REQUIRE(get_max_context_size("grok-4.5") == 500000);
    REQUIRE(get_max_context_size("grok-4.3") == 1000000);
    REQUIRE(get_max_context_size("grok-code-fast-1") == 256000);
    REQUIRE(get_max_context_size("grok-build-0.1") == 256000);
    REQUIRE(get_max_context_size("grok-4.20") == 1000000);
    REQUIRE(get_max_context_size("grok-1") == 128000);

    // Mistral (via new registry)
    REQUIRE(get_max_context_size("mistral-large-4-0") == 1048576);
    REQUIRE(get_max_context_size("mistral-vibe-cli-latest") == 262144);
    REQUIRE(get_max_context_size("mistral-medium-3.5") == 262144);
    REQUIRE(get_max_context_size("mistral-medium-latest") == 262144);
    REQUIRE(get_max_context_size("mistral-small-latest") == 256000);
    REQUIRE(get_max_context_size("mistral-large-latest") == 256000);
    REQUIRE(get_max_context_size("codestral-latest") == 128000);

    // Local (via new registry)
    REQUIRE(get_max_context_size("llama-3.3-70b") == 128000);
    REQUIRE(get_max_context_size("mistral-large") == 256000);
}

TEST_CASE("ModelRegistry - Legacy API returns 0 for unknown models", "[llm][registry]") {
    REQUIRE(get_max_context_size("unknown-model-xyz") == 0);
    REQUIRE(get_max_context_size("") == 0);
}

// =============================================================================
// Phase 1: New Instance-Based Registry Tests
// =============================================================================

TEST_CASE("ModelRegistry::instance - singleton returns same instance", "[llm][registry]") {
    auto& reg1 = ModelRegistry::instance();
    auto& reg2 = ModelRegistry::instance();
    REQUIRE(&reg1 == &reg2);
}

TEST_CASE("ModelRegistry::instance - auto-loads defaults", "[llm][registry]") {
    auto& registry = ModelRegistry::instance();
    REQUIRE(registry.size() > 0);
    
    // Check some known models were loaded
    REQUIRE(registry.has_model("gpt-5.6-sol"));
    REQUIRE(registry.has_model("gpt-5.6-terra"));
    REQUIRE(registry.has_model("gpt-5.6-luna"));
    REQUIRE(registry.has_model("gpt-5.4"));
    REQUIRE(registry.has_model("gpt-4o"));
    REQUIRE(registry.has_model("claude-sonnet-5"));
    REQUIRE(registry.has_model("claude-fable-5"));
    REQUIRE(registry.has_model("claude-haiku-4-5"));
    REQUIRE(registry.has_model("kimi-k2.7-code"));
    REQUIRE(registry.has_model("kimi-k3"));
    REQUIRE(registry.has_model("k3"));
    REQUIRE(registry.has_model("k3-256k"));
    REQUIRE(registry.has_model("kimi-k2.6"));
    REQUIRE(registry.has_model("kimi-k2.5"));
    REQUIRE(registry.has_model("kimi-for-coding"));
    REQUIRE(registry.has_model("grok-4.6"));
    REQUIRE(registry.has_model("grok-4.5"));
    REQUIRE(registry.has_model("gemini-2.5-pro"));
    REQUIRE(registry.has_model("gemini-3.1-pro-preview"));
    REQUIRE(registry.has_model("mistral-vibe-cli-latest"));
    REQUIRE(registry.has_model("mistral-medium-3.5"));
    REQUIRE(registry.has_model("mistral-medium-latest"));
    REQUIRE(registry.has_model("mistral-small-latest"));
    REQUIRE(registry.has_model("mistral-large-latest"));
}

TEST_CASE("ModelRegistry::lookup - finds models by canonical ID", "[llm][registry]") {
    auto& registry = ModelRegistry::instance();
    
    const auto info = registry.lookup("gpt-4o-2024-08-06");
    REQUIRE(info != nullptr);
    REQUIRE(info->canonical_id == "gpt-4o-2024-08-06");
    REQUIRE(info->context_window == 128000);
}

TEST_CASE("ModelRegistry::lookup - finds models by alias", "[llm][registry]") {
    auto& registry = ModelRegistry::instance();
    
    // Should find "gpt-4o" as an alias for "gpt-4o-2024-08-06"
    const auto info = registry.lookup("gpt-4o");
    REQUIRE(info != nullptr);
    REQUIRE(info->canonical_id == "gpt-4o-2024-08-06");

    const auto gemini = registry.lookup("gemini-flash-latest");
    REQUIRE(gemini != nullptr);
    REQUIRE(gemini->canonical_id == "gemini-2.5-flash");

    const auto gemini_auto = registry.lookup("auto-gemini-3");
    REQUIRE(gemini_auto != nullptr);
    REQUIRE(gemini_auto->canonical_id == "gemini-3.1-pro-preview");

    const auto kimi_for_coding = registry.lookup("kimi-for-coding");
    REQUIRE(kimi_for_coding != nullptr);
    REQUIRE(kimi_for_coding->canonical_id == "kimi-for-coding");

    const auto kimi_k3 = registry.lookup("kimi-k3");
    REQUIRE(kimi_k3 != nullptr);
    CHECK(kimi_k3->context_window == 1'048'576);
    CHECK(kimi_k3->max_output_tokens == 1'048'576);
    CHECK(kimi_k3->supports(ModelCapability::Reasoning));
    CHECK(kimi_k3->supports(ModelCapability::Vision));
    CHECK(kimi_k3->supports(ModelCapability::VideoInput));

    const auto opus = registry.lookup("opus");
    REQUIRE(opus != nullptr);
    REQUIRE(opus->canonical_id == "claude-opus-5-6");
    CHECK(opus->context_window == 1'000'000);
    CHECK(opus->max_output_tokens == 128'000);
    CHECK(opus->supports(ModelCapability::Reasoning));
    CHECK(opus->supports(ModelCapability::PdfInput));

    const auto sonnet = registry.lookup("sonnet");
    REQUIRE(sonnet != nullptr);
    REQUIRE(sonnet->canonical_id == "claude-sonnet-5-6");

    const auto fable = registry.lookup("fable");
    REQUIRE(fable != nullptr);
    REQUIRE(fable->canonical_id == "claude-fable-5-2");

    const auto haiku = registry.lookup("haiku");
    REQUIRE(haiku != nullptr);
    REQUIRE(haiku->canonical_id == "claude-haiku-5-5");

    const auto grok45 = registry.lookup("grok-4-5");
    REQUIRE(grok45 != nullptr);
    REQUIRE(grok45->canonical_id == "grok-4.5");
}

TEST_CASE("ModelRegistry::lookup - knows Grok 4.5 model metadata", "[llm][registry][grok]") {
    auto& registry = ModelRegistry::instance();

    const auto info = registry.get_info("grok-4.5");
    REQUIRE(info.has_value());
    CHECK(info->display_name == "Grok 4.5");
    CHECK(info->provider == "grok");
    CHECK(info->context_window == 500'000);
    CHECK(info->pricing.input_per_mtok == Catch::Approx(2.0));
    CHECK(info->pricing.cached_input_per_mtok == Catch::Approx(0.30));
    CHECK(info->pricing.output_per_mtok == Catch::Approx(6.0));
    CHECK(info->supports(ModelCapability::Reasoning));
    CHECK(info->supports(ModelCapability::PromptCaching));
    CHECK(info->supports(ModelCapability::FunctionCalling));
}

TEST_CASE("ModelRegistry::lookup - knows Grok 4.6 model metadata", "[llm][registry][grok]") {
    const auto info = ModelRegistry::instance().get_info("grok-4.6");
    REQUIRE(info.has_value());
    CHECK(info->display_name == "Grok 4.6");
    CHECK(info->provider == "grok");
    CHECK(info->context_window == 500'000);
    CHECK(info->knowledge_cutoff == "2026-02-01");
    CHECK(info->pricing.input_per_mtok == Catch::Approx(2.0));
    CHECK(info->pricing.cached_input_per_mtok == Catch::Approx(0.50));
    CHECK(info->pricing.output_per_mtok == Catch::Approx(6.0));
    CHECK(info->supports(ModelCapability::Reasoning));
    CHECK(info->supports(ModelCapability::PromptCaching));
    CHECK(info->reasoning.effort.supports_effort());
    CHECK(info->reasoning.effort.supports(
        ReasoningCapability::XHighEffort));
}

TEST_CASE("ModelRegistry::lookup - knows Grok 4.7 model metadata", "[llm][registry][grok]") {
    const auto info = ModelRegistry::instance().get_info("grok-4.7");
    REQUIRE(info.has_value());
    CHECK(info->display_name == "Grok 4.7");
    CHECK(info->provider == "grok");
    CHECK(info->context_window == 500'000);
    CHECK(info->pricing.input_per_mtok == Catch::Approx(2.0));
    CHECK(info->pricing.output_per_mtok == Catch::Approx(6.0));
    CHECK(info->supports(ModelCapability::Reasoning));
    CHECK(info->reasoning.effort.supports_effort());
    CHECK(info->reasoning.effort.supports(
        ReasoningCapability::XHighEffort));
    CHECK(ModelRegistry::instance().get_info("grok-4-7").has_value());
    CHECK(ModelRegistry::instance().get_info("grok-4.7-latest").has_value());
}

TEST_CASE("ModelRegistry::lookup - Fable 5.1 aliases and cache pricing preserve pinned Fable 5", "[llm][registry][fable51]") {
    auto& registry = ModelRegistry::instance();
    const auto info = registry.get_info("claude-fable-5-1");
    REQUIRE(info.has_value());
    CHECK(info->display_name == "Claude Fable 5.1");
    CHECK(info->context_window == 1'000'000);
    CHECK(info->max_output_tokens == 128'000);
    CHECK(info->pricing.input_per_mtok == Catch::Approx(10.0));
    CHECK(info->pricing.output_per_mtok == Catch::Approx(50.0));
    CHECK(info->pricing.cached_input_per_mtok == Catch::Approx(0.25));
    for (const auto* alias : {"fable", "best", "claude-fable"}) {
        CAPTURE(alias);
        const auto found = registry.lookup(alias);
        REQUIRE(found);
        CHECK(found->canonical_id == "claude-fable-5-2");
    }
    const auto pinned51 = registry.lookup("fable-5-1");
    REQUIRE(pinned51);
    CHECK(pinned51->canonical_id == "claude-fable-5-1");
    const auto pinned = registry.lookup("fable-5");
    REQUIRE(pinned);
    CHECK(pinned->canonical_id == "claude-fable-5");
    CHECK(pinned->pricing.cached_input_per_mtok == Catch::Approx(1.0));
}

TEST_CASE("ModelRegistry::lookup - Opus 5.5 keeps its own price and versioned aliases",
          "[llm][registry][opus55]") {
    auto& registry = ModelRegistry::instance();
    const auto info = registry.get_info("claude-opus-5-5");
    REQUIRE(info.has_value());
    CHECK(info->display_name == "Claude Opus 5.5");
    CHECK(info->context_window == 1'000'000);
    CHECK(info->max_output_tokens == 128'000);
    CHECK(info->knowledge_cutoff == "2026-06");
    CHECK(info->pricing.input_per_mtok == Catch::Approx(4.0));
    CHECK(info->pricing.output_per_mtok == Catch::Approx(20.0));
    CHECK(info->pricing.cached_input_per_mtok == Catch::Approx(0.20));
    CHECK(info->pricing.prompt_caching_write_per_mtok == Catch::Approx(5.0));
    for (const auto* alias : {"opus-5-5", "opus-5.5", "claude-opus-5.5"}) {
        const auto found = registry.lookup(alias);
        REQUIRE(found);
        CHECK(found->canonical_id == "claude-opus-5-5");
    }
    // The bare family alias follows the current generation (Opus 5.6), so
    // Opus 5.5 stays reachable only through its versioned aliases.
    const auto opus = registry.lookup("opus");
    REQUIRE(opus);
    CHECK(opus->canonical_id == "claude-opus-5-6");
}

TEST_CASE("ModelRegistry::lookup - knows Claude 5 model metadata", "[llm][registry]") {
    auto& registry = ModelRegistry::instance();
    // Opus/Sonnet 5.6 share their predecessors' price and window
    // (platform.claude.com/docs/en/models/overview).
    for (const auto* model : {"claude-opus-5-6", "claude-sonnet-5-6"}) {
        CAPTURE(model);
        const auto info = registry.get_info(model);
        REQUIRE(info.has_value());
        CHECK(info->context_window == 1'000'000);
        CHECK(info->max_output_tokens == 128'000);
        CHECK(info->knowledge_cutoff == "2026-10");
    }
    const auto opus56 = registry.get_info("claude-opus-5-6");
    REQUIRE(opus56.has_value());
    CHECK(opus56->pricing.input_per_mtok == Catch::Approx(4.0));
    CHECK(opus56->pricing.output_per_mtok == Catch::Approx(20.0));
    const auto sonnet56 = registry.get_info("claude-sonnet-5-6");
    REQUIRE(sonnet56.has_value());
    CHECK(sonnet56->pricing.input_per_mtok == Catch::Approx(2.0));
    CHECK(sonnet56->pricing.output_per_mtok == Catch::Approx(10.0));

    const auto sonnet = registry.get_info("claude-sonnet-5");
    REQUIRE(sonnet.has_value());
    CHECK(sonnet->display_name == "Claude Sonnet 5");
    CHECK(sonnet->provider == "anthropic");
    CHECK(sonnet->context_window == 1'000'000);
    CHECK(sonnet->max_output_tokens == 128'000);
    CHECK(sonnet->pricing.input_per_mtok == Catch::Approx(2.0));
    CHECK(sonnet->pricing.output_per_mtok == Catch::Approx(10.0));
    CHECK(sonnet->supports(ModelCapability::Reasoning));

    const auto fable = registry.get_info("claude-fable-5");
    REQUIRE(fable.has_value());
    CHECK(fable->display_name == "Claude Fable 5");
    CHECK(fable->provider == "anthropic");
    CHECK(fable->context_window == 1'000'000);
    CHECK(fable->max_output_tokens == 128'000);
    CHECK(fable->pricing.input_per_mtok == Catch::Approx(10.0));
    CHECK(fable->pricing.output_per_mtok == Catch::Approx(50.0));
    CHECK(fable->supports(ModelCapability::Reasoning));

    const auto haiku = registry.get_info("claude-haiku-4-5");
    REQUIRE(haiku.has_value());
    CHECK(haiku->display_name == "Claude Haiku 4.5");
    CHECK(haiku->provider == "anthropic");
    CHECK(haiku->context_window == 200'000);
    CHECK(haiku->max_output_tokens == 64'000);
    CHECK(haiku->pricing.input_per_mtok == Catch::Approx(1.0));
    CHECK(haiku->pricing.output_per_mtok == Catch::Approx(5.0));
    CHECK(haiku->tier == ModelTier::Fast);
    CHECK(haiku->supports(ModelCapability::Reasoning));
}

TEST_CASE("ModelRegistry::lookup - finds current Gemini preview models", "[llm][registry]") {
    auto& registry = ModelRegistry::instance();

    const auto info = registry.lookup("gemini-3.1-pro-preview");
    REQUIRE(info != nullptr);
    REQUIRE(info->context_window == 1048576);
    REQUIRE(info->max_output_tokens == 65536);
    REQUIRE(info->supports(ModelCapability::TokenCounting));
}

TEST_CASE("ModelRegistry::get_info - returns full model information", "[llm][registry]") {
    auto& registry = ModelRegistry::instance();
    
    auto info = registry.get_info("gpt-4o");
    REQUIRE(info.has_value());
    
    CHECK(info->canonical_id == "gpt-4o-2024-08-06");
    CHECK(info->display_name == "GPT-4o");
    CHECK(info->provider == "openai");
    CHECK(info->context_window == 128000);
    CHECK(info->max_output_tokens == 16384);
    CHECK(info->tier == ModelTier::Powerful);
    CHECK(info->knowledge_cutoff == "2023-10");
    
    // Pricing
    CHECK(info->pricing.input_per_mtok == Catch::Approx(2.50));
    CHECK(info->pricing.output_per_mtok == Catch::Approx(10.0));
}

TEST_CASE("ModelRegistry::get_tier - returns correct tier classification", "[llm][registry]") {
    auto& registry = ModelRegistry::instance();
    
    // Fast tier models
    REQUIRE(registry.get_tier("gpt-4o-mini") == ModelTier::Fast);
    
    // Balanced tier models
    REQUIRE(registry.get_tier("gpt-4o") == ModelTier::Powerful);  // GPT-4o is actually powerful
    REQUIRE(registry.get_tier("claude-sonnet-5") == ModelTier::Balanced);
    REQUIRE(registry.get_tier("claude-haiku-4-5") == ModelTier::Fast);
    
    // Powerful tier models  
    REQUIRE(registry.get_tier("claude-opus-4-8") == ModelTier::Powerful);
    
    // Reasoning tier models
    REQUIRE(registry.get_tier("gpt-5.6-sol") == ModelTier::Reasoning);
    REQUIRE(registry.get_tier("gpt-5.6-terra") == ModelTier::Reasoning);
    REQUIRE(registry.get_tier("gpt-5.6-luna") == ModelTier::Reasoning);
    REQUIRE(registry.get_tier("gpt-5.4") == ModelTier::Reasoning);
    REQUIRE(registry.get_tier("o1") == ModelTier::Reasoning);
    REQUIRE(registry.get_tier("o3-mini") == ModelTier::Reasoning);
    
    // Unknown model
    REQUIRE_FALSE(registry.get_tier("unknown-model").has_value());
}

// =============================================================================
// Phase 1: Capability Tests
// =============================================================================

TEST_CASE("ModelRegistry::supports - checks capability flags", "[llm][registry]") {
    auto& registry = ModelRegistry::instance();
    
    // GPT-4o supports everything
    REQUIRE(registry.supports("gpt-4o", ModelCapability::TextInput));
    REQUIRE(registry.supports("gpt-4o", ModelCapability::TextOutput));
    REQUIRE(registry.supports("gpt-4o", ModelCapability::Vision));
    REQUIRE(registry.supports("gpt-4o", ModelCapability::FunctionCalling));
    REQUIRE(registry.supports("gpt-4o", ModelCapability::JsonMode));
    REQUIRE(registry.supports("gpt-4o", ModelCapability::Streaming));
    
    // Current Claude Opus also supports everything
    REQUIRE(registry.supports("claude-opus-4-8", ModelCapability::Vision));
    REQUIRE(registry.supports("claude-opus-4-8", ModelCapability::FunctionCalling));
    REQUIRE(registry.supports("claude-opus-4-8", ModelCapability::PromptCaching));
    
    // Reasoning models have special flag
    REQUIRE(registry.supports("o1", ModelCapability::Reasoning));
    REQUIRE(registry.supports("gpt-5.6-sol", ModelCapability::Reasoning));
    REQUIRE(registry.supports("gpt-5.6-sol", ModelCapability::PromptCaching));
    REQUIRE(registry.supports("gpt-5.4", ModelCapability::Reasoning));
    REQUIRE_FALSE(registry.supports("gpt-4o", ModelCapability::Reasoning));
    
    // Unknown model returns false
    REQUIRE_FALSE(registry.supports("unknown-model", ModelCapability::TextInput));
}

TEST_CASE("ModelRegistry::filter_by_tier - returns models in tier", "[llm][registry]") {
    auto& registry = ModelRegistry::instance();
    
    auto fast_models = registry.filter_by_tier(ModelTier::Fast);
    REQUIRE(fast_models.size() > 0);
    
    for (const auto& model : fast_models) {
        REQUIRE(model.tier == ModelTier::Fast);
    }
    
    auto reasoning_models = registry.filter_by_tier(ModelTier::Reasoning);
    REQUIRE(reasoning_models.size() >= 2);  // o1 and o3-mini
}

TEST_CASE("ModelRegistry::filter_by_capability - returns models with capability", "[llm][registry]") {
    auto& registry = ModelRegistry::instance();
    
    auto vision_models = registry.filter_by_capability(ModelCapability::Vision);
    REQUIRE(vision_models.size() > 0);
    
    for (const auto& model : vision_models) {
        REQUIRE(model.supports(ModelCapability::Vision));
    }
}

// =============================================================================
// Phase 1: Parameter Validation Tests
// =============================================================================

TEST_CASE("ModelRegistry::validate_parameter - temperature", "[llm][registry]") {
    auto& registry = ModelRegistry::instance();
    
    // OpenAI models: temperature [0, 2]
    REQUIRE(registry.validate_parameter("gpt-4o", "temperature", 0.0));
    REQUIRE(registry.validate_parameter("gpt-4o", "temperature", 1.0));
    REQUIRE(registry.validate_parameter("gpt-4o", "temperature", 2.0));
    REQUIRE_FALSE(registry.validate_parameter("gpt-4o", "temperature", 2.1));
    REQUIRE_FALSE(registry.validate_parameter("gpt-4o", "temperature", -0.1));
    
    // Claude models: temperature [0, 1]
    REQUIRE(registry.validate_parameter("claude-sonnet-5", "temperature", 0.0));
    REQUIRE(registry.validate_parameter("claude-sonnet-5", "temperature", 1.0));
    REQUIRE_FALSE(registry.validate_parameter("claude-sonnet-5", "temperature", 1.1));
    
    // Unknown model: validation returns false (can't validate unknown models)
    REQUIRE_FALSE(registry.validate_parameter("unknown-model", "temperature", 5.0));
}

TEST_CASE("ModelRegistry::validate_max_tokens - checks model limits", "[llm][registry]") {
    auto& registry = ModelRegistry::instance();
    
    // GPT-4o max output is 16384
    REQUIRE(registry.validate_max_tokens("gpt-4o", 1000));
    REQUIRE(registry.validate_max_tokens("gpt-4o", 16384));
    REQUIRE_FALSE(registry.validate_max_tokens("gpt-4o", 16385));
    REQUIRE_FALSE(registry.validate_max_tokens("gpt-4o", 0));  // Must be >= 1
    
    // Unknown model: validation fails
    REQUIRE_FALSE(registry.validate_max_tokens("unknown-model", 100));
}

// =============================================================================
// Phase 1: Cost Estimation Tests
// =============================================================================

TEST_CASE("ModelRegistry::estimate_cost - calculates request cost", "[llm][registry]") {
    auto& registry = ModelRegistry::instance();
    
    // GPT-4o: $2.50/M input, $10/M output
    // 1000 tokens in, 500 tokens out = $0.0025 + $0.005 = $0.0075
    double cost = registry.estimate_cost("gpt-4o", 1000, 500);
    CHECK(cost == Catch::Approx(0.0075));
    
    // GPT-4o Mini: $0.15/M input, $0.60/M output
    // 1000 tokens in, 500 tokens out = $0.00015 + $0.0003 = $0.00045
    double mini_cost = registry.estimate_cost("gpt-4o-mini", 1000, 500);
    CHECK(mini_cost == Catch::Approx(0.00045));
    
    // Cached input pricing
    double cached_cost = registry.estimate_cost("gpt-4o", 1000, 500, true);
    // Cached: $1.25/M input, $10/M output = $0.00125 + $0.005 = $0.00625
    CHECK(cached_cost == Catch::Approx(0.00625));
    
    // Unknown model: returns -1.0
    REQUIRE(registry.estimate_cost("unknown-model", 1000, 500) == -1.0);
}

// =============================================================================
// Phase 1: ModelInfo Methods Tests
// =============================================================================

TEST_CASE("ModelInfo::supports - checks capabilities", "[llm][registry]") {
    auto info_opt = ModelRegistry::instance().get_info("gpt-4o");
    REQUIRE(info_opt.has_value());
    
    const auto& info = *info_opt;
    REQUIRE(info.supports(ModelCapability::Vision));
    REQUIRE(info.supports(ModelCapability::FunctionCalling));
    REQUIRE(info.supports(ModelCapability::JsonMode));
    REQUIRE_FALSE(info.supports(ModelCapability::Reasoning));
}

TEST_CASE("ModelInfo::is_deprecated - checks deprecation status", "[llm][registry]") {
    auto active = ModelRegistry::instance().get_info("gpt-4o");
    REQUIRE(active.has_value());
    REQUIRE_FALSE(active->is_deprecated());
    
    auto deprecated = ModelRegistry::instance().get_info("gpt-4-0314");
    if (deprecated.has_value()) {
        // Note: This test depends on the catalog state
        // The legacy version has a deprecation date
    }
}

TEST_CASE("ModelInfo::matches - matches canonical and aliases", "[llm][registry]") {
    auto info_opt = ModelRegistry::instance().get_info("gpt-4o");
    REQUIRE(info_opt.has_value());
    
    const auto& info = *info_opt;
    REQUIRE(info.matches("gpt-4o-2024-08-06"));  // canonical
    REQUIRE(info.matches("gpt-4o"));               // alias
    REQUIRE(info.matches("4o"));                   // alias
    REQUIRE_FALSE(info.matches("claude-opus-4-8"));  // different model
}

TEST_CASE("ModelInfo::effective_max_tokens - returns max output or context", "[llm][registry]") {
    auto gpt4o = ModelRegistry::instance().get_info("gpt-4o");
    REQUIRE(gpt4o.has_value());
    // GPT-4o has max_output_tokens = 16384
    REQUIRE(gpt4o->effective_max_tokens() == 16384);
}

TEST_CASE("ModelInfo::estimate_cost - instance method", "[llm][registry]") {
    auto info_opt = ModelRegistry::instance().get_info("gpt-4o");
    REQUIRE(info_opt.has_value());
    
    double cost = info_opt->estimate_cost(1000000, 1000000);  // 1M tokens each
    // $2.50 + $10.00 = $12.50
    CHECK(cost == Catch::Approx(12.50));
}

// =============================================================================
// Phase 1: Provider Query Tests
// =============================================================================

TEST_CASE("ModelRegistry::get_by_provider - returns provider models", "[llm][registry]") {
    auto& registry = ModelRegistry::instance();
    
    auto openai_models = registry.get_by_provider("openai");
    REQUIRE(openai_models.size() >= 4);  // GPT-4o, GPT-4o-mini, o3-mini, o1, etc.
    
    for (const auto& model : openai_models) {
        REQUIRE(model.provider == "openai");
    }
    
    auto anthropic_models = registry.get_by_provider("anthropic");
    REQUIRE(anthropic_models.size() >= 3);  // Sonnet, Haiku, Opus

    auto mistral_models = registry.get_by_provider("mistral");
    REQUIRE(mistral_models.size() >= 5);
    for (const auto& model : mistral_models) {
        REQUIRE(model.provider == "mistral");
    }
}

TEST_CASE("ModelRegistry::list_models - returns all canonical IDs", "[llm][registry]") {
    auto& registry = ModelRegistry::instance();
    
    auto models = registry.list_models();
    REQUIRE(models.size() == registry.size());
    
    // All returned IDs should be findable
    for (const auto& id : models) {
        REQUIRE(registry.has_model(id));
    }
}

// =============================================================================
// Phase 2: RouterEngine Integration Tests
// =============================================================================

TEST_CASE("RouterEngine uses ModelRegistry for quality scoring", "[llm][registry][routing]") {
    // This test verifies that RouterEngine::candidate_quality_score now uses
    // ModelRegistry::get_model_tier() instead of hardcoded string parsing.
    
    // The scoring should now be:
    // Reasoning = 4.0, Powerful = 3.0, Balanced = 2.0, Fast = 1.0
    
    // We can't directly test the private method, but we can verify
    // the ModelRegistry returns the expected tiers that RouterEngine uses.
    
    auto& registry = ModelRegistry::instance();
    
    // Verify tiers are correctly mapped
    REQUIRE(registry.get_tier("o1") == ModelTier::Reasoning);
    REQUIRE(registry.get_tier("claude-opus-4-8") == ModelTier::Powerful);
    REQUIRE(registry.get_tier("claude-sonnet-5") == ModelTier::Balanced);
    REQUIRE(registry.get_tier("gpt-4o-mini") == ModelTier::Fast);
}

// =============================================================================
// Phase 3: HttpLLMProvider Integration Tests
// =============================================================================

TEST_CASE("HttpLLMProvider::max_context_size uses registry", "[llm][provider][registry]") {
    auto creds = core::auth::ApiKeyCredentialSource::as_bearer("test-key");
    
    HttpLLMProvider provider_gpt4o(
        "https://api.openai.com/v1",
        creds,
        "gpt-4o",
        std::make_unique<protocols::OpenAIProtocol>());
    
    REQUIRE(provider_gpt4o.max_context_size() == 128000);

    HttpLLMProvider provider_kimi(
        "https://api.moonshot.cn/v1",
        creds,
        "kimi-k2.5",
        std::make_unique<protocols::OpenAIProtocol>());
    
    REQUIRE(provider_kimi.max_context_size() == 262144);
    
    HttpLLMProvider provider_unknown(
        "https://example.com",
        creds,
        "ghost-model",
        std::make_unique<protocols::OpenAIProtocol>());
        
    // Unknown model should fall back to legacy heuristic (0 since no pattern matches)
    REQUIRE(provider_unknown.max_context_size() == 0);
}

TEST_CASE("HttpLLMProvider::get_model_info returns registry info", "[llm][provider][registry]") {
    auto creds = core::auth::ApiKeyCredentialSource::as_bearer("test-key");
    
    HttpLLMProvider provider(
        "https://api.openai.com/v1",
        creds,
        "gpt-4o",
        std::make_unique<protocols::OpenAIProtocol>());
    
    auto info = provider.get_model_info();
    REQUIRE(info.has_value());
    REQUIRE(info->canonical_id == "gpt-4o-2024-08-06");
}

TEST_CASE("HttpLLMProvider::supports checks capabilities", "[llm][provider][registry]") {
    auto creds = core::auth::ApiKeyCredentialSource::as_bearer("test-key");
    
    HttpLLMProvider provider(
        "https://api.openai.com/v1",
        creds,
        "gpt-4o",
        std::make_unique<protocols::OpenAIProtocol>());
    
    REQUIRE(provider.supports(ModelCapability::Vision));
    REQUIRE(provider.supports(ModelCapability::FunctionCalling));
    REQUIRE(provider.supports(ModelCapability::JsonMode));
}

TEST_CASE("HttpLLMProvider::validate_request validates parameters", "[llm][provider][registry]") {
    auto creds = core::auth::ApiKeyCredentialSource::as_bearer("test-key");
    
    HttpLLMProvider provider(
        "https://api.openai.com/v1",
        creds,
        "gpt-4o",
        std::make_unique<protocols::OpenAIProtocol>());
    
    // Valid request
    ChatRequest valid_req;
    valid_req.model = "gpt-4o";
    valid_req.max_tokens = 1000;
    valid_req.temperature = 0.7;
    
    auto errors = provider.validate_request(valid_req);
    REQUIRE(errors.empty());
    
    // Invalid max_tokens (exceeds limit of 16384)
    ChatRequest invalid_tokens;
    invalid_tokens.model = "gpt-4o";
    invalid_tokens.max_tokens = 20000;
    
    errors = provider.validate_request(invalid_tokens);
    REQUIRE(errors.size() >= 1);
    
    // Invalid temperature (exceeds limit of 2.0)
    ChatRequest invalid_temp;
    invalid_temp.model = "gpt-4o";
    invalid_temp.temperature = 3.0;
    
    errors = provider.validate_request(invalid_temp);
    // This may or may not produce an error depending on how validation is implemented
}

TEST_CASE("HttpLLMProvider::estimate_cost calculates cost", "[llm][provider][registry]") {
    auto creds = core::auth::ApiKeyCredentialSource::as_bearer("test-key");
    
    HttpLLMProvider provider(
        "https://api.openai.com/v1",
        creds,
        "gpt-4o",
        std::make_unique<protocols::OpenAIProtocol>());
    
    double cost = provider.estimate_cost(1000, 500);
    CHECK(cost == Catch::Approx(0.0075));
}

// =============================================================================
// Phase 4: Dynamic Registration Tests
// =============================================================================

TEST_CASE("ModelRegistry::register_model adds new model", "[llm][registry]") {
    auto& registry = ModelRegistry::instance();
    
    size_t original_size = registry.size();
    
    ModelInfo custom_model;
    custom_model.canonical_id = "custom-model-v1";
    custom_model.aliases = {"custom-model"};
    custom_model.display_name = "Custom Model v1";
    custom_model.provider = "custom";
    custom_model.context_window = 32000;
    custom_model.max_output_tokens = 4096;
    custom_model.capabilities = 
        static_cast<uint32_t>(ModelCapability::TextInput) |
        static_cast<uint32_t>(ModelCapability::TextOutput);
    custom_model.tier = ModelTier::Balanced;
    
    registry.register_model(std::move(custom_model));
    
    REQUIRE(registry.size() == original_size + 1);
    REQUIRE(registry.has_model("custom-model-v1"));
    REQUIRE(registry.has_model("custom-model"));  // via alias
    
    const auto info = registry.lookup("custom-model");
    REQUIRE(info != nullptr);
    REQUIRE(info->provider == "custom");
}

TEST_CASE("ModelRegistry snapshot lookups remain stable across concurrent merges",
          "[llm][registry][concurrency]") {
    auto& registry = ModelRegistry::instance();

    ModelInfo stable;
    stable.canonical_id = "snapshot-stable-model";
    stable.display_name = "Snapshot Stable Model";
    stable.provider = "test";
    stable.context_window = 1;
    registry.register_model(stable);

    const auto held = registry.lookup("snapshot-stable-model");
    REQUIRE(held);

    stable.context_window = 2;
    registry.merge_model(stable);

    CHECK(held->context_window == 1);
    const auto latest = registry.get_info("snapshot-stable-model");
    REQUIRE(latest.has_value());
    CHECK(latest->context_window == 2);

    std::atomic_bool stop{false};
    std::atomic_bool failed{false};
    std::vector<std::thread> readers;
    readers.reserve(4);
    for (int reader = 0; reader < 4; ++reader) {
        readers.emplace_back([&] {
            while (!stop.load(std::memory_order_acquire)) {
                const auto info = registry.lookup("snapshot-stable-model");
                if (!info || info->canonical_id != "snapshot-stable-model") {
                    failed.store(true, std::memory_order_release);
                    return;
                }
                (void)registry.get_info("gpt-4o");
                (void)registry.filter_by_capability(ModelCapability::Vision);
            }
        });
    }

    for (int i = 0; i < 200; ++i) {
        ModelInfo discovered;
        discovered.canonical_id = "snapshot-live-model-" + std::to_string(i);
        discovered.display_name = discovered.canonical_id;
        discovered.provider = "test";
        discovered.context_window = 1024 + i;
        registry.merge_model(std::move(discovered));
    }

    stop.store(true, std::memory_order_release);
    for (auto& reader : readers) {
        reader.join();
    }
    CHECK_FALSE(failed.load(std::memory_order_acquire));
}

TEST_CASE("ModelRegistry::clear removes all models", "[llm][registry]") {
    auto& registry = ModelRegistry::instance();
    
    // First ensure we have some models
    REQUIRE(registry.size() > 0);
    
    // Clear
    registry.clear();
    
    REQUIRE(registry.size() == 0);
    REQUIRE_FALSE(registry.has_model("gpt-4o"));
    
    // Reload defaults for other tests
    registry.load_defaults();
    REQUIRE(registry.size() > 0);
}

// =============================================================================
// Phase 5: JSON Serialization Tests
// =============================================================================

TEST_CASE("ModelRegistry::export_to_json - exports registry to JSON", "[llm][registry]") {
    auto& registry = ModelRegistry::instance();
    
    std::string json = registry.export_to_json();
    
    // Check JSON structure
    REQUIRE(json.find("\"models\"") != std::string::npos);
    REQUIRE(json.find("\"canonical_id\"") != std::string::npos);
    REQUIRE(json.find("gpt-4o") != std::string::npos);
    REQUIRE(json.find("\"capabilities\"") != std::string::npos);
    REQUIRE(json.find("\"pricing\"") != std::string::npos);
}

TEST_CASE("Claude alias predicates agree with the registered cards",
          "[llm][registry][aliases]") {
    auto& registry = ModelRegistry::instance();

    // The protocol resolves these aliases before writing the request, so the
    // predicate lists and the card aliases must not drift apart.
    for (const auto* alias : {"fable", "best", "claude-fable"}) {
        CAPTURE(alias);
        CHECK(core::llm::claude::is_fable_alias(alias));
        const auto card = registry.lookup(alias);
        REQUIRE(card);
        CHECK(card->canonical_id
              == std::string(core::llm::claude::kDefaultFable));
    }
    CHECK(core::llm::claude::kDefaultFable == "claude-fable-5-2");
    // A versioned alias keeps naming its own generation.
    CHECK_FALSE(core::llm::claude::is_fable_alias("fable-5-1"));
    const auto pinned51 = registry.lookup("fable-5-1");
    REQUIRE(pinned51);
    CHECK(pinned51->canonical_id == "claude-fable-5-1");
    for (const auto* alias : {"opus-5-5", "opus-5.5", "claude-opus-5.5"}) {
        CAPTURE(alias);
        CHECK(core::llm::claude::is_opus_55_alias(alias));
        const auto card = registry.lookup(alias);
        REQUIRE(card);
        CHECK(card->canonical_id
              == std::string(core::llm::claude::kDefaultOpus55));
    }
    for (const auto* alias : {"opus-5-6", "opus-5.6", "claude-opus-5.6"}) {
        CAPTURE(alias);
        CHECK(core::llm::claude::is_opus_56_alias(alias));
        const auto card = registry.lookup(alias);
        REQUIRE(card);
        CHECK(card->canonical_id
              == std::string(core::llm::claude::kDefaultOpus56));
    }
    for (const auto* alias : {"sonnet-5-6", "sonnet-5.6", "claude-sonnet-5.6"}) {
        CAPTURE(alias);
        CHECK(core::llm::claude::is_sonnet_56_alias(alias));
        const auto card = registry.lookup(alias);
        REQUIRE(card);
        CHECK(card->canonical_id
              == std::string(core::llm::claude::kDefaultSonnet56));
    }
    for (const auto* alias : {"sonnet-5-5", "sonnet-5.5", "claude-sonnet-5.5"}) {
        CAPTURE(alias);
        CHECK(core::llm::claude::is_sonnet_55_alias(alias));
        const auto card = registry.lookup(alias);
        REQUIRE(card);
        CHECK(card->canonical_id
              == std::string(core::llm::claude::kDefaultSonnet55));
    }
    CHECK(core::llm::claude::kDefaultSonnet == core::llm::claude::kDefaultSonnet56);

    // Bare family aliases track the current generation of each family.
    const auto opus = registry.lookup("opus");
    REQUIRE(opus);
    CHECK(opus->canonical_id
          == std::string(core::llm::claude::kDefaultOpus));
    CHECK(core::llm::claude::kDefaultOpus == core::llm::claude::kDefaultOpus56);
    const auto sonnet = registry.lookup("sonnet");
    REQUIRE(sonnet);
    CHECK(sonnet->canonical_id
          == std::string(core::llm::claude::kDefaultSonnet));
}

TEST_CASE("ModelRegistry carries Claude wire constraints", "[llm][registry][wire]") {
    auto& registry = ModelRegistry::instance();

    const auto opus55 = registry.get_info("claude-opus-5-5");
    REQUIRE(opus55.has_value());
    CHECK(opus55->reasoning.complete);
    CHECK(opus55->reasoning.adaptive_thinking);
    CHECK_FALSE(opus55->reasoning.manual_thinking);
    CHECK(opus55->wire.thinking_always_on);
    CHECK(opus55->wire.reasoning_text_hidden);
    CHECK(opus55->wire.reasoning_bound_to_prefix);
    CHECK(opus55->wire.fixed_sampling);
    CHECK(opus55->wire.forced_tool_choice_rejected);

    // Opus 5 shares the adaptive wire but keeps forced tool choice and an
    // unbound prefix.
    const auto opus5 = registry.get_info("claude-opus-5");
    REQUIRE(opus5.has_value());
    CHECK(opus5->wire.reasoning_text_hidden);
    CHECK(opus5->wire.fixed_sampling);
    CHECK_FALSE(opus5->wire.thinking_always_on);
    CHECK_FALSE(opus5->wire.reasoning_bound_to_prefix);
    CHECK_FALSE(opus5->wire.forced_tool_choice_rejected);

    // Haiku 4.5 is a manual-budget model with no effort parameter.
    const auto haiku = registry.get_info("claude-haiku-4-5");
    REQUIRE(haiku.has_value());
    CHECK(haiku->wire.empty());
    CHECK(haiku->reasoning.manual_thinking);
    CHECK_FALSE(haiku->reasoning.effort.supports_effort());

    // Constraints survive an export/import cycle, so a saved catalog keeps them.
    const std::string json = R"({"models":[{
        "canonical_id": "wire-probe-model",
        "display_name": "Wire Probe",
        "provider": "anthropic",
        "wire": {
            "thinking_always_on": true,
            "reasoning_text_hidden": true,
            "reasoning_bound_to_prefix": true,
            "fixed_sampling": true,
            "forced_tool_choice_rejected": true
        }
    }]})";
    REQUIRE(registry.load_from_json(json) == 1);
    const auto probe = registry.get_info("wire-probe-model");
    REQUIRE(probe.has_value());
    CHECK(probe->wire.thinking_always_on);
    CHECK(probe->wire.reasoning_bound_to_prefix);
    CHECK(probe->wire.forced_tool_choice_rejected);

    const auto exported = registry.export_to_json();
    CHECK(exported.find("reasoning_bound_to_prefix") != std::string::npos);
    CHECK(exported.find("wire-probe-model") != std::string::npos);
}

TEST_CASE("ModelRegistry JSON round-trip", "[llm][registry]") {
    auto& registry = ModelRegistry::instance();
    
    // Export current registry
    std::string json = registry.export_to_json();
    
    // Verify JSON is valid (contains expected fields)
    CHECK(json.find("{") == 0);
    CHECK(json.find("}") != std::string::npos);  // Contains closing brace
    CHECK(json.find("\"models\"") != std::string::npos);

    // Re-importing exported JSON should merge the same model cards without
    // dropping aliases, pricing, tiers, or capabilities.
    const auto before = registry.size();
    const int loaded = registry.load_from_json(json);
    REQUIRE(loaded >= static_cast<int>(before));
    REQUIRE(registry.size() == before);
    REQUIRE(registry.has_model("gpt-4o"));
}

// =============================================================================
// Helper Tests
// =============================================================================

TEST_CASE("has_capability - bitmap operations", "[llm][registry]") {
    ModelCapabilities caps = 
        static_cast<uint32_t>(ModelCapability::TextInput) |
        static_cast<uint32_t>(ModelCapability::Vision);
    
    REQUIRE(has_capability(caps, ModelCapability::TextInput));
    REQUIRE(has_capability(caps, ModelCapability::Vision));
    REQUIRE_FALSE(has_capability(caps, ModelCapability::FunctionCalling));
}

TEST_CASE("to_string - ModelTier conversion", "[llm][registry]") {
    REQUIRE(to_string(ModelTier::Fast) == "fast");
    REQUIRE(to_string(ModelTier::Balanced) == "balanced");
    REQUIRE(to_string(ModelTier::Powerful) == "powerful");
    REQUIRE(to_string(ModelTier::Reasoning) == "reasoning");
}

TEST_CASE("ModelCapability string conversion uses shared mapping", "[llm][registry]") {
    REQUIRE(to_string(ModelCapability::FunctionCalling) == "function_calling");
    REQUIRE(model_capability_from_string("function_calling") == ModelCapability::FunctionCalling);
    REQUIRE(model_capability_from_string("tools") == ModelCapability::FunctionCalling);
    REQUIRE(model_capability_from_string("json") == ModelCapability::JsonMode);
    REQUIRE_FALSE(model_capability_from_string("not-a-capability").has_value());
}

TEST_CASE("tier_from_string - ModelTier parsing", "[llm][registry]") {
    REQUIRE(tier_from_string("fast") == ModelTier::Fast);
    REQUIRE(tier_from_string("balanced") == ModelTier::Balanced);
    REQUIRE(tier_from_string("powerful") == ModelTier::Powerful);
    REQUIRE(tier_from_string("reasoning") == ModelTier::Reasoning);
    REQUIRE_FALSE(tier_from_string("unknown").has_value());
}

TEST_CASE("model_supports - free function", "[llm][registry]") {
    REQUIRE(model_supports("gpt-4o", ModelCapability::Vision));
    REQUIRE_FALSE(model_supports("unknown-model", ModelCapability::TextInput));
}

TEST_CASE("get_model_tier - free function", "[llm][registry]") {
    REQUIRE(get_model_tier("gpt-4o-mini") == ModelTier::Fast);
    REQUIRE_FALSE(get_model_tier("unknown-model").has_value());
}

TEST_CASE("Claude 5.5 wire policies and tiered prices survive registry persistence", "[llm][registry][claude][hardening]") {
    auto& registry = ModelRegistry::instance();
    const auto json = registry.export_to_json();
    REQUIRE(registry.load_from_json(json) > 0);
    const auto haiku = registry.lookup("haiku");
    REQUIRE(haiku);
    REQUIRE(haiku->pricing.long_context);
    CHECK(haiku->pricing.long_context->threshold == 100000);
    CHECK(haiku->pricing.long_context->cache_write == Catch::Approx(0.625));
    CHECK(haiku->wire.disabled_thinking);
    CHECK(haiku->wire.reasoning_bound_to_prefix);
    const auto sonnet = registry.lookup("claude-sonnet-5-5");
    REQUIRE(sonnet);
    CHECK(sonnet->wire.between_tools_thinking);
    CHECK(sonnet->wire.forced_tool_choice_rejected);
}

TEST_CASE("The GPT-6 generation carries the limits the Codex catalog publishes",
          "[llm][registry][openai][codex]") {
    const auto& registry = ModelRegistry::instance();

    // codex-rs models-manager/models.json (rust-v0.170.0): the 6.1
    // generation serves a 500k window and may be configured up to 872k.
    const auto sol = registry.lookup("gpt-6.1-sol");
    REQUIRE(sol);
    CHECK(sol->canonical_id == "gpt-6.1-sol");
    CHECK(sol->context_window == 500000);
    CHECK(sol->max_context_window == 872000);
    CHECK(sol->resolved_context_window() == 500000);
    CHECK(sol->tier == ModelTier::Reasoning);
    CHECK(sol->supports(ModelCapability::Vision));
    CHECK(sol->supports(ModelCapability::Reasoning));
    CHECK(sol->supports(ModelCapability::PromptCaching));

    // The effort ladder ends at ultra for the 6.1 family.
    REQUIRE(sol->reasoning.complete);
    CHECK(sol->reasoning.catalog_default_effort == "low");
    CHECK(sol->reasoning.effort.supports(ReasoningCapability::XHighEffort));
    CHECK(sol->reasoning.effort.supports(ReasoningCapability::MaxEffort));
    CHECK(sol->reasoning.effort.supports(ReasoningCapability::UltraEffort));
    // The needle is a std::string, not a literal: ranges::equal_to compares
    // the needle with the range's value type, and a string literal is an
    // array type, which that comparison rejects (GCC 16, C++26).
    CHECK(std::ranges::find(
              sol->reasoning.supported_efforts, std::string("ultra"))
          != sol->reasoning.supported_efforts.end());

    // The long-context member of the family.
    const auto terra = registry.lookup("gpt-6.1-terra");
    REQUIRE(terra);
    CHECK(terra->context_window == 500000);
    CHECK(terra->max_context_window == 872000);

    // The previous generation stops at max and defaults to medium.
    const auto previous = registry.lookup("gpt-6-sol");
    REQUIRE(previous);
    CHECK(previous->context_window == 272000);
    CHECK(previous->reasoning.catalog_default_effort == "medium");
    CHECK_FALSE(
        previous->reasoning.effort.supports(ReasoningCapability::UltraEffort));

    // The alias names the same card.
    const auto alias = registry.lookup("gpt-6.1");
    REQUIRE(alias);
    CHECK(alias->canonical_id == "gpt-6.1-sol");

    CHECK(get_max_context_size("gpt-6.1-sol") == 500000);
    // An id the catalog has not published yet still gets the family's window.
    CHECK(get_max_context_size("gpt-6.9-preview") == 272000);

    const auto sol62 = registry.lookup("gpt-6.2-sol");
    REQUIRE(sol62);
    CHECK(sol62->canonical_id == "gpt-6.2-sol");
    CHECK(sol62->display_name == "GPT-6.2-Sol");
    CHECK(sol62->context_window == 500000);
    CHECK(sol62->max_context_window == 872000);
    CHECK(sol62->resolved_context_window() == 500000);
    CHECK(sol62->max_output_tokens == 128000);
    CHECK(sol62->knowledge_cutoff == "2026-06-01");
    CHECK(sol62->reasoning.catalog_default_effort == "low");
    CHECK(sol62->reasoning.effort.supports(ReasoningCapability::MaxEffort));
    CHECK(sol62->reasoning.effort.supports(ReasoningCapability::UltraEffort));
    CHECK_FALSE(sol62->reasoning.effort.supports(ReasoningCapability::Disable));
    REQUIRE(sol62->reasoning.ultra);
    CHECK(sol62->reasoning.ultra->effort == "xhigh");
    CHECK(sol62->reasoning.ultra->proactive_delegation);
    CHECK(sol62->reasoning.ultra->explicit_delegation);
    CHECK(sol62->pricing.input_per_mtok == Catch::Approx(2.0));
    CHECK(sol62->pricing.output_per_mtok == Catch::Approx(10.0));
    CHECK(sol62->pricing.cached_input_per_mtok == Catch::Approx(0.10));
    CHECK(sol62->pricing.prompt_caching_write_per_mtok == Catch::Approx(2.50));
    REQUIRE(sol62->pricing.long_context);
    CHECK(sol62->pricing.long_context->threshold == 272000);
    CHECK(sol62->pricing.long_context->input == Catch::Approx(4.0));
    CHECK(sol62->pricing.long_context->output == Catch::Approx(15.0));
    CHECK(sol62->pricing.long_context->cache_read == Catch::Approx(0.20));
    CHECK(sol62->pricing.long_context->cache_write == Catch::Approx(5.0));
    // Under the threshold the short rates apply; over it the whole request
    // moves to the long rates.
    CHECK(sol62->estimate_cost(TokenUsage{
              .prompt_tokens = 200'000,
              .completion_tokens = 0,
          }) == Catch::Approx(0.40));
    CHECK(sol62->estimate_cost(TokenUsage{
              .prompt_tokens = 300'000,
              .completion_tokens = 0,
          }) == Catch::Approx(1.20));

    const auto astra62 = registry.lookup("gpt-6.2-astra");
    REQUIRE(astra62);
    CHECK(astra62->display_name == "GPT-6.2-Astra");
    CHECK(astra62->context_window == 272000);
    CHECK(astra62->max_context_window == 872000);
    CHECK(astra62->knowledge_cutoff == "2026-05-18");
    CHECK(astra62->pricing.input_per_mtok == Catch::Approx(8.0));
    CHECK(astra62->pricing.output_per_mtok == Catch::Approx(40.0));
    CHECK(astra62->pricing.cached_input_per_mtok == Catch::Approx(0.40));
    REQUIRE(astra62->pricing.long_context);
    CHECK(astra62->pricing.long_context->output == Catch::Approx(60.0));

    const auto generation = registry.lookup("gpt-6.2");
    REQUIRE(generation);
    CHECK(generation->canonical_id == "gpt-6.2-sol");
}

TEST_CASE("A configured context window replaces the model's and is capped by its ceiling",
          "[llm][provider][registry][codex]") {
    auto creds = core::auth::ApiKeyCredentialSource::as_bearer("test-key");

    const auto provider = [&creds](std::optional<int32_t> limit) {
        return std::make_shared<HttpLLMProvider>(
            "https://chatgpt.com/backend-api/codex",
            creds,
            "gpt-6.1-sol",
            std::make_unique<protocols::OpenAIProtocol>(),
            core::config::ApiType::OpenAI,
            "openai",
            nullptr,
            nullptr,
            "openai-codex-window-test",
            HttpStreamTransportOptions{},
            limit);
    };

    // Without a configured limit the model card decides.
    CHECK(provider(std::nullopt)->max_context_size() == 500000);
    // A narrower configuration replaces the window the card publishes.
    CHECK(provider(std::optional<int32_t>(100000))->max_context_size() == 100000);
    // A wider one is capped by the ceiling the model publishes.
    CHECK(provider(std::optional<int32_t>(1000000))->max_context_size() == 872000);
}
