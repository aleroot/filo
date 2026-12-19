#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "core/llm/ProviderCatalogGrouping.hpp"
#include "core/llm/ProviderDefinition.hpp"
#include "core/llm/KimiModelTraits.hpp"
#include "core/llm/ModelRegistry.hpp"

#include <array>
#include <algorithm>
#include <string>
#include <vector>

TEST_CASE("Catalog fallback selection preserves other providers",
          "[llm][provider-catalog][isolation]") {
    std::vector<std::string> providers;
    for (const auto& definition : core::llm::kBuiltinProviderDefinitions) {
        if (definition.registry_provider != "qwen") providers.emplace_back(definition.prefix);
    }
    for (const auto& group : core::llm::provider_catalog_groups(providers)) {
        for (const auto& source : group.sources) {
            CAPTURE(source.provider_name);
            REQUIRE(source.fallback_models.empty());
            const auto* definition = core::llm::find_builtin_provider_definition(source.provider_name);
            REQUIRE(definition != nullptr);
            auto expected = core::llm::ModelRegistry::instance().get_by_provider(definition->registry_provider);
            std::erase_if(expected, [&](const auto& model) { return !source.includes_registry_model(model.canonical_id); });
            const auto actual = source.registry_models(definition->registry_provider);
            REQUIRE(actual.size() == expected.size());
            for (std::size_t i = 0; i < actual.size(); ++i) {
                CHECK(actual[i].canonical_id == expected[i].canonical_id);
                CHECK(actual[i].context_window == expected[i].context_window);
                CHECK(actual[i].capabilities == expected[i].capabilities);
            }
        }
    }
}

TEST_CASE("Provider catalog grouping keeps Z.ai categories under one provider",
          "[llm][provider-catalog]") {
    const std::vector<std::string> providers{"openai", "zai", "zai-coding"};

    const auto groups = core::llm::provider_catalog_groups(providers);

    REQUIRE(groups.size() == 2);
    REQUIRE(groups[0].provider_name == "openai");
    REQUIRE(groups[0].sources.size() == 1);
    REQUIRE(groups[0].sources[0].provider_name == "openai");
    REQUIRE(groups[0].sources[0].includes_registry_model("gpt-5"));

    REQUIRE(groups[1].provider_name == "zai");
    REQUIRE(groups[1].sources.size() == 2);
    REQUIRE(groups[1].sources[0].provider_name == "zai-coding");
    REQUIRE(groups[1].sources[0].category_label == "GLM Coding Plan.");
    REQUIRE(groups[1].sources[0].includes_registry_model("glm-5.3"));
    REQUIRE(groups[1].sources[0].includes_registry_model("glm-5.3-flash"));
    REQUIRE_FALSE(groups[1].sources[0].includes_registry_model("glm-5.3-flashx"));
    REQUIRE(groups[1].sources[0].includes_registry_model("glm-5.2"));
    REQUIRE(groups[1].sources[0].includes_registry_model("glm-5-turbo"));
    REQUIRE(groups[1].sources[0].includes_registry_model("glm-4.7"));
    REQUIRE(groups[1].sources[0].includes_registry_model("glm-4.5-air"));
    REQUIRE_FALSE(groups[1].sources[0].includes_registry_model("glm-5.1"));
    REQUIRE(groups[1].sources[0].includes_api_model("glm-5.3"));
    REQUIRE(groups[1].sources[0].includes_api_model("glm-5.3-flash"));
    REQUIRE_FALSE(groups[1].sources[0].includes_api_model("glm-5.3-flashx"));
    REQUIRE_FALSE(groups[1].sources[0].includes_api_model("glm-5.1"));
    REQUIRE_FALSE(groups[1].sources[0].includes_api_model("glm-future-live"));
    REQUIRE_FALSE(groups[1].sources[0].includes_api_model("embedding-4"));

    REQUIRE(groups[1].sources[1].provider_name == "zai");
    REQUIRE(groups[1].sources[1].category_label == "General API.");
    REQUIRE(groups[1].sources[1].includes_registry_model("glm-5.1"));
    REQUIRE_FALSE(groups[1].sources[1].includes_registry_model("glm-5.3"));
    REQUIRE_FALSE(groups[1].sources[1].includes_registry_model("glm-5.2"));
    // Z.ai's General and Coding /models catalogs are identical, so the
    // exclude list must apply to live IDs too. Otherwise glm-5.3 is offered
    // under General API and a Coding Plan key returns HTTP 429 / error 1113.
    REQUIRE_FALSE(groups[1].sources[1].includes_api_model("glm-5.3"));
    REQUIRE_FALSE(groups[1].sources[1].includes_api_model("glm-5.3-flash"));
    REQUIRE_FALSE(groups[1].sources[1].includes_api_model("glm-5.3-flashx"));
    REQUIRE_FALSE(groups[1].sources[1].includes_api_model("glm-5.2"));
    REQUIRE(groups[1].sources[1].includes_api_model("glm-5.1"));

    const auto coding_key = core::llm::provider_catalog_selection_key(
        groups[1].sources[0].service_id, "GLM-5.3");
    const auto general_key = core::llm::provider_catalog_selection_key(
        groups[1].sources[1].service_id, "glm-5.3");
    REQUIRE(general_key != coding_key);
    REQUIRE(general_key == core::llm::provider_catalog_selection_key(
        "ZAI", "glm-5.3"));
}

TEST_CASE("Provider catalog group lookup maps category source names to visible provider",
          "[llm][provider-catalog]") {
    const std::vector<std::string> providers{"zai", "zai-coding"};

    const auto group = core::llm::provider_catalog_group_for("zai-coding", providers);

    REQUIRE(group.provider_name == "zai");
    REQUIRE(group.contains_source_provider("zai"));
    REQUIRE(group.contains_source_provider("zai-coding"));
    REQUIRE(group.find_source("zai-coding") != nullptr);
    REQUIRE(group.find_source("missing") == nullptr);
}

TEST_CASE("Provider catalog source selection preserves the preferred endpoint",
          "[llm][provider-catalog]") {
    const std::vector<std::string> providers{
        "mimo-token-plan",
        "mimo-token-plan-sgp",
        "mimo-token-plan-cn",
    };
    auto group =
        core::llm::provider_catalog_group_for("mimo", providers);
    const std::array<std::string_view, 3> preferences{
        "mimo-token-plan-sgp",
        "mimo-token-plan",
        "mimo-token-plan-cn",
    };

    core::llm::retain_preferred_provider_catalog_source(group, preferences);

    REQUIRE(group.sources.size() == 1);
    CHECK(group.sources.front().provider_name == "mimo-token-plan-sgp");
}

TEST_CASE("Provider catalog source selection leaves unmatched groups unchanged",
          "[llm][provider-catalog]") {
    const std::vector<std::string> providers{"mimo-token-plan", "mimo-token-plan-sgp"};
    auto group =
        core::llm::provider_catalog_group_for("mimo", providers);
    const auto original_sources = group.sources;
    const std::array<std::string_view, 2> preferences{"qwen-token-plan", "qwen-coding"};

    core::llm::retain_preferred_provider_catalog_source(group, preferences);

    REQUIRE(group.sources.size() == original_sources.size());
    for (std::size_t i = 0; i < original_sources.size(); ++i) {
        CHECK(group.sources[i].provider_name == original_sources[i].provider_name);
    }
}

TEST_CASE("Provider catalog grouping collapses Grok presets under Grok",
          "[llm][provider-catalog]") {
    const std::vector<std::string> providers{
        "grok",
        "grok-4-5",
        "grok-4",
        "grok-4-fast",
        "grok-fast",
        "grok-mini",
        "grok-mini-fast",
        "grok-reasoning",
    };

    const auto groups = core::llm::provider_catalog_groups(providers);

    REQUIRE(groups.size() == 1);
    REQUIRE(groups[0].provider_name == "grok");
    REQUIRE(groups[0].sources.size() == 1);
    CHECK(groups[0].sources.front().provider_name == "grok");
    CHECK(groups[0].sources.front().service_id == "grok");
    for (const auto& provider : providers) {
        REQUIRE(groups[0].contains_source_provider(provider));
    }

    const auto alias_group = core::llm::provider_catalog_group_for("grok-mini", providers);
    REQUIRE(alias_group.provider_name == "grok");
}

TEST_CASE("Provider catalog grouping falls back to one configured Grok alias",
          "[llm][provider-catalog]") {
    const std::vector<std::string> providers{
        "grok-fast",
        "grok-mini",
        "grok-mini-fast",
    };

    const auto group =
        core::llm::provider_catalog_group_for("grok-mini", providers);

    REQUIRE(group.provider_name == "grok");
    REQUIRE(group.sources.size() == 1);
    CHECK(group.sources.front().provider_name == "grok-fast");
    for (const auto& provider : providers) {
        CHECK(group.contains_source_provider(provider));
    }
}

TEST_CASE("Provider catalog grouping collapses Claude presets under Claude",
          "[llm][provider-catalog][claude]") {
    // The thinking preset changes request settings, not the service catalog.
    const std::vector<std::string> providers{
        "claude-thinking", "claude", "custom-provider", "claudette",
    };
    const auto groups = core::llm::provider_catalog_groups(providers);

    REQUIRE(groups.size() == 3);
    const auto& claude = groups.front();
    CHECK(claude.provider_name == "claude");
    REQUIRE(claude.sources.size() == 1);
    CHECK(claude.sources.front().provider_name == "claude");
    CHECK(claude.sources.front().service_id == "claude");
    CHECK(claude.contains_source_provider("claude"));
    CHECK(claude.contains_source_provider("claude-thinking"));
    CHECK_FALSE(claude.contains_source_provider("claudette"));
    CHECK(groups[1].provider_name == "custom-provider");
    CHECK(groups[2].provider_name == "claudette");

    const auto alias_group =
        core::llm::provider_catalog_group_for("claude-thinking", providers);
    CHECK(alias_group.provider_name == "claude");
    REQUIRE(alias_group.sources.size() == 1);
    CHECK(alias_group.sources.front().provider_name == "claude");
}

TEST_CASE("Provider catalog grouping supports an alias-only Claude configuration",
          "[llm][provider-catalog][claude]") {
    const std::vector<std::string> providers{"claude-thinking"};
    const auto groups = core::llm::provider_catalog_groups(providers);

    REQUIRE(groups.size() == 1);
    CHECK(groups.front().provider_name == "claude");
    REQUIRE(groups.front().sources.size() == 1);
    CHECK(groups.front().sources.front().provider_name == "claude-thinking");
    CHECK(groups.front().contains_source_provider("claude-thinking"));
}

TEST_CASE("Compatibility catalog presets preserve configured source preferences",
          "[llm][provider-catalog]") {
    const std::string family = GENERATE("claude", "grok");
    CAPTURE(family);
    const std::string alias = family == "claude" ? "claude-thinking" : "grok-mini";
    const std::string missing_alias = family + "-missing";
    const std::vector<std::string> providers{family, alias};

    SECTION("A preferred alias keeps its routing identity") {
        const std::array<std::string_view, 4> preferences{
            "qwen-token-plan", missing_alias, alias, family,
        };
        auto group = core::llm::provider_catalog_group_for(
            family, providers, preferences);
        core::llm::retain_preferred_provider_catalog_source(group, preferences);

        REQUIRE(group.sources.size() == 1);
        CHECK(group.sources.front().provider_name == alias);
        CHECK(group.sources.front().service_id == alias);
        CHECK(group.contains_source_provider(alias));
        CHECK(group.contains_source_provider(family));
    }

    SECTION("Preference order still favors the saved canonical profile") {
        const std::array<std::string_view, 2> preferences{family, alias};
        const auto group = core::llm::provider_catalog_group_for(
            alias, providers, preferences);

        REQUIRE(group.sources.size() == 1);
        CHECK(group.sources.front().provider_name == family);
    }

    SECTION("Unconfigured preferences cannot introduce a source") {
        const std::array<std::string_view, 2> preferences{
            missing_alias, "custom-provider",
        };
        const auto group = core::llm::provider_catalog_group_for(
            family, providers, preferences);

        REQUIRE(group.sources.size() == 1);
        CHECK(group.sources.front().provider_name == family);
    }
}

TEST_CASE("Provider catalog grouping exposes only Kimi API and Kimi Code",
          "[llm][provider-catalog]") {
    const std::vector<std::string> providers{
        "kimi",
        "kimi-code",
        "kimi-code-fast",
        "kimi-for-coding",
        "kimi-k2-6",
        "kimi-k2-5",
        "kimi-32k",
        "kimi-128k",
    };

    const auto groups = core::llm::provider_catalog_groups(providers);

    REQUIRE(groups.size() == 1);
    REQUIRE(groups[0].provider_name == "kimi");
    REQUIRE(groups[0].sources.size() == 2);
    for (const auto& provider : providers) {
        REQUIRE(groups[0].contains_source_provider(provider));
    }
    CHECK(groups[0].find_source("kimi-code-fast") == nullptr);
    CHECK(groups[0].find_source("kimi-for-coding") == nullptr);
    CHECK(groups[0].find_source("kimi-k2-6") == nullptr);

    const auto* public_api = groups[0].find_source("kimi");
    REQUIRE(public_api != nullptr);
    REQUIRE(public_api->category_label == "Kimi API.");
    CHECK(public_api->service_id
          == core::llm::kimi_service_id(
              core::llm::KimiService::PublicApi));
    REQUIRE(public_api->includes_registry_model("kimi-k3"));
    REQUIRE_FALSE(public_api->includes_registry_model("k3"));
    REQUIRE_FALSE(public_api->includes_registry_model("k3-256k"));
    REQUIRE_FALSE(public_api->includes_registry_model("kimi-for-coding"));

    const auto* code_api = groups[0].find_source("kimi-code");
    REQUIRE(code_api != nullptr);
    REQUIRE(code_api->category_label == "Kimi Code subscription.");
    CHECK(code_api->service_id
          == core::llm::kimi_service_id(
              core::llm::KimiService::Code));
    CHECK(groups[0].find_source_by_service_id(code_api->service_id)
          == code_api);
    REQUIRE_FALSE(code_api->includes_registry_model("k3"));
    REQUIRE_FALSE(code_api->includes_registry_model("kimi-for-coding"));
    REQUIRE_FALSE(code_api->includes_registry_model("kimi-for-coding-highspeed"));
    REQUIRE_FALSE(code_api->includes_registry_model("kimi-k3"));

    const auto alias_group = core::llm::provider_catalog_group_for("kimi-code", providers);
    REQUIRE(alias_group.provider_name == "kimi");
}

TEST_CASE("Kimi service routing is host-safe and independent of catalog DTOs",
          "[llm][provider-catalog][kimi]") {
    using core::llm::KimiService;
    using core::llm::is_kimi_code_endpoint_path;
    using core::llm::kimi_service_for_endpoint;

    CHECK(kimi_service_for_endpoint("https://api.moonshot.cn/v1")
          == KimiService::PublicApi);
    CHECK(kimi_service_for_endpoint("https://api.moonshot.ai/v1")
          == KimiService::PublicApi);
    CHECK(kimi_service_for_endpoint(
              "HTTPS://API.KIMI.COM:443/coding/v1/")
          == KimiService::Code);
    CHECK(kimi_service_for_endpoint(
              "https://api.kimi.ai/coding/v1")
          == KimiService::Code);
    CHECK(kimi_service_for_endpoint(
              "https://api.kimi.com.evil.example/coding/v1")
          == KimiService::Unknown);
    CHECK(kimi_service_for_endpoint(
              "https://api.kimi.ai.evil.example/coding/v1")
          == KimiService::Unknown);
    CHECK(kimi_service_for_endpoint(
              "https://api.kimi.com/not-coding/v1")
          == KimiService::Unknown);
    CHECK(is_kimi_code_endpoint_path(
        "http://127.0.0.1:1234/CODING/v1?test=true"));
    CHECK_FALSE(is_kimi_code_endpoint_path(
        "https://api.kimi.com/not-coding/v1"));
}

TEST_CASE("Provider catalog grouping chooses one Kimi source per endpoint without canonical presets",
          "[llm][provider-catalog]") {
    const std::vector<std::string> providers{
        "kimi-k2-6",
        "kimi-code-fast",
        "kimi-for-coding",
    };

    const auto group = core::llm::provider_catalog_group_for("kimi-code-fast", providers);

    REQUIRE(group.provider_name == "kimi");
    REQUIRE(group.sources.size() == 2);
    CHECK(group.sources[0].provider_name == "kimi-k2-6");
    CHECK(group.sources[0].category_label == "Kimi API.");
    CHECK(group.sources[1].provider_name == "kimi-code-fast");
    CHECK(group.sources[1].category_label == "Kimi Code subscription.");
    CHECK(group.contains_source_provider("kimi-for-coding"));
}

TEST_CASE("Provider catalog grouping gives Qwen Token Plan an exact registry fallback",
          "[llm][provider-catalog][qwen][token-plan]") {
    const std::vector<std::string> providers{"qwen", "qwen-token-plan"};
    const auto group = core::llm::provider_catalog_group_for("qwen-token-plan", providers);

    REQUIRE(group.provider_name == "qwen");
    REQUIRE(group.sources.size() == 2);
    const auto* public_api = group.find_source("qwen");
    const auto* token_plan = group.find_source("qwen-token-plan");
    REQUIRE(public_api != nullptr);
    REQUIRE(token_plan != nullptr);
    REQUIRE(token_plan->category_label == "Token Plan endpoint.");
    REQUIRE(public_api->category_label == "DashScope API.");
    for (const auto model : {"qwen4-max", "qwen3.8-max", "qwen3.8-flash", "qwen3.7-max",
                             "qwen3.7-plus", "qwen3.6-flash"}) {
        CHECK(token_plan->includes_registry_model(model));
        // Token Plan IDs are only served by the token-plan host. Offering them
        // under the pay-as-you-go source made the picker bind them to a
        // credential-less provider, which answered 401.
        CHECK_FALSE(public_api->includes_registry_model(model));
    }
    CHECK_FALSE(token_plan->includes_registry_model("qwen4.0-max"));
    CHECK_FALSE(token_plan->includes_registry_model("qwen3-coder-plus"));
    CHECK_FALSE(public_api->includes_registry_model("qwen3-coder-plus"));
    CHECK(public_api->includes_registry_model("qwen3-max"));
    CHECK(public_api->includes_registry_model("qwen3-vl-plus"));
    CHECK(token_plan->includes_api_model("qwen4.0-max"));
    CHECK(token_plan->includes_api_model("glm-5.2"));
    CHECK(token_plan->includes_api_model("deepseek-v5"));
    CHECK_FALSE(token_plan->includes_api_model("wan2.7-image"));
    CHECK_FALSE(token_plan->includes_api_model("qwen-audio-2"));
    CHECK(public_api->includes_api_model("qwen-image-2.0"));
    // DashScope hosts do not republish each other's catalogs, so the
    // registry exclude partitions the static snapshot only. Live /models
    // stays host-authoritative.
    CHECK(public_api->includes_api_model("qwen3.8-max"));
}

TEST_CASE("Qwen catalog preserves separate subscription identities for shared models",
          "[llm][provider-catalog][qwen][token-plan]") {
    // Regression: making `qwen` and `qwen-coding` default providers gave the
    // Qwen group three sources that share registry provider key "qwen". Only
    // the Token Plan source filtered its models, so /model listed the whole
    // Qwen registry once per endpoint and the first -- credential-less --
    // copy shadowed the subscription the user had actually paid for.
    const std::vector<std::string> providers{"qwen", "qwen-coding", "qwen-token-plan"};
    const auto group = core::llm::provider_catalog_group_for("qwen", providers);

    REQUIRE(group.sources.size() == 3);
    CHECK(group.sources[0].provider_name == "qwen");
    CHECK(group.sources[1].provider_name == "qwen-coding");
    CHECK(group.sources[2].provider_name == "qwen-token-plan");

    const auto registry_models =
        core::llm::ModelRegistry::instance().get_by_provider("qwen");
    REQUIRE_FALSE(registry_models.empty());

    for (const auto& model : registry_models) {
        int owners = 0;
        for (const auto& source : group.sources) {
            if (source.includes_registry_model(model.canonical_id)) {
                ++owners;
            }
        }
        INFO("model: " << model.canonical_id << " owners: " << owners);
        CHECK(owners == ((model.canonical_id == "qwen3.6-plus" || model.canonical_id == "qwen3.7-plus") ? 2 : 1));
    }

    const auto* coding = group.find_source("qwen-coding");
    REQUIRE(coding != nullptr);
    CHECK(coding->includes_registry_model("qwen3-coder-plus"));
    CHECK(coding->includes_registry_model("qwen3-coder-next"));
    CHECK(coding->includes_registry_model("qwen3.7-plus"));
    CHECK(coding->fallback_models.size() == 10);
    CHECK_FALSE(coding->includes_registry_model("qwen3.8-max"));
    CHECK_FALSE(coding->includes_registry_model("qwen3-max"));
    CHECK_FALSE(coding->includes_api_model("qwen-image-2.0"));
}

TEST_CASE("Qwen Subscription is listed first and offers only its gateway's models",
          "[llm][provider-catalog][qwen][subscription]") {
    const std::vector<std::string> providers{"qwen", "qwen-token-plan", "qwen-subscription"};
    const auto group = core::llm::provider_catalog_group_for("qwen", providers);

    REQUIRE(group.sources.size() == 3);
    CHECK(group.sources[0].provider_name == "qwen-subscription");
    CHECK(group.sources[1].provider_name == "qwen");
    CHECK(group.sources[2].provider_name == "qwen-token-plan");

    const auto* account = group.find_source("qwen-subscription");
    REQUIRE(account != nullptr);
    CHECK(account->category_label == "Qwen Subscription (Qwen account).");
    for (const auto& model : core::llm::ModelRegistry::instance().get_by_provider("qwen")) {
        CAPTURE(model.canonical_id);
        CHECK_FALSE(account->includes_registry_model(model.canonical_id));
    }
    CHECK(account->includes_api_model("qwen4-plus"));
}

TEST_CASE("Provider catalog grouping lists Gemini API and Antigravity under one Gemini",
          "[llm][provider-catalog]") {
    const std::vector<std::string> providers{"claude", "gemini", "gemini-oauth", "gemini-pro"};

    const auto groups = core::llm::provider_catalog_groups(providers);

    REQUIRE(groups.size() == 2);
    const auto& gemini = groups[1];
    REQUIRE(gemini.provider_name == "gemini");
    REQUIRE(gemini.sources.size() == 2);
    for (const std::string_view provider : {"gemini", "gemini-oauth", "gemini-pro"}) {
        CHECK(gemini.contains_source_provider(provider));
        CHECK(core::llm::provider_catalog_group_for(provider, providers).provider_name == "gemini");
    }
    CHECK(gemini.find_source("gemini-pro") == nullptr);

    const auto* api = gemini.find_source("gemini");
    REQUIRE(api != nullptr);
    CHECK(api->category_label == "Gemini API.");
    CHECK(api->includes_registry_model("gemini-2.5-flash"));

    // ProviderFactory reports this service id for every oauth_google Gemini
    // provider, which is how a custom-named one finds this source.
    const auto* antigravity = gemini.find_source("gemini-oauth");
    REQUIRE(antigravity != nullptr);
    CHECK(antigravity->service_id == "gemini-antigravity");
    CHECK(gemini.find_source_by_service_id("gemini-antigravity") == antigravity);
    CHECK(antigravity->category_label == "Antigravity (Google account).");
    // Only the authenticated Antigravity catalog says what the account gets.
    CHECK_FALSE(antigravity->includes_registry_model("gemini-2.5-flash"));
    CHECK_FALSE(antigravity->includes_registry_model("gemini-3-pro-preview"));
}

TEST_CASE("Provider catalog family matching respects provider-name boundaries",
          "[llm][provider-catalog]") {
    const std::vector<std::string> providers{
        "grok",
        "grokker",
        "kimi",
        "kimiko",
        "zai",
        "zaire",
    };

    const auto groups = core::llm::provider_catalog_groups(providers);

    REQUIRE(groups.size() == providers.size());
    REQUIRE(core::llm::provider_catalog_group_name("grok-fast") == "grok");
    REQUIRE(core::llm::provider_catalog_group_name("grokker") == "grokker");
    REQUIRE(core::llm::provider_catalog_group_name("kimi-code") == "kimi");
    REQUIRE(core::llm::provider_catalog_group_name("kimiko") == "kimiko");
    REQUIRE(core::llm::provider_catalog_group_name("zai-coding") == "zai");
    REQUIRE(core::llm::provider_catalog_group_name("zaire") == "zaire");
}

TEST_CASE("Built-in provider definitions are ordered, boundary-aware data",
          "[llm][provider-catalog][provider-definition]") {
    using core::llm::find_builtin_provider_definition;

    const auto* zai_coding =
        find_builtin_provider_definition("zai-coding-opus");
    REQUIRE(zai_coding != nullptr);
    CHECK(zai_coding->prefix == "zai-coding");
    CHECK(zai_coding->registry_provider == "zai");
    CHECK(zai_coding->catalog_group == "zai");
    CHECK(zai_coding->env_var() == "ZAI_CODING_API_KEY");
    CHECK(zai_coding->env_vars[1] == "ZAI_API_KEY");
    CHECK(zai_coding->api_type == core::config::ApiType::Anthropic);
    CHECK(zai_coding->base_url == "https://api.z.ai/api/anthropic");
    CHECK(zai_coding->auth_style == core::llm::ProviderAuthStyle::XApiKey);

    const auto* token_plan =
        find_builtin_provider_definition("qwen-token-plan-team");
    REQUIRE(token_plan != nullptr);
    CHECK(token_plan->prefix == "qwen-token-plan");
    CHECK(token_plan->registry_provider == "qwen");
    CHECK(token_plan->default_wire_api == "chat_completions");
    CHECK(token_plan->usage_dashboard_url
          == "https://home.qwencloud.com/analytics/token-plan/individual");
    CHECK(token_plan->has_usage_dashboard());

    const auto* coding = find_builtin_provider_definition("qwen-coding");
    REQUIRE(coding != nullptr);
    CHECK(coding->prefix == "qwen-coding");
    CHECK(coding->base_url == "https://coding.dashscope.aliyuncs.com/v1");
    CHECK(coding->env_var() == "QWEN_CODING_PLAN_API_KEY");
    CHECK(coding->env_vars[1] == "BAILIAN_CODING_PLAN_API_KEY");

    const auto* public_qwen = find_builtin_provider_definition("qwen");
    REQUIRE(public_qwen != nullptr);
    CHECK(public_qwen->env_var() == "QWEN_API_KEY");
    CHECK(public_qwen->env_vars[1] == "DASHSCOPE_API_KEY");
    CHECK_FALSE(public_qwen->has_usage_dashboard());

    CHECK(find_builtin_provider_definition("grokker") == nullptr);
    CHECK(find_builtin_provider_definition("kimiko") == nullptr);
    CHECK(find_builtin_provider_definition("zaire") == nullptr);

    CHECK(core::llm::provider_display_name("minimax") == "MiniMax");
    CHECK(core::llm::provider_display_name("zai") == "Z.ai");
    CHECK(core::llm::provider_display_name("xiaomi") == "Xiaomi");
    CHECK(core::llm::provider_display_name("mimo") == "Xiaomi");
    CHECK(core::llm::provider_display_name("qwen") == "Alibaba Cloud");
    CHECK(core::llm::provider_display_name("qwen-subscription") == "Alibaba Cloud");
    CHECK(core::llm::provider_display_name("grok") == "xAI");
    CHECK(core::llm::provider_display_name("openai") == "OpenAI");
    CHECK(core::llm::provider_display_name("claude") == "Anthropic");
    CHECK(core::llm::provider_display_name("gemini") == "Google");
    CHECK(core::llm::provider_display_name("gemini-antigravity") == "Google");
    CHECK(core::llm::provider_display_name("mistral") == "Mistral AI");
    CHECK(core::llm::provider_display_name("kimi") == "Moonshot AI");
    CHECK(core::llm::provider_display_name("ollama") == "Ollama");

    // Built-in routing variants share their vendor label. Unknown custom
    // providers keep the configured name unchanged.
    CHECK(core::llm::provider_display_name("grok-fast") == "xAI");
    CHECK(core::llm::provider_display_name("grokker") == "grokker");
    CHECK(core::llm::provider_display_name("custom-provider") == "custom-provider");
}
