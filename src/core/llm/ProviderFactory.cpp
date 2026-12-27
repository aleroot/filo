#include "ProviderFactory.hpp"
#include "core/config/ConfigSource.hpp"
#include "HttpLLMProvider.hpp"
#include "AntigravityModelTraits.hpp"
#include "KimiModelTraits.hpp"
#include "MimoModelTraits.hpp"
#include "QwenModelTraits.hpp"
#include "ProviderDefinition.hpp"
#include "ProviderClientIdentity.hpp"
#include "QwenSubscription.hpp"
#include "providers/AntigravityModelCatalogSelector.hpp"
#include "providers/QwenModelCatalogSelector.hpp"
#include "providers/QwenProvider.hpp"
#ifdef FILO_ENABLE_LLAMACPP
#include "providers/LlamaCppProvider.hpp"
#endif
#include "protocols/OpenAIProtocol.hpp"
#include "protocols/ZaiProtocol.hpp"
#include "protocols/OpenAIResponsesProtocol.hpp"
#include "MistralEndpoints.hpp"
#include "protocols/MistralProtocol.hpp"
#include "protocols/MimoProtocol.hpp"
#include "protocols/KimiProtocol.hpp"
#include "protocols/GrokProtocol.hpp"
#include "protocols/DashScopeProtocol.hpp"
#include "protocols/QwenSubscriptionProtocol.hpp"
#include "protocols/ClaudeProtocol.hpp"
#include "providers/MiniMaxProvider.hpp"
#include "MiniMaxModelTraits.hpp"
#include "protocols/GeminiProtocol.hpp"
#include "protocols/GeminiAntigravityProtocol.hpp"
#include "protocols/OllamaProtocol.hpp"
#include "OpenAIEndpointUtils.hpp"
#include "../auth/ApiKeyCredentialSource.hpp"
#include "../auth/AuthenticationManager.hpp"
#include "../auth/KimiSessionStore.hpp"
#include "../auth/GoogleCodeAssist.hpp"
#include "../auth/SecretInput.hpp"
#include "../logging/Logger.hpp"
#include "../utils/StringUtils.hpp"
#include "../utils/UriUtils.hpp"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <span>

namespace core::llm {

using core::config::ApiType;
using core::config::ProviderConfig;

namespace {

enum class OpenAIWireApi { ChatCompletions, Responses };

std::string resolve_key(
    std::string_view config_key,
    std::span<const std::string_view> env_vars) {
    if (!config_key.empty()) {
        return core::auth::normalize_secret_input(config_key);
    }
    for (const auto env_var : env_vars) {
        if (env_var.empty()) continue;
        if (const char* e = std::getenv(std::string(env_var).c_str());
            e && *e) {
            return core::auth::normalize_secret_input(e);
        }
    }
    return {};
}

[[nodiscard]] std::string infer_openai_wire_api(std::string configured_wire_api,
                                                std::string_view canonical_type,
                                                std::string_view base_url,
                                                std::string_view builtin_default) {
    if (!configured_wire_api.empty()) return configured_wire_api;

    if (canonical_type == "openai"
        && !openai_endpoint::is_native_openai_responses_base_url(base_url)) {
        return "chat_completions";
    }

    return std::string(builtin_default.empty() ? "chat_completions" : builtin_default);
}

[[nodiscard]] OpenAIWireApi parse_openai_wire_api(std::string_view configured,
                                                  std::string_view fallback) {
    const std::string lowered = core::utils::str::to_lower_ascii_copy(
        configured.empty() ? fallback : configured);

    if (lowered == "responses") return OpenAIWireApi::Responses;
    if (lowered == "chat") return OpenAIWireApi::ChatCompletions;
    if (lowered == "chat_completions") return OpenAIWireApi::ChatCompletions;

    return OpenAIWireApi::ChatCompletions;
}

/// Shared by every wire that can ask the server for a cache TTL. A typo is
/// named once, here, and falls back to the provider's 5-minute cache.
[[nodiscard]] PromptCacheTtl resolve_prompt_cache_ttl(
    const ProviderConfig& config, std::string_view name) {
    const auto cache_ttl = parse_prompt_cache_ttl(config.prompt_cache_ttl);
    if (!cache_ttl.has_value()) {
        core::logging::warn(
            "Provider '{}': unknown prompt_cache_ttl '{}'; using the 5-minute cache. "
            "Accepted values are \"5m\" and \"1h\".",
            name, config.prompt_cache_ttl);
    }
    return cache_ttl.value_or(PromptCacheTtl::Standard);
}

/// Claude's lifetime per request scope. A configured `prompt_cache_ttl` applies
/// to every request. Otherwise a subscription (OAuth) conversation asks for
/// the hour Claude Code asks for within plan usage, while its short-lived
/// requests and every API-key request keep the cheaper 5-minute write.
[[nodiscard]] PromptCacheTtlPolicy resolve_claude_prompt_cache_ttl(
    const ProviderConfig& config, std::string_view name, bool subscription) {
    if (!config.prompt_cache_ttl.empty() || !subscription) {
        return PromptCacheTtlPolicy::uniform(resolve_prompt_cache_ttl(config, name));
    }
    return {.conversation = PromptCacheTtl::Extended, .auxiliary = PromptCacheTtl::Standard};
}

/// Anthropic message threads unless the provider turns them off. A typo keeps
/// the default, like prompt_cache_ttl: every failure of a thread request
/// already falls back to the plain request.
[[nodiscard]] std::shared_ptr<protocols::claude_threads::ThreadSession> resolve_message_threads(
    const ProviderConfig& config, std::string_view name) {
    const auto value = core::utils::str::to_lower_ascii_copy(config.message_threads);
    if (value == "off" || value == "false" || value == "disabled") return nullptr;
    if (!value.empty() && value != "auto" && value != "on" && value != "true") {
        core::logging::warn(
            "Provider '{}': unknown message_threads '{}'; using \"auto\". Accepted values are \"auto\" and \"off\".",
            name, config.message_threads);
    }
    return std::make_shared<protocols::claude_threads::ThreadSession>();
}

} // namespace

std::shared_ptr<LLMProvider> ProviderFactory::create_provider(
    std::string_view name, const ProviderConfig& config)
{
    const BuiltinProviderDefinition* builtin =
        find_builtin_provider_definition(name);

    // Resolve api_type and base_url: explicit config overrides built-in defaults.
    ApiType     api_type  = config.api_type;
    std::string base_url  = config.base_url;
    ProviderAuthStyle auth_style = ProviderAuthStyle::Bearer;
    std::array<std::string_view, 2> env_vars{};
    std::string_view canonical_type = name;   // for OAuth strategy matching
    std::string wire_api  = config.wire_api;

    if (builtin) {
        if (api_type == ApiType::Unknown) api_type = builtin->api_type;
        if (base_url.empty())            base_url  = builtin->base_url;
        auth_style     = builtin->auth_style;
        env_vars       = builtin->env_vars;
        canonical_type = builtin->prefix;    // e.g. "grok" for "grok-reasoning"
    } else {
        // User-defined provider: api_type and base_url must be explicit.
        if (api_type == ApiType::Unknown) {
            core::logging::warn(
                "Provider '{}': no api_type specified; skipping.", name);
            return nullptr;
        }
        // LlamaCppLocal is not HTTP-based — delegate directly (skip base_url check).
        if (api_type == ApiType::LlamaCppLocal) {
#ifdef FILO_ENABLE_LLAMACPP
            return std::make_shared<providers::LlamaCppProvider>(config);
#else
            core::logging::warn(
                "Provider '{}': requires llama.cpp support "
                "(reconfigure with FILO_ENABLE_LLAMACPP=ON).", name);
            return nullptr;
#endif
        }
        if (base_url.empty()) {
            core::logging::warn(
                "Provider '{}': no base_url configured; skipping.", name);
            return nullptr;
        }
        // Infer auth_style from api_type.
        if (api_type == ApiType::Anthropic) {
            auth_style = ProviderAuthStyle::XApiKey;
        } else if (api_type == ApiType::Gemini) {
            auth_style = ProviderAuthStyle::QueryParam;
        } else if (api_type == ApiType::Ollama) {
            auth_style = ProviderAuthStyle::None;
        }
    }

    // LlamaCppLocal is not HTTP-based — delegate directly.
    if (api_type == ApiType::LlamaCppLocal) {
#ifdef FILO_ENABLE_LLAMACPP
        return std::make_shared<providers::LlamaCppProvider>(config);
#else
        core::logging::warn(
            "Provider '{}': requires llama.cpp support "
            "(reconfigure with FILO_ENABLE_LLAMACPP=ON).", name);
        return nullptr;
#endif
    }

    // Try OAuth strategies first; fall back to API key credential.
    const std::string config_dir =
        core::config::ConfigManager::get_instance().get_config_dir();
    auto auth_manager = core::auth::AuthenticationManager::create_with_defaults(config_dir);
    std::shared_ptr<core::auth::ICredentialSource> cred =
        auth_manager.create_credential_source(canonical_type, config);
    std::shared_ptr<IProviderClientIdentitySource> client_identity_source;
    std::shared_ptr<const IModelCatalogSelector> model_catalog_selector;
    const std::string normalized_auth_type =
        core::utils::str::to_lower_ascii_copy(config.auth_type);

    // Kimi Code subscriptions are regional (api.kimi.ai vs api.kimi.com).
    // Public Moonshot API hosts stay valid for API keys; OAuth and Kimi Code
    // model ids are rewritten onto the managed coding endpoint for the
    // resolved region (env, persisted oauth host, then international).
    if (canonical_type == "kimi") {
        if (auto override = kimi_managed_endpoint_override(
                base_url,
                config.model,
                static_cast<bool>(cred)
                    && normalized_auth_type == "oauth_kimi",
                core::auth::KimiSessionStore(config.config_source
                    ? config.config_source->credential_directory("kimi").string() : std::string{}).persisted_oauth_host());
            override.has_value()) {
            base_url = std::move(*override);
            core::logging::debug(
                "Using Kimi Code endpoint for model '{}': {}",
                config.model,
                base_url);
        }
    }

    // ChatGPT OAuth credentials are valid only for the managed Codex backend.
    // Always force that host: preserving a user-supplied OpenAI-compatible URL
    // here would disclose the ChatGPT bearer token to an arbitrary server.
    if (cred && canonical_type == "openai"
        && normalized_auth_type == "oauth_openai_pkce") {
        const std::string normalized_base = core::utils::str::trim_trailing_slashes(base_url);
        if (normalized_base != openai_endpoint::kPublicApiBaseUrl
            && normalized_base != openai_endpoint::kChatGptCodexBaseUrl) {
            core::logging::warn(
                "Ignoring a custom OpenAI base URL because ChatGPT OAuth tokens "
                "may only be sent to the managed Codex backend.");
        }
        base_url = std::string(openai_endpoint::kChatGptCodexBaseUrl);
        wire_api = "responses";
        core::logging::debug("Using OpenAI PKCE endpoint: {}", base_url);
    }

    // xAI account sessions use the Grok Build chat proxy. API keys continue
    // to use the public xAI API endpoint and its independent billing model.
    if (cred && canonical_type == "grok"
        && (normalized_auth_type == "oauth_xai"
            || normalized_auth_type == "oauth_grok")
        && base_url == "https://api.x.ai/v1") {
        base_url = "https://cli-chat-proxy.grok.com/v1";
        if (wire_api.empty()) wire_api = "responses";
        core::logging::debug("Using Grok OAuth session endpoint: {}", base_url);
    }

    // A Mistral account's ID token goes only to the hosts its registration
    // names (Vibe's audience and regional API origins), never a custom one.
    if (cred && canonical_type == "mistral" && normalized_auth_type == "oauth_mistral"
        && !is_mistral_api_base(base_url)) {
        core::logging::warn(
            "Ignoring the base_url configured for '{}': a Mistral account "
            "sign-in is only sent to Mistral's API.", name);
        base_url = std::string(kMistralApiBases.front());
    }

    if (cred && canonical_type == "gemini" && normalized_auth_type == "oauth_google") {
        // "oauth_google" is the Antigravity client, which uses the daily host.
        base_url = core::auth::google_code_assist::code_assist_endpoint("ANTIGRAVITY");
        core::logging::debug("Using Gemini Code Assist endpoint: {}", base_url);
        // Without a configured model, the account's default agent model, as
        // the hub picks it.
        if (config.model.empty()) {
            model_catalog_selector = providers::make_antigravity_model_catalog_selector();
        }
    }

    const bool is_qwen_subscription = canonical_type == qwen_subscription::kProviderName;
    if (is_qwen_subscription) {
        // The subscription token is minted for one gateway. A configured
        // base_url must never receive it, so the fixed host always wins.
        if (!config.base_url.empty()
            && core::utils::str::trim_trailing_slashes(config.base_url)
                != qwen_subscription::kBaseUrl) {
            core::logging::warn(
                "Ignoring the base_url configured for '{}': Qwen Subscription "
                "tokens are only sent to {}.", name, qwen_subscription::kBaseUrl);
        }
        base_url = std::string(qwen_subscription::kBaseUrl);
        api_type = ApiType::OpenAI;
        wire_api = "chat_completions";
        if (!cred) {
            // The route has no API key; a provider entry written by hand
            // without auth_type still means the account session.
            ProviderConfig oauth_config = config;
            oauth_config.auth_type = std::string(qwen_subscription::kAuthType);
            cred = auth_manager.create_credential_source(canonical_type, oauth_config);
        }
        if (config.model.empty()) {
            model_catalog_selector = providers::make_qwen_subscription_model_catalog_selector();
        }
    }

    const bool qwen_token_plan = canonical_type == "qwen-token-plan"
        || is_qwen_token_plan_endpoint(base_url);
    const bool qwen_coding_plan = canonical_type == "qwen-coding"
        || is_qwen_coding_plan_endpoint(base_url);
    if (qwen_token_plan) {
        env_vars = {"QWEN_TOKEN_PLAN_API_KEY", is_qwencloud_endpoint(base_url)
            ? "QWENCLOUD_TOKEN_PLAN_API_KEY" : "BAILIAN_TOKEN_PLAN_API_KEY"};
    }
    if (qwen_coding_plan && env_vars.front().empty()) {
        env_vars = { "QWEN_CODING_PLAN_API_KEY", "BAILIAN_CODING_PLAN_API_KEY" };
    }
    const bool qwen_standard = is_qwen_standard_endpoint(base_url);
    if (qwen_standard) {
        env_vars = is_qwencloud_endpoint(base_url)
            ? std::array<std::string_view, 2>{"QWENCLOUD_API_KEY", "QWEN_API_KEY"}
            : std::array<std::string_view, 2>{"QWEN_API_KEY", "DASHSCOPE_API_KEY"};
    }
    if ((qwen_coding_plan || qwen_token_plan || qwen_standard)
        && (api_type == ApiType::Unknown || api_type == ApiType::OpenAI)) {
        // Qwen plans are DashScope-compatible. Treating them as vanilla OpenAI
        // drops X-DashScope-* cache headers and Qwen thinking fields.
        api_type = ApiType::DashScope;
    }
    if (qwen_token_plan && config.model.empty()) {
        model_catalog_selector = providers::make_qwen_model_catalog_selector();
    }

    // Billing relationship: the provider definition declares it (subscription
    // plans settle against plan quota, not per-token metering). User-defined
    // providers pointing at the managed Qwen plan hosts are classified by
    // endpoint shape, which a static definition cannot know.
    core::auth::BillingKind billing_kind =
        builtin != nullptr ? builtin->billing_kind : core::auth::BillingKind::Metered;
    if (qwen_token_plan || qwen_coding_plan) {
        billing_kind = core::auth::BillingKind::Subscription;
    }

    if (!cred) {
        const std::string key = resolve_key(config.api_key, env_vars);
        switch (auth_style) {
        case ProviderAuthStyle::Bearer:
            if (api_type == ApiType::OpenAI
                && openai_endpoint::is_azure_openai_base_url(base_url)) {
                cred = core::auth::ApiKeyCredentialSource::as_custom_header(key, "api-key");
            } else {
                cred = core::auth::ApiKeyCredentialSource::as_bearer(key, billing_kind);
            }
            break;
        case ProviderAuthStyle::QueryParam:
            cred = core::auth::ApiKeyCredentialSource::as_query_param(key);
            break;
        case ProviderAuthStyle::XApiKey:
            cred = core::auth::ApiKeyCredentialSource::as_custom_header(
                key, "x-api-key", billing_kind);
            break;
        case ProviderAuthStyle::ApiKey:
            cred = core::auth::ApiKeyCredentialSource::as_custom_header(
                key, "api-key", billing_kind);
            break;
        case ProviderAuthStyle::None:
            cred = core::auth::ApiKeyCredentialSource::none();
            break;
        }
    }

    if (builtin && builtin->registry_provider == "minimax") {
        if (api_type != ApiType::Anthropic) {
            core::logging::warn("MiniMax built-in providers require api_type anthropic; use a custom provider for another wire format.");
            return nullptr;
        }
        // Normalize once for generation, model discovery, usage scope and saved
        // continuation provenance, using the wire protocol's URL construction.
        base_url = protocols::AnthropicProtocol().build_url(base_url, {});
        base_url.resize(base_url.size() - std::string_view("/v1/messages").size());
        const bool subscription = billing_kind == core::auth::BillingKind::Subscription;
        return std::make_shared<providers::MiniMaxProvider>(providers::MiniMaxProvider::Options{
            .base_url = base_url,
            .credentials = std::move(cred),
            .model = config.model.empty()
                ? std::string(subscription ? kMiniMaxPlanDefaultModel : kMiniMaxDefaultModel)
                : config.model,
            .provider_name = std::string(name),
            .subscription = subscription,
            .default_effort = config.reasoning_effort,
            .context_window = config.context_window,
        });
    }
    // Build protocol based on api_type (and provider-specific extensions).
    std::unique_ptr<protocols::ApiProtocolBase> protocol;
    // Set by the wire that can opt a request in to credits.
    bool credits_honoured = false;
    switch (api_type) {
    case ApiType::OpenAI: {
        const std::string inferred_wire_api = infer_openai_wire_api(
            wire_api,
            canonical_type,
            base_url,
            builtin ? builtin->default_wire_api : "chat_completions");

        const OpenAIWireApi wire = parse_openai_wire_api(
            inferred_wire_api,
            "chat_completions");

        if (wire == OpenAIWireApi::Responses) {
            if (canonical_type.starts_with("grok")) {
                // Hosted web_search and x_search are on by default. The
                // configured effort is applied by the provider seam.
                protocol = std::make_unique<protocols::GrokResponsesProtocol>(
                    config.service_tier,
                    /*enable_hosted_tools=*/true);
            } else if (base_url == openai_endpoint::kChatGptCodexBaseUrl) {
                client_identity_source = make_codex_client_identity_source(config_dir);
                protocol = std::make_unique<protocols::CodexResponsesProtocol>(
                    /*include_reasoning_encrypted=*/true,
                    config.service_tier,
                    client_identity_source);
            } else {
                // Only the official API is known to accept the encrypted
                // reasoning include and `prompt_cache_options`.
                const bool official = canonical_type == "openai"
                    && openai_endpoint::is_native_openai_responses_base_url(base_url);
                if (official) {
                    // OpenAI's own failure classes and error notifications.
                    protocol = std::make_unique<protocols::OfficialOpenAIResponsesProtocol>(
                        /*include_reasoning_encrypted=*/true,
                        config.service_tier,
                        resolve_prompt_cache_ttl(config, name));
                } else {
                    protocol = std::make_unique<protocols::OpenAIResponsesProtocol>(
                        /*include_reasoning_encrypted=*/false,
                        config.service_tier);
                }
            }
        } else {
            // Grok uses a thin OpenAI-compatible extension for xAI headers,
            // errors, rate limits, and optional reasoning effort.
            if (canonical_type == "zai") {
                protocol = std::make_unique<protocols::ZaiProtocol>(
                    config.stream_usage);
            } else if (canonical_type.starts_with("grok")) {
                protocol = std::make_unique<protocols::GrokProtocol>(
                    config.stream_usage);
            } else if (canonical_type == "mistral") {
                protocol = std::make_unique<protocols::MistralProtocol>();
            } else if (is_qwen_subscription) {
                protocol = std::make_unique<protocols::QwenSubscriptionProtocol>();
            } else if (canonical_type.starts_with("mimo") || is_mimo_endpoint(base_url)) {
                // Covers every preset prefix (mimo and the three regional
                // mimo-token-plan gateways) and any user-defined provider
                // pointed at a MiMo host: all share this contract, and the
                // generic protocol would drop the reasoning replay MiMo
                // requires in thinking mode.
                protocol = std::make_unique<protocols::MimoProtocol>();
            } else {
                const auto system_layout =
                    openai_endpoint::extract_host_lower(base_url) == "api.openai.com"
                    ? Serializer::SystemPromptLayout::DynamicTail
                    : Serializer::SystemPromptLayout::Leading;
                protocol = std::make_unique<protocols::OpenAIProtocol>(
                    config.stream_usage, system_layout);
            }
        }
        break;
    }
    case ApiType::Kimi:
        // Kimi uses OpenAI wire format but requires special X-Msh-* headers
        // for OAuth authentication to work properly
        protocol = std::make_unique<protocols::KimiProtocol>(
            resolve_prompt_cache_ttl(config, name));
        break;
    case ApiType::DashScope:
        // QwenProvider owns request policy; the generic transport stays shared.
        break;
    case ApiType::Anthropic: {
        if (canonical_type == "zai-coding") {
            protocol = std::make_unique<protocols::ZaiCodingProtocol>();
            break;
        }
        protocols::ClaudeThinkingConfig thinking;
        if (config.thinking_budget > 0) {
            thinking.enabled       = true;
            thinking.budget_tokens = config.thinking_budget;
        }
        const auto host = core::utils::uri::extract_http_host(base_url);
        if ((builtin && builtin->registry_provider == "anthropic")
            || normalized_auth_type == "oauth_claude"
            || (host && core::utils::ascii::iequals(*host, "api.anthropic.com"))) {
            protocol = std::make_unique<protocols::ClaudeProtocol>(
                thinking,
                protocols::kAnthropicDefaultMaxTokens,
                resolve_claude_prompt_cache_ttl(config, name, normalized_auth_type == "oauth_claude"),
                resolve_message_threads(config, name));
        } else {
            protocol = std::make_unique<protocols::AnthropicProtocol>();
        }
        break;
    }
    case ApiType::Gemini:
        if (normalized_auth_type == "oauth_google") {
            // The gemini-cli OAuth flow Google used to support for
            // individual / Google AI Pro / Ultra accounts was deprecated;
            // "oauth_google" now signs in via the (unofficial) Antigravity
            // client and needs its request/header shape to match.
            protocol = std::make_unique<protocols::GeminiAntigravityProtocol>(
                config.use_credits.value_or(false) ? protocols::CreditSpending::AllowCredits
                                   : protocols::CreditSpending::PlanOnly);
            credits_honoured = true;
        } else {
            protocol = std::make_unique<protocols::GeminiProtocol>();
        }
        break;
    case ApiType::Ollama:
        protocol = std::make_unique<protocols::OllamaProtocol>();
        break;
    default:
        core::logging::warn(
            "Provider '{}': unhandled api_type '{}'.", name,
            core::config::to_string(api_type));
        return nullptr;
    }
    if (config.use_credits.value_or(false) && !credits_honoured) {
        core::logging::warn(
            "Provider '{}': use_credits has no effect here; only Google Antigravity "
            "(oauth_google) requests opt in to credits.", name);
    }

    std::string service_id(name);
    if (base_url == openai_endpoint::kChatGptCodexBaseUrl) {
        service_id = "openai-codex";
    } else if (api_type == ApiType::Gemini
               && normalized_auth_type == "oauth_google") {
        // Canonical catalog id: Antigravity sessions discover models through
        // the Cloud Code Assist catalog (`gemini-antigravity`), which shares
        // the Gemini api_type but not the public Gemini model list.
        service_id = core::llm::antigravity::kServiceId;
    } else if (canonical_type == "kimi") {
        if (const std::string_view resolved =
                kimi_service_id(kimi_service_for_endpoint(base_url));
            !resolved.empty()) {
            service_id = resolved;
        }
    }

    const auto context_limit = config.context_window > 0
        ? std::optional<int32_t>(config.context_window) : std::nullopt;
    if (api_type == ApiType::DashScope) {
        return std::make_shared<providers::QwenProvider>(providers::QwenProvider::Options{
            .base_url = base_url,
            .credentials = std::move(cred),
            .model = config.model,
            .provider_name = std::string(name),
            .service_id = std::move(service_id),
            .model_selector = std::move(model_catalog_selector),
            .thinking_budget = config.thinking_budget,
            .default_effort = config.reasoning_effort,
            .context_window_limit = context_limit,
            .token_plan = qwen_token_plan,
            .responses = parse_openai_wire_api(wire_api, builtin ? builtin->default_wire_api : "chat_completions")
                == OpenAIWireApi::Responses,
        });
    }

    return std::make_shared<HttpLLMProvider>(
        base_url,
        std::move(cred),
        config.model,
        std::move(protocol),
        api_type,
        std::string(name),
        std::move(client_identity_source),
        std::move(model_catalog_selector),
        std::move(service_id),
        HttpStreamTransportOptions{},
        context_limit,
        config.reasoning_effort);
}

} // namespace core::llm
