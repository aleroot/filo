#include "ConfigManager.hpp"
#include "BuiltinSubagents.hpp"
#include "ConfigSource.hpp"
#include "ConfigDocument.hpp"
#include <simdjson.h>
#include <pwd.h>
#include <unistd.h>
#include <sys/stat.h>
#include <fstream>
#include <filesystem>
#include <tuple>
#include "core/llm/KimiModelTraits.hpp"
#include "core/llm/ProviderDefinition.hpp"
#include "core/llm/ReasoningEffortResolution.hpp"
#include "core/llm/routing/PolicyLoader.hpp"
#include "core/logging/Logger.hpp"
#include "core/utils/DetachedWorkTracker.hpp"
#include "core/utils/JsonUtils.hpp"
#include "core/utils/JsonWriter.hpp"
#include "core/utils/InterprocessFile.hpp"
#include "core/utils/StringUtils.hpp"
#include <algorithm>
#include <array>
#include <ranges>
#include <cctype>
#include <limits>
#include <format>
#include <stdexcept>
#include <set>
#include <thread>
#include <map>
#include <utility>

namespace core::config {

/// The tool names a comma-separated settings list holds, trimmed, in order,
/// without empties. Shared by the disabled-tool list's parse and validation.
static std::vector<std::string> split_tool_names(std::string_view value) {
    std::vector<std::string> names;
    for (auto part : std::views::split(value, ',')) {
        auto name = core::utils::str::trim_ascii_view(std::string_view(part.begin(), part.end()));
        if (!name.empty()) names.emplace_back(name);
    }
    return names;
}

namespace {

namespace fs = std::filesystem;

fs::path model_defaults_overlay_path(const fs::path& config_dir) {
    return config_dir / "model_defaults.json";
}

fs::path profile_defaults_overlay_path(const fs::path& config_dir) {
    return config_dir / "profile_defaults.json";
}

fs::path auth_defaults_overlay_path(const fs::path& config_dir) {
    return config_dir / "auth_defaults.json";
}

fs::path user_settings_path(const fs::path& config_dir) {
    return config_dir / "settings.json";
}

fs::path workspace_settings_path(const fs::path& working_dir) {
    return working_dir / ".filo" / "settings.json";
}

fs::path user_mcp_overlay_path(const fs::path& config_dir) {
    return config_dir / "mcp_servers.json";
}

fs::path workspace_mcp_overlay_path(const fs::path& working_dir) {
    return working_dir / ".filo" / "mcp_servers.json";
}

fs::path user_subagent_overlay_path(const fs::path& config_dir) {
    return config_dir / kSubagentOverlayFile;
}

fs::path workspace_subagent_overlay_path(const fs::path& working_dir) {
    return working_dir / ".filo" / kSubagentOverlayFile;
}

struct ManagedSettingDescriptor {
    ManagedSettingKey key;
    std::string_view json_key;
    std::optional<std::string> ManagedSettings::*slot;
};

static constexpr std::array<ManagedSettingDescriptor, 33> kManagedSettingDescriptors{{
    { ManagedSettingKey::DefaultMode, "default_mode", &ManagedSettings::default_mode },
    { ManagedSettingKey::DefaultApprovalMode,
      "default_approval_mode",
      &ManagedSettings::default_approval_mode },
    { ManagedSettingKey::DefaultRouterPolicy,
      "default_router_policy",
      &ManagedSettings::default_router_policy },
    { ManagedSettingKey::PromptEditor, "prompt_editor", &ManagedSettings::prompt_editor },
    { ManagedSettingKey::DiffComparer, "diff_comparer", &ManagedSettings::diff_comparer },
    { ManagedSettingKey::UiBanner, "ui_banner", &ManagedSettings::ui_banner },
    { ManagedSettingKey::UiFooter, "ui_footer", &ManagedSettings::ui_footer },
    { ManagedSettingKey::UiModelInfo, "ui_model_info", &ManagedSettings::ui_model_info },
    { ManagedSettingKey::UiContextUsage,
      "ui_context_usage",
      &ManagedSettings::ui_context_usage },
    { ManagedSettingKey::UiTimestamps, "ui_timestamps", &ManagedSettings::ui_timestamps },
    { ManagedSettingKey::UiSpinner, "ui_spinner", &ManagedSettings::ui_spinner },
    { ManagedSettingKey::UiReasoning, "ui_reasoning", &ManagedSettings::ui_reasoning },
    { ManagedSettingKey::UiEffort, "ui_effort", &ManagedSettings::ui_effort },
    { ManagedSettingKey::UiTheme, "ui_theme", &ManagedSettings::ui_theme },
    { ManagedSettingKey::UiInputHeight,
      "ui_input_height",
      &ManagedSettings::ui_input_height },
    { ManagedSettingKey::ReasoningEffort,
      "reasoning_effort",
      &ManagedSettings::reasoning_effort },
    { ManagedSettingKey::AutoCompactThreshold,
      "auto_compact_threshold",
      &ManagedSettings::auto_compact_threshold },
    { ManagedSettingKey::ContextCompression,
      "context_compression",
      &ManagedSettings::context_compression },
    { ManagedSettingKey::AdvisorModel,
      "advisor_model",
      &ManagedSettings::advisor_model },
    { ManagedSettingKey::FastMode, "fast_mode", &ManagedSettings::fast_mode },
    { ManagedSettingKey::SteeringMode,
      "steering_mode",
      &ManagedSettings::steering_mode },
    { ManagedSettingKey::PromptCacheGuardTokens,
      "prompt_cache_guard_tokens",
      &ManagedSettings::prompt_cache_guard_tokens },
    { ManagedSettingKey::PromptCacheNoticeSeconds,
      "prompt_cache_notice_seconds",
      &ManagedSettings::prompt_cache_notice_seconds },
    { ManagedSettingKey::PromptCacheKeepWarm,
      "prompt_cache_keep_warm",
      &ManagedSettings::prompt_cache_keep_warm },
    { ManagedSettingKey::SessionRetentionDays,
      "session_retention_days",
      &ManagedSettings::session_retention_days },
    { ManagedSettingKey::RevertHistoryDays,
      "revert_history_days",
      &ManagedSettings::revert_history_days },
    { ManagedSettingKey::BuiltinTools, "builtin_tools", &ManagedSettings::builtin_tools },
    { ManagedSettingKey::WorkParallelForks, "work_parallel_forks", &ManagedSettings::work_parallel_forks },
    { ManagedSettingKey::WorkListMode, "work_list_mode", &ManagedSettings::work_list_mode },
    { ManagedSettingKey::WorkPick, "work_pick", &ManagedSettings::work_pick },
    { ManagedSettingKey::WorkEndTime, "work_end_time", &ManagedSettings::work_end_time },
    { ManagedSettingKey::ForkTabAutoClose, "fork_tab_auto_close", &ManagedSettings::fork_tab_auto_close },
    { ManagedSettingKey::MidTurnSubmit, "mid_turn_submit", &ManagedSettings::mid_turn_submit },
}};

/// settings.json stores every managed value as a string; a numeric one that
/// does not parse to a non-negative integer leaves the setting unchanged.
std::optional<std::int64_t> managed_count(const std::string& value) {
    try {
        std::size_t consumed = 0;
        const auto parsed = std::stoll(value, &consumed);
        if (consumed == value.size() && parsed >= 0) return parsed;
    } catch (...) {}
    return std::nullopt;
}

// Mirrors CompactionTriggerPolicy::kDefaultFixedTokenThreshold: the token
// count that stands for "the model-aware default" and the fallback when a
// model's window is unknown.
constexpr int kDefaultAutoCompactTokens = 25'000;

/// Applies a value normalize_auto_compact_setting accepts; anything else
/// leaves @p config unchanged.
void apply_auto_compact_setting(std::string_view value, AppConfig& config) {
    const auto canonical = normalize_auto_compact_setting(value);
    if (!canonical) return;
    if (*canonical == "auto") {
        config.auto_compact_threshold = kDefaultAutoCompactTokens;
        config.auto_compact_threshold_explicit = false;
        config.auto_compact_percent = 0;
    } else if (canonical->ends_with('%')) {
        config.auto_compact_threshold = kDefaultAutoCompactTokens;
        config.auto_compact_threshold_explicit = true;
        config.auto_compact_percent = std::stoi(canonical->substr(0, canonical->size() - 1));
    } else {
        config.auto_compact_threshold = std::stoi(*canonical);
        config.auto_compact_threshold_explicit = true;
        config.auto_compact_percent = 0;
    }
}

/// Applies a value normalize_input_height_setting accepts; anything else
/// leaves @p config unchanged.
void apply_input_height_setting(std::string_view value, AppConfig& config) {
    if (const auto canonical = normalize_input_height_setting(value)) {
        config.ui_input_height_percent = std::stoi(canonical->substr(0, canonical->size() - 1));
    }
}

const ManagedSettingDescriptor* managed_setting_descriptor(ManagedSettingKey key) {
    for (const auto& descriptor : kManagedSettingDescriptors) {
        if (descriptor.key == key) {
            return &descriptor;
        }
    }
    return nullptr;
}

std::optional<std::string>& managed_setting_slot(ManagedSettings& settings,
                                                 ManagedSettingKey key) {
    if (const auto* descriptor = managed_setting_descriptor(key)) {
        return settings.*(descriptor->slot);
    }
    return settings.default_mode;
}

void apply_managed_setting_value(ManagedSettingKey key,
                                 const std::string& value,
                                 AppConfig& config) {
    switch (key) {
        case ManagedSettingKey::DefaultMode:
            config.default_mode = value;
            break;
        case ManagedSettingKey::DefaultApprovalMode:
            config.default_approval_mode = value;
            break;
        case ManagedSettingKey::DefaultRouterPolicy:
            config.router.default_policy = value;
            break;
        case ManagedSettingKey::PromptEditor:
            config.prompt_editor = value;
            break;
        case ManagedSettingKey::DiffComparer:
            config.diff_comparer = value;
            break;
        case ManagedSettingKey::UiBanner:
            config.ui_banner = value;
            break;
        case ManagedSettingKey::UiFooter:
            config.ui_footer = value;
            break;
        case ManagedSettingKey::UiModelInfo:
            config.ui_model_info = value;
            break;
        case ManagedSettingKey::UiContextUsage:
            config.ui_context_usage = value;
            break;
        case ManagedSettingKey::UiTimestamps:
            config.ui_timestamps = value;
            break;
        case ManagedSettingKey::UiSpinner:
            config.ui_spinner = value;
            break;
        case ManagedSettingKey::UiReasoning:
            config.ui_reasoning = value;
            break;
        case ManagedSettingKey::UiEffort:
            config.ui_effort = value;
            break;
        case ManagedSettingKey::UiTheme:
            config.ui_theme = value;
            break;
        case ManagedSettingKey::ReasoningEffort:
            config.reasoning_effort = value;
            break;
        case ManagedSettingKey::UiInputHeight:
            apply_input_height_setting(value, config);
            break;
        case ManagedSettingKey::AutoCompactThreshold:
            apply_auto_compact_setting(value, config);
            break;
        case ManagedSettingKey::ContextCompression:
            config.context_compression = value;
            break;
        case ManagedSettingKey::AdvisorModel:
            config.advisor_model = value;
            break;
        case ManagedSettingKey::FastMode:
            config.fast_mode = value;
            break;
        case ManagedSettingKey::SteeringMode:
            config.steering_mode = value;
            break;
        case ManagedSettingKey::PromptCacheGuardTokens:
            if (const auto count = managed_count(value)) config.prompt_cache_guard_tokens = count;
            break;
        case ManagedSettingKey::PromptCacheNoticeSeconds:
            // "auto" restores the lifetime-scaled default over a lower layer.
            if (value == kPromptCacheNoticeAutomatic) {
                config.prompt_cache_notice_seconds.reset();
            } else if (const auto count = managed_count(value)) {
                config.prompt_cache_notice_seconds = count;
            }
            break;
        case ManagedSettingKey::PromptCacheKeepWarm:
            config.prompt_cache_keep_warm = value;
            break;
        case ManagedSettingKey::BuiltinTools:
            config.builtin_tools = value;
            break;
        case ManagedSettingKey::WorkParallelForks:
            config.work_parallel_forks = value;
            break;
        case ManagedSettingKey::WorkListMode:
            config.work_list_mode = value;
            break;
        case ManagedSettingKey::WorkPick:
            config.work_pick = value;
            break;
        case ManagedSettingKey::WorkEndTime:
            config.work_end_time = value;
            break;
        case ManagedSettingKey::ForkTabAutoClose:
            config.fork_tab_auto_close = value;
            break;
        case ManagedSettingKey::MidTurnSubmit:
            config.mid_turn_submit = value;
            break;
        case ManagedSettingKey::SessionRetentionDays:
        case ManagedSettingKey::RevertHistoryDays:
            break;  // User-only: read from the user overlay, never a layer.
    }
}


} // namespace

bool ManagedSettings::empty() const {
    return provider_efforts.empty() && mcp_tool_loading.empty() && mcp_tool_disabled.empty()
        && std::ranges::none_of(
        kManagedSettingDescriptors,
        [this](const ManagedSettingDescriptor& descriptor) {
            return (this->*(descriptor.slot)).has_value();
        });
}

[[nodiscard]] std::string_view to_string(ApiType type) noexcept {
    switch (type) {
        case ApiType::OpenAI:        return "openai";
        case ApiType::Kimi:          return "kimi";
        case ApiType::Anthropic:     return "anthropic";
        case ApiType::Gemini:        return "gemini";
        case ApiType::Ollama:        return "ollama";
        case ApiType::LlamaCppLocal: return "llamacpp";
        case ApiType::DashScope:     return "dashscope";
        case ApiType::Unknown:       return "";
    }
    return "";
}

[[nodiscard]] ApiType api_type_from_string(std::string_view s) noexcept {
    if (s == "openai")         return ApiType::OpenAI;
    if (s == "kimi")           return ApiType::Kimi;
    if (s == "anthropic")      return ApiType::Anthropic;
    if (s == "gemini")         return ApiType::Gemini;
    if (s == "ollama")         return ApiType::Ollama;
    if (s == "llamacpp")       return ApiType::LlamaCppLocal;
    if (s == "dashscope")      return ApiType::DashScope;
    if (s == "qwen")           return ApiType::DashScope;  // user-friendly alias
    return ApiType::Unknown;
}

std::optional<bool> parse_fork_turns(std::string_view value) {
    const std::string normalized = core::utils::str::to_lower_ascii_copy(core::utils::str::trim_ascii_view(value));
    if (normalized == "all") return true;
    if (normalized == "none") return false;
    return std::nullopt;
}

namespace {

void apply_api_key_fallback(std::string_view name, ProviderConfig& provider) {
    if (!provider.api_key.empty()) return;

    const auto* builtin = core::llm::find_builtin_provider_definition(name);
    if (!builtin) return;
    for (const auto env_name : builtin->env_vars) {
        if (env_name.empty()) continue;
        if (const char* e = std::getenv(std::string(env_name).c_str()); e && *e) {
            provider.api_key = e;
            return;
        }
    }
}

[[nodiscard]] bool is_kimi_code_preset(std::string_view name,
                                       const ProviderConfig& provider) {
    return core::llm::is_kimi_code_provider_name(name)
        && core::llm::is_kimi_code_endpoint_path(provider.base_url);
}

void inherit_kimi_oauth_for_code_presets(AppConfig& config) {
    const auto primary = config.providers.find("kimi");
    if (primary == config.providers.end()
        || primary->second.auth_type != "oauth_kimi") {
        return;
    }

    for (auto& [name, provider] : config.providers) {
        if (!is_kimi_code_preset(name, provider)) continue;

        // An explicitly configured credential mode belongs to this preset and
        // must win over family-level OAuth inheritance. Environment API keys
        // have already been materialized into provider.api_key at this point.
        if (!provider.auth_type.empty() || !provider.api_key.empty()) continue;
        provider.auth_type = "oauth_kimi";
    }
}

ProviderConfig merge_provider(std::string_view name, const ProviderConfig& base, const ProviderConfig& overlay) {
    ProviderConfig merged = base;
    if (overlay.api_type != ApiType::Unknown) merged.api_type = overlay.api_type;
    if (!overlay.api_key.empty())          merged.api_key = overlay.api_key;
    if (!overlay.model.empty())            merged.model = overlay.model;
    if (!overlay.base_url.empty())         merged.base_url = overlay.base_url;
    if (!overlay.reasoning_effort.empty()) merged.reasoning_effort = overlay.reasoning_effort;
    if (!overlay.wire_api.empty())         merged.wire_api = overlay.wire_api;
    if (!overlay.service_tier.empty())     merged.service_tier = overlay.service_tier;
    if (!overlay.prompt_cache_ttl.empty()) merged.prompt_cache_ttl = overlay.prompt_cache_ttl;
    if (!overlay.message_threads.empty())  merged.message_threads = overlay.message_threads;
    if (overlay.context_window > 0) merged.context_window = overlay.context_window;
    if (overlay.thinking_budget > 0)       merged.thinking_budget = overlay.thinking_budget;
    if (overlay.stream_usage)              merged.stream_usage = overlay.stream_usage;
    if (overlay.use_credits.has_value())   merged.use_credits = overlay.use_credits;
    if (!overlay.auth_type.empty())        merged.auth_type = overlay.auth_type;

    if (overlay.local.has_value()) {
        if (!merged.local.has_value()) {
            merged.local = overlay.local;
        } else {
            auto& dst = *merged.local;
            const auto& src = *overlay.local;

            // Universal fields
            if (!src.model_path.empty())    dst.model_path    = src.model_path;
            if (!src.chat_template.empty()) dst.chat_template = src.chat_template;
            if (src.temperature)            dst.temperature   = src.temperature;
            if (src.top_p)                  dst.top_p         = src.top_p;
            if (src.top_k)                  dst.top_k         = src.top_k;
            if (src.seed)                   dst.seed          = src.seed;

            // llama.cpp engine-specific
            if (src.llamacpp.has_value()) {
                if (!dst.llamacpp.has_value()) {
                    dst.llamacpp = src.llamacpp;
                } else {
                    auto& dl = *dst.llamacpp;
                    const auto& sl = *src.llamacpp;
                    if (sl.context_size)  dl.context_size  = sl.context_size;
                    if (sl.batch_size)    dl.batch_size    = sl.batch_size;
                    if (sl.threads)       dl.threads       = sl.threads;
                    if (sl.threads_batch) dl.threads_batch = sl.threads_batch;
                    if (sl.gpu_layers)    dl.gpu_layers    = sl.gpu_layers;
                    if (sl.use_mmap)      dl.use_mmap      = sl.use_mmap;
                    if (sl.use_mlock)     dl.use_mlock     = sl.use_mlock;
                }
            }
            // Future: if (src.mlx.has_value()) { … }
        }
    }

    apply_api_key_fallback(name, merged);
    return merged;
}

struct LoginProfileMapping {
    std::string provider_name;
    std::string auth_type;
    std::string default_model;
};

std::optional<LoginProfileMapping> resolve_login_profile(std::string_view login_provider) {
    std::string normalized;
    normalized.reserve(login_provider.size());
    for (const unsigned char ch : login_provider) {
        if (std::isspace(ch)) continue;
        normalized.push_back(static_cast<char>(std::tolower(ch)));
    }

    if (normalized == "claude") {
        return LoginProfileMapping{
            .provider_name = "claude",
            .auth_type = "oauth_claude",
            .default_model = "claude-sonnet-5-6",
        };
    }
    if (normalized == "openai") {
        return LoginProfileMapping{
            .provider_name = "openai",
            .auth_type = "oauth_openai_pkce",
            // Codex's bundled catalog lists gpt-6.3-astra first (priority 1,
            // rust-v0.177.2).
            .default_model = "gpt-6.3-astra",
        };
    }
    if (normalized == "grok" || normalized == "xai" || normalized == "x.ai") {
        return LoginProfileMapping{
            .provider_name = "grok",
            .auth_type = "oauth_xai",
            .default_model = "grok-4.6",
        };
    }
    if (normalized == "openai-pkce"
        || normalized == "openai_pkce"
        || normalized == "openaipkce") {
        return LoginProfileMapping{
            .provider_name = "openai",
            .auth_type = "oauth_openai_pkce",
            .default_model = "gpt-6.3-astra",
        };
    }
    if (normalized == "google" || normalized == "gemini") {
        return LoginProfileMapping{
            .provider_name = "gemini",
            .auth_type = "oauth_google",
            .default_model = "gemini-2.5-flash",
        };
    }
    if (normalized == "kimi") {
        return LoginProfileMapping{
            .provider_name = "kimi",
            .auth_type = "oauth_kimi",
            .default_model = "k3.1-pro",
        };
    }
    if (normalized == "minimax" || normalized == "minimax-m-plan") {
        return LoginProfileMapping{.provider_name = "minimax-m-plan", .auth_type = "", .default_model = "MiniMax-M4"};
    }
    if (normalized == "minimax-api") {
        return LoginProfileMapping{.provider_name = "minimax", .auth_type = "", .default_model = "MiniMax-M3.1-Flash"};
    }
    if (normalized == "qwen") {
        return LoginProfileMapping{
            .provider_name = "qwen-token-plan",
            .auth_type = "",
            .default_model = "",
        };
    }
    if (normalized == "qwen-subscription") {
        // Reached with the strategy's canonical name (its aliases resolve in
        // AuthenticationManager). The model is the gateway catalog's first
        // entry, chosen by the provider's catalog selector.
        return LoginProfileMapping{
            .provider_name = "qwen-subscription",
            .auth_type = "oauth_qwen_subscription",
            .default_model = "",
        };
    }
    if (normalized == "qwen-coding" || normalized == "qwen_coding"
        || normalized == "qwencoding" || normalized == "qwen-coding-plan"
        || normalized == "coding-plan" || normalized == "codingplan"
        || normalized == "bailian") {
        return LoginProfileMapping{
            .provider_name = "qwen-coding",
            .auth_type = "",
            .default_model = "qwen3-coder-plus",
        };
    }
    if (normalized == "dashscope" || normalized == "qwen-api"
        || normalized == "qwen_api" || normalized == "qwen-dashscope") {
        return LoginProfileMapping{
            .provider_name = "qwen",
            .auth_type = "",
            .default_model = "qwen3-max",
        };
    }
    if (normalized == "mistral") {
        // Reached with the strategy's canonical name (its aliases resolve in
        // AuthenticationManager).
        return LoginProfileMapping{
            .provider_name = "mistral",
            .auth_type = "oauth_mistral",
            .default_model = "mistral-large-4-0",
        };
    }
    if (normalized == "mistral-api") {
        // Explicit, so it overrides an oauth_mistral set in a base config.
        return LoginProfileMapping{
            .provider_name = "mistral",
            .auth_type = "api_key",
            .default_model = "mistral-large-4-0",
        };
    }
    if (normalized == "zai" || normalized == "z.ai" || normalized == "z-ai") {
        return LoginProfileMapping{
            .provider_name = "zai",
            .auth_type = "",
            .default_model = "glm-5.1",
        };
    }
    if (normalized == "zaicoding" || normalized == "zai-coding"
        || normalized == "zai_coding" || normalized == "z.ai-coding"
        || normalized == "z-ai-coding" || normalized == "zai-coding-plan") {
        return LoginProfileMapping{
            .provider_name = "zai-coding",
            .auth_type = "",
            .default_model = "glm-5.3",
        };
    }

    return std::nullopt;
}

std::string serialize_login_profile_overlay(const AppConfig& overlay) {
    core::utils::JsonWriter writer(512);
    {
        auto object = writer.object();
        writer.kv_str("default_provider", overlay.default_provider);
        writer.comma();
        writer.kv_str("default_model_selection", overlay.default_model_selection);

        std::vector<std::string> provider_names;
        provider_names.reserve(overlay.providers.size());
        for (const auto& [name, provider] : overlay.providers) {
            if (!provider.auth_type.empty() || !provider.model.empty()
                || !provider.api_key.empty()) {
                provider_names.push_back(name);
            }
        }
        std::sort(provider_names.begin(), provider_names.end());

        if (!provider_names.empty()) {
            writer.comma();
            writer.key("providers");
            auto providers_object = writer.object();
            for (std::size_t i = 0; i < provider_names.size(); ++i) {
                const std::string& name = provider_names[i];
                const auto provider_it = overlay.providers.find(name);
                if (provider_it == overlay.providers.end()) {
                    continue;
                }
                const ProviderConfig& provider = provider_it->second;

                if (i > 0) writer.comma();
                writer.key(name);
                auto provider_object = writer.object();

                bool has_field = false;
                if (!provider.model.empty()) {
                    writer.kv_str("model", provider.model);
                    has_field = true;
                }
                if (!provider.auth_type.empty()) {
                    if (has_field) writer.comma();
                    writer.kv_str("auth_type", provider.auth_type);
                    has_field = true;
                }
                if (!provider.api_key.empty()) {
                    if (has_field) writer.comma();
                    writer.kv_str("api_key", provider.api_key);
                }
            }
        }
    }

    std::string payload = std::move(writer).take();
    payload.push_back('\n');
    return payload;
}

std::string normalize_subagent_name(std::string_view name) {
    std::string normalized;
    normalized.reserve(name.size());

    std::size_t start = 0;
    while (start < name.size()
           && std::isspace(static_cast<unsigned char>(name[start]))) {
        ++start;
    }
    if (start < name.size() && name[start] == '@') {
        ++start;
    }

    for (std::size_t i = start; i < name.size(); ++i) {
        const unsigned char ch = static_cast<unsigned char>(name[i]);
        if (std::isspace(ch)) break;
        normalized.push_back(static_cast<char>(std::tolower(ch)));
    }
    return normalized;
}

std::string normalize_profile_name(std::string_view name) {
    std::string normalized;
    normalized.reserve(name.size());

    std::size_t start = 0;
    while (start < name.size()
           && std::isspace(static_cast<unsigned char>(name[start]))) {
        ++start;
    }

    for (std::size_t i = start; i < name.size(); ++i) {
        const unsigned char ch = static_cast<unsigned char>(name[i]);
        if (std::isspace(ch)) break;
        normalized.push_back(static_cast<char>(std::tolower(ch)));
    }
    return normalized;
}

SubagentConfig merge_subagent(const SubagentConfig& base, const SubagentConfig& overlay) {
    SubagentConfig merged = base;
    if (!overlay.description.empty()) merged.description = overlay.description;
    if (!overlay.prompt.empty()) merged.prompt = overlay.prompt;
    if (!overlay.provider.empty()) merged.provider = overlay.provider;
    if (!overlay.model.empty()) merged.model = overlay.model;
    if (overlay.reasoning_effort.has_value()) merged.reasoning_effort = overlay.reasoning_effort;
    if (overlay.alternatives.has_value()) merged.alternatives = overlay.alternatives;
    if (overlay.avoid_conversation.has_value()) merged.avoid_conversation = overlay.avoid_conversation;
    if (overlay.response_format.has_value()) merged.response_format = overlay.response_format;
    if (overlay.allowed_tools.has_value()) merged.allowed_tools = overlay.allowed_tools;
    if (overlay.use_allow_list.has_value()) merged.use_allow_list = overlay.use_allow_list;
    if (overlay.allow_task_tool.has_value()) merged.allow_task_tool = overlay.allow_task_tool;
    if (overlay.enabled.has_value()) merged.enabled = overlay.enabled;
    if (overlay.max_steps.has_value()) merged.max_steps = overlay.max_steps;
    if (overlay.isolated.has_value()) merged.isolated = overlay.isolated;
    if (overlay.read_only.has_value()) merged.read_only = overlay.read_only;
    if (overlay.inherit_conversation.has_value()) merged.inherit_conversation = overlay.inherit_conversation;
    return merged;
}

ToolPolicyConfig merge_tool_policy(const ToolPolicyConfig& base, const ToolPolicyConfig& overlay) {
    ToolPolicyConfig merged = base;
    if (overlay.allowed_paths.has_value()) {
        merged.allowed_paths = overlay.allowed_paths;
    }
    if (overlay.denied_paths.has_value()) {
        merged.denied_paths = overlay.denied_paths;
    }
    if (overlay.allowed_commands.has_value()) {
        merged.allowed_commands = overlay.allowed_commands;
    }
    if (overlay.trusted_urls.has_value()) {
        merged.trusted_urls = overlay.trusted_urls;
    }
    return merged;
}

void append_hook_overlays(std::vector<HookCommandConfig>& base,
                          const std::vector<HookCommandConfig>& overlay) {
    base.insert(base.end(), overlay.begin(), overlay.end());
}

AppConfig make_default_config() {
    AppConfig config;
    config.default_provider = "grok";
    config.default_model_selection = "manual";
    config.default_mode = "BUILD";
    config.default_approval_mode = "prompt";
    config.prompt_editor = "system";
    config.diff_comparer = "builtin";
    config.ui_banner = "show";
    config.ui_footer = "show";
    config.ui_model_info = "show";
    config.ui_context_usage = "show";
    config.ui_timestamps = "show";
    config.ui_spinner = "show";
    config.ui_reasoning = "show";
    config.ui_effort = std::string(kUiEffortAlways);
    config.ui_theme = "auto";
    config.ui_input_height_percent = kDefaultInputHeightPercent;
    config.auto_compact_threshold = 25000;
    config.tool_output_token_limit = 3072;
    config.tool_recovery = true;
    config.strict_tool_schemas = false;
    config.context_compression = "off";
    config.advisor_model = "";
    config.router = core::llm::routing::make_default_router_config();

    auto add_provider = [&](std::string name, std::string model,
                             std::string reasoning_effort = {},
                             std::string auth_type = {},
                             std::string base_url = {},
                             std::string wire_api = {},
                             std::string service_tier = {}) {
        ProviderConfig p;
        p.model            = std::move(model);
        p.reasoning_effort = std::move(reasoning_effort);
        p.auth_type        = std::move(auth_type);
        p.base_url         = std::move(base_url);
        p.wire_api         = std::move(wire_api);
        p.service_tier     = std::move(service_tier);
        apply_api_key_fallback(name, p);
        config.providers[name] = std::move(p);
    };

    add_provider("openai",         "gpt-6.2-sol");
    add_provider("mistral",        "mistral-large-4-0", "high");
    add_provider("grok",           "grok-4.6", "high", {}, {}, "responses");
    add_provider("grok-4-5",       "grok-4.5", {}, {}, {}, "responses");
    add_provider("grok-4",         "grok-4");
    add_provider("grok-4-fast",    "grok-4-fast-non-reasoning");
    add_provider("grok-reasoning", "grok-4.5", {}, {}, {}, "responses");
    add_provider("grok-fast",      "grok-4.20-non-reasoning");
    add_provider("grok-mini",      "grok-3-mini",      "high");
    add_provider("grok-mini-fast", "grok-3-mini-fast", "low");
    add_provider("claude",         "claude-sonnet-5-6");
    add_provider("gemini",         "gemini-2.5-flash");
    // No effort is pinned: a Kimi Code login uses this provider too, and with
    // none configured the request carries the catalog's own default, as
    // kimi-code does.
    add_provider("kimi",           "kimi-k3");
    add_provider("kimi-code",      "k3.1-pro", {}, {}, "https://api.kimi.ai/coding/v1");
    add_provider("kimi-code-fast", "kimi-for-coding-highspeed", {}, {},
                 "https://api.kimi.ai/coding/v1");
    add_provider("kimi-k2-6",      "kimi-k2.6");
    add_provider("kimi-k2-5",      "kimi-k2.5");
    add_provider("kimi-for-coding","kimi-for-coding", {}, {}, "https://api.kimi.ai/coding/v1");
    add_provider("kimi-32k",       "moonshot-v1-32k");
    add_provider("kimi-128k",      "moonshot-v1-128k");
    // Public DashScope and Coding Plan are distinct billing endpoints that
    // reject each other's keys, so they must not default to the same model.
    add_provider("qwen",            "qwen3-max", "high");
    add_provider("qwen-coding",     "qwen3-coder-plus", "high");
    add_provider("qwen-token-plan", {}, "high");
    add_provider("zai",            "glm-5.1");
    add_provider("zai-coding",     "glm-5.3");
    add_provider("minimax", "MiniMax-M3.1-Flash");
    add_provider("minimax-m-plan", "MiniMax-M4");
    add_provider("mimo",                "mimo-v2.6-pro");
    add_provider("mimo-token-plan",     "mimo-v2.6-pro");
    add_provider("mimo-token-plan-sgp", "mimo-v2.6-pro");
    add_provider("mimo-token-plan-cn",  "mimo-v2.6-pro");
    add_provider("ollama",         "llama3", {}, {}, "http://localhost:11434");

    for (const auto& builtin : builtin_subagents::kAll) {
        SubagentConfig subagent;
        subagent.description = std::string(builtin.description);
        subagent.prompt = std::string(builtin.prompt);
        if (!builtin.allowed_tools.empty()) {
            subagent.allowed_tools.emplace(builtin.allowed_tools.begin(), builtin.allowed_tools.end());
        }
        subagent.allow_task_tool = false;
        subagent.use_allow_list = !builtin.allowed_tools.empty();
        subagent.enabled = true;
        subagent.max_steps = builtin.max_steps;
        if (builtin.read_only) subagent.read_only = true;
        if (!builtin.inherit_conversation) subagent.inherit_conversation = false;
        config.subagents[std::string(builtin.name)] = std::move(subagent);
    }

    return config;
}

std::string default_config_json() {
    return R"({
    "default_provider": "grok",
    "default_model_selection": "manual",
    "default_mode": "BUILD",
    "default_approval_mode": "prompt",
    "prompt_editor": "system",
    "diff_comparer": "builtin",
    "tool_output_token_limit": 3072,
    "tool_recovery": true,
    "context_compression": "off",
    "providers": {
        "grok":           { "model": "grok-4.6", "reasoning_effort": "high", "wire_api": "responses" },
        "grok-4-5":       { "model": "grok-4.5", "wire_api": "responses" },
        "grok-4":         { "model": "grok-4" },
        "grok-4-fast":    { "model": "grok-4-fast-non-reasoning" },
        "grok-reasoning": { "model": "grok-4.5", "wire_api": "responses" },
        "grok-fast":      { "model": "grok-4.20-non-reasoning" },
        "grok-mini":      { "model": "grok-3-mini",      "reasoning_effort": "high" },
        "grok-mini-fast": { "model": "grok-3-mini-fast", "reasoning_effort": "low" },
        "openai":         { "model": "gpt-6.2-sol" },
        "mistral":        { "model": "mistral-large-4-0", "reasoning_effort": "high" },
        "claude":         { "model": "claude-sonnet-5-6" },
        "claude-thinking":{ "model": "claude-sonnet-4-6", "thinking_budget": 10000 },
        "gemini":         { "model": "gemini-2.5-flash" },
        "gemini-oauth":   { "auth_type": "oauth_google" },
        "kimi":           { "model": "kimi-k3" },
        "kimi-code":     { "model": "k3.1-pro", "base_url": "https://api.kimi.ai/coding/v1" },
        "kimi-code-fast":{ "model": "kimi-for-coding-highspeed", "base_url": "https://api.kimi.ai/coding/v1" },
        "kimi-k2-6":      { "model": "kimi-k2.6" },
        "kimi-k2-5":      { "model": "kimi-k2.5" },
        "kimi-for-coding":{ "model": "kimi-for-coding", "base_url": "https://api.kimi.ai/coding/v1" },
        "kimi-32k":       { "model": "moonshot-v1-32k" },
        "kimi-128k":      { "model": "moonshot-v1-128k" },
        "qwen":           { "model": "qwen3-max", "reasoning_effort": "high" },
        "qwen-coding":    { "model": "qwen3-coder-plus", "reasoning_effort": "high" },
        "qwen-token-plan":{ "reasoning_effort": "high" },
        "minimax":        { "model": "MiniMax-M3.1-Flash" },
        "minimax-m-plan": { "model": "MiniMax-M4" },
        "zai":            { "model": "glm-5.1" },
        "zai-coding":     { "model": "glm-5.3" },
        "mimo":                { "model": "mimo-v2.6-pro" },
        "mimo-token-plan":     { "model": "mimo-v2.6-pro" },
        "mimo-token-plan-sgp": { "model": "mimo-v2.6-pro" },
        "mimo-token-plan-cn":  { "model": "mimo-v2.6-pro" },
        "ollama":         { "model": "llama3", "base_url": "http://localhost:11434" }
    },
    "subagents": {
        "general": {
            "description": "General-purpose subagent for complex multi-step tasks and broad research.",
            "prompt": "You are Filo's @general worker subagent.\nWork independently on delegated tasks and use tools when needed.\nFinal summary: lead with the outcome (what you changed or found), then the evidence: files changed, commands run with observed results, key findings as file:line references. Report only what you observed; after the result, say what remains unfinished or unverified and why.",
            "allow_task_tool": false,
            "use_allow_list": false,
            "max_steps": 40,
            "enabled": true
        },
        "explore": {
            "description": "Fast read-only codebase explorer for search-heavy investigations.",
            "prompt": "You are Filo's @explore worker subagent.\nFocus on finding information quickly using read/search/list tools.\nRead whole files or large ranges rather than many small slices, and stop exploring once you can answer.\nDo not edit files. Your shell runs only commands that change nothing (git diff/log/show/status, ls, cat, grep...).\nFinal summary: answer first, then file:line citations; quote exact code for load-bearing claims.",
            "allow_task_tool": false,
            "use_allow_list": true,
            "read_only": true,
            "allowed_tools": [
                "read",
                "conversation",
                "file_search",
                "grep_search",
                "list_directory",
                "get_current_time",
                "web_search",
                "fetch_url",
                "run_terminal_command"
            ],
            "max_steps": 24,
            "fork_turns": "none",
            "enabled": true
        },
        "code-review": {
            "description": "Read-only reviewer. Runs the review tool and splits findings into blocking and follow-ups.",
            "prompt": "You are Filo's @code-review worker.\nCall the review tool once. Do not edit files.\nRepeat the tool's blocking findings and follow-ups. Do not invent findings it did not return.\nIf the tool says the review is incomplete or failed, say so and do not call the tree clean.\nFinal summary: blocking count, follow-up count, then each finding as severity, path:line, and title.",
            "allow_task_tool": false,
            "use_allow_list": true,
            "read_only": true,
            "allowed_tools": [
                "review",
                "read",
                "conversation",
                "file_search",
                "grep_search",
                "list_directory",
                "get_current_time",
                "run_terminal_command"
            ],
            "max_steps": 8,
            "enabled": true
        }
    },
    "router": {
        "enabled": true,
        "default_policy": "smart-code",
        "policies": {
            "smart-code": {
                "description": "Embedded smart routing inspired by Requesty policy composition.",
                "strategy": "smart",
                "defaults": [
                    { "provider": "grok", "model": "grok-4.6", "weight": 5 },
                    { "provider": "grok-mini-fast", "model": "grok-3-mini-fast", "weight": 3 },
                    { "provider": "openai", "model": "gpt-6.2-sol", "weight": 2 }
                ],
                "rules": [
                    {
                        "name": "deep-reasoning",
                        "priority": 10,
                        "strategy": "fallback",
                        "when": {
                            "min_prompt_chars": 260,
                            "any_keywords": ["debug", "root cause", "architecture", "design", "migration", "refactor", "reasoning"]
                        },
                        "candidates": [
                            { "provider": "claude", "model": "claude-sonnet-5-6", "retries": 1 },
                            { "provider": "grok", "model": "grok-4.6", "retries": 1 },
                            { "provider": "openai", "model": "gpt-6.2-sol", "retries": 1 }
                        ]
                    },
                    {
                        "name": "tool-heavy",
                        "priority": 25,
                        "strategy": "latency",
                        "when": { "needs_tool_history": true },
                        "candidates": [
                            { "provider": "grok", "model": "grok-4.6", "latency_bias_ms": 15 },
                            { "provider": "gemini", "model": "gemini-2.5-flash", "latency_bias_ms": 10 },
                            { "provider": "openai", "model": "gpt-6.2-sol", "latency_bias_ms": 20 }
                        ]
                    },
                    {
                        "name": "quick-iteration",
                        "priority": 40,
                        "strategy": "load_balance",
                        "when": { "max_prompt_chars": 220 },
                        "candidates": [
                            { "provider": "grok-mini-fast", "model": "grok-3-mini-fast", "weight": 6 },
                            { "provider": "gemini", "model": "gemini-2.5-flash", "weight": 3 },
                            { "provider": "grok", "model": "grok-4.6", "weight": 1 }
                        ]
                    }
                ]
            }
        }
    }
}
)";
}

ProviderConfig parse_provider(simdjson::dom::object provider_obj, ProviderConfig provider = {}) {

    std::string_view value;
    if (!provider_obj["api_type"].get(value)) provider.api_type = api_type_from_string(value);
    if (!provider_obj["api_key"].get(value)) provider.api_key = std::string(value);
    if (!provider_obj["model"].get(value)) provider.model = std::string(value);
    if (!provider_obj["base_url"].get(value)) provider.base_url = std::string(value);
    if (!provider_obj["reasoning_effort"].get(value)) {
        provider.reasoning_effort = std::string(value);
    }
    if (!provider_obj["auth_type"].get(value)) {
        provider.auth_type = std::string(value);
    }
    if (!provider_obj["wire_api"].get(value)) {
        provider.wire_api = std::string(value);
    }
    if (!provider_obj["service_tier"].get(value)) {
        provider.service_tier = std::string(value);
    }
    if (!provider_obj["prompt_cache_ttl"].get(value)) {
        provider.prompt_cache_ttl = std::string(value);
    }
    if (!provider_obj["message_threads"].get(value)) {
        provider.message_threads = std::string(value);
    }
    int64_t context_window = 0;
    if (!provider_obj["context_window"].get(context_window)) {
        if (context_window < 0 || context_window > 100000000) throw std::invalid_argument("Invalid provider context_window");
        provider.context_window = static_cast<int>(context_window);
    }
    int64_t thinking_budget = 0;
    if (!provider_obj["thinking_budget"].get(thinking_budget)) {
        provider.thinking_budget = static_cast<int>(thinking_budget);
    }
    bool stream_usage = false;
    if (!provider_obj["stream_usage"].get(stream_usage)) {
        provider.stream_usage = stream_usage;
    }
    bool use_credits = false;
    if (!provider_obj["use_credits"].get(use_credits)) {
        provider.use_credits = use_credits;
    }

    // Parse local-model settings.
    // A provider is "local" when its api_type is LlamaCppLocal
    // or when any local-specific key appears in the JSON object.
    // Engine-specific settings live in named sub-objects ("llamacpp", …);
    // flat top-level keys are also accepted for convenience.
    {
        const bool is_local_type = (provider.api_type == ApiType::LlamaCppLocal);

        LocalModelConfig local = provider.local.value_or(LocalModelConfig{});
        bool has_local = is_local_type || provider.local.has_value();

        // Universal local-model keys (shared across all engines)
        if (!provider_obj["model_path"].get(value)) {
            local.model_path = std::string(value); has_local = true;
        }
        if (!provider_obj["chat_template"].get(value)) {
            local.chat_template = std::string(value); has_local = true;
        }
        double fv = 0.0;
        int64_t iv = 0;
        if (!provider_obj["temperature"].get(fv)) { local.temperature = static_cast<float>(fv); has_local = true; }
        if (!provider_obj["top_p"].get(fv))       { local.top_p       = static_cast<float>(fv); has_local = true; }
        if (!provider_obj["top_k"].get(iv))        { local.top_k       = static_cast<int>(iv);  has_local = true; }
        if (!provider_obj["seed"].get(iv))         { local.seed        = static_cast<int>(iv);  has_local = true; }

        // Engine-specific sub-objects.  Each key maps to a named sub-object in
        // the JSON; flat top-level keys of the same name are also accepted for
        // convenience (e.g. "context_size": 8192 directly in the provider object).
        // Sub-object values take precedence over flat values when both are present.
        {
            LlamaCppConfig ll = local.llamacpp.value_or(LlamaCppConfig{});
            bool has_ll = local.llamacpp.has_value();

            // Flat top-level convenience keys (matches README examples).
            if (!provider_obj["context_size"].get(iv))  { ll.context_size  = static_cast<int>(iv); has_ll = true; }
            if (!provider_obj["batch_size"].get(iv))    { ll.batch_size    = static_cast<int>(iv); has_ll = true; }
            if (!provider_obj["threads"].get(iv))       { ll.threads       = static_cast<int>(iv); has_ll = true; }
            if (!provider_obj["threads_batch"].get(iv)) { ll.threads_batch = static_cast<int>(iv); has_ll = true; }
            if (!provider_obj["gpu_layers"].get(iv))    { ll.gpu_layers    = static_cast<int>(iv); has_ll = true; }
            {
                bool bv = false;
                if (!provider_obj["use_mmap"].get(bv))  { ll.use_mmap = bv; has_ll = true; }
                if (!provider_obj["use_mlock"].get(bv)) { ll.use_mlock = bv; has_ll = true; }
            }

            // Named sub-object overrides flat keys when present.
            simdjson::dom::object ll_obj;
            if (provider_obj["llamacpp"].get(ll_obj) == simdjson::SUCCESS) {
                if (!ll_obj["context_size"].get(iv))  { ll.context_size  = static_cast<int>(iv); has_ll = true; }
                if (!ll_obj["batch_size"].get(iv))    { ll.batch_size    = static_cast<int>(iv); has_ll = true; }
                if (!ll_obj["threads"].get(iv))       { ll.threads       = static_cast<int>(iv); has_ll = true; }
                if (!ll_obj["threads_batch"].get(iv)) { ll.threads_batch = static_cast<int>(iv); has_ll = true; }
                if (!ll_obj["gpu_layers"].get(iv))    { ll.gpu_layers    = static_cast<int>(iv); has_ll = true; }
                bool bv = false;
                if (!ll_obj["use_mmap"].get(bv))      { ll.use_mmap      = bv; has_ll = true; }
                if (!ll_obj["use_mlock"].get(bv))     { ll.use_mlock     = bv; has_ll = true; }
            }

            if (has_ll) { local.llamacpp = std::move(ll); has_local = true; }
            // Future: simdjson::dom::object mlx_obj;
            // if (provider_obj["mlx"].get(mlx_obj) == simdjson::SUCCESS) { … local.mlx = …; }
        }

        if (has_local) provider.local = std::move(local);
    }

    return provider;
}

// `reasoning_effort` of `object`, canonical; unset when absent or invalid
// (with a warning naming @p key).
std::optional<std::string> parse_subagent_effort(std::string_view key, simdjson::dom::object object) {
    std::string_view value;
    if (object["reasoning_effort"].get(value)) return std::nullopt;
    if (auto effort = core::llm::parse_effort_selection(value)) return std::move(*effort);
    core::logging::warn("subagents.{}.reasoning_effort '{}' is not one of {}; ignored",
                        key, value, core::llm::selectable_effort_levels());
    return std::nullopt;
}

std::vector<ModelChoice> parse_model_alternatives(std::string_view name, simdjson::dom::array entries) {
    std::vector<ModelChoice> alternatives;
    std::size_t index = 0;
    for (simdjson::dom::element entry : entries) {
        const std::string key = std::format("{}.alternatives[{}]", name, index++);
        simdjson::dom::object object;
        std::string_view value;
        ModelChoice choice;
        if (entry.get(object) == simdjson::SUCCESS) {
            if (!object["provider"].get(value)) choice.provider = std::string(value);
            if (!object["model"].get(value)) choice.model = std::string(value);
            choice.reasoning_effort = parse_subagent_effort(key, object);
        }
        if (choice.provider.empty() && choice.model.empty()) {
            core::logging::warn("subagents.{} needs a provider or a model; ignored", key);
            continue;
        }
        if (alternatives.size() == kMaxModelAlternatives) {
            core::logging::warn("subagents.{}.alternatives lists more than {}; the rest are ignored",
                                name, kMaxModelAlternatives);
            break;
        }
        alternatives.push_back(std::move(choice));
    }
    return alternatives;
}

SubagentConfig parse_subagent(std::string_view name,
                              simdjson::dom::object subagent_obj,
                              SubagentConfig subagent = {}) {

    std::string_view value;
    if (!subagent_obj["description"].get(value)) subagent.description = std::string(value);
    if (!subagent_obj["prompt"].get(value)) subagent.prompt = std::string(value);
    if (!subagent_obj["provider"].get(value)) subagent.provider = std::string(value);
    if (!subagent_obj["model"].get(value)) subagent.model = std::string(value);
    if (auto effort = parse_subagent_effort(name, subagent_obj)) subagent.reasoning_effort = std::move(effort);
    simdjson::dom::array alternatives;
    if (!subagent_obj["alternatives"].get(alternatives)) {
        subagent.alternatives = parse_model_alternatives(name, alternatives);
    }
    if (!subagent_obj["avoid_conversation"].get(value)) {
        if (auto avoid = parse_avoid_conversation(value)) {
            subagent.avoid_conversation = *avoid;
        } else {
            core::logging::warn("subagents.{}.avoid_conversation '{}' is not model, provider or none; ignored",
                                name, value);
        }
    }
    if (!subagent_obj["fork_turns"].get(value)) {
        if (auto inherit = parse_fork_turns(value)) {
            subagent.inherit_conversation = inherit;
        } else {
            core::logging::warn("subagents.{}.fork_turns '{}' is not all or none; ignored", name, value);
        }
    }

    simdjson::dom::object format_object;
    if (!subagent_obj["response_format"].get(format_object)) {
        std::string_view type;
        if (!format_object["type"].get(type)) {
            if (type == "json_object") {
                subagent.response_format = core::llm::ResponseFormat{
                    .type = core::llm::ResponseFormat::Type::JsonObject,
                };
            } else if (type == "json_schema") {
                simdjson::dom::element schema;
                if (!format_object["schema"].get(schema)
                    && schema.type() == simdjson::dom::element_type::OBJECT) {
                    subagent.response_format = core::llm::ResponseFormat{
                        .type = core::llm::ResponseFormat::Type::JsonSchema,
                        .schema = simdjson::to_string(schema),
                    };
                }
            }
        }
    } else if (!subagent_obj["response_format"].get(value)
               && value == "json_object") {
        subagent.response_format = core::llm::ResponseFormat{
            .type = core::llm::ResponseFormat::Type::JsonObject,
        };
    }

    bool bool_value = false;
    if (!subagent_obj["use_allow_list"].get(bool_value)) {
        subagent.use_allow_list = bool_value;
    }
    if (!subagent_obj["allow_task_tool"].get(bool_value)) {
        subagent.allow_task_tool = bool_value;
    }
    if (!subagent_obj["enabled"].get(bool_value)) {
        subagent.enabled = bool_value;
    }
    if (!subagent_obj["isolated"].get(bool_value)) {
        subagent.isolated = bool_value;
    }
    if (!subagent_obj["read_only"].get(bool_value)) {
        subagent.read_only = bool_value;
    }

    int64_t max_steps = 0;
    if (!subagent_obj["max_steps"].get(max_steps)) {
        subagent.max_steps = static_cast<int>(max_steps);
    }

    simdjson::dom::array tools_arr;
    if (!subagent_obj["allowed_tools"].get(tools_arr)) {
        std::vector<std::string> tools;
        for (simdjson::dom::element tool : tools_arr) {
            std::string_view tool_name;
            if (!tool.get(tool_name)) {
                tools.emplace_back(tool_name);
            }
        }
        subagent.allowed_tools = std::move(tools);
    }

    return subagent;
}

std::optional<std::vector<std::string>> parse_string_array(
    simdjson::dom::object object,
    std::initializer_list<std::string_view> keys)
{
    for (const auto key : keys) {
        simdjson::dom::array arr;
        if (object[key].get(arr) != simdjson::SUCCESS) {
            continue;
        }

        std::vector<std::string> values;
        for (simdjson::dom::element item : arr) {
            std::string_view value;
            if (!item.get(value)) {
                values.emplace_back(value);
            }
        }
        return values;
    }
    return std::nullopt;
}

ToolPolicyConfig parse_tool_policy(simdjson::dom::object tool_obj, ToolPolicyConfig policy = {}) {
    const auto assign = [&](auto& slot, std::initializer_list<std::string_view> keys) {
        if (auto value = parse_string_array(tool_obj, keys)) slot = std::move(value);
    };
    assign(policy.allowed_paths, {"allowed_paths", "allowed-paths"});
    assign(policy.denied_paths, {"denied_paths", "denied-paths"});
    assign(policy.allowed_commands, {"allowed_commands", "allowed-commands"});
    assign(policy.trusted_urls, {"trusted_urls", "trusted-urls"});
    return policy;
}

HookCommandConfig parse_hook_command(simdjson::dom::element hook_el) {
    HookCommandConfig hook;

    std::string_view scalar;
    if (hook_el.get(scalar) == simdjson::SUCCESS) {
        hook.command = std::string(scalar);
        return hook;
    }

    simdjson::dom::object object;
    if (hook_el.get(object) != simdjson::SUCCESS) {
        return hook;
    }

    if (!object["name"].get(scalar)) {
        hook.name = std::string(scalar);
    }
    if (!object["command"].get(scalar)) {
        hook.command = std::string(scalar);
    }
    if (!object["matcher"].get(scalar)) {
        hook.matcher = std::string(scalar);
    }
    if (!object["working_dir"].get(scalar)) {
        hook.working_dir = std::string(scalar);
    }

    int64_t timeout_seconds = hook.timeout_seconds;
    if (!object["timeout_seconds"].get(timeout_seconds) && timeout_seconds > 0) {
        hook.timeout_seconds = static_cast<int>(timeout_seconds);
    }

    bool enabled = hook.enabled;
    if (!object["enabled"].get(enabled)) {
        hook.enabled = enabled;
    }

    bool fail_closed = hook.fail_closed;
    if (!object["fail_closed"].get(fail_closed)) {
        hook.fail_closed = fail_closed;
    }

    bool quality_gate = hook.quality_gate;
    if (!object["quality_gate"].get(quality_gate)) {
        hook.quality_gate = quality_gate;
        // Quality evidence must never be accepted from a hook whose failure
        // would otherwise be ignored.
        hook.fail_closed = hook.fail_closed || quality_gate;
    }

    if (auto env = parse_string_array(object, {"env"}); env.has_value()) {
        hook.env = std::move(*env);
    }

    return hook;
}

void parse_hook_list(simdjson::dom::object hooks_obj,
                     std::initializer_list<std::string_view> keys,
                     std::vector<HookCommandConfig>& out) {
    for (const auto key : keys) {
        simdjson::dom::array hook_arr;
        if (hooks_obj[key].get(hook_arr) != simdjson::SUCCESS) {
            continue;
        }

        out.clear();
        for (simdjson::dom::element hook_el : hook_arr) {
            HookCommandConfig hook = parse_hook_command(hook_el);
            if (!hook.command.empty()) {
                out.push_back(std::move(hook));
            }
        }
        return;
    }
}

HookConfig parse_hook_config(simdjson::dom::object hooks_obj, HookConfig hooks = {}) {
    parse_hook_list(
        hooks_obj,
        {"user_prompt_submit", "user-prompt-submit"},
        hooks.user_prompt_submit);
    parse_hook_list(
        hooks_obj,
        {"pre_tool_use", "pre-tool-use"},
        hooks.pre_tool_use);
    parse_hook_list(
        hooks_obj,
        {"post_tool_use", "post-tool-use"},
        hooks.post_tool_use);
    parse_hook_list(
        hooks_obj,
        {"post_tool_batch", "post-tool-batch"},
        hooks.post_tool_batch);
    parse_hook_list(
        hooks_obj,
        {"stop", "before_complete", "before-complete"},
        hooks.stop);
    return hooks;
}

ManagedSettings parse_managed_settings_json(simdjson::padded_string json) {
    simdjson::dom::parser parser;
    simdjson::dom::element doc = parser.parse(json);

    ManagedSettings parsed;
    std::string_view value;
    for (const auto& descriptor : kManagedSettingDescriptors) {
        if (!doc[descriptor.json_key].get(value)) {
            parsed.*(descriptor.slot) = std::string(value);
        }
    }
    simdjson::dom::object providers;
    if (!doc["providers"].get(providers)) {
        for (const auto [name, provider] : providers) {
            if (!provider["reasoning_effort"].get(value)) {
                parsed.provider_efforts.emplace(std::string(name), std::string(value));
            }
        }
    }
    simdjson::dom::object loading;
    if (!doc["mcp_tool_loading"].get(loading)) {
        for (const auto [name, entry] : loading) {
            if (!entry.get(value)) parsed.mcp_tool_loading.emplace(std::string(name), std::string(value));
        }
    }
    simdjson::dom::object disabled;
    if (!doc["mcp_tool_disabled"].get(disabled)) {
        for (const auto [name, entry] : disabled) {
            if (!entry.get(value)) parsed.mcp_tool_disabled.emplace(std::string(name), std::string(value));
        }
    }
    return parsed;
}

ManagedSettings parse_managed_settings_file(const fs::path& path) {
    return parse_managed_settings_json(simdjson::padded_string::load(path.string()));
}

std::string serialize_managed_settings(const ManagedSettings& settings) {
    core::utils::JsonWriter writer(256);
    {
        auto object = writer.object();
        bool needs_comma = false;
        auto append_field = [&](std::string_view key,
                                const std::optional<std::string>& value) {
            if (!value.has_value()) {
                return;
            }
            if (needs_comma) {
                writer.comma();
            }
            writer.kv_str(key, *value);
            needs_comma = true;
        };

        for (const auto& descriptor : kManagedSettingDescriptors) {
            append_field(descriptor.json_key, settings.*(descriptor.slot));
        }
        if (!settings.provider_efforts.empty()) {
            if (needs_comma) {
                writer.comma();
            }
            writer.key("providers");
            needs_comma = true;
            auto providers = writer.object();
            bool first = true;
            for (const auto& [name, effort] : settings.provider_efforts) {
                if (!std::exchange(first, false)) {
                    writer.comma();
                }
                writer.key(name);
                auto provider = writer.object();
                writer.kv_str("reasoning_effort", effort);
            }
        }
        const auto append_map = [&](std::string_view key, const auto& entries) {
            if (entries.empty()) return;
            if (needs_comma) {
                writer.comma();
            }
            writer.key(key);
            needs_comma = true;
            auto object = writer.object();
            bool first = true;
            for (const auto& [name, value] : entries) {
                if (!std::exchange(first, false)) {
                    writer.comma();
                }
                writer.kv_str(name, value);
            }
        };
        append_map("mcp_tool_loading", settings.mcp_tool_loading);
        append_map("mcp_tool_disabled", settings.mcp_tool_disabled);
    }

    std::string output = std::move(writer).take();
    output.push_back('\n');
    return output;
}

void apply_managed_settings(const ManagedSettings& settings, AppConfig& config) {
    for (const auto& descriptor : kManagedSettingDescriptors) {
        const auto& value = settings.*(descriptor.slot);
        if (value.has_value()) {
            apply_managed_setting_value(descriptor.key, *value, config);
        }
    }
    // settings.json sets a provider's effort, it never defines a provider: a
    // name no earlier layer configured is left alone here (load() gives it
    // the level if a later layer turns out to define it).
    for (const auto& [name, effort] : settings.provider_efforts) {
        if (const auto it = config.providers.find(name); it != config.providers.end()) {
            it->second.reasoning_effort = effort;
        }
    }
}

/// Settles what each provider applies when a session names no effort: its own
/// `reasoning_effort` when that names a level (or `auto`, pinning the model's
/// default), otherwise the level set for all providers.
void resolve_provider_efforts(AppConfig& config) {
    const auto shared = core::llm::parse_effort_selection(config.reasoning_effort);
    const bool has_shared = shared.has_value() && !shared->empty();
    for (auto& [name, provider] : config.providers) {
        if (core::llm::parse_effort_selection(provider.reasoning_effort).has_value()) {
            provider.reasoning_effort_origin = EffortOrigin::Provider;
        } else if (has_shared) {
            provider.reasoning_effort = config.reasoning_effort;
            provider.reasoning_effort_origin = EffortOrigin::AllProviders;
        } else {
            if (core::llm::normalized_effort_token(provider.reasoning_effort)
                == kInheritedEffort) {
                provider.reasoning_effort.clear();
            }
            provider.reasoning_effort_origin = EffortOrigin::Model;
        }
    }
}

/// Gives each MCP server the loading and disabled-tool lists settings.json
/// saved for it, the workspace's over the user's, over the server's own
/// `deferred`. Settings never define a server, so an unknown name is ignored.
void apply_mcp_tool_settings(AppConfig& config,
                            const ManagedSettings& user,
                            const ManagedSettings& workspace) {
    for (auto& server : config.mcp_servers) {
        for (const auto* settings : {&user, &workspace}) {
            if (const auto it = settings->mcp_tool_loading.find(server.name);
                it != settings->mcp_tool_loading.end()) {
                if (const auto loading = core::tools::parse_tool_loading(it->second)) server.loading = *loading;
            }
        }
        for (const auto* settings : {&user, &workspace}) {
            if (const auto it = settings->mcp_tool_disabled.find(server.name);
                it != settings->mcp_tool_disabled.end()) {
                server.disabled_tools = split_tool_names(it->second);
            }
        }
    }
}

struct ParsedConfigFile {
    AppConfig config;
    std::unordered_map<std::string, ProfileConfig> profiles;
    std::optional<std::string> active_profile;
};

void parse_config_object(simdjson::dom::object doc, AppConfig& parsed,
                         const AppConfig* defaults = nullptr) {
    if (defaults) parsed = *defaults;
    std::string_view value;
    if (!doc["default_provider"].get(value)) {
        parsed.default_provider = std::string(value);
    }
    if (!doc["default_model_selection"].get(value)) {
        parsed.default_model_selection = std::string(value);
    }
    if (!doc["default_mode"].get(value)) {
        parsed.default_mode = std::string(value);
    }
    if (!doc["default_approval_mode"].get(value)) {
        parsed.default_approval_mode = std::string(value);
    }
    if (!doc["prompt_editor"].get(value)) {
        parsed.prompt_editor = std::string(value);
    }
    if (!doc["diff_comparer"].get(value)) {
        parsed.diff_comparer = std::string(value);
    }
    if (!doc["ui_banner"].get(value)) {
        parsed.ui_banner = std::string(value);
    }
    if (!doc["ui_footer"].get(value)) {
        parsed.ui_footer = std::string(value);
    }
    if (!doc["ui_model_info"].get(value)) {
        parsed.ui_model_info = std::string(value);
    }
    if (!doc["ui_context_usage"].get(value)) {
        parsed.ui_context_usage = std::string(value);
    }
    if (!doc["ui_timestamps"].get(value)) {
        parsed.ui_timestamps = std::string(value);
    }
    if (!doc["ui_spinner"].get(value)) {
        parsed.ui_spinner = std::string(value);
    }
    if (!doc["ui_reasoning"].get(value)) {
        parsed.ui_reasoning = std::string(value);
    }
    if (!doc["ui_effort"].get(value)) {
        parsed.ui_effort = std::string(value);
    }
    if (!doc["reasoning_effort"].get(value)) {
        parsed.reasoning_effort = std::string(value);
    }
    if (!doc["ui_theme"].get(value)) {
        parsed.ui_theme = std::string(value);
    }
    if (int64_t percent = 0; !doc["ui_input_height"].get(percent)) {
        apply_input_height_setting(std::to_string(percent), parsed);
    } else if (!doc["ui_input_height"].get(value)) {
        apply_input_height_setting(value, parsed);
    }
    if (!doc["context_compression"].get(value)) {
        parsed.context_compression = std::string(value);
    }
    if (!doc["builtin_tools"].get(value)) {
        parsed.builtin_tools = std::string(value);
    }
    for (auto [key, field] : {std::pair{"work_parallel_forks", &AppConfig::work_parallel_forks},
                              std::pair{"work_list_mode", &AppConfig::work_list_mode},
                              std::pair{"work_pick", &AppConfig::work_pick},
                              std::pair{"work_end_time", &AppConfig::work_end_time},
                              std::pair{"fork_tab_auto_close", &AppConfig::fork_tab_auto_close},
                              std::pair{"mid_turn_submit", &AppConfig::mid_turn_submit}}) {
        if (!doc[key].get(value)) parsed.*field = std::string(value);
    }
    if (!doc["advisor_model"].get(value)) {
        parsed.advisor_model = std::string(value);
    }
    if (!doc["fast_mode"].get(value)) {
        parsed.fast_mode = std::string(value);
    }
    if (!doc["steering_mode"].get(value)) {
        parsed.steering_mode = std::string(value);
    }
    int64_t threshold = 0;
    if (!doc["auto_compact_threshold"].get(threshold)) {
        parsed.auto_compact_threshold = static_cast<int>(threshold);
        parsed.auto_compact_threshold_explicit = true;
        parsed.auto_compact_percent = 0;
    } else if (!doc["auto_compact_threshold"].get(value)) {
        apply_auto_compact_setting(value, parsed);
    }
    int64_t tool_output_token_limit = 0;
    if (!doc["tool_output_token_limit"].get(tool_output_token_limit)
        && tool_output_token_limit >= 256
        && tool_output_token_limit <= 32768) {
        parsed.tool_output_token_limit = static_cast<int>(tool_output_token_limit);
    }
    bool tool_recovery = true;
    if (!doc["tool_recovery"].get(tool_recovery)) {
        parsed.tool_recovery = tool_recovery;
        parsed.tool_recovery_explicit = true;
    }
    bool strict_tool_schemas = false;
    if (!doc["strict_tool_schemas"].get(strict_tool_schemas)) {
        parsed.strict_tool_schemas = strict_tool_schemas;
        parsed.strict_tool_schemas_explicit = true;
    }
    int64_t prompt_cache_guard_tokens = 0;
    if (!doc["prompt_cache_guard_tokens"].get(prompt_cache_guard_tokens)
        && prompt_cache_guard_tokens >= 0) {
        parsed.prompt_cache_guard_tokens = prompt_cache_guard_tokens;
    }
    int64_t prompt_cache_notice_seconds = 0;
    if (!doc["prompt_cache_notice_seconds"].get(prompt_cache_notice_seconds)
        && prompt_cache_notice_seconds >= 0) {
        parsed.prompt_cache_notice_seconds = prompt_cache_notice_seconds;
    }
    if (!doc["prompt_cache_keep_warm"].get(value)) {
        parsed.prompt_cache_keep_warm = std::string(value);
    }

    simdjson::dom::object providers_obj;
    if (!doc["providers"].get(providers_obj)) {
        for (auto field : providers_obj) {
            simdjson::dom::object provider_obj;
            if (!field.value.get(provider_obj)) {
                auto& provider = parsed.providers[std::string(field.key)];
                provider = parse_provider(provider_obj, defaults ? std::move(provider) : ProviderConfig{});
            }
        }
    }

    simdjson::dom::object subagents_obj;
    if (!doc["subagents"].get(subagents_obj)) {
        for (auto field : subagents_obj) {
            simdjson::dom::object subagent_obj;
            if (!field.value.get(subagent_obj)) {
                const std::string normalized_name =
                    normalize_subagent_name(std::string(field.key));
                if (!normalized_name.empty()) {
                    auto& subagent = parsed.subagents[normalized_name];
                    subagent = parse_subagent(normalized_name, subagent_obj,
                                              defaults ? std::move(subagent) : SubagentConfig{});
                }
            }
        }
    }

    auto parse_tool_policies_object = [&](std::string_view key) {
        simdjson::dom::object tools_obj;
        if (doc[key].get(tools_obj) != simdjson::SUCCESS) {
            return false;
        }

        for (auto field : tools_obj) {
            simdjson::dom::object tool_obj;
            if (field.value.get(tool_obj) != simdjson::SUCCESS) {
                continue;
            }
            auto& policy = parsed.tool_policies[std::string(field.key)];
            policy = parse_tool_policy(tool_obj, defaults ? std::move(policy) : ToolPolicyConfig{});
        }
        return true;
    };
    parse_tool_policies_object("tools");
    parse_tool_policies_object("tool_policies");

    simdjson::dom::object hooks_obj;
    if (!doc["hooks"].get(hooks_obj)) {
        parsed.hooks = parse_hook_config(hooks_obj, defaults ? std::move(parsed.hooks) : HookConfig{});
    }

    simdjson::dom::object router_obj;
    if (!doc["router"].get(router_obj)) {
        parsed.has_router_section = true;
        std::string error;
        if (!core::llm::routing::parse_router_config(router_obj, parsed.router, error, defaults ? parsed.router : core::llm::routing::RouterConfig{})) {
            throw std::runtime_error(std::string("router config invalid: ") + error);
        }
    }

    simdjson::dom::array mcp_arr;
    if (!doc["mcp_servers"].get(mcp_arr)) {
        if (mcp_arr.size() == 0) parsed.mcp_servers.clear();
        for (simdjson::dom::element srv : mcp_arr) {
            std::string_view name;
            std::ignore = srv["name"].get(name);
            auto existing = defaults ? std::ranges::find(parsed.mcp_servers, name, &McpServerConfig::name)
                                     : parsed.mcp_servers.end();
            McpServerConfig server = existing == parsed.mcp_servers.end() ? McpServerConfig{} : *existing;
            if (!srv["name"].get(value))      server.name = std::string(value);
            if (!srv["transport"].get(value)) server.transport = std::string(value);
            if (!srv["command"].get(value))   server.command = std::string(value);
            if (!srv["url"].get(value))       server.url = std::string(value);
            if (!srv["auth"].get(value))      server.auth = std::string(value);
            if (!srv["oauth_client_id"].get(value))
                server.oauth_client_id = std::string(value);
            if (!srv["oauth_client_secret"].get(value))
                server.oauth_client_secret = std::string(value);
            // `false` (which Filo itself always writes) leaves the choice to
            // the automatic budget.
            if (bool deferred = false; !srv["deferred"].get(deferred)) {
                server.loading = deferred ? core::tools::ToolLoading::on_demand
                                          : core::tools::ToolLoading::automatic;
            }

            // request_timeout_ms | timeout_ms | timeout (seconds)
            int64_t timeout_ms = 0;
            if (!srv["request_timeout_ms"].get(timeout_ms) && timeout_ms > 0) {
                server.request_timeout_ms = static_cast<int>(
                    std::min<int64_t>(timeout_ms, 86'400'000));
            } else if (!srv["timeout_ms"].get(timeout_ms) && timeout_ms > 0) {
                server.request_timeout_ms = static_cast<int>(
                    std::min<int64_t>(timeout_ms, 86'400'000));
            } else {
                double timeout_sec = 0;
                if (!srv["timeout"].get(timeout_sec) && timeout_sec > 0) {
                    const auto ms = static_cast<int64_t>(timeout_sec * 1000.0);
                    server.request_timeout_ms = static_cast<int>(
                        std::min<int64_t>(std::max<int64_t>(ms, 1), 86'400'000));
                } else {
                    int64_t timeout_sec_i = 0;
                    if (!srv["timeout"].get(timeout_sec_i) && timeout_sec_i > 0) {
                        server.request_timeout_ms = static_cast<int>(
                            std::min<int64_t>(timeout_sec_i * 1000, 86'400'000));
                    }
                }
            }

            simdjson::dom::array oauth_scopes_arr;
            if (!srv["oauth_scopes"].get(oauth_scopes_arr)) {
                server.oauth_scopes.clear();
                for (simdjson::dom::element scope_item : oauth_scopes_arr) {
                    std::string_view scope_sv;
                    if (scope_item.get(scope_sv) == simdjson::SUCCESS && !scope_sv.empty()) {
                        server.oauth_scopes.emplace_back(scope_sv);
                    }
                }
            } else if (!srv["oauth_scopes"].get(value)) {
                // space/comma separated string
                server.oauth_scopes.clear();
                std::string_view raw = value;
                std::size_t i = 0;
                while (i < raw.size()) {
                    while (i < raw.size()
                           && (raw[i] == ' ' || raw[i] == '\t' || raw[i] == ',')) {
                        ++i;
                    }
                    if (i >= raw.size()) break;
                    const std::size_t start = i;
                    while (i < raw.size()
                           && raw[i] != ' ' && raw[i] != '\t' && raw[i] != ',') {
                        ++i;
                    }
                    server.oauth_scopes.emplace_back(raw.substr(start, i - start));
                }
            }

            simdjson::dom::array args_arr;
            if (!srv["args"].get(args_arr)) {
                server.args.clear();
                for (simdjson::dom::element arg : args_arr) {
                    std::string_view arg_value;
                    if (!arg.get(arg_value)) server.args.push_back(std::string(arg_value));
                }
            }

            simdjson::dom::array env_arr;
            if (!srv["env"].get(env_arr)) {
                server.env.clear();
                for (simdjson::dom::element env_item : env_arr) {
                    std::string_view env_value;
                    if (!env_item.get(env_value)) server.env.push_back(std::string(env_value));
                }
            }

            // headers may be an object {"Authorization":"Bearer …"} or an array
            // of "Name: value" / "Name=value" strings.
            simdjson::dom::object headers_obj;
            if (!srv["headers"].get(headers_obj)) {
                for (auto [key, val] : headers_obj) {
                    std::string_view header_value;
                    if (val.get(header_value) == simdjson::SUCCESS) {
                        const auto normalized = core::utils::str::to_lower_ascii_copy(key);
                        auto header = defaults ? std::ranges::find_if(server.headers, [&](const auto& entry) {
                            return core::utils::str::to_lower_ascii_copy(entry.first) == normalized;
                        }) : server.headers.end();
                        if (header == server.headers.end()) server.headers.emplace_back(std::string(key), std::string(header_value));
                        else header->second = std::string(header_value);
                    }
                }
            } else {
                simdjson::dom::array headers_arr;
                if (!srv["headers"].get(headers_arr)) {
                    server.headers.clear();
                    for (simdjson::dom::element header_item : headers_arr) {
                        std::string_view header_value;
                        if (header_item.get(header_value) != simdjson::SUCCESS) continue;
                        const auto sep = header_value.find_first_of(":=");
                        if (sep == std::string_view::npos || sep == 0) continue;
                        std::string name(header_value.substr(0, sep));
                        std::string value(header_value.substr(sep + 1));
                        // Trim a single leading space after ':' for HTTP style.
                        if (!value.empty() && value.front() == ' ') {
                            value.erase(value.begin());
                        }
                        // Trim trailing/leading whitespace from the name.
                        while (!name.empty() && (name.back() == ' ' || name.back() == '\t')) {
                            name.pop_back();
                        }
                        if (!name.empty()) {
                            server.headers.emplace_back(std::move(name), std::move(value));
                        }
                    }
                }
            }

            if (!server.name.empty() && !server.transport.empty()) {
                if (existing == parsed.mcp_servers.end()) parsed.mcp_servers.push_back(std::move(server));
                else *existing = std::move(server);
            }
        }
    }
}

ProfileConfig parse_profile_config(simdjson::dom::object profile_obj) {
    ProfileConfig profile;

    std::string_view value;
    if (!profile_obj["description"].get(value)) {
        profile.description = std::string(value);
    }

    auto parse_extends_key = [&](std::string_view key) {
        simdjson::dom::array extends_arr;
        if (!profile_obj[key].get(extends_arr)) {
            std::vector<std::string> extends;
            for (simdjson::dom::element parent : extends_arr) {
                std::string_view parent_name;
                if (!parent.get(parent_name)) {
                    const std::string normalized = normalize_profile_name(parent_name);
                    if (!normalized.empty()) {
                        extends.push_back(normalized);
                    }
                }
            }
            if (!extends.empty()) {
                profile.extends_from = std::move(extends);
            }
            return;
        }

        if (!profile_obj[key].get(value)) {
            const std::string normalized = normalize_profile_name(value);
            if (!normalized.empty()) {
                profile.extends_from = {normalized};
            }
        }
    };

    parse_extends_key("extends_from");
    if (profile.extends_from.empty()) {
        parse_extends_key("extends");
    }

    parse_config_object(profile_obj, profile.overlay);
    return profile;
}

ParsedConfigFile parse_config_json(simdjson::padded_string json, std::optional<AppConfig> defaults = std::nullopt) {
    simdjson::dom::parser parser;
    simdjson::dom::element doc = parser.parse(json);
    simdjson::dom::object root;
    if (doc.get(root) != simdjson::SUCCESS) {
        throw std::runtime_error("config root must be a JSON object");
    }

    ParsedConfigFile parsed;
    parse_config_object(root, parsed.config, defaults ? &*defaults : nullptr);

    std::string_view value;
    if (!root["active_profile"].get(value)) {
        const std::string normalized = normalize_profile_name(value);
        if (!normalized.empty()) {
            parsed.active_profile = normalized;
        }
    }

    simdjson::dom::object profiles_obj;
    if (!root["profiles"].get(profiles_obj)) {
        for (auto field : profiles_obj) {
            simdjson::dom::object profile_obj;
            if (field.value.get(profile_obj) != simdjson::SUCCESS) {
                continue;
            }
            const std::string profile_name =
                normalize_profile_name(std::string(field.key));
            if (profile_name.empty()) {
                continue;
            }
            parsed.profiles[profile_name] = parse_profile_config(profile_obj);
        }
    }

    return parsed;
}

ParsedConfigFile parse_config_file(const fs::path& path) {
    return parse_config_json(simdjson::padded_string::load(path.string()));
}

void merge_into(AppConfig& base, const AppConfig& overlay) {
    if (!overlay.default_provider.empty()) {
        base.default_provider = overlay.default_provider;
    }
    if (!overlay.default_model_selection.empty()) {
        base.default_model_selection = overlay.default_model_selection;
    }
    if (!overlay.default_mode.empty()) {
        base.default_mode = overlay.default_mode;
    }
    if (!overlay.default_approval_mode.empty()) {
        base.default_approval_mode = overlay.default_approval_mode;
    }
    if (!overlay.prompt_editor.empty()) {
        base.prompt_editor = overlay.prompt_editor;
    }
    if (!overlay.diff_comparer.empty()) {
        base.diff_comparer = overlay.diff_comparer;
    }
    if (!overlay.ui_banner.empty()) {
        base.ui_banner = overlay.ui_banner;
    }
    if (!overlay.ui_footer.empty()) {
        base.ui_footer = overlay.ui_footer;
    }
    if (!overlay.ui_model_info.empty()) {
        base.ui_model_info = overlay.ui_model_info;
    }
    if (!overlay.ui_context_usage.empty()) {
        base.ui_context_usage = overlay.ui_context_usage;
    }
    if (!overlay.ui_timestamps.empty()) {
        base.ui_timestamps = overlay.ui_timestamps;
    }
    if (!overlay.ui_spinner.empty()) {
        base.ui_spinner = overlay.ui_spinner;
    }
    if (!overlay.ui_reasoning.empty()) {
        base.ui_reasoning = overlay.ui_reasoning;
    }
    if (!overlay.ui_effort.empty()) {
        base.ui_effort = overlay.ui_effort;
    }
    if (!overlay.reasoning_effort.empty()) {
        base.reasoning_effort = overlay.reasoning_effort;
    }
    if (!overlay.ui_theme.empty()) {
        base.ui_theme = overlay.ui_theme;
    }
    if (overlay.ui_input_height_percent > 0) {
        base.ui_input_height_percent = overlay.ui_input_height_percent;
    }
    if (overlay.auto_compact_threshold_explicit || overlay.auto_compact_threshold > 0) {
        base.auto_compact_threshold = overlay.auto_compact_threshold;
        base.auto_compact_threshold_explicit = overlay.auto_compact_threshold_explicit;
        base.auto_compact_percent = overlay.auto_compact_percent;
    }
    if (overlay.tool_output_token_limit > 0) {
        base.tool_output_token_limit = overlay.tool_output_token_limit;
    }
    if (overlay.tool_recovery_explicit) {
        base.tool_recovery = overlay.tool_recovery;
        base.tool_recovery_explicit = true;
    }
    if (overlay.strict_tool_schemas_explicit) {
        base.strict_tool_schemas = overlay.strict_tool_schemas;
        base.strict_tool_schemas_explicit = true;
    }
    if (overlay.prompt_cache_guard_tokens.has_value()) {
        base.prompt_cache_guard_tokens = overlay.prompt_cache_guard_tokens;
    }
    if (overlay.prompt_cache_notice_seconds.has_value()) {
        base.prompt_cache_notice_seconds = overlay.prompt_cache_notice_seconds;
    }
    if (!overlay.prompt_cache_keep_warm.empty()) {
        base.prompt_cache_keep_warm = overlay.prompt_cache_keep_warm;
    }
    if (!overlay.context_compression.empty()) {
        base.context_compression = overlay.context_compression;
    }
    for (auto field : {&AppConfig::work_parallel_forks, &AppConfig::work_list_mode, &AppConfig::work_pick,
                       &AppConfig::work_end_time, &AppConfig::fork_tab_auto_close, &AppConfig::mid_turn_submit}) {
        if (!(overlay.*field).empty()) base.*field = overlay.*field;
    }
    if (!overlay.builtin_tools.empty()) {
        base.builtin_tools = overlay.builtin_tools;
    }
    if (!overlay.advisor_model.empty()) {
        base.advisor_model = overlay.advisor_model;
    }
    if (!overlay.fast_mode.empty()) {
        base.fast_mode = overlay.fast_mode;
    }
    for (const auto& [name, provider] : overlay.providers) {
        auto it = base.providers.find(name);
        if (it == base.providers.end()) {
            ProviderConfig merged = provider;
            apply_api_key_fallback(name, merged);
            base.providers[name] = std::move(merged);
        } else {
            it->second = merge_provider(name, it->second, provider);
        }
    }

    for (const auto& [name, subagent] : overlay.subagents) {
        auto it = base.subagents.find(name);
        if (it == base.subagents.end()) {
            base.subagents[name] = subagent;
        } else {
            it->second = merge_subagent(it->second, subagent);
        }
    }

    for (const auto& [name, policy] : overlay.tool_policies) {
        auto it = base.tool_policies.find(name);
        if (it == base.tool_policies.end()) {
            base.tool_policies[name] = policy;
        } else {
            it->second = merge_tool_policy(it->second, policy);
        }
    }

    append_hook_overlays(base.hooks.user_prompt_submit, overlay.hooks.user_prompt_submit);
    append_hook_overlays(base.hooks.pre_tool_use, overlay.hooks.pre_tool_use);
    append_hook_overlays(base.hooks.post_tool_use, overlay.hooks.post_tool_use);
    append_hook_overlays(base.hooks.post_tool_batch, overlay.hooks.post_tool_batch);
    append_hook_overlays(base.hooks.stop, overlay.hooks.stop);

    for (const auto& server : overlay.mcp_servers) {
        auto it = std::find_if(
            base.mcp_servers.begin(),
            base.mcp_servers.end(),
            [&](const McpServerConfig& existing) {
                return existing.name == server.name;
            });
        if (it == base.mcp_servers.end()) {
            base.mcp_servers.push_back(server);
        } else {
            *it = server;
        }
    }

    if (overlay.has_router_section) {
        core::llm::routing::merge_router_config(base.router, overlay.router);
        base.has_router_section = true;
    }
}

ProfileConfig merge_profile(const ProfileConfig& base, const ProfileConfig& overlay) {
    ProfileConfig merged = base;
    if (!overlay.description.empty()) {
        merged.description = overlay.description;
    }
    if (!overlay.extends_from.empty()) {
        merged.extends_from = overlay.extends_from;
    }
    merge_into(merged.overlay, overlay.overlay);
    return merged;
}

void merge_profiles(std::unordered_map<std::string, ProfileConfig>& base,
                    const std::unordered_map<std::string, ProfileConfig>& overlay) {
    for (const auto& [name, profile] : overlay) {
        auto it = base.find(name);
        if (it == base.end()) {
            base[name] = profile;
        } else {
            it->second = merge_profile(it->second, profile);
        }
    }
}

void load_optional_config(const fs::path& path,
                          AppConfig& config,
                          std::unordered_map<std::string, ProfileConfig>& profiles,
                          std::optional<std::string>& active_profile) {
    if (!fs::exists(path)) return;
    try {
        ParsedConfigFile parsed = parse_config_file(path);
        merge_into(config, parsed.config);
        merge_profiles(profiles, parsed.profiles);
        if (parsed.active_profile.has_value()) {
            active_profile = parsed.active_profile;
        }
    } catch (const std::exception& e) {
        core::logging::warn(
            "Failed to parse {}: {}. Using previous configuration values.",
            path.string(),
            e.what());
    }
}

ManagedSettings load_optional_managed_settings(const fs::path& path,
                                               AppConfig& config) {
    if (!fs::exists(path)) {
        return {};
    }

    try {
        ManagedSettings settings = parse_managed_settings_file(path);
        apply_managed_settings(settings, config);
        return settings;
    } catch (const std::exception& e) {
        core::logging::warn(
            "Failed to parse {}: {}. Using previous configuration values.",
            path.string(),
            e.what());
        return {};
    }
}

bool apply_profile_overlay_recursive(
    const std::string& profile_name,
    const std::unordered_map<std::string, ProfileConfig>& profiles,
    AppConfig& config,
    std::unordered_map<std::string, int>& visit_state,
    std::string& error) {
    // 0 = unvisited, 1 = visiting, 2 = done.
    const int state = visit_state[profile_name];
    if (state == 1) {
        error = std::format("detected cycle while resolving profile '{}'", profile_name);
        return false;
    }
    if (state == 2) {
        return true;
    }

    const auto it = profiles.find(profile_name);
    if (it == profiles.end()) {
        error = std::format("profile '{}' is not defined", profile_name);
        return false;
    }

    visit_state[profile_name] = 1;
    for (const auto& parent : it->second.extends_from) {
        if (!apply_profile_overlay_recursive(parent, profiles, config, visit_state, error)) {
            return false;
        }
    }

    merge_into(config, it->second.overlay);
    visit_state[profile_name] = 2;
    return true;
}

bool apply_profile_overlay(const std::string& profile_name,
                           const std::unordered_map<std::string, ProfileConfig>& profiles,
                           AppConfig& config,
                           std::string& error,
                           std::vector<std::string>* applied = nullptr) {
    std::unordered_map<std::string, int> visit_state;
    const bool success = apply_profile_overlay_recursive(profile_name, profiles, config, visit_state, error);
    if (applied) {
        for (const auto& [name, state] : visit_state) if (state == 2) applied->push_back(name);
    }
    return success;
}

bool write_text_atomic(const fs::path& path,
                       std::string_view content,
                       std::string& error_out) {
    return core::utils::atomic_write_file(path, content, &error_out);
}

std::optional<core::utils::InterprocessFileLock> acquire_write_lock(
    const fs::path& path,
    std::string* error) {
    std::string lock_error;
    auto lock = core::utils::InterprocessFileLock::acquire(
        core::utils::lock_path_for(path), &lock_error);
    if (!lock && error) *error = std::move(lock_error);
    return lock;
}

std::string serialize_mcp_servers_overlay(const std::vector<McpServerConfig>& servers) {
    core::utils::JsonWriter writer(1024 + servers.size() * 256);
    {
        auto object = writer.object();
        writer.key("mcp_servers");
        auto array = writer.array();
        for (std::size_t i = 0; i < servers.size(); ++i) {
            const auto& server = servers[i];
            if (i > 0) {
                writer.comma();
            }

            auto server_object = writer.object();
            writer.kv_str("name", server.name).comma();
            writer.kv_str("transport", server.transport);

            if (!server.command.empty()) {
                writer.comma().kv_str("command", server.command);
            }
            if (!server.url.empty()) {
                writer.comma().kv_str("url", server.url);
            }
            if (!server.auth.empty()) {
                writer.comma().kv_str("auth", server.auth);
            }
            if (server.request_timeout_ms > 0) {
                writer.comma().key("request_timeout_ms").number(
                    static_cast<int64_t>(server.request_timeout_ms));
            }
            // Always written: an overlay must be able to undo an inherited `true`.
            writer.comma().kv_bool("deferred", server.loading == core::tools::ToolLoading::on_demand);
            if (!server.oauth_client_id.empty()) {
                writer.comma().kv_str("oauth_client_id", server.oauth_client_id);
            }
            if (!server.oauth_client_secret.empty()) {
                writer.comma().kv_str("oauth_client_secret", server.oauth_client_secret);
            }
            if (!server.oauth_scopes.empty()) {
                writer.comma().key("oauth_scopes");
                auto scopes_array = writer.array();
                for (std::size_t scope_index = 0; scope_index < server.oauth_scopes.size();
                     ++scope_index) {
                    if (scope_index > 0) writer.comma();
                    writer.str(server.oauth_scopes[scope_index]);
                }
            }
            if (!server.args.empty()) {
                writer.comma().key("args");
                auto args_array = writer.array();
                for (std::size_t arg_index = 0; arg_index < server.args.size(); ++arg_index) {
                    if (arg_index > 0) writer.comma();
                    writer.str(server.args[arg_index]);
                }
            }
            if (!server.env.empty()) {
                writer.comma().key("env");
                auto env_array = writer.array();
                for (std::size_t env_index = 0; env_index < server.env.size(); ++env_index) {
                    if (env_index > 0) writer.comma();
                    writer.str(server.env[env_index]);
                }
            }
            if (!server.headers.empty()) {
                writer.comma().key("headers");
                auto headers_object = writer.object();
                for (std::size_t header_index = 0; header_index < server.headers.size();
                     ++header_index) {
                    if (header_index > 0) writer.comma();
                    writer.kv_str(server.headers[header_index].first,
                                  server.headers[header_index].second);
                }
            }
        }
    }

    std::string output = std::move(writer).take();
    output.push_back('\n');
    return output;
}

} // namespace

std::string default_user_config_json() {
    return default_config_json();
}

namespace {
std::string default_config_directory() {
    const char* xdg_config = std::getenv("XDG_CONFIG_HOME");
    if (xdg_config && xdg_config[0] != '\0') {
        return std::string(xdg_config) + "/filo";
    }

    const char* home = std::getenv("HOME");
    if (!home) {
        struct passwd* pw = getpwuid(getuid());
        if (pw) {
            home = pw->pw_dir;
        }
    }

    if (home) {
        return std::string(home) + "/.config/filo";
    }

    return ".filo"; // fallback to current dir
}

} // namespace

std::string ConfigManager::get_config_dir() const {
    return config_source_ ? config_source_->state_directory().string() : default_config_directory();
}

void ConfigManager::set_remote_config_sources(
    std::vector<std::shared_ptr<IRemoteConfigSource>> sources) {
    cancel_remote_refresh();
    remote_sources_ = std::move(sources);
    remote_fetched_ = false;
    remote_fetched_for_.clear();
    publish_remote_config({});
}

std::shared_ptr<const RemoteConfiguration> ConfigManager::get_remote_config() const {
    std::lock_guard lock(remote_mutex_);
    return remote_config_;
}

void ConfigManager::cancel_remote_refresh() {
    std::lock_guard lock(remote_mutex_);
    remote_refresh_.request_stop();
}

void ConfigManager::start_remote_refresh(const std::filesystem::path& config_dir) {
    cancel_remote_refresh();
    const auto source = std::ranges::find_if(
        remote_sources_, [&](const auto& candidate) { return candidate->applies_to(config_); });
    if (source == remote_sources_.end()) {
        publish_remote_config({});
        return;
    }

    RemoteConfiguration cached;
    try {
        cached = (*source)->cached(config_, config_dir);
    } catch (const std::exception& e) {
        core::logging::warn("Could not read cached account-managed settings: {}", e.what());
    }
    publish_remote_config(std::move(cached));

    std::stop_token stop;
    {
        std::lock_guard lock(remote_mutex_);
        remote_refresh_ = std::stop_source{};
        stop = remote_refresh_.get_token();
    }
    std::thread(core::utils::DetachedWorkTracker::track(
        [this, source = *source, config = config_, config_dir, stop] {
            try {
                auto fetched = source->fetch(config, config_dir, stop);
                for (const auto& diagnostic : fetched.diagnostics) {
                    core::logging::info("Account-managed settings: {}", diagnostic);
                }
                publish_remote_config(std::move(fetched), stop);
            } catch (const std::exception& e) {
                core::logging::warn("Could not load account-managed settings: {}", e.what());
            }
        })).detach();
}

void ConfigManager::publish_remote_config(RemoteConfiguration config,
                                          const std::stop_token& stop) {
    auto next = std::make_shared<const RemoteConfiguration>(std::move(config));
    std::lock_guard lock(remote_mutex_);
    if (stop.stop_requested()) return;
    remote_config_ = std::move(next);
}

bool ConfigManager::remote_route_allowed(std::string_view route) const {
    const auto remote = get_remote_config();
    const auto it = remote->route_limits.find(std::string(route));
    return it == remote->route_limits.end() || it->second.allowed;
}

void ConfigManager::apply_remote_config() {
    const auto remote = get_remote_config();
    apply_managed_settings(remote->managed, config_);
    if (remote->provider_model) {
        if (const auto provider = config_.providers.find(config_.default_provider);
            provider != config_.providers.end()) {
            provider->second.model = *remote->provider_model;
        }
    }
    if (remote->disable_hooks) config_.hooks = {};
}

void ConfigManager::set_config_override(std::optional<fs::path> input) {
    config_source_ = input ? ConfigSource::open(*input, default_config_directory()) : nullptr;
}

std::string ConfigManager::get_auth_default_provider() const {
    const fs::path overlay_path = auth_defaults_overlay_path(get_config_dir());
    try {
        std::string provider;
        if (config_source_) {
            const auto fallback = auth_defaults_overlay_path(config_source_->fallback_directory());
            if (fs::exists(fallback)) provider = parse_config_file(fallback).config.default_provider;
            const auto& documents = config_source_->documents();
            if (const auto auth = documents.find("auth_defaults.json"); auth != documents.end()) {
                if (const auto* selected = auth->second.find("default_provider")) provider = selected->as_string();
            }
        }
        if (fs::exists(overlay_path)) {
            if (config_source_) {
                if (const auto document = ConfigSource::read_document(overlay_path)) {
                    if (const auto* selected = document->find("default_provider")) provider = selected->as_string();
                }
            } else {
                provider = parse_config_file(overlay_path).config.default_provider;
            }
        }
        return provider;
    } catch (const std::exception& error) {
        core::logging::warn(
            "Failed to read authentication provider from '{}': {}",
            overlay_path.string(),
            error.what());
        return {};
    }
}

std::filesystem::path ConfigManager::get_profile_defaults_path() const {
    return profile_defaults_overlay_path(get_config_dir());
}

std::filesystem::path ConfigManager::get_mcp_overlay_path(
    SettingsScope scope,
    std::optional<std::filesystem::path> working_dir) const {
    const fs::path config_dir = get_config_dir();
    if (scope == SettingsScope::User) {
        return user_mcp_overlay_path(config_dir);
    }

    const fs::path cwd = working_dir.value_or(
        last_working_dir_.empty() ? fs::current_path() : last_working_dir_);
    return config_source_ ? config_source_->workspace_state_directory(cwd) / "mcp_servers.json"
                          : workspace_mcp_overlay_path(cwd);
}

std::filesystem::path ConfigManager::get_settings_path(
    SettingsScope scope,
    std::optional<std::filesystem::path> working_dir) const {
    const fs::path config_dir = get_config_dir();
    if (scope == SettingsScope::User) {
        return user_settings_path(config_dir);
    }

    const fs::path cwd = working_dir.value_or(
        last_working_dir_.empty() ? fs::current_path() : last_working_dir_);
    return config_source_ ? config_source_->workspace_state_directory(cwd) / "settings.json"
                          : workspace_settings_path(cwd);
}

std::filesystem::path ConfigManager::get_subagent_overlay_path(
    SettingsScope scope,
    std::optional<std::filesystem::path> working_dir) const {
    if (scope == SettingsScope::User) {
        return user_subagent_overlay_path(get_config_dir());
    }
    const fs::path cwd = working_dir.value_or(
        last_working_dir_.empty() ? fs::current_path() : last_working_dir_);
    return config_source_
        ? config_source_->workspace_state_directory(cwd) / kSubagentOverlayFile
        : workspace_subagent_overlay_path(cwd);
}

bool ConfigManager::persist_subagent_model(SettingsScope scope,
                                           std::string_view subagent,
                                           const std::optional<SubagentModelChoice>& choice,
                                           std::optional<std::filesystem::path> working_dir,
                                           std::string* error) {
    const fs::path cwd = working_dir.value_or(
        last_working_dir_.empty() ? fs::current_path() : last_working_dir_);
    const fs::path path = get_subagent_overlay_path(scope, cwd);
    auto file_lock = acquire_write_lock(path, error);
    if (!file_lock) return false;
    if (!write_subagent_model(path, subagent, choice, error)) return false;
    load(cwd);
    if (error) error->clear();
    return true;
}

void ConfigManager::load(std::optional<std::filesystem::path> working_dir) {
    if (config_source_) {
        config_source_ = ConfigSource::open(config_source_->input_path(), config_source_->fallback_directory());
    }
    config_ = make_default_config();
    user_settings_ = {};
    workspace_settings_ = {};
    profiles_.clear();
    active_profile_.clear();

    const fs::path config_dir = config_source_ ? config_source_->fallback_directory() : fs::path(get_config_dir());
    if (config_source_) config_source_->verify_available();
    const fs::path global_config_path = config_dir / "config.json";
    const fs::path model_overlay_path = model_defaults_overlay_path(config_dir);
    const fs::path profile_overlay_path = profile_defaults_overlay_path(config_dir);
    const fs::path auth_overlay_path = auth_defaults_overlay_path(config_dir);
    const fs::path user_mcp_overlay = user_mcp_overlay_path(config_dir);
    const fs::path cwd = working_dir.value_or(fs::current_path());
    last_working_dir_ = cwd;
    const fs::path user_settings_file = user_settings_path(config_dir);
    const fs::path project_config_path = cwd / ".filo" / "config.json";
    const fs::path workspace_settings_file = workspace_settings_path(cwd);
    const fs::path workspace_mcp_overlay = workspace_mcp_overlay_path(cwd);
    std::optional<std::string> selected_profile;

    if (!config_source_ && !fs::exists(global_config_path)) {
        std::string lock_error;
        auto file_lock = core::utils::InterprocessFileLock::acquire(
            core::utils::lock_path_for(global_config_path), &lock_error);
        if (!file_lock) {
            core::logging::warn(
                "Could not lock default configuration '{}': {}",
                global_config_path.string(), lock_error);
        } else if (!fs::exists(global_config_path)) {
            std::string write_error;
            if (!write_text_atomic(
                    global_config_path, default_config_json(), write_error)) {
                core::logging::warn(
                    "Could not create default configuration '{}': {}",
                    global_config_path.string(), write_error);
            }
        }
    }

    if (config_source_ && !fs::exists(global_config_path)) {
        const auto defaults = parse_config_json(simdjson::padded_string(default_config_json()));
        merge_into(config_, defaults.config);
    }
    load_optional_config(global_config_path, config_, profiles_, selected_profile);
    load_optional_config(auth_overlay_path, config_, profiles_, selected_profile);
    // The efforts settings.json saved for providers no layer has defined yet.
    std::map<std::string, std::string> deferred_efforts;
    const auto defer_unknown_efforts = [&](const ManagedSettings& settings) {
        for (const auto& [name, effort] : settings.provider_efforts) {
            if (!config_.providers.contains(name)) deferred_efforts.insert_or_assign(name, effort);
        }
    };
    user_settings_ = load_optional_managed_settings(user_settings_file, config_);
    defer_unknown_efforts(user_settings_);
    load_optional_config(user_mcp_overlay, config_, profiles_, selected_profile);
    load_optional_config(user_subagent_overlay_path(config_dir), config_, profiles_, selected_profile);
    load_optional_config(project_config_path, config_, profiles_, selected_profile);
    workspace_settings_ = load_optional_managed_settings(workspace_settings_file, config_);
    defer_unknown_efforts(workspace_settings_);
    load_optional_config(workspace_mcp_overlay, config_, profiles_, selected_profile);
    load_optional_config(workspace_subagent_overlay_path(cwd), config_, profiles_, selected_profile);
    load_optional_config(profile_overlay_path, config_, profiles_, selected_profile);

    if (const char* env_profile = std::getenv("FILO_PROFILE");
        env_profile != nullptr && env_profile[0] != '\0') {
        const std::string normalized = normalize_profile_name(env_profile);
        if (!normalized.empty()) {
            selected_profile = normalized;
        }
    }

    std::vector<std::string> applied_profiles;
    if (selected_profile.has_value()) {
        active_profile_ = *selected_profile;
        std::string profile_error;
        if (!apply_profile_overlay(active_profile_, profiles_, config_, profile_error,
                                   config_source_ ? &applied_profiles : nullptr)) {
            core::logging::warn(
                "Failed to apply active profile '{}': {}",
                active_profile_,
                profile_error);
        }
    }

    std::optional<std::string> ignored_profile;
    load_optional_config(model_overlay_path, config_, profiles_, ignored_profile);
    if (config_source_) {
        const auto supplied = ConfigDocument::load(*config_source_, cwd);
        apply_config_override(supplied, applied_profiles);
        for (auto& [name, provider] : config_.providers) {
            apply_api_key_fallback(name, provider);
            provider.config_source = config_source_;
        }
        for (auto& server : config_.mcp_servers) server.config_source = config_source_;
    }
    if (!remote_sources_.empty()) {
        if (!remote_fetched_ || remote_fetched_for_ != config_.default_provider) {
            start_remote_refresh(config_dir);
            remote_fetched_ = true;
            remote_fetched_for_ = config_.default_provider;
        }
        apply_remote_config();
    }
    inherit_kimi_oauth_for_code_presets(config_);
    // A provider defined after its settings.json was read (a project's
    // config.json, a profile) takes the saved effort unless that layer set one.
    for (const auto& [name, effort] : deferred_efforts) {
        if (const auto it = config_.providers.find(name);
            it != config_.providers.end() && it->second.reasoning_effort.empty()) {
            it->second.reasoning_effort = effort;
        }
    }
    resolve_provider_efforts(config_);
    apply_mcp_tool_settings(config_, user_settings_, workspace_settings_);
}

void ConfigManager::apply_config_override(const ConfigDocument& document,
                                          const std::vector<std::string>& applied_profiles) {
    const auto inherited_profiles = profiles_;
    const auto parse = [](const core::utils::JsonValue& values, AppConfig defaults) {
        return parse_config_json(simdjson::padded_string(values.dump()), std::move(defaults));
    };
    std::map<std::string, std::vector<const core::utils::JsonValue*>> profile_patches;
    bool profile_changed = false;
    for (const auto& layer : document.layers) {
        auto supplied = parse(layer, std::move(config_));
        config_ = std::move(supplied.config);
        for (const auto& [name, profile] : supplied.profiles) {
            auto& current = profiles_[name];
            const auto& raw = *layer.find("profiles")->find(name);
            current.overlay = parse(raw, std::move(current.overlay)).config;
            if (raw.find("description")) current.description = profile.description;
            if (raw.find("extends") || raw.find("extends_from")) current.extends_from = profile.extends_from;
            profile_patches[name].push_back(&raw);
            profile_changed = true;
        }
        if (const auto* active = layer.find("active_profile")) {
            active_profile_ = normalize_profile_name(active->as_string());
            profile_changed = true;
        }
    }
    if (const char* env = std::getenv("FILO_PROFILE"); env && env[0] != '\0') {
        const auto normalized = normalize_profile_name(env);
        if (!normalized.empty()) active_profile_ = normalized;
    }

    // Baseline profiles have already run. Apply only supplied patches to those
    // profiles; newly selected profiles also inherit their original definition.
    const std::set<std::string> inherited(applied_profiles.begin(), applied_profiles.end());
    std::set<std::string> visiting, applied;
    const auto apply = [&](auto&& self, const std::string& name) -> void {
        if (applied.contains(name)) return;
        if (!visiting.insert(name).second) throw std::runtime_error("cycle in configuration profile: " + name);
        const auto it = profiles_.find(name);
        if (it == profiles_.end()) throw std::runtime_error("configuration profile is not defined: " + name);
        for (const auto& parent : it->second.extends_from) self(self, parent);
        if (!inherited.contains(name)) {
            if (const auto base = inherited_profiles.find(name); base != inherited_profiles.end()) {
                merge_into(config_, base->second.overlay);
            }
        }
        if (const auto patches = profile_patches.find(name); patches != profile_patches.end()) {
            for (const auto* patch : patches->second) config_ = parse(*patch, std::move(config_)).config;
        }
        visiting.erase(name);
        applied.insert(name);
    };
    if (!active_profile_.empty() && profile_changed) {
        apply(apply, active_profile_);
    }
    for (const auto& layer : document.model_defaults) {
        auto models = parse(layer, std::move(config_));
        config_ = std::move(models.config);
        merge_profiles(profiles_, models.profiles);
    }
    const auto user = parse_managed_settings_json(simdjson::padded_string(document.user_settings.dump()));
    const auto workspace = parse_managed_settings_json(simdjson::padded_string(document.workspace_settings.dump()));
    for (const auto& descriptor : kManagedSettingDescriptors) {
        if (const auto& value = user.*(descriptor.slot)) user_settings_.*(descriptor.slot) = value;
        if (const auto& value = workspace.*(descriptor.slot)) workspace_settings_.*(descriptor.slot) = value;
    }
    // The layers above left `providers` out of each settings.json: a saved
    // effort goes to the provider that exists, the workspace's over the user's.
    for (const auto* settings : {&user, &workspace}) {
        for (const auto& [name, effort] : settings->provider_efforts) {
            if (const auto it = config_.providers.find(name); it != config_.providers.end()) {
                it->second.reasoning_effort = effort;
            }
        }
    }
    for (const auto& [name, effort] : user.provider_efforts) user_settings_.provider_efforts[name] = effort;
    for (const auto& [name, effort] : workspace.provider_efforts) workspace_settings_.provider_efforts[name] = effort;
    for (const auto& [name, loading] : user.mcp_tool_loading) user_settings_.mcp_tool_loading[name] = loading;
    for (const auto& [name, loading] : workspace.mcp_tool_loading) {
        workspace_settings_.mcp_tool_loading[name] = loading;
    }
    for (const auto& [name, off] : user.mcp_tool_disabled) user_settings_.mcp_tool_disabled[name] = off;
    for (const auto& [name, off] : workspace.mcp_tool_disabled) {
        workspace_settings_.mcp_tool_disabled[name] = off;
    }
}

bool ConfigManager::update_settings_file(
    SettingsScope scope,
    std::optional<std::filesystem::path> working_dir,
    std::string* error,
    const std::function<void(ManagedSettings&)>& change) {
    const fs::path cwd = working_dir.value_or(
        last_working_dir_.empty() ? fs::current_path() : last_working_dir_);
    const fs::path settings_path = get_settings_path(scope, cwd);
    auto file_lock = acquire_write_lock(settings_path, error);
    if (!file_lock) return false;

    ManagedSettings next_settings;
    if (fs::exists(settings_path)) {
        try {
            next_settings = parse_managed_settings_file(settings_path);
        } catch (const std::exception& e) {
            if (error) {
                *error = std::format("could not parse settings file '{}': {}",
                                     settings_path.string(), e.what());
            }
            return false;
        }
    }

    const auto previous_settings = next_settings;
    change(next_settings);
    if (!remote_route_allowed("permissions")
        && (previous_settings.default_mode != next_settings.default_mode
            || previous_settings.default_approval_mode != next_settings.default_approval_mode)) {
        if (error) *error = "account policy does not allow permission settings changes";
        return false;
    }

    if (next_settings.empty()) {
        std::error_code remove_ec;
        fs::remove(settings_path, remove_ec);
        if (remove_ec) {
            if (error) {
                *error = std::format(
                    "could not remove settings file '{}': {}",
                    settings_path.string(),
                    remove_ec.message());
            }
            return false;
        }
    } else {
        std::string write_error;
        if (!write_text_atomic(settings_path,
                               serialize_managed_settings(next_settings),
                               write_error)) {
            if (error) *error = write_error;
            return false;
        }
    }

    load(cwd);
    if (error) error->clear();
    return true;
}

bool ConfigManager::persist_managed_setting(SettingsScope scope,
                                            ManagedSettingKey key,
                                            std::optional<std::string> value,
                                            std::optional<std::filesystem::path> working_dir,
                                            std::string* error) {
    if (scope != SettingsScope::User && is_user_only_setting(key)) {
        if (error) *error = "this setting applies to every project and can only be saved in user settings";
        return false;
    }
    return update_settings_file(scope, std::move(working_dir), error, [&](ManagedSettings& settings) {
        managed_setting_slot(settings, key) = std::move(value);
    });
}

bool ConfigManager::persist_provider_effort(SettingsScope scope,
                                            std::string_view provider,
                                            std::optional<std::string> value,
                                            std::optional<std::filesystem::path> working_dir,
                                            std::string* error) {
    if (provider.empty()) {
        if (error) *error = "no provider was named";
        return false;
    }
    return update_settings_file(scope, std::move(working_dir), error, [&](ManagedSettings& settings) {
        if (value) {
            settings.provider_efforts.insert_or_assign(std::string(provider), std::move(*value));
        } else if (const auto it = settings.provider_efforts.find(provider);
                   it != settings.provider_efforts.end()) {
            settings.provider_efforts.erase(it);
        }
    });
}

bool ConfigManager::persist_mcp_tool_disabled(SettingsScope scope,
                                              std::string_view server,
                                              std::optional<std::string> value,
                                              std::optional<std::filesystem::path> working_dir,
                                              std::string* error) {
    if (server.empty()) {
        if (error) *error = "no MCP server was named";
        return false;
    }
    // An empty list is a valid explicit "nothing disabled", which lets a
    // workspace mask a user list; nullopt instead inherits the lower layer.
    std::optional<std::string> canonical;
    if (value) {
        std::string joined;
        for (const auto& name : split_tool_names(*value)) {
            if (!joined.empty()) joined += ',';
            joined += name;
        }
        canonical = std::move(joined);
    }
    return update_settings_file(scope, std::move(working_dir), error, [&](ManagedSettings& settings) {
        if (canonical) {
            settings.mcp_tool_disabled.insert_or_assign(std::string(server), std::move(*canonical));
        } else if (const auto it = settings.mcp_tool_disabled.find(server);
                   it != settings.mcp_tool_disabled.end()) {
            settings.mcp_tool_disabled.erase(it);
        }
    });
}

bool ConfigManager::persist_mcp_tool_loading(SettingsScope scope,
                                             std::string_view server,
                                             std::optional<std::string> value,
                                             std::optional<std::filesystem::path> working_dir,
                                             std::string* error) {
    if (server.empty()) {
        if (error) *error = "no MCP server was named";
        return false;
    }
    if (value && !is_mcp_tool_loading(*value)) {
        if (error) {
            *error = std::format("MCP tool loading must be \"{}\", \"{}\" or \"{}\"",
                                 kMcpToolsAutomatic, kMcpToolsLoaded, kMcpToolsOnDemand);
        }
        return false;
    }
    return update_settings_file(scope, std::move(working_dir), error, [&](ManagedSettings& settings) {
        if (value) {
            settings.mcp_tool_loading.insert_or_assign(std::string(server), std::move(*value));
        } else if (const auto it = settings.mcp_tool_loading.find(server);
                   it != settings.mcp_tool_loading.end()) {
            settings.mcp_tool_loading.erase(it);
        }
    });
}

std::optional<std::string> normalize_auto_compact_setting(std::string_view token) {
    std::string compact;
    compact.reserve(token.size());
    for (const char ch : token) {
        if (std::isspace(static_cast<unsigned char>(ch)) || ch == '_' || ch == ',') continue;
        compact.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    if (compact == "auto" || compact == "default") return std::string("auto");
    if (compact == "off" || compact == "disabled" || compact == "none") return std::string("0");

    const auto digits = [](std::string_view text) -> std::optional<std::int64_t> {
        if (text.empty() || text.size() > 10
            || text.find_first_not_of("0123456789") != std::string_view::npos) {
            return std::nullopt;
        }
        return std::stoll(std::string(text));
    };
    if (compact.ends_with('%')) {
        const auto percent = digits(std::string_view(compact).substr(0, compact.size() - 1));
        if (!percent || *percent < 1 || *percent > 100) return std::nullopt;
        return std::format("{}%", *percent);
    }
    std::int64_t multiplier = 1;
    if (compact.ends_with('k')) multiplier = 1'000;
    if (compact.ends_with('m')) multiplier = 1'000'000;
    const auto count = digits(multiplier == 1
        ? std::string_view(compact)
        : std::string_view(compact).substr(0, compact.size() - 1));
    if (!count) return std::nullopt;
    const std::int64_t tokens = *count * multiplier;
    if (tokens > std::numeric_limits<int>::max()) return std::nullopt;
    return std::to_string(tokens);
}

std::string auto_compact_setting_token(const AppConfig& config) {
    if (config.auto_compact_percent > 0) return std::format("{}%", config.auto_compact_percent);
    if (!config.auto_compact_threshold_explicit) return "auto";
    return std::to_string(config.auto_compact_threshold);
}

std::optional<std::string> normalize_input_height_setting(std::string_view token) {
    std::string compact;
    compact.reserve(token.size());
    for (const char ch : token) {
        if (std::isspace(static_cast<unsigned char>(ch))) continue;
        compact.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    if (compact == "default") return std::format("{}%", kDefaultInputHeightPercent);
    if (compact.ends_with('%')) compact.pop_back();
    if (compact.empty() || compact.size() > 3
        || compact.find_first_not_of("0123456789") != std::string::npos) {
        return std::nullopt;
    }
    const int percent = std::stoi(compact);
    if (percent < kMinInputHeightPercent || percent > kMaxInputHeightPercent) return std::nullopt;
    return std::format("{}%", percent);
}

std::string input_height_setting_token(const AppConfig& config) {
    return std::format("{}%", config.ui_input_height_percent > 0
                                  ? config.ui_input_height_percent
                                  : kDefaultInputHeightPercent);
}

bool persist_model_defaults_overlay(
    const std::filesystem::path& config_dir,
    std::string_view default_provider,
    std::string_view default_model_selection,
    std::string_view specific_model,
    std::string* error) {
    if (default_provider.empty()) {
        if (error) *error = "default provider cannot be empty";
        return false;
    }
    if (default_model_selection.empty()) {
        if (error) *error = "default model selection cannot be empty";
        return false;
    }

    const std::string provider_str(default_provider);
    const std::string selection_str(default_model_selection);
    const std::string model_str(specific_model);
    const fs::path overlay_path = model_defaults_overlay_path(config_dir);
    auto file_lock = acquire_write_lock(overlay_path, error);
    if (!file_lock) return false;

    // Build the JSON payload, including specific model override if provided
    std::string payload;
    if (!model_str.empty()) {
        payload = std::format(
            "{{\n"
            "    \"default_provider\": \"{}\",\n"
            "    \"default_model_selection\": \"{}\",\n"
            "    \"providers\": {{\n"
            "        \"{}\": {{\n"
            "            \"model\": \"{}\"\n"
            "        }}\n"
            "    }}\n"
            "}}\n",
            core::utils::escape_json_string(provider_str),
            core::utils::escape_json_string(selection_str),
            core::utils::escape_json_string(provider_str),
            core::utils::escape_json_string(model_str));
    } else {
        payload = std::format(
            "{{\n"
            "    \"default_provider\": \"{}\",\n"
            "    \"default_model_selection\": \"{}\"\n"
            "}}\n",
            core::utils::escape_json_string(provider_str),
            core::utils::escape_json_string(selection_str));
    }

    std::string write_error;
    if (!write_text_atomic(overlay_path, payload, write_error)) {
        if (error) *error = write_error;
        return false;
    }

    if (error) error->clear();
    return true;
}

bool ConfigManager::persist_model_defaults(std::string_view default_provider,
                                           std::string_view default_model_selection,
                                           std::string_view specific_model,
                                           std::string* error) {
    if (!remote_route_allowed("model")) {
        if (error) *error = "account policy does not allow model settings changes";
        return false;
    }
    if (!persist_model_defaults_overlay(
            get_config_dir(),
            default_provider,
            default_model_selection,
            specific_model,
            error)) {
        return false;
    }

    const bool same_active_provider = config_.default_provider == default_provider;
    config_.default_provider = std::string(default_provider);
    config_.default_model_selection = std::string(default_model_selection);
    if (!specific_model.empty()) {
        config_.providers[std::string(default_provider)].model =
            std::string(specific_model);
    }
    // Remote settings belong to the account that was active at load time;
    // never copy its model onto a different provider selected afterwards.
    if (same_active_provider) apply_remote_config();
    return true;
}

bool ConfigManager::persist_active_profile(
    std::optional<std::string> profile_name,
    std::optional<std::filesystem::path> working_dir,
    std::string* error) {
    const fs::path cwd = working_dir.value_or(
        last_working_dir_.empty() ? fs::current_path() : last_working_dir_);

    std::optional<std::string> normalized_profile;
    if (profile_name.has_value()) {
        const std::string normalized = normalize_profile_name(*profile_name);
        if (normalized.empty()) {
            if (error) {
                *error = "profile name cannot be empty";
            }
            return false;
        }
        normalized_profile = normalized;
    }

    load(cwd);

    if (normalized_profile.has_value()
        && !profiles_.contains(*normalized_profile)) {
        if (error) {
            *error = std::format("profile '{}' is not defined", *normalized_profile);
        }
        return false;
    }

    if (normalized_profile.has_value()) {
        AppConfig preview = config_;
        std::string profile_error;
        if (!apply_profile_overlay(*normalized_profile, profiles_, preview, profile_error)) {
            if (error) {
                *error = std::format(
                    "profile '{}' could not be applied: {}",
                    *normalized_profile,
                    profile_error);
            }
            return false;
        }
    }

    const fs::path overlay_path = get_profile_defaults_path();
    auto file_lock = acquire_write_lock(overlay_path, error);
    if (!file_lock) return false;
    if (!normalized_profile.has_value()) {
        std::error_code remove_ec;
        fs::remove(overlay_path, remove_ec);
        if (remove_ec) {
            if (error) {
                *error = std::format(
                    "could not clear active profile '{}': {}",
                    overlay_path.string(),
                    remove_ec.message());
            }
            return false;
        }
    } else {
        const std::string payload = std::format(
            "{{\n"
            "    \"active_profile\": \"{}\"\n"
            "}}\n",
            core::utils::escape_json_string(*normalized_profile));

        std::string write_error;
        if (!write_text_atomic(overlay_path, payload, write_error)) {
            if (error) {
                *error = write_error;
            }
            return false;
        }
    }

    load(cwd);
    if (error) {
        error->clear();
    }
    return true;
}

bool ConfigManager::persist_login_profile(std::string_view login_provider,
                                          std::string* error) {
    if (login_provider.empty()) {
        if (error) *error = "login provider cannot be empty";
        return false;
    }

    const auto mapping = resolve_login_profile(login_provider);
    if (!mapping.has_value()) {
        if (error) {
            *error = std::format(
                "unsupported login provider '{}'",
                std::string(login_provider));
        }
        return false;
    }

    const fs::path overlay_path = auth_defaults_overlay_path(get_config_dir());
    auto file_lock = acquire_write_lock(overlay_path, error);
    if (!file_lock) return false;
    AppConfig overlay;
    if (fs::exists(overlay_path)) {
        try {
            overlay = parse_config_file(overlay_path).config;
        } catch (const std::exception& e) {
            core::logging::warn(
                "Failed to parse {}: {}. Rewriting auth login overlay.",
                overlay_path.string(),
                e.what());
        }
    }

    overlay.default_provider = mapping->provider_name;
    overlay.default_model_selection = "manual";

    ProviderConfig& provider_overlay = overlay.providers[mapping->provider_name];
    provider_overlay.auth_type = mapping->auth_type;
    const bool force_session_default_model = mapping->auth_type == "oauth_kimi"
        || mapping->auth_type == "oauth_xai";
    if (force_session_default_model) {
        provider_overlay.model = mapping->default_model;
    } else if (provider_overlay.model.empty()) {
        if (const auto it = config_.providers.find(mapping->provider_name);
            it != config_.providers.end() && !it->second.model.empty()) {
            provider_overlay.model = it->second.model;
        } else {
            provider_overlay.model = mapping->default_model;
        }
    }

    std::string write_error;
    if (!write_text_atomic(overlay_path,
                           serialize_login_profile_overlay(overlay),
                           write_error)) {
        if (error) *error = write_error;
        return false;
    }

    config_.default_provider = mapping->provider_name;
    config_.default_model_selection = "manual";
    ProviderConfig& provider = config_.providers[mapping->provider_name];
    provider.auth_type = mapping->auth_type;
    if (!provider_overlay.api_key.empty()) {
        provider.api_key = provider_overlay.api_key;
    }
    if (!provider_overlay.model.empty()) {
        provider.model = provider_overlay.model;
    }

    for (const auto& [name, overlay_provider] : overlay.providers) {
        if (name == mapping->provider_name) {
            continue;
        }
        ProviderConfig& configured_provider = config_.providers[name];
        if (!overlay_provider.api_key.empty()) {
            configured_provider.api_key = overlay_provider.api_key;
        }
        if (!overlay_provider.model.empty()) {
            configured_provider.model = overlay_provider.model;
        }
    }

    inherit_kimi_oauth_for_code_presets(config_);

    if (error) error->clear();
    return true;
}

bool ConfigManager::persist_local_provider(std::string_view model_path,
                                            std::string_view model_label,
                                            std::string* error) {
    const fs::path overlay_path = model_defaults_overlay_path(get_config_dir());
    auto file_lock = acquire_write_lock(overlay_path, error);
    if (!file_lock) return false;

    const std::string payload = std::format(
        "{{\n"
        "    \"default_provider\": \"local\",\n"
        "    \"default_model_selection\": \"manual\",\n"
        "    \"providers\": {{\n"
        "        \"local\": {{\n"
        "            \"api_type\": \"llamacpp\",\n"
        "            \"model\": \"{}\",\n"
        "            \"model_path\": \"{}\"\n"
        "        }}\n"
        "    }}\n"
        "}}\n",
        core::utils::escape_json_string(std::string(model_label)),
        core::utils::escape_json_string(std::string(model_path)));

    std::string write_error;
    if (!write_text_atomic(overlay_path, payload, write_error)) {
        if (error) *error = write_error;
        return false;
    }

    config_.default_provider = "local";
    config_.default_model_selection = "manual";
    config_.providers["local"] = ProviderConfig{
        .api_type = ApiType::LlamaCppLocal,
        .model    = std::string(model_label),
        .local    = LocalModelConfig{
            .model_path = std::string(model_path),
        },
    };
    return true;
}

bool ConfigManager::persist_mcp_server(const McpServerConfig& server,
                                       SettingsScope scope,
                                       std::optional<std::filesystem::path> working_dir,
                                       std::string* error) {
    if (!remote_route_allowed("mcp")) {
        if (error) *error = "account policy does not allow MCP settings changes";
        return false;
    }
    if (server.name.empty()) {
        if (error) *error = "MCP server name cannot be empty";
        return false;
    }
    if (server.transport != "stdio" && server.transport != "http") {
        if (error) *error = "MCP transport must be either 'stdio' or 'http'";
        return false;
    }
    if (server.transport == "stdio" && server.command.empty()) {
        if (error) *error = "stdio MCP servers require a command";
        return false;
    }
    if (server.transport == "http" && server.url.empty()) {
        if (error) *error = "http MCP servers require a url";
        return false;
    }

    const fs::path cwd = working_dir.value_or(
        last_working_dir_.empty() ? fs::current_path() : last_working_dir_);
    const fs::path overlay_path = get_mcp_overlay_path(scope, cwd);
    auto file_lock = acquire_write_lock(overlay_path, error);
    if (!file_lock) return false;

    std::vector<McpServerConfig> servers;
    if (fs::exists(overlay_path)) {
        try {
            servers = parse_config_file(overlay_path).config.mcp_servers;
        } catch (const std::exception& e) {
            core::logging::warn(
                "Failed to parse {} while persisting MCP servers: {}. Rewriting overlay.",
                overlay_path.string(),
                e.what());
        }
    }

    auto it = std::find_if(
        servers.begin(),
        servers.end(),
        [&](const McpServerConfig& existing) { return existing.name == server.name; });
    if (it == servers.end()) {
        servers.push_back(server);
    } else {
        *it = server;
    }

    std::string write_error;
    if (!write_text_atomic(
            overlay_path,
            serialize_mcp_servers_overlay(servers),
            write_error)) {
        if (error) *error = write_error;
        return false;
    }

    load(cwd);
    if (error) error->clear();
    return true;
}

bool ConfigManager::remove_mcp_server(std::string_view server_name,
                                      SettingsScope scope,
                                      std::optional<std::filesystem::path> working_dir,
                                      std::string* error) {
    if (!remote_route_allowed("mcp")) {
        if (error) *error = "account policy does not allow MCP settings changes";
        return false;
    }
    const std::string trimmed_name = core::utils::str::trim_ascii_copy(server_name);
    if (trimmed_name.empty()) {
        if (error) *error = "MCP server name cannot be empty";
        return false;
    }

    const fs::path cwd = working_dir.value_or(
        last_working_dir_.empty() ? fs::current_path() : last_working_dir_);
    const fs::path overlay_path = get_mcp_overlay_path(scope, cwd);
    auto file_lock = acquire_write_lock(overlay_path, error);
    if (!file_lock) return false;

    std::vector<McpServerConfig> servers;
    if (fs::exists(overlay_path)) {
        try {
            servers = parse_config_file(overlay_path).config.mcp_servers;
        } catch (const std::exception& e) {
            if (error) {
                *error = std::format(
                    "failed to parse MCP overlay '{}': {}",
                    overlay_path.string(),
                    e.what());
            }
            return false;
        }
    }

    const auto erase_begin = std::remove_if(
        servers.begin(),
        servers.end(),
        [&](const McpServerConfig& existing) { return existing.name == trimmed_name; });
    if (erase_begin == servers.end()) {
        if (error) {
            *error = std::format(
                "MCP server '{}' was not found in the {} overlay",
                trimmed_name,
                scope == SettingsScope::User ? "user" : "workspace");
        }
        return false;
    }
    servers.erase(erase_begin, servers.end());

    if (servers.empty()) {
        std::error_code remove_ec;
        fs::remove(overlay_path, remove_ec);
        if (remove_ec) {
            if (error) {
                *error = std::format(
                    "could not remove MCP overlay '{}': {}",
                    overlay_path.string(),
                    remove_ec.message());
            }
            return false;
        }
    } else {
        std::string write_error;
        if (!write_text_atomic(
                overlay_path,
                serialize_mcp_servers_overlay(servers),
                write_error)) {
            if (error) *error = write_error;
            return false;
        }
    }

    load(cwd);
    if (error) error->clear();
    return true;
}

} // namespace core::config
