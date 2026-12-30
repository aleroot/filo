#pragma once

#include "../agent/Agent.hpp"
#include "../config/ConfigManager.hpp"
#include "../llm/ModelRegistry.hpp"
#include "../llm/ModelCatalogDiscovery.hpp"
#include "../llm/ProviderCatalogGrouping.hpp"
#include "../llm/ProviderDefinition.hpp"
#include "../llm/ProviderManager.hpp"
#include "../utils/StringUtils.hpp"

#include <algorithm>
#include <exception>
#include <format>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace core::commands {

struct SkillTurnResolution {
    core::agent::Agent::TurnCallbacks callbacks;
    std::string warning;
};

namespace detail {

inline std::string join_items(const std::vector<std::string>& values) {
    std::string output;
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i > 0) {
            output += ", ";
        }
        output += values[i];
    }
    return output;
}

inline std::string provider_family_key(
    std::string_view provider_name,
    const core::config::ProviderConfig& provider_config) {
    const std::string lowered = core::utils::str::to_lower_ascii_copy(core::utils::str::trim_ascii_copy(provider_name));

    if (const auto* definition = core::llm::find_builtin_provider_definition(lowered)) {
        return std::string(definition->registry_provider);
    }
    switch (provider_config.api_type) {
        case core::config::ApiType::Anthropic:
            return "anthropic";
        case core::config::ApiType::Gemini:
            return "gemini";
        case core::config::ApiType::Kimi:
            return "kimi";
        case core::config::ApiType::Ollama:
            return "ollama";
        case core::config::ApiType::DashScope:
            return "qwen";
        case core::config::ApiType::LlamaCppLocal:
            return "local";
        case core::config::ApiType::OpenAI:
            if (lowered.starts_with("grok")) return "grok";
            if (lowered.starts_with("mistral")) return "mistral";
            if (lowered.starts_with("mimo")) return "mimo";
            if (lowered.starts_with("minimax")) return "minimax";
            return "openai";
        case core::config::ApiType::Unknown:
            break;
    }

    if (lowered.starts_with("claude") || lowered.starts_with("anthropic")) return "anthropic";
    if (lowered.starts_with("grok")) return "grok";
    if (lowered.starts_with("openai")) return "openai";
    if (lowered.starts_with("gemini")) return "gemini";
    if (lowered.starts_with("kimi")) return "kimi";
    if (lowered.starts_with("ollama")) return "ollama";
    if (lowered.starts_with("qwen") || lowered.starts_with("dashscope")) return "qwen";
    if (lowered == "local" || lowered.starts_with("llama")) return "local";
    if (lowered.starts_with("mistral")) return "mistral";
    if (lowered.starts_with("mimo")) return "mimo";
    if (lowered.starts_with("minimax")) return "minimax";
    return {};
}

inline std::string model_family_key(std::string_view model_hint) {
    const std::string lowered = core::utils::str::to_lower_ascii_copy(core::utils::str::trim_ascii_copy(model_hint));
    if (lowered.starts_with("claude")) return "anthropic";
    if (lowered.starts_with("grok")) return "grok";
    if (lowered.starts_with("gemini")) return "gemini";
    if (lowered.starts_with("kimi") || lowered.starts_with("moonshot")) return "kimi";
    if (lowered.starts_with("qwen")) return "qwen";
    if (lowered.starts_with("mistral") || lowered.starts_with("devstral")) return "mistral";
    if (lowered.starts_with("mimo")) return "mimo";
    if (lowered.starts_with("minimax")) return "minimax";
    if (lowered.starts_with("gpt") || lowered.starts_with("o1")
        || lowered.starts_with("o3") || lowered.starts_with("o4")) {
        return "openai";
    }
    return {};
}

inline std::vector<std::string> filter_by_live_model_catalog(
    const std::vector<std::string>& candidates,
    std::string_view requested_model) {
    std::vector<std::string> confirmed;
    std::vector<std::string> unknown;
    for (const auto& candidate : candidates) {
        const auto contains = core::llm::ModelCatalogAvailability::instance()
            .contains_model(candidate, requested_model);
        if (!contains.has_value()) {
            const auto group = core::llm::provider_catalog_group_for(candidate, candidates);
            if (const auto* source = group.find_source(candidate);
                source != nullptr
                && !source->includes_registry_model(requested_model)) {
                continue;
            }
            unknown.push_back(candidate);
        } else if (*contains) {
            confirmed.push_back(candidate);
        }
    }
    return confirmed.empty() ? unknown : confirmed;
}

inline bool try_select_provider(
    std::string_view provider_name,
    std::string_view requested_model,
    std::string_view original_hint,
    SkillTurnResolution& resolution) {
    const auto& config = core::config::ConfigManager::get_instance().get_config();
    const auto provider_it = config.providers.find(std::string(provider_name));
    if (provider_it == config.providers.end()) {
        resolution.warning = std::format(
            "Skill model '{}' references unavailable provider '{}'; using the current model.",
            original_hint,
            provider_name);
        return false;
    }

    const std::string effective_model = requested_model.empty()
        ? provider_it->second.model
        : core::utils::str::trim_ascii_copy(requested_model);
    if (effective_model.empty()) {
        resolution.warning = std::format(
            "Skill model '{}' resolved to provider '{}' without a concrete model; using the current model.",
            original_hint,
            provider_name);
        return false;
    }

    try {
        resolution.callbacks.provider_override =
            core::llm::ProviderManager::get_instance().get_provider(std::string(provider_name));
        resolution.callbacks.model_override = effective_model;
        resolution.warning.clear();
        return true;
    } catch (const std::exception& e) {
        resolution.warning = std::format(
            "Skill model '{}' could not load provider '{}': {}; using the current model.",
            original_hint,
            provider_name,
            e.what());
        return false;
    }
}

inline bool try_select_from_candidates(
    const std::vector<std::string>& candidates,
    std::string_view requested_model,
    std::string_view original_hint,
    std::optional<std::string_view> preferred_provider,
    SkillTurnResolution& resolution,
    bool allow_single_candidate = true) {
    if (candidates.empty()) {
        return false;
    }

    // Default configs now ship several Qwen family presets (public DashScope,
    // Coding Plan, Token Plan). Prefer providers that are actually registered
    // so unused sibling plans do not make a skill model hint ambiguous.
    std::vector<std::string> selectable;
    auto& manager = core::llm::ProviderManager::get_instance();
    for (const auto& candidate : candidates) {
        if (manager.has_provider(candidate)) {
            selectable.push_back(candidate);
        }
    }
    const std::vector<std::string>& pool =
        selectable.empty() ? candidates : selectable;

    if (preferred_provider.has_value()) {
        if (const auto preferred_it = std::ranges::find(pool, std::string(*preferred_provider));
            preferred_it != pool.end()) {
            return try_select_provider(*preferred_it, requested_model, original_hint, resolution);
        }
    }

    const auto& config = core::config::ConfigManager::get_instance().get_config();
    if (!config.default_provider.empty()) {
        if (const auto default_it = std::ranges::find(pool, config.default_provider);
            default_it != pool.end()) {
            return try_select_provider(*default_it, requested_model, original_hint, resolution);
        }
    }

    if (allow_single_candidate && pool.size() == 1) {
        return try_select_provider(pool.front(), requested_model, original_hint, resolution);
    }
    if (!allow_single_candidate) {
        return false;
    }

    // When several family members are live, pick the registry's canonical
    // provider ("qwen", "grok", ...) rather than warning and giving up.
    if (const auto model_info =
            core::llm::ModelRegistry::instance().get_info(requested_model);
        model_info.has_value() && !model_info->provider.empty()) {
        if (const auto canonical_it = std::ranges::find(pool, model_info->provider);
            canonical_it != pool.end()) {
            return try_select_provider(
                *canonical_it, requested_model, original_hint, resolution);
        }
    }
    const std::string hinted_family = model_family_key(requested_model);
    if (!hinted_family.empty()) {
        if (const auto family_it = std::ranges::find(pool, hinted_family);
            family_it != pool.end()) {
            return try_select_provider(
                *family_it, requested_model, original_hint, resolution);
        }
    }

    resolution.warning = std::format(
        "Skill model '{}' matches multiple configured providers ({}); using the current model.",
        original_hint,
        join_items(pool));
    return false;
}

inline SkillTurnResolution resolve_skill_turn(
    std::string_view model_hint,
    const std::vector<std::string>& allowed_tools,
    std::optional<std::string_view> preferred_provider = std::nullopt) {
    SkillTurnResolution resolution;
    resolution.callbacks.allowed_tools = allowed_tools;

    const std::string trimmed_hint = core::utils::str::trim_ascii_copy(model_hint);
    if (trimmed_hint.empty()) {
        return resolution;
    }

    const auto& config = core::config::ConfigManager::get_instance().get_config();

    const std::size_t slash = trimmed_hint.find('/');
    if (slash != std::string::npos) {
        const std::string provider_name = core::utils::str::trim_ascii_copy(std::string_view(trimmed_hint).substr(0, slash));
        const std::string model_name = core::utils::str::trim_ascii_copy(std::string_view(trimmed_hint).substr(slash + 1));
        if (!provider_name.empty()) {
            if (try_select_provider(provider_name, model_name, trimmed_hint, resolution)) {
                return resolution;
            }
            return resolution;
        }
    }

    if (config.providers.contains(trimmed_hint)) {
        try_select_provider(trimmed_hint, {}, trimmed_hint, resolution);
        return resolution;
    }

    std::vector<std::string> exact_model_matches;
    for (const auto& [provider_name, provider_config] : config.providers) {
        if (provider_config.model == trimmed_hint) {
            exact_model_matches.push_back(provider_name);
        }
    }
    exact_model_matches = filter_by_live_model_catalog(exact_model_matches, trimmed_hint);
    if (try_select_from_candidates(
            exact_model_matches,
            trimmed_hint,
            trimmed_hint,
            preferred_provider,
            resolution,
            !preferred_provider.has_value())) {
        return resolution;
    }
    // Built-in plans ship a configured default model, so a hint can exact-match
    // a provider the user never authenticated. That must not shadow the wider
    // family search, which may still find a registered provider that serves the
    // model. Keep the more specific warning only if nothing better turns up.
    std::string exact_match_warning = std::move(resolution.warning);
    resolution.warning.clear();

    const auto restore_exact_match_warning = [&] {
        if (resolution.warning.empty() && !exact_match_warning.empty()) {
            resolution.warning = std::move(exact_match_warning);
        }
    };

    if (const auto model_info = core::llm::ModelRegistry::instance().get_info(trimmed_hint);
        model_info.has_value()) {
        std::vector<std::string> family_matches;
        for (const auto& [provider_name, provider_config] : config.providers) {
            if (provider_family_key(provider_name, provider_config) == model_info->provider) {
                family_matches.push_back(provider_name);
            }
        }
        family_matches = filter_by_live_model_catalog(family_matches, trimmed_hint);

        if (try_select_from_candidates(
                family_matches,
                trimmed_hint,
                trimmed_hint,
                preferred_provider,
                resolution)) {
            return resolution;
        }
        if (!resolution.warning.empty()) {
            return resolution;
        }

        restore_exact_match_warning();
        if (!resolution.warning.empty()) {
            return resolution;
        }

        resolution.warning = std::format(
            "Skill model '{}' is not available in the configured '{}' providers; using the current model.",
            trimmed_hint,
            model_info->provider);
        return resolution;
    }

    if (const std::string hinted_family = model_family_key(trimmed_hint);
        !hinted_family.empty()) {
        std::vector<std::string> family_matches;
        for (const auto& [provider_name, provider_config] : config.providers) {
            if (provider_family_key(provider_name, provider_config) == hinted_family) {
                family_matches.push_back(provider_name);
            }
        }
        family_matches = filter_by_live_model_catalog(family_matches, trimmed_hint);

        if (try_select_from_candidates(
                family_matches,
                trimmed_hint,
                trimmed_hint,
                preferred_provider,
                resolution)) {
            return resolution;
        }
        if (!resolution.warning.empty()) {
            return resolution;
        }

        restore_exact_match_warning();
        if (!resolution.warning.empty()) {
            return resolution;
        }

        resolution.warning = std::format(
            "Skill model '{}' is not available in the configured '{}' providers; using the current model.",
            trimmed_hint,
            hinted_family);
        return resolution;
    }

    restore_exact_match_warning();
    if (!resolution.warning.empty()) {
        return resolution;
    }

    resolution.warning = std::format(
        "Skill model '{}' is not available; using the current model.",
        trimmed_hint);
    return resolution;
}

} // namespace detail

} // namespace core::commands
