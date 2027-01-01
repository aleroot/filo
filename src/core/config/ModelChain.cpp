#include "ModelChain.hpp"

#include "ConfigManager.hpp"
#include "core/utils/StringUtils.hpp"

#include <algorithm>
#include <format>
#include <utility>

namespace core::config {
namespace {

[[nodiscard]] bool same_model(const ModelCandidate& a, const ModelCandidate& b) noexcept {
    return a.provider == b.provider && a.model == b.model;
}

[[nodiscard]] bool avoids(AvoidConversation avoid,
                          const ModelCandidate& candidate,
                          ConversationModel conversation) noexcept {
    switch (avoid) {
        case AvoidConversation::None: return false;
        case AvoidConversation::Model: return candidate.conversation;
        case AvoidConversation::Provider:
            return !conversation.provider.empty() && candidate.provider == conversation.provider;
    }
    return false;
}

// The provider and model @p choice names, or a candidate saying why it names
// none; nothing when the choice leaves everything to a conversation that is
// not there. @p key is the choice's place in the configuration.
[[nodiscard]] std::optional<ModelCandidate> resolve_choice(const AppConfig& config,
                                                           const ModelChoice& choice,
                                                           std::string_view key,
                                                           ConversationModel conversation) {
    ModelCandidate candidate{
        .provider = choice.provider.empty() ? std::string(conversation.provider) : choice.provider,
        .model = choice.model,
        .reasoning_effort = choice.reasoning_effort,
    };
    if (candidate.provider.empty()) {
        if (choice.model.empty()) return std::nullopt;
        candidate.problem = std::format(
            "subagents.{} names model '{}' but no provider, and there is no conversation "
            "to inherit one from.", key, choice.model);
        return candidate;
    }
    if (candidate.model.empty() && candidate.provider == conversation.provider) {
        candidate.model = std::string(conversation.model);
    }
    if (candidate.model.empty()) {
        if (const auto it = config.providers.find(candidate.provider); it != config.providers.end()) {
            candidate.model = it->second.model;
        }
    }
    if (candidate.model.empty()) {
        candidate.problem = std::format("Provider '{}' has no model; set subagents.{}.model.",
                                        candidate.provider, key);
        return candidate;
    }
    candidate.conversation = candidate.provider == conversation.provider
        && candidate.model == conversation.model;
    return candidate;
}

} // namespace

std::optional<AvoidConversation> parse_avoid_conversation(std::string_view value) noexcept {
    if (value == "none") return AvoidConversation::None;
    if (value == "model") return AvoidConversation::Model;
    if (value == "provider") return AvoidConversation::Provider;
    return std::nullopt;
}

std::string_view to_string(AvoidConversation avoid) noexcept {
    switch (avoid) {
        case AvoidConversation::None: return "none";
        case AvoidConversation::Model: return "model";
        case AvoidConversation::Provider: return "provider";
    }
    return "none";
}

ModelPreference model_preference(const SubagentConfig& subagent) {
    return ModelPreference{
        .primary = ModelChoice{
            .provider = subagent.provider,
            .model = subagent.model,
            .reasoning_effort = subagent.reasoning_effort,
        },
        .alternatives = subagent.alternatives.value_or(std::vector<ModelChoice>{}),
        .avoid = subagent.avoid_conversation.value_or(AvoidConversation::None),
    };
}

ModelPreference model_preference(const AppConfig& config, std::string_view name) {
    const auto it = config.subagents.find(std::string(name));
    return it == config.subagents.end() ? ModelPreference{} : model_preference(it->second);
}

std::string ModelCandidate::label() const {
    return std::format("{} · {}", provider, model);
}

const ModelCandidate* ModelChain::first_usable() const noexcept {
    const auto it = std::ranges::find_if(candidates, &ModelCandidate::usable);
    return it == candidates.end() ? nullptr : &*it;
}

void ModelChain::set_effort(const std::optional<std::string>& effort) {
    if (!effort) return;
    for (auto& candidate : candidates) candidate.reasoning_effort = effort;
}

std::string ModelChain::problems() const {
    std::string text;
    for (const auto& candidate : candidates) {
        core::utils::str::append_separated(text, candidate.problem, " ");
    }
    return text;
}

ModelChain resolve_model_chain(const AppConfig& config,
                               std::string_view name,
                               const ModelPreference& preference,
                               ConversationModel conversation,
                               const CandidateCheck& unavailable) {
    ModelChain chain;
    const auto add = [&](std::optional<ModelCandidate> candidate) {
        if (!candidate) return;
        if (candidate->usable()
            && std::ranges::any_of(chain.candidates, [&](const ModelCandidate& earlier) {
                   return earlier.usable() && same_model(earlier, *candidate);
               })) {
            return;
        }
        candidate->avoided = candidate->usable() && avoids(preference.avoid, *candidate, conversation);
        chain.candidates.push_back(std::move(*candidate));
    };

    add(resolve_choice(config, preference.primary, name, conversation));
    for (std::size_t i = 0; i < preference.alternatives.size(); ++i) {
        ModelChoice alternative = preference.alternatives[i];
        // The profile's effort is every choice's default: its levels are
        // the same words on every provider.
        if (!alternative.reasoning_effort) alternative.reasoning_effort = preference.primary.reasoning_effort;
        add(resolve_choice(config, alternative, std::format("{}.alternatives[{}]", name, i), conversation));
    }
    std::ranges::stable_partition(chain.candidates, [](const ModelCandidate& candidate) {
        return !candidate.avoided;
    });
    if (unavailable) {
        for (auto& candidate : chain.candidates) {
            if (candidate.usable() && !candidate.conversation) candidate.problem = unavailable(candidate);
        }
    }
    if (!conversation.provider.empty() && !conversation.model.empty()) {
        add(ModelCandidate{
            .provider = std::string(conversation.provider),
            .model = std::string(conversation.model),
            .conversation = true,
        });
    }
    return chain;
}

std::string describe(const ModelChoice& choice) {
    if (choice.provider.empty() && choice.model.empty()) return "Conversation's model";
    if (choice.provider.empty()) return choice.model;
    if (choice.model.empty()) return std::format("{} · its default model", choice.provider);
    return std::format("{} · {}", choice.provider, choice.model);
}

std::string describe_fallbacks(const ModelPreference& preference) {
    std::string text;
    for (const auto& alternative : preference.alternatives) {
        text += text.empty() ? "then " : ", ";
        text += describe(alternative);
    }
    if (preference.avoid != AvoidConversation::None) {
        core::utils::str::append_separated(
            text, std::format("avoids the conversation's {}", to_string(preference.avoid)), "; ");
    }
    return text;
}

} // namespace core::config
