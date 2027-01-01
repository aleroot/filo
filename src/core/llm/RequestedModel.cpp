#include "RequestedModel.hpp"

#include "LLMProvider.hpp"
#include "ModelCatalogDiscovery.hpp"
#include "ModelMetadata.hpp"
#include "ModelRegistry.hpp"
#include "ProviderCredentialStatus.hpp"
#include "ProviderManager.hpp"
#include "../config/ConfigManager.hpp"
#include "../utils/StringUtils.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstddef>
#include <exception>
#include <format>
#include <optional>
#include <utility>

namespace core::llm {
namespace {

using core::config::ModelChoice;
using core::utils::str::to_lower_ascii_copy;

constexpr std::size_t kMaxSuggestions = 20;
constexpr auto kCatalogWait = std::chrono::milliseconds(3000);

[[nodiscard]] std::vector<std::string> words_of(std::string_view text) {
    std::vector<std::string> words;
    std::string word;
    for (const char c : to_lower_ascii_copy(text)) {
        if (std::isalnum(static_cast<unsigned char>(c)) != 0) {
            word += c;
        } else if (!word.empty()) {
            words.push_back(std::exchange(word, {}));
        }
    }
    if (!word.empty()) words.push_back(std::move(word));
    return words;
}

// "provider · id" for each listed model that has every one of @p words in its
// id or name, in catalog order; empty when none has.
[[nodiscard]] std::string suggestions(std::span<const ServedModels> served,
                                      const std::vector<std::string>& words) {
    std::string text;
    std::size_t found = 0;
    for (const auto& provider : served) {
        for (const auto& model : provider.models) {
            const auto haystack = to_lower_ascii_copy(model.id + " " + model.name);
            if (!std::ranges::all_of(words, [&](const std::string& word) { return haystack.contains(word); })) {
                continue;
            }
            if (++found > kMaxSuggestions) continue;
            core::utils::str::append_separated(text, std::format("{} · {}", provider.provider, model.id), ", ");
        }
    }
    if (found > kMaxSuggestions) text += std::format(", and {} more", found - kMaxSuggestions);
    return text;
}

template <typename T>
[[nodiscard]] std::string joined(std::span<const T> items, std::string T::* field) {
    std::string text;
    for (const auto& item : items) core::utils::str::append_separated(text, item.*field, ", ");
    return text;
}

[[nodiscard]] std::shared_ptr<LLMProvider> registered_provider(const std::string& name) {
    try {
        return ProviderManager::get_instance().get_provider(name);
    } catch (const std::exception&) {
        return {};
    }
}

/// A provider a requested model may run on.
struct Source {
    std::string name;
    std::shared_ptr<LLMProvider> provider;  ///< Null when it is configured but not open.
};

/// The providers of one request: the conversation's own and the configured.
class Sources {
public:
    Sources(const core::config::AppConfig& config,
            core::config::ConversationModel conversation,
            const std::shared_ptr<LLMProvider>& conversation_provider)
        : config_(config), conversation_(conversation), conversation_provider_(conversation_provider) {}

    /// Those that can serve a request now, by name.
    [[nodiscard]] std::vector<Source> signed_in() const {
        std::vector<Source> sources;
        for (const auto& [name, provider_config] : config_.providers) {
            auto source = open(name);
            if (source.provider && !credentials_missing(provider_credential_state(source.provider))) {
                sources.push_back(std::move(source));
            }
        }
        if (std::string own(conversation_.provider); !own.empty() && !config_.providers.contains(own)) {
            sources.push_back(open(own));
        }
        std::ranges::sort(sources, {}, &Source::name);
        return sources;
    }

    /// The provider called @p name; nullopt when there is none.
    [[nodiscard]] std::optional<Source> named(const std::string& name) const {
        auto source = open(name);
        if (!source.provider && !config_.providers.contains(name)) return std::nullopt;
        return source;
    }

    /// The model @p provider runs when none is named; empty when unset.
    [[nodiscard]] std::string default_model(const std::string& provider) const {
        if (provider == conversation_.provider) return std::string(conversation_.model);
        const auto it = config_.providers.find(provider);
        return it == config_.providers.end() ? std::string() : it->second.model;
    }

    /// What each of @p sources serves, by its live catalog, else by Filo's
    /// registry. Every catalog is asked for first, so those not fetched yet
    /// arrive together and share one wait.
    [[nodiscard]] std::vector<ServedModels> served_by(const std::vector<Source>& sources) const {
        for (const auto& source : sources) (void)catalog(source, std::chrono::milliseconds::zero());
        const auto deadline = std::chrono::steady_clock::now() + kCatalogWait;
        std::vector<ServedModels> served;
        for (const auto& source : sources) {
            const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(
                deadline - std::chrono::steady_clock::now());
            served.push_back(served_models(source, catalog(source, std::max(left, std::chrono::milliseconds::zero()))));
        }
        return served;
    }

private:
    [[nodiscard]] Source open(const std::string& name) const {
        return {name, name == conversation_.provider ? conversation_provider_ : registered_provider(name)};
    }

    [[nodiscard]] static std::vector<ModelInfo> catalog(const Source& source, std::chrono::milliseconds wait) {
        if (!source.provider || source.provider->capabilities().is_local) return {};
        return request_model_catalog_snapshot(source.provider, source.name, {}, wait).models;
    }

    [[nodiscard]] ServedModels served_models(const Source& source, const std::vector<ModelInfo>& live) const {
        std::vector<ModelInfo> registry;
        if (const auto it = config_.providers.find(source.name); it != config_.providers.end()) {
            registry = ModelRegistry::instance().get_by_provider(
                model_registry_provider_key(source.name, it->second.api_type));
        }
        ServedModels served{.provider = source.name, .listed_by_provider = !live.empty()};
        for (const auto& model : resolve_model_catalog(live, registry).models) {
            served.models.push_back({.id = model.canonical_id, .name = model.display_name});
        }
        // A model in use counts as served even where the catalog leaves it out.
        if (auto model = default_model(source.name); !model.empty()
            && !std::ranges::contains(served.models, model, &ServedModels::Model::id)) {
            served.models.push_back({.id = std::move(model)});
        }
        return served;
    }

    const core::config::AppConfig& config_;
    core::config::ConversationModel conversation_;
    const std::shared_ptr<LLMProvider>& conversation_provider_;
};

} // namespace

std::expected<ModelChoice, std::string> match_requested_model(
    const ModelRequest& request,
    std::span<const ServedModels> served,
    core::config::ConversationModel conversation) {
    const auto wanted = to_lower_ascii_copy(request.model);
    std::vector<ModelChoice> matches;
    for (const auto& provider : served) {
        const auto model = std::ranges::find_if(provider.models, [&](const ServedModels::Model& listed) {
            return to_lower_ascii_copy(listed.id) == wanted;
        });
        if (model == provider.models.end()) continue;
        ModelChoice match{.provider = provider.provider, .model = model->id};
        if (match.provider == conversation.provider) return match;
        matches.push_back(std::move(match));
    }
    if (matches.size() == 1) return std::move(matches.front());
    if (matches.size() > 1) {
        return std::unexpected(std::format("Model '{}' is served by several providers: {}. Pass `provider` too.",
                                           request.model, joined(std::span<const ModelChoice>(matches), &ModelChoice::provider)));
    }

    const bool named_provider = !request.provider.empty();
    const auto refused = named_provider
        ? std::format("Provider '{}' has no model with the id '{}'.", request.provider, request.model)
        : std::format("No signed-in provider lists a model with the id '{}'.", request.model);
    if (const auto close = suggestions(served, words_of(request.model)); !close.empty()) {
        return std::unexpected(std::format("{} Pass one of these exact ids: {}.", refused, close));
    }
    if (named_provider) {
        if (std::ranges::none_of(served, &ServedModels::listed_by_provider)) {
            return ModelChoice{.provider = request.provider, .model = request.model};
        }
        return std::unexpected(std::format("{} It lists: {}.", refused, suggestions(served, {})));
    }
    return std::unexpected(std::format("{} Signed-in providers: {}.", refused,
                                       joined(served, &ServedModels::provider)));
}

std::expected<ModelChoice, std::string> resolve_requested_model(
    const core::config::AppConfig& config,
    const ModelRequest& request,
    core::config::ConversationModel conversation,
    const std::shared_ptr<LLMProvider>& conversation_provider) {
    const Sources sources(config, conversation, conversation_provider);
    if (request.provider.empty()) {
        return match_requested_model(request, sources.served_by(sources.signed_in()), conversation);
    }
    auto source = sources.named(request.provider);
    if (!source) {
        const auto known = sources.signed_in();
        return std::unexpected(std::format("Unknown provider '{}'. Signed-in providers: {}.", request.provider,
                                           joined(std::span<const Source>(known), &Source::name)));
    }
    if (!request.model.empty()) {
        return match_requested_model(request, sources.served_by({std::move(*source)}), conversation);
    }
    auto model = sources.default_model(request.provider);
    if (model.empty()) {
        return std::unexpected(std::format("Provider '{}' has no default model; pass `model` too.",
                                           request.provider));
    }
    return ModelChoice{.provider = request.provider, .model = std::move(model)};
}

} // namespace core::llm
