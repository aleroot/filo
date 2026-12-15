#include "../ModelCatalogProvider.hpp"

#include "ModelCatalogJson.hpp"
#include "ModelCatalogTraits.hpp"
#include "../AntigravityModelTraits.hpp"
#include "core/utils/JsonUtils.hpp"

#include <simdjson.h>

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace core::llm {
namespace {

// Ids the real hub client keeps out of its model picker: retired preview
// chat builds, the superseded Gemini 2.5 Pro route, the Hydrogen worker
// the Argon orchestrator offloads to (it is listed as "Gemini 4 Hydrogen
// (Orchestrator)" but never offered for selection), the 2.33.0 SKUs the hub
// runs on its own (the `tieredModelIds` Hydrogen levels, which share
// Hydrogen's display names and would fold into a second "Gemini 4 Hydrogen",
// and the unnamed `-sonar` build), and the editor's tab-completion models
// (4096-token output, no display name).
constexpr std::string_view kDeniedModelIds[] = {
    "chat_20706", "chat_23310", "gemini-2.5-pro", "gemini-flash-worker-agy",
    "gemini-4-hydrogen-sonar", "gemini-4-hydrogen-tiered-high",
    "gemini-4-hydrogen-tiered-xhigh",
    "tab_flash_lite_preview", "tab_jump_flash_lite_preview"};

/// The context size at which the hub compacts a conversation on @p model: the
/// `max_token_limit` of the model's `CASCADE_USE_EXPERIMENT_CHECKPOINTER`
/// experiment (a JSON document in a string), e.g. 512000 for Hydrogen and
/// 128000 for Flash Lite against a 1M window. Keys with a `/` suffix are
/// variants behind other flags (`/claude-1m_840k`) and are ignored.
[[nodiscard]] std::optional<int32_t> checkpoint_token_limit(simdjson::dom::object model) {
    std::string_view config;
    if (model.at_pointer("/modelExperiments/experiments/CASCADE_USE_EXPERIMENT_CHECKPOINTER/stringValue")
            .get(config) != simdjson::SUCCESS) {
        return std::nullopt;
    }
    simdjson::dom::parser parser;
    simdjson::dom::element checkpointer;
    if (parser.parse(config.data(), config.size()).get(checkpointer) != simdjson::SUCCESS) {
        return std::nullopt;
    }
    if (bool enabled = false;
        checkpointer["enabled"].get(enabled) != simdjson::SUCCESS || !enabled) {
        return std::nullopt;
    }
    // proto3 JSON writes the int64 as a string.
    int64_t limit = 0;
    if (std::string_view text; checkpointer["max_token_limit"].get(text) == simdjson::SUCCESS) {
        const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), limit);
        if (error != std::errc{} || end != text.data() + text.size()) return std::nullopt;
    } else if (checkpointer["max_token_limit"].get(limit) != simdjson::SUCCESS) {
        return std::nullopt;
    }
    if (limit <= 0 || limit > std::numeric_limits<int32_t>::max()) return std::nullopt;
    return static_cast<int32_t>(limit);
}

[[nodiscard]] bool is_denied_model_id(std::string_view id) {
    for (const auto denied : kDeniedModelIds) {
        if (denied == id) return true;
    }
    return false;
}

/// Folds the per-level SKUs of every family sold at more than one thinking
/// level into a single model, so the picker lists `claude-opus-5-5` once and
/// the session's reasoning effort selects the SKU (see AntigravityModelTraits).
/// The family takes the place of its first SKU; the SKU ids stay reachable as
/// aliases, so a configured `claude-opus-5-5-high` still resolves to it. Limits
/// and capabilities are the ones every level shares.
[[nodiscard]] std::vector<ModelInfo> fold_thinking_variants(std::vector<ModelInfo> skus) {
    std::map<std::string, std::vector<std::size_t>, std::less<>> families;
    for (std::size_t i = 0; i < skus.size(); ++i) {
        if (const auto variant = antigravity::split_thinking_variant(skus[i].canonical_id)) {
            families[std::string(variant->family)].push_back(i);
        }
    }

    std::vector<ModelInfo> models;
    models.reserve(skus.size());
    std::vector<bool> folded(skus.size(), false);
    for (std::size_t i = 0; i < skus.size(); ++i) {
        if (folded[i]) continue;
        const auto variant = antigravity::split_thinking_variant(skus[i].canonical_id);
        const auto family = variant ? families.find(variant->family) : families.end();
        if (family == families.end() || family->second.size() < 2) {
            models.push_back(std::move(skus[i]));
            continue;
        }

        ModelInfo merged;
        merged.canonical_id = family->first;
        merged.provider = skus[i].provider;
        merged.display_name = skus[i].display_name == skus[i].canonical_id
            ? family->first
            : antigravity::family_display_name(skus[i].display_name);
        merged.capabilities = skus[i].capabilities;
        const auto shared_limit = [](int32_t current, int32_t sku) {
            if (sku <= 0) return current;
            return current <= 0 ? sku : std::min(current, sku);
        };
        std::vector<std::string_view> levels;
        for (const std::size_t index : family->second) {
            ModelInfo& sku = skus[index];
            folded[index] = true;
            // A view into the level table, not into the id moved below.
            const std::string_view level = antigravity::split_thinking_variant(sku.canonical_id)->level;
            levels.push_back(*std::ranges::find(antigravity::kThinkingLevels, level));
            merged.capabilities &= sku.capabilities;
            merged.context_window = shared_limit(merged.context_window, sku.context_window);
            merged.max_output_tokens =
                shared_limit(merged.max_output_tokens, sku.max_output_tokens);
            if (sku.auto_compact_token_limit) {
                merged.auto_compact_token_limit = shared_limit(
                    merged.auto_compact_token_limit.value_or(0), *sku.auto_compact_token_limit);
            }
            std::ranges::move(sku.catalog_skus, std::back_inserter(merged.catalog_skus));
            merged.aliases.push_back(std::move(sku.canonical_id));
        }
        merged.reasoning = antigravity::thinking_family_profile(levels);
        models.push_back(std::move(merged));
    }
    return models;
}

} // namespace

CodeAssistModelCatalogProvider::CodeAssistModelCatalogProvider(
    std::string provider_name)
    : provider_name_(std::move(provider_name)) {
    if (provider_name_.empty()) {
        provider_name_ = "gemini-antigravity";
    }
}

std::string_view CodeAssistModelCatalogProvider::provider_name() const noexcept {
    return provider_name_;
}

std::string CodeAssistModelCatalogProvider::model_list_path(
    std::string_view /*page_token*/) const {
    // Single unpaginated endpoint; `fetchAvailableModels` ignores any token.
    return "/v1internal:fetchAvailableModels";
}

ModelCatalogRequest
CodeAssistModelCatalogProvider::catalog_request(std::string_view /*page_token*/,
                                                const core::auth::AuthInfo& auth) const {
    // The hub posts `{"project":"aicode-consumers"}` (its account's project).
    const auto project = auth.properties.find("project_id");
    if (project == auth.properties.end() || project->second.empty()) {
        return {.method = "POST", .body = "{}"};
    }
    return {.method = "POST",
            .body = R"({"project":")" + core::utils::escape_json_string(project->second) + "\"}"};
}

ModelCatalogResult CodeAssistModelCatalogProvider::parse_models_response(
    std::string_view body) const {
    simdjson::dom::parser parser;
    simdjson::dom::element document;
    ModelCatalogResult result = catalog::parse_catalog_json(body, document, parser);
    if (!result.ok()) return result;

    simdjson::dom::object models;
    if (document["models"].get(models) != simdjson::SUCCESS) {
        result.error = "Cloud Code Assist model catalog response is missing models{}";
        return result;
    }

    // The hub keeps its media models out of the agent picker: image
    // generators (Nano Banana & co.), and since 2.41.1 music and speech
    // generators; none of them can drive a tool loop.
    std::vector<std::string_view> media_models;
    for (const std::string_view list : {"imageGenerationModelIds", "musicGenerationModelIds",
                                        "ttsModelIds", "audioTranscriptionModelIds"}) {
        simdjson::dom::array ids;
        if (document[list].get(ids) != simdjson::SUCCESS) continue;
        for (const auto id : ids) {
            std::string_view value;
            if (id.get(value) == simdjson::SUCCESS) media_models.push_back(value);
        }
    }

    for (auto field : models) {
        simdjson::dom::object model_object;
        if (field.value.get(model_object) != simdjson::SUCCESS) continue;

        const std::string_view id = field.key;
        if (id.empty()) continue;

        const catalog::JsonObjectView model(model_object);
        if (model.optional_boolean("isInternal").value_or(false)) continue;
        // A SKU the account's plan does not include (e.g. Gemini 4 Carbon
        // outside Ultra): listed for upsell, answered 404 when called.
        if (model.optional_boolean("disabled").value_or(false)) continue;
        if (is_denied_model_id(id) || std::ranges::find(media_models, id) != media_models.end()) {
            continue;
        }

        ModelInfo info;
        info.canonical_id = std::string(id);
        info.provider = provider_name_;
        if (!model.string("displayName", info.display_name)
            || info.display_name.empty()) {
            info.display_name = info.canonical_id;
        }
        info.context_window = model.first_integer({"maxTokens", "inputTokenLimit"});
        info.max_output_tokens =
            model.first_integer({"maxOutputTokens", "outputTokenLimit"});

        ModelCapabilities capabilities = catalog::kToolCapabilities;
        if (model.boolean("supportsImages")) {
            capabilities |= static_cast<uint32_t>(ModelCapability::Vision);
        }
        if (model.boolean("supportsVideo")) {
            capabilities |= static_cast<uint32_t>(ModelCapability::VideoInput);
        }
        if (model.boolean("supportsThinking")) {
            capabilities |= static_cast<uint32_t>(ModelCapability::Reasoning);
        }
        info.capabilities = capabilities;
        info.auto_compact_token_limit = checkpoint_token_limit(model_object);

        // What the hub sends for this id: its telemetry enum, output cap and
        // thinking level, which a folded family keeps per level.
        CatalogSku sku{.id = info.canonical_id, .max_output_tokens = info.max_output_tokens};
        // An absent enum leaves the label empty.
        static_cast<void>(model.string("model", sku.wire_label));
        if (int64_t level = 0;
            model_object["thinkingLevel"].get(level) == simdjson::SUCCESS && level > 0) {
            sku.thinking_level = level;
        }
        info.catalog_skus.push_back(std::move(sku));

        result.models.push_back(std::move(info));
    }

    result.models = fold_thinking_variants(std::move(result.models));
    return result;
}

} // namespace core::llm
