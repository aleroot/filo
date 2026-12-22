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

// For a catalog without `agentModelSorts` (the list the hub's picker shows):
// ids the real hub client keeps out of its model picker: retired preview
// chat builds, the superseded Gemini 2.5 Pro route, the worker the
// orchestrators offload to (listed as "Gemini Helium (Orchestrator)", earlier
// "Gemini 4 Hydrogen (Orchestrator)", but never offered for selection), the
// SKUs the hub runs on its own (the `tieredModelIds` Hydrogen and Helium
// levels, which share their family's display names and would fold into a
// second family, and the unnamed `-sonar` build), and the editor's
// tab-completion models (4096-token output, no display name).
constexpr std::string_view kDeniedModelIds[] = {
    "chat_20706", "chat_23310", "gemini-2.5-pro", "gemini-flash-worker-agy",
    "gemini-4-hydrogen-sonar", "gemini-4-hydrogen-tiered-high",
    "gemini-4-hydrogen-tiered-xhigh", "gemini-helium-tiered-high",
    "gemini-helium-tiered-xhigh",
    "tab_flash_lite_preview", "tab_jump_flash_lite_preview"};

/// The model experiment that configures the hub's checkpointer.
constexpr std::string_view kCheckpointerExperiment = "CASCADE_USE_EXPERIMENT_CHECKPOINTER";

/// The `max_token_limit` of one checkpointer config (a JSON document in a
/// string) when it is enabled.
[[nodiscard]] std::optional<int32_t> checkpointer_token_limit(std::string_view config) {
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

/// The context sizes at which the hub compacts a conversation on @p model:
/// the `max_token_limit` of the model's `CASCADE_USE_EXPERIMENT_CHECKPOINTER`
/// experiment, e.g. 512000 for Hydrogen and 128000 for Flash Lite against a
/// 1M window, and of each `CASCADE_USE_EXPERIMENT_CHECKPOINTER/<variant>`,
/// which the hub uses instead for an account whose `checkpoint-variant` flag
/// names that variant (`claude-1m_840k`: 840000 for Claude). A disabled
/// variant is left out, so such an account keeps the base limit.
void read_checkpoint_limits(simdjson::dom::object model, ModelInfo& info) {
    simdjson::dom::object experiments;
    if (model.at_pointer("/modelExperiments/experiments").get(experiments) != simdjson::SUCCESS) {
        return;
    }
    for (const auto field : experiments) {
        std::string_view key = field.key;
        if (!key.starts_with(kCheckpointerExperiment)) continue;
        key.remove_prefix(kCheckpointerExperiment.size());
        if (!key.empty() && (key.size() == 1 || key.front() != '/')) continue;
        std::string_view config;
        if (field.value["stringValue"].get(config) != simdjson::SUCCESS) continue;
        const auto limit = checkpointer_token_limit(config);
        if (!limit) continue;
        if (key.empty()) {
            info.auto_compact_token_limit = limit;
        } else {
            info.auto_compact_token_limit_variants.push_back(
                {.variant = std::string(key.substr(1)), .token_limit = *limit});
        }
    }
}

/// The wire enum of the model the hub executes @p model's plans with: the
/// `executionModel` of its `plan-execute-config` experiment, a JSON document in
/// a string. Empty for a model that works alone.
[[nodiscard]] std::string execution_model_enum(simdjson::dom::object model) {
    std::string_view config;
    if (model.at_pointer("/modelExperiments/experiments/plan-execute-config/stringValue").get(config)
        != simdjson::SUCCESS) {
        return {};
    }
    simdjson::dom::parser parser;
    std::string_view execution_model;
    if (parser.parse(config.data(), config.size())["executionModel"].get(execution_model)
        != simdjson::SUCCESS) {
        return {};
    }
    return std::string(execution_model);
}

/// The id of the model in @p models whose wire enum is @p model_enum and that
/// the account can use, or empty. The hub hides the execution model from its
/// picker, so every entry is searched.
[[nodiscard]] std::string id_of_enum(simdjson::dom::object models, std::string_view model_enum) {
    if (model_enum.empty()) return {};
    for (const auto field : models) {
        std::string_view value;
        if (field.value["model"].get(value) != simdjson::SUCCESS || value != model_enum) continue;
        bool disabled = false;
        if (field.value["disabled"].get(disabled) == simdjson::SUCCESS && disabled) continue;
        return std::string(field.key);
    }
    return {};
}

[[nodiscard]] bool is_denied_model_id(std::string_view id) {
    for (const auto denied : kDeniedModelIds) {
        if (denied == id) return true;
    }
    return false;
}

/// The SKUs one model folds: their indexes in catalog order, and the family's
/// display name when the catalog names it.
struct ThinkingFamily {
    std::string display_name;
    std::vector<std::size_t> members;
};
using ThinkingFamilies = std::map<std::string, ThinkingFamily, std::less<>>;

/// Families read off the SKU ids, for a catalog without `groupedModels`: every
/// id that ends in a thinking level belongs to the family its prefix names.
[[nodiscard]] ThinkingFamilies inferred_thinking_families(const std::vector<ModelInfo>& skus) {
    ThinkingFamilies families;
    for (std::size_t i = 0; i < skus.size(); ++i) {
        if (const auto variant = antigravity::split_thinking_variant(skus[i].canonical_id)) {
            families[std::string(variant->family)].members.push_back(i);
        }
    }
    return families;
}

/// The families the hub's picker groups (`groupedModels`): `<family>` with the
/// `<family>-<thinkingSuffix>` SKUs it lists. A suffix that is not a thinking
/// level Filo can map an effort to, or a SKU the account cannot use, is left
/// out of its family.
[[nodiscard]] ThinkingFamilies grouped_thinking_families(simdjson::dom::object grouped,
                                                         const std::vector<ModelInfo>& skus) {
    ThinkingFamilies families;
    for (auto field : grouped) {
        const std::string_view family_id = field.key;
        ThinkingFamily family;
        if (std::string_view name; field.value["displayName"].get(name) == simdjson::SUCCESS) {
            family.display_name = std::string(name);
        }
        simdjson::dom::array levels;
        if (field.value["supportedThinkingLevels"].get(levels) != simdjson::SUCCESS) continue;
        for (const auto level : levels) {
            std::string_view suffix;
            if (level["thinkingSuffix"].get(suffix) != simdjson::SUCCESS) continue;
            const std::string id = antigravity::thinking_variant_id(family_id, suffix);
            const auto variant = antigravity::split_thinking_variant(id);
            if (!variant || variant->family != family_id || variant->level != suffix) continue;
            const auto sku = std::ranges::find(skus, id, &ModelInfo::canonical_id);
            if (sku != skus.end()) {
                family.members.push_back(static_cast<std::size_t>(sku - skus.begin()));
            }
        }
        std::ranges::sort(family.members);
        family.members.erase(std::ranges::unique(family.members).begin(), family.members.end());
        families.emplace(std::string(family_id), std::move(family));
    }
    return families;
}

/// Folds the per-level SKUs of every family sold at more than one thinking
/// level into a single model, so the picker lists `gemini-4-hydrogen` once and
/// the session's reasoning effort selects the SKU (see AntigravityModelTraits).
/// The family takes the place of its first SKU; the SKU ids stay reachable as
/// aliases, so a configured `gemini-4-hydrogen-high` still resolves to it.
/// Limits and capabilities are the ones every level shares.
[[nodiscard]] std::vector<ModelInfo> fold_thinking_variants(std::vector<ModelInfo> skus,
                                                            const ThinkingFamilies& families) {
    std::vector<const ThinkingFamily*> family_of(skus.size(), nullptr);
    std::vector<std::string_view> family_id_of(skus.size());
    for (const auto& [id, family] : families) {
        if (family.members.size() < 2) continue;
        for (const std::size_t index : family.members) {
            family_of[index] = &family;
            family_id_of[index] = id;
        }
    }

    std::vector<ModelInfo> models;
    models.reserve(skus.size());
    std::vector<bool> folded(skus.size(), false);
    for (std::size_t i = 0; i < skus.size(); ++i) {
        if (folded[i]) continue;
        const ThinkingFamily* family = family_of[i];
        if (family == nullptr) {
            models.push_back(std::move(skus[i]));
            continue;
        }

        ModelInfo merged;
        merged.canonical_id = std::string(family_id_of[i]);
        merged.provider = skus[i].provider;
        if (!family->display_name.empty()) {
            merged.display_name = family->display_name;
        } else {
            merged.display_name = skus[i].display_name == skus[i].canonical_id
                ? merged.canonical_id
                : antigravity::family_display_name(skus[i].display_name);
        }
        merged.capabilities = skus[i].capabilities;
        const auto shared_limit = [](int32_t current, int32_t sku) {
            if (sku <= 0) return current;
            return current <= 0 ? sku : std::min(current, sku);
        };
        std::vector<std::string_view> levels;
        for (const std::size_t index : family->members) {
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
        // A variant limit is shared like the base one: a level without its
        // own variant compacts at its base limit in that variant too.
        for (const std::size_t index : family->members) {
            for (const auto& entry : skus[index].auto_compact_token_limit_variants) {
                auto& variants = merged.auto_compact_token_limit_variants;
                if (std::ranges::find(variants, entry.variant, &CompactionLimitVariant::variant)
                    != variants.end()) {
                    continue;
                }
                int32_t limit = 0;
                for (const std::size_t member : family->members) {
                    if (const auto own = skus[member].auto_compact_token_limit_for(entry.variant)) {
                        limit = shared_limit(limit, *own);
                    }
                }
                variants.push_back({.variant = entry.variant, .token_limit = limit});
            }
        }
        merged.reasoning = antigravity::thinking_family_profile(levels);
        models.push_back(std::move(merged));
    }
    return models;
}

/// The ids of the hub's agent picker (`agentModelSorts[].groups[].modelIds`),
/// in its order and without repeats. Empty when the catalog has none.
[[nodiscard]] std::vector<std::string_view> agent_model_order(simdjson::dom::element document) {
    std::vector<std::string_view> order;
    simdjson::dom::array sorts;
    if (document["agentModelSorts"].get(sorts) != simdjson::SUCCESS) return order;
    for (const auto sort : sorts) {
        simdjson::dom::array groups;
        if (sort["groups"].get(groups) != simdjson::SUCCESS) continue;
        for (const auto group : groups) {
            simdjson::dom::array ids;
            if (group["modelIds"].get(ids) != simdjson::SUCCESS) continue;
            for (const auto id : ids) {
                std::string_view value;
                if (id.get(value) == simdjson::SUCCESS && !value.empty()
                    && std::ranges::find(order, value) == order.end()) {
                    order.push_back(value);
                }
            }
        }
    }
    return order;
}

/// Puts the hub's default agent model (`defaultAgentModelId`) first, where the
/// provider's implicit default is taken from. When the default is one level of
/// a folded family, that level becomes the family's default effort.
void apply_default_agent_model(std::vector<ModelInfo>& models, std::string_view id) {
    if (id.empty()) return;
    const auto model = std::ranges::find_if(models, [&](const ModelInfo& info) {
        return info.canonical_id == id || std::ranges::find(info.aliases, id) != info.aliases.end();
    });
    if (model == models.end()) return;
    if (model->canonical_id != id) {
        const auto variant = antigravity::split_thinking_variant(id);
        const auto& offered = model->reasoning.supported_efforts;
        if (variant && std::ranges::find(offered, variant->level) != offered.end()) {
            model->reasoning.catalog_default_effort = std::string(variant->level);
        }
    }
    std::rotate(models.begin(), model, std::next(model));
}

/// Moves each retired id of `deprecatedModelIds` (`{old: {newModelId}}`) onto
/// its successor, as the hub moves a selection: the old id becomes an alias of
/// the successor's model and is recorded on its SKU, so a configured retired id
/// is sent as its successor with the successor's enum and limits.
void apply_deprecated_model_ids(std::vector<ModelInfo>& models,
                                simdjson::dom::object deprecated) {
    for (const auto field : deprecated) {
        const std::string_view retired = field.key;
        std::string_view successor;
        if (retired.empty() || field.value["newModelId"].get(successor) != simdjson::SUCCESS
            || successor.empty() || successor == retired) {
            continue;
        }
        // A retired id the catalog still serves keeps its own entry.
        const bool served = std::ranges::any_of(models, [&](const ModelInfo& info) {
            return info.canonical_id == retired
                || std::ranges::find(info.aliases, retired) != info.aliases.end()
                || find_catalog_sku(info.catalog_skus, retired) != nullptr;
        });
        if (served) continue;
        for (auto& info : models) {
            const auto sku = std::ranges::find(info.catalog_skus, successor, &CatalogSku::id);
            if (sku == info.catalog_skus.end()) continue;
            info.aliases.emplace_back(retired);
            sku->replaces.emplace_back(retired);
            break;
        }
    }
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

    // The hub runs its web searches on the first of these (search_web).
    if (simdjson::dom::array ids; document["webSearchModelIds"].get(ids) == simdjson::SUCCESS) {
        for (const auto id : ids) {
            if (std::string_view value; id.get(value) == simdjson::SUCCESS && !value.empty()) {
                antigravity::note_web_search_model(value);
                break;
            }
        }
    }

    // The hub's picker lists exactly the ids of `agentModelSorts`; a catalog
    // without one falls back to the deny list.
    const std::vector<std::string_view> picker_order = agent_model_order(document);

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
        const bool listed = picker_order.empty()
            ? !is_denied_model_id(id)
            : std::ranges::find(picker_order, id) != picker_order.end();
        if (!listed || std::ranges::find(media_models, id) != media_models.end()) continue;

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
        // The types the hub lets a user attach: audio and PDFs have no flag
        // of their own (Gemini models take both, Claude only PDFs).
        if (simdjson::dom::object mime_types;
            model_object["supportedMimeTypes"].get(mime_types) == simdjson::SUCCESS) {
            for (auto mime : mime_types) {
                if (bool accepted = false;
                    mime.value.get(accepted) != simdjson::SUCCESS || !accepted) {
                    continue;
                }
                if (mime.key.starts_with("audio/")) {
                    capabilities |= static_cast<uint32_t>(ModelCapability::AudioInput);
                } else if (mime.key == "application/pdf") {
                    capabilities |= static_cast<uint32_t>(ModelCapability::PdfInput);
                }
            }
        }
        info.capabilities = capabilities;
        read_checkpoint_limits(model_object, info);
        info.execution_model = id_of_enum(models, execution_model_enum(model_object));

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

    if (!picker_order.empty()) {
        const auto rank = [&](const ModelInfo& info) {
            return std::ranges::find(picker_order, info.canonical_id) - picker_order.begin();
        };
        std::ranges::stable_sort(result.models, {}, rank);
    }

    // The hub groups thinking levels as `groupedModels` says; only a catalog
    // without that map has its families read off the SKU ids.
    simdjson::dom::object grouped;
    const ThinkingFamilies families = document["groupedModels"].get(grouped) == simdjson::SUCCESS
        ? grouped_thinking_families(grouped, result.models)
        : inferred_thinking_families(result.models);
    result.models = fold_thinking_variants(std::move(result.models), families);

    if (simdjson::dom::object deprecated;
        document["deprecatedModelIds"].get(deprecated) == simdjson::SUCCESS) {
        apply_deprecated_model_ids(result.models, deprecated);
    }

    std::string_view default_model;
    if (document["defaultAgentModelId"].get(default_model) == simdjson::SUCCESS) {
        apply_default_agent_model(result.models, default_model);
    }
    return result;
}

} // namespace core::llm
