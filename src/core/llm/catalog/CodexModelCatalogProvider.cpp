#include "../ModelCatalogProvider.hpp"

#include "CompatibleModelMetadata.hpp"
#include "CodexModelCatalog.hpp"
#include "ModelCatalogJson.hpp"
#include "ModelCatalogTraits.hpp"
#include "../../auth/CodexClientIdentity.hpp"
#include "../../llm/CatalogToolMode.hpp"
#include "../../utils/StringUtils.hpp"

#include <simdjson.h>

#include <algorithm>
#include <optional>
#include <utility>

namespace core::llm {
namespace {

[[nodiscard]] bool is_reasoning_model(std::string_view model_id) {
    const std::string lower =
        core::utils::str::to_lower_ascii_copy(model_id);
    return lower.starts_with("o1")
        || lower.starts_with("o3")
        || lower.starts_with("o4")
        || lower.starts_with("gpt-5")
        || lower.starts_with("gpt-6")
        || catalog::contains_ascii(model_id, "reasoning")
        || catalog::contains_ascii(model_id, "thinking");
}

[[nodiscard]] ModelCapabilities codex_capabilities(
    std::string_view model_id,
    const catalog::JsonObjectView& model) {
    if (catalog::is_embedding_model(model_id)) {
        return static_cast<uint32_t>(ModelCapability::Embeddings);
    }

    ModelCapabilities capabilities =
        catalog::kTextCapabilities
        | static_cast<uint32_t>(ModelCapability::FunctionCalling)
        | static_cast<uint32_t>(ModelCapability::JsonMode);
    if (model.boolean("supports_parallel_tool_calls")) {
        capabilities |= static_cast<uint32_t>(
            ModelCapability::ParallelToolCalls);
    }
    if (model.boolean("supports_image_detail_original")
        || model.string_array_contains("input_modalities", "image")
        || catalog::contains_ascii(model_id, "gpt-4")
        || catalog::contains_ascii(model_id, "gpt-5")
        || catalog::contains_ascii(model_id, "gpt-6")
        || catalog::contains_ascii(model_id, "4o")
        || catalog::contains_ascii(model_id, "vision")) {
        capabilities |= static_cast<uint32_t>(ModelCapability::Vision);
    }

    std::string default_reasoning_level;
    if (is_reasoning_model(model_id)
        || model.string("default_reasoning_level", default_reasoning_level)
        || catalog::compatible_reasoning_profile(model).effort.supports_effort()) {
        capabilities |= static_cast<uint32_t>(ModelCapability::Reasoning);
    }
    return capabilities;
}

// Mirrors codex-rs: `ultra` drives the model at `multi_agent_reasoning_effort`
// (ModelInfo::resolve_reasoning_effort) and switches a `multi_agent_version:
// v2` model to the proactive multi-agent mode (effective_multi_agent_mode);
// every other effort selects the explicit-request-only mode.
// A catalog `model_messages.multi_agent.mode` can replace that mode text
// (`hint_text` for every mode, else `proactive` / `explicit`); an empty
// replacement suppresses it. Replacement text is Codex-specific (it names Codex's tools),
// so Filo keeps only the decision and sends its own words.
[[nodiscard]] std::optional<UltraEffortProfile> codex_ultra_profile(
    const catalog::JsonObjectView& model,
    const ModelReasoningProfile& reasoning) {
    if (std::ranges::find(reasoning.supported_efforts, std::string("ultra"))
        == reasoning.supported_efforts.end()) {
        return std::nullopt;
    }
    UltraEffortProfile ultra;
    std::string effort;
    if (model.string("multi_agent_reasoning_effort", effort) && !effort.empty()) {
        ultra.effort = core::utils::str::to_lower_ascii_copy(effort);
    }
    std::string version;
    const bool multi_agent_v2 = model.string("multi_agent_version", version)
        && core::utils::str::to_lower_ascii_copy(version) == "v2";
    ultra.proactive_delegation = multi_agent_v2;
    ultra.explicit_delegation = multi_agent_v2;
    simdjson::dom::object mode;
    if (multi_agent_v2
        && model.raw().at_pointer("/model_messages/multi_agent/mode").get(mode)
               == simdjson::SUCCESS) {
        const catalog::JsonObjectView mode_view(mode);
        const auto replacement = [&](std::string_view field) -> std::optional<std::string> {
            std::string text;
            if (mode_view.string("hint_text", text)) return text;
            if (mode_view.string(field, text)) return text;
            return std::nullopt;
        };
        if (const auto text = replacement("proactive"); text && text->empty()) {
            ultra.proactive_delegation = false;
        }
        if (const auto text = replacement("explicit"); text && text->empty()) {
            ultra.explicit_delegation = false;
        }
    }
    return ultra;
}

// codex-rs ModelMessages::persistent_instructions / ::persistent_turn_budget
// for a model that offers `persistent`. Missing instructions keep the
// protocol's bundled text; an empty string turns them off. A budget missing
// any of its required fields is no budget (codex-rs fails to deserialize it).
[[nodiscard]] std::optional<PersistentEffortProfile> codex_persistent_profile(
    const catalog::JsonObjectView& model,
    const ModelReasoningProfile& reasoning) {
    if (!reasoning.effort.supports(ReasoningCapability::PersistentEffort)) {
        return std::nullopt;
    }
    PersistentEffortProfile persistent;
    std::string_view instructions;
    if (model.raw().at_pointer("/model_messages/persistent_instructions").get(instructions)
        == simdjson::SUCCESS) {
        persistent.instructions = std::string(instructions);
    }
    simdjson::dom::object budget;
    if (model.raw().at_pointer("/model_messages/persistent_turn_budget").get(budget)
        == simdjson::SUCCESS) {
        std::string_view text;
        std::string_view deadline;
        std::int64_t seconds = 0;
        if (budget["instructions"].get(text) == simdjson::SUCCESS
            && budget["deadline_template"].get(deadline) == simdjson::SUCCESS
            && budget["budget_seconds"].get(seconds) == simdjson::SUCCESS && seconds > 0) {
            std::int64_t refresh = 0;
            if (budget["refresh_interval_seconds"].get(refresh) != simdjson::SUCCESS || refresh < 0) {
                refresh = 0;
            }
            persistent.turn_budget = PersistentEffortProfile::TurnBudget{
                .instructions = std::string(text),
                .deadline_template = std::string(deadline),
                .budget_seconds = seconds,
                .refresh_interval_seconds = refresh,
            };
        }
    }
    return persistent;
}

[[nodiscard]] ModelInfo decode_codex_model(
    const catalog::JsonObjectView& model,
    std::string_view provider_name,
    bool codex_controls) {
    ModelInfo info;
    if (!model.string("slug", info.canonical_id)) {
        (void)model.string("id", info.canonical_id);
    }
    if (info.canonical_id.empty()) return info;

    // The Codex picker only lists `visibility: list`. Hidden and unavailable
    // rows stay out of Filo's model list; a missing field stays visible so
    // older catalogs are not emptied.
    std::string visibility;
    if (model.string("visibility", visibility)) {
        const std::string normalized =
            core::utils::str::to_lower_ascii_copy(visibility);
        if (normalized == "hide" || normalized == "none") {
            info.canonical_id.clear();
            return info;
        }
    }

    info.provider = catalog::copy_string(provider_name);
    if (!model.string("display_name", info.display_name)) {
        info.display_name = info.canonical_id;
    }
    info.capabilities =
        catalog::compatible_advertised_capabilities(info.canonical_id, model)
        | codex_capabilities(info.canonical_id, model);
    info.context_window = model.first_integer(
        {"context_window", "context_length"});
    // codex-rs ModelInfo::max_context_window: the ceiling a configuration may
    // ask this model for. A row that publishes only the ceiling still serves
    // that window.
    if (const auto ceiling = model.integer("max_context_window");
        ceiling > 0) {
        info.max_context_window = ceiling;
        if (info.context_window == 0) {
            info.context_window = ceiling;
        }
    }
    info.max_output_tokens = model.first_integer(
        {"max_output_tokens", "max_tokens"});
    info.max_reasoning_tokens = model.first_integer(
        {"max_reasoning_tokens", "reasoning_max_tokens"});
    info.reasoning = catalog::compatible_reasoning_profile(model);
    if (codex_controls) {
        if (model.boolean("use_responses_lite")) {
            info.wire_protocol = "responses_lite";
            // codex-rs incremental_tools: a Lite conversation keeps the tools
            // it first declared and receives later changes as items.
            info.declares_tools_in_messages = true;
        }
        if (const auto priority = model.integer("priority", -1); priority >= 0) {
            info.catalog_priority = priority;
        }
        info.reasoning.summary_supported = model.optional_boolean("supports_reasoning_summary_parameter");
        std::string summary;
        if (model.string("default_reasoning_summary", summary)) {
            info.reasoning.default_summary = std::move(summary);
        }
        if (const auto limit = model.integer("auto_compact_token_limit"); limit > 0) {
            info.auto_compact_token_limit = limit;
        }
        if (const auto percent = model.integer("effective_context_window_percent");
            percent > 0 && percent <= 100) {
            info.effective_context_window_percent = percent;
        }
        info.reasoning.ultra = codex_ultra_profile(model, info.reasoning);
        info.reasoning.persistent = codex_persistent_profile(model, info.reasoning);
        // codex-rs ModelInfo::service_tiers / default_service_tier: the
        // optional tiers (`priority` = Fast) this model accepts.
        simdjson::dom::array tiers;
        if (model.raw()["service_tiers"].get(tiers) == simdjson::SUCCESS) {
            std::vector<std::string> ids;
            for (simdjson::dom::element tier : tiers) {
                std::string_view id;
                if (tier["id"].get(id) == simdjson::SUCCESS && !id.empty()) {
                    ids.emplace_back(id);
                }
            }
            info.service_tiers = std::move(ids);
        }
        (void)model.string("default_service_tier", info.default_service_tier);
        // codex-rs ModelInfo::supports_reasoning_effort_updates: the model
        // accepts durable `configuration_update` items, so an effort change
        // can be recorded in the conversation instead of only on the request.
        info.supports_reasoning_effort_updates =
            model.optional_boolean("supports_reasoning_effort_updates")
                .value_or(false);
        std::string tool_mode;
        if (model.string("tool_mode", tool_mode)) {
            info.tool_mode = catalog_tool_mode_from_string(tool_mode);
        }
        const auto copy_pointer = [&](std::string_view pointer, std::string& out) {
            std::string_view text;
            if (model.raw().at_pointer(pointer).get(text) == simdjson::SUCCESS && !text.empty()) {
                out.assign(text);
            }
        };
        copy_pointer("/model_messages/instructions_template", info.instructions_template);
        copy_pointer("/model_messages/collaboration_modes/default", info.collaboration_default);
        copy_pointer("/model_messages/collaboration_modes/plan", info.collaboration_plan);
        // codex-rs ResolvedModelMessages::content_filter_guidance: blank or
        // over 512 bytes keeps the bundled guidance.
        constexpr std::size_t kMaxContentFilterGuidanceBytes = 512;
        copy_pointer("/model_messages/content_filter_guidance", info.content_filter_guidance);
        if (core::utils::str::trim_ascii_view(info.content_filter_guidance).empty()
            || info.content_filter_guidance.size() > kMaxContentFilterGuidanceBytes) {
            info.content_filter_guidance.clear();
        }
        simdjson::dom::array experimental;
        if (model.raw()["experimental_supported_tools"].get(experimental) == simdjson::SUCCESS) {
            for (simdjson::dom::element tool : experimental) {
                std::string_view name;
                if (tool.get(name) == simdjson::SUCCESS && !name.empty()) {
                    info.experimental_supported_tools.emplace_back(name);
                }
            }
        }
    }
    if (model.boolean("support_verbosity")) {
        (void)model.string("default_verbosity", info.default_verbosity);
    }
    // A model fact (codex-rs ModelInfo::web_search_tool_type), so every
    // Codex-style catalog carries it, not only the ChatGPT backend's.
    if (std::string web_search; model.string("web_search_tool_type", web_search)) {
        info.web_search_tool_type = web_search_tool_type_from_string(web_search);
    }
    info.tier = catalog::infer_tier(
        info.canonical_id,
        info.supports(ModelCapability::Reasoning));
    info.constraints = catalog::standard_constraints();
    return info;
}

} // namespace

CodexModelCatalogProvider::CodexModelCatalogProvider(std::string provider_name)
    : provider_name_(std::move(provider_name)) {
    if (provider_name_.empty()) provider_name_ = "openai-codex";
}

std::string_view CodexModelCatalogProvider::provider_name() const noexcept {
    return provider_name_;
}

std::string CodexModelCatalogProvider::model_list_path(
    std::string_view page_token) const {
    (void)page_token;
    return "/models?client_version="
        + std::string(core::auth::codex_cli::client_version());
}

namespace {
ModelCatalogResult parse_models(
    std::string_view body,
    std::string_view provider_name,
    bool codex_controls) {
    simdjson::dom::parser parser;
    simdjson::dom::element document;
    ModelCatalogResult result =
        catalog::parse_catalog_json(body, document, parser);
    if (!result.ok()) return result;

    simdjson::dom::array models;
    if (document["models"].get(models) != simdjson::SUCCESS) {
        result.error = "Codex model catalog response is missing models[]";
        return result;
    }

    for (simdjson::dom::element element : models) {
        simdjson::dom::object object;
        if (element.get(object) != simdjson::SUCCESS) continue;
        ModelInfo info = decode_codex_model(
            catalog::JsonObjectView(object), provider_name, codex_controls);
        if (!info.canonical_id.empty()) {
            result.models.push_back(std::move(info));
        }
    }
    return result;
}
} // namespace

ModelCatalogResult catalog::parse_codex_style_model_catalog(
    std::string_view body, std::string_view provider_name) {
    return parse_models(body, provider_name, false);
}

ModelCatalogResult CodexModelCatalogProvider::parse_models_response(
    std::string_view body) const {
    return parse_models(body, provider_name_, true);
}

} // namespace core::llm
