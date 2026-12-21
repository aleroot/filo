#include "EndpointModelCards.hpp"

#include "Models.hpp"
#include "protocols/ApiProtocol.hpp"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <utility>

namespace core::llm {

namespace {

/// Projects the endpoint's own live card onto the request. Each field is
/// projected on its own evidence: a catalog that publishes one and omits
/// another must not lose either.
void apply_live_catalog_metadata(ChatRequest& request, const std::optional<ModelInfo>& live) {
    if (!live.has_value()) return;
    if (live->context_window > 0) {
        request.catalog_context_window = live->context_window;
    }
    if (!live->catalog_skus.empty()) {
        request.catalog_skus = live->catalog_skus;
    }
    if (!live->wire_protocol.empty()) {
        request.catalog_wire_protocol = live->wire_protocol;
    }
    if (!live->default_verbosity.empty()) {
        request.catalog_verbosity = live->default_verbosity;
    }
    if (live->service_tiers.has_value()) {
        request.catalog_service_tiers = live->service_tiers;
        request.catalog_default_service_tier = live->default_service_tier;
    }
    request.catalog_supports_reasoning_effort_updates =
        live->supports_reasoning_effort_updates;
    if (live->tool_mode != CatalogToolMode::Unspecified) {
        request.catalog_tool_mode = live->tool_mode;
    }
    if (!live->content_filter_guidance.empty()) {
        request.catalog_content_filter_guidance = live->content_filter_guidance;
    }
}

} // namespace

EndpointModelCards::EndpointModelCards(const HttpEndpoint& endpoint,
                                       const protocols::ApiProtocolBase* protocol)
    : endpoint_(endpoint)
    , protocol_(protocol) {}

std::string EndpointModelCards::normalized(std::string_view model) const {
    return protocol_ ? protocol_->model_id(model) : std::string(model);
}

std::string EndpointModelCards::card_model(std::string_view model) const {
    return normalized(model.empty() ? std::string_view(endpoint_.default_model) : model);
}

std::string EndpointModelCards::default_model() const {
    if (!endpoint_.default_model.empty() || !endpoint_.catalog_selector) {
        return endpoint_.default_model;
    }

    auto snapshot = ModelCatalogAvailability::instance().snapshot(endpoint_.catalog_key());
    if (snapshot.models.empty() && snapshot.refresh_due()) {
        discover({.timeout_ms = 2500});
    }
    if (snapshot.models.empty()) {
        snapshot = ModelCatalogAvailability::instance().wait_for_snapshot(
            endpoint_.catalog_key(), std::chrono::milliseconds{3000});
    }

    const std::vector<ModelInfo> registry_models = ModelRegistry::instance().get_by_provider(
        model_registry_provider_key(endpoint_.provider_name, endpoint_.api_type));
    const ResolvedModelCatalog catalog = resolve_model_catalog(snapshot.models, registry_models);
    const ModelCatalogSelection selection = endpoint_.catalog_selector->select(catalog.models);
    if (!selection.ok()) {
        throw std::runtime_error(
            selection.error.empty()
                ? "Neither the provider catalog nor the internal registry "
                  "provided a usable default model."
                : selection.error);
    }
    return selection.model;
}

void EndpointModelCards::discover(const ModelCatalogDiscoveryOptions& options) const {
    if (!protocol_ || endpoint_.provider_name.empty()) return;
    ModelCatalogDiscoveryOptions refresh = options;
    refresh.account_provider = endpoint_.provider_name;
    discover_and_register_models_in_background(
        std::string(endpoint_.catalog_key()), endpoint_.api_type, endpoint_.base_url,
        endpoint_.credentials, protocol_->clone(), std::move(refresh));
}

void EndpointModelCards::ensure(std::string_view model) const {
    if (model.empty()
        || endpoint_.provider_name.empty()
        || endpoint_.api_type == config::ApiType::Unknown
        || !protocol_) {
        return;
    }

    auto snapshot = ModelCatalogAvailability::instance().snapshot(endpoint_.catalog_key());
    const bool provider_knows_model =
        static_cast<bool>(resolve_model_metadata(model, snapshot.models, nullptr));
    const bool registry_knows_model = ModelRegistry::instance().has_model(model);
    // An id the catalog does not list forces one refresh, in case it was
    // published since; asking again on every request would fetch the catalog
    // twice a turn for a model it will never serve.
    const bool unknown = !provider_knows_model && !registry_knows_model;
    const bool unlisted = unknown && snapshot.state == ModelCatalogDiscoveryState::Succeeded;
    bool targeted_refresh = false;
    if (unlisted) {
        // Starting the refresh under the lock marks it in flight before a
        // concurrent caller for the same id reads the snapshot again below,
        // so that caller waits for it rather than using the stale catalog.
        const std::lock_guard lock(unlisted_mutex_);
        if (unlisted_.emplace(model).second) {
            targeted_refresh = true;
            discover({.timeout_ms = 2500, .force_refresh = true});
        }
        snapshot = ModelCatalogAvailability::instance().snapshot(endpoint_.catalog_key());
    }

    // A retained provider catalog remains the primary tier while a refresh is
    // due or has failed transiently. Only block when no API data has ever been
    // obtained; this keeps requests reliable without adding recurring latency.
    if (!targeted_refresh
        && snapshot.state != ModelCatalogDiscoveryState::PermanentSkip
        && snapshot.refresh_due()) {
        discover({
            .timeout_ms = 2500,
            .force_refresh = snapshot.state == ModelCatalogDiscoveryState::Succeeded,
        });
        snapshot = ModelCatalogAvailability::instance().snapshot(endpoint_.catalog_key());
    }
    if (snapshot.state != ModelCatalogDiscoveryState::PermanentSkip
        && (targeted_refresh
            // A refresh in flight, another request's for this id included,
            // may still bring the card.
            || (unknown && snapshot.refresh_in_progress)
            || (snapshot.models.empty()
                && (snapshot.refresh_in_progress || !snapshot.checked)))) {
        (void)ModelCatalogAvailability::instance().wait_for_snapshot(
            endpoint_.catalog_key(), std::chrono::milliseconds{3000});
    }
}

ResolvedModelMetadata EndpointModelCards::metadata(
    std::string_view model, std::shared_ptr<const ModelInfo> registry_model) const {
    const auto snapshot = ModelCatalogAvailability::instance().snapshot(endpoint_.catalog_key());
    return resolve_served_model_metadata(model, snapshot.models, std::move(registry_model));
}

std::optional<ModelInfo> EndpointModelCards::with_configured_window(
    std::optional<ModelInfo> info) const {
    if (!info || !endpoint_.context_window_limit) return info;
    // codex-rs with_config_overrides: a configured window replaces the one
    // the model card publishes, and the card's own ceiling caps it.
    const int32_t configured = *endpoint_.context_window_limit;
    const int32_t ceiling = info->max_context_window.value_or(configured);
    info->context_window = std::min(configured, ceiling);
    return info;
}

std::optional<ModelInfo> EndpointModelCards::resolved(std::string_view model) const {
    return with_configured_window(
        metadata(model, ModelRegistry::instance().lookup_served_at(model, endpoint_.base_url))
            .model);
}

std::optional<ModelInfo> EndpointModelCards::served(std::string_view model) const {
    return with_configured_window(metadata(model, nullptr).model);
}

std::optional<ModelInfo> EndpointModelCards::catalog_card(std::string_view model) const {
    return metadata(normalized(model), nullptr).model;
}

std::optional<ModelReasoningProfile> EndpointModelCards::reasoning_profile(
    std::string_view model) const {
    if (protocol_ && protocol_->uses_provider_reasoning_catalog()) {
        if (const auto resolved = metadata(model, nullptr)) return resolved.model->reasoning;
        return std::nullopt;
    }
    if (const auto info = resolved(model)) return info->reasoning;
    return std::nullopt;
}

std::optional<bool> EndpointModelCards::declares_tools(std::string_view model) const noexcept {
    try {
        const auto info = served(model);
        if (!info) return std::nullopt;
        return info->declares_tools_in_messages;
    } catch (...) {
        return std::nullopt;
    }
}

int EndpointModelCards::context_window(std::string_view model) const noexcept {
    const std::string card = card_model(model);
    if (const auto info = resolved(card); info && info->resolved_context_window() > 0) {
        return info->resolved_context_window();
    }
    // A configured window replaces registry knowledge for models without a
    // card too, as with_configured_window does for those with one.
    if (endpoint_.context_window_limit) return *endpoint_.context_window_limit;
    return get_max_context_size(card, endpoint_.base_url);
}

int EndpointModelCards::usable_context_percent(std::string_view model) const noexcept {
    try {
        if (const auto info = served(normalized(model));
            info && info->effective_context_window_percent) {
            return *info->effective_context_window_percent;
        }
    } catch (...) {
        // Catalog lookup is advisory; the wire's default stands.
    }
    return protocol_ ? protocol_->usable_context_percent() : 100;
}

std::optional<int> EndpointModelCards::auto_compaction_limit(std::string_view model) const noexcept {
    try {
        const auto info = served(normalized(model));
        std::optional<int> catalog;
        if (info) {
            catalog = info->auto_compact_token_limit_for(
                protocol_ ? protocol_->compaction_limit_variant() : std::string{});
        }
        // codex-rs ModelInfo::auto_compact_token_limit: a wire that compacts
        // server-side keeps the conversation to 90% of the window, under any
        // smaller catalog limit.
        if (protocol_ && protocol_->supports_native_compaction()) {
            if (const int window = context_window(model); window > 0) {
                const int share = static_cast<int>(static_cast<std::int64_t>(window) * 9 / 10);
                return catalog ? std::min(*catalog, share) : share;
            }
        }
        return catalog;
    } catch (...) {
        // Catalog lookup is advisory; preserve the configured fallback.
    }
    return std::nullopt;
}

std::string EndpointModelCards::default_effort(std::string_view model) const noexcept {
    try {
        const std::string card = card_model(model);
        const auto profile = reasoning_profile(card);
        if (profile && profile->catalog_default_effort) return *profile->catalog_default_effort;
        // An endpoint whose own catalog is silent about the model still serves
        // the card the registry describes.
        if (const auto info = ModelRegistry::instance().lookup(card);
            info && info->reasoning.catalog_default_effort) {
            return *info->reasoning.catalog_default_effort;
        }
    } catch (...) {
        // A catalog lookup must not turn a presentation query into a failure.
    }
    return {};
}

void EndpointModelCards::project(ChatRequest& request, std::string_view model) const {
    // The endpoint's own catalog is the only authority for what it serves,
    // so both the request path and the control-item path ask for it here.
    ensure(model);
    apply_live_catalog_metadata(request, served(model));
    if (request.catalog_reasoning.has_value()) return;
    // Same reasoning as max_tokens: a model this endpoint serves but the
    // global registry has never seen still has to reach the serializer.
    const auto profile = reasoning_profile(model);
    if (!profile.has_value()) return;
    if (profile->complete
        || profile->catalog_default_effort.has_value()
        || profile->summary_supported.has_value()
        || profile->default_summary.has_value()
        || profile->ultra.has_value()
        || profile->persistent.has_value()) {
        request.catalog_reasoning = profile;
    }
}

} // namespace core::llm
