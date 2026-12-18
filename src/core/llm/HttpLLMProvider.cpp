#include "HttpLLMProvider.hpp"
#include "ModelMetadata.hpp"
#include "ModelRegistry.hpp"
#include "ReasoningEffortResolution.hpp"
#include "ToolDeclarations.hpp"
#include "protocols/ApiProtocol.hpp"
#include "transport/CurlWebSocketTransport.hpp"
#include "transport/HttpHeaderUtils.hpp"
#include "transport/ProviderEgress.hpp"
#include "../auth/OAuthErrors.hpp"
#include "../logging/Logger.hpp"
#include "../net/NetworkTraffic.hpp"
#include "../policy/PolicySnapshot.hpp"
#include "../utils/UriUtils.hpp"
#include <cpr/cpr.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <format>

namespace core::llm {

namespace {
    // CPR does not populate Response::text when a streaming write callback is
    // installed. Preserve a bounded prefix so non-2xx JSON error bodies remain
    // available to protocol-specific error formatters without buffering a
    // successful streaming response in full.
    constexpr std::size_t kMaxResponseBodyCaptureBytes = 64 * 1024;

    // A turn the provider left open can only be continued by a caller that
    // asked for it (an agent's step loop). Any other caller keeps what it
    // always got: a finished answer stays finished, and a partial one ends in
    // the error the protocol names for it.
    void settle_open_turn(protocols::ParseResult& result, bool continue_open_turns) {
        if (continue_open_turns || result.open_turn == OpenTurn::None) return;
        result.open_turn = OpenTurn::None;
        result.open_turn_guidance.clear();
        result.open_turn_guidance_item.reset();
        if (!result.open_turn_error.empty()) {
            result.chunks.push_back(StreamChunk::make_error(std::move(result.open_turn_error)));
        }
    }

    struct PreparedHttpStreamRequest {
        std::unique_ptr<protocols::ApiProtocolBase> protocol;
        std::string                                  payload;
        std::string                                  delimiter;
        std::string                                  model;
        std::string                                  url;
        cpr::Header                                  headers;
        ChatRequest                                  request;
        core::auth::AuthInfo                         auth;
    };

    struct PreparedWebSocketStreamRequest {
        std::string websocket_url;
        protocols::WebSocketRequestFrame websocket_frame;
        cpr::Header websocket_headers;
        std::string websocket_connection_key;
    };

    [[nodiscard]] std::string normalize_metadata_model(
        std::string_view model,
        const protocols::ApiProtocolBase* protocol) {
        return protocol ? protocol->model_id(model) : std::string(model);
    }

    [[nodiscard]] TokenUsage token_usage_from(const protocols::ParseResult& result) noexcept {
        return TokenUsage{
            .prompt_tokens = result.prompt_tokens,
            .completion_tokens = result.completion_tokens,
            .total_tokens = result.prompt_tokens + result.completion_tokens,
            .cached_prompt_tokens = result.cached_prompt_tokens,
            .cache_creation_prompt_tokens = result.cache_creation_prompt_tokens,
            .reasoning_tokens = result.reasoning_tokens,
        };
    }

    [[nodiscard]] PreparedHttpStreamRequest prepare_stream_request(
        ChatRequest req,
        std::string_view default_model,
        std::string_view base_url,
        const std::shared_ptr<core::auth::ICredentialSource>& cred_source,
        const protocols::ApiProtocolBase& protocol_template,
        const std::atomic_bool& cancelled,
        const protocols::ProtocolRequester& requester) {
        PreparedHttpStreamRequest prepared;
        prepared.protocol = protocol_template.clone();

        core::auth::AuthInfo auth;
        if (cred_source) {
            auth = cred_source->get_auth();
        }

        if (req.model.empty()) {
            req.model = std::string(default_model);
        }
        req.auth_properties = auth.properties;
        fit_tool_result_media(req, prepared.protocol->tool_result_media());
        conform_tool_ids(req.messages, prepared.protocol->tool_id_format());
        prepared.protocol->prepare_request(req);
        prepared.protocol->prepare_media_uploads(req, base_url, auth, requester);
        prepared.protocol->prepare_context(req, base_url, auth,
            [&] { return cancelled.load(std::memory_order_acquire); }, requester);
        prepared.model = req.model;
        // The WebSocket path serializes its own frame. Avoid holding a second
        // complete encoded history for an HTTP fallback that may never run.
        if (!prepared.protocol->supports_websocket_transport()) {
            prepared.payload = prepared.protocol->serialize(req);
        }
        prepared.delimiter = std::string(prepared.protocol->event_delimiter());
        prepared.url = core::utils::uri::append_query_params(
            prepared.protocol->build_url(base_url, req.model), auth.query_params);

        prepared.headers = prepared.protocol->build_headers(auth);
        prepared.headers["Accept"] = "text/event-stream";
        prepared.protocol->prepare_headers(prepared.headers, req, base_url);
        prepared.request = std::move(req);
        prepared.auth = std::move(auth);
        return prepared;
    }

    [[nodiscard]] std::optional<PreparedWebSocketStreamRequest> prepare_websocket_stream_request(
        protocols::ApiProtocolBase& protocol,
        const ChatRequest& request,
        std::string_view base_url,
        const core::auth::AuthInfo& auth,
        transport::CurlWebSocketTransport& client) {
        PreparedWebSocketStreamRequest prepared;
        prepared.websocket_url = protocol.build_websocket_url(base_url, request.model);
        if (prepared.websocket_url.empty()
            || !transport::CurlWebSocketTransport::runtime_supports_url(
                prepared.websocket_url)) {
            return std::nullopt;
        }

        prepared.websocket_headers = protocol.build_headers(auth);
        protocol.prepare_websocket_headers(prepared.websocket_headers, request, base_url);
        prepared.websocket_connection_key = protocol.websocket_connection_key(
            prepared.websocket_url, prepared.websocket_headers, request);
        if (!client.matches_connection(prepared.websocket_connection_key)) {
            protocol.abandon_websocket_request(request);
        }
        prepared.websocket_frame = protocol.initial_websocket_request_frame(request);
        if (prepared.websocket_frame.payload.empty()) {
            protocol.abandon_websocket_request(request);
            return std::nullopt;
        }

        return prepared;
    }

    [[nodiscard]] std::optional<std::uintmax_t> local_file_size(
        const std::string& path) noexcept {
        std::error_code ec;
        const auto size = std::filesystem::file_size(path, ec);
        if (ec) {
            return std::nullopt;
        }
        return size;
    }

    [[nodiscard]] bool looks_like_loopback_base_url(std::string_view base_url) {
        return core::utils::uri::is_loopback_http_url(base_url);
    }

    [[nodiscard]] StreamChunk make_reauthentication_chunk(
        const core::auth::ReauthenticationRequired& error,
        bool retry_safe) {
        const std::string provider_id(error.provider_id());
        // The reason reaches places with no recovery panel: prompter output
        // and a subagent's result.
        const std::string_view reason = error.what();
        return StreamChunk::make_authentication_error(
            reason.empty() ? std::string("\n[Authentication required.]\n")
                           : std::format("\n[Authentication required: {}]\n", reason),
            AuthenticationRecoveryRequest{
                .provider_id = provider_id,
                .reason = error.what(),
                .retry_safe = retry_safe,
            });
    }

    /// A continuation item belongs to the model and the endpoint that
    /// produced it: another model or another service must never replay it.
    void stamp_continuation_origin(ContinuationItem& item,
                                   std::string_view model,
                                   std::string_view service) {
        item.origin_model = std::string(model);
        item.origin_service = std::string(service);
    }

/// Project the endpoint's own live catalog card onto the request.
///
/// Model discovery is intentionally provider-scoped: a model ID exposed by one
/// configured endpoint must not overwrite the global registry card for another
/// endpoint, so whatever a serializer has to honor travels on the request
/// instead. Each field is projected on its own evidence — a catalog that
/// publishes one and omits the other must not lose either.
void apply_live_catalog_metadata(ChatRequest& request,
                                 const std::optional<ModelInfo>& live) {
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

/// The endpoint named the routing token of the turn: the next request of the
/// same turn carries it back. The protocol that understands the token decides
/// where it lives; the provider only carries it.
void carry_turn_state(protocols::ApiProtocolBase& protocol,
                      const ChatRequest& request,
                      const protocols::ParseResult& parsed) {
    if (parsed.turn_state.empty()) return;
    protocol.observe_turn_state(request, parsed.turn_state);
}

}

HttpLLMProvider::HttpLLMProvider(std::string                                    base_url,
                                 std::shared_ptr<core::auth::ICredentialSource> cred_source,
                                 std::string                                    default_model,
                                 std::unique_ptr<protocols::ApiProtocolBase>    protocol,
                                 core::config::ApiType                          api_type,
                                 std::string                                    provider_name,
                                 std::shared_ptr<IProviderClientIdentitySource>  client_identity_source,
                                 std::shared_ptr<const IModelCatalogSelector>    model_catalog_selector,
                                 std::string                                    service_id,
                                 HttpStreamTransportOptions                     transport_options,
                                 std::optional<int32_t>                         context_window_limit,
                                 std::string                                    configured_effort)
    : base_url_(std::move(base_url))
    , cred_source_(std::move(cred_source))
    , default_model_(std::move(default_model))
    , protocol_(std::move(protocol))
    , api_type_(api_type)
    , provider_name_(std::move(provider_name))
    , service_id_(std::move(service_id))
    , client_identity_source_(std::move(client_identity_source))
    , model_catalog_selector_(std::move(model_catalog_selector))
    , transport_options_(transport_options)
    , context_window_limit_(context_window_limit)
    // Same parser as a session /effort selection, so a configured level behaves
    // identically: "auto"/"unset"/"default" mean unset, "off" maps to none,
    // case/whitespace are canonicalized, and an unrecognized value is ignored.
    , configured_effort_(std::make_shared<ConfiguredEffort>())
{
    configured_effort_->level = parse_effort_selection(configured_effort).value_or("");
}

HttpLLMProvider::~HttpLLMProvider() = default;

std::string_view HttpLLMProvider::catalog_id() const noexcept {
    return service_id_.empty() ? std::string_view{provider_name_}
                               : std::string_view{service_id_};
}

std::string HttpLLMProvider::request_model(const ChatRequest& request) const {
    const std::string model = request.model.empty()
        ? resolve_default_model()
        : request.model;
    return normalize_metadata_model(model, protocol_.get());
}

std::string HttpLLMProvider::card_model(std::string_view model) const {
    return normalize_metadata_model(model.empty() ? default_model_ : model, protocol_.get());
}

std::string HttpLLMProvider::continuation_service() const {
    return provider_name_ + "|" + base_url_;
}

void HttpLLMProvider::apply_configured_effort(ChatRequest& request) const {
    // Structured-output calls (the reader/review helpers) run on tight token
    // budgets; the configured effort must not force thinking on them. An
    // explicit session effort still applies.
    if (request.response_format.is_structured()) return;
    if (!request.effort.empty()) return;
    request.effort = configured_effort();
}

std::string HttpLLMProvider::configured_effort() const {
    std::lock_guard lock(configured_effort_->mutex);
    return configured_effort_->level;
}

void HttpLLMProvider::set_configured_effort(std::string_view effort) {
    auto level = parse_effort_selection(effort).value_or("");
    std::lock_guard lock(configured_effort_->mutex);
    configured_effort_->level = std::move(level);
}

void HttpLLMProvider::share_configured_effort(const HttpLLMProvider& origin) {
    configured_effort_ = origin.configured_effort_;
}

std::string HttpLLMProvider::catalog_default_effort(std::string_view model) const noexcept {
    try {
        const std::string card = card_model(model);
        const auto profile = resolved_reasoning_profile(card);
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

void HttpLLMProvider::cancel() {
    // Tell the endpoint to stop the response it is serving before the request
    // is torn down: codex-rs sends a response.interrupt frame and waits for
    // the acknowledgement. The frame goes out first, so the endpoint hears it
    // even though the request is about to end.
    if (protocol_) {
        std::string response_id;
        {
            std::lock_guard lock(state_mutex_);
            response_id = in_flight_response_id_;
            // The endpoint is told once: a second frame for the same response
            // says nothing new, and a turn that notices the stop asks again.
            if (response_id.empty() || response_id == interrupted_response_id_) {
                cancel_requested_.store(true, std::memory_order_release);
                return;
            }
            interrupted_response_id_ = response_id;
        }
        if (const auto frame = protocol_->interrupt_request(response_id);
            frame.has_value()) {
            websocket_.client->send_text(*frame);
        }
    }
    cancel_requested_.store(true, std::memory_order_release);
}

HttpLLMProvider::WebSocketTransportState::WebSocketTransportState()
    : client(std::make_unique<transport::CurlWebSocketTransport>()) {}

HttpLLMProvider::WebSocketTransportState::~WebSocketTransportState() = default;

bool HttpLLMProvider::WebSocketTransportState::available() const noexcept {
    return enabled.load(std::memory_order_relaxed) && client != nullptr;
}

void HttpLLMProvider::WebSocketTransportState::disable() noexcept {
    enabled.store(false, std::memory_order_relaxed);
}

void HttpLLMProvider::WebSocketTransportState::reset() {
    if (client) {
        client->reset();
    }
    enabled.store(true, std::memory_order_relaxed);
}

int HttpLLMProvider::max_context_size() const noexcept {
    return max_context_size_for(default_model_);
}

int HttpLLMProvider::max_context_size_for(std::string_view model) const noexcept {
    const std::string card = card_model(model);
    if (const auto info = resolved_model_info(card);
        info && info->resolved_context_window() > 0) {
        return info->resolved_context_window();
    }
    // A configured window replaces registry knowledge for models without a
    // card too, as effective_model_info does for those with one.
    if (context_window_limit_) return *context_window_limit_;
    return core::llm::get_max_context_size(card, base_url_);
}

bool HttpLLMProvider::replays(const ContinuationItem& item, std::string_view model) const noexcept {
    return !protocol_ || item.replays_on(card_model(model), continuation_service(),
                                         protocol_->accepts_legacy_continuation());
}

std::size_t HttpLLMProvider::context_chars(const ContinuationItem& item, std::string_view,
                                           bool before_turn) const noexcept {
    return protocol_ ? protocol_->continuation_context_chars(item, before_turn)
                     : item.payload.size();
}

int HttpLLMProvider::usable_context_percent(std::string_view model) const noexcept {
    try {
        if (const auto info = provider_model_info(normalize_metadata_model(model, protocol_.get()));
            info && info->effective_context_window_percent) {
            return *info->effective_context_window_percent;
        }
    } catch (...) {
        // Catalog lookup is advisory; the wire's default stands.
    }
    return protocol_ ? protocol_->usable_context_percent() : 100;
}

std::optional<int> HttpLLMProvider::auto_compaction_limit(std::string_view model) const noexcept {
    try {
        const auto info = provider_model_info(normalize_metadata_model(model, protocol_.get()));
        std::optional<int> catalog;
        if (info) {
            catalog = info->auto_compact_token_limit_for(
                protocol_ ? protocol_->compaction_limit_variant() : std::string{});
        }
        // codex-rs ModelInfo::auto_compact_token_limit: a wire that compacts
        // server-side keeps the conversation to 90% of the window, under any
        // smaller catalog limit.
        if (protocol_ && protocol_->supports_native_compaction()) {
            if (const int window = max_context_size_for(model); window > 0) {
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

void HttpLLMProvider::prepare_model_metadata(std::string_view model) const {
    try {
        prepare_account();
    } catch (...) {
        // Best-effort: the request path prepares the account again.
    }
    try {
        ensure_model_metadata(normalize_metadata_model(model, protocol_.get()));
    } catch (...) {
        // Advisory: the request path asks again and reports its own failure.
    }
}

void HttpLLMProvider::prepare_account() const {
    if (!protocol_ || !protocol_->account_pending()) return;
    const std::atomic_bool never_cancelled{false};
    // Under the network policy, like the requests a stream's protocol makes.
    transport::ProviderEgress egress(provider_name_, base_url_, std::string{}, never_cancelled);
    if (egress.refusal()) return;
    const core::auth::AuthInfo auth = cred_source_ ? cred_source_->get_auth() : core::auth::AuthInfo{};
    protocol_->prepare_account(base_url_, auth, {},
                               [&egress](const protocols::ProtocolRequest& request) {
                                   return egress.post(request);
                               });
}

std::optional<ModelInfo> HttpLLMProvider::get_model_info() const {
    const std::string model =
        normalize_metadata_model(default_model_, protocol_.get());
    ensure_model_metadata(model);
    return resolved_model_info(model);
}

void HttpLLMProvider::discover_models(
    const ModelCatalogDiscoveryOptions& options) const {
    if (!protocol_ || provider_name_.empty()) {
        return;
    }

    discover_and_register_models_in_background(
        std::string(catalog_id()),
        api_type_,
        base_url_,
        cred_source_,
        protocol_->clone(),
        options);
}

std::string HttpLLMProvider::resolve_default_model() const {
    if (!default_model_.empty() || !model_catalog_selector_) {
        return default_model_;
    }

    auto snapshot = ModelCatalogAvailability::instance().snapshot(catalog_id());
    if (snapshot.models.empty() && snapshot.refresh_due()) {
        discover_models({.timeout_ms = 2500});
    }
    if (snapshot.models.empty()) {
        snapshot = ModelCatalogAvailability::instance().wait_for_snapshot(
            catalog_id(), std::chrono::milliseconds{3000});
    }

    const std::string registry_provider = model_registry_provider_key(
        provider_name_, api_type_);
    const std::vector<ModelInfo> registry_models =
        ModelRegistry::instance().get_by_provider(registry_provider);
    const ResolvedModelCatalog catalog = resolve_model_catalog(
        snapshot.models, registry_models);
    const ModelCatalogSelection selection =
        model_catalog_selector_->select(catalog.models);
    if (!selection.ok()) {
        throw std::runtime_error(
            selection.error.empty()
                ? "Neither the provider catalog nor the internal registry "
                  "provided a usable default model."
                : selection.error);
    }
    return selection.model;
}

void HttpLLMProvider::ensure_model_metadata(std::string_view model) const {
    if (model.empty()
        || provider_name_.empty()
        || api_type_ == config::ApiType::Unknown
        || !protocol_) {
        return;
    }

    auto snapshot =
        ModelCatalogAvailability::instance().snapshot(catalog_id());
    const bool provider_knows_model = static_cast<bool>(
        resolve_model_metadata(model, snapshot.models, nullptr));
    const bool registry_knows_model =
        ModelRegistry::instance().has_model(model);
    const bool targeted_refresh =
        snapshot.state == ModelCatalogDiscoveryState::Succeeded
        && !provider_knows_model
        && !registry_knows_model;

    // A retained provider catalog remains the primary tier while a refresh is
    // due or has failed transiently. Only block when no API data has ever been
    // obtained; this keeps requests reliable without adding recurring latency.
    if (snapshot.state != ModelCatalogDiscoveryState::PermanentSkip
        && (targeted_refresh || snapshot.refresh_due())) {
        discover_models({
            .timeout_ms = 2500,
            .force_refresh =
                targeted_refresh
                || snapshot.state == ModelCatalogDiscoveryState::Succeeded,
        });
        snapshot =
            ModelCatalogAvailability::instance().snapshot(catalog_id());
    }
    if (snapshot.state != ModelCatalogDiscoveryState::PermanentSkip
        && (targeted_refresh
            || (snapshot.models.empty()
                && (snapshot.refresh_in_progress || !snapshot.checked)))) {
        snapshot = ModelCatalogAvailability::instance().wait_for_snapshot(
            catalog_id(),
            std::chrono::milliseconds{3000});
    }
}

ResolvedModelMetadata HttpLLMProvider::catalog_metadata(
    std::string_view model, std::shared_ptr<const ModelInfo> registry_model) const {
    const auto snapshot = ModelCatalogAvailability::instance().snapshot(catalog_id());
    auto resolved = resolve_model_metadata(model, snapshot.models, registry_model);
    if (resolved || !protocol_ || !protocol_->unknown_models_use_default_card()
        || ModelRegistry::instance().has_model(model)) {
        return resolved;
    }
    if (auto card = default_card_for_unknown_model(model, snapshot.models)) {
        return {.model = std::move(card), .origin = ModelMetadataOrigin::ProviderApi};
    }
    return resolved;
}

std::optional<ModelInfo> HttpLLMProvider::resolved_model_info(
    std::string_view model) const {
    return effective_model_info(
        catalog_metadata(model, ModelRegistry::instance().lookup_served_at(model, base_url_))
            .model);
}

std::optional<ModelInfo> HttpLLMProvider::effective_model_info(
    std::optional<ModelInfo> info) const {
    if (!info || !context_window_limit_) return info;
    // codex-rs with_config_overrides: a configured window replaces the one
    // the model card publishes, and the card's own ceiling caps it.
    const int32_t configured = *context_window_limit_;
    const int32_t ceiling = info->max_context_window.value_or(configured);
    info->context_window = std::min(configured, ceiling);
    return info;
}

std::optional<ModelInfo> HttpLLMProvider::provider_model_info(std::string_view model) const {
    return effective_model_info(catalog_metadata(model, nullptr).model);
}

std::optional<ModelInfo> HttpLLMProvider::catalog_card(std::string_view model) const {
    return catalog_metadata(normalize_metadata_model(model, protocol_.get()), nullptr).model;
}

std::optional<ModelReasoningProfile> HttpLLMProvider::resolved_reasoning_profile(
    std::string_view model) const {
    if (protocol_ && protocol_->uses_provider_reasoning_catalog()) {
        if (const auto resolved = catalog_metadata(model, nullptr)) return resolved.model->reasoning;
        return std::nullopt;
    }
    if (const auto info = resolved_model_info(model)) return info->reasoning;
    return std::nullopt;
}

std::string HttpLLMProvider::get_last_model() const {
    std::lock_guard lock(state_mutex_);
    return last_model_;
}

protocols::InterruptOutcome HttpLLMProvider::interrupt_outcome() const noexcept {
    std::lock_guard lock(state_mutex_);
    return interrupt_outcome_;
}

std::optional<ProviderMetadata> HttpLLMProvider::metadata() const {
    return ProviderMetadata{
        .api_type = api_type_,
        .provider_name = provider_name_,
        .service_id = service_id_.empty() ? provider_name_ : service_id_,
        .base_url = base_url_,
        .default_model = default_model_,
        .credential_source = cred_source_,
        .client_identity_source = client_identity_source_,
    };
}

void HttpLLMProvider::project_live_catalog(
    ChatRequest& request,
    std::string_view model) const {
    // The endpoint's own catalog is the only authority for what it serves,
    // so both the request path and the control-item path ask for it here.
    ensure_model_metadata(model);
    apply_live_catalog_metadata(request, provider_model_info(model));
    if (request.catalog_reasoning.has_value()) return;
    // Same reasoning as max_tokens: a model this endpoint serves but the
    // global registry has never seen still has to reach the serializer.
    const auto profile = resolved_reasoning_profile(model);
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

std::vector<ContinuationItem> HttpLLMProvider::conversation_control_items(
    const ChatRequest& request) const {
    if (!protocol_) return {};
    const std::string model = request_model(request);
    if (model.empty()) return {};

    // Only the controls the wire reads are needed: copying the conversation
    // would duplicate megabytes of history for one item.
    ChatRequest effective;
    effective.model = model;
    effective.effort = request.effort;
    effective.response_format = request.response_format;
    // Which turn of which conversation: a per-turn control (a time budget)
    // belongs to the root conversation's turn.
    effective.transport_turn_id = request.transport_turn_id;
    effective.subagent_label = request.subagent_label;
    effective.parent_thread_id = request.parent_thread_id;
    project_live_catalog(effective, model);
    apply_configured_effort(effective);

    auto items = protocol_->conversation_control_items(effective);
    for (auto& item : items) {
        stamp_continuation_origin(item, model, continuation_service());
    }
    return items;
}

std::vector<std::string> HttpLLMProvider::validate_request(const ChatRequest& request) const {
    std::vector<std::string> errors;
    
    const std::string model = normalize_metadata_model(
        request.model.empty() ? std::string_view(default_model_) : std::string_view(request.model),
        protocol_.get());
    const auto info = resolved_model_info(model);
    
    if (!info) {
        // Unknown model - can't validate, but not necessarily an error
        // (could be a new model not yet in registry)
        return errors;
    }

    // Absence is evidence of non-support only for an exhaustive capability
    // catalog. Sparse provider APIs (OpenAI, xAI, Ollama, and compatible
    // gateways) commonly advertise a useful subset and omit the rest.
    const bool can_reliably_deny_capabilities =
        info->capabilities_complete;
    
    // Validate max_tokens
    if (request.max_tokens.has_value()) {
        const int effective_max = info->effective_max_tokens();
        if ((effective_max > 0 && *request.max_tokens > effective_max)
            || *request.max_tokens < info->constraints.max_tokens_min) {
            errors.push_back(std::format(
                "max_tokens {} exceeds model limit of {}", 
                *request.max_tokens, effective_max));
        }
    }
    
    // Validate temperature
    if (request.temperature.has_value()) {
        if (!info->validate_parameter("temperature", *request.temperature)) {
            if (info->constraints.temperature) {
                errors.push_back(std::format(
                    "temperature {} is outside valid range [{}, {}]",
                    *request.temperature,
                    info->constraints.temperature->min,
                    info->constraints.temperature->max));
            }
        }
    }
    
    // Validate tool support
    if (can_reliably_deny_capabilities
        && !request.tools.empty()
        && !info->supports(ModelCapability::FunctionCalling)) {
        errors.push_back("model does not support function calling");
    }
    
    // Validate JSON mode support
    if (can_reliably_deny_capabilities
        && request.response_format.is_structured()
        && !info->supports(ModelCapability::JsonMode)) {
        errors.push_back("model does not support structured outputs (JSON mode)");
    }

    if (can_reliably_deny_capabilities
        && request_has_image_input(request)
        && !info->supports(ModelCapability::Vision)) {
        errors.push_back("model does not support image input");
    }

    if (can_reliably_deny_capabilities
        && request_has_video_input(request)
        && !info->supports(ModelCapability::VideoInput)) {
        errors.push_back("model does not support video input");
    }

    if (can_reliably_deny_capabilities
        && request_has_audio_input(request)
        && !info->supports(ModelCapability::AudioInput)) {
        errors.push_back("model does not support audio input");
    }

    const bool can_upload_video = protocol_ && protocol_->supports_video_upload();
    for (const auto& msg : request.messages) {
        for (const auto& part : msg.content_parts) {
            if (part.type != ContentPartType::Video || part.media_file().empty()) {
                continue;
            }
            // A video that can no longer be read is sent as a note saying so,
            // as an image is: history is resent every turn, so refusing the
            // request would refuse every later turn too.
            const auto size = local_file_size(part.media_file());
            if (!size.has_value() || *size == 0) {
                continue;
            }
            if (*size > kMaxLocalVideoBytes) {
                errors.push_back(std::format(
                    "video input file '{}' is {} bytes, which exceeds the {} MB limit",
                    part.path,
                    *size,
                    kMaxLocalVideoBytes / (1024ULL * 1024ULL)));
            } else if (!can_upload_video && *size > kMaxInlineVideoBytes) {
                errors.push_back(std::format(
                    "video input file '{}' is {} bytes; this provider can only inline videos up to {} MB",
                    part.path,
                    *size,
                    kMaxInlineVideoBytes / (1024ULL * 1024ULL)));
            }
        }
    }
    
    return errors;
}

bool HttpLLMProvider::supports(ModelCapability cap) const {
    const auto info = resolved_model_info(
        normalize_metadata_model(default_model_, protocol_.get()));
    return info && info->supports(cap);
}

double HttpLLMProvider::estimate_cost(int input_tokens, int output_tokens) const {
    const auto info = resolved_model_info(
        normalize_metadata_model(default_model_, protocol_.get()));
    if (!info) return -1.0;
    return info->estimate_cost(input_tokens, output_tokens);
}

bool HttpLLMProvider::should_estimate_cost() const {
    return !cred_source_
        || cred_source_->billing_kind() != core::auth::BillingKind::Subscription;
}

ReasoningCapabilities HttpLLMProvider::reasoning_capabilities(
    std::string_view model) const noexcept {
    const auto protocol_capabilities = protocol_
        ? protocol_->reasoning_capabilities(model)
        : ReasoningCapabilities{};
    if (!protocol_capabilities.empty() && !protocol_->uses_provider_reasoning_catalog()) {
        return protocol_capabilities;
    }
    // A complete endpoint catalog is authoritative; family-name heuristics
    // cannot know which reasoning controls a particular deployment accepts.
    try {
        if (const auto profile = resolved_reasoning_profile(model); profile && profile->complete) {
            return profile->effort;
        }
    } catch (...) {
        // A catalog lookup must not turn a capability query into a failure.
    }
    return protocol_capabilities;
}

std::shared_ptr<const IAdvisorSupport> HttpLLMProvider::advisor_support() const {
    return protocol_ ? protocol_->advisor_support() : nullptr;
}

std::optional<HttpLLMProvider::OutOfBandRead> HttpLLMProvider::out_of_band_read() const {
    std::lock_guard lock(state_mutex_);
    if (!protocol_ || !cred_source_) return std::nullopt;
    return OutOfBandRead{
        .protocol = protocol_->clone(),
        .credentials = cred_source_,
        .base_url = base_url_,
    };
}

std::shared_ptr<IUsageResets> HttpLLMProvider::usage_resets() const {
    auto read = out_of_band_read();
    if (!read) return {};
    auto protocol = read->protocol;
    auto credentials = read->credentials;
    return protocol->usage_resets(
        read->base_url,
        [protocol, credentials]() -> std::optional<UsageResetCredentials> {
            const auto auth = credentials->get_auth();
            return UsageResetCredentials{
                .headers = protocol->build_headers(auth),
                .properties = auth.properties,
            };
        });
}

protocols::QuotaReading HttpLLMProvider::read_rate_limit(std::string_view model,
                                                         protocols::RateLimitInfo& info) {
    // The reading is not a request the user made, so it never asks the
    // network policy a question: under a policy it waits for the first reply.
    if (core::policy::active_policy()) return protocols::QuotaReading::Unavailable;
    auto read = out_of_band_read();
    if (!read) return protocols::QuotaReading::Unavailable;
    try {
        const std::string resolved = model.empty() ? resolve_default_model() : std::string(model);
        const auto auth = read->credentials->get_auth();
        auto headers = read->protocol->build_headers(auth);
        read->protocol->prepare_quota_headers(headers, auth, read->base_url);
        const auto reading = read->protocol->refresh_rate_limit(read->base_url, headers, resolved);
        if (reading == protocols::QuotaReading::Read) info = read->protocol->last_rate_limit();
        return reading;
    } catch (const std::exception& e) {
        core::logging::warn("Protocol '{}' quota reading failed: {}", read->protocol->name(), e.what());
    } catch (...) {
        core::logging::warn("Protocol '{}' quota reading failed: unknown exception",
                            read->protocol->name());
    }
    return protocols::QuotaReading::Failed;
}

PromptCacheProfile HttpLLMProvider::prompt_cache_profile(
    std::string_view model) const noexcept {
    if (!protocol_ || looks_like_loopback_base_url(base_url_)) {
        return PromptCacheProfile::none();
    }
    auto profile = protocol_->prompt_cache_profile(model);
    // A conversation may record tool changes before the catalog has answered;
    // apply_tool_declarations sends them only once it confirms the model.
    profile.tool_changes_in_conversation = profile.tool_changes_in_conversation
        && catalog_declares_tools(card_model(model)).value_or(true);
    return profile;
}

std::optional<bool> HttpLLMProvider::catalog_declares_tools(std::string_view model) const noexcept {
    try {
        const auto info = provider_model_info(model);
        if (!info) return std::nullopt;
        return info->declares_tools_in_messages;
    } catch (...) {
        return std::nullopt;
    }
}

ProviderCapabilities HttpLLMProvider::capabilities() const {
    return ProviderCapabilities{
        .supports_tool_calls = true,
        .is_local = protocol_ && protocol_->serves_local_models()
            && looks_like_loopback_base_url(base_url_),
        .supports_parallel_requests = true,
        .supports_mid_turn_compaction = protocol_ && protocol_->supports_mid_turn_compaction(),
        .supports_native_compaction = protocol_ && protocol_->supports_native_compaction(),
    };
}

std::shared_ptr<LLMProvider> HttpLLMProvider::fork_for_parallel_request() const {
    std::lock_guard lock(state_mutex_);
    if (!protocol_) return {};
    auto fork = std::make_shared<HttpLLMProvider>(
        base_url_,
        cred_source_,
        default_model_,
        protocol_->clone(),
        api_type_,
        provider_name_,
        client_identity_source_,
        model_catalog_selector_,
        service_id_,
        transport_options_,
        context_window_limit_);
    fork->share_configured_effort(*this);
    return fork;
}

void HttpLLMProvider::reset_conversation_state() {
    if (protocol_) {
        protocol_->reset_state();
    }
    websocket_.reset();
}

void HttpLLMProvider::stream_response(const ChatRequest&                      request,
                                      std::function<void(const StreamChunk&)> callback) {

    cancel_requested_.store(false, std::memory_order_release);
    {
        // The interrupt state belongs to the request that is about to run: the
        // response of an earlier turn must not be named by this one's cancel.
        std::lock_guard lock(state_mutex_);
        in_flight_response_id_.clear();
        interrupted_response_id_.clear();
        interrupt_outcome_ = protocols::InterruptOutcome::None;
    }

    std::shared_ptr<HttpLLMProvider> keepalive;
    try {
        keepalive = shared_from_this();
    } catch (const std::bad_weak_ptr&) {
        callback(StreamChunk::make_error(
            "\n[Internal error: HttpLLMProvider::stream_response requires shared_ptr ownership.]"));
        callback(StreamChunk::make_final());
        return;
    }

    // Every request this call sends, the protocol's own included, goes out under the network policy when one is installed.
    transport::ProviderEgress egress(provider_name_, base_url_, request.session_id, cancel_requested_);
    if (const auto& refusal = egress.refusal()) {
        callback(StreamChunk::make_error("\n[" + *refusal + "]"));
        callback(StreamChunk::make_final());
        return;
    }

    PreparedHttpStreamRequest prepared;
    ChatRequest effective_request = request;

    try {
        const std::string effective_default_model = effective_request.model.empty()
            ? resolve_default_model()
            : default_model_;
        if (effective_request.model.empty() && !effective_default_model.empty()) {
            effective_request.model = effective_default_model;
        }

        const std::string metadata_model = request_model(effective_request);
        const std::string service = continuation_service();
        const bool legacy = protocol_->accepts_legacy_continuation();
        for (auto& message : effective_request.messages) {
            std::erase_if(message.continuation_items, [&](const auto& item) {
                return !item.replays_on(metadata_model, service, legacy);
            });
        }
        project_live_catalog(effective_request, metadata_model);
        apply_configured_effort(effective_request);
        // The catalog is loaded by now: send recorded changes only for a model
        // it confirms.
        apply_tool_declarations(
            effective_request,
            prompt_cache_profile(metadata_model).tool_changes_in_conversation
                && catalog_declares_tools(metadata_model).value_or(false));
        const auto metadata_info = resolved_model_info(metadata_model);
        // Same reasoning as the projections above: copy this endpoint's concrete
        // output limit onto the request, so serializers that require or honor
        // max_tokens do not fall back to their generic, often much smaller,
        // default.
        if (!effective_request.max_tokens.has_value() && metadata_info.has_value()) {
            const int32_t max_output_tokens = metadata_info->max_output_tokens;
            if (max_output_tokens > 0) {
                effective_request.max_tokens = max_output_tokens;
            }
        }
        // Media this model does not accept is degraded to a placeholder
        // instead of being sent.
        if (metadata_info.has_value()
            && metadata_info->capabilities != 0) {
            // Audio also needs a wire that carries it, and is omitted even
            // from the latest message: an endpoint refuses what it cannot hear.
            if (!metadata_info->supports(ModelCapability::AudioInput)
                || !protocol_->audio_input().carries_audio()) {
                omit_audio_inputs(effective_request);
            }
            degrade_historical_media_inputs(
                effective_request,
                {
                    .images = !metadata_info->supports(ModelCapability::Vision),
                    .videos = !metadata_info->supports(ModelCapability::VideoInput),
                    .audio = false,
                });
        }

        if (const auto errors = validate_request(effective_request); !errors.empty()) {
            std::string message = "\n[Request validation error: ";
            for (std::size_t i = 0; i < errors.size(); ++i) {
                if (i > 0) message += "; ";
                message += errors[i];
            }
            message += "]";
            callback(StreamChunk::make_error(std::move(message)));
            return;
        }

        // The provider owns the transport: a request a protocol needs is
        // performed here, under the same decision as the chat request.
        const protocols::ProtocolRequester requester =
            [&egress](const protocols::ProtocolRequest& request) {
                return egress.post(request);
            };
        prepared = prepare_stream_request(
            std::move(effective_request), effective_default_model, base_url_, cred_source_, *protocol_, cancel_requested_, requester);
        if (cancel_requested_.load(std::memory_order_acquire)) {
            callback(StreamChunk::make_final());
            return;
        }
        {
            std::lock_guard lock(state_mutex_);
            last_model_ = prepared.model;
        }
    } catch (const core::auth::ReauthenticationRequired& error) {
        core::logging::warn(
            "[HTTP] OAuth session for '{}' requires sign-in: {}",
            error.provider_id(),
            error.what());
        callback(make_reauthentication_chunk(error, /*retry_safe=*/true));
        return;
    } catch (const std::exception& e) {
        core::logging::error("[HTTP] Failed to start request: {}", e.what());
        callback(StreamChunk::make_error(std::string("\n[Failed to start request: ") + e.what() + "]"));
        return;
    } catch (...) {
        core::logging::error("[HTTP] Failed to start request: unknown exception");
        callback(StreamChunk::make_error("\n[Failed to start request: unknown exception]"));
        return;
    }

    const std::string service = continuation_service();
    const std::string continuation_model = prepared.model;
    auto downstream = std::move(callback);
    callback = [downstream = std::move(downstream), service, continuation_model](const StreamChunk& chunk) {
        if (chunk.continuation_items.empty() && !chunk.open_turn_guidance_item) {
            downstream(chunk);
            return;
        }
        auto scoped = chunk;
        for (auto& item : scoped.continuation_items) {
            stamp_continuation_origin(item, continuation_model, service);
        }
        if (scoped.open_turn_guidance_item) {
            stamp_continuation_origin(*scoped.open_turn_guidance_item, continuation_model, service);
        }
        downstream(scoped);
    };

    [self      = std::move(keepalive),
     url       = std::move(prepared.url),
     headers   = std::move(prepared.headers),
     payload   = std::move(prepared.payload),
     delimiter = std::move(prepared.delimiter),
     protocol  = std::move(prepared.protocol),
     request_metadata = std::move(prepared.request),
     auth = std::move(prepared.auth),
     continue_open_turns = request.continue_open_turns,
     &egress,
     callback] () mutable {

        // Forgets this request's continuation state. It deliberately leaves the
        // transport alone: stream_text() already drops a connection that failed,
        // while it still owns it, and a reset() issued after it has returned
        // could abort another caller's stream that has since taken over.
        const auto abandon_websocket = [&] {
            if (protocol->supports_websocket_transport()) {
                protocol->abandon_websocket_request(request_metadata);
            }
        };
        const auto enrich_rate_limit = [&](const cpr::Header& request_headers,
                                           const protocols::HttpResponse& response) {
            try {
                protocol->enrich_rate_limit(self->base_url_, request_headers, response);
            } catch (const std::exception& e) {
                core::logging::warn(
                    "Protocol '{}' rate-limit enrichment failed: {}",
                    protocol->name(),
                    e.what());
            } catch (...) {
                core::logging::warn(
                    "Protocol '{}' rate-limit enrichment failed: unknown exception",
                    protocol->name());
            }
        };
        const auto read_auth = [&] {
            if (self->cred_source_) {
                auth = self->cred_source_->get_auth();
                request_metadata.auth_properties = auth.properties;
            }
        };
        const auto prepare_http_headers = [&] {
            headers = protocol->build_headers(auth);
            headers["Accept"] = "text/event-stream";
            protocol->prepare_headers(headers, request_metadata, self->base_url_);
            url = core::utils::uri::append_query_params(
                protocol->build_url(self->base_url_, request_metadata.model), auth.query_params);
        };
        try {
            if (self->cancel_requested_.load(std::memory_order_acquire)) {
                callback(StreamChunk::make_final());
                return;
            }

            // Both transports use the provider's bounded retry policy. Retrying
            // retracts provisional text, tools, and encrypted continuation state.
            const auto timeouts = self->transport_options_.timeouts == transport::StreamTimeoutPolicy{}
                ? protocol->stream_timeouts() : self->transport_options_.timeouts;
            const auto retries = self->transport_options_.retries == transport::RetryPolicy{}
                ? protocol->stream_retry_policy() : self->transport_options_.retries;
            bool attempted_auth_recovery = false;
            const auto emit_retry_reset = [&](const transport::RetrySchedule& retry,
                                              std::string_view reason) {
                callback(StreamChunk::make_attempt_reset(std::format(
                    "[{} retrying after {} ({}/{})]",
                    protocol->name(), reason, retry.attempt, retry.max_retries)));
            };

            if (self->websocket_.available() && protocol->supports_websocket_transport()) {
                transport::RetryController websocket_retries(retries);
                // A socket kept open between requests may have been closed by
                // the server meanwhile. codex-rs checks is_closed() and opens a
                // new one before sending (client.rs websocket_connection); a
                // close that only surfaces on use gets the same single fresh
                // connection here, without spending a retry.
                bool reconnected_stale_socket = false;
                while (true) {
                    std::optional<PreparedWebSocketStreamRequest> ws;
                    try {
                        ws = prepare_websocket_stream_request(
                            *protocol, request_metadata, self->base_url_, auth,
                            *self->websocket_.client);
                    } catch (const std::exception& e) {
                        core::logging::debug("[WebSocket] Failed to prepare request: {}", e.what());
                        abandon_websocket();
                    }
                    if (!ws) break;
                    auto frame = std::move(ws->websocket_frame);
                    bool retry_connection = false;
                    while (!frame.payload.empty()) {
                        std::optional<StreamChunk> terminal_chunk;
                        bool output_emitted = false;
                        bool stream_error = false;
                        bool retryable = false;
                        int32_t retry_after = 0;
                        std::string error_message;
                        bool received_event = false;
                        self->set_last_usage(0, 0);
                        const auto result = self->websocket_.client->stream_text(
                            ws->websocket_url, ws->websocket_connection_key,
                            ws->websocket_headers, frame.payload,
                            [&](std::string_view event) {
                                received_event = true;
                                // A failed generation leaves the socket in an unknown
                                // state, so it is dropped here, while this stream still
                                // owns the transport. The reset makes stream_text()
                                // report Aborted; stream_error decides what happens next.
                                const auto end_failed_generation = [&] {
                                    self->websocket_.client->reset();
                                    return true;
                                };
                                auto parsed = protocol->parse_event(event);
                                carry_turn_state(*protocol, request_metadata, parsed);
                                settle_open_turn(parsed, continue_open_turns);
                                const bool answered = parsed.interrupt_outcome
                                    != protocols::InterruptOutcome::None;
                                if (answered) {
                                    // The endpoint answered the interrupt. Its
                                    // answer names the response it stopped: an
                                    // answer about another response says
                                    // nothing about this one.
                                    std::lock_guard lock(self->state_mutex_);
                                    if (parsed.response_id.empty()
                                        || parsed.response_id == self->interrupted_response_id_) {
                                        self->interrupt_outcome_ = parsed.interrupt_outcome;
                                    }
                                } else if (!parsed.response_id.empty()) {
                                    // The endpoint's handle for the response it
                                    // is serving: a cancel can name it.
                                    std::lock_guard lock(self->state_mutex_);
                                    self->in_flight_response_id_ = parsed.response_id;
                                }
                                if (self->cancel_requested_.load(std::memory_order_acquire)) {
                                    // The turn is over: only the endpoint's answer
                                    // to the interrupt matters now.
                                    return parsed.done || terminal_chunk.has_value() || answered;
                                }
                                if (parsed.stream_error) {
                                    stream_error = true;
                                    retryable = parsed.retryable_stream_error;
                                    retry_after = parsed.rate_limit.retry_after;
                                    error_message = std::move(parsed.stream_error_message);
                                    return end_failed_generation();
                                }
                                if (!frame.suppress_output) {
                                    if (parsed.prompt_tokens > 0 || parsed.completion_tokens > 0) {
                                        self->set_last_usage(token_usage_from(parsed));
                                    }
                                    for (const auto& chunk : parsed.chunks) {
                                        output_emitted |= !chunk.content.empty() || !chunk.reasoning_content.empty()
                                            || !chunk.tools.empty() || !chunk.continuation_items.empty();
                                        // Held until stream_text() has returned and the response
                                        // is committed: an is_final callback may reset the
                                        // transport (which would abort an uncommitted response)
                                        // or chain the next request (refused as Busy while this
                                        // stream still owns the socket).
                                        if (chunk.is_final) {
                                            terminal_chunk = chunk;
                                        } else {
                                            callback(chunk);
                                        }
                                    }
                                    if (parsed.done && !terminal_chunk) {
                                        terminal_chunk = StreamChunk::make_final(
                                            parsed.stop_reason, parsed.incomplete_tool_call,
                                            parsed.open_turn, parsed.open_turn_guidance,
                                            parsed.open_turn_guidance_item);
                                        terminal_chunk->server_tool_pending = parsed.server_tool_pending;
                                    }
                                } else {
                                    for (const auto& chunk : parsed.chunks) {
                                        if (chunk.is_error) {
                                            stream_error = true;
                                            error_message = chunk.content;
                                        }
                                    }
                                }
                                if (stream_error) return end_failed_generation();
                                return parsed.done || terminal_chunk.has_value();
                            }, &self->cancel_requested_, timeouts.inactivity);
                        if (result.status == transport::WebSocketStreamResult::Status::Busy) {
                            // Re-entered from inside this transport's own callback; the
                            // outer stream owns the socket. Nothing was sent, so this
                            // request goes over HTTPS and the transport stays enabled.
                            abandon_websocket();
                            protocol = protocol->clone();
                            break;
                        }
                        protocol->observe_response_headers(result.response_headers, request_metadata);
                        if (self->cancel_requested_.load(std::memory_order_acquire)) {
                            abandon_websocket();
                            // The endpoint refused to stop the response: the
                            // user asked for something that did not happen.
                            if (self->interrupt_outcome()
                                    == protocols::InterruptOutcome::Rejected) {
                                callback(StreamChunk::make_error(
                                    "\n[The endpoint refused to stop the response.]"));
                            }
                            callback(terminal_chunk.value_or(StreamChunk::make_final()));
                            return;
                        }
                        if (result.status == transport::WebSocketStreamResult::Status::Aborted
                            && !stream_error) {
                            // reset_conversation_state() ran while this was in flight. The
                            // response belongs to discarded state: committing it would
                            // chain the new conversation onto it, and retrying it would
                            // resend history the owner has already replaced.
                            abandon_websocket();
                            callback(StreamChunk::make_error(
                                "\n[WebSocket stream was reset before the response completed]"));
                            return;
                        }
                        if (result.completed() && !stream_error) {
                            if (frame.suppress_output) {
                                frame = protocol->next_websocket_request_frame(request_metadata, frame);
                                continue;
                            }
                            const protocols::HttpResponse response{200, "", result.response_headers};
                            protocol->on_response(response);
                            enrich_rate_limit(ws->websocket_headers, response);
                            self->set_last_rate_limit_info(protocol->last_rate_limit());
                            callback(terminal_chunk.value_or(StreamChunk::make_final()));
                            return;
                        }
                        abandon_websocket();
                        if (result.connection_reused && !received_event && !stream_error
                            && result.status == transport::WebSocketStreamResult::Status::StreamFailed
                            && !reconnected_stale_socket) {
                            core::logging::debug("[WebSocket] Reused connection failed before any event ({}); reconnecting",
                                                 result.message);
                            reconnected_stale_socket = true;
                            protocol = protocol->clone();
                            retry_connection = true;
                            break;
                        }
                        if (result.http_status == 401 && !attempted_auth_recovery && self->cred_source_) {
                            attempted_auth_recovery = true;
                            if (self->cred_source_->refresh_on_auth_failure()) {
                                read_auth();
                                protocol = protocol->clone();
                                retry_connection = true;
                                break;
                            }
                        }
                        if (error_message.empty()) error_message = result.message;
                        retry_after = std::max(retry_after, transport::retry_after_seconds(result.response_headers));
                        const bool veto = transport::retry_vetoed(result.response_headers);
                        if (veto || (stream_error && !retryable)) {
                            callback(StreamChunk::make_error("\n[WebSocket stream failed: " + error_message + "]"));
                            return;
                        }
                        // A server deadline too far off to wait for ends the
                        // request on either transport, as it does over HTTPS.
                        if (websocket_retries.exceeds_server_delay_limit(std::chrono::seconds(retry_after))) {
                            callback(StreamChunk::make_error(std::format(
                                "\n[WebSocket stream failed: {} (retry after {} s)]",
                                error_message, retry_after)));
                            return;
                        }
                        // A warmup that failed while streaming, or an unsupported
                        // handshake, goes directly to HTTP: no generated model
                        // output has been committed. A failed connection is
                        // transient like a failed stream — codex-rs retries
                        // ConnectionFailed with backoff before it falls back — so
                        // one refused handshake must not disable the transport for
                        // the provider's whole lifetime.
                        const bool connect_failed =
                            result.status == transport::WebSocketStreamResult::Status::ConnectFailed;
                        if ((result.request_sent && !frame.suppress_output) || connect_failed) {
                            // A WebSocket response is committed server-side: the
                            // endpoint keeps serving it after the socket drops,
                            // so any delivered output blocks a restart here.
                            const auto retry = websocket_retries.schedule(
                                !veto && (!stream_error || retryable),
                                output_emitted
                                    ? transport::StreamOutputState::Visible
                                    : transport::StreamOutputState::None,
                                std::chrono::seconds(retry_after));
                            if (retry) {
                                emit_retry_reset(*retry, "a WebSocket failure");
                                if (!transport::wait_for_retry(retry->delay, self->cancel_requested_)) {
                                    callback(StreamChunk::make_final());
                                    return;
                                }
                                protocol = protocol->clone();
                                // Re-read credentials after backoff; a refreshed token
                                // must establish a new connection with full input.
                                read_auth();
                                retry_connection = true;
                                break;
                            }
                            if (output_emitted && retries.retry_only_before_output) {
                                callback(StreamChunk::make_error("\n[WebSocket stream failed: " + error_message + "]"));
                                return;
                            }
                            callback(StreamChunk::make_attempt_reset(
                                "[WebSocket retries exhausted; continuing over HTTPS]"));
                        }
                        // Handshake errors and warmups can carry server advice
                        // too. A transport switch must not bypass its deadline.
                        if (!transport::wait_for_retry(std::chrono::seconds(retry_after), self->cancel_requested_)) {
                            callback(StreamChunk::make_final());
                            return;
                        }
                        self->websocket_.disable();
                        protocol = protocol->clone();
                        break;
                    }
                    if (!retry_connection) break;
                }
                // HTTP always starts from complete history and current credentials.
                payload = protocol->serialize(request_metadata);
                prepare_http_headers();
            }

            if (payload.empty()) payload = protocol->serialize(request_metadata);
            transport::RetryController retry_controller(retries);
            // Cleared once the server rejects an encoded body, so it is resent plain.
            bool encode_body = true;
            // Protocol rebuilds after a rejected request shape; each one moves the
            // protocol closer to its plain request, and this bounds them anyway.
            int protocol_rebuilds = 0;
            constexpr int kMaxProtocolRebuilds = 4;

            const auto prepare_retry = [&](const transport::RetrySchedule& retry) {
                if (!transport::wait_for_retry(
                        retry.delay, self->cancel_requested_)) {
                    callback(StreamChunk::make_final());
                    return false;
                }
                protocol->reset_attempt_state();
                prepare_http_headers();
                return true;
            };

            while (true) {
                std::string buffer;
                std::size_t buffer_start = 0;
                bool        done_signalled = false;
                bool        stream_started = false;
                bool        stream_error_seen = false;
                bool        stream_error_retryable = false;
                int32_t     stream_retry_after = 0;
                std::string stream_error_type;
                std::string stream_error_message;
                bool        output_emitted = false;
                // Tracks what the attempt delivered: the agent can retract the
                // model's thinking on an attempt reset, but not answer text.
                transport::StreamOutputState output_state =
                    transport::StreamOutputState::None;
                // The reason the provider closed the attempt with, empty while
                // the attempt is still running.
                std::string attempt_finish_reason;
                const bool requires_terminal_event =
                    protocol->requires_terminal_event();
                transport::StreamWatchdog watchdog(timeouts);

                // Only the wire bytes change; `payload` stays the retry source.
                const auto encoded_body = encode_body
                    ? protocol->encode_request_body(payload, url)
                    : std::nullopt;
                if (encoded_body) {
                    headers["Content-Encoding"] = encoded_body->content_encoding;
                } else {
                    headers.erase("Content-Encoding");
                }
                const std::string_view wire_body = encoded_body
                    ? std::string_view(encoded_body->bytes)
                    : std::string_view(payload);

                uint64_t response_bytes_received = 0;
                const uint64_t request_bytes_sent =
                    static_cast<uint64_t>(wire_body.size())
                    + core::net::estimated_http_header_bytes(headers);
                cpr::Header response_headers_seen;
                bool observed_transport_headers = false;
                int response_status = 0;

                // Prevent stale usage from previous requests if this request does not
                // emit a usage chunk.
                self->set_last_usage(0, 0);

                // Declared first: the session must release the connections
                // before the lease hands them to the next request.
                const auto connections = egress.connections(url);
                cpr::Session session;
                connections.attach(session);
                session.SetUrl(cpr::Url{url});
                session.SetHeader(headers);
                if (protocol->stream_over_http1()) {
                    session.SetHttpVersion(cpr::HttpVersion{cpr::HttpVersionCode::VERSION_1_1});
                }
                // A view, not a copy: payload outlives the session, and both
                // cpr::Body and curl's COPYPOSTFIELDS would duplicate a body
                // that grows with the whole conversation.
                session.SetBodyView(cpr::BodyView{wire_body});
                session.SetProgressCallback(cpr::ProgressCallback(
                    [cancel_requested = &self->cancel_requested_,
                     &watchdog](
                        cpr::cpr_pf_arg_t,
                        cpr::cpr_pf_arg_t,
                        cpr::cpr_pf_arg_t,
                        cpr::cpr_pf_arg_t,
                        intptr_t) -> bool {
                        if (cancel_requested->load(std::memory_order_acquire)) {
                            return false;
                        }
                        return watchdog.poll();
                    }));

                session.SetHeaderCallback(cpr::HeaderCallback(
                    [&protocol, &response_headers_seen,
                     &observed_transport_headers, &request_metadata,
                     &response_bytes_received, &watchdog, &response_status]
                    (std::string_view line, intptr_t /*userdata*/) -> bool {
                        if (!watchdog.observe_activity()) return false;
                        response_bytes_received += static_cast<uint64_t>(line.size());
                        if (const auto status = transport::parse_status_line(line)) {
                            response_status = *status;
                            response_headers_seen.clear();
                            observed_transport_headers = false;
                            return true;
                        }
                        if (core::utils::str::trim_ascii_view(line).empty()) {
                            if (!observed_transport_headers) {
                                observed_transport_headers = true;
                                protocol->observe_response_headers(
                                    response_headers_seen, request_metadata);
                            }
                            return true;
                        }

                        if (auto header = transport::parse_header_line(line); header.has_value()) {
                            response_headers_seen[std::move(header->first)] =
                                std::move(header->second);
                        }
                        return true;
                    }));

                auto forward_parsed_event = [&] (std::string_view event_payload) {
                    if (event_payload.empty()) return;
                    if (response_status >= 400) return;
                    protocols::ParseResult result = protocol->parse_event(event_payload);
                    carry_turn_state(*protocol, request_metadata, result);
                    settle_open_turn(result, continue_open_turns);
                    if (!result.response_id.empty()) {
                        // The endpoint's handle for the response it is
                        // serving: a cancel can name it.
                        std::lock_guard lock(self->state_mutex_);
                        self->in_flight_response_id_ = result.response_id;
                    }

                    stream_started = stream_started || result.stream_started;
                    if (!result.stop_reason.empty()) {
                        // The provider closed the attempt with this reason: a
                        // stream that ends after it lost its terminal event,
                        // not its answer.
                        attempt_finish_reason = result.stop_reason;
                    }
                    if (result.stream_error) {
                        stream_error_seen = true;
                        stream_error_retryable = result.retryable_stream_error;
                        stream_error_type = std::move(result.stream_error_type);
                        stream_error_message = std::move(result.stream_error_message);
                        stream_retry_after = result.rate_limit.retry_after;
                        done_signalled = true;
                        return;
                    }

                    // Report token usage before forwarding any chunk, so that
                    // get_last_usage() is populated before callers observe
                    // is_final — a terminal error chunk included.
                    if (result.prompt_tokens > 0 || result.completion_tokens > 0) {
                        self->set_last_usage(token_usage_from(result));
                    }

                    // Forward all content/tool chunks produced by this event.
                    bool has_terminal_chunk = false;
                    for (auto& chunk : result.chunks) {
                        if (!chunk.content.empty()
                            || !chunk.reasoning_content.empty()
                            || !chunk.tools.empty()) {
                            output_emitted = true;
                        }
                        // Answer text and tool calls cannot be taken back, so a
                        // retry would duplicate them. The model's thinking can:
                        // the attempt reset drops it. A cut stream during the
                        // thinking phase is therefore replayable, exactly as
                        // Qwen Code replays it when a gateway closes a
                        // long-lived SSE connection mid-thinking.
                        if (!chunk.content.empty() || !chunk.tools.empty()) {
                            output_state = transport::StreamOutputState::Visible;
                        } else if (!chunk.reasoning_content.empty()
                                   && output_state
                                          == transport::StreamOutputState::None) {
                            output_state = transport::StreamOutputState::ThinkingOnly;
                        }
                        callback(chunk);
                        if (chunk.is_final) has_terminal_chunk = true;
                    }

                    if (has_terminal_chunk) {
                        done_signalled = true;
                        return;
                    }

                    if (result.done) {
                        done_signalled = true;
                        auto final_chunk = StreamChunk::make_final(
                            result.stop_reason, result.incomplete_tool_call, result.open_turn,
                            result.open_turn_guidance, result.open_turn_guidance_item);
                        final_chunk.server_tool_pending = result.server_tool_pending;
                        callback(final_chunk);
                    }
                };

                auto drain_complete_events = [&] {
                    while (!done_signalled) {
                        std::size_t pos = buffer.find(delimiter, buffer_start);
                        std::size_t delim_len = delimiter.size();

                        // Most SSE providers use "\n\n", but some use CRLF framing.
                        if (delimiter == "\n\n") {
                            const std::size_t crlf_pos = buffer.find("\r\n\r\n", buffer_start);
                            if (crlf_pos != std::string::npos
                                && (pos == std::string::npos || crlf_pos < pos)) {
                                pos = crlf_pos;
                                delim_len = 4;
                            }
                        }

                        if (pos == std::string::npos) break;

                        const std::string_view event_payload{
                            buffer.data() + buffer_start, pos - buffer_start};
                        forward_parsed_event(event_payload);
                        buffer_start = pos + delim_len;
                    }

                    // Compaction: avoid O(n) erase per event; erase in larger chunks.
                    if (buffer_start == 0) return;
                    if (buffer_start >= buffer.size()) {
                        buffer.clear();
                        buffer_start = 0;
                        return;
                    }
                    if (buffer_start >= 8192 || buffer_start * 2 >= buffer.size()) {
                        buffer.erase(0, buffer_start);
                        buffer_start = 0;
                    }
                };

                std::string response_body_capture;
                response_body_capture.reserve(1024);
                session.SetWriteCallback(cpr::WriteCallback([&buffer, &drain_complete_events,
                                                             &response_body_capture,
                                                             &response_bytes_received,
                                                             &stream_error_seen,
                                                             &watchdog,
                                                             cancel_requested = &self->cancel_requested_]
                                                            (std::string_view data,
                                                             intptr_t /*userdata*/) -> bool {
                    if (cancel_requested->load(std::memory_order_acquire)) {
                        return false;
                    }
                    if (!watchdog.observe_activity()) return false;
                    response_bytes_received += static_cast<uint64_t>(data.size());
                    if (response_body_capture.size() < kMaxResponseBodyCaptureBytes) {
                        const std::size_t remaining =
                            kMaxResponseBodyCaptureBytes - response_body_capture.size();
                        response_body_capture.append(data.substr(0, remaining));
                    }
                    buffer.append(data);
                    drain_complete_events();
                    return !stream_error_seen
                        && !cancel_requested->load(std::memory_order_acquire);
                }));

                if (const auto refusal = egress.admit(session)) {
                    callback(StreamChunk::make_error("\n[" + *refusal + "]"));
                    callback(StreamChunk::make_final());
                    return;
                }
                cpr::Response r = session.Post();
                // CPR's custom header callback can leave Response::header empty.
                // Give protocol lifecycle/retry hooks the headers we collected.
                for (const auto& [key, value] : response_headers_seen) {
                    r.header.try_emplace(key, value);
                }
                core::net::NetworkTraffic traffic{
                    .bytes_sent = (r.status_code != 0
                                   || observed_transport_headers
                                   || response_bytes_received > 0)
                        ? request_bytes_sent
                        : 0,
                    .bytes_received = response_bytes_received,
                };
                core::net::NetworkTrafficStats::get_instance().record(traffic);
                if (self->cancel_requested_.load(std::memory_order_acquire)) {
                    if (!done_signalled) {
                        callback(StreamChunk::make_final());
                    }
                    break;
                }
                if (!done_signalled) {
                    // Some providers close the stream without a trailing delimiter.
                    // Parse any non-whitespace remainder as one final event.
                    const std::string_view remainder{
                        buffer.data() + buffer_start, buffer.size() - buffer_start};
                    if (remainder.find_first_not_of(" \t\r\n") != std::string::npos) {
                        forward_parsed_event(remainder);
                    }
                    buffer.clear();
                    buffer_start = 0;
                }
                const std::string_view response_body = r.text.empty()
                    ? std::string_view(response_body_capture)
                    : std::string_view(r.text);
                if (r.status_code != 200) {
                    core::logging::debug(
                        "[HTTP] Response status={}, body={}",
                        r.status_code,
                        response_body.substr(0, 500));
                }

                // Fire the response lifecycle hook.  Protocols use this to extract
                // rate-limit headers, update metrics, or prepare any per-response state.
                // The hook is a no-op for protocols that do not override it.
                // Preserve the historical empty body for successful streaming
                // responses; the bounded callback capture exists only to recover
                // diagnostic bodies that CPR otherwise drops on HTTP failures.
                const std::string_view lifecycle_body = r.status_code == 200
                    ? std::string_view(r.text)
                    : response_body;
                const protocols::HttpResponse http_resp{
                    static_cast<int>(r.status_code), lifecycle_body, r.header};
                protocol->observe_response_headers(r.header, request_metadata);
                protocol->on_response(http_resp);

                if (encoded_body && !output_emitted && protocol->rejects_encoded_body(http_resp)) {
                    core::logging::warn(
                        "[HTTP] {} rejected the {} request body (HTTP {}); resending it unencoded",
                        protocol->name(), encoded_body->content_encoding, r.status_code);
                    encode_body = false;
                    continue;
                }

                if (!output_emitted && r.status_code != 200
                    && protocol_rebuilds < kMaxProtocolRebuilds
                    && protocol->rebuilds_after_rejection(http_resp)) {
                    ++protocol_rebuilds;
                    core::logging::info(
                        "[HTTP] {} rebuilt a request the server rejected (HTTP {}); sending it again",
                        protocol->name(), r.status_code);
                    // The protocol may have dropped something the server
                    // refused. The client is told what the rebuilt request no
                    // longer carries.
                    for (const auto& notice : protocol->rejection_notice()) {
                        callback(notice);
                    }
                    protocol->reset_attempt_state();
                    payload = protocol->serialize(request_metadata);
                    prepare_http_headers();
                    if (self->cancel_requested_.load(std::memory_order_acquire)) {
                        callback(StreamChunk::make_final());
                        break;
                    }
                    continue;
                }

                const bool timed_out =
                    watchdog.timeout_kind() != transport::StreamTimeoutKind::None;
                const bool incomplete_required_stream =
                    requires_terminal_event
                    && r.status_code == 200
                    && !done_signalled
                    && !stream_error_seen
                    && !timed_out;

                if (stream_error_seen || incomplete_required_stream) {
                    // The provider's own finish reason says whether the answer
                    // closed. A stream that ended after it did lost the
                    // terminal event, not the answer — the protocol may still
                    // be holding back what it only releases at that event, so
                    // the turn ends with the failure the transport saw, and
                    // there is nothing to continue.
                    const bool answer_closed = !attempt_finish_reason.empty();

                    const bool retryable_stream_failure =
                        !transport::retry_vetoed(r.header)
                        && (incomplete_required_stream || stream_error_retryable);
                    const auto rate_limit_info = protocol->last_rate_limit();
                    const auto retry = retry_controller.schedule(
                        retryable_stream_failure,
                        output_state,
                        std::chrono::seconds(std::max(rate_limit_info.retry_after, stream_retry_after)));
                    if (retry.has_value()) {
                        core::logging::warn(
                            "[HTTP] Retrying {} stream failure type='{}' message='{}' attempt={}/{}",
                            protocol->name(),
                            incomplete_required_stream ? "incomplete_stream" : stream_error_type,
                            incomplete_required_stream
                                ? (stream_started
                                       ? "stream ended before terminal event"
                                       : "stream ended before start event")
                                : stream_error_message,
                            retry->attempt,
                            retry->max_retries);

                        emit_retry_reset(
                            *retry,
                            incomplete_required_stream
                                ? "an incomplete stream"
                                : "a generation failure");
                        if (!prepare_retry(*retry)) break;
                        continue;
                    }

                    std::string message;
                    if (incomplete_required_stream) {
                        message = answer_closed
                            ? std::format(
                                  "\n[{} stream ended without its terminal event; the answer was already complete]",
                                  protocol->name())
                            : std::format(
                                  "\n[{} stream ended before the terminal event; response may be incomplete]",
                                  protocol->name());
                    } else {
                        message = "\n[" + std::string(protocol->name()) + " stream error";
                        if (!stream_error_type.empty()) {
                            message += ": ";
                            message += stream_error_type;
                        }
                        if (!stream_error_message.empty()) {
                            message += " - ";
                            message += stream_error_message;
                        }
                        message += "]";
                    }
                    self->set_last_rate_limit_info(rate_limit_info);
                    auto failure = StreamChunk::make_error(std::move(message));
                    // The answer had already started when the stream was lost:
                    // what arrived is a prefix the model can be asked to
                    // continue. The agent owns the conversation and owns that
                    // recovery; other callers still see the failure.
                    failure.transport_cut =
                        incomplete_required_stream
                        && !answer_closed
                        && output_state == transport::StreamOutputState::Visible;
                    callback(std::move(failure));
                    break;
                }

                const bool transport_failed =
                    (timed_out || r.error.code != cpr::ErrorCode::OK) && !done_signalled;
                const auto transport_retry = retry_controller.schedule(
                    transport_failed && !transport::retry_vetoed(r.header), output_state);
                if (transport_retry.has_value()) {
                    const std::string_view timeout_label =
                        transport::timeout_log_label(watchdog.timeout_kind());
                    const std::string_view failure = timeout_label.empty()
                        ? std::string_view(r.error.message)
                        : timeout_label;
                    core::logging::warn(
                        "[HTTP] Retrying transport failure '{}' attempt={}/{}",
                        failure,
                        transport_retry->attempt,
                        transport_retry->max_retries);
                    emit_retry_reset(*transport_retry, "a transport failure");
                    if (!prepare_retry(*transport_retry)) break;
                    continue;
                }

                // Attempt one forced credential refresh on auth failures (OAuth providers).
                const bool oauth_revoked_403 =
                    (r.status_code == 403
                     && response_body.find("OAuth token has been revoked")
                         != std::string_view::npos);
                if ((r.status_code == 401 || oauth_revoked_403)
                    && !attempted_auth_recovery
                    && self->cred_source_) {
                    attempted_auth_recovery = true;
                    try {
                        if (self->cred_source_->refresh_on_auth_failure()) {
                            read_auth();
                            protocol->reset_attempt_state();
                            payload = protocol->serialize(request_metadata);
                            prepare_http_headers();
                            if (self->cancel_requested_.load(std::memory_order_acquire)) {
                                callback(StreamChunk::make_final());
                                break;
                            }
                            core::logging::info(
                                "OAuth credentials refreshed after an authentication failure; "
                                "retrying the request");
                            continue;
                        }
                    } catch (const core::auth::ReauthenticationRequired& error) {
                        core::logging::warn(
                            "OAuth session for '{}' requires sign-in: {}",
                            error.provider_id(),
                            error.what());
                        callback(make_reauthentication_chunk(
                            error,
                            /*retry_safe=*/!stream_started));
                        break;
                    } catch (const std::exception& error) {
                        core::logging::warn(
                            "Credential refresh retry failed: {}",
                            error.what());
                    }
                }

                // Protocols own status-code semantics (including permanent
                // quota failures that deliberately bypass retries).
                const auto retry_rate_limit = protocol->last_rate_limit();
                const auto http_retry = retry_controller.schedule(
                    protocol->is_retryable(http_resp),
                    output_state,
                    std::chrono::seconds(retry_rate_limit.retry_after));
                if (http_retry.has_value()) {
                    emit_retry_reset(
                        *http_retry,
                        std::format("HTTP {}", r.status_code));
                    if (!prepare_retry(*http_retry)) break;
                    continue;
                }

                enrich_rate_limit(headers, http_resp);

                auto rate_limit_info = protocol->last_rate_limit();

                // Update cached rate limit info for status bar display.
                self->set_last_rate_limit_info(rate_limit_info);

                if (transport_failed) {
                    const std::string_view timeout_message =
                        transport::timeout_user_message(watchdog.timeout_kind());
                    const std::string transport_message = timeout_message.empty()
                        ? r.error.message
                        : std::string(timeout_message);
                    core::logging::error(
                        "[HTTP] Connection error: {}", transport_message);
                    callback(StreamChunk::make_error(
                        "\n[Error connecting to " + url + ": "
                        + transport_message + "]"));
                } else if (r.status_code != 200) {
                    core::logging::error("[HTTP] Error status={} url={}", r.status_code, url);
                    auto failure = StreamChunk::make_error(
                        "\n" + protocol->format_error_message(http_resp));
                    failure.context_overflow = protocol->is_context_overflow(http_resp);
                    callback(std::move(failure));
                } else if (!done_signalled) {
                    callback(StreamChunk::make_final());
                }
                break;  // Exit retry loop on non-retryable response
            }
        } catch (const core::auth::ReauthenticationRequired& error) {
            abandon_websocket();
            callback(make_reauthentication_chunk(error, /*retry_safe=*/true));
        } catch (const std::exception& e) {
            abandon_websocket();
            core::logging::error("[HTTP] Unhandled streaming exception: {}", e.what());
            callback(StreamChunk::make_error(std::string("\n[Internal streaming error: ") + e.what() + "]"));
        } catch (...) {
            abandon_websocket();
            core::logging::error("[HTTP] Unhandled streaming exception: unknown exception");
            callback(StreamChunk::make_error("\n[Internal streaming error: unknown exception]"));
        }
    }();
}

} // namespace core::llm
