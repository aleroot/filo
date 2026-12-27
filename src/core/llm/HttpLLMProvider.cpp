#include "HttpLLMProvider.hpp"
#include "HttpStreamExchange.hpp"
#include "ReasoningEffortResolution.hpp"
#include "RequestValidation.hpp"
#include "ToolDeclarations.hpp"
#include "protocols/ApiProtocol.hpp"
#include "transport/CurlWebSocketTransport.hpp"
#include "transport/ProviderEgress.hpp"
#include "../auth/OAuthErrors.hpp"
#include "../logging/Logger.hpp"
#include "../policy/PolicySnapshot.hpp"
#include "../utils/UriUtils.hpp"
#include <exception>
#include <format>
#include <ranges>

namespace core::llm {

namespace {

[[nodiscard]] bool looks_like_loopback_base_url(std::string_view base_url) {
    return core::utils::uri::is_loopback_http_url(base_url);
}

/// A continuation item belongs to the model and the endpoint that produced
/// it: another model or another service must never replay it.
void stamp_continuation_origin(ContinuationItem& item, std::string_view model,
                               std::string_view service) {
    item.origin_model = std::string(model);
    item.origin_service = std::string(service);
}

} // namespace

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
    : endpoint_{
          .base_url = std::move(base_url),
          .credentials = std::move(cred_source),
          .default_model = std::move(default_model),
          .api_type = api_type,
          .provider_name = std::move(provider_name),
          .service_id = std::move(service_id),
          .client_identity_source = std::move(client_identity_source),
          .catalog_selector = std::move(model_catalog_selector),
          .transport = transport_options,
          .context_window_limit = context_window_limit,
      }
    , protocol_(std::move(protocol))
    , cards_(endpoint_, protocol_.get())
    // Same parser as a session /effort selection, so a configured level behaves
    // identically: "auto"/"unset"/"default" mean unset, "off" maps to none,
    // case/whitespace are canonicalized, and an unrecognized value is ignored.
    , configured_effort_(std::make_shared<ConfiguredEffort>())
{
    configured_effort_->level = parse_effort_selection(configured_effort).value_or("");
}

HttpLLMProvider::~HttpLLMProvider() = default;

std::string HttpLLMProvider::request_model(const ChatRequest& request) const {
    return cards_.card_model(request.model.empty() ? cards_.default_model() : request.model);
}

FastModeSupport HttpLLMProvider::fast_mode_support(std::string_view model) const {
    // Settled the way the transport settles a request: the same catalog
    // evidence and the same remembered refusals.
    ChatRequest request;
    request.model = std::string(model);
    request.model = request_model(request);
    cards_.project(request, request.model);
    request.speed = Speed::Fast;
    const auto downgrade = settle_speed(request, *protocol_, endpoint_.base_url);
    return downgrade.empty() ? FastModeSupport::yes() : FastModeSupport::no(downgrade.note);
}

// ---------------------------------------------------------------------------
// Effort
// ---------------------------------------------------------------------------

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
    return cards_.default_effort(model);
}

// ---------------------------------------------------------------------------
// Model cards
// ---------------------------------------------------------------------------

int HttpLLMProvider::max_context_size() const noexcept {
    return max_context_size_for(endpoint_.default_model);
}

int HttpLLMProvider::max_context_size_for(std::string_view model) const noexcept {
    return cards_.context_window(model);
}

int HttpLLMProvider::usable_context_percent(std::string_view model) const noexcept {
    return cards_.usable_context_percent(model);
}

std::optional<int> HttpLLMProvider::auto_compaction_limit(std::string_view model) const noexcept {
    return cards_.auto_compaction_limit(model);
}

void HttpLLMProvider::prepare_model_metadata(std::string_view model) const {
    try {
        prepare_account();
    } catch (...) {
        // Best-effort: the request path prepares the account again.
    }
    try {
        cards_.ensure(cards_.card_model(model));
    } catch (...) {
        // Advisory: the request path asks again and reports its own failure.
    }
}

std::optional<ModelInfo> HttpLLMProvider::get_model_info() const {
    const std::string model = cards_.card_model({});
    cards_.ensure(model);
    return cards_.resolved(model);
}

void HttpLLMProvider::discover_models(const ModelCatalogDiscoveryOptions& options) const {
    cards_.discover(options);
}

std::optional<ModelInfo> HttpLLMProvider::provider_model_info(std::string_view model) const {
    return cards_.served(model);
}

std::optional<ModelInfo> HttpLLMProvider::catalog_card(std::string_view model) const {
    return cards_.catalog_card(model);
}

std::vector<std::string> HttpLLMProvider::validate_request(const ChatRequest& request) const {
    const auto card = cards_.resolved(cards_.card_model(request.model));
    // An unknown model cannot be checked, which is not an error: it may be
    // newer than the registry.
    if (!card) return {};
    if (!protocol_) return validate_request_against(request, *card, false);
    return validate_request_against(request, *card, protocol_->supports_video_upload(),
                                    protocol_->max_inline_video_bytes());
}

bool HttpLLMProvider::supports(ModelCapability cap) const {
    const auto info = cards_.resolved(cards_.card_model({}));
    return info && info->supports(cap);
}

double HttpLLMProvider::estimate_cost(int input_tokens, int output_tokens) const {
    const auto info = cards_.resolved(cards_.card_model({}));
    if (!info) return -1.0;
    return info->estimate_cost(input_tokens, output_tokens);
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
        if (const auto profile = cards_.reasoning_profile(model); profile && profile->complete) {
            return profile->effort;
        }
    } catch (...) {
        // A catalog lookup must not turn a capability query into a failure.
    }
    return protocol_capabilities;
}

PromptCacheProfile HttpLLMProvider::prompt_cache_profile(
    std::string_view model) const noexcept {
    if (!protocol_ || looks_like_loopback_base_url(endpoint_.base_url)) {
        return PromptCacheProfile::none();
    }
    auto profile = protocol_->prompt_cache_profile(model);
    // A conversation may record tool changes before the catalog has answered;
    // apply_tool_declarations sends them only once it confirms the model.
    profile.tool_changes_in_conversation = profile.accepts_tool_changes(
        cards_.declares_tools(cards_.card_model(model)).value_or(true));
    return profile;
}

// ---------------------------------------------------------------------------
// Provider identity and protocol capabilities
// ---------------------------------------------------------------------------

std::string HttpLLMProvider::get_last_model() const {
    std::lock_guard lock(state_mutex_);
    return last_model_;
}

protocols::InterruptOutcome HttpLLMProvider::interrupt_outcome() const noexcept {
    return interrupts_.outcome();
}

std::optional<ProviderMetadata> HttpLLMProvider::metadata() const {
    return ProviderMetadata{
        .api_type = endpoint_.api_type,
        .provider_name = endpoint_.provider_name,
        .service_id = std::string(endpoint_.catalog_key()),
        .base_url = endpoint_.base_url,
        .default_model = endpoint_.default_model,
        .credential_source = endpoint_.credentials,
        .client_identity_source = endpoint_.client_identity_source,
    };
}

bool HttpLLMProvider::should_estimate_cost() const {
    return !endpoint_.credentials
        || endpoint_.credentials->billing_kind() != core::auth::BillingKind::Subscription;
}

std::shared_ptr<const IAdvisorSupport> HttpLLMProvider::advisor_support() const {
    return protocol_ ? protocol_->advisor_support() : nullptr;
}

ProviderCapabilities HttpLLMProvider::capabilities() const {
    return ProviderCapabilities{
        .supports_tool_calls = true,
        .is_local = protocol_ && protocol_->serves_local_models()
            && looks_like_loopback_base_url(endpoint_.base_url),
        .supports_parallel_requests = true,
        .supports_mid_turn_compaction = protocol_ && protocol_->supports_mid_turn_compaction(),
        .supports_native_compaction = protocol_ && protocol_->supports_native_compaction(),
    };
}

bool HttpLLMProvider::replays(const ContinuationItem& item, std::string_view model) const noexcept {
    return !protocol_ || item.replays_on(cards_.card_model(model), endpoint_.continuation_service(),
                                         protocol_->accepts_legacy_continuation());
}

bool HttpLLMProvider::replays_reasoning_text(const Message& message,
                                             std::string_view model) const noexcept {
    return !protocol_ || protocol_->replays_reasoning_text(message, cards_.card_model(model));
}

std::size_t HttpLLMProvider::context_chars(const ContinuationItem& item, std::string_view,
                                           bool before_turn) const noexcept {
    return protocol_ ? protocol_->continuation_context_chars(item, before_turn)
                     : item.payload.size();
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
    cards_.project(effective, model);
    apply_configured_effort(effective);

    auto items = protocol_->conversation_control_items(effective);
    for (auto& item : items) {
        stamp_continuation_origin(item, model, endpoint_.continuation_service());
    }
    return items;
}

// ---------------------------------------------------------------------------
// Reads made outside a model request
// ---------------------------------------------------------------------------

void HttpLLMProvider::prepare_account() const {
    if (!protocol_ || !protocol_->account_pending()) return;
    const std::atomic_bool never_cancelled{false};
    // Under the network policy, like the requests a stream's protocol makes.
    transport::ProviderEgress egress(endpoint_.provider_name, endpoint_.base_url, std::string{}, never_cancelled);
    if (egress.refusal()) return;
    const core::auth::AuthInfo auth = endpoint_.credentials ? endpoint_.credentials->get_auth() : core::auth::AuthInfo{};
    protocol_->prepare_account(endpoint_.base_url, auth, {},
                               [&egress](const protocols::ProtocolRequest& request) {
                                   return egress.perform(request);
                               });
}

std::optional<HttpLLMProvider::OutOfBandRead> HttpLLMProvider::out_of_band_read() const {
    std::lock_guard lock(state_mutex_);
    if (!protocol_ || !endpoint_.credentials) return std::nullopt;
    return OutOfBandRead{
        .protocol = protocol_->clone(),
        .credentials = endpoint_.credentials,
        .base_url = endpoint_.base_url,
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
        const std::string resolved = model.empty() ? cards_.default_model() : std::string(model);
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

// ---------------------------------------------------------------------------
// Conversation lifecycle
// ---------------------------------------------------------------------------

std::shared_ptr<LLMProvider> HttpLLMProvider::fork_for_parallel_request() const {
    std::lock_guard lock(state_mutex_);
    if (!protocol_) return {};
    auto fork = std::make_shared<HttpLLMProvider>(
        endpoint_.base_url,
        endpoint_.credentials,
        endpoint_.default_model,
        protocol_->clone(),
        endpoint_.api_type,
        endpoint_.provider_name,
        endpoint_.client_identity_source,
        endpoint_.catalog_selector,
        endpoint_.service_id,
        endpoint_.transport,
        endpoint_.context_window_limit);
    fork->share_configured_effort(*this);
    return fork;
}

void HttpLLMProvider::reset_conversation_state() {
    if (protocol_) {
        protocol_->reset_state();
    }
    websocket_.reset();
}

void HttpLLMProvider::cancel() {
    // Tell the endpoint to stop the response it is serving before the request
    // is torn down: codex-rs sends a response.interrupt frame and waits for
    // the acknowledgement. The frame goes out first, so the endpoint hears it
    // even though the request is about to end.
    if (protocol_) {
        if (const auto response_id = interrupts_.claim()) {
            send_interrupt(*protocol_, websocket_, *response_id);
        }
    }
    cancel_requested_.store(true, std::memory_order_release);
}

void HttpLLMProvider::end_response_early() {
    interrupts_.want_early_end();
    if (const auto response_id = interrupts_.claim_early_end()) {
        send_interrupt(*protocol_, websocket_, *response_id);
    }
}

// ---------------------------------------------------------------------------
// Streaming
// ---------------------------------------------------------------------------

ChatRequest HttpLLMProvider::fit_to_endpoint(ChatRequest request) const {
    if (request.model.empty()) request.model = cards_.default_model();

    const std::string model = request_model(request);
    const std::string service = endpoint_.continuation_service();
    const bool legacy = protocol_->accepts_legacy_continuation();
    for (auto& message : request.messages) {
        std::erase_if(message.continuation_items, [&](const auto& item) {
            return !item.replays_on(model, service, legacy);
        });
    }
    cards_.project(request, model);
    apply_configured_effort(request);
    // The catalog is loaded by now: where it must confirm the model, send
    // recorded changes only once it does.
    apply_tool_declarations(
        request,
        prompt_cache_profile(model).accepts_tool_changes(
            cards_.declares_tools(model).value_or(false)));

    const auto card = cards_.resolved(model);
    if (!card) return request;
    // Same reasoning as the catalog projection: copy this endpoint's concrete
    // output limit onto the request, so serializers that require or honor
    // max_tokens do not fall back to their generic, often much smaller,
    // default.
    if (!request.max_tokens.has_value() && card->max_output_tokens > 0) {
        request.max_tokens = card->max_output_tokens;
    }
    // Media this model does not accept is degraded to a placeholder instead
    // of being sent.
    if (card->capabilities != 0) {
        // Audio also needs a wire that carries it, and is omitted even from
        // the latest message: an endpoint refuses what it cannot hear.
        if (!card->supports(ModelCapability::AudioInput)
            || !protocol_->audio_input().carries_audio()) {
            omit_audio_inputs(request);
        }
        degrade_historical_media_inputs(
            request,
            {
                .images = !card->supports(ModelCapability::Vision),
                .videos = !card->supports(ModelCapability::VideoInput),
                .audio = false,
            });
    }
    return request;
}

std::function<void(const StreamChunk&)> HttpLLMProvider::scope_continuations(
    std::function<void(const StreamChunk&)> callback, std::string model) const {
    return [downstream = std::move(callback), service = endpoint_.continuation_service(),
            model = std::move(model)](const StreamChunk& chunk) {
        if (chunk.continuation_items.empty() && !chunk.open_turn_guidance_item) {
            downstream(chunk);
            return;
        }
        auto scoped = chunk;
        for (auto& item : scoped.continuation_items) {
            stamp_continuation_origin(item, model, service);
        }
        if (scoped.open_turn_guidance_item) {
            stamp_continuation_origin(*scoped.open_turn_guidance_item, model, service);
        }
        downstream(scoped);
    };
}

void HttpLLMProvider::stream_response(const ChatRequest&                      request,
                                      std::function<void(const StreamChunk&)> callback) {
    cancel_requested_.store(false, std::memory_order_release);
    interrupts_.begin_request();

    // The callback may release the provider's last owner; the stream keeps it
    // alive until it has returned.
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
    transport::ProviderEgress egress(endpoint_.provider_name, endpoint_.base_url, request.session_id, cancel_requested_);
    if (const auto& refusal = egress.refusal()) {
        callback(StreamChunk::make_error("\n[" + *refusal + "]"));
        callback(StreamChunk::make_final());
        return;
    }

    WireRequest wire;
    try {
        ChatRequest fitted = fit_to_endpoint(request);
        if (const auto errors = validate_request(fitted); !errors.empty()) {
            callback(StreamChunk::make_error(std::format(
                "\n[Request validation error: {}]",
                errors | std::views::join_with(std::string_view("; "))
                    | std::ranges::to<std::string>())));
            return;
        }
        // The provider owns the transport: a request a protocol needs is
        // performed here, under the same decision as the chat request.
        const protocols::ProtocolRequester requester =
            [&egress](const protocols::ProtocolRequest& protocol_request) {
                return egress.perform(protocol_request);
            };
        wire = prepare_wire_request(std::move(fitted), endpoint_, *protocol_, cancel_requested_,
                                    requester);
        if (cancel_requested_.load(std::memory_order_acquire)) {
            callback(StreamChunk::make_final());
            return;
        }
        std::lock_guard lock(state_mutex_);
        last_model_ = wire.request.model;
    } catch (const core::auth::ReauthenticationRequired& error) {
        core::logging::warn(
            "[HTTP] OAuth session for '{}' requires sign-in: {}",
            error.provider_id(),
            error.what());
        callback(reauthentication_chunk(error, /*retry_safe=*/true));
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

    // Scoped before the call: the wire request moves into it.
    auto scoped = scope_continuations(std::move(callback), wire.request.model);
    stream_exchange(
        StreamExchangeContext{
            .endpoint = endpoint_,
            .websocket = websocket_,
            .egress = egress,
            .interrupts = interrupts_,
            .cancelled = cancel_requested_,
            .report_usage = [this](const TokenUsage& usage) { set_last_usage(usage); },
            .report_rate_limit = [this](const protocols::RateLimitInfo& info) {
                set_last_rate_limit_info(info);
            },
            .continue_open_turns = request.continue_open_turns,
        },
        std::move(wire), std::move(scoped));
}

} // namespace core::llm
