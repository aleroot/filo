#pragma once

/**
 * @file HttpLLMProvider.hpp
 * @brief Protocol-driven HTTP LLM provider.
 *
 * HttpLLMProvider is a single `LLMProvider` implementation that can drive
 * **any** HTTP-based LLM API by delegating all wire-format concerns to an
 * `ApiProtocolBase` instance.
 *
 *
 * ## Usage from C++
 *
 * @code{.cpp}
 * #include "core/llm/HttpLLMProvider.hpp"
 * #include "core/llm/protocols/OpenAIProtocol.hpp"
 * #include "core/auth/ApiKeyCredentialSource.hpp"
 *
 * auto creds    = core::auth::ApiKeyCredentialSource::as_bearer("sk-...");
 * auto protocol = std::make_unique<core::llm::protocols::OpenAIProtocol>();
 * auto provider = std::make_shared<core::llm::HttpLLMProvider>(
 *     "https://api.groq.com/openai/v1",
 *     std::move(creds),
 *     "llama-3.3-70b-versatile",
 *     std::move(protocol));
 * @endcode
 */

#include "LLMProvider.hpp"
#include "ModelCatalogDiscovery.hpp"
#include "ModelCatalogSelector.hpp"
#include "ModelMetadata.hpp"
#include "ModelRegistry.hpp"
#include "protocols/ApiProtocol.hpp"
#include "transport/StreamResilience.hpp"
#include "../config/ConfigManager.hpp"
#include "../auth/ICredentialSource.hpp"
#include <atomic>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace core::llm {

namespace transport {
class CurlWebSocketTransport;
}

using HttpStreamTransportOptions = transport::HttpStreamResiliencePolicy;

/**
 * @brief Generic HTTP LLM provider driven by an ApiProtocolBase.
 *
 * `stream_response()` follows the same pattern as all built-in providers:
 *   1. Clone the protocol to get a fresh, stateful parsing session.
 *   2. Resolve auth credentials from the ICredentialSource.
 *   3. Let the protocol prepare request-level defaults/continuation.
 *   4. Serialise the request via the protocol.
 *   5. POST to the endpoint URL returned by the protocol.
 *   6. Split the response stream on the protocol's event delimiter.
 *   7. Call `parse_event()` for each event, forwarding chunks and signals.
 *   8. Call `set_last_usage()` when usage data is reported.
 *   9. Emit `make_final()` on `done` or at the end of the HTTP response.
 *
 * @note For Gemini, AuthInfo::query_params are appended to the URL as
 *       `?key=…` query parameters.
 */
class HttpLLMProvider : public LLMProvider,
                        public ModelCatalogDiscoverable,
                        public std::enable_shared_from_this<HttpLLMProvider> {
public:
    /**
     * @param base_url       Root URL for this endpoint, e.g.
     *                       `"https://api.groq.com/openai/v1"`.
     *                       Must not have a trailing slash.
     * @param cred_source    Credential source (API key, OAuth, or null-auth).
     *                       `get_auth()` is called once per stream invocation
     *                       so token refresh happens transparently.
     * @param default_model  Model used when `ChatRequest::model` is empty.
     * @param protocol       Wire-protocol implementation.  Cloned once per
     *                       `stream_response()` call to isolate per-session state.
     * @param context_window_limit  Configured working limit for the context
     *                       window. It replaces the window the model card
     *                       publishes and is capped by the ceiling that card
     *                       publishes (codex-rs `with_config_overrides`).
     *                       Unset: the model card decides.
     */
    HttpLLMProvider(std::string                                    base_url,
                    std::shared_ptr<core::auth::ICredentialSource> cred_source,
                    std::string                                    default_model,
                    std::unique_ptr<protocols::ApiProtocolBase>    protocol,
                    core::config::ApiType                          api_type = core::config::ApiType::Unknown,
                    std::string                                    provider_name = {},
                    std::shared_ptr<IProviderClientIdentitySource>  client_identity_source = {},
                    std::shared_ptr<const IModelCatalogSelector>    model_catalog_selector = {},
                    std::string                                    service_id = {},
                    HttpStreamTransportOptions                     transport_options = {},
                    std::optional<int32_t>                         context_window_limit = {},
                    std::string                                    configured_effort = {});
    ~HttpLLMProvider() override;

    void stream_response(const ChatRequest&                    request,
                         std::function<void(const StreamChunk&)> callback) override;
    void cancel() override;
    [[nodiscard]] std::string get_last_model() const override;
    /// What the endpoint answered to the interrupt that asked it to stop the
    /// response it was serving.
    [[nodiscard]] protocols::InterruptOutcome interrupt_outcome() const noexcept;

    [[nodiscard]] ProviderCapabilities capabilities() const override;
    [[nodiscard]] std::vector<ContinuationItem>
    conversation_control_items(const ChatRequest& request) const override;
    [[nodiscard]] std::shared_ptr<LLMProvider> fork_for_parallel_request() const override;
    [[nodiscard]] std::optional<ProviderMetadata> metadata() const override;

    /**
     * @brief Return whether synthetic token-cost estimation should run.
     *
     * OAuth-backed providers (subscription plans) return false so we don't
     * display misleading per-token USD totals in session reports.
     */
    [[nodiscard]] bool should_estimate_cost() const override;
    [[nodiscard]] ReasoningCapabilities reasoning_capabilities(
        std::string_view model) const noexcept override;
    [[nodiscard]] std::string configured_effort() const override;
    void set_configured_effort(std::string_view effort) override;
    [[nodiscard]] std::string catalog_default_effort(
        std::string_view model) const noexcept override;
    /// The wire protocol's advisor capability, when it has one.
    [[nodiscard]] std::shared_ptr<const IAdvisorSupport>
    advisor_support() const override;
    /// The wire protocol's usage-limit resets, reading this provider's
    /// credentials when a request is made.
    [[nodiscard]] std::shared_ptr<IUsageResets> usage_resets() const override;
    /// The protocol's profile, except that a loopback endpoint (Ollama,
    /// LM Studio, a llama.cpp server) bills no cache whatever it speaks.
    [[nodiscard]] PromptCacheProfile prompt_cache_profile(
        std::string_view model) const noexcept override;
    void reset_conversation_state() override;

    /**
     * @brief Return the maximum context size for the default model.
     *        Recognizes common models and their context window sizes.
     */
    [[nodiscard]] int max_context_size() const noexcept override;
    /// The window of @p model as this endpoint serves it.
    [[nodiscard]] int max_context_size_for(std::string_view model) const noexcept override;
    [[nodiscard]] bool replays(
        const ContinuationItem& item, std::string_view model) const noexcept override;
    /// The wire's own rules (ApiProtocol::continuation_context_chars).
    [[nodiscard]] std::size_t context_chars(
        const ContinuationItem& item, std::string_view model, bool before_turn) const noexcept override;
    /// The catalog's share for @p model, else the wire's default.
    [[nodiscard]] int usable_context_percent(std::string_view model) const noexcept override;
    [[nodiscard]] std::optional<int> auto_compaction_limit(std::string_view model) const noexcept override;
    void prepare_model_metadata(std::string_view model) const override;
    [[nodiscard]] std::optional<ModelInfo> catalog_card(std::string_view model) const override;

    /**
     * @brief Get API-first model information with registry fallback.
     * @return Resolved ModelInfo, or nullopt when neither tier knows the model.
     */
    [[nodiscard]] std::optional<ModelInfo> get_model_info() const;

    /**
     * @brief Validate request parameters against model constraints.
     * 
     * Checks:
     * - max_tokens is within model limits
     * - temperature is within valid range
     * - model supports requested features (tools, JSON mode, etc.)
     * 
     * @param request The chat request to validate
     * @return Empty vector if valid, list of error messages if invalid
     */
    [[nodiscard]] std::vector<std::string> validate_request(const ChatRequest& request) const;

    /**
     * @brief Check if the default model supports a specific capability.
     */
    [[nodiscard]] bool supports(ModelCapability cap) const;

    /**
     * @brief Estimate cost for a request.
     * @return Cost in USD, or -1.0 if model not in registry.
     */
    [[nodiscard]] double estimate_cost(int input_tokens, int output_tokens) const;

    /**
     * @brief Start model discovery on a detached background worker.
     */
    void discover_models(
        const ModelCatalogDiscoveryOptions& options = {}) const override;

protected:
    /// Asks the wire protocol for an out-of-band quota reading, signed with
    /// this provider's credentials.
    protocols::QuotaReading read_rate_limit(std::string_view model,
                                            protocols::RateLimitInfo& info) override;
    /// Live endpoint metadata only; lets provider policy distinguish a serving
    /// limit from conservative registry defaults without initiating discovery.
    [[nodiscard]] std::optional<ModelInfo> provider_model_info(std::string_view model) const;
    /// Makes this fork read (and follow) the configured effort of the
    /// provider it was made from.
    void share_configured_effort(const HttpLLMProvider& origin);

private:
    [[nodiscard]] std::string_view catalog_id() const noexcept;
    /// A private protocol clone with this provider's credentials and endpoint,
    /// snapshotted under the state lock for reads made outside a model request
    /// (usage resets, quota refresh). Nullopt when the provider is not wired.
    struct OutOfBandRead {
        std::shared_ptr<protocols::ApiProtocolBase> protocol;
        std::shared_ptr<core::auth::ICredentialSource> credentials;
        std::string base_url;
    };
    [[nodiscard]] std::optional<OutOfBandRead> out_of_band_read() const;
    /// resolve_model_metadata against this endpoint's catalog. A model that
    /// neither it nor the registry knows takes the catalog's default card
    /// when the protocol asks for it (unknown_models_use_default_card).
    [[nodiscard]] ResolvedModelMetadata catalog_metadata(
        std::string_view model, std::shared_ptr<const ModelInfo> registry_model) const;

    [[nodiscard]] std::string resolve_default_model() const;
    void ensure_model_metadata(std::string_view model) const;
    /// The protocol's start-up reads of the account (ApiProtocolBase::prepare_account).
    void prepare_account() const;
    [[nodiscard]] std::optional<ModelInfo> resolved_model_info(
        std::string_view model) const;
    /// The model card as this endpoint serves it: the catalog's, narrowed to
    /// the configured working limit and to the ceiling the card publishes.
    [[nodiscard]] std::optional<ModelInfo> effective_model_info(
        std::optional<ModelInfo> info) const;
    [[nodiscard]] std::optional<ModelReasoningProfile> resolved_reasoning_profile(
        std::string_view model) const;
    /// The model a request is served by: the one it names, else the
    /// endpoint's default, in the form the catalog is keyed by.
    [[nodiscard]] std::string request_model(const ChatRequest& request) const;
    /// @p model (else the configured default) as the catalog keys it.
    [[nodiscard]] std::string card_model(std::string_view model) const;
    /// What this endpoint's catalog says about @p model accepting tool changes
    /// as conversation messages; nullopt when it has no row for the model.
    [[nodiscard]] std::optional<bool> catalog_declares_tools(std::string_view model) const noexcept;
    /// The identity of this provider and endpoint. A continuation item
    /// belongs to it, so another provider or endpoint never replays it.
    [[nodiscard]] std::string continuation_service() const;
    /// Project this endpoint's live catalog onto a request: the fields the
    /// serializers read, and the reasoning profile they resolve the effort
    /// with. Shared by the request path and the control-item path so both
    /// see exactly the same metadata.
    void project_live_catalog(ChatRequest& request, std::string_view model) const;
    /// The one place the provider-configured effort (`reasoning_effort`) is
    /// applied: it stands in for an unset session effort on every outbound
    /// request, whatever the wire protocol. Protocols then shape it like any
    /// session effort and fall back to their vendor/catalog default only when
    /// neither is set. Uniform order: session -> config -> vendor default.
    /// Structured-output helper calls are exempt so a configured level cannot
    /// force thinking onto their tight token budgets.
    void apply_configured_effort(ChatRequest& request) const;

    struct WebSocketTransportState {
        WebSocketTransportState();
        ~WebSocketTransportState();

        WebSocketTransportState(const WebSocketTransportState&) = delete;
        WebSocketTransportState& operator=(const WebSocketTransportState&) = delete;

        [[nodiscard]] bool available() const noexcept;
        void disable() noexcept;
        void reset();

        std::unique_ptr<transport::CurlWebSocketTransport> client;
        std::atomic_bool enabled{true};
    };

    std::string                                    base_url_;
    std::shared_ptr<core::auth::ICredentialSource> cred_source_;
    std::string                                    default_model_;
    mutable std::mutex                             state_mutex_;
    std::string                                    last_model_;
    /// The response the endpoint is serving for this provider's stream. The
    /// endpoint can be asked to stop it by name.
    std::string                                    in_flight_response_id_;
    /// The response this provider already asked the endpoint to stop.
    std::string                                    interrupted_response_id_;
    /// What the endpoint answered to that request.
    protocols::InterruptOutcome                     interrupt_outcome_ =
        protocols::InterruptOutcome::None;
    std::unique_ptr<protocols::ApiProtocolBase>    protocol_;
    core::config::ApiType                          api_type_;
    std::string                                    provider_name_;
    std::string                                    service_id_;
    std::shared_ptr<IProviderClientIdentitySource>  client_identity_source_;
    std::shared_ptr<const IModelCatalogSelector>    model_catalog_selector_;
    HttpStreamTransportOptions                      transport_options_;
    std::optional<int32_t>                          context_window_limit_;
    /// Provider-configured effort, applied when the session names none.
    /// Shared with every fork, so set_configured_effort reaches them all.
    struct ConfiguredEffort {
        std::mutex mutex;
        std::string level;
    };
    std::shared_ptr<ConfiguredEffort>              configured_effort_;
    WebSocketTransportState                        websocket_;
    std::atomic_bool                               cancel_requested_{false};
};

} // namespace core::llm
