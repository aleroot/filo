#pragma once

#include "ApiProtocol.hpp"
#include "../ConversationDigest.hpp"
#include <chrono>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <unordered_map>

namespace core::llm::codex {
class IUsageSource;
}

namespace core::llm {
struct ModelInfo;
class IProviderClientIdentitySource;
}

namespace core::llm::protocols {

/// The Responses `service_tier` that means fast mode on every endpoint that
/// has one (OpenAI, Codex, xAI).
inline constexpr std::string_view kFastServiceTier = "priority";

/**
 * @brief OpenAI Responses API wire protocol.
 *
 * Request shape:
 *   POST {base_url}/responses
 *
 * Stream shape:
 *   SSE events such as:
 *   - response.output_text.delta
 *   - response.output_item.done
 *   - response.completed
 */
class OpenAIResponsesProtocol : public ApiProtocolBase {
public:
    /// @p cache_lifetime is set for an endpoint that accepts
    /// `prompt_cache_options` (the official OpenAI API): the lifetime to ask
    /// for on the models that let the request choose one.
    explicit OpenAIResponsesProtocol(bool include_reasoning_encrypted = false,
                                     std::string default_service_tier = {},
                                     std::optional<PromptCacheTtl> cache_lifetime = std::nullopt)
        : include_reasoning_encrypted_(include_reasoning_encrypted)
        , default_service_tier_(std::move(default_service_tier))
        , cache_lifetime_(cache_lifetime) {}

    [[nodiscard]] std::string serialize(const ChatRequest& req) const override;
    [[nodiscard]] AudioInputPolicy audio_input() const noexcept override;
    [[nodiscard]] cpr::Header build_headers(const core::auth::AuthInfo& auth) const override;
    [[nodiscard]] std::string build_url(std::string_view base_url,
                                        std::string_view model) const override;

    void prepare_request(ChatRequest& request) override;
    /// Retries once per refused value with an effort the endpoint accepts,
    /// and remembers the substitute for the model.
    [[nodiscard]] bool rebuilds_after_rejection(const HttpResponse& response) override;
    void reset_state() override;
    void reset_attempt_state() override;

    [[nodiscard]] std::string_view event_delimiter() const noexcept override { return "\n\n"; }
    [[nodiscard]] bool requires_terminal_event() const noexcept override { return true; }
    [[nodiscard]] bool uses_provider_reasoning_catalog() const noexcept override { return true; }
    [[nodiscard]] ParseResult parse_event(std::string_view raw_event) override;
    [[nodiscard]] std::string_view name() const noexcept override { return "openai_responses"; }
    /// `call_id` is limited to 64 characters.
    [[nodiscard]] ToolIdFormat tool_id_format() const noexcept override {
        return {.max_length = 64};
    }
    [[nodiscard]] ReasoningCapabilities reasoning_capabilities(
        std::string_view model) const noexcept override;
    /// Documented when the endpoint and @p model let the request choose the
    /// lifetime: 30 minutes, or 12 hours when asked for.
    [[nodiscard]] PromptCacheProfile prompt_cache_profile(std::string_view model) const noexcept override;

    void on_response(const HttpResponse& response) override;
    void observe_response_headers(const cpr::Header& headers,
                                  const ChatRequest& request) override;
    [[nodiscard]] bool is_retryable(
        const HttpResponse& response) const noexcept override;
    [[nodiscard]] RateLimitInfo last_rate_limit() const noexcept override { return last_rate_limit_; }
    [[nodiscard]] const std::string& last_response_id() const noexcept { return last_response_id_; }

    [[nodiscard]] std::unique_ptr<ApiProtocolBase> clone() const override {
        auto cloned = std::make_unique<OpenAIResponsesProtocol>(
            include_reasoning_encrypted_, default_service_tier_, cache_lifetime_);
        share_continuity_state_with(*cloned);
        return cloned;
    }

protected:
    [[nodiscard]] virtual bool preserves_output_messages() const noexcept { return true; }

    /// How a failed response is classified, and when the request may run again.
    ///
    /// A provider names the class it failed with, and only the classes a
    /// retry cannot fix are terminal. codex-rs states the classes for the
    /// ChatGPT backend (codex-api/src/sse/responses_error.rs); the generic
    /// Responses API keeps to the classes it knows.
    struct FailureVerdict {
        bool retryable = false;
        /// Seconds the server asks the client to wait, when it says so.
        std::optional<int32_t> retry_after_seconds = {};
    };

    /// Classify a failure event by its error class.
    ///
    /// @param code    The error class the event names.
    /// @param message The error message, which may state when to come back.
    /// @param advice  The headers the event carries, which may state it too.
    [[nodiscard]] virtual FailureVerdict classify_failure(
        std::string_view code,
        std::string_view message,
        const cpr::Header& advice) const;

    /// Whether an `error` event ends the stream. The generic Responses API
    /// sends one only to fail the response.
    ///
    /// @param code               The error class the event names.
    /// @param wraps_http_failure The event wraps an HTTP failure status.
    [[nodiscard]] virtual bool error_event_fails_stream(
        std::string_view /*code*/, bool /*wraps_http_failure*/) const {
        return true;
    }
    /// Defines how a Responses API implementation carries conversation context.
    /// The default replays the complete conversation in `input`: Filo sends
    /// `store:false`, so a response cannot be addressed by previous_response_id
    /// afterwards, and any provider may have served the turns in between.
    /// A stateful implementation continues a stored response and must then
    /// send only the messages after it (see DashScopeResponsesProtocol);
    /// prepare_request chains only while the conversation still extends the
    /// request that produced the stored response.
    enum class ConversationContextStrategy {
        StatefulPreviousResponse,
        ReplayInput,
        /// ReplayInput that keeps a previous_response_id the caller set: an
        /// API gateway client continuing a response it stored itself.
        CallerChain,
    };

    [[nodiscard]] virtual ConversationContextStrategy conversation_context_strategy()
        const noexcept {
        return ConversationContextStrategy::CallerChain;
    }

    /// Whether a replay carries system messages inside `input` instead of the
    /// top-level `instructions` field.
    [[nodiscard]] virtual bool replay_system_messages_in_input() const noexcept {
        return false;
    }

    /// Whether a custom (freeform) tool call is replayed as a
    /// `custom_tool_call` item. OpenAI's backends define them; a
    /// Responses-compatible endpoint of another vendor gets a function call
    /// (xAI refuses the item: "missing field `id`").
    [[nodiscard]] virtual bool replays_custom_tool_calls() const noexcept { return false; }

    /// Whether @p request's system prompt opens `input` as one developer
    /// message instead of riding in `instructions`: a replayed request for a
    /// model that never caches `instructions` (ModelWireConstraints::
    /// instructions_uncached). A continued response keeps `instructions`,
    /// which a stored response does not carry over.
    [[nodiscard]] bool instructions_open_input(const ChatRequest& request) const;

    /// `service_tier` to send, empty to omit: the fast tier for a fast
    /// request, else the request's, else the endpoint's configured tier.
    [[nodiscard]] virtual std::string request_service_tier(const ChatRequest& request) const {
        return wire_service_tier(request);
    }

public:
    /// Fast mode is the `priority` tier (OpenAI calls it Fast, xAI Priority
    /// Processing, Codex `priority` = Fast). A tier that already means fast
    /// (a configured `priority`) is the request's default speed.
    [[nodiscard]] Speed default_speed(const ChatRequest& request) const override;
    /// A generic Responses endpoint has no known fast tier; the official API,
    /// Codex and xAI override this.
    [[nodiscard]] FastModeSupport fast_mode_support(const ChatRequest& request,
                                                    std::string_view base_url) const override;
    /// An HTTP 400/403/404 that names `service_tier`.
    [[nodiscard]] std::optional<FastModeRejection> fast_mode_rejection(
        const HttpResponse& response) const override;

protected:
    /// The `service_tier` written for @p request: its settled speed decides
    /// between the fast tier and the configured one.
    [[nodiscard]] std::string wire_service_tier(const ChatRequest& request) const;
    /// Whether a response's `service_tier` names the tier that served it.
    [[nodiscard]] virtual bool reports_served_tier() const noexcept { return true; }

    /// The reasoning controls a request resolves to: what the model accepts
    /// and the effort to send. The wire value is resolved once, so the
    /// request parameter and a durable effort update always agree.
    struct ResolvedReasoning {
        ReasoningCapabilities capabilities;
        std::string effort;
        /// The request runs the model's persistent mode (kPersistentEffort)
        /// the way persistent_reasoning_wire() says; `effort` is what that
        /// wire sends as reasoning.effort.
        bool persistent = false;
    };

    /// How this endpoint runs the `persistent` selection.
    enum class PersistentReasoningWire {
        /// Not offered here: the model's default effort runs instead.
        Unsupported,
        /// The public API: reasoning.experimental.persistent.deadline with the
        /// hosted `clock` tool, and no effort.
        ExperimentalDeadline,
        /// The ChatGPT backend: effort `disabled` and the catalog's developer
        /// guidance in the conversation (codex-rs ReasoningEffort::Persistent).
        DisabledEffort,
    };
    [[nodiscard]] virtual PersistentReasoningWire persistent_reasoning_wire() const noexcept {
        return PersistentReasoningWire::Unsupported;
    }

    /// Resolve the reasoning controls for a request. `effort_override` is the
    /// provider's own forced value, which the catalog never narrows.
    [[nodiscard]] ResolvedReasoning resolve_request_reasoning(
        const ChatRequest& request,
        std::optional<std::string_view> effort_override = std::nullopt) const;

    struct SerializationOptions {
        bool include_store = true;
        bool include_prompt_cache_key = true;
        bool include_response_include = true;
        // Codex asks for a summary whenever its catalog says the model takes one.
        bool include_reasoning_summary = false;
        std::string reasoning_summary = "auto";
        // `stream_options.reasoning_summary_delivery`, sent with a summary
        // when set.
        std::string_view reasoning_summary_delivery;
        // Codex sends its catalog's `default_verbosity` as `text.verbosity`.
        bool include_catalog_verbosity = false;
        bool include_sampling_controls = true;
        bool tools_in_input = false;
        // xAI rejects `tool_choice` on a request that declares no tools (400
        // "A tool_choice was set on the request but no tools were specified").
        bool tool_choice_requires_tools = false;
        std::optional<std::string_view> reasoning_effort_override;
        std::span<const std::string_view> hosted_tool_types;
    };

    struct SharedState {
        struct SessionState {
            std::string previous_response_id;
            std::string prompt_cache_key;
            /// The request previous_response_id answered: its model, the
            /// conversation it carried and the reply. A later request
            /// continues it only while it extends that conversation by
            /// exactly that reply.
            std::string previous_model;
            conversation::Anchor previous_anchor;
            std::uint64_t previous_reply = 0;
        };

        std::mutex  mutex;
        std::unordered_map<std::string, SessionState> sessions;

        /// Efforts this endpoint refused, per model, and what replaced them
        /// (empty: no effort). A fact about the endpoint, so it outlives the
        /// conversation state reset_state() clears.
        struct EffortSubstitutes {
            std::mutex mutex;
            std::map<std::pair<std::string, std::string>, std::string, std::less<>> by_model_effort;
        } effort_substitutes;
    };

    void share_continuity_state_with(OpenAIResponsesProtocol& cloned) const {
        cloned.shared_state_ = shared_state_;
        cloned.active_conversation_ = active_conversation_;
    }

    [[nodiscard]] std::string serialize_with_input_items(
        const ChatRequest& request,
        const std::vector<std::string>& input_items,
        std::optional<std::string_view> previous_response_id_override = std::nullopt) const;
    [[nodiscard]] std::string serialize_with_input_items(
        const ChatRequest& request,
        const std::vector<std::string>& input_items,
        std::optional<std::string_view> previous_response_id_override,
        const SerializationOptions& options) const;
    [[nodiscard]] std::string serialize_with_options(
        const ChatRequest& request,
        const SerializationOptions& options) const;
    bool include_reasoning_encrypted_ = false;
    std::string default_service_tier_;
    std::optional<PromptCacheTtl> cache_lifetime_;
    std::shared_ptr<SharedState> shared_state_ = std::make_shared<SharedState>();

private:
    [[nodiscard]] ParseResult decode(std::string_view raw_event);
    /// @p effort after the substitutes this endpoint asked for on @p model.
    [[nodiscard]] std::string accepted_effort(std::string_view model, std::string effort) const;

    std::string active_conversation_;
    /// The model and reasoning effort of the last body serialized: what a
    /// rejection refers to. A record of the wire, so serializing writes it.
    mutable std::string effort_model_;
    mutable std::string effort_sent_;
    /// The catalog's content-filter guidance for the request last serialized
    /// (ChatRequest::catalog_content_filter_guidance); empty: the bundled text.
    mutable std::string content_filter_guidance_;
    /// What this clone's request carried and what came back, committed with
    /// its response id.
    std::string request_model_;
    conversation::Anchor request_anchor_;
    Message reply_{.role = "assistant"};
    bool saw_text_delta_ = false;
    bool stream_retry_vetoed_ = false;
    std::string in_progress_response_id_;
    std::string last_response_id_;
    RateLimitInfo last_rate_limit_;
};

/// OpenAI's own Responses backends: the API and the ChatGPT backend the Codex
/// client talks to. They name the class a response failed with, as codex-rs
/// reads them (codex-api/src/sse/responses_error.rs), so a class they do not
/// know is transient and an `error` event of a class nobody recognizes is
/// only a notification.
class OfficialOpenAIResponsesProtocol : public OpenAIResponsesProtocol {
public:
    using OpenAIResponsesProtocol::OpenAIResponsesProtocol;

    [[nodiscard]] std::unique_ptr<ApiProtocolBase> clone() const override {
        auto cloned = std::make_unique<OfficialOpenAIResponsesProtocol>(
            include_reasoning_encrypted_, default_service_tier_, cache_lifetime_);
        share_continuity_state_with(*cloned);
        return cloned;
    }

    /// OpenAI's Responses backends take images and recordings inside a tool
    /// output (codex-rs FunctionCallOutputContentItem). Responses-compatible
    /// endpoints of other vendors keep the base's follow-up user message.
    [[nodiscard]] ToolResultMediaPlacement tool_result_media() const noexcept override {
        return ToolResultMediaPlacement::native;
    }
    [[nodiscard]] bool replays_custom_tool_calls() const noexcept override { return true; }
    /// codex-rs ModelInfo::effective_context_window_percent's default: 95%
    /// of the window is usable, the rest stays headroom.
    [[nodiscard]] int usable_context_percent() const noexcept override { return 95; }
    /// OpenAI's own reasoning and compaction items by their encrypted size,
    /// as codex-rs estimates them (context_manager/history.rs). Reasoning
    /// before the latest user message is dropped by the model and does not
    /// count toward the prompt it reports.
    [[nodiscard]] std::size_t continuation_context_chars(
        const ContinuationItem& item, bool before_turn) const noexcept override;
    /// Priority processing (`service_tier: "priority"`) on OpenAI's own API.
    /// Which models have it is the account's to say: a refusal closes the
    /// gate (fast_mode_rejection).
    [[nodiscard]] FastModeSupport fast_mode_support(const ChatRequest& request,
                                                    std::string_view base_url) const override;

protected:
    /// https://developers.openai.com/api/docs/guides/persistent-reasoning
    [[nodiscard]] PersistentReasoningWire persistent_reasoning_wire() const noexcept override {
        return PersistentReasoningWire::ExperimentalDeadline;
    }
    /// Only the classes a retry cannot fix are terminal; a rate limit states
    /// when to come back, in a header or in the message.
    [[nodiscard]] FailureVerdict classify_failure(
        std::string_view code,
        std::string_view message,
        const cpr::Header& advice) const override;
    /// codex-rs parse_error_event and map_wrapped_websocket_error_event: a
    /// wrapped HTTP failure, an event with no class and every known class
    /// fail the stream; an `error` event of a class nobody recognizes is a
    /// notification the stream continues past.
    [[nodiscard]] bool error_event_fails_stream(
        std::string_view code, bool wraps_http_failure) const override;
};

/// Codex `DEFAULT_STREAM_IDLE_TIMEOUT_MS` is 300s. GPT-5.x reasoning on the
/// ChatGPT subscription backend routinely thinks longer than Filo's generic
/// 120s/240s HTTP watchdog, which would abort a healthy stream.
[[nodiscard]] inline transport::StreamTimeoutPolicy
codex_stream_timeouts() noexcept {
    return {
        .response_start = std::chrono::seconds(300),
        .inactivity = std::chrono::seconds(300),
    };
}

/// Codex `DEFAULT_STREAM_MAX_RETRIES` is 5. Responses `response.failed` can
/// fire after streamed reasoning, so retry even after output — same contract
/// as grok-build, handled by HttpLLMProvider's reset_attempt path.
[[nodiscard]] inline transport::RetryPolicy
codex_stream_retry_policy() noexcept {
    transport::RetryPolicy policy;
    policy.max_retries = 5;
    policy.retry_only_before_output = false;
    return policy;
}

class CodexResponsesProtocol final : public OfficialOpenAIResponsesProtocol {
public:
    /// What a request is for (codex-rs CodexResponsesRequestKind): a turn of
    /// the conversation, the warm-up that opens the socket, or a compaction.
    enum class RequestKind { Turn, Prewarm, Compaction };

    explicit CodexResponsesProtocol(bool include_reasoning_encrypted = true,
                                    std::string default_service_tier = {},
                                    std::shared_ptr<IProviderClientIdentitySource>
                                        client_identity_source = {},
                                    std::shared_ptr<codex::IUsageSource> usage = {});

    [[nodiscard]] transport::StreamTimeoutPolicy stream_timeouts()
        const noexcept override {
        return codex_stream_timeouts();
    }
    [[nodiscard]] transport::RetryPolicy stream_retry_policy()
        const noexcept override {
        return codex_stream_retry_policy();
    }

    [[nodiscard]] cpr::Header build_headers(
        const core::auth::AuthInfo& auth) const override;
    void on_response(const HttpResponse& response) override;
    /// Adds the account's `/wham/usage` reading: workspaces metered by credits
    /// stream no quota headers or windows, only this endpoint reports them.
    void enrich_rate_limit(std::string_view base_url,
                           const cpr::Header& request_headers,
                           const HttpResponse& response) override;
    /// The same reading, before any request.
    [[nodiscard]] QuotaReading refresh_rate_limit(std::string_view base_url,
                                          const cpr::Header& request_headers,
                                          std::string_view model) override;
    /// The ChatGPT account's rate-limit reset credits.
    [[nodiscard]] std::shared_ptr<IUsageResets> usage_resets(
        std::string_view base_url, UsageResetCredentialSource credentials) const override;
    [[nodiscard]] RateLimitInfo last_rate_limit() const noexcept override;
    /// ChatGPT plan limits (`error.type` usage_limit_reached /
    /// usage_not_included) in the official client's wording.
    [[nodiscard]] std::string format_error_message(
        const HttpResponse& response) const override;

    [[nodiscard]] std::string serialize(const ChatRequest& request) const override;
    /// Fills GPT-6.2's bundled Codex deployment (Responses Lite, verbosity,
    /// summary, ultra) before the base adds delegation text.
    void prepare_request(ChatRequest& request) override;
    void prepare_headers(cpr::Header& headers,
                         const ChatRequest& request,
                         std::string_view base_url) override;
    void observe_response_headers(const cpr::Header& headers,
                                  const ChatRequest& request) override;
    /// codex-rs `x-codex-turn-state`: the endpoint names the routing token of
    /// the turn in a metadata event, and the next request of the turn carries
    /// it back.
    void observe_turn_state(const ChatRequest& request,
                            std::string_view turn_state) override;
    [[nodiscard]] bool supports_websocket_transport() const noexcept override { return true; }
    [[nodiscard]] bool supports_mid_turn_compaction() const noexcept override { return true; }
    /// codex-rs remote compaction v2 (core/src/compact_remote_v2*.rs): the
    /// conversation plus a `compaction_trigger` answers with one encrypted
    /// `compaction` item, the ChatGPT backend's own checkpoint.
    [[nodiscard]] bool supports_native_compaction() const noexcept override { return true; }
    /// codex-rs core/src/session/reasoning_effort.rs: a model that accepts
    /// reasoning-effort updates records the change in the conversation as a
    /// `configuration_update` item, so it survives in the history and keeps
    /// the prompt cache intact.
    [[nodiscard]] std::vector<ContinuationItem>
    conversation_control_items(const ChatRequest& request) const override;
    /// Responses Lite models take tool changes as conversation items
    /// (codex-rs incremental_tools); the catalog says which models are Lite.
    [[nodiscard]] PromptCacheProfile prompt_cache_profile(std::string_view model) const noexcept override;
    /// codex-rs codex-api/src/endpoint/responses_websocket.rs: the frame that
    /// asks the endpoint to stop the response it is serving.
    [[nodiscard]] std::optional<std::string>
    interrupt_request(std::string_view response_id) const override;
    [[nodiscard]] bool can_end_response_early(const ChatRequest& request) const override;
    [[nodiscard]] std::string build_websocket_url(std::string_view base_url,
                                                  std::string_view model) const override;
    void prepare_websocket_headers(cpr::Header& headers,
                                   const ChatRequest& request,
                                   std::string_view base_url) override;
    [[nodiscard]] std::string serialize_websocket_request(
        const ChatRequest& request) const override;
    [[nodiscard]] WebSocketRequestFrame initial_websocket_request_frame(
        const ChatRequest& request) const override;
    [[nodiscard]] WebSocketRequestFrame next_websocket_request_frame(
        const ChatRequest& request,
        const WebSocketRequestFrame& completed_frame) const override;
    void abandon_websocket_request(const ChatRequest& request) override;
    [[nodiscard]] ParseResult parse_event(std::string_view raw_event) override;
    [[nodiscard]] std::string websocket_connection_key(
        std::string_view url,
        const cpr::Header& headers,
        const ChatRequest& request) const override;
    void reset_state() override;

    [[nodiscard]] std::unique_ptr<ApiProtocolBase> clone() const override;
    [[nodiscard]] std::unique_ptr<core::llm::ModelCatalogProvider>
    model_catalog(std::string_view provider_name) const override;

protected:
    [[nodiscard]] ConversationContextStrategy conversation_context_strategy()
        const noexcept override {
        // HTTP responses on the ChatGPT backend are not guaranteed to remain
        // addressable by previous_response_id. Replay is the durable fallback;
        // the WebSocket path explicitly opts into incremental continuation.
        return ConversationContextStrategy::ReplayInput;
    }
    [[nodiscard]] bool replay_system_messages_in_input() const noexcept override {
        // The ChatGPT backend answers a top-level `instructions` field with
        // HTTP 400, so the stable prompt travels in `input`.
        return true;
    }
    /// codex-rs tui service_tier_resolution.rs effective_service_tier and
    /// ModelInfo::service_tier_for_request: a tier the live catalog does not
    /// offer for this model is dropped, `default` opts out of the catalog's
    /// default tier, and `flex` is always accepted.
    [[nodiscard]] std::string request_service_tier(const ChatRequest& request) const override;

public:
    /// Fast is the catalog's `priority` tier; a model whose catalog entry does
    /// not list it has no fast mode, and one with no catalog may.
    [[nodiscard]] FastModeSupport fast_mode_support(const ChatRequest& request,
                                                    std::string_view base_url) const override;
    /// A catalog whose default tier is `priority` starts the model fast.
    [[nodiscard]] Speed default_speed(const ChatRequest& request) const override;

protected:
    /// The ChatGPT backend echoes the tier it was asked for, not the one
    /// that served (codex-rs reads no tier from a response), so only what was
    /// sent is known.
    [[nodiscard]] bool reports_served_tier() const noexcept override { return false; }
    /// codex-rs ModelInfo::resolve_reasoning_effort: `persistent` is sent as
    /// effort `disabled`, with the catalog's developer guidance.
    [[nodiscard]] PersistentReasoningWire persistent_reasoning_wire() const noexcept override {
        return PersistentReasoningWire::DisabledEffort;
    }

private:
    class RateLimitState;

    /// When a persistent turn's budget started, and when it last renewed
    /// (codex-rs time_reminder.rs PersistentRenewal).
    struct PersistentTurnClock {
        std::chrono::system_clock::time_point started;
        std::chrono::system_clock::time_point anchor;
        bool renewed = false;
    };
    struct PersistentTurns {
        std::mutex mutex;
        std::unordered_map<std::string, PersistentTurnClock> by_turn;
    };
    /// The developer messages a persistent request records in the
    /// conversation, or the ones that retire them.
    [[nodiscard]] std::vector<ContinuationItem> persistent_control_items(
        const ChatRequest& request, bool persistent) const;

    struct TransportState {
        struct LastWebSocketRequest {
            std::string response_id;
            std::string request_signature;
            std::vector<std::string> request_input_items;
            std::vector<std::string> response_items_added;
            bool from_prewarm = false;
        };

        struct PendingWebSocketRequest {
            std::string request_signature;
            std::vector<std::string> request_input_items;
            bool prewarm = false;
        };

        std::mutex mutex;
        std::string installation_id;
        std::unordered_map<std::string, std::string> turn_states;
        std::unordered_map<std::string, LastWebSocketRequest> last_ws_requests;
        std::unordered_map<std::string, PendingWebSocketRequest> pending_ws_requests;
    };

    [[nodiscard]] std::string installation_id() const;
    /// Keeps the routing token of a turn, so the next request of the same
    /// turn carries it back.
    void remember_turn_state(const ChatRequest& request, std::string_view turn_state);
    /// The request body without the client metadata: the model's controls and
    /// the given input items. The shape of a request, free of the fields that
    /// name the turn it belongs to.
    [[nodiscard]] std::string codex_request_body(
        const ChatRequest& request,
        const std::vector<std::string>& input_items,
        std::optional<std::string_view> previous_response_id_override = std::nullopt) const;
    /// The client metadata member codex-rs sends: the conversation the
    /// request belongs to, the worker that sent it, the thread that spawned
    /// it and the turn it serves.
    [[nodiscard]] std::string client_metadata_member(
        const ChatRequest& request,
        bool websocket,
        RequestKind request_kind) const;
    /// What the turn is, for the backend (codex-rs
    /// CodexTurnMetadataPayload): the conversation, the turn and the tree it
    /// belongs to.
    [[nodiscard]] std::string turn_metadata(
        const ChatRequest& request,
        RequestKind request_kind) const;
    [[nodiscard]] std::string serialize_codex_with_input_items(
        const ChatRequest& request,
        const std::vector<std::string>& input_items,
        std::optional<std::string_view> previous_response_id_override = std::nullopt,
        bool websocket = false,
        RequestKind request_kind = RequestKind::Turn) const;
    [[nodiscard]] std::string serialize_websocket_prewarm_request(
        const ChatRequest& request) const;
    [[nodiscard]] std::string serialize_websocket_request_impl(
        const ChatRequest& request,
        bool prewarm) const;

    std::shared_ptr<IProviderClientIdentitySource> client_identity_source_;
    std::shared_ptr<codex::IUsageSource> usage_;
    std::shared_ptr<TransportState> transport_state_ = std::make_shared<TransportState>();
    std::shared_ptr<RateLimitState> rate_limit_state_;
    std::shared_ptr<PersistentTurns> persistent_turns_ = std::make_shared<PersistentTurns>();
    mutable std::vector<std::string> active_response_items_;
    mutable std::string active_continuation_;
};

/// The service tier the ChatGPT Codex backend would receive for a request to
/// @p model: the configured tier, checked against the tiers the model's live
/// catalog @p card (or its bundled deployment when null) offers, exactly as
/// CodexResponsesProtocol::request_service_tier chooses it. Empty = Standard.
[[nodiscard]] std::string codex_service_tier(std::string_view model,
                                             std::string_view configured_tier,
                                             const ModelInfo* card);

} // namespace core::llm::protocols
