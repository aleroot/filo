#pragma once

/**
 * @file ApiProtocol.hpp
 * @brief Abstract LLM API wire-protocol interface.
 *
 * ## Architecture
 *
 * A *provider* is a named endpoint + credentials + default model.  A *protocol*
 * is the HTTP wire format that endpoint speaks.  Separating the two means:
 *
 *   - A single protocol class covers every service that shares the same wire
 *     format (e.g. OpenAIProtocol works for OpenAI, Mistral, Groq, Together AI,
 *     llama.cpp server, LM Studio, vLLM, and any other OpenAI-compatible API).
 *   - Users can add new providers in `settings.json` without writing C++ code.
 *   - Vendor quirks (Grok's `reasoning_effort`, Anthropic extended thinking)
 *     are handled by thin subclasses rather than duplicated HTTP boilerplate.
 *
 * ## Protocol hierarchy
 *
 * @code
 * ApiProtocolBase  (this file — pure interface)
 *  ├─ OpenAIProtocol     POST /v1/chat/completions, SSE, OpenAI JSON
 *  │   └─ GrokProtocol  adds reasoning_effort for grok-3-mini family
 *  ├─ AnthropicProtocol  POST /v1/messages, named SSE events, Anthropic JSON
 *  ├─ GeminiProtocol     POST /v1beta/models/{model}:streamGenerateContent
 *  └─ OllamaProtocol     POST /api/chat, NDJSON (newline-delimited JSON)
 * @endcode
 *
 * ## Lifecycle hooks
 *
 * `HttpLLMProvider` drives any concrete protocol through a small set of virtual
 * hooks that fire before serialization and after `session.Post()` completes.
 * This keeps all
 * provider-specific logic inside the protocol subclass and out of the generic
 * HTTP driver:
 *
 *   - `prepare_request()`    — request-side defaults/continuity injection
 *   - `on_response()`        — side-effect hook (rate-limit extraction, metrics)
 *   - `format_error_message()` — human-readable error string for the UI
 *   - `is_retryable()`       — backoff hint for transient failures
 *
 * The base-class implementations are sensible no-op / generic defaults.
 * Override only the hooks your protocol needs.
 *
 * ## Adding a new OpenAI-compatible endpoint (zero C++ required)
 *
 * Add an entry to the `providers` map in `settings.json` with an explicit
 * `api_type` and `base_url`:
 * @code{.json}
 * {
 *   "providers": {
 *     "my-groq": {
 *       "api_type": "openai",
 *       "base_url": "https://api.groq.com/openai/v1",
 *       "api_key": "gsk_...",
 *       "model": "llama-3.3-70b-versatile"
 *     },
 *     "local-lm-studio": {
 *       "api_type": "openai",
 *       "base_url": "http://localhost:1234/v1",
 *       "model": "lmstudio-community/llama-3.2-3b"
 *     }
 *   }
 * }
 * @endcode
 *
 * ## Extending a protocol for a new vendor quirk (one subclass)
 *
 * Override `append_extra_fields()` in OpenAIProtocol to inject extra JSON:
 * @code{.cpp}
 * class MyVendorProtocol : public OpenAIProtocol {
 * protected:
 *     void append_extra_fields(std::string& payload,
 *                              const ChatRequest& req) const override {
 *         // payload has all base fields but no closing '}'
 *         payload += R"(,"my_vendor_param":true)";
 *     }
 * public:
 *     std::string_view name() const noexcept override { return "my_vendor"; }
 *     std::unique_ptr<ApiProtocolBase> clone() const override {
 *         return std::make_unique<MyVendorProtocol>(*this);
 *     }
 * };
 * @endcode
 */

#include "ProtocolRequest.hpp"
#include "../Models.hpp"
#include "../AudioInput.hpp"
#include "../AdvisorSupport.hpp"
#include "../ContextOverflow.hpp"
#include "../PromptCacheProfile.hpp"
#include "../ReasoningCapabilities.hpp"
#include "../ToolCallIds.hpp"
#include "../UsageResets.hpp"
#include "../transport/StreamResilience.hpp"
#include "../../auth/ICredentialSource.hpp"
#include <cpr/cpr.h>
#include <algorithm>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace core::llm {
class ModelCatalogProvider;
}

namespace core::llm::protocols {

// ─────────────────────────────────────────────────────────────────────────────
// UsageWindow — one subscription utilization window
// ─────────────────────────────────────────────────────────────────────────────

/**
 * @brief A single subscription quota window reported by an OAuth/subscription API.
 *
 * Providers may expose one or more windows: Anthropic returns independent
 * 5-hour and 7-day limits, while Grok Build reports one weekly or monthly
 * coding-credit period through its billing endpoint.
 * Adding a new provider window requires no struct changes; its protocol simply
 * parses the provider's headers or usage endpoint into another entry.
 */
struct UsageWindow {
    std::string label;            ///< Window identifier shown in the status bar, e.g. "5h", "7d"
    float       utilization = 0.0f; ///< Consumed fraction: 0.0 = nothing used, 1.0+ = over limit
    int64_t     resets_at   = 0;    ///< Unix timestamp in seconds when this window resets (0 = unknown)
};

struct SupplementalCredits {
    bool available = false;
    bool unlimited = false;
    std::string balance = {};
};

/// Whether a request may draw on the account's SupplementalCredits once the
/// plan's own quota is spent. Only a wire that asks per request needs telling;
/// everywhere else the account setting decides.
enum class CreditSpending : bool { PlanOnly, AllowCredits };

/** Provider-neutral subscription details suitable for status presentation. */
struct SubscriptionUsage {
    std::string tier_label;
    std::optional<SupplementalCredits> supplemental_credits;
    std::string notice;
    std::string limit_reached_reason;

    [[nodiscard]] bool has_data() const noexcept {
        return !tier_label.empty()
            || supplemental_credits.has_value()
            || !notice.empty()
            || !limit_reached_reason.empty();
    }
};

// ─────────────────────────────────────────────────────────────────────────────
// RateLimitInfo — populated from HTTP response headers
// ─────────────────────────────────────────────────────────────────────────────

/**
 * @brief Rate limit information extracted from API response headers.
 *
 * All providers:
 *   - requests_limit/remaining : RPM limits (OpenAI, Grok, Kimi)
 *   - tokens_limit/remaining   : TPM limits (OpenAI, Grok, Kimi)
 *   - retry_after              : Seconds to wait on 429 errors
 *
 * Anthropic-specific (API key users):
 *   - anthropic-ratelimit-requests-* / tokens-*
 *
 * Anthropic-specific (OAuth/claude.ai subscription users only):
 *   - usage_windows            : 5-hour and 7-day utilization (0.0–1.0)
 *   - unified_status           : "allowed" or "rate_limited"
 *   - unified_representative_claim : which window is currently authoritative
 *   - unified_overage_status   : overage state ("allowed", "allowed_warning", "rejected")
 *   - unified_overage_reset    : unix timestamp when overage window resets
 *   - unified_overage_disabled_reason : provider-specific disable reason string
 *   - unified_fallback_available      : whether provider-side model fallback is available
 *
 * Gemini does not return rate-limit response headers.
 */
struct RateLimitInfo {
    // Request-based limits (RPM)
    int32_t requests_limit     = 0;     ///< Maximum requests per minute allowed
    int32_t requests_remaining = 0;     ///< Requests remaining in current window
    int64_t requests_reset     = 0;     ///< Unix timestamp when request limit resets

    // Token-based limits (TPM)
    int32_t tokens_limit       = 0;     ///< Maximum tokens per minute allowed
    int32_t tokens_remaining   = 0;     ///< Tokens remaining in current window
    int64_t tokens_reset       = 0;     ///< Unix timestamp when token limit resets

    // Retry handling
    int32_t retry_after        = 0;     ///< Seconds to wait before retry (from 429 errors)
    bool    is_rate_limited    = false; ///< True if this response is a 429 rate limit

    // Subscription window utilizations (zero or more, populated by on_response()).
    // Each entry is a named window reported by the provider.  The set is open-ended
    // so new windows can be parsed without changing this struct.
    std::vector<UsageWindow> usage_windows;
    std::string unified_status;               ///< "allowed" or "rate_limited"
    std::string unified_representative_claim; ///< Provider hint, e.g. "five_hour"
    std::string unified_overage_status;       ///< "allowed", "allowed_warning", "rejected"
    int64_t     unified_overage_reset = 0;    ///< Unix timestamp when overage resets
    std::string unified_overage_disabled_reason; ///< Overage disable reason from provider
    bool        unified_fallback_available = false; ///< Provider fallback availability flag

    /// Unix timestamp (seconds) when the current subscription/billing period
    /// ends or renews, as reported by the provider's API (0 = unknown).
    /// Only some providers expose this: Grok Build via its billing endpoint
    /// (currentPeriod.endTime) and Z.ai via its subscription endpoint.
    int64_t subscription_ends_at = 0;

    SubscriptionUsage subscription;

    /// Returns the highest utilization across all subscription windows, or 0 if none.
    [[nodiscard]] float max_window_utilization() const noexcept {
        float best = 0.0f;
        for (const auto& w : usage_windows) best = std::max(best, w.utilization);
        return best;
    }

    /// What is left of a subscription quota: the fraction of the tightest
    /// window, and when that window resets (unix seconds, 0 = unknown).
    struct QuotaStanding {
        float remaining = 1.0f;
        int64_t resets_at = 0;
    };

    /// The standing of the tightest subscription window; nullopt when the
    /// provider reports none. Per-minute request and token limits are rate
    /// limits, not quota: they refill within a minute and say nothing about
    /// what a subscription has left, so they do not count.
    [[nodiscard]] std::optional<QuotaStanding> quota_standing() const noexcept {
        std::optional<QuotaStanding> tightest;
        for (const auto& window : usage_windows) {
            const float remaining = std::clamp(1.0f - window.utilization, 0.0f, 1.0f);
            if (!tightest || remaining < tightest->remaining) {
                tightest = QuotaStanding{.remaining = remaining, .resets_at = window.resets_at};
            }
        }
        return tightest;
    }

    [[nodiscard]] bool has_data() const noexcept {
        return requests_limit > 0
            || tokens_limit > 0
            || retry_after > 0
            || !usage_windows.empty()
            || !unified_status.empty()
            || !unified_overage_status.empty()
            || unified_overage_reset > 0
            || !unified_overage_disabled_reason.empty()
            || unified_fallback_available
            || subscription_ends_at > 0
            || subscription.has_data();
    }

    /// Returns true if quota is below 10% remaining
    [[nodiscard]] bool is_quota_critical() const noexcept {
        if (requests_limit > 0 && requests_remaining < requests_limit * 0.1f) return true;
        if (tokens_limit > 0 && tokens_remaining < tokens_limit * 0.1f) return true;
        return false;
    }

    /// Returns true if quota is below 25% remaining
    [[nodiscard]] bool is_quota_low() const noexcept {
        if (requests_limit > 0 && requests_remaining < requests_limit * 0.25f) return true;
        if (tokens_limit > 0 && tokens_remaining < tokens_limit * 0.25f) return true;
        return false;
    }
};

/// The outcome of reading the account's quota without a model request.
enum class QuotaReading : std::uint8_t {
    Unavailable, ///< No usage endpoint for this protocol, host or credential.
    Read,        ///< `last_rate_limit()` now carries the reading.
    Failed,      ///< The endpoint exists but gave no reading.
};

// ─────────────────────────────────────────────────────────────────────────────
// ParseResult
// ─────────────────────────────────────────────────────────────────────────────

/// What the endpoint answered to an interrupt that asked it to stop the
/// response it is serving (codex-rs response.interrupt).
enum class InterruptOutcome {
    None,     ///< The endpoint has not answered.
    Accepted, ///< The endpoint stopped the response.
    Rejected, ///< The endpoint refused to stop it.
};

/**
 * @brief Result of parsing one discrete streaming event.
 *
 * Returned by ApiProtocolBase::parse_event() for each unit produced by
 * splitting the raw byte stream on ApiProtocolBase::event_delimiter().
 *
 * `chunks` may be empty for no-op events (e.g. a finish_reason SSE line).
 * `done` is set to true exactly once, on the terminal event.
 * `prompt_tokens` / `completion_tokens` are non-zero only on the event that
 * carries usage data (not every event does).
 */
struct ParseResult {
    std::vector<StreamChunk> chunks = {};        ///< Chunks to forward to the caller.
    bool    done              = false;      ///< True when the stream is complete.
    bool    stream_started    = false;      ///< True when the provider emitted a stream-start event.
    bool    stream_error      = false;      ///< True when the provider emitted an in-stream error event.
    bool    retryable_stream_error = false; ///< True if the in-stream error can be retried.
    int32_t prompt_tokens     = 0;          ///< Input token count (non-zero when reported).
    int32_t completion_tokens = 0;          ///< Output token count (non-zero when reported).
    int32_t cached_prompt_tokens = 0;       ///< Input tokens served from cache.
    int32_t cache_creation_prompt_tokens = 0; ///< Input tokens used to create cache entries.
    int32_t reasoning_tokens = 0;           ///< Reasoning tokens included in completion tokens.
    RateLimitInfo rate_limit = {};               ///< Rate limit info from HTTP headers (if available).
    std::string stream_error_type = {};          ///< Provider error type for stream_error.
    std::string stream_error_message = {};       ///< Provider error message for stream_error.
    std::string stop_reason = {};                ///< Provider terminal reason, when reported.
    // A tool or a stop has been announced but may not yet be delivered.
    // A cut after this event cannot be continued as a plain text prefix.
    bool blocks_text_resume = false;
    bool incomplete_tool_call = false;      ///< True when a stream ended mid-tool-use block.
    /// See StreamChunk::server_tool_pending.
    bool server_tool_pending = false;
    /// Why the provider left the turn open, if it did. Not an error: a
    /// caller that continues turns continues this one.
    OpenTurn open_turn = OpenTurn::None;
    /// What the model is asked when that turn goes on (see
    /// StreamChunk::open_turn_guidance); empty: the request is sent again.
    std::string open_turn_guidance = {};
    /// The protocol's own form of that guidance (see
    /// StreamChunk::open_turn_guidance_item).
    std::optional<ContinuationItem> open_turn_guidance_item = {};
    /// The error a caller that cannot continue the turn sees instead, when
    /// the answer is partial (empty when what arrived is a finished answer).
    std::string open_turn_error = {};
    std::string response_id = {};                  ///< Provider response handle, when reported (Antigravity echoes it as `labels.last_execution_id`).
    /// The routing token the endpoint named for this turn (codex-rs
    /// `x-codex-turn-state`). The next request of the same turn carries it
    /// back, so the turn stays on the machine that serves it.
    std::string turn_state = {};
    InterruptOutcome interrupt_outcome = InterruptOutcome::None; ///< The endpoint's answer to an interrupt.
    /// The speed the response says it was served at (Anthropic `usage.speed`,
    /// a Responses `service_tier`). Empty when this event does not say.
    std::optional<Speed> served_speed = {};
};

// ─────────────────────────────────────────────────────────────────────────────
// HttpResponse — non-owning view passed to response lifecycle hooks
// ─────────────────────────────────────────────────────────────────────────────

/**
 * @brief Read-only, non-owning view of a completed HTTP response.
 *
 * `HttpResponse` is constructed on the stack inside `HttpLLMProvider` from a
 * `cpr::Response` and passed by `const` reference to the virtual lifecycle
 * hooks on `ApiProtocolBase` (`on_response`, `format_error_message`,
 * `is_retryable`).  It is **not** safe to store or copy outside those calls:
 * both `body` and `headers` alias data owned by the `cpr::Response` object.
 *
 * The reference member `headers` intentionally makes this type
 * non-default-constructible and non-copy-assignable, enforcing the
 * non-owning contract at compile time.
 *
 * @par Typical construction in HttpLLMProvider
 * @code{.cpp}
 * cpr::Response r = session.Post();
 * const HttpResponse response{r.status_code, r.text, r.header};
 * protocol->on_response(response);
 * @endcode
 */
struct HttpResponse {
    int                status_code; ///< HTTP status code (200, 429, 500, …).
    std::string_view   body = {};        ///< Response body; zero-copy view into `cpr::Response::text`.
    const cpr::Header& headers;     ///< Response headers; reference into `cpr::Response::header`.
};

struct WebSocketRequestFrame {
    std::string payload;
    bool suppress_output = false;
};

/// A request body sent content-encoded, with its `Content-Encoding` value.
struct EncodedRequestBody {
    std::string bytes;
    std::string content_encoding;
};

// ─────────────────────────────────────────────────────────────────────────────
// ApiProtocolBase
// ─────────────────────────────────────────────────────────────────────────────

/**
 * @brief Abstract base for all LLM API wire protocols.
 *
 * A concrete subclass encapsulates everything specific to one API family:
 * serialization, HTTP headers, URL construction, and stream-event parsing.
 * HttpLLMProvider drives any HTTP-based protocol through this interface.
 *
 * @par Thread safety
 * `serialize()`, `build_headers()`, and `build_url()` are stateless and safe
 * to call from multiple threads simultaneously.
 *
 * `parse_event()` may be stateful (e.g. AnthropicProtocol accumulates
 * tool-call argument fragments across events).  HttpLLMProvider calls `clone()`
 * once per `stream_response()` invocation so each streaming session receives
 * an independent protocol instance with fresh state.
 */
class ApiProtocolBase {
public:
    virtual ~ApiProtocolBase() = default;

    /**
     * @brief Serialise a ChatRequest into the HTTP request body.
     *
     * Stateless — safe to call concurrently.
     *
     * @param req  The unified chat request (model, messages, tools, options).
     * @return JSON string suitable for use as the POST body.
     */
    [[nodiscard]] virtual std::string
    serialize(const ChatRequest& req) const = 0;

    /**
     * @brief Build HTTP headers, merging protocol headers with auth credentials.
     *
     * Protocol-level headers (Content-Type, API version, Accept) are merged
     * with any headers provided by @p auth (e.g. `Authorization: Bearer …`).
     * Stateless — safe to call concurrently.
     *
     * @param auth  Resolved auth info from ICredentialSource::get_auth().
     */
    [[nodiscard]] virtual cpr::Header
    build_headers(const core::auth::AuthInfo& auth) const = 0;

    /**
     * @brief Headers for the model catalog request (the API's model list).
     *
     * Defaults to build_headers() asking for JSON. A protocol overrides it
     * when its message headers carry options the catalog endpoint refuses,
     * e.g. Anthropic beta flags `/v1/models` rejects with HTTP 400.
     */
    [[nodiscard]] virtual cpr::Header
    build_model_catalog_headers(const core::auth::AuthInfo& auth) const {
        cpr::Header headers = build_headers(auth);
        headers["Accept"] = "application/json";
        return headers;
    }

    /**
     * @brief Construct the full request URL for a streaming call.
     *
     * Most protocols append a fixed path to @p base_url (e.g. `/chat/completions`).
     * GeminiProtocol additionally embeds the model name in the path.
     *
     * @param base_url  Root URL without trailing slash,
     *                  e.g. `"https://api.openai.com/v1"`.
     * @param model     Active model identifier, forwarded to protocols that
     *                  embed it in the URL.
     *
     * Stateless — safe to call concurrently.
     */
    [[nodiscard]] virtual std::string
    build_url(std::string_view base_url, std::string_view model) const = 0;

    /**
     * @brief Byte sequence used to split the raw byte stream into events.
     *
     * - SSE protocols (OpenAI, Anthropic, Gemini): `"\n\n"`
     * - NDJSON protocols (Ollama): `"\n"`
     *
     * Stateless — safe to call concurrently.
     */
    [[nodiscard]] virtual std::string_view
    event_delimiter() const noexcept = 0;

    /**
     * Whether a successful stream must contain a protocol-defined terminal
     * event. Protocols with explicit start/stop lifecycles override this so
     * the generic transport can distinguish a clean EOF from truncation.
     */
    [[nodiscard]] virtual bool requires_terminal_event() const noexcept {
        return false;
    }

    /**
     * @brief The response body ended and no event was the terminal one.
     *
     * A wire without a terminal event (Gemini) settles the reply here: a
     * `done` result ends it like a terminal event would. The default says
     * nothing, leaving the end to requires_terminal_event().
     */
    [[nodiscard]] virtual ParseResult close_stream() { return {}; }

    /// Stream over HTTP/1.1 instead of letting libcurl negotiate HTTP/2.
    /// Node's fetch, which MiniMax Code uses, does not offer HTTP/2. Some SSE
    /// gateways reset an HTTP/2 stream without `message_stop`.
    [[nodiscard]] virtual bool stream_over_http1() const noexcept {
        return false;
    }

    /**
     * @brief Parse one discrete event into chunks and state signals.
     *
     * Called for each unit produced by splitting the stream on event_delimiter().
     * Strips protocol framing (e.g. `"data: "` prefix), parses JSON, and
     * translates the payload into zero or more StreamChunk values.
     *
     * @param raw_event  One complete event unit from the raw byte stream.
     * @return ParseResult containing any chunks plus done/usage signals.
     *
     * @note May be stateful. See class-level note on `clone()`.
     */
    [[nodiscard]] virtual ParseResult
    parse_event(std::string_view raw_event) = 0;

    /**
     * @brief Short identifier used in logs and diagnostics.
     *
     * Examples: `"openai"`, `"grok"`, `"anthropic"`, `"gemini"`, `"ollama"`.
     */
    [[nodiscard]] virtual std::string_view
    name() const noexcept = 0;

    /// Whether @p message's reasoning text came from this wire, or from a
    /// session that did not record its origin (Serializer replays both).
    [[nodiscard]] bool owns_reasoning(const Message& message) const noexcept {
        return message.reasoning_protocol.empty() || message.reasoning_protocol == name();
    }

    /**
     * @brief Resolve protocol-specific model aliases to a canonical model ID.
     *
     * The generic provider uses this value for model metadata lookups before
     * the per-request protocol clone is prepared. Protocols that accept model
     * aliases should override this method so transport orchestration remains
     * independent of protocol names and model conventions.
     *
     * The default implementation preserves the requested model unchanged.
     */
    [[nodiscard]] virtual std::string
    model_id(std::string_view model) const {
        return std::string(model);
    }

    /** Whether this wire protocol supports its API family's model catalog endpoint. */
    [[nodiscard]] virtual bool supports_model_catalog() const noexcept {
        return true;
    }

    /**
     * Catalog schema owned by this wire protocol.
     *
     * Null means the protocol has no schema of its own and discovery should
     * use the API-type factory. A protocol overrides this when its endpoint
     * does not speak that factory's default list format.
     */
    [[nodiscard]] virtual std::unique_ptr<core::llm::ModelCatalogProvider>
    model_catalog(std::string_view provider_name) const;

    /** Provider/model reasoning controls accepted by this wire protocol. */
    [[nodiscard]] virtual ReasoningCapabilities reasoning_capabilities(
        [[maybe_unused]] std::string_view model) const noexcept {
        return {};
    }

    /**
     * @brief The provider's advisor capability, when its wire has one.
     *
     * Null means the wire cannot run a second model inside a turn, so the core
     * never offers an advisor for it. The protocol owns the capability: it
     * renders the advisor into the request and reads the provider's answer.
     */
    [[nodiscard]] virtual std::shared_ptr<const core::llm::IAdvisorSupport>
    advisor_support() const {
        return {};
    }

    /// Whether deployment metadata takes precedence over model-family rules.
    [[nodiscard]] virtual bool uses_provider_reasoning_catalog() const noexcept { return false; }

    /**
     * What the endpoint's prompt cache does with an idle conversation.
     *
     * Remote APIs cache repeated prompt prefixes and bill a cold prefix at
     * the full input rate, but most do not document how long the cache
     * lives, so the default is the conservative estimate. Override when the
     * protocol itself chooses the lifetime on the wire, or has no billed
     * cache at all.
     */
    [[nodiscard]] virtual PromptCacheProfile prompt_cache_profile(
        [[maybe_unused]] std::string_view model) const noexcept {
        return PromptCacheProfile::estimated(kEstimatedPromptCacheTtl);
    }

    /**
     * Idle and response-start deadlines for one HTTP stream.
     *
     * HttpLLMProvider asks the protocol instead of switching on the provider
     * name. Override when a vendor routinely thinks longer than the generic
     * 120s/240s budget (for example Grok high/xhigh reasoning).
     */
    [[nodiscard]] virtual transport::StreamTimeoutPolicy stream_timeouts()
        const noexcept {
        return {};
    }

    /**
     * Retry knobs for one HTTP stream.
     *
     * HttpLLMProvider feeds this to `RetryController`, the same way it feeds
     * `stream_timeouts()` to `StreamWatchdog`. Override when a vendor retries
     * mid-generation failures (Grok `response.failed` / `error` after output).
     */
    [[nodiscard]] virtual transport::RetryPolicy stream_retry_policy()
        const noexcept {
        return {};
    }

    /**
     * @brief Create an independent copy with fresh per-stream state.
     *
     * HttpLLMProvider calls this once per stream_response() invocation.
     * Stateful protocol members (e.g. AnthropicProtocol's tool-block
     * accumulator) are reset in the clone so concurrent sessions are isolated.
     */
    [[nodiscard]] virtual std::unique_ptr<ApiProtocolBase>
    clone() const = 0;

    // ── Request lifecycle hook ──────────────────────────────────────────────
    //
    // `HttpLLMProvider` resolves the active model, then invokes this hook on
    // the cloned protocol instance before calling `serialize()`.  Protocols
    // can use it to inject protocol-specific defaults or continuity fields
    // into the request while keeping the provider protocol-agnostic.
    //
    // The default implementation is a no-op.

    /**
     * @brief Mutate the request just before serialization.
     *
     * Called once per stream invocation on the per-call cloned protocol
     * instance after model resolution and before `serialize()`.
     *
     * @param request Mutable chat request that will be serialized and sent.
     */
    virtual void prepare_request([[maybe_unused]] ChatRequest& request) {}

    /**
     * @brief Whether @p response rejected a protocol choice the protocol can undo.
     *
     * Called on a non-2xx response before any output was emitted. Returning
     * true makes the transport rebuild the body with `serialize()` and the
     * headers, then send again at once; it does not count as a retry. Each
     * true must move the protocol strictly closer to its plain request, so
     * the rebuilds end (the transport also caps them). The default never asks
     * for one, so a protocol that does not override it is unaffected.
     */
    [[nodiscard]] virtual bool rebuilds_after_rejection([[maybe_unused]] const HttpResponse& response) {
        return false;
    }

    /**
     * @brief What the protocol wants the client to know after a rebuild.
     *
     * A protocol that drops something the server refused (a capability the
     * provider will not run, for example) reports it here, so the client can
     * tell the user what the rebuilt request no longer carries. Empty by
     * default, so a protocol that never rebuilds is unaffected.
     */
    [[nodiscard]] virtual std::vector<StreamChunk> rejection_notice() const { return {}; }

    /**
     * @name Fast mode (FastMode.hpp)
     *
     * The transport settles ChatRequest::speed before the request is
     * written: an empty one becomes default_speed(), and a fast one the
     * model cannot be served at here (fast_mode_support(), or a refusal
     * FastModeGate remembers) becomes standard. The serializer then writes
     * the settled speed. A protocol that has no fast mode keeps the defaults
     * and never sees a fast request.
     * @{
     */
    /// The speed a request that asks for none runs at.
    [[nodiscard]] virtual Speed default_speed([[maybe_unused]] const ChatRequest& request) const {
        return Speed::Standard;
    }
    /// Whether `request.model` can run fast at @p base_url. The request
    /// carries what the live catalog said about the model.
    [[nodiscard]] virtual FastModeSupport fast_mode_support(
        [[maybe_unused]] const ChatRequest& request,
        [[maybe_unused]] std::string_view base_url) const {
        return FastModeSupport::no("this provider has no fast mode");
    }
    /// How @p response refused a fast request, if it refused fast mode
    /// rather than the request: the transport then sends it again at
    /// standard speed.
    [[nodiscard]] virtual std::optional<FastModeRejection> fast_mode_rejection(
        [[maybe_unused]] const HttpResponse& response) const {
        return std::nullopt;
    }
    /// @}

    /// Legacy opaque state predates provenance. Adapters must opt out where
    /// sharing a wire format does not imply compatible continuation state.
    [[nodiscard]] virtual bool accepts_legacy_continuation() const noexcept { return true; }

    /// Tool-call ids this wire accepts. Calls another provider produced are
    /// rewritten to fit before the request is serialized; unrestricted by
    /// default.
    [[nodiscard]] virtual ToolIdFormat tool_id_format() const noexcept { return {}; }

    /**
     * @brief Whether this protocol can upload local video files and replace
     *        them with provider file references before serialization.
     *
     * Kimi/Moonshot supports this through `/v1/files` with purpose `video`,
     * returning `ms://<file-id>` references. Other protocols default to false
     * and must keep video inputs within the inline payload cap.
     */
    [[nodiscard]] virtual bool supports_video_upload() const noexcept {
        return false;
    }

    /// Largest local video the protocol sends inside the request, in file
    /// bytes. Its serializer must encode at least up to this size.
    [[nodiscard]] virtual std::uintmax_t max_inline_video_bytes() const noexcept {
        return kMaxInlineVideoBytes;
    }

    /**
     * @brief The recordings this wire format carries as audio input.
     *
     * A model hears audio only when it accepts audio input and its wire
     * carries it: `HttpLLMProvider` reduces earlier recordings to a note
     * otherwise, and the serializer refuses, in text, any recording outside
     * the policy. None by default.
     */
    [[nodiscard]] virtual AudioInputPolicy audio_input() const noexcept { return {}; }

    /**
     * @brief Where this wire format can carry media returned by a tool.
     *
     * Applied by `HttpLLMProvider` before `prepare_request()`, so protocol
     * media policies see the media wherever it ends up. Most chat formats
     * accept images only in user messages, hence the default.
     */
    [[nodiscard]] virtual ToolResultMediaPlacement tool_result_media() const noexcept {
        return ToolResultMediaPlacement::follow_up_user;
    }

    /**
     * @brief Prepare local media inputs before JSON serialization.
     *
     * Called after auth resolution and `prepare_request()`, before
     * `serialize()`. Protocols may upload local files and mutate content parts
     * into provider-native URL references.
     *
     * A protocol that needs the endpoint to answer before the chat request
     * asks @p requester to perform that request. It cannot open a socket
     * itself, so an upload is decided by the provider like any other
     * request. With no requester the protocol must fail, never fall back to a
     * request of its own.
     */
    virtual void prepare_media_uploads([[maybe_unused]] ChatRequest& request,
                                       [[maybe_unused]] std::string_view base_url,
                                       [[maybe_unused]] const core::auth::AuthInfo& auth,
                                       [[maybe_unused]] const ProtocolRequester& requester) {}

    /// Optional endpoint context admission/counting, after media preparation
    /// and before serialization. Network work must be bounded and cancellable.
    virtual void prepare_context([[maybe_unused]] ChatRequest& request,
                                 [[maybe_unused]] std::string_view base_url,
                                 [[maybe_unused]] const core::auth::AuthInfo& auth,
                                 [[maybe_unused]] const std::function<bool()>& cancelled,
                                 [[maybe_unused]] const ProtocolRequester& requester) {}

    /// Whether prepare_account() still has something to read. A provider
    /// asks before it loads a model's catalog card, so a protocol with
    /// nothing to read costs it no credential lookup.
    [[nodiscard]] virtual bool account_pending() const noexcept { return false; }

    /// Reads what the endpoint says about the signed-in account, as the
    /// vendor's client does at start-up, before the model catalog is loaded
    /// (LLMProvider::prepare_model_metadata) and so before any decision made
    /// from it. Best-effort, bounded and once per account; requests go
    /// through @p requester like prepare_context's.
    virtual void prepare_account([[maybe_unused]] std::string_view base_url,
                                 [[maybe_unused]] const core::auth::AuthInfo& auth,
                                 [[maybe_unused]] const std::function<bool()>& cancelled,
                                 [[maybe_unused]] const ProtocolRequester& requester) {}

    /**
     * @brief Mutate HTTP headers after auth/protocol headers are built.
     *
     * Provider variants that need request-scoped transport headers can override
     * this without adding provider-specific branches to HttpLLMProvider.
     */
    virtual void prepare_headers([[maybe_unused]] cpr::Header& headers,
                                 [[maybe_unused]] const ChatRequest& request,
                                 [[maybe_unused]] std::string_view base_url) {}

    /**
     * @brief Observe response headers as soon as they arrive.
     *
     * This hook is earlier than on_response(): streaming providers may emit the
     * final chunk from the body callback before the HTTP request object returns.
     */
    virtual void observe_response_headers([[maybe_unused]] const cpr::Header& headers,
                                          [[maybe_unused]] const ChatRequest& request) {}

    /**
     * @brief Observe the routing token the endpoint named for this turn.
     *
     * Some endpoints name a token that the next request of the same turn must
     * carry back, so the turn stays on the machine that serves it (codex-rs
     * `x-codex-turn-state`). The endpoint may name it in the response headers
     * or in a stream event; the protocol that understands the token decides
     * where it lives, and the provider only carries it.
     */
    virtual void observe_turn_state([[maybe_unused]] const ChatRequest& request,
                                    [[maybe_unused]] std::string_view turn_state) {}

    /**
     * @brief Wire bytes for an HTTP request body the protocol sends encoded.
     *
     * The serialized payload stays the source of truth for retries; only the
     * bytes on the wire change. nullopt sends @p payload unencoded.
     */
    [[nodiscard]] virtual std::optional<EncodedRequestBody> encode_request_body(
        [[maybe_unused]] std::string_view payload,
        [[maybe_unused]] std::string_view url) const {
        return std::nullopt;
    }

    /**
     * @brief Whether @p response rejected an encoded body.
     *
     * When true the transport resends the same request unencoded once (not a
     * retry), and the protocol must stop encoding so it is not offered again.
     */
    [[nodiscard]] virtual bool rejects_encoded_body(
        [[maybe_unused]] const HttpResponse& response) {
        return false;
    }

    [[nodiscard]] virtual bool supports_websocket_transport() const noexcept {
        return false;
    }
    [[nodiscard]] virtual bool supports_mid_turn_compaction() const noexcept { return false; }
    /// Whether this wire can answer a ChatRequest::native_compaction request
    /// with one ContinuationItem of kind kCheckpointContinuationKind, and
    /// replay such an item in place of the history it condenses.
    [[nodiscard]] virtual bool supports_native_compaction() const noexcept { return false; }
    /// Characters a replayed @p item adds to a prompt, for a chars/4
    /// estimate. @p before_turn: it precedes the latest user message.
    [[nodiscard]] virtual std::size_t continuation_context_chars(
        const ContinuationItem& item, [[maybe_unused]] bool before_turn) const noexcept {
        return item.payload.size();
    }
    /// Whether a request for @p model sends @p message's plain reasoning
    /// text back. Wires that replay reasoning as continuation items, or not
    /// at all, never do.
    [[nodiscard]] virtual bool replays_reasoning_text(
        [[maybe_unused]] const Message& message,
        [[maybe_unused]] std::string_view model) const noexcept {
        return false;
    }
    /// Share (1-100) of a model's window a prompt can fill on this wire.
    [[nodiscard]] virtual int usable_context_percent() const noexcept { return 100; }
    /// The variant the account is enrolled in for catalog compaction limits
    /// (ModelInfo::auto_compact_token_limit_for). Empty: the base limits.
    [[nodiscard]] virtual std::string compaction_limit_variant() const { return {}; }
    /// The protocol is a local inference server's own (Ollama), so an
    /// endpoint on this machine runs the model here rather than relaying it.
    [[nodiscard]] virtual bool serves_local_models() const noexcept { return false; }

    /// The conversation control items this wire wants recorded for a request
    /// (a durable reasoning-effort change, for example). The protocol owns
    /// their wire shape and returns none when the model does not accept one.
    /// The conversation only records where the change belongs.
    [[nodiscard]] virtual std::vector<ContinuationItem>
    conversation_control_items([[maybe_unused]] const ChatRequest& request) const {
        return {};
    }

    /// The frame that asks the endpoint to stop the response it is serving,
    /// when the wire speaks one (codex-rs `response.interrupt`). Empty when
    /// the endpoint cannot be told, or when the response is unknown.
    [[nodiscard]] virtual std::optional<std::string>
    interrupt_request([[maybe_unused]] std::string_view response_id) const {
        return std::nullopt;
    }

    /// Whether interrupt_request() may also end @p request's response early
    /// while the turn goes on: the endpoint keeps the items it finished.
    [[nodiscard]] virtual bool
    can_end_response_early([[maybe_unused]] const ChatRequest& request) const {
        return false;
    }

    [[nodiscard]] virtual std::string build_websocket_url(
        [[maybe_unused]] std::string_view base_url,
        [[maybe_unused]] std::string_view model) const {
        return {};
    }

    virtual void prepare_websocket_headers([[maybe_unused]] cpr::Header& headers,
                                           [[maybe_unused]] const ChatRequest& request,
                                           [[maybe_unused]] std::string_view base_url) {}

    [[nodiscard]] virtual std::string serialize_websocket_request(
        [[maybe_unused]] const ChatRequest& request) const {
        return {};
    }

    [[nodiscard]] virtual WebSocketRequestFrame initial_websocket_request_frame(
        const ChatRequest& request) const {
        return WebSocketRequestFrame{
            .payload = serialize_websocket_request(request),
        };
    }

    [[nodiscard]] virtual WebSocketRequestFrame next_websocket_request_frame(
        [[maybe_unused]] const ChatRequest& request,
        [[maybe_unused]] const WebSocketRequestFrame& completed_frame) const {
        return {};
    }

    virtual void abandon_websocket_request(
        [[maybe_unused]] const ChatRequest& request) {}

    [[nodiscard]] virtual std::string websocket_connection_key(
        std::string_view url,
        const cpr::Header& headers,
        [[maybe_unused]] const ChatRequest& request) const {
        std::string key(url);
        std::vector<std::pair<std::string, std::string>> fingerprint{
            headers.begin(), headers.end()};
        std::sort(fingerprint.begin(), fingerprint.end());
        for (const auto& [name, value] : fingerprint) {
            key += '\n';
            key += name;
            key += ':';
            key += value;
        }
        return key;
    }

    // ── Response lifecycle hooks ─────────────────────────────────────────────
    //
    // These three methods form the *response lifecycle* contract.  Together
    // they let each protocol handle every aspect of a completed HTTP response
    // without any provider-specific logic leaking into HttpLLMProvider.
    //
    // Execution order inside HttpLLMProvider::stream_response():
    //
    //   1. session.Post()          — blocks until the full HTTP response arrives.
    //   2. on_response()           — side-effect hook; always called.
    //   3. format_error_message()  — only when status_code != 200.
    //   4. is_retryable()          — only when status_code != 200.
    //   5. is_context_overflow()   — only for a final non-200 response.
    //
    // All three methods operate on a `const HttpResponse&` which is valid only
    // for the duration of the call.  Do not store the reference.
    // ────────────────────────────────────────────────────────────────────────

    /**
     * @brief Lifecycle hook called once after the HTTP response is received.
     *
     * Invoked by `HttpLLMProvider` immediately after `session.Post()` returns,
     * regardless of HTTP status code.  For streaming 2xx responses the
     * `WriteCallback` runs concurrently with `Post()`, so the stream may be
     * partially or fully consumed by the time this hook fires.
     *
     * **Intended uses:**
     * - Extract and cache rate-limit metadata from response headers.
     * - Record latency, quota, or circuit-breaker metrics.
     * - Any per-request side effect that needs the full HTTP response context.
     *
     * The **default implementation is a no-op**.  Override only when a protocol
     * needs to act on response-level data that is not available during stream
     * event parsing (i.e. HTTP headers or the final status code).
     *
     * @note `on_response()` is called on the **cloned** instance created by
     *       `clone()` for this streaming session. Most protocols keep state
     *       clone-local, but protocols may intentionally use shared internal
     *       state for cross-request continuity.
     *
     * @param response  Read-only view of the HTTP response.  Valid only for
     *                  the duration of this call — do not store the reference.
     */
    virtual void on_response([[maybe_unused]] const HttpResponse& response) {}

    /**
     * @brief Optional protocol hook to enrich/adjust cached rate-limit state.
     *
     * Called after `on_response()` and before `last_rate_limit()` is consumed
     * by `HttpLLMProvider`. Protocols can use this for provider-specific
     * follow-up reads (for example a secondary usage endpoint) without leaking
     * vendor logic into the generic HTTP provider.
     *
     * The default implementation is a no-op.
     *
     * @param base_url         Provider base URL configured for this protocol.
     * @param request_headers  Headers used for the primary request (includes auth).
     * @param response         The completed HTTP response for the primary request.
     */
    virtual void enrich_rate_limit([[maybe_unused]] std::string_view base_url,
                                   [[maybe_unused]] const cpr::Header& request_headers,
                                   [[maybe_unused]] const HttpResponse& response) {}

    /**
     * @brief Read the account's quota without a model request, so it can be
     *        shown as soon as the model is selected.
     *
     * Only a read the provider does not bill belongs here (a usage endpoint);
     * a protocol whose quota arrives only on a reply's headers keeps the
     * default. Blocking and best-effort: the caller runs it off the UI thread
     * and treats an exception as no reading.
     *
     * @param base_url         Provider base URL configured for this protocol.
     * @param request_headers  The headers a request would carry (includes auth).
     * @param model            The model a request would name.
     * @return `Read` when `last_rate_limit()` now carries the reading,
     *         `Unavailable` when there is nothing to read for this host or
     *         credential, `Failed` when the endpoint gave no reading.
     */
    [[nodiscard]] virtual QuotaReading refresh_rate_limit(
        [[maybe_unused]] std::string_view base_url,
        [[maybe_unused]] const cpr::Header& request_headers,
        [[maybe_unused]] std::string_view model) {
        return QuotaReading::Unavailable;
    }

    /**
     * @brief Add to @p headers what refresh_rate_limit() needs from the
     *        credential beyond build_headers(), as prepare_headers() does for
     *        a request (an account id carried in `auth.properties`).
     *
     * Must not touch per-request state: no request exists. Default: nothing.
     */
    virtual void prepare_quota_headers([[maybe_unused]] cpr::Header& headers,
                                       [[maybe_unused]] const core::auth::AuthInfo& auth,
                                       [[maybe_unused]] std::string_view base_url) const {}

    /**
     * @brief The account's banked usage-limit resets, for protocols whose
     *        provider has them; null otherwise (the default).
     *
     * @param base_url     Provider base URL configured for this protocol.
     * @param credentials  Reads the provider's request headers when the
     *                     returned object makes a request.
     */
    [[nodiscard]] virtual std::shared_ptr<IUsageResets> usage_resets(
        [[maybe_unused]] std::string_view base_url,
        [[maybe_unused]] UsageResetCredentialSource credentials) const {
        return nullptr;
    }

    /**
     * @brief Format a human-readable error string for a non-2xx HTTP response.
     *
     * Called by `HttpLLMProvider` when `status_code != 200`.  The returned
     * string is prepended with `"\n"` and wrapped in
     * `StreamChunk::make_error()` before being forwarded to the streaming
     * callback.
     *
     * The **default** implementation returns a generic
     * `"[HTTP Error: <code> - <body>]"` string suitable for any unknown
     * protocol.  Override to provide provider-specific guidance, for example:
     * - Distinguishing a 529 "server overloaded" from a 429 "rate limited".
     * - Including actionable hints ("check your API key") on a 401.
     * - Surfacing the structured error field from the response JSON body.
     *
     * @param response  The failed HTTP response.
     * @return          Error text **without** a leading newline (the caller
     *                  prepends `"\n"` before forwarding to the UI).
     */
    [[nodiscard]] virtual std::string
    format_error_message(const HttpResponse& response) const {
        return "[HTTP Error: " + std::to_string(response.status_code) +
               " - " + std::string(response.body) + "]";
    }

    /**
     * @brief Whether a failed response refuses the request as larger than the
     *        model's context window.
     *
     * The agent then compacts the conversation and sends it again. The
     * default recognizes every provider's usual wording; a wire with its own
     * business codes extends it.
     */
    [[nodiscard]] virtual bool is_context_overflow(const HttpResponse& response) const {
        return is_context_overflow_error(response.body);
    }

    /**
     * @brief Indicate whether a failed response is a candidate for automatic retry.
     *
     * Called by `HttpLLMProvider` on non-2xx responses.  A return value of
     * `true` signals that the failure is *transient* and that retrying with
     * exponential backoff is appropriate.  `false` means the error is
     * permanent or unknown — fail immediately.
     *
     * The **default** always returns `false` (fail fast for unknown
     * protocols).  Override when a protocol has well-defined retryable status
     * codes, e.g. 429 / 500 / 502 / 503 / 504 / 529 for Anthropic.
     *
     * @note Declared `noexcept`.  All overrides must guarantee no exceptions;
     *       a throwing override will call `std::terminate`.
     *
     * @param response  The failed HTTP response.
     * @return          `true` if the caller should retry with backoff.
     */
    [[nodiscard]] virtual bool
    is_retryable([[maybe_unused]] const HttpResponse& response) const noexcept {
        return false;
    }
    
    /**
     * @brief Returns the rate-limit info captured by the most recent `on_response()` call.
     *
     * The **default** implementation returns a zero-initialized `RateLimitInfo`.
     * Protocols that track rate limits (e.g., Anthropic) override this to return
     * their cached rate limit state. Useful for UI status bars and adaptive
     * back-off strategies.
     *
     * @return The rate limit info from the last response (or zero-initialized if none).
     */
    [[nodiscard]] virtual RateLimitInfo last_rate_limit() const noexcept {
        return RateLimitInfo{};
    }

    /**
     * @brief Reset protocol-managed continuity state.
     *
     * Stateful protocols can override this to forget prior response handles or
     * prompt cache keys when Filo intentionally starts a fresh session segment.
     */
    virtual void reset_state() {}

    /// Clear an abandoned generation without forgetting other sessions.
    /// Providers with shared continuity override this narrower retry hook.
    virtual void reset_attempt_state() { reset_state(); }
};

} // namespace core::llm::protocols
