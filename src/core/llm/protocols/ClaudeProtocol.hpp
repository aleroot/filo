#pragma once
#include "AnthropicProtocol.hpp"
#include "../ClaudeCodeClient.hpp"
#include "ClaudeMessageThreads.hpp"

#include <memory>

namespace core::llm::protocols {

struct ClaudeThinkingConfig {
    bool enabled = false;
    int budget_tokens = 10000;
};

struct ClaudeWirePolicy {
    ReasoningCapabilities effort;             ///< Effort levels the model accepts.
    bool known = false;                       ///< False when no card or generation matched.
    bool adaptive_thinking = false;           ///< `thinking.type=adaptive` is the wire mode.
    bool manual_thinking = false;             ///< `thinking.type=enabled` with a budget is accepted.
    bool thinking_always_on = false;          ///< Reasoning cannot be disabled; effort is the control.
    bool reasoning_text_hidden = false;       ///< Reasoning text is empty unless `display` is requested.
    bool reasoning_bound_to_prefix = false;   ///< Replayed reasoning is validated against the prefix.
    bool fixed_sampling = false;              ///< Non-default sampling parameters are rejected.
    bool forced_tool_choice_rejected = false; ///< `tool_choice` `any`/`tool` are rejected.
    bool between_tools_thinking = false;
    bool disabled_thinking = false;
    bool server_side_fallback = false;        ///< `fallbacks: "default"` is accepted.

    /// Manual budgets are refused by every known adaptive-only model, but an
    /// unrecognized id keeps the permissive historical behavior.
    [[nodiscard]] constexpr bool rejects_manual_thinking() const noexcept {
        return known && !manual_thinking;
    }
};

/// Resolve the wire policy for a model id, alias, or `[1m]`-suffixed variant.
/// @p live carries the provider catalog's reasoning profile when it reported
/// one, and wins over the registry card because it describes the endpoint
/// actually serving the request.
[[nodiscard]] ClaudeWirePolicy claude_wire_policy(
    std::string_view model,
    const ModelReasoningProfile* live = nullptr);

/// Claude's model, reasoning, attribution and caching policy over Messages.
struct ClaudeSerializer {
    /// @p lineage, when given, adds Claude Code's conversation lineage: billing
    /// lineage fields, `metadata.user_id` (with an account id in
    /// `auth_properties`) and `diagnostics.previous_message_id`.
    /// @p advisor_tool_json, when given, is the provider's advisor declaration,
    /// already rendered as one JSON tool entry.
    /// @p server_fallback adds `fallbacks: "default"`: a refused turn is
    /// retried server-side on Anthropic's recommended fallback model.
    /// @p metadata_entrypoint adds `cc_entrypoint` to `metadata.user_id`; Claude
    /// Code writes that key only on non-first-party URLs.
    static std::string serialize(const ChatRequest& req, int default_max_tokens = kAnthropicDefaultMaxTokens,
                                 const ClaudeThinkingConfig& thinking = {},
                                 PromptCacheTtl cache_ttl = PromptCacheTtl::Standard,
                                 const claude::RequestLineage* lineage = nullptr,
                                 std::string_view advisor_tool_json = {},
                                 bool server_fallback = false,
                                 std::string_view metadata_entrypoint = {});

    /// The body before Claude Code's signature, for callers that reshape it.
    struct UnsignedBody {
        std::string payload;
        bool signs = false; ///< False when the caller supplied its own attribution.
    };
    static UnsignedBody serialize_unsigned(const ChatRequest& req,
                                           int default_max_tokens = kAnthropicDefaultMaxTokens,
                                           const ClaudeThinkingConfig& thinking = {},
                                           PromptCacheTtl cache_ttl = PromptCacheTtl::Standard,
                                           const claude::RequestLineage* lineage = nullptr,
                                           std::string_view advisor_tool_json = {},
                                           bool server_fallback = false,
                                           std::string_view metadata_entrypoint = {});
};

class ClaudeProtocol : public AnthropicProtocol {
public:
    /// @p threads, when given, lets the agent's conversation use Anthropic
    /// message threads; every clone shares it. Null sends every request whole.
    explicit ClaudeProtocol(ClaudeThinkingConfig thinking = {}, int default_max_tokens = kAnthropicDefaultMaxTokens,
                            PromptCacheTtlPolicy cache_ttl = {},
                            std::shared_ptr<claude_threads::ThreadSession> threads = {})
        // This wire asks the provider to drop the reasoning a changed request
        // prefix invalidated, so it can change the request's tools mid
        // conversation. Only the models whose requests carry that setting can
        // do it: the others reject a request whose prefix moved.
        : AnthropicProtocol(default_max_tokens,
                             std::make_shared<anthropic::AnthropicAdvisorSupport>(
                                 [](std::string_view model) {
                                     return claude_wire_policy(model)
                                         .reasoning_bound_to_prefix;
                                 })),
          thinking_(thinking), cache_ttl_(cache_ttl),
          thread_(std::move(threads)) {}
    /// Also plans the request as a thread create or continue when it may be
    /// one. Claude overrides neither media nor context preparation, so the
    /// request is final here.
    void prepare_request(ChatRequest& request) override;
    /// Allows server-side fallback for a model that has it, on the
    /// first-party Claude API only: other hosts may refuse the field.
    void prepare_context(ChatRequest& request, std::string_view base_url, const core::auth::AuthInfo& auth,
                         const std::function<bool()>& cancelled, const ProtocolRequester& requester) override;
    /// Walks the thread fallback ladder: continue -> create -> unthreaded.
    bool rebuilds_after_rejection(const HttpResponse& response) override;
    std::string model_id(std::string_view model) const override;
    bool accepts_legacy_continuation() const noexcept override { return true; }
    /// The body for the request's current thread plan; the whole request when
    /// it has none.
    std::string serialize(const ChatRequest& req) const override;
    cpr::Header build_headers(const core::auth::AuthInfo& auth) const override;
    /// Claude Code's identity with only the betas the credential needs: the
    /// message betas are refused by `/v1/models` (HTTP 400).
    cpr::Header build_model_catalog_headers(const core::auth::AuthInfo& auth) const override;
    /// Claude Code's messages URL carries `?beta=true`.
    std::string build_url(std::string_view base_url, std::string_view model) const override;
    /// Request-scoped Claude Code headers: session, prompt and client request ids.
    void prepare_headers(cpr::Header& headers, const ChatRequest& request, std::string_view base_url) override;
    ParseResult parse_event(std::string_view raw_event) override;
    std::optional<EncodedRequestBody> encode_request_body(std::string_view payload,
                                                          std::string_view url) const override;
    bool rejects_encoded_body(const HttpResponse& response) override;
    ReasoningCapabilities reasoning_capabilities(std::string_view model) const noexcept override;
    /// Anthropic documents the lifetime it is asked for (5 min, or 1 h with
    /// `"ttl":"1h"`), renews it on every hit, and keeps no server-side
    /// conversation state, so re-sending the last request keeps it warm. The
    /// profile is the conversation's: only its cache is watched while idle.
    PromptCacheProfile prompt_cache_profile(std::string_view model) const noexcept override;
    std::unique_ptr<ApiProtocolBase> clone() const override;
    void reset_state() override;
    /// A retry resends the already serialized payload, so the request-scoped
    /// header inputs (model, 1M context) must survive it.
    void reset_attempt_state() override;
    void on_response(const HttpResponse& response) override;
    void enrich_rate_limit(std::string_view base_url, const cpr::Header& headers,
                           const HttpResponse& response) override;
    /// The subscription's `/api/oauth/usage` windows, before any request.
    [[nodiscard]] QuotaReading refresh_rate_limit(std::string_view base_url,
                                          const cpr::Header& request_headers,
                                          std::string_view model) override;
    /// Claude Code's usage-limit reset grants, on the first-party API.
    std::shared_ptr<IUsageResets> usage_resets(
        std::string_view base_url, UsageResetCredentialSource credentials) const override;
    RateLimitInfo last_rate_limit() const noexcept override { return last_rate_limit_; }
    std::string format_error_message(const HttpResponse& response) const override;
    bool is_retryable(const HttpResponse& response) const noexcept override;
    /// `speed: "fast"` on the models the Claude API serves fast (Fable and
    /// Mythos 5.2, Opus 5.5, Opus 5 in preview); elsewhere also the models
    /// Claude on Google Cloud serves fast (Opus 5.6).
    [[nodiscard]] FastModeSupport fast_mode_support(const ChatRequest& request,
                                                    std::string_view base_url) const override;
    /// A fast-mode rate limit or capacity error (429/529) cools fast mode
    /// down; a 400/403/404 about fast mode, speed or usage credits turns it
    /// off for the model (platform.claude.com fast-mode#retries-and-fallbacks).
    [[nodiscard]] std::optional<FastModeRejection> fast_mode_rejection(
        const HttpResponse& response) const override;
private:
    ClaudeThinkingConfig thinking_;
    PromptCacheTtlPolicy cache_ttl_;
    bool request_uses_context_1m_ = false;
    bool request_structured_output_ = false;
    /// The request carries `fallbacks: "default"` and its beta.
    bool request_server_fallback_ = false;
    /// 2.1.353 sends advanced-tool-use only when tools are actually offered.
    bool request_tools_offered_ = true;
    /// Whether this request goes to api.anthropic.com. Claude Code sends its
    /// first-party telemetry headers and omits `cc_entrypoint` only there.
    bool request_first_party_ = true;
    std::string last_requested_model_;
    /// Filo conversation the request belongs to, and the lineage snapshot
    /// taken when it was prepared; both survive transport retries.
    std::string conversation_;
    claude::RequestLineage lineage_;
    std::string client_request_id_;
    int header_attempts_ = 0;
    /// The Claude Code version this request presents; a rejection naming a
    /// newer minimum is compared against it.
    std::string sent_version_ = claude::claude_code_version();
    RateLimitInfo last_rate_limit_;

    void settle_thread(const ParseResult& result) noexcept;

    /// This request's message thread; its session is shared by every clone.
    claude_threads::RequestThread thread_;
};
} // namespace core::llm::protocols
