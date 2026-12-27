#pragma once

#include "GeminiCodeAssistProtocol.hpp"

#include "../../auth/GoogleAntigravityIdentity.hpp"
#include "../AntigravityUsageClient.hpp"

#include <algorithm>

namespace core::llm::protocols {

/// Cloud Code Assist host the real Antigravity client uses; single source of
/// truth lives in core::auth::antigravity.
using core::auth::antigravity::kAntigravityEndpoint;

/// Latest Antigravity client release; single source of truth lives in
/// core::auth::antigravity so the control plane reports the same identity.
using core::auth::antigravity::kAntigravityClientVersion;

/// Per-wire-id Antigravity request constants, snapshotted from
/// `v1internal:fetchAvailableModels` as served to the real `antigravity/hub`
/// client. `model_enum` is the opaque `labels.model_enum` telemetry token the
/// client tags each request with (empty when the id carries none).
/// `max_output_tokens` is the fixed `generationConfig.maxOutputTokens` the
/// client sends for that SKU, independent of the thinking budget.
/// `thinking_level` is the catalog's `thinkingLevel` for a SKU whose id names
/// no level (`gemini-3-flash`), which the hub sends on every request; empty
/// when the id names its level or the snapshot does not know it.
struct AntigravityModelWireProfile {
    std::string_view model_enum;
    int max_output_tokens;
    std::string_view thinking_level = {};
};

/// Wire profile for a routed Antigravity model id, or `nullopt` when the id is
/// not one the hub client sends (in that case no telemetry label and no fixed
/// output cap are emitted).
[[nodiscard]] std::optional<AntigravityModelWireProfile>
antigravity_wire_profile(std::string_view model);

/// Lets the next prepare_context() make the once-per-process start-up calls.
void antigravity_reset_startup_calls_for_testing();

/// The `checkpoint-variant` experiment flag of a `listExperiments` reply
/// (`{"flags":[{"name":…,"stringValue":…}]}`); empty when it has none.
[[nodiscard]] std::string antigravity_checkpoint_variant(std::string_view list_experiments_body);

/// Longest server-suggested wait (`RetryInfo.retryDelay`) a retry honours;
/// gemini-cli gives up beyond its 30 s maximum backoff the same way.
inline constexpr int32_t kMaxHonouredRetryDelaySeconds = 30;

/// What a Google API error body (`{"error":{"details":[…]}}`, possibly
/// wrapped in an array) says about retrying: the `google.rpc.ErrorInfo`
/// reason (`MODEL_CAPACITY_EXHAUSTED`, `QUOTA_EXHAUSTED`, …) and the
/// `google.rpc.RetryInfo` delay, rounded up to whole seconds.
struct GoogleErrorVerdict {
    std::string reason;
    int32_t retry_delay_seconds = 0;
    /// A spent quota, or a delay past kMaxHonouredRetryDelaySeconds on
    /// anything but a capacity shortage.
    [[nodiscard]] bool terminal() const noexcept;
};

/// Empty verdict for a body that is not a Google error.
[[nodiscard]] GoogleErrorVerdict classify_google_error(std::string_view body);

/**
 * @brief Cloud Code Assist protocol variant used by the unofficial
 *        "Antigravity" OAuth strategy (see core::auth::GoogleAntigravityOAuthFlow).
 *
 * Same endpoint and response format as gemini_code_assist, but the request
 * mirrors the real `antigravity/hub` client:
 *  - envelope in the hub's own key order: `project`, `requestId`
 *    (`agent/<cascadeId>/<ms>/<trajectoryId>/<contents>`), `request`, `model`,
 *    `userAgent:"antigravity"`, `requestType:"agent"`. The ids are derived from
 *    the conversation (session id, else first user message) so they stay stable
 *    across turns without per-conversation protocol state; request-level
 *    `sessionId` is one signed 64-bit value per installation, and `labels` is
 *    alphabetical: `cascade_id`, `last_step_index`, `model_enum`, `request_id`,
 *    `root_cascade_id`, `trajectory_id`, `trajectory_source`, `used_claude`,
 *    `used_claude_conservative`, `used_non_gemini_model`, plus, from the second
 *    user turn on, `last_execution_id`: the id of the previous user turn's
 *    execution (the hub mints one UUID per user message), derived here from
 *    the conversation like the other ids;
 *  - `systemInstruction.role = "user"` and no `toolConfig`: the hub sends none;
 *  - one `functionDeclarations` element holding every tool, the
 *    thought-signature bypass on every replayed call part of Gemini 3+ turns,
 *    and the per-SKU fixed output cap (Claude falls back to the 128000
 *    ceiling);
 *  - Claude turns replayed as the hub does: each turn's thinking as a leading
 *    `thought` part, its signature on the part after it, and tool results as
 *    `user` turns;
 *  - `thinkingLevel` as the hub sends it: the level the SKU's id names
 *    (`xhigh` as the number 100), else the catalog's level from the snapshot;
 *  - thinking-level families: the backend sells `claude-opus-5-5` & co. as one
 *    SKU per level (`-low` / `-medium` / `-high`). The catalog folds them into
 *    one model, this protocol reports an effort ladder for it, and the request
 *    goes to the SKU of the level the session's effort selects (see
 *    AntigravityModelTraits). The SKU id, its `model_enum` and `thinkingLevel`
 *    therefore always agree;
 *  - `User-Agent` identifying the Antigravity hub and nothing else: the real
 *    client sends no `X-Goog-Api-Client` / `Client-Metadata` on these calls,
 *    so neither does Filo;
 *  - retries: capacity shortages (`MODEL_CAPACITY_EXHAUSTED`) and other
 *    429/5xx are retried on a ~1.5 min ladder that honours a short
 *    `RetryInfo` delay; a spent quota (`QUOTA_EXHAUSTED`) fails at once;
 *  - one host: every attempt goes to the daily host. The hub's failover
 *    host, `daily-cloudcode-pa.sandbox.googleapis.com`, is restricted to
 *    Google-internal users (UberProxy 403, "Sandbox Service Lockdown",
 *    observed 2026-12-25), so a retry there only replaced the real error;
 *  - plan usage: after each response the 5-hour and weekly windows of the
 *    quota group the SKU belongs to are read (`retrieveUserQuota` and
 *    `retrieveUserQuotaSummary`, see AntigravityUsageClient) for the status bar;
 *  - AI credits: with CreditSpending::AllowCredits (the hub's "Use AI
 *    credits" setting) every generate envelope, the title request included,
 *    ends in `enabledCreditTypes:["GOOGLE_ONE_AI"]`, so the backend may bill
 *    Google One AI credits once the plan quota is spent. The hub never
 *    retries a spent quota with credits on its own, and neither does Filo.
 *    The `remainingCredits` a response reports become the status bar's
 *    supplemental credits.
 *
 * This is an unofficial, ToS-violating integration path. See
 * GoogleAntigravityOAuthFlow.hpp for details.
 */
class GeminiAntigravityProtocol : public GeminiCodeAssistProtocol {
public:
    /// `usage` defaults to the shared per-account quota reader.
    explicit GeminiAntigravityProtocol(CreditSpending credits = CreditSpending::PlanOnly,
                                       std::shared_ptr<antigravity::IUsageSource> usage = {});

    void prepare_request(ChatRequest& request) override;
    /// The hub's calls around generation, all best-effort: once per process
    /// the start-up reads (prepare_account), unless the provider made them
    /// when it loaded the model's card; for a new agent
    /// conversation (`continue_open_turns`) `writeTrajectoryAcls`, then the
    /// Flash Lite title request.
    void prepare_context(ChatRequest& request, std::string_view base_url,
                         const core::auth::AuthInfo& auth,
                         const std::function<bool()>& cancelled,
                         const ProtocolRequester& requester) override;
    /// Until the start-up reads have been made in this process.
    [[nodiscard]] bool account_pending() const noexcept override;
    /// Once per process, as the hub at start-up before its catalog:
    /// `loadCodeAssist`, `fetchUserInfo` (twice) and `listExperiments`, whose
    /// `checkpoint-variant` flag it keeps (compaction_limit_variant()).
    void prepare_account(std::string_view base_url, const core::auth::AuthInfo& auth,
                         const std::function<bool()>& cancelled,
                         const ProtocolRequester& requester) override;
    [[nodiscard]] std::string serialize(const ChatRequest& req) const override;
    /// Only for the hub's non-Gemini models (GeminiRequestExtras::replay_signed_thoughts).
    [[nodiscard]] bool replays_reasoning_text(
        const Message& message, std::string_view model) const noexcept override {
        return !model.starts_with("gemini-") && message.reasoning_protocol == "gemini"
            && std::ranges::contains(message.continuation_items,
                                     kThoughtSignatureContinuationKind, &ContinuationItem::kind);
    }
    /// The hub sends a tool's image inside its `functionResponse.parts`, for
    /// Gemini and Claude models alike, not as a following user message.
    [[nodiscard]] ToolResultMediaPlacement tool_result_media() const noexcept override {
        return ToolResultMediaPlacement::native;
    }
    /// Also keeps the AI credits balance a response reports.
    [[nodiscard]] ParseResult parse_event(std::string_view raw_event) override;
    [[nodiscard]] cpr::Header build_headers(const core::auth::AuthInfo& auth) const override;
    /// The hub's own headers: unlike other catalogs, no `Accept`.
    [[nodiscard]] cpr::Header build_model_catalog_headers(
        const core::auth::AuthInfo& auth) const override;
    void prepare_headers(cpr::Header& headers, const ChatRequest& request,
                         std::string_view base_url) override;
    void on_response(const HttpResponse& response) override;
    void enrich_rate_limit(std::string_view base_url, const cpr::Header& headers,
                           const HttpResponse& response) override;
    [[nodiscard]] RateLimitInfo last_rate_limit() const noexcept override;
    /// Transport errors, 408, and 429/5xx unless the body says the quota is
    /// spent (see GoogleErrorVerdict::terminal).
    [[nodiscard]] bool is_retryable(const HttpResponse& response) const noexcept override;
    /// Long enough to ride out a model's capacity shortage.
    [[nodiscard]] transport::RetryPolicy stream_retry_policy() const noexcept override;
    [[nodiscard]] std::string_view name() const noexcept override { return "gemini_antigravity"; }
    /// The account's `checkpoint-variant` flag (e.g. `claude-1m_840k`), which
    /// selects each model's `CASCADE_USE_EXPERIMENT_CHECKPOINTER/<variant>`
    /// limit as the hub does. Shared by the process like the start-up calls
    /// that read it; empty before them.
    [[nodiscard]] std::string compaction_limit_variant() const override;
    /// An effort ladder for a family the wire-profile snapshot sells at several
    /// thinking levels; empty for single SKUs.
    [[nodiscard]] ReasoningCapabilities reasoning_capabilities(
        std::string_view model) const noexcept override;
    /// The live Code Assist catalog says which levels a family is sold at; a
    /// curated card for the same id (the Anthropic `claude-opus-5-5`) does not
    /// describe this endpoint.
    [[nodiscard]] bool uses_provider_reasoning_catalog() const noexcept override { return true; }
    /// The hub serves `v1internal:fetchAvailableModels`, so discovery works.
    [[nodiscard]] bool supports_model_catalog() const noexcept override { return true; }

    [[nodiscard]] std::unique_ptr<ApiProtocolBase> clone() const override {
        return std::make_unique<GeminiAntigravityProtocol>(*this);
    }

private:
    /// The envelope's closing fields after `model`: userAgent, requestType
    /// and, when credits may be spent, enabledCreditTypes.
    [[nodiscard]] std::string envelope_tail(std::string_view request_type) const;

    CreditSpending credits_;
    std::shared_ptr<antigravity::IUsageSource> usage_;
    /// SKU and Code Assist project of the request this clone is streaming,
    /// latched by prepare_request() so the quota read matches the wire.
    std::string wire_model_;
    std::string project_;
    RateLimitInfo rate_limit_;
    /// The latest `remainingCredits` of this stream; kept apart from
    /// rate_limit_, which each response and quota read replaces.
    std::optional<SupplementalCredits> remaining_credits_;
};

/// The Google One AI credits a Code Assist response reports in
/// `remainingCredits` (`[{creditType, creditAmount,
/// minimumCreditAmountForUsage}]`, int64 as strings); nullopt when the body
/// names none.
[[nodiscard]] std::optional<SupplementalCredits> parse_remaining_ai_credits(
    std::string_view response_json);

} // namespace core::llm::protocols
