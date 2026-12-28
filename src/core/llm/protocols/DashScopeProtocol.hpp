#pragma once

/**
 * @file DashScopeProtocol.hpp
 * @brief Alibaba Cloud DashScope extension of the OpenAI wire protocol.
 *
 * DashScopeProtocol wraps the OpenAI Chat Completions wire format for the
 * Alibaba Cloud DashScope service, the inference backend for all Qwen model
 * variants.  DashScope exposes an OpenAI-compatible endpoint at:
 *
 *   https://dashscope.aliyuncs.com/compatible-mode/v1
 *
 * and adds several proprietary extensions handled here:
 *
 * ## Prompt Caching
 * Activated server-side via `X-DashScope-CacheControl: enable`.  This header
 * is always included — the server caches the system prompt and any repeated
 * context prefix automatically, with no changes required to the request body.
 *
 * ## Thinking Mode (Qwen3 models)
 * Hybrid Qwen models (qwen3.7-plus, qwen3-max, etc.) support extended thinking
 * via `enable_thinking: true` + `thinking_budget: <N>` in the request body.
 * The streaming response then carries `delta.reasoning_content` chunks before
 * the regular `delta.content` chunks — identical to Kimi K2.5 thinking tokens.
 * Pass a non-zero `thinking_budget` to the constructor to enable this mode.
 *
 * ## Rate Limit Headers
 * DashScope returns both its own naming convention and the OpenAI-standard
 * naming.  Both variants are tried when extracting rate-limit information.
 *
 * ## Authentication
 * `Authorization: Bearer <QWEN_API_KEY>`
 *
 * ## Base URL
 * `https://dashscope.aliyuncs.com/compatible-mode/v1`
 *
 * @par Extending
 * Additional Qwen-specific fields (e.g. repetition_penalty) can be injected
 * by further subclassing and overriding `append_extra_fields()`.
 */

#include "OpenAIProtocol.hpp"
#include "ThinkingTagLeak.hpp"
#include "OpenAIResponsesProtocol.hpp"
#include <functional>

namespace core::llm::protocols {

struct DashScopeRequestLifecycle {
    std::function<void(ChatRequest&)> prepare;
    std::function<void(int, std::string_view)> failure;
    std::function<void(int32_t)> prompt_usage;
};

enum class DashScopeDeployment {
    Standard,
    TokenPlan,
};

/**
 * @brief Alibaba Cloud DashScope protocol — OpenAI format + DashScope extensions.
 *
 * ## Features
 * - Inherits full OpenAI Chat Completions wire compatibility
 * - Adds `X-DashScope-CacheControl: enable` for transparent prompt caching
 * - Adds `X-DashScope-UserAgent` for client telemetry
 * - Injects `enable_thinking` + `thinking_budget` for Qwen3 thinking mode
 * - Extracts `reasoning_content` from streaming deltas (thinking tokens)
 * - Handles both DashScope and OpenAI-standard rate-limit header names
 * - DashScope-specific error messages with actionable guidance
 *
 * ## Usage
 * @code{.cpp}
 * // Thinking mode: 8 K budget
 * auto protocol = std::make_unique<DashScopeProtocol>(8192);
 *
 * // Plain text / tool calling (no thinking)
 * auto protocol = std::make_unique<DashScopeProtocol>();
 * @endcode
 */
class DashScopeProtocol : public OpenAIProtocol {
public:
    /**
     * @param thinking_budget  Token budget for Qwen3 extended thinking.
     *                         Zero (default) leaves the budget to the provider.
     *                         Only takes effect on models that support it
     *                         (qwen3.7-plus, qwen3-max, qwen3-plus, etc.).
     *                         Coder models and unknown aliases receive no
     *                         unsupported thinking fields.
     * @param full_effort_ladder  Alibaba Model Studio hosts (aliyuncs.com)
     *                         serve qwen3.8-max/flash with all five tiers
     *                         (low/medium/high/xhigh/max), as Qwen Code's
     *                         presets declare. QwenCloud hosts offer only
     *                         low/medium/xhigh.
     * @param tool_stream      The endpoint streams tool arguments on request
     *                         (is_dashscope_tool_stream_endpoint). Streaming
     *                         requests with tools then ask for it on the
     *                         models that support it, like Qwen Code.
     */
    explicit DashScopeProtocol(int thinking_budget = 0,
                               std::string default_effort = {},
                               DashScopeDeployment deployment = DashScopeDeployment::Standard,
                               DashScopeRequestLifecycle lifecycle = {},
                               bool full_effort_ladder = false,
                               bool tool_stream = false)
        : OpenAIProtocol(/*stream_usage=*/true)  // DashScope supports usage in stream
        , thinking_budget_(thinking_budget)
        , default_effort_(std::move(default_effort))
        , deployment_(deployment)
        , lifecycle_(std::move(lifecycle))
        , full_effort_ladder_(full_effort_ladder)
        , tool_stream_(tool_stream) {}

    [[nodiscard]] std::string_view name() const noexcept override { return "dashscope"; }
    [[nodiscard]] bool replays_reasoning_text(
        const Message& message, std::string_view) const noexcept override {
        return message.reasoning_from(name());
    }
    [[nodiscard]] ReasoningCapabilities reasoning_capabilities(
        std::string_view model) const noexcept override;
    [[nodiscard]] PromptCacheProfile prompt_cache_profile(
        std::string_view model) const noexcept override;
    /// Qwen-Omni's compatible-mode audio part is unverified here, so no
    /// recording is sent.
    [[nodiscard]] AudioInputPolicy audio_input() const noexcept override { return {}; }

    [[nodiscard]] std::unique_ptr<ApiProtocolBase> clone() const override {
        return std::make_unique<DashScopeProtocol>(
            thinking_budget_, default_effort_, deployment_, lifecycle_, full_effort_ladder_,
            tool_stream_);
    }

    [[nodiscard]] std::string serialize(const ChatRequest& req) const override;
    void prepare_request(ChatRequest& request) override;
    [[nodiscard]] bool requires_terminal_event() const noexcept override { return true; }
    [[nodiscard]] ParseResult parse_event(std::string_view event) override;
    void reset_state() override;

    // ── Request building ─────────────────────────────────────────────────────

    /**
     * @brief Build HTTP headers, adding DashScope-specific headers.
     *
     * Extends the base OpenAI headers with:
     * - `X-DashScope-CacheControl: enable`   — activates server-side prompt caching
     * - `X-DashScope-UserAgent: filo/0.1`    — client identification for telemetry
     *
     * @param auth  Resolved auth info (Bearer token from QWEN_API_KEY).
     */
    [[nodiscard]] cpr::Header build_headers(const core::auth::AuthInfo& auth) const override;

    // ── Response lifecycle ───────────────────────────────────────────────────

    // The Qwen parser augments shared text/tool parsing with stop reasons,
    // terminal-event checks, and provider-owned stream errors.

    /**
     * @brief Extract DashScope rate-limit headers from the HTTP response.
     *
     * Tries both DashScope-native names and OpenAI-standard names:
     * - `x-ratelimit-requests-limit`   / `x-ratelimit-limit-requests`
     * - `x-ratelimit-requests-remaining` / `x-ratelimit-remaining-requests`
     * - `x-ratelimit-tokens-limit`     / `x-ratelimit-limit-tokens`
     * - `x-ratelimit-tokens-remaining` / `x-ratelimit-remaining-tokens`
     * - `retry-after`
     */
    void on_response(const HttpResponse& response) override;

    /**
     * @brief Returns a human-readable, DashScope-specific error message.
     *
     * Parses DashScope's JSON error body (`code` + `message` fields) and maps
     * HTTP status codes to actionable guidance.
     */
    [[nodiscard]] std::string format_error_message(const HttpResponse& response) const override;

    /**
     * @brief Returns true for status codes that warrant automatic retry.
     *
     * Retryable: 429, 500, 502, 503, 504.
     * Non-retryable: 400, 401, 403, 404.
     */
    [[nodiscard]] bool is_retryable(const HttpResponse& response) const noexcept override;

    [[nodiscard]] RateLimitInfo last_rate_limit() const noexcept override {
        return last_rate_limit_;
    }

protected:
    /**
     * @brief Inject Qwen3 thinking-mode fields when `thinking_budget_ > 0`.
     *
     * Appends `,"enable_thinking":true,"thinking_budget":<N>` when the budget
     * is positive and the selected model advertises Qwen reasoning controls.
     * Non-Qwen models sharing the DashScope endpoint receive no Qwen-only
     * fields.
     */
    void append_extra_fields(std::string& payload, const ChatRequest& req) const override;

private:
    std::string stop_reason_;
    std::vector<ToolCall> pending_tool_calls_;
    /// Thinking written into the answer as tags (Qwen Code PROTOCOL_TAG_LEAK).
    ThinkingTagLeakGuard tag_guard_;
    bool stream_rate_limit_seen_ = false;
    int           thinking_budget_;  ///< 0 = provider default; >0 = thinking token budget
    std::string   default_effort_;   ///< Provider default used when the turn is auto.
    DashScopeDeployment deployment_ = DashScopeDeployment::Standard;
    RateLimitInfo last_rate_limit_;  ///< Populated by on_response()
    DashScopeRequestLifecycle lifecycle_;
    bool full_effort_ladder_ = false;
    bool tool_stream_ = false;
};

/**
 * Qwen Cloud implementation of the OpenAI Responses API.
 *
 * This remains an explicit, standalone integration for endpoints that expose
 * Responses. The normal Token Plan agent path is owned by
 * DashScopeTokenPlanProtocol and follows Qwen Code's Chat Completions pipeline.
 */
class DashScopeResponsesProtocol final : public OpenAIResponsesProtocol {
public:
    [[nodiscard]] bool uses_provider_reasoning_catalog() const noexcept override { return false; }
    [[nodiscard]] std::unique_ptr<ModelCatalogProvider> model_catalog(
        std::string_view provider_name) const override;
    struct Options {
        std::string default_effort = "high";
        bool enable_hosted_tools = true;
        DashScopeDeployment deployment = DashScopeDeployment::TokenPlan;
        DashScopeRequestLifecycle lifecycle = {};
        bool full_effort_ladder = false; ///< See DashScopeProtocol.
    };

    DashScopeResponsesProtocol();
    explicit DashScopeResponsesProtocol(Options options);

    [[nodiscard]] std::string serialize(const ChatRequest& req) const override;
    void prepare_request(ChatRequest& request) override;
    [[nodiscard]] cpr::Header build_headers(const core::auth::AuthInfo& auth) const override;
    [[nodiscard]] std::string format_error_message(const HttpResponse& response) const override;
    [[nodiscard]] bool is_retryable(const HttpResponse& response) const noexcept override;
    void on_response(const HttpResponse& response) override;
    [[nodiscard]] RateLimitInfo last_rate_limit() const noexcept override {
        return response_rate_limit_;
    }
    [[nodiscard]] bool requires_terminal_event() const noexcept override { return true; }
    [[nodiscard]] ParseResult parse_event(std::string_view event) override;
    void reset_state() override;
    void reset_attempt_state() override { reset_state(); }
    [[nodiscard]] std::string_view name() const noexcept override {
        return "dashscope_responses";
    }
    [[nodiscard]] ReasoningCapabilities reasoning_capabilities(
        std::string_view model) const noexcept override;
    [[nodiscard]] std::unique_ptr<ApiProtocolBase> clone() const override {
        auto cloned = std::make_unique<DashScopeResponsesProtocol>(
            options_);
        share_continuity_state_with(*cloned);
        return cloned;
    }

protected:
    // DashScope buffers tools until completion and owns their replay shape.
    [[nodiscard]] bool preserves_output_messages() const noexcept override { return false; }
    // Qwen continues a stored response; serialize() then sends only the
    // messages after it.
    [[nodiscard]] ConversationContextStrategy conversation_context_strategy()
        const noexcept override {
        return ConversationContextStrategy::StatefulPreviousResponse;
    }

private:
    Options options_;
    RateLimitInfo response_rate_limit_;
    bool stream_rate_limit_seen_ = false;
    std::string session_id_;
    std::vector<ToolCall> pending_tool_calls_;
};

/**
 * Token Plan adapter for Alibaba's OpenAI-compatible Chat Completions API.
 *
 * Qwen Code uses Chat Completions for its normal agent generation pipeline.
 * Keeping that choice in this provider-specific adapter prevents Token Plan
 * policy from leaking into the shared OpenAI serializer while retaining the
 * plan's quota/error handling in one place.
 */
class DashScopeTokenPlanProtocol final : public ApiProtocolBase {
public:
    struct Options {
        int thinking_budget = 0;
        std::string default_effort = "high";
        DashScopeRequestLifecycle lifecycle = {};
        bool full_effort_ladder = false; ///< See DashScopeProtocol.
        bool tool_stream = false;        ///< See DashScopeProtocol.
    };

    DashScopeTokenPlanProtocol();
    explicit DashScopeTokenPlanProtocol(Options options);

    [[nodiscard]] std::string serialize(const ChatRequest& req) const override;
    [[nodiscard]] cpr::Header build_headers(
        const core::auth::AuthInfo& auth) const override;
    [[nodiscard]] std::string build_url(
        std::string_view base_url,
        std::string_view model) const override;
    [[nodiscard]] std::string_view event_delimiter() const noexcept override;
    [[nodiscard]] ParseResult parse_event(std::string_view raw_event) override;
    [[nodiscard]] std::string_view name() const noexcept override {
        return "dashscope_token_plan";
    }
    [[nodiscard]] ReasoningCapabilities reasoning_capabilities(
        std::string_view model) const noexcept override;
    [[nodiscard]] std::unique_ptr<ApiProtocolBase> clone() const override;

    void prepare_request(ChatRequest& request) override;
    [[nodiscard]] bool requires_terminal_event() const noexcept override {
        return delegate_->requires_terminal_event();
    }
    [[nodiscard]] bool replays_reasoning_text(
        const Message& message, std::string_view model) const noexcept override {
        return delegate_->replays_reasoning_text(message, model);
    }
    [[nodiscard]] ToolIdFormat tool_id_format() const noexcept override {
        return delegate_->tool_id_format();
    }
    [[nodiscard]] PromptCacheProfile prompt_cache_profile(
        std::string_view model) const noexcept override {
        return delegate_->prompt_cache_profile(model);
    }
    [[nodiscard]] AudioInputPolicy audio_input() const noexcept override {
        return delegate_->audio_input();
    }
    void on_response(const HttpResponse& response) override;
    [[nodiscard]] std::string format_error_message(
        const HttpResponse& response) const override;
    [[nodiscard]] bool is_retryable(
        const HttpResponse& response) const noexcept override;
    [[nodiscard]] RateLimitInfo last_rate_limit() const noexcept override;
    void reset_state() override;

private:
    DashScopeTokenPlanProtocol(
        Options options,
        std::unique_ptr<ApiProtocolBase> delegate);

    Options options_;
    std::unique_ptr<ApiProtocolBase> delegate_;

};

} // namespace core::llm::protocols
