#pragma once

/**
 * @file MimoProtocol.hpp
 * @brief Xiaomi MiMo Chat Completions contract on top of the OpenAI wire format.
 *
 * MiMo is OpenAI-compatible, but the MiMo model gateway adds vendor behavior
 * that must stay on this subclass:
 *   - thinking is on by default and toggled with `thinking:{type}`; there is
 *     no effort scale, and reasoning tokens count against
 *     `max_completion_tokens`
 *   - prefix caching is automatic, so the stable prompt leads and the
 *     per-turn system state trails the conversation (a cache hit costs
 *     1/120 of a miss)
 *   - `X-Mimo-Source` identifies the client to the Token Plan gateway, and
 *     `x-session-affinity` the conversation
 *   - plan credits and account balance are served by `/platform/token_plan`
 *     and `/platform/balance`, never by chat responses
 *   - moderation (421) and risk-control (441) blocks arrive under HTTP 400,
 *     with the real reason in `error.param` rather than `error.message`
 *   - cold-path time-to-first-token after a context rebuild can approach five
 *     minutes, so the idle budget is far wider than the OpenAI default
 */

#include "OpenAIProtocol.hpp"
#include "../MimoUsageClient.hpp"
#include "../UsagePrefetch.hpp"

#include <chrono>
#include <memory>
#include <utility>

namespace core::llm::protocols {

/**
 * MiMo Code's DEFAULT_OPENAI_HEADER_TIMEOUT (300s) and DEFAULT_CHUNK_TIMEOUT
 * (480s). The wide inactivity budget is deliberate: it bounds a single-attempt
 * SSE stall on a gateway whose cold path can go minutes without a chunk.
 */
[[nodiscard]] inline transport::StreamTimeoutPolicy
mimo_stream_timeouts() noexcept {
    return {
        .response_start = std::chrono::seconds(300),
        .inactivity = std::chrono::seconds(480),
    };
}

class MimoProtocol final : public OpenAIProtocol {
public:
    /// Stream usage is always requested so Token Plan consumption is visible.
    /// The provider-configured effort arrives in `ChatRequest::effort` (the
    /// provider applies it when the session names none), like every protocol.
    explicit MimoProtocol(std::shared_ptr<IMimoUsageSource> usage = {})
        : OpenAIProtocol(/*stream_usage=*/true),
          usage_(usage ? std::move(usage) : make_mimo_usage_source()) {}

    [[nodiscard]] std::string serialize(const ChatRequest& req) const override;
    [[nodiscard]] std::string_view name() const noexcept override { return "mimo"; }

    /// Thinking is an on/off switch for MiMo models: `/effort off` disables
    /// it and every other level maps to on.
    [[nodiscard]] ReasoningCapabilities reasoning_capabilities(
        std::string_view model) const noexcept override;

    /// MP3, WAV, FLAC, M4A and OGG, each at most 50 MB of base64 (the
    /// gateway answers HTTP 400 for AAC and AIFF).
    [[nodiscard]] AudioInputPolicy audio_input() const noexcept override;

    /// A base64 video is at most 50 MB (video understanding guide).
    [[nodiscard]] std::uintmax_t max_inline_video_bytes() const noexcept override;

    /// Prefix caching is automatic and publishes no lifetime, so the generic
    /// estimate stands; a request that continues the last one reads its
    /// prefix, which lets a summary be asked from the warm cache.
    [[nodiscard]] PromptCacheProfile prompt_cache_profile(
        std::string_view model) const noexcept override {
        auto profile = OpenAIProtocol::prompt_cache_profile(model);
        profile.continuation_reads = true;
        return profile;
    }

    [[nodiscard]] transport::StreamTimeoutPolicy stream_timeouts()
        const noexcept override {
        return mimo_stream_timeouts();
    }

    /// MiMo Code waits out rate limits and server errors from 2 s doubling to
    /// 30 s (session/retry.ts), without end by default. Its bounded budget,
    /// eight retries, is used here so a dead gateway still fails the turn.
    [[nodiscard]] transport::RetryPolicy stream_retry_policy()
        const noexcept override {
        transport::RetryPolicy policy;
        policy.max_retries = 8;
        policy.initial_backoff = std::chrono::seconds(2);
        policy.maximum_backoff = std::chrono::seconds(30);
        return policy;
    }

    [[nodiscard]] cpr::Header build_headers(
        const core::auth::AuthInfo& auth) const override;
    [[nodiscard]] std::string format_error_message(
        const HttpResponse& response) const override;
    /// An `insufficient_quota` error is final; retrying it only burns time.
    [[nodiscard]] bool is_retryable(
        const HttpResponse& response) const noexcept override;

    /// Adds MiMo Code's `x-session-affinity` and starts the quota reading.
    void prepare_headers(cpr::Header& headers,
                         const ChatRequest& request,
                         std::string_view base_url) override;

    void on_response(const HttpResponse& response) override;
    /// MiMo answers chat requests with no plan state, so the account's credits
    /// (Token Plan) or balance (pay-as-you-go) are read beside them.
    void enrich_rate_limit(std::string_view base_url,
                           const cpr::Header& request_headers,
                           const HttpResponse& response) override;
    [[nodiscard]] QuotaReading refresh_rate_limit(std::string_view base_url,
                                                  const cpr::Header& request_headers,
                                                  std::string_view model) override;
    [[nodiscard]] RateLimitInfo last_rate_limit() const noexcept override {
        return rate_limit_;
    }

    /// A clone shares the usage source, never a reading.
    [[nodiscard]] std::unique_ptr<ApiProtocolBase> clone() const override {
        return std::make_unique<MimoProtocol>(usage_);
    }

protected:
    /// The documented spelling: `input_audio.data` is a `data:` URL.
    [[nodiscard]] Serializer::AudioPartShape audio_part_shape() const noexcept override {
        return Serializer::AudioPartShape::DataUrl;
    }

private:
    void merge_usage(RateLimitInfo usage);

    std::shared_ptr<IMimoUsageSource> usage_;
    UsagePrefetch usage_prefetch_;
    RateLimitInfo rate_limit_;
};

} // namespace core::llm::protocols
