#pragma once

/**
 * @file OpenAIProtocol.hpp
 * @brief OpenAI Chat Completions wire protocol (and base for compatible APIs).
 *
 * OpenAIProtocol covers every service that speaks the OpenAI Chat Completions
 * wire format without modification:
 *   - OpenAI (`api.openai.com`)
 *   - DeepSeek (`api.deepseek.com`)
 *   - Groq, Together AI, Fireworks AI, OpenRouter
 *   - llama.cpp HTTP server, LM Studio, vLLM, Jan
 *   - Any other OpenAI-compatible endpoint
 *
 * Vendor quirks that require extra JSON fields are handled by subclassing
 * and overriding protocol behavior in a dedicated subclass (for example,
 * `MistralProtocol`, `GrokProtocol`, or `KimiProtocol`).
 */

#include "ApiProtocol.hpp"
#include <string>
#include <vector>

namespace core::llm::protocols {

[[nodiscard]] constexpr bool is_openai_retryable_status(
    int status_code) noexcept {
    return status_code == 408 || status_code == 409 || status_code == 429
        || status_code == 500 || status_code == 502 || status_code == 503
        || status_code == 504 || status_code == 529;
}

/**
 * @brief Parse a single SSE data-line JSON chunk from any OpenAI-compatible API.
 *
 * Shared by OpenAI, Grok, Mistral, Kimi, and any other service that speaks the
 * OpenAI Chat Completions wire format.  Pure function — no side effects.
 *
 * @param json_str  The JSON string after stripping the leading `"data: "` prefix.
 * @return `{content, tool_calls, reasoning_content, finish_reason}`.
 * Reasoning captures the `delta.reasoning_content` field emitted by
 * OpenAI-compatible thinking models (e.g. DeepSeek-R1, Qwen-thinking via
 * OpenRouter) so the TUI can surface it in the reasoning disclosure. The
 * finish reason is the provider's own statement that the attempt closed; it
 * travels with the chunk so the transport learns it from the same parse.
 * All fields empty on malformed or no-op input.
 */
struct OpenAIChatChunk {
    std::string              content;
    std::vector<ToolCall>    tool_calls;
    std::string              reasoning_content;
    std::string              finish_reason;
};

[[nodiscard]] OpenAIChatChunk parse_openai_sse_chunk(std::string_view json_str);

/**
 * Map an OpenAI-compatible finish reason to Filo's vocabulary.
 *
 * "length" is a truncated answer, "tool_calls" is a tool turn, and
 * "content_filter" is a refusal; anything else is kept as the provider
 * named it.
 */
[[nodiscard]] std::string map_openai_finish_reason(std::string_view reason);

/** OpenAI-native model reasoning policy shared by both OpenAI wire APIs. */
[[nodiscard]] ReasoningCapabilities openai_reasoning_capabilities(
    std::string_view model) noexcept;

/** Normalize a requested effort against an explicit provider/model policy. */
[[nodiscard]] std::string normalize_openai_reasoning_effort(
    std::string_view requested,
    ReasoningCapabilities capabilities);

/**
 * @brief OpenAI Chat Completions wire protocol.
 *
 * **Request**: `POST {base_url}/chat/completions` with a JSON body produced
 * by `Serializer::serialize()`.  When streaming and `stream_usage` is true,
 * `stream_options: {include_usage: true}` is appended so the final SSE chunk
 * carries token counts.
 *
 * **Response**: SSE stream, `\n\n`-delimited events with `data: {json}` lines.
 * Tool calls are streamed incrementally; the `index` field disambiguates
 * parallel calls.  `data: [DONE]` terminates the stream.
 *
 * **Auth**: credentials injected as-is from AuthInfo (typically
 * `Authorization: Bearer <key>` produced by ApiKeyCredentialSource::as_bearer).
 *
 * @par Extending for a vendor quirk
 * @code{.cpp}
 * class DeepSeekProtocol : public OpenAIProtocol {
 * protected:
 *     void append_extra_fields(std::string& payload,
 *                              const ChatRequest& req) const override {
 *         // DeepSeek supports a "reasoning_content" response field;
 *         // no request-side extension needed for now.
 *     }
 * public:
 *     std::string_view name() const noexcept override { return "deepseek"; }
 *     std::unique_ptr<ApiProtocolBase> clone() const override {
 *         return std::make_unique<DeepSeekProtocol>(*this);
 *     }
 * };
 * @endcode
 */
class OpenAIProtocol : public ApiProtocolBase {
public:
    /**
     * @param stream_usage  Append `stream_options:{include_usage:true}` to
     *                      streaming requests.  Set to `true` for the OpenAI
     *                      built-in endpoint; leave `false` for third-party
     *                      OpenAI-compatible APIs that may not support it.
     * @param system_prompt_layout  Whether this endpoint accepts dynamic
     *                              system state after the conversation.
     */
    explicit OpenAIProtocol(
        bool stream_usage = false,
        Serializer::SystemPromptLayout system_prompt_layout =
            Serializer::SystemPromptLayout::Leading)
        : stream_usage_(stream_usage), system_prompt_layout_(system_prompt_layout) {}

    [[nodiscard]] std::string   serialize(const ChatRequest& req) const override;
    [[nodiscard]] cpr::Header   build_headers(const core::auth::AuthInfo& auth) const override;
    [[nodiscard]] std::string   build_url(std::string_view base_url,
                                          std::string_view model) const override;

    [[nodiscard]] std::string_view event_delimiter() const noexcept override { return "\n\n"; }
    [[nodiscard]] ParseResult      parse_event(std::string_view raw_event) override;
    [[nodiscard]] std::string_view name()  const noexcept override { return "openai"; }
    /// Chat Completions refuses a `tool_calls[].id` longer than 40
    /// characters (`string_above_max_length`), which Filo's own fallback ids
    /// (`call_` + UUID, 41) and several providers' ids exceed.
    [[nodiscard]] ToolIdFormat tool_id_format() const noexcept override {
        return {.max_length = 40};
    }
    [[nodiscard]] ReasoningCapabilities reasoning_capabilities(
        std::string_view model) const noexcept override {
        return openai_reasoning_capabilities(model);
    }
    /// OpenAI Chat Completions audio: WAV or MP3 recordings, within the
    /// Responses API's limits. A vendor whose endpoint takes other formats
    /// or another part shape overrides this and audio_part_shape().
    [[nodiscard]] AudioInputPolicy audio_input() const noexcept override;

    void on_response(const HttpResponse& response) override;
    [[nodiscard]] bool is_retryable(
        const HttpResponse& response) const noexcept override;
    [[nodiscard]] RateLimitInfo last_rate_limit() const noexcept override { return last_rate_limit_; }

    [[nodiscard]] std::unique_ptr<ApiProtocolBase> clone() const override {
        return std::make_unique<OpenAIProtocol>(stream_usage_, system_prompt_layout_);
    }

protected:
    /**
     * @brief Extension point for vendor-specific top-level JSON fields.
     *
     * Called during `serialize()` after all base fields have been written to
     * @p payload but **before** the closing `}`.  Override to append one or
     * more `,"key":value` pairs.  The default implementation is a no-op.
     *
     * @param payload  JSON string being assembled (no closing `}` yet).
     * @param req      The original ChatRequest.
     */
    virtual void append_extra_fields([[maybe_unused]] std::string&      payload,
                                     [[maybe_unused]] const ChatRequest& req) const {}

    /// How this endpoint's `input_audio` part carries a recording.
    [[nodiscard]] virtual Serializer::AudioPartShape audio_part_shape() const noexcept {
        return Serializer::AudioPartShape::Base64AndFormat;
    }

    /// The serializer options every request of this wire starts from, so a
    /// subclass that adds its own cannot drop the audio it carries.
    [[nodiscard]] Serializer::Options serializer_options() const;

    bool stream_usage_ = false; ///< Whether to request usage in the stream.

private:
    Serializer::SystemPromptLayout system_prompt_layout_;
    RateLimitInfo last_rate_limit_;
};

} // namespace core::llm::protocols
