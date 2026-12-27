#pragma once

/**
 * @file MistralProtocol.hpp
 * @brief Mistral Chat Completions contract on top of the OpenAI wire format.
 *
 * Mistral's API is OpenAI-compatible, but mistral-vibe's backend uses a
 * distinct reasoning contract that must stay on this subclass:
 *   - `reasoning_effort` takes each model's own levels (MistralModelTraits):
 *     Large 4 low/medium/high, Medium 3.5 none/high, Mistral 5 low/high/max
 *   - models that pick their own sampling get no temperature; other reasoning
 *     turns use temperature 1
 *   - assistant thinking is replayed as typed content blocks, not a sibling field
 *   - tool results carry their images as content chunks, within the model's
 *     per-request image count
 *   - streams can think for several minutes (720s idle budget, matching Vibe)
 *   - the Vibe plan's monthly and weekly usage comes from the billing API
 *     beside each request (AccountUsageProtocol, MistralUsageClient)
 */

#include "../MistralUsageClient.hpp"
#include "AccountUsageProtocol.hpp"
#include "OpenAIProtocol.hpp"

#include <chrono>

namespace core::llm::protocols {

/// Vibe's DEFAULT_API_TIMEOUT is 720s; keep a slightly shorter response-start
/// budget than that overall ceiling so a hung handshake fails fast.
[[nodiscard]] inline transport::StreamTimeoutPolicy
mistral_stream_timeouts() noexcept {
    return {
        .response_start = std::chrono::seconds(180),
        .inactivity = std::chrono::seconds(720),
    };
}

class MistralProtocol final : public AccountUsageProtocol<OpenAIProtocol> {
public:
    // Always request usage in the stream so subscription cache hits surface.
    explicit MistralProtocol(std::shared_ptr<IAccountUsageSource> usage = {})
        : AccountUsageProtocol(usage ? std::move(usage) : make_mistral_usage_source(),
                               /*stream_usage=*/true) {}

    [[nodiscard]] std::string serialize(const ChatRequest& req) const override;
    [[nodiscard]] ParseResult parse_event(std::string_view raw_event) override;
    [[nodiscard]] std::string_view name() const noexcept override { return "mistral"; }
    [[nodiscard]] bool replays_reasoning_text(
        const Message& message, std::string_view model) const noexcept override {
        return message.reasoning_from(name()) && !reasoning_capabilities(model).empty();
    }
    /// "Tool call id ... must be a-z, A-Z, 0-9, with a length of 9".
    [[nodiscard]] ToolIdFormat tool_id_format() const noexcept override {
        return {.exact_length = 9, .alphanumeric = true};
    }
    /// "The API accepts chunked content on tool messages" (Vibe's Mistral
    /// adapter), so tool images stay on the tool message: a user message may
    /// not follow one ("Unexpected role 'user' after role 'tool'").
    [[nodiscard]] ToolResultMediaPlacement tool_result_media() const noexcept override {
        return ToolResultMediaPlacement::native;
    }
    /// Voxtral's `input_audio` is a bare base64 string, not OpenAI's object;
    /// until that shape is sent, no recording is.
    [[nodiscard]] AudioInputPolicy audio_input() const noexcept override { return {}; }
    [[nodiscard]] ReasoningCapabilities reasoning_capabilities(
        std::string_view model) const noexcept override;
    [[nodiscard]] transport::StreamTimeoutPolicy stream_timeouts()
        const noexcept override {
        return mistral_stream_timeouts();
    }

    [[nodiscard]] cpr::Header build_headers(
        const core::auth::AuthInfo& auth) const override;
    [[nodiscard]] std::string format_error_message(
        const HttpResponse& response) const override;

    [[nodiscard]] std::unique_ptr<ApiProtocolBase> clone() const override {
        return std::make_unique<MistralProtocol>(usage_source());
    }

protected:
    void append_extra_fields(std::string& payload,
                             const ChatRequest& req) const override;
};

} // namespace core::llm::protocols
