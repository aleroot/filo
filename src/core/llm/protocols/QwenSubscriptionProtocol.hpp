#pragma once

/**
 * @file QwenSubscriptionProtocol.hpp
 * @brief OpenAI Chat Completions adapter for the Qwen Subscription gateway.
 *
 * Qwen Code sends subscription traffic through its plain OpenAI-compatible
 * provider (not the DashScope one), so no X-DashScope-* headers, cache
 * anchors or DashScope-only body fields are added here. What the gateway
 * does need is Qwen's thinking switch: `enable_thinking` plus a
 * `thinking_budget` of 4096 / 16384 / 32768 tokens for low / medium / high
 * (xhigh and max map to high, off sends `enable_thinking:false`, and an
 * unset effort is medium), with no competing `reasoning_effort`. Like Qwen
 * Code it also keeps prompt + max_tokens inside the window and relaxes tool
 * schemas so an `additionalProperties:false` level cannot make optional
 * arguments required, and it retries an answer that leaks thinking as
 * `<think>` tags (ThinkingTagLeakGuard).
 */

#include "OpenAIProtocol.hpp"
#include "ThinkingTagLeak.hpp"

#include <string>

namespace core::llm::protocols {

class QwenSubscriptionProtocol final : public OpenAIProtocol {
public:
    QwenSubscriptionProtocol()
        : OpenAIProtocol(/*stream_usage=*/true) {}

    [[nodiscard]] std::string_view name() const noexcept override { return "qwen_subscription"; }
    [[nodiscard]] bool replays_reasoning_text(
        const Message& message, std::string_view) const noexcept override {
        return message.reasoning_from(name());
    }
    [[nodiscard]] ReasoningCapabilities reasoning_capabilities(
        std::string_view model) const noexcept override;
    /// The subscription endpoint's audio part is unverified, so no
    /// recording is sent.
    [[nodiscard]] AudioInputPolicy audio_input() const noexcept override { return {}; }
    [[nodiscard]] std::string serialize(const ChatRequest& req) const override;
    void prepare_request(ChatRequest& request) override;
    [[nodiscard]] ParseResult parse_event(std::string_view event) override;
    void reset_state() override;
    [[nodiscard]] cpr::Header build_headers(const core::auth::AuthInfo& auth) const override;
    [[nodiscard]] std::string format_error_message(const HttpResponse& response) const override;
    [[nodiscard]] std::unique_ptr<ModelCatalogProvider> model_catalog(
        std::string_view provider_name) const override;
    [[nodiscard]] std::unique_ptr<ApiProtocolBase> clone() const override {
        return std::make_unique<QwenSubscriptionProtocol>();
    }

private:
    /// Thinking written into the answer as tags (Qwen Code PROTOCOL_TAG_LEAK).
    ThinkingTagLeakGuard tag_guard_;
};

} // namespace core::llm::protocols
