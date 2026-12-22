#pragma once

#include "ApiProtocol.hpp"
#include "GeminiProtocol.hpp"

namespace core::llm::protocols {

[[nodiscard]] std::string
serialize_gemini_code_assist_request(const ChatRequest& req, const std::string& default_model,
                                     const GeminiRequestExtras* extras = nullptr);

class GeminiCodeAssistProtocol : public ApiProtocolBase {
public:
    GeminiCodeAssistProtocol() = default;

    void prepare_request(ChatRequest& request) override;
    [[nodiscard]] std::string serialize(const ChatRequest& req) const override;
    [[nodiscard]] cpr::Header build_headers(const core::auth::AuthInfo& auth) const override;
    [[nodiscard]] std::string build_url(std::string_view base_url,
                                        std::string_view model) const override;

    [[nodiscard]] std::string_view event_delimiter() const noexcept override { return "\n\n"; }
    [[nodiscard]] ParseResult parse_event(std::string_view raw_event) override;
    [[nodiscard]] ParseResult close_stream() override { return reply_end_.close(); }
    [[nodiscard]] bool requires_terminal_event() const noexcept override { return true; }
    void reset_attempt_state() override { reply_end_.reset(); }
    [[nodiscard]] std::string_view name() const noexcept override { return "gemini_code_assist"; }
    [[nodiscard]] std::string model_id(std::string_view model) const override;
    [[nodiscard]] bool supports_model_catalog() const noexcept override { return false; }
    /// The Gemini API's (gemini_audio_input): Code Assist forwards the same
    /// `generateContent` request.
    [[nodiscard]] AudioInputPolicy audio_input() const noexcept override {
        return gemini_audio_input();
    }
    /// The Gemini API's (gemini_prompt_cache_profile), measured the same on
    /// Antigravity: Hydrogen and Helium re-read nothing at another effort,
    /// while its Claude models kept their cache across efforts.
    [[nodiscard]] PromptCacheProfile prompt_cache_profile(
        std::string_view model) const noexcept override {
        return gemini_prompt_cache_profile(model);
    }

    [[nodiscard]] std::unique_ptr<ApiProtocolBase> clone() const override {
        return std::make_unique<GeminiCodeAssistProtocol>(*this);
    }

private:
    GeminiReplyEnd reply_end_;
};

} // namespace core::llm::protocols
