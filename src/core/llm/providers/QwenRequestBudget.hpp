#pragma once

#include <cstddef>
#include <functional>
#include <span>

namespace core::llm {
struct Message;
struct ChatRequest;
struct ModelInfo;
}

namespace core::llm::providers {
/// Qwen's outbound budget policy, independent of HTTP transport and wire API.
class QwenRequestBudget {
public:
    /// Reserved in every estimate for framing and undeclared tool schemas.
    static constexpr std::size_t kEnvelopeTokens = 4096;
    /// @p replays_reasoning, when given, says whose reasoning text is sent.
    [[nodiscard]] static std::size_t estimate_history(
        std::span<const Message> messages,
        const std::function<bool(const Message&)>& replays_reasoning = {}) noexcept;
    [[nodiscard]] static std::size_t estimate_request(const ChatRequest& request);
    static void prepare(ChatRequest& request, const ModelInfo* model = nullptr,
                        std::size_t calibrated_prompt_tokens = 0);
};
} // namespace core::llm::providers
