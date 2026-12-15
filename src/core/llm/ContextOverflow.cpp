#include "ContextOverflow.hpp"

#include "core/utils/AsciiUtils.hpp"

#include <algorithm>
#include <cctype>

namespace core::llm {
namespace {

// The unambiguous shapes MiniMax Code's llm-error-classifier recognizes.
constexpr std::string_view kOverflowPhrases[] = {
    // Messages API.
    "prompt is too long",
    "exceeds context limit",
    "exceed context limit",
    "exceeds the context limit",
    // MiniMax: `invalid params, context window exceeds limit (2013)`.
    "context window exceeds limit",
    // OpenAI.
    "exceeds the context window",
    "input tokens exceed the configured limit",
    // OpenAI, DeepSeek, OpenRouter.
    "maximum context length",
    "model's maximum context limit",
    "models maximum context limit",
    // Bedrock.
    "input is too long for requested model",
    "exceed model maximum",
    "context_length_exceeded",
    "context length exceeded",
    "model_context_window_exceeded",
    // Gemini and Vertex AI.
    "exceeds the maximum number of tokens allowed",
    "but model only supports up to",
    // Kimi.
    "exceeded model token limit",
    "model max length exceeded",
    // Z.ai.
    "prompt exceeds max length",
    "prompt exceeds maximum length",
    "tokens in request more than max tokens allowed",
    // DashScope.
    "range of input length should be",
    "total message token length exceed",
    // Together, llama.cpp.
    "longer than the model's context length",
    "longer than the models context length",
    "exceeds the available context size",
};

/// Kimi: `k3-256k supports only 256K context.`
[[nodiscard]] bool mentions_supported_context(std::string_view text) noexcept {
    constexpr std::string_view kLead = "supports only ";
    for (std::size_t at = 0; at < text.size(); ++at) {
        if (!core::utils::ascii::istarts_with(text.substr(at), kLead)) continue;
        std::size_t i = at + kLead.size();
        const std::size_t digits = i;
        while (i < text.size() && std::isdigit(static_cast<unsigned char>(text[i]))) ++i;
        if (i > digits && core::utils::ascii::istarts_with(text.substr(i), "k context")) return true;
    }
    return false;
}

} // namespace

bool is_context_overflow_error(std::string_view text) noexcept {
    // Zhipu's Chinese wording, `Prompt 超长` (code 1261).
    if (core::utils::ascii::icontains(text, "prompt 超长") || core::utils::ascii::icontains(text, "prompt超长")) {
        return true;
    }
    return std::ranges::any_of(kOverflowPhrases, [&](std::string_view phrase) {
        return core::utils::ascii::icontains(text, phrase);
    }) || mentions_supported_context(text);
}

} // namespace core::llm
