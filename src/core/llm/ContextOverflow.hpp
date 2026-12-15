#pragma once

#include <string_view>

namespace core::llm {

/// True when a provider's error text says the prompt is larger than the
/// model's context window, in any provider's wording (MiniMax `context window
/// exceeds limit (2013)`, Anthropic `prompt is too long`, OpenAI `maximum
/// context length`, ...). Bare business codes such as MiniMax's 2013 are
/// generic invalid-parameter codes and are not read on their own.
[[nodiscard]] bool is_context_overflow_error(std::string_view text) noexcept;

} // namespace core::llm
