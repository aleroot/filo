#pragma once

#include <string_view>

namespace core::config {

// ---------------------------------------------------------------------------
// ApiType — wire protocol used by an HTTP provider.
//
// Unlike a provider name ("openai", "grok", "my-endpoint"), ApiType describes
// only the HTTP wire format.  Built-in providers have their ApiType inferred
// from their name by ProviderFactory; user-defined providers must specify it
// explicitly via the `"api_type"` field in settings.json:
//
//   "providers": {
//     "my-groq": {
//       "api_type": "openai",
//       "base_url": "https://api.groq.com/openai/v1",
//       "api_key":  "gsk_…",
//       "model":    "llama-3.3-70b-versatile"
//     }
//   }
//
// Built-in names ("openai", "grok", "claude", "gemini", "mistral", "kimi",
// "ollama") do not need an explicit api_type — ProviderFactory fills it in.
// ---------------------------------------------------------------------------
enum class ApiType {
    Unknown,       ///< Not specified; inferred from provider name by factory
    OpenAI,        ///< OpenAI Chat Completions SSE (also Grok, Mistral, etc.)
    Kimi,          ///< Kimi Code OpenAI-compatible with X-Msh-* headers
    Anthropic,     ///< Anthropic Messages named-SSE
    Gemini,        ///< Google Gemini SSE (`?alt=sse`)
    Ollama,        ///< Ollama NDJSON streaming (`/api/chat`)
    LlamaCppLocal, ///< llama.cpp in-process (not HTTP)
    DashScope,     ///< Alibaba Cloud DashScope / Qwen (OpenAI-compatible + X-DashScope-* headers)
};

[[nodiscard]] std::string_view to_string(ApiType type) noexcept;
[[nodiscard]] ApiType api_type_from_string(std::string_view s) noexcept;

} // namespace core::config
