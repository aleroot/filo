#pragma once

#include "Models.hpp"

#include <cstddef>
#include <string>
#include <string_view>

/// Tool-call ids a target endpoint accepts.
///
/// One conversation may hold tool calls produced by several providers, and
/// each endpoint validates the ids it is sent: Anthropic Messages accepts only
/// [A-Za-z0-9_-], OpenAI Chat Completions at most 40 characters, the Responses
/// API at most 64, Mistral exactly nine alphanumerics. A replayed id the
/// target would refuse is rewritten on the way out, deterministically (the
/// same id always becomes the same replacement, so prompt caches and
/// server-side threads still match) and identically in the call and in its
/// result. Ids the target accepts, including its own, are sent unchanged.
namespace core::llm {

struct ToolIdFormat {
    std::size_t max_length = 0;     ///< 0: no limit.
    std::size_t exact_length = 0;   ///< 0: any length.
    bool alphanumeric = false;      ///< Only [A-Za-z0-9].
    bool identifier = false;        ///< Only [A-Za-z0-9_-].

    [[nodiscard]] bool unrestricted() const noexcept {
        return max_length == 0 && exact_length == 0 && !alphanumeric && !identifier;
    }
    [[nodiscard]] bool accepts(std::string_view id) const noexcept;

    friend bool operator==(const ToolIdFormat&, const ToolIdFormat&) = default;
};

/// @p id when @p format accepts it, else its deterministic replacement.
[[nodiscard]] std::string conform_tool_id(std::string_view id, const ToolIdFormat& format);

/// Rewrites every tool-call id in @p messages (assistant calls and tool
/// results) that @p format refuses. Returns the number of ids rewritten.
std::size_t conform_tool_ids(std::vector<Message>& messages, const ToolIdFormat& format);

} // namespace core::llm
