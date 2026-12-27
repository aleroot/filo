#pragma once

#include "../utils/StringUtils.hpp"

#include <cstddef>
#include <string>
#include <string_view>

namespace core::llm {

/// How much text a model's tokenizer packs into a token, on average: the one
/// conversion between characters and tokens for sizes nobody has measured.
struct TokenDensity {
    double chars_per_token = 4.0;

    [[nodiscard]] constexpr std::size_t tokens(std::size_t chars) const noexcept {
        return static_cast<std::size_t>(static_cast<double>(chars) / chars_per_token);
    }
    [[nodiscard]] constexpr std::size_t chars(std::size_t tokens) const noexcept {
        return static_cast<std::size_t>(static_cast<double>(tokens) * chars_per_token);
    }
};

/// Measured on whole agent requests (prompt, tools and code): Claude 5 packs
/// about 2.7 characters into a token, Claude 4 about 3.5.
[[nodiscard]] inline TokenDensity token_density(std::string_view model) noexcept {
    const std::string id = core::utils::str::to_lower_ascii_copy(model);
    const auto any = [&id](auto... names) { return (id.contains(names) || ...); };
    if (!any("claude", "opus", "sonnet", "haiku", "fable")) return {};
    return {any("claude-3", "opus-4", "sonnet-4", "haiku-4") ? 3.5 : 2.7};
}

} // namespace core::llm
