#pragma once

#include "core/utils/StringUtils.hpp"

#include <algorithm>
#include <array>
#include <string_view>

namespace core::llm {

/// Mistral's API origins: the account sign-in's audience and its regional
/// hosts. An account token is sent nowhere else.
inline constexpr std::array<std::string_view, 3> kMistralApiBases{
    "https://api.mistral.ai/v1",
    "https://api.eu.mistral.ai/v1",
    "https://api.us.mistral.ai/v1",
};

[[nodiscard]] inline bool is_mistral_api_base(std::string_view base_url) {
    return std::ranges::contains(kMistralApiBases,
                                 core::utils::str::trim_trailing_slashes(base_url));
}

} // namespace core::llm
