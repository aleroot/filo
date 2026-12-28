#pragma once

#include "PromptState.hpp"

#include <optional>
#include <string>
#include <string_view>

namespace core::agent {

/// The JSON that lets another process carry @p seed's prompt byte for byte
/// (session::SessionData::prompt). Leaves out what that process has itself:
/// the framing and the workflow hints.
[[nodiscard]] std::string encode_prompt_seed(const PromptState::Seed& seed);

/// The seed encode_prompt_seed() wrote as @p json; nullopt when it is not one.
[[nodiscard]] std::optional<PromptState::Seed> decode_prompt_seed(std::string_view json);

} // namespace core::agent
