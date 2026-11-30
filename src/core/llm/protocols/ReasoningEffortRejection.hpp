#pragma once

#include <optional>
#include <string>
#include <string_view>

namespace core::llm::protocols {

/// A request refused for its reasoning effort, and what to send instead.
struct ReasoningEffortRejection {
    std::string rejected;    ///< The effort the server refused.
    std::string replacement; ///< The effort to send instead; empty omits it.
};

/// Reads an OpenAI-style 400/422 that refuses the value of the request's
/// reasoning effort: `error.param` names `reasoning.effort` /
/// `reasoning_effort` (or, without a param, the message does), and the code
/// or message says the value is unsupported or invalid. The refused value is
/// @p sent, the effort the request carried; empty takes the value the message
/// quotes before its supported list. The replacement is the strongest effort that list names at
/// or below the refused one, else the weakest it names; with no list, the
/// effort is omitted and the server default applies. nullopt for any other
/// response, or when nothing was refused.
[[nodiscard]] std::optional<ReasoningEffortRejection> parse_reasoning_effort_rejection(
    int status_code, std::string_view body, std::string_view sent);

} // namespace core::llm::protocols
