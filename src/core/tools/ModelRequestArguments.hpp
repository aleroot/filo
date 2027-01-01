#pragma once

#include "../llm/ReasoningEffortResolution.hpp"
#include "../llm/RequestedModel.hpp"
#include "../utils/StringUtils.hpp"

#include <simdjson.h>

#include <expected>
#include <format>
#include <optional>
#include <string>
#include <string_view>

namespace core::tools {

/// The `model`, `provider` and `reasoning_effort` arguments of the tools that run their work on
/// a model of their own (task, review).
inline constexpr std::string_view kModelArgumentDescription =
    "Exact id of the model to run this on, in place of the configured one. Only set it when "
    "the user asks for a model. With a short name such as `opus`, the error lists the exact "
    "ids to choose from.";
inline constexpr std::string_view kProviderArgumentDescription =
    "Provider to run this on. Only needed with `model` when several providers serve it; alone, "
    "it runs that provider's default model.";
/// The `reasoning_effort` property. Persistent mode is left out: it belongs to
/// the conversation the user drives.
inline constexpr std::string_view kEffortArgumentSchema =
    R"({"type":"string","enum":["auto","off","low","medium","high","xhigh","max","ultra"],"description":"Reasoning effort to run this at, in place of the configured one. Only set it when the user asks for an effort. Works with or without `model`; a level the model lacks runs at its nearest one."})";

/// Blank arguments count as left out: some models fill every optional field.
[[nodiscard]] inline core::llm::ModelRequest parse_model_request(const simdjson::dom::object& arguments) {
    const auto text = [&](std::string_view key) {
        std::string_view value;
        return arguments[key].get(value) == simdjson::SUCCESS ? core::utils::str::trim_ascii_copy(value)
                                                              : std::string();
    };
    return {.provider = text("provider"), .model = text("model")};
}

/// The effort asked for, as parse_effort_selection returns it; nullopt when
/// it was left out.
[[nodiscard]] inline std::expected<std::optional<std::string>, std::string> parse_effort_request(
    const simdjson::dom::object& arguments) {
    std::string_view value;
    if (arguments["reasoning_effort"].get(value) != simdjson::SUCCESS
        || core::utils::str::trim_ascii_view(value).empty()) {
        return std::nullopt;
    }
    auto effort = core::llm::parse_effort_selection(value);
    if (!effort || *effort == core::llm::kPersistentEffort) {
        return std::unexpected(std::format(
            "reasoning_effort '{}' is not one of auto, off, low, medium, high, xhigh, max, ultra.", value));
    }
    return effort;
}

} // namespace core::tools
