#pragma once

#include "../llm/RequestedModel.hpp"
#include "../utils/StringUtils.hpp"

#include <simdjson.h>

#include <string>
#include <string_view>

namespace core::tools {

/// The `model` and `provider` arguments of the tools that run their work on
/// a model of their own (task, review).
inline constexpr std::string_view kModelArgumentDescription =
    "Exact id of the model to run this on, in place of the configured one. Only set it when "
    "the user asks for a model. With a short name such as `opus`, the error lists the exact "
    "ids to choose from.";
inline constexpr std::string_view kProviderArgumentDescription =
    "Provider to run this on. Only needed with `model` when several providers serve it; alone, "
    "it runs that provider's default model.";

/// Blank arguments count as left out: some models fill every optional field.
[[nodiscard]] inline core::llm::ModelRequest parse_model_request(const simdjson::dom::object& arguments) {
    const auto text = [&](std::string_view key) {
        std::string_view value;
        return arguments[key].get(value) == simdjson::SUCCESS ? core::utils::str::trim_ascii_copy(value)
                                                              : std::string();
    };
    return {.provider = text("provider"), .model = text("model")};
}

} // namespace core::tools
