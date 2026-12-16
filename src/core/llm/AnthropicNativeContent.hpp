#pragma once

#include "Models.hpp"

#include <functional>
#include <string>
#include <string_view>

namespace core::llm {

/// A validated Messages content block. String views remain valid for the
/// duration of the visitor call; serialized and input are owned values.
struct AnthropicNativeBlock {
    enum class Kind {
        Text,
        Thinking,
        RedactedThinking,
        ToolUse,
        ServerToolUse,
        AdvisorToolResult,
        Fallback,
    };

    Kind kind;
    std::string_view text;  ///< Text or thinking, without opaque signatures.
    std::string_view name;  ///< Tool name where applicable.
    std::string input;      ///< Canonical tool input JSON where applicable.
    std::string serialized; ///< Complete provider block for wire replay.
};

using AnthropicNativeBlockVisitor =
    std::function<void(const AnthropicNativeBlock&)>;

/// Visits one native assistant snapshot only while it still represents the
/// normalized transcript. Returns false without visiting anything when the
/// normalized representation must be used instead.
[[nodiscard]] bool anthropic_native_assistant_blocks(
    const Message& message, bool omit_thinking,
    const AnthropicNativeBlockVisitor& visitor);

/// Parses a replayed reasoning block without exposing its JSON schema to the
/// token estimator. Other continuation kinds return false.
[[nodiscard]] bool anthropic_continuation_block(
    const ContinuationItem& item, const AnthropicNativeBlockVisitor& visitor);

} // namespace core::llm
