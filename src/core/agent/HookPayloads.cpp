#include "HookPayloads.hpp"

#include "../tools/Tool.hpp"
#include "../utils/JsonWriter.hpp"

namespace core::agent {

namespace {

using core::tools::is_tool_error;

struct HookFieldPayload {
    std::string value;
    bool truncated = false;
};

[[nodiscard]] HookFieldPayload clamp_hook_field(std::string_view text) {
    constexpr std::size_t kMaxChars = 4 * 1024;
    constexpr std::size_t kHeadChars = 3 * 1024;
    constexpr std::size_t kTailChars = kMaxChars - kHeadChars;

    HookFieldPayload payload{.value = std::string(text)};
    if (text.size() <= kMaxChars) {
        return payload;
    }

    payload.truncated = true;
    payload.value.clear();
    payload.value.reserve(kMaxChars + 64);
    payload.value.append(text.substr(0, kHeadChars));
    payload.value.append("\n\n[... hook payload truncated ...]\n\n");
    payload.value.append(text.substr(text.size() - kTailChars));
    return payload;
}

} // namespace

std::string build_user_prompt_hook_payload(
    const core::llm::Message& user_message,
    std::string_view mode)
{
    core::utils::JsonWriter writer(1024);
    const auto content =
        clamp_hook_field(core::llm::message_text_for_display(user_message));
    {
        auto object = writer.object();
        writer.kv_str("role", user_message.role.empty() ? "user" : user_message.role).comma()
              .kv_str("mode", mode).comma()
              .kv_str("content", content.value).comma()
              .kv_num("content_parts_count", user_message.content_parts.size());
        if (content.truncated) {
            writer.comma().kv_bool("content_truncated", true);
        }
    }
    return std::move(writer).take();
}

std::string build_tool_hook_payload(const core::llm::ToolCall& tool_call,
                                                  const core::llm::Message* result) {
    core::utils::JsonWriter writer(2048);
    const auto arguments = clamp_hook_field(tool_call.function.arguments);
    {
        auto object = writer.object();
        writer.kv_str("tool_name", tool_call.function.name).comma()
              .kv_str("tool_call_id", tool_call.id).comma()
              .kv_str("arguments", arguments.value);
        if (arguments.truncated) {
            writer.comma().kv_bool("arguments_truncated", true);
        }
        if (result != nullptr) {
            const auto result_content = clamp_hook_field(result->content);
            writer.comma().kv_str("result", result_content.value).comma()
                  .kv_bool("success", !is_tool_error(result->content));
            if (result_content.truncated) {
                writer.comma().kv_bool("result_truncated", true);
            }
        }
    }
    return std::move(writer).take();
}

std::string build_tool_batch_hook_payload(
    std::span<const core::llm::ToolCall> tool_calls,
    std::span<const core::llm::Message> results) {
    std::string tool_names;
    for (const auto& tool_call : tool_calls) {
        if (!tool_names.empty()) {
            tool_names += ',';
        }
        tool_names += tool_call.function.name;
    }
    const auto names = clamp_hook_field(tool_names);
    const auto failed = std::ranges::count_if(results, [](const auto& result) {
        return is_tool_error(result.content);
    });
    core::utils::JsonWriter writer(512);
    {
        auto object = writer.object();
        writer.kv_num("tool_count", tool_calls.size()).comma()
              .kv_num("failure_count", failed).comma()
              .kv_str("tool_names", names.value);
        if (names.truncated) {
            writer.comma().kv_bool("tool_names_truncated", true);
        }
    }
    return std::move(writer).take();
}

std::string build_stop_hook_payload(
    const core::llm::Message& assistant_message,
    std::string_view mode,
    bool mutation_observed) {
    const auto response =
        clamp_hook_field(core::llm::message_text_for_display(assistant_message));
    core::utils::JsonWriter writer(1024);
    {
        auto object = writer.object();
        writer.kv_str("mode", mode).comma()
              .kv_str("response", response.value).comma()
              .kv_bool("mutation_observed", mutation_observed);
        if (response.truncated) {
            writer.comma().kv_bool("response_truncated", true);
        }
    }
    return std::move(writer).take();
}

} // namespace core::agent
