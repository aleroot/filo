#include "SessionHandoff.hpp"

#include "../agent/RepositoryContextMessage.hpp"
#include "../tools/PatchTargets.hpp"
#include "../tools/ToolNames.hpp"
#include "../utils/JsonUtils.hpp"
#include "../utils/StringUtils.hpp"
#include <algorithm>
#include <array>
#include <format>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace core::session {

namespace {

struct HandoffSignals {
    std::string original_task;
    std::vector<std::string> recent_user_messages;
    std::string last_assistant;
    std::vector<std::string> recent_tools;
    std::vector<std::string> files_read;
    std::vector<std::string> files_modified;
    std::vector<std::string> recent_commands;
};

[[nodiscard]] std::string clamp_line(std::string_view input, std::size_t max_chars = 280) {
    std::string out = core::utils::str::trim_ascii_copy(input);
    if (out.size() <= max_chars) return out;
    out.resize(max_chars);
    out += "...";
    return out;
}

constexpr std::string_view kHandoffOpener = "Continue the previous ";
constexpr std::string_view kHandoffOpenerEnd = "unless something is ambiguous.";
constexpr std::string_view kSavedSummaryLabel = "Saved summary: ";

/// @p summary without the preamble an earlier handoff wrapped it in, so a
/// summary carried across several rotations is not nested inside itself.
[[nodiscard]] std::string strip_handoff_preamble(std::string_view summary) {
    std::string text = core::utils::str::trim_ascii_copy(summary);
    for (;;) {
        if (text.starts_with(kHandoffOpener)) {
            const auto end = text.find(kHandoffOpenerEnd);
            if (end == std::string::npos) break;
            text = core::utils::str::trim_ascii_copy(
                std::string_view(text).substr(end + kHandoffOpenerEnd.size()));
        } else if (text.starts_with(kSavedSummaryLabel)) {
            text = core::utils::str::trim_ascii_copy(
                std::string_view(text).substr(kSavedSummaryLabel.size()));
        } else {
            break;
        }
    }
    return text;
}

void append_unique_limited(std::vector<std::string>& values,
                           std::string value,
                           std::size_t max_items = 6,
                           std::size_t max_chars = 120) {
    value = clamp_line(value, max_chars);
    if (value.empty()) return;
    if (std::ranges::find(values, value) != values.end()) return;
    if (values.size() >= max_items) return;
    values.push_back(std::move(value));
}

void push_recent_limited(std::vector<std::string>& values,
                         std::string value,
                         std::size_t max_items = 3,
                         std::size_t max_chars = 200) {
    value = clamp_line(value, max_chars);
    if (value.empty()) return;
    if (!values.empty() && values.back() == value) return;
    values.push_back(std::move(value));
    if (values.size() > max_items) {
        values.erase(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(values.size() - max_items));
    }
}

[[nodiscard]] std::string basename_or_self(std::string_view path) {
    const auto pos = path.find_last_of("/\\");
    if (pos == std::string_view::npos) return core::utils::str::trim_ascii_copy(path);
    return core::utils::str::trim_ascii_copy(path.substr(pos + 1));
}

void capture_patch_paths(HandoffSignals& signals, std::string_view patch_text) {
    for (const auto& path : core::tools::patch_target_paths(patch_text)) {
        append_unique_limited(signals.files_modified, basename_or_self(path), 8, 96);
    }
}

[[nodiscard]] std::string join_items(const std::vector<std::string>& values,
                                     std::string_view separator = ", ") {
    std::string out;
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i > 0) out += separator;
        out += values[i];
    }
    return out;
}

[[nodiscard]] std::string summarize_text_blob(std::string_view blob, std::size_t max_chars = 160) {
    const auto trimmed = core::utils::str::trim_ascii_copy(blob);
    if (trimmed.empty()) return {};

    std::vector<std::string> lines;
    std::size_t start = 0;
    while (start < trimmed.size()) {
        const auto end = trimmed.find('\n', start);
        const auto line = core::utils::str::trim_ascii_copy(
            trimmed.substr(start, end == std::string_view::npos ? trimmed.size() - start
                                                                : end - start));
        if (!line.empty()) {
            lines.push_back(line);
        }
        if (end == std::string_view::npos) break;
        start = end + 1;
    }

    const std::array keywords = {
        "error", "failed", "warning", "passed", "succeeded", "success", "build", "test", "lint"
    };

    for (const auto& line : lines) {
        const auto lowered = core::utils::str::to_lower_ascii_copy(line);
        if (std::ranges::any_of(keywords, [&](std::string_view keyword) {
                return lowered.find(keyword) != std::string::npos;
            })) {
            return clamp_line(line, max_chars);
        }
    }

    if (!lines.empty()) {
        return clamp_line(lines.front(), max_chars);
    }
    return clamp_line(trimmed, max_chars);
}

void capture_tool_effects(HandoffSignals& signals,
                          std::string_view tool_name,
                          std::string_view tool_args,
                          std::string_view tool_result) {
    const std::string tool = core::utils::str::trim_ascii_copy(tool_name);
    if (tool.empty()) return;

    append_unique_limited(signals.recent_tools, tool, 8, 64);

    if (core::tools::names::is_read_tool(tool)) {
        append_unique_limited(signals.files_read, basename_or_self(core::utils::json::first_string_field_or_empty(tool_args, {"path"})), 6, 96);
    } else if (tool == core::tools::names::kApplyPatch) {
        capture_patch_paths(signals, core::utils::json::first_string_field_or_empty(tool_args, {"patch"}));
    } else if (tool == core::tools::names::kWriteFile
               || tool == core::tools::names::kReplace
               || tool == core::tools::names::kSearchReplace
               || tool == core::tools::names::kDeleteFile) {
        append_unique_limited(
            signals.files_modified,
            basename_or_self(core::utils::json::first_string_field_or_empty(tool_args, {"file_path", "path"})),
            8,
            96);
    } else if (tool == core::tools::names::kMoveFile) {
        append_unique_limited(
            signals.files_modified,
            basename_or_self(core::utils::json::first_string_field_or_empty(tool_args, {"source", "from"})),
            8,
            96);
        append_unique_limited(
            signals.files_modified,
            basename_or_self(core::utils::json::first_string_field_or_empty(tool_args, {"destination", "to"})),
            8,
            96);
    }

    if (tool == core::tools::names::kRunTerminalCommand) {
        std::string command = core::utils::json::first_string_field_or_empty(tool_args, {"command"});
        command = clamp_line(command, 120);
        if (!command.empty()) {
            std::string summary = command;
            const std::string error = core::utils::json::first_string_field_or_empty(tool_result, {"error"});
            const std::string output = core::utils::json::first_string_field_or_empty(tool_result, {"output", "content"});
            const int64_t exit_code = core::utils::json::first_int64_field_or_zero(tool_result, {"exit_code"});

            if (!error.empty()) {
                summary += std::format(" => {}", clamp_line(error, 120));
            } else if (!output.empty()) {
                summary += std::format(" => {}", summarize_text_blob(output, 120));
            } else if (exit_code != 0) {
                summary += std::format(" => exit {}", exit_code);
            }
            push_recent_limited(signals.recent_commands, summary, 3, 220);
        }
    }
}

[[nodiscard]] HandoffSignals extract_signals(const std::vector<core::llm::Message>& messages) {
    HandoffSignals signals;
    std::unordered_map<std::string, core::llm::ToolCall> tool_calls_by_id;

    for (const auto& message : messages) {
        if (message.role == "user"
            && !core::agent::is_repository_context_message(message)
            && !message.content.empty()) {
            if (signals.original_task.empty()) {
                signals.original_task = clamp_line(message.content, 240);
            }
            push_recent_limited(signals.recent_user_messages, message.content, 3, 220);
            continue;
        }

        if (message.role == "assistant") {
            if (!message.content.empty()) {
                signals.last_assistant = clamp_line(message.content, 420);
            }
            for (const auto& tool_call : message.tool_calls) {
                append_unique_limited(signals.recent_tools, tool_call.function.name, 8, 64);
                if (!tool_call.id.empty()) {
                    tool_calls_by_id[tool_call.id] = tool_call;
                }
            }
            continue;
        }

        if (message.role == "tool") {
            std::string tool_name = message.name;
            std::string tool_args;
            if (const auto it = tool_calls_by_id.find(message.tool_call_id);
                it != tool_calls_by_id.end()) {
                tool_name = it->second.function.name;
                tool_args = it->second.function.arguments;
            }
            capture_tool_effects(signals, tool_name, tool_args, message.content);
        }
    }

    return signals;
}

} // namespace

bool has_handoff_summary(const SessionData& data) noexcept {
    return !data.handoff_summary.empty();
}

std::string build_handoff_summary(const SessionData& data) {
    if (!data.handoff_summary.empty()) {
        return data.handoff_summary;
    }

    const auto signals = extract_signals(data.messages);
    std::vector<std::string> sentences;
    sentences.push_back(std::format(
        "Continue the previous {} session transparently and efficiently.",
        data.mode.empty() ? "BUILD" : data.mode));
    sentences.push_back(
        "Keep working on the active task without asking the user to restate context unless something is ambiguous.");

    if (const auto summary = strip_handoff_preamble(data.context_summary); !summary.empty()) {
        std::string line = std::format("{}{}", kSavedSummaryLabel, clamp_line(summary, 420));
        if (!line.ends_with('.')) line += '.';
        sentences.push_back(std::move(line));
    }

    if (data.goal.has_value() && !data.goal->objective.empty()
        && is_active(data.goal->status)) {
        std::string goal = std::format(
            "Session goal ({}): {}",
            to_string(data.goal->status),
            clamp_line(data.goal->objective, 280));
        if (!data.goal->note.empty()) {
            goal += std::format(" Note: {}", clamp_line(data.goal->note, 180));
        }
        sentences.push_back(goal + ".");
    }

    if (!signals.original_task.empty()) {
        sentences.push_back(std::format("Original task: {}.", signals.original_task));
    }
    if (!signals.recent_user_messages.empty()) {
        sentences.push_back(std::format(
            "Recent user directions: {}.",
            join_items(signals.recent_user_messages, " | ")));
    }
    if (!signals.last_assistant.empty()) {
        sentences.push_back(std::format("Latest assistant state: {}.", signals.last_assistant));
    }
    if (!signals.files_modified.empty()) {
        sentences.push_back(std::format(
            "Files changed recently: {}.",
            join_items(signals.files_modified)));
    }
    if (!signals.files_read.empty()) {
        sentences.push_back(std::format(
            "Files inspected recently: {}.",
            join_items(signals.files_read)));
    }
    if (!signals.recent_commands.empty()) {
        sentences.push_back(std::format(
            "Recent commands and outcomes: {}.",
            join_items(signals.recent_commands, " | ")));
    }
    if (!signals.recent_tools.empty()) {
        sentences.push_back(std::format(
            "Recent tools used: {}.",
            join_items(signals.recent_tools)));
    }
    if (!data.todos.empty()) {
        std::vector<std::string> pending_todos;
        for (const auto& todo : data.todos) {
            if (is_completed(todo.status)) {
                continue;
            }
            append_unique_limited(pending_todos, todo.text, 5, 140);
        }
        if (!pending_todos.empty()) {
            sentences.push_back(std::format(
                "Outstanding session todos: {}.",
                join_items(pending_todos, " | ")));
        }
    }

    if (!data.provider.empty() || !data.model.empty()) {
        sentences.push_back(std::format(
            "Previous backend: {}{}{}.",
            data.provider.empty() ? std::string("<unknown>") : data.provider,
            data.model.empty() ? std::string() : " / ",
            data.model));
    }

    std::string out;
    for (std::size_t i = 0; i < sentences.size(); ++i) {
        if (i > 0) out.push_back(' ');
        out += sentences[i];
    }
    return clamp_line(out, 1800);
}

std::string build_handoff_summary(
    const std::vector<core::llm::Message>& messages,
    std::string_view existing_context_summary,
    std::string_view mode) {
    std::string summary = core::utils::str::trim_ascii_copy(existing_context_summary);
    if (!summary.empty()) {
        return summary;
    }

    const auto signals = extract_signals(messages);

    std::string out = std::format(
        "Continue the previous {} session efficiently. Original task: {}",
        mode.empty() ? "BUILD" : std::string(mode),
        signals.original_task.empty() ? "resume the coding task from the saved state." : signals.original_task);

    if (!signals.recent_user_messages.empty()) {
        const std::string& last_user = signals.recent_user_messages.back();
        if (last_user != signals.original_task) {
            out += std::format(" Most recent user direction: {}.", last_user);
        }
    }
    if (!signals.last_assistant.empty()) {
        out += std::format(" Latest assistant state: {}.", signals.last_assistant);
    }
    if (!signals.recent_tools.empty()) {
        out += std::format(" Recent tools used: {}.", join_items(signals.recent_tools));
    }

    return out;
}

} // namespace core::session
