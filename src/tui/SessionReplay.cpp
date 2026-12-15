#include "SessionReplay.hpp"

#include <algorithm>
#include <format>
#include <string>

namespace tui {

std::vector<UiMessage> build_resumed_ui_messages(
    const core::session::SessionData& data,
    SessionReplayOptions options) {
    return build_resumed_ui_messages(data, data.messages, options);
}

std::vector<UiMessage> build_resumed_ui_messages(
    const core::session::SessionData& data,
    std::span<const core::llm::Message> history,
    SessionReplayOptions options) {
    // Format timestamp for display: "YYYY-MM-DDTHH:MM" -> "YYYY-MM-DD HH:MM"
    std::string ts = data.last_active_at.empty() ? data.created_at : data.last_active_at;
    if (ts.size() >= 16 && ts[10] == 'T') {
        ts[10] = ' ';
    }
    ts = ts.substr(0, 16);

    std::string header = std::format(
        "Resumed session {}  (last active: {}  provider: {}  model: {}  {} turns)\n",
        data.session_id,
        ts,
        data.provider,
        data.model,
        data.stats.turn_count);
    if (options.include_continue_hint) {
        header += "Type a message to continue, or /sessions to manage sessions.\n";
    }

    std::vector<UiMessage> ui_messages;
    // Tool results update their assistant card and need no row of their own.
    const auto rows = std::ranges::count_if(history, [](const auto& msg) {
        return msg.role == "assistant" || (msg.role == "user" && !msg.synthetic);
    });
    ui_messages.reserve(static_cast<std::size_t>(rows) + 1);
    ui_messages.push_back(make_system_message(std::move(header)));

    // Track the current assistant UI message index so that tool result messages
    // can update the matching tool activity's status.
    int current_asst_idx = -1;
    for (const auto& msg : history) {
        if (msg.role == "user") {
            if (msg.synthetic) continue;
            std::string user_text = msg.content;
            if (user_text.empty()) {
                for (const auto& part : msg.content_parts) {
                    if (part.type == core::llm::ContentPartType::Text) {
                        user_text += part.text;
                    } else {
                        if (!user_text.empty() && !user_text.ends_with('\n')) {
                            user_text += '\n';
                        }
                        user_text += core::llm::describe_media_attachment(
                            part.type,
                            core::llm::media_reference(part).empty()
                                ? (part.type == core::llm::ContentPartType::Video   ? "<video>"
                                   : part.type == core::llm::ContentPartType::Audio ? "<audio>"
                                                                                    : "<image>")
                                : std::string(core::llm::media_reference(part)));
                    }
                }
            }
            ui_messages.push_back(make_user_message(user_text, ""));
            current_asst_idx = -1;
            continue;
        }

        if (msg.role == "assistant") {
            UiMessage asst_msg = make_assistant_message(msg.content, "", false);
            // Restore reasoning as a finished, collapsed disclosure. The phase
            // duration is persisted alongside the reasoning text so a resumed
            // session still renders "Thought for Ns". Only turns that produced
            // reasoning text get a restored trace; a bare Analyzing phase is not
            // persisted on the wire.
            if (!msg.reasoning_content.empty()) {
                asst_msg.reasoning_kind = UiMessage::ActivityKind::Thinking;
                asst_msg.reasoning_text = msg.reasoning_content;
                asst_msg.reasoning_elapsed = msg.reasoning_elapsed;
                asst_msg.reasoning_active = false;
                asst_msg.activity_recorded = true;
            }
            for (const auto& tc : msg.tool_calls) {
                // Diffs are rebuilt on replay, exactly as the live transcript
                // builds them. A previous version skipped this for fear of a
                // stale, filesystem-derived diff — but the builder never reads
                // the disk: it derives the change purely from the recorded call
                // arguments (patch / old_string+new_string / content). That is
                // the change *as it was applied*, so it is as accurate now as it
                // was then, and independent of what the file looks like today.
                // The only cost is parsing those arguments once per resume.
                asst_msg.tools.push_back(make_tool_activity(
                    tc.id,
                    tc.function.name,
                    tc.function.arguments,
                    summarize_tool_arguments(tc.function.name, tc.function.arguments)));
            }
            asst_msg.turn_changes = msg.turn_changes;
            asst_msg.sections = msg.display_sections;
            current_asst_idx = static_cast<int>(ui_messages.size());
            ui_messages.push_back(std::move(asst_msg));
            continue;
        }

        if (msg.role == "tool" && current_asst_idx >= 0) {
            auto* tool = find_tool_activity(
                ui_messages[static_cast<std::size_t>(current_asst_idx)],
                msg.tool_call_id);
            if (tool != nullptr) {
                apply_tool_result(*tool, msg.content);
            }
        }
    }

    return ui_messages;
}

} // namespace tui
