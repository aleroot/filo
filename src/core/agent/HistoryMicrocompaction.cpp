#include "HistoryMicrocompaction.hpp"

#include "ToolRecovery.hpp"
#include "../tools/ExecTool.hpp"
#include "../tools/ToolNames.hpp"

#include <algorithm>
#include <unordered_map>

namespace core::agent::history_microcompaction {

namespace {

namespace names = core::tools::names;
using core::llm::ContentPartType;
using core::llm::Message;

/// The tools whose results are reclaimable: re-runnable reads, searches and
/// edits, mirroring Qwen Code's COMPACTABLE_TOOLS. Deliveries that cannot be
/// reproduced (task, fork), transcript reads (conversation, read_tool_result)
/// and user answers (AskUserQuestion) are deliberately absent. So is
/// activate_skill, unlike Qwen Code: an active skill's instructions live only
/// in its result, and Filo's compaction carries them forward from there.
[[nodiscard]] bool is_compactable_tool(std::string_view name) noexcept {
    const auto canonical = names::canonical_alias(name);
    return names::is_read_tool(canonical)
        || canonical == names::kRunTerminalCommand
        || canonical == names::kRunVerification
        || canonical == names::kPython
        || canonical == names::kGrepSearch
        || canonical == names::kFileSearch
        || canonical == names::kListDirectory
        || canonical == names::kFetchUrl
        || canonical == names::kWebSearch
        || canonical == names::kWebRun
        || canonical == names::kApplyPatch
        || names::is_replace_tool(canonical)
        || canonical == names::kSearchReplace
        || canonical == names::kWriteFile
        || canonical == names::kMemory;
}

/// Resumed results and stubs have no removable preview. Keep the only
/// path back to the full output. The markers are the exact
/// shapes ToolResultStore writes; hooks and reminders may follow them, so
/// they are searched for rather than anchored at the end.
[[nodiscard]] bool carries_offload_reference(std::string_view content) noexcept {
    return content.find(R"("offload":{"reference":")") != std::string_view::npos
        || content.find(R"({"offloaded":true,"reference":")") != std::string_view::npos
        || content.find("is saved: read_tool_result with reference \"") != std::string_view::npos;
}

/// Skill instructions Filo's compaction preserves (collect_active_skill_context).
[[nodiscard]] bool carries_skill_content(std::string_view content) noexcept {
    return content.find("<skill_content name=") != std::string_view::npos;
}

/// A cleared result may carry a cleared-media note after the placeholder.
[[nodiscard]] bool is_cleared_placeholder(std::string_view content) noexcept {
    return content.starts_with(kClearedToolResult);
}

struct ToolRef {
    std::size_t index = 0;
    bool spendable = false; ///< can clear the result or its saved preview
    bool pending = false;   ///< the model has not read it yet
    bool read = false;      ///< a read-tool result (feeds the cached-read stub)
};

struct MediaRef {
    std::size_t message = 0;
    std::size_t part = 0;
};

[[nodiscard]] std::string media_placeholder(std::string_view mime) {
    std::string sanitized;
    sanitized.reserve(mime.size());
    for (const char ch : mime) {
        sanitized += (ch == ']' || ch == '\r' || ch == '\n' || ch == '\t') ? ' ' : ch;
    }
    return "[Old inline media cleared: " + sanitized + "]";
}

[[nodiscard]] std::size_t media_token_estimate(ContentPartType type) noexcept {
    // Flat budgets, matching QwenRequestBudget's image/video estimates.
    return type == ContentPartType::Video ? 32768 : 4096;
}

std::size_t clear_tool_result(Message& message) {
    const auto preview = message.tool_preview;
    if (preview.length == 0) {
        const auto chars = message.content.size();
        message.content = std::string(kClearedToolResult);
        return chars;
    }
    message.content.erase(preview.offset, preview.length);
    message.content.shrink_to_fit();
    message.tool_preview = {};
    return preview.length;
}

} // namespace

Report microcompact(
    std::vector<Message>& history,
    std::optional<std::chrono::system_clock::time_point> last_exchange_at,
    std::chrono::system_clock::time_point now,
    const Settings& settings) {
    const bool idle = settings.idle_threshold.count() > 0
        && last_exchange_at.has_value()
        && now - *last_exchange_at >= settings.idle_threshold;
    // All tool text bounds the reclaimable subset. Most requests can
    // skip indexing calls and collecting media entirely.
    if (!idle) {
        if (settings.tool_results_total_chars_threshold == 0) return {};
        std::size_t bytes = 0;
        for (const auto& message : history) {
            if (message.role == "tool") bytes += message.content.size();
            if (bytes > settings.tool_results_total_chars_threshold) break;
        }
        if (bytes <= settings.tool_results_total_chars_threshold) return {};
    }

    // Which tool each result answers: the assistant turn that called it.
    std::unordered_map<std::string_view, std::string_view> tool_names;
    for (const auto& message : history) {
        for (const auto& call : message.tool_calls) {
            tool_names[call.id] = call.function.name;
        }
    }

    // Everything after the last assistant message is what the model has not
    // read yet: the tool-result batch about to be sent and any new user
    // prompt. Qwen Code excludes its pending ToolResult turn from clearing
    // entirely; Filo's results already sit in history at send time, so the
    // trailing region is the pending batch and is protected as a whole.
    std::size_t pending_start = 0;
    for (std::size_t i = history.size(); i > 0; --i) {
        if (history[i - 1].role == "assistant") {
            pending_start = i;
            break;
        }
    }

    std::vector<ToolRef> tools;
    std::vector<MediaRef> media;
    std::size_t total_chars = 0;
    for (std::size_t i = 0; i < history.size(); ++i) {
        const auto& message = history[i];
        // Media is collected for every message, whatever its text's fate: a
        // cleared or non-compactable result can still hold an old image.
        for (std::size_t p = 0; p < message.content_parts.size(); ++p) {
            const auto type = message.content_parts[p].type;
            if (type == ContentPartType::Image || type == ContentPartType::Video
                || type == ContentPartType::Audio) {
                media.push_back({.message = i, .part = p});
            }
        }
        if (message.role != "tool") continue;
        const auto it = tool_names.find(message.tool_call_id);
        if (it == tool_names.end()) continue;
        const auto preview = message.tool_preview;
        if (preview.length && !settings.can_read_saved_results) continue;
        if (!is_compactable_tool(it->second)
            && !(preview.length && core::tools::is_tool_script_result(it->second))) continue;
        if (preview.offset > message.content.size()
            || preview.length > message.content.size() - preview.offset) continue;
        if (is_cleared_placeholder(message.content)) continue;
        const std::size_t chars = message.content.size();
        if (chars == 0) continue;
        tools.push_back({.index = i, .spendable = false,
                         .pending = i >= pending_start,
                         .read = names::is_read_tool(names::canonical_alias(it->second))});
        total_chars += chars;
    }

    if (!idle && total_chars <= settings.tool_results_total_chars_threshold) return {};

    // Only now is it worth reading every result: this runs before each
    // request, and usually neither trigger fires.
    for (auto& tool : tools) {
        const auto& message = history[tool.index];
        const auto& content = message.content;
        if (!message.continuation_items.empty() || carries_skill_content(content)) continue;
        // The runner marks only successful, uninterrupted previews.
        tool.spendable = message.tool_preview.length != 0
            || (!carries_offload_reference(content) && !recovery::result_indicates_error(content));
    }

    // Each kind protects its own most-recent budget of spendable committed
    // results; the pending batch is protected on top of that budget.
    std::vector<bool> tool_protected(tools.size(), false);
    std::size_t protected_tools = 0;
    for (std::size_t i = tools.size(); i > 0 && protected_tools < settings.keep_recent; --i) {
        if (tools[i - 1].spendable && !tools[i - 1].pending) {
            tool_protected[i - 1] = true;
            ++protected_tools;
        }
    }
    std::vector<bool> media_protected(media.size(), false);
    std::size_t protected_media = 0;
    for (std::size_t i = media.size(); i > 0; --i) {
        if (media[i - 1].message >= pending_start) {
            media_protected[i - 1] = true;
        } else if (protected_media < settings.keep_recent) {
            media_protected[i - 1] = true;
            ++protected_media;
        }
    }

    Report report;
    report.trigger = idle ? "idle" : "size";
    report.tool_chars_before = total_chars;
    std::size_t remaining = total_chars;
    // The size trigger clears down to half the threshold so the next turn
    // does not immediately re-trigger and rewrite the cache prefix again.
    const std::size_t low_watermark = settings.tool_results_total_chars_threshold / 2;
    for (std::size_t i = 0; i < tools.size(); ++i) {
        if (tool_protected[i] || !tools[i].spendable || tools[i].pending) continue;
        if (!idle && remaining <= low_watermark) break;
        const auto reclaimed = clear_tool_result(history[tools[i].index]);
        remaining -= reclaimed;
        report.tokens_saved += reclaimed / 3;
        ++report.tools_cleared;
        if (tools[i].read) ++report.reads_cleared;
    }
    report.tool_chars_after = remaining;

    // Only the idle trigger reclaims media; the size trigger spends tool text
    // alone, as Qwen Code's does.
    if (idle) {
        // A user message keeps a text part in the media's place, the shape a
        // prompt with attachments already has. A tool result never carries
        // text parts: like degrade_tool_result_media, its media is removed
        // and noted in the content. Removal runs back to front so the part
        // indices still to visit stay valid.
        for (std::size_t i = media.size(); i > 0; --i) {
            if (media_protected[i - 1]) continue;
            auto& message = history[media[i - 1].message];
            const auto part_it = message.content_parts.begin()
                + static_cast<std::ptrdiff_t>(media[i - 1].part);
            report.tokens_saved += media_token_estimate(part_it->type);
            std::string note = media_placeholder(part_it->mime_type);
            if (message.role == "tool") {
                if (!message.content.empty()) message.content += '\n';
                message.content += note;
                message.content_parts.erase(part_it);
            } else {
                *part_it = core::llm::ContentPart::make_text(std::move(note));
            }
            ++report.media_cleared;
        }
    }

    if (!report.changed()) return {};
    return report;
}

} // namespace core::agent::history_microcompaction