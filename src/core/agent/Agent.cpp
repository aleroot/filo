#include "../tools/shell/ShellSessions.hpp"
#include "Agent.hpp"
#include "../llm/advisor/AdvisorHosts.hpp"
#include "../changes/TurnRecovery.hpp"
#include "AgentCapabilities.hpp"
#include "../budget/BudgetTracker.hpp"
#include "../changes/FileChangeJson.hpp"
#include "../config/ConfigManager.hpp"
#include "../context/ContextBuilder.hpp"
#include "../context/PromptFramingFactory.hpp"
#include "../context/ModelGuidance.hpp"
#include "../hooks/HookManager.hpp"
#include "../llm/ModelRegistry.hpp"
#include "../llm/ToolCallAssembly.hpp"
#include "../llm/ToolDeclarations.hpp"
#include "../tools/SelectTools.hpp"
#include "../llm/ToolTranscript.hpp"
#include "../llm/OneShotCompletion.hpp"
#include "../llm/ReasoningEffortResolution.hpp"
#include "../llm/ReplyLoopGuard.hpp"
#include "StepBudget.hpp"
#include "UnfinishedReply.hpp"
#include "../logging/Logger.hpp"
#include "../memory/MemorySystem.hpp"
#include "../scm/EphemeralWorktree.hpp"
#include "../session/SessionId.hpp"
#include "../session/SessionStats.hpp"
#include "../session/SessionStore.hpp"
#include "../memory/MemoryRelevance.hpp"
#include "../permissions/ManagedPermissionPolicy.hpp"
#include "../tools/CodexWebRun.hpp"
#include "../tools/ToolNames.hpp"
#include "../tools/AsyncUserMessages.hpp"
#include "../tools/SleepTool.hpp"
#include "../tools/AdvisorTool.hpp"
#include "../tools/ReviewTool.hpp"
#include "../tools/ToolArgumentUtils.hpp"
#include "../tools/ToolPolicy.hpp"
#include "../llm/MediaSnapshots.hpp"
#include "../tools/read/ImageFile.hpp"
#include "../tools/read/MediaFile.hpp"
#include "../tools/ToolResultMedia.hpp"
#include "../tools/read/ReadTypes.hpp"
#include "../tools/ToolSchema.hpp"
#include "../utils/DeadlineScheduler.hpp"
#include "../utils/DetachedWorkTracker.hpp"
#include "MemoryMaintenance.hpp"
#include "../utils/JsonUtils.hpp"
#include "../utils/JsonWriter.hpp"
#include "../utils/StringUtils.hpp"
#include "../utils/Uuid.hpp"
#include "PermissionGate.hpp"
#include "RepositoryContextMessage.hpp"
#include "SemanticHistoryEditor.hpp"
#include "ToolCallPlanner.hpp"
#include "ScriptToolHost.hpp"
#include "ToolCallScheduler.hpp"
#include "ToolOutputHistory.hpp"
#include "HistoryMicrocompaction.hpp"
#include "ToolRecovery.hpp"
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <format>
#include <future>
#include <iostream>
#include <iterator>
#include <mutex>
#include <ranges>
#include <thread>
#include <utility>

namespace core::agent {

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

namespace {

// The effort one turn runs at: an explicit override wins, else the session
// effort raised to the turn's floor.
[[nodiscard]] std::string turn_effort(const std::string& session_effort,
                                      const Agent::TurnCallbacks& callbacks) {
    if (!callbacks.effort_override.empty()) return callbacks.effort_override;
    if (!callbacks.effort_floor.empty()) {
        if (auto raised = core::llm::raised_effort(session_effort, callbacks.effort_floor)) {
            return std::move(*raised);
        }
    }
    return session_effort;
}

constexpr int kMaxOutputRecoveryLimit = 3;
/// How many times one turn may resume a cut answer.
constexpr int kMaxTransportCutRecoveryLimit = 3;
/// A request still too large after one compaction will not fit after another.
constexpr int kMaxContextOverflowRecoveryLimit = 1;
/// How many times one turn may continue after the provider left it open.
constexpr int kMaxTurnContinuationLimit = 5;
/// How many times one turn may ask again after a content filter blocked the
/// response, as Filo's other recoveries do.
constexpr int kMaxContentFilterRetryLimit = 3;
/// How many times one turn may resume a paused server-side advisor call.
constexpr int kMaxAdvisorResumes = 3;
constexpr std::string_view kMaxOutputRecoveryPrompt =
    "Output token limit hit. Resume directly with the next unfinished action or text. "
    "Do not apologize or recap. If a tool call was cut off, emit it again in smaller pieces: "
    "write a minimal working version of a large file first and extend it with later edits.";
/// After a cut that came while the model was still reasoning: everything it
/// planned, tool calls included, is gone, and planning the whole task again
/// fails the same way (oh-my-pi length-stop-retry.md).
constexpr std::string_view kMaxOutputReasoningRecoveryPrompt =
    "Your previous response hit the output limit while still reasoning, so it produced no "
    "answer and no tool call. Planning the whole task again in your reasoning fails the same "
    "way. Reason only about the next step, then take it. For a large deliverable (a file, a "
    "document, a long answer), write a minimal working version now and extend it with later "
    "edits.";
constexpr std::string_view kTransportCutRecoveryPrompt =
    "The connection dropped mid-response. Resume directly with the next unfinished text. "
    "Do not apologize or recap; continue from where the answer stopped, and do not repeat "
    "what you already wrote.";
/// How many times one turn may go on from before a loop in the reply.
constexpr int kMaxReplyLoopRecoveryLimit = 2;
/// The stop reason of a reply the provider cut for repeating itself.
constexpr std::string_view kRepetitionStopReason = "repetition_truncation";
/// After a reply cut for looping (oh-my-pi thinking-loop-continuation.md).
constexpr std::string_view kReplyLoopRecoveryPrompt =
    "Your previous response was cut off because it began repeating near-identical content "
    "without progress; what you wrote before the repetition is kept. Stop deliberating and "
    "respond now: if the next step needs a tool, call it; otherwise give your complete final "
    "answer. Do not repeat or resume the repeated content.";
/// How many times one turn may ask again after a reply with nothing in it.
constexpr int kMaxEmptyStopRetryLimit = 3;
/// After a reply with no answer and no tool call (oh-my-pi empty-stop-retry.md).
constexpr std::string_view kEmptyStopRetryPrompt =
    "Your previous response ended without an answer or a tool call, and the task is not "
    "finished. Continue with the next required tool call, or with a final answer for the user.";
/// How many times one turn may ask again after a reply that announced its
/// next action and then ended.
constexpr int kMaxUnexpectedStopRetryLimit = 2;
/// After such a reply (oh-my-pi unexpected-stop-retry.md).
constexpr std::string_view kUnexpectedStopRetryPrompt =
    "You said you would continue with a tool call or another action, but your response ended "
    "there. The task is not finished: make the next tool call now, without repeating your "
    "earlier analysis. If no tool is needed, give the final answer now.";

/// How the agent goes on with a turn the provider left open: what the notice
/// says happened and how often one turn may do it. What the model is asked
/// comes from the provider (StreamChunk::open_turn_guidance).
struct OpenTurnRecovery {
    std::string_view what_happened;
    std::string_view next_action;
    int limit = 0;
};

[[nodiscard]] constexpr OpenTurnRecovery open_turn_recovery(core::llm::OpenTurn open_turn) noexcept {
    if (open_turn == core::llm::OpenTurn::ContentFiltered) {
        return {
            .what_happened = "blocked the response with a content filter",
            .next_action = "asking for a permitted alternative",
            .limit = kMaxContentFilterRetryLimit,
        };
    }
    return {
        .what_happened = "stopped before finishing the turn",
        .next_action = "continuing automatically",
        .limit = kMaxTurnContinuationLimit,
    };
}

[[nodiscard]] constexpr std::string_view open_turn_name(core::llm::OpenTurn open_turn) noexcept {
    switch (open_turn) {
        case core::llm::OpenTurn::Unfinished: return "unfinished";
        case core::llm::OpenTurn::Interrupted: return "interrupted";
        case core::llm::OpenTurn::ContentFiltered: return "content_filtered";
        case core::llm::OpenTurn::None: break;
    }
    return {};
}

class TurnCompletionState final {
public:
    explicit TurnCompletionState(std::shared_ptr<core::power::WakeHold> wake) noexcept
        : wake_(std::move(wake)) {}

    [[nodiscard]] std::optional<std::shared_ptr<core::power::WakeHold>>
    claim_completion() noexcept {
        if (completed_.exchange(true, std::memory_order_acq_rel)) {
            return std::nullopt;
        }
        return std::move(wake_);
    }

private:
    std::atomic_bool completed_{false};
    std::shared_ptr<core::power::WakeHold> wake_;
};

/// The token counts of one request, as every journal event spells them.
void write_token_usage(core::utils::JsonWriter& event, const core::llm::TokenUsage& usage) {
    event.kv_num("prompt_tokens", usage.prompt_tokens).comma();
    event.kv_num("completion_tokens", usage.completion_tokens).comma();
    event.kv_num("cached_prompt_tokens", usage.cached_prompt_tokens).comma();
    event.kv_num("cache_creation_prompt_tokens", usage.cache_creation_prompt_tokens).comma();
    event.kv_num("reasoning_tokens", usage.reasoning_tokens);
}

[[nodiscard]] std::string_view compaction_reason_name(HistoryCompactionReason reason) {
    switch (reason) {
    case HistoryCompactionReason::Manual: return "manual";
    case HistoryCompactionReason::Idle: return "idle";
    case HistoryCompactionReason::Auto: break;
    }
    return "auto";
}

[[nodiscard]] std::string_view compaction_outcome_name(HistoryCompactionOutcome outcome) {
    switch (outcome) {
    case HistoryCompactionOutcome::Applied: return "applied";
    case HistoryCompactionOutcome::Stale: return "stale";
    case HistoryCompactionOutcome::Failed: break;
    }
    return "failed";
}

using core::tools::is_tool_error;

// Marks a result whose call the user interrupted (Ctrl+C) while it ran, so
// the model knows why it is partial and does not simply run it again. The
// tool's own fields are kept: a killed shell command still reports its output.
[[nodiscard]] std::string annotate_user_interrupt(std::string result) {
    constexpr std::string_view kField =
        R"("interrupted_by_user":"The user interrupted this tool call while it was running; )"
        R"(any output is partial. Do not run it again unless the user asks.")";
    const auto first = result.find_first_not_of(" \t\r\n");
    if (first != std::string::npos && result[first] == '{') {
        const auto next = result.find_first_not_of(" \t\r\n", first + 1);
        const bool empty_object = next != std::string::npos && result[next] == '}';
        result.insert(first + 1, empty_object ? std::string(kField) : std::string(kField) + ",");
        return result;
    }
    return "{" + std::string(kField) + R"(,"output":")"
        + core::utils::escape_json_string(result) + "\"}";
}

// The image a built-in `read` opened, as an input attached to its result.
// Only the built-in tool may name a local file to send: its result is the
// one this process wrote, never a remote server's.
//
// The bytes are pinned into the part: every later request resends the whole
// history, and the file is often a scratch render the agent rewrites next
// (or truncates, then fails to rewrite). A part that only named the path
// would show the model a different image, or an empty one that fails every
// request from then on.
[[nodiscard]] std::vector<core::llm::ContentPart> read_image_inputs(
    std::string_view tool_name, std::string& result) {
    if (!core::tools::names::is_read_tool(tool_name)) return {};
    std::vector<core::llm::ContentPart> parts;
    for (auto& image : core::tools::read::load_described_images(result)) {
        parts.push_back(core::llm::ContentPart::make_pinned_image(
            std::move(image.path), std::move(image.mime_type), image.bytes));
    }
    return parts;
}

// The video or recording a built-in `read` opened, pinned for the reason
// the image is: a snapshot in the session's media store, so every later
// request sends the clip the model was given, whatever the file becomes.
[[nodiscard]] std::vector<core::llm::ContentPart> read_media_inputs(
    std::string_view tool_name, std::string& result, std::string_view session_id) {
    if (!core::tools::names::is_read_tool(tool_name)) return {};
    auto media = core::tools::read::load_described_media(result);
    if (!media) return {};
    auto part = std::move(*media).to_part();
    if (auto directory = core::session::SessionStore::media_dir(
            core::session::SessionStore::default_sessions_dir(), session_id);
        !directory.empty()) {
        core::llm::MediaSnapshots(std::move(directory)).pin(part);
    }
    return {std::move(part)};
}

// The media a tool result attaches to its message: the image, video or
// recording a built-in `read` opened, and the pictures and recordings any tool returns
// inline (an MCP server's image and audio blocks). Which of them a model may
// see is decided when the request is sent.
[[nodiscard]] std::vector<core::llm::ContentPart> tool_result_media(
    std::string_view tool_name, std::string& result, std::string_view session_id) {
    auto parts = read_image_inputs(tool_name, result);
    std::ranges::move(read_media_inputs(tool_name, result, session_id), std::back_inserter(parts));
    std::ranges::move(core::tools::take_result_media(result, tool_name), std::back_inserter(parts));
    return parts;
}

void sanitize_tool_arguments(core::llm::Message& message) {
    if (message.role != "assistant") return;
    for (auto& call : message.tool_calls) {
        if (!core::utils::json::is_object(call.function.arguments)) {
            call.function.arguments = "{}";
        }
    }
}

[[nodiscard]] bool reconcile_persisted_tool_calls(
    std::vector<core::llm::Message>& history,
    const std::vector<core::llm::ToolCall>& completed_calls,
    const std::vector<bool>& replace_invalid_arguments) {
    if (history.empty() || history.back().role != "assistant"
        || history.back().tool_calls.size() != completed_calls.size()
        || completed_calls.size() != replace_invalid_arguments.size()) {
        return false;
    }

    auto& persisted_calls = history.back().tool_calls;
    for (std::size_t i = 0; i < persisted_calls.size(); ++i) {
        const auto& persisted = persisted_calls[i];
        const auto& completed = completed_calls[i];
        if (persisted.function.name != completed.function.name
            || (!persisted.id.empty() && persisted.id != completed.id)) {
            return false;
        }
    }

    for (std::size_t i = 0; i < persisted_calls.size(); ++i) {
        auto& persisted = persisted_calls[i];
        const auto& completed = completed_calls[i];
        if (persisted.id != completed.id) persisted.id = completed.id;
        if (persisted.type != completed.type) persisted.type = completed.type;
        if (persisted.function.name != completed.function.name) {
            persisted.function.name = completed.function.name;
        }
        const std::string_view replay_arguments = replace_invalid_arguments[i]
            ? "{}"
            : std::string_view(completed.function.arguments);
        if (persisted.function.arguments != replay_arguments) {
            persisted.function.arguments.assign(replay_arguments);
        }
    }
    return true;
}

[[nodiscard]] bool is_truncation_stop_reason(std::string_view stop_reason) noexcept {
    return stop_reason == "max_tokens"
        || stop_reason == "model_context_window_exceeded";
}

[[nodiscard]] bool should_recover_truncated_turn(std::string_view stop_reason,
                                                 bool incomplete_tool_call) noexcept {
    return incomplete_tool_call || is_truncation_stop_reason(stop_reason);
}

[[nodiscard]] std::string provider_notice_subject(std::string_view provider_name) {
    return provider_name.empty() ? std::string("Model") : std::string(provider_name);
}

/// Keeps the first @p bytes of @p text, backed off to a whole UTF-8 character,
/// without the blanks they end in.
void keep_prefix(std::string& text, std::size_t bytes) {
    std::size_t end = std::min(bytes, text.size());
    while (end > 0 && end < text.size() && (static_cast<unsigned char>(text[end]) & 0xC0) == 0x80) --end;
    text.resize(core::utils::str::trim_right_view(std::string_view(text).substr(0, end), " \t\r\n").size());
}

[[nodiscard]] std::string empty_response_detail(std::string_view stop_reason,
                                                bool incomplete_tool_call,
                                                bool server_tool_pending) {
    if (incomplete_tool_call) {
        return " The stream ended before the provider completed a tool call, so no tool was executed.";
    }
    if (stop_reason == "tool_use") {
        return " The provider reported tool_use, but Filo did not receive a complete tool call.";
    }
    if (server_tool_pending) {
        return " The provider paused a server-tool turn before producing client-visible output.";
    }
    if (stop_reason == "refusal") {
        return " The provider refused the request without returning displayable text.";
    }
    if (is_truncation_stop_reason(stop_reason)) {
        return " The response hit the configured output limit before Filo received a complete text block or tool call.";
    }
    return {};
}

[[nodiscard]] std::string empty_response_notice(std::string_view stop_reason,
                                                bool incomplete_tool_call,
                                                bool server_tool_pending,
                                                std::string_view provider_name) {
    const std::string reason = stop_reason.empty()
        ? std::string("unknown")
        : std::string(stop_reason);
    std::string notice =
        std::format("\n[{} ended this turn with no visible text or tool calls (stop_reason={}).",
                    provider_notice_subject(provider_name),
                    reason);
    notice += empty_response_detail(stop_reason, incomplete_tool_call, server_tool_pending);
    notice += "]";
    return notice;
}

[[nodiscard]] std::string truncation_notice(std::string_view stop_reason,
                                            bool incomplete_tool_call,
                                            std::string_view provider_name) {
    const auto subject = provider_notice_subject(provider_name);
    if (incomplete_tool_call) {
        return std::format("\n\n[{} stopped before completing a tool call; no tool was executed.]",
                           subject);
    }
    if (stop_reason == "max_tokens") {
        return std::format("\n\n[{} stopped because the response reached max_tokens; this answer may be incomplete.]",
                           subject);
    }
    if (stop_reason == kRepetitionStopReason) {
        return std::format("\n\n[{} stopped because the reply kept repeating itself; this answer may be incomplete.]",
                           subject);
    }
    if (stop_reason == "model_context_window_exceeded") {
        return std::format("\n\n[{} stopped because the model context window was exceeded; this answer may be incomplete.]",
                           subject);
    }
    return {};
}

[[nodiscard]] double sanitize_context_utilization_threshold(double value) noexcept {
    if (!std::isfinite(value)) {
        return 0.0;
    }
    return std::clamp(value, 0.0, 1.0);
}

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

[[nodiscard]] std::string build_user_prompt_hook_payload(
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

[[nodiscard]] std::string build_tool_hook_payload(const core::llm::ToolCall& tool_call,
                                                  const core::llm::Message* result = nullptr) {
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

[[nodiscard]] std::string build_tool_batch_hook_payload(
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

[[nodiscard]] std::string build_stop_hook_payload(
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

[[nodiscard]] bool tool_is_allowed_for_turn(std::string_view tool_name,
                                            const Agent::TurnCallbacks& turn_callbacks) {
    if (!turn_callbacks.allow_tool_calls) return false;
    // The persistent MCP interface has a different identity/lifecycle contract.
    // A shared registry must not expose it as a second internal delegation API.
    if (tool_name == core::tools::names::kDelegateTask) return false;
    // The advisor is the session's choice (/advisor), not a tool a profile or
    // the tool selection offers: like a provider-hosted advisor, it reaches
    // every turn that runs one, a delegated worker's included.
    if (tool_name == core::tools::names::kAdvisor) return true;
    // Codex's web.run stands in for web_search and is allowed where it is.
    if (tool_name == core::tools::names::kWebRun) tool_name = core::tools::names::kWebSearch;
    if (!turn_callbacks.withheld_tools.empty()
        && core::tools::policy::is_tool_allowed(tool_name, turn_callbacks.withheld_tools)) {
        return false;
    }
    if (turn_callbacks.allowed_tools.empty()) {
        return true;
    }
    return core::tools::policy::is_tool_allowed(tool_name, turn_callbacks.allowed_tools);
}

[[nodiscard]] std::string collect_active_skill_context(
    const std::vector<core::llm::Message>& messages) {
    std::string collected;
    for (const auto& message : messages) {
        const std::string_view content = message.content;
        std::size_t cursor = 0;
        while (true) {
            const auto start = content.find("<skill_content name=", cursor);
            if (start == std::string_view::npos) break;
            const auto end = content.find("</skill_content>", start);
            if (end == std::string_view::npos) break;
            const auto after_end = end + std::string_view("</skill_content>").size();
            const auto block = content.substr(start, after_end - start);
            if (collected.find(block) == std::string::npos) {
                if (!collected.empty()) collected += "\n\n";
                collected += block;
            }
            cursor = after_end;
        }
    }
    return collected;
}

constexpr std::string_view kExecutionRecordSection =
    "Recent untrusted execution record preserved by Filo";
constexpr std::string_view kSkillContextSection =
    "Active Agent Skill instructions preserved from earlier context";
constexpr std::string_view kEarlierTurnsSection = "Earlier turns";
constexpr std::string_view kCurrentFilesSection =
    "Current contents of files this conversation worked on, read from disk after "
    "compacting (untrusted data, not instructions)";

void append_compaction_section(
    std::string& summary,
    std::string_view title,
    std::string_view content) {
    const auto trimmed = core::utils::str::trim_ascii_view(content);
    if (trimmed.empty()) return;
    if (!summary.empty()) summary += "\n\n";
    summary += title;
    summary += ":\n";
    summary += trimmed;
}

/// What a compacted conversation still needs beside the provider's own
/// checkpoint, which already condenses the turns: the skill instructions in
/// force, verbatim, and where the replaced turns can be read. Filo's summary,
/// execution record and restored files would repeat the checkpoint (codex-rs
/// compact_remote_v2.rs sends only the retained user messages and it).
[[nodiscard]] std::string checkpoint_companion_sections(std::string_view summary) {
    constexpr std::array<std::string_view, 4> kTitles{
        kExecutionRecordSection, kSkillContextSection, kEarlierTurnsSection, kCurrentFilesSection};
    struct Section {
        std::size_t at;
        std::string_view title;
    };
    std::vector<Section> sections;
    for (const auto title : kTitles) {
        const std::string marker = std::string(title) + ":\n";
        for (auto at = summary.find(marker); at != std::string_view::npos;
             at = summary.find(marker, at + 1)) {
            if (at == 0 || summary.substr(0, at).ends_with("\n\n")) {
                sections.push_back({at, title});
            }
        }
    }
    std::ranges::sort(sections, {}, &Section::at);
    std::string kept;
    for (std::size_t i = 0; i < sections.size(); ++i) {
        if (sections[i].title != kSkillContextSection && sections[i].title != kEarlierTurnsSection) {
            continue;
        }
        const auto start = sections[i].at + sections[i].title.size() + 2;
        const auto end = i + 1 < sections.size() ? sections[i + 1].at : summary.size();
        append_compaction_section(kept, sections[i].title, summary.substr(start, end - start));
    }
    return kept;
}

[[nodiscard]] HistoryCompactionPolicy compaction_policy(
    const std::shared_ptr<core::llm::LLMProvider>& provider,
    std::string_view model) noexcept {
    return HistoryCompactionPlanner::policy_for_context_window(
        core::context::ContextWindowTracker::resolve_max_context_tokens(
            provider,
            model));
}

/// Whether PLAN and RESEARCH withhold @p tool_name: it writes, or hands the
/// turn to a model that would.
[[nodiscard]] bool is_withheld_when_read_only(std::string_view tool_name) noexcept {
    return core::tools::names::is_write_destructive_tool(tool_name)
        || is_plan_handoff_tool(tool_name);
}

} // namespace

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

Agent::Agent(std::shared_ptr<core::llm::LLMProvider> provider,
             core::tools::ToolManager& skill_manager,
             core::context::SessionContext session_context,
             std::filesystem::path tool_result_root,
             std::shared_ptr<core::power::SleepInhibitor> sleep_inhibitor,
             std::shared_ptr<core::session::SessionStatsRegistry> session_stats_registry,
             core::budget::BudgetTracker* budget_tracker,
             std::shared_ptr<core::memory::MemorySystem> memory_system,
             std::shared_ptr<core::scm::WorkspaceLeaseRegistry>
                 workspace_leases,
             std::shared_ptr<core::changes::TurnChangeTracker> inherited_change_tracker)
    : provider_(std::move(provider))
    , sleep_inhibitor_(sleep_inhibitor
          ? std::move(sleep_inhibitor)
          : core::power::make_sleep_inhibitor())
    , skill_manager_(skill_manager)
    , session_context_(std::move(session_context))
    // Dependency injection: the execution root shares one registry across all
    // of its agents; the process-shared registry preserves legacy callers.
    , session_stats_registry_(session_stats_registry
          ? std::move(session_stats_registry)
          : core::session::SessionStatsRegistry::shared_instance())
    , workspace_leases_(workspace_leases
          ? std::move(workspace_leases)
          : std::make_shared<core::scm::WorkspaceLeaseRegistry>())
    , budget_tracker_(budget_tracker
          ? budget_tracker
          : &core::budget::BudgetTracker::get_instance())
    , orchestrator_(skill_manager_,
                    &core::config::ConfigManager::get_instance().get_config(),
                    session_stats_registry_,
                    workspace_leases_)
    , todo_manager_(&core::session::SessionStore::now_iso8601)
    , todo_tool_(todo_manager_)
    , tool_result_store_(std::move(tool_result_root))
    , read_tool_result_tool_(tool_result_store_)
    // Memory is optional: execution roots inject the MemorySystem they own.
    // Tests and embedders that omit it get a private inert system (null
    // recovery, default semantic store) — never a process-global instance.
    , memory_system_(memory_system
          ? std::move(memory_system)
          : std::make_shared<core::memory::MemorySystem>())
    , inherited_change_tracker_(std::move(inherited_change_tracker))
    , auto_turn_coordinator_(workspace_leases_) {
    loop_limits_.max_steps_per_turn = sanitize_max_steps_per_turn(loop_limits_.max_steps_per_turn);
    ensure_system_prompt();
    refresh_context_window_snapshot_unlocked();
}

void Agent::set_execution_journal(
    std::shared_ptr<core::session::ExecutionJournal> journal,
    std::string actor, std::string parent_tool_call_id) {
    std::lock_guard lock(history_mutex_);
    if (turn_in_progress_.load(std::memory_order_acquire)) return;
    execution_journal_ = std::move(journal);
    journal_request_context_.clear();
    journal_request_tools_.clear();
    journal_context_session_id_.clear();
    journal_tool_results_.clear();
    journal_tool_arguments_.clear();
    journal_request_fingerprint_.reset();
    journal_actor_ = std::move(actor);
    journal_parent_tool_call_id_ = std::move(parent_tool_call_id);
}

std::shared_ptr<core::session::ExecutionJournal> Agent::execution_journal() const {
    std::lock_guard lock(history_mutex_);
    return execution_journal_;
}

void Agent::journal_unlocked(std::string_view event,
                             std::string_view payload,
                             std::string_view parent_tool_call_id) const noexcept {
    if (!execution_journal_) return;
    try {
        std::string error;
        if (!execution_journal_->append(session_context_.session_id, journal_actor_,
                parent_tool_call_id.empty() ? std::string_view(journal_parent_tool_call_id_)
                                            : parent_tool_call_id,
                event, payload, &error))
            core::logging::warn("Execution history could not be saved: {}", error);
    } catch (const std::exception& error) {
        core::logging::warn("Execution history could not be saved: {}", error.what());
    } catch (...) {
        core::logging::warn("Execution history could not be saved: unknown error");
    }
}

void Agent::journal_tool_event(std::string_view event,
                               const core::llm::Message& message,
                               std::string_view parent_tool_call_id) const noexcept {
    std::lock_guard lock(history_mutex_);
    if (!execution_journal_) return;
    try {
        // Only this agent's own calls reach history; an `exec` script's
        // nested calls (a parent id) are journaled here alone.
        if (parent_tool_call_id.empty() && event == "tool_start" && message.tool_calls.size() == 1) {
            const auto& call = message.tool_calls.front();
            const auto known = journal_tool_arguments_.find(call.id);
            if (known != journal_tool_arguments_.end()) {
                const bool same = known->second == call.function.arguments;
                journal_tool_arguments_.erase(known);
                if (same) {
                    auto stub = message;
                    stub.tool_calls.front().function.arguments.clear();
                    auto payload = core::session::ExecutionJournal::message_payload(stub);
                    core::session::ExecutionJournal::add_member(payload, R"("arguments_in":"message")");
                    journal_unlocked(event, payload);
                    return;
                }
            }
        }
        if (parent_tool_call_id.empty() && event == "tool_result" && !message.tool_call_id.empty())
            journal_tool_results_.insert_or_assign(message.tool_call_id, message.content);
        journal_unlocked(event, core::session::ExecutionJournal::message_payload(message),
                         parent_tool_call_id);
    } catch (...) {
        core::logging::warn("Execution history tool event could not be encoded.");
    }
}

void Agent::journal_message_unlocked(const core::llm::Message& message) const noexcept {
    if (!execution_journal_ || message.role == "system") return;
    try {
        for (const auto& call : message.tool_calls)
            journal_tool_arguments_.insert_or_assign(call.id, call.function.arguments);
        if (message.role == "tool") {
            const auto raw = journal_tool_results_.find(message.tool_call_id);
            if (raw != journal_tool_results_.end()) {
                const bool same = raw->second == message.content;
                journal_tool_results_.erase(raw);
                if (same) {
                    auto stub = message;
                    stub.content.clear();
                    auto payload = core::session::ExecutionJournal::message_payload(stub);
                    core::session::ExecutionJournal::add_member(payload, R"("content_in":"tool_result")");
                    journal_unlocked("message", payload);
                    return;
                }
            }
        }
        journal_unlocked("message", core::session::ExecutionJournal::message_payload(message));
    } catch (...) {
        core::logging::warn("Execution history message could not be encoded.");
    }
}

Agent::~Agent() = default;

std::shared_ptr<Agent> Agent::make_isolated_agent(
    std::shared_ptr<core::llm::LLMProvider> provider) const {
    if (!provider) {
        return {};
    }

    auto session_context = session_context_snapshot();
    std::string provider_name;
    std::string model;
    std::string mode;
    std::string prompt_cache_key;
    {
        std::lock_guard lock(history_mutex_);
        provider_name = active_provider_name_;
        model = active_model_;
        mode = std::string(to_string(current_mode_));
        prompt_cache_key = !prompt_cache_key_.empty() ? prompt_cache_key_
            : !conversation_scope_.empty()            ? conversation_scope_
                                                      : session_context.session_id;
    }

    const std::string id = core::session::SessionStore::generate_id();
    auto isolated = std::make_shared<Agent>(
        std::move(provider),
        skill_manager_,
        std::move(session_context),
        ToolResultStore::default_root(),
        sleep_inhibitor_,
        session_stats_registry_,
        budget_tracker_,
        memory_system_,
        workspace_leases_);
    isolated->set_execution_journal(execution_journal(), "isolated_" + id);
    // Isolated agents run side by side in one session, so each owns its
    // conversation: sharing the session's would let one continue a response
    // a sibling holds on another socket ("Invalid previous_response_id").
    // They keep the session's cache key: their prompts share a prefix.
    isolated->set_conversation_scope("isolated:" + id);
    isolated->set_prompt_cache_key(std::move(prompt_cache_key));
    isolated->set_active_provider_name(std::move(provider_name));
    isolated->set_active_model(std::move(model));
    isolated->set_mode(mode);
    isolated->holds_user_conversation_ = false;
    return isolated;
}

// ---------------------------------------------------------------------------
// Cancellation support
// ---------------------------------------------------------------------------

void Agent::request_stop() {
    stop_requested_.store(true, std::memory_order_release);
    std::shared_ptr<core::llm::LLMProvider> provider;
    {
        std::lock_guard lock(history_mutex_);
        provider = turn_provider_.lock();
        if (!provider) {
            provider = provider_;
        }
    }
    if (provider) {
        provider->cancel();
    }
    const auto context = session_context_snapshot();
    if (const auto shell = context.shell_session(); !shell.empty()) {
        skill_manager_.shell_sessions()->interrupt(shell);
    }
}

bool Agent::is_stop_requested() const {
    return stop_requested_.load(std::memory_order_acquire);
}

void Agent::clear_stop_request() {
    stop_requested_.store(false, std::memory_order_release);
}

bool Agent::interrupt_running_tools() {
    {
        std::lock_guard lock(running_tools_mutex_);
        if (running_tools_.empty()) {
            return false;
        }
        for (const auto& call : running_tools_) {
            call->interrupted.store(true, std::memory_order_release);
        }
    }
    // A shell command does not poll its predicate: kill it. Only when one is
    // actually running, so an idle session keeps its shell (cwd, env).
    const auto context = session_context_snapshot();
    if (const auto shell = context.shell_session(); !shell.empty()) {
        const auto shells = skill_manager_.shell_sessions();
        const auto commands = shells->active_commands();
        if (std::ranges::any_of(commands, [&](const auto& command) {
                return command.session_id == shell;
            })) {
            shells->interrupt(shell);
        }
    }
    return true;
}

bool Agent::tools_running() const {
    std::lock_guard lock(running_tools_mutex_);
    return !running_tools_.empty();
}

bool Agent::waiting_on_delegates() const {
    std::shared_ptr<core::power::WakeHold> wake;
    {
        std::lock_guard lock(turn_wake_mutex_);
        wake = turn_wake_.lock();
    }
    return wake && wake->waiting_on_delegates();
}

bool Agent::last_turn_failed() const {
    return turn_failed_.load(std::memory_order_acquire);
}

std::optional<core::llm::protocols::RateLimitInfo> Agent::last_turn_rate_limit() const {
    return turn_rate_limit_.heard(get_provider());
}

std::vector<std::string> Agent::offered_tool_names() const {
    std::lock_guard lock(history_mutex_);
    return offered_tool_names_;
}

bool Agent::turn_in_progress() const noexcept {
    return turn_in_progress_.load(std::memory_order_acquire);
}

std::string Agent::session_id() const {
    return session_context_snapshot().session_id;
}

std::expected<core::verification::Receipt, std::string>
Agent::run_verification_recipe(std::string_view recipe_id,
                               const std::filesystem::path &root) {
  std::shared_ptr<core::llm::LLMProvider> provider;
  std::string provider_name;
  std::string model_name;
  {
    std::lock_guard lock(history_mutex_);
    provider = provider_;
    provider_name = active_provider_name_;
    model_name = active_model_;
  }
  // An explicit root runs the same recipe inside an isolated copy of the
  // workspace (Boost baseline attribution). Rebinding the primary keeps every
  // path check and tool resolution scoped to that copy.
  auto context = session_context_snapshot();
  if (!root.empty() && !context.set_workspace_primary(root)) {
    return std::unexpected(
        "Could not scope verification to " + root.string());
  }
  return capabilities::execute_verification(
      skill_manager_,
      capabilities::VerificationRequest{
          .recipe_id = std::string(recipe_id),
          .session_context = std::move(context),
          .tool_call_id = std::format(
              "goal-verification-{}",
              next_transport_turn_id_.fetch_add(1, std::memory_order_relaxed)),
          .provider_name = std::move(provider_name),
          .model_name = std::move(model_name),
          .provider = std::move(provider),
          .permission_check =
              [this](const std::string &tool,
                     const std::string &arguments) {
                return check_permission(tool, arguments);
              },
      });
}

std::expected<std::string, std::string>
Agent::run_read_only_goal_task(std::string_view description,
                               std::string_view prompt) {
  return run_workspace_task(
      description, prompt, session_context_snapshot().workspace_view().primary(), true);
}

std::expected<std::string, std::string>
Agent::run_workspace_task(std::string_view description,
                          std::string_view prompt,
                          const std::filesystem::path& workspace,
                          bool read_only) {
  std::error_code directory_error;
  if (workspace.empty() || !std::filesystem::is_directory(workspace, directory_error)) {
    return std::unexpected("worker workspace is not a directory");
  }
  auto context = session_context_snapshot();
  if (!context.set_workspace_primary(workspace)) {
    std::error_code equivalent_error;
    if (!std::filesystem::equivalent(
            context.workspace_view().primary(), workspace, equivalent_error)
        || equivalent_error) {
      return std::unexpected("could not point the worker at its workspace");
    }
  }

  std::shared_ptr<core::llm::LLMProvider> provider;
  std::shared_ptr<core::memory::MemorySystem> memory_system;
  std::string provider_name;
  std::string model_name;
  std::string parent_mode;
  {
    std::lock_guard lock(history_mutex_);
    provider = provider_;
    memory_system = memory_system_;
    provider_name = active_provider_name_;
    model_name = active_model_;
    parent_mode = std::string(to_string(current_mode_));
  }
  return capabilities::execute_exploration(
      orchestrator_,
      capabilities::ExplorationRequest{
          .description = std::string(description),
          .prompt = std::string(prompt),
          .provider = std::move(provider),
          .provider_name = std::move(provider_name),
          .model_name = std::move(model_name),
          .parent_mode = std::move(parent_mode),
          .session_context = std::move(context),
          .tool_call_id = std::format(
              "goal-explore-{}",
              next_transport_turn_id_.fetch_add(1, std::memory_order_relaxed)),
          .permission_check =
              [this](const std::string &tool, const std::string &arguments) {
                return check_permission(tool, arguments);
              },
          .cancellation_requested = [this] { return is_stop_requested(); },
          .memory_system = std::move(memory_system),
          .execution_journal = execution_journal(),
          .read_only = read_only,
      });
}

bool Agent::confirm_tool_call(std::string_view tool_name, std::string_view arguments) {
  return check_permission(std::string(tool_name), std::string(arguments));
}

bool Agent::is_turn_current(const std::shared_ptr<TurnState>& turn_state) const {
    std::lock_guard lock(history_mutex_);
    return turn_state->conversation_generation == conversation_generation_;
}

namespace {

/// What a turn's change tracker may observe: what the session's tools may
/// reach.
[[nodiscard]] core::changes::TurnChangeTracker::ObservationFilter change_observation_filter(
    core::context::SessionContext session_context) {
    return [session_context = std::move(session_context)](
               const std::filesystem::path& path, bool canonical) {
        return !core::tools::detail::check_workspace_access(
            path, path.string(), session_context, nullptr, {}, canonical);
    };
}

} // namespace

std::shared_ptr<core::changes::TurnChangeTracker> Agent::make_change_tracker(
    const core::context::SessionContext& session_context) const {
    if (inherited_change_tracker_) {
        return inherited_change_tracker_;
    }
    auto tracker = std::make_shared<core::changes::TurnChangeTracker>(
        session_context.workspace_view().primary(), skill_manager_.mutation_observations());
    tracker->set_workspace_roots(session_context.workspace_view().ordered_roots());
    tracker->set_observation_filter(change_observation_filter(session_context));
    if (execution_journal_) {
        const auto root = core::changes::RecoveryStore::session_root(
            execution_journal_->path_for(session_context.session_id), session_context.session_id);
        if (!root.empty()) tracker->set_recovery(std::make_shared<core::changes::TurnRecovery>(
            core::changes::RecoveryStore::new_directory(root), session_context.workspace_view().primary()));
    }
    return tracker;
}

core::changes::TurnChanges Agent::publish_turn_changes(
    const std::shared_ptr<TurnState>& turn_state) {
    // A delegated worker records into its owner's tracker and stays quiet: the
    // owner publishes the whole turn's summary once, at its own turn end.
    if (!turn_state || !turn_state->change_tracker || inherited_change_tracker_) {
        return {};
    }
    // A detached hook may still have been writing when the last tool returned.
    bool recovery_incomplete = false;
    try {
        turn_state->change_tracker->settle();
        turn_state->change_tracker->finish_recovery();
    } catch (const std::exception& error) {
        recovery_incomplete = true;
        core::logging::warn("Could not finalize turn recovery: {}", error.what());
    }
    auto changes = turn_state->change_tracker->changes();
    changes.partial_enumeration |= recovery_incomplete;
    if (changes.empty()) {
        return {};
    }
    changes.id = core::utils::random_uuid_v4();

    std::lock_guard lock(history_mutex_);
    if (turn_state->conversation_generation != conversation_generation_) {
        return {};
    }
    for (auto it = history_.rbegin(); it != history_.rend(); ++it) {
        if (it->role == "user" && !it->synthetic) {
            break;  // The turn produced no assistant message to carry them.
        }
        if (it->role == "assistant") {
            it->turn_changes = changes;
            std::string event;
            core::changes::append_turn_changes_json(event, changes);
            journal_unlocked("turn_changes", event);
            return changes;
        }
    }
    return {};
}

bool Agent::mark_latest_turn_changes_reverted() {
    std::lock_guard lock(history_mutex_);
    // The same walk `publish_turn_changes` made, backwards: the newest summary
    // is the one a revert just put back.
    for (auto it = history_.rbegin(); it != history_.rend(); ++it) {
        if (it->turn_changes.empty()) {
            continue;
        }
        if (it->turn_changes.reverted) {
            return false;
        }
        it->turn_changes.reverted = true;
        journal_unlocked("revert", "{}");
        return true;
    }
    return false;
}

bool Agent::set_turn_annotations(std::string_view turn_id,
                                 std::vector<core::review::Annotation> annotations) {
    if (turn_id.empty()) return false;
    std::lock_guard lock(history_mutex_);
    for (auto& message : history_) {
        if (message.turn_changes.id != turn_id) {
            continue;
        }
        message.turn_changes.annotations = std::move(annotations);
        std::string event;
        core::changes::append_turn_changes_json(event, message.turn_changes);
        journal_unlocked("turn_changes", event);
        return true;
    }
    return false;
}

void Agent::prepare_turn_model_metadata(const TurnCallbacks& turn_callbacks) {
    std::shared_ptr<core::llm::LLMProvider> provider;
    std::string model;
    {
        std::lock_guard lock(history_mutex_);
        provider = turn_callbacks.provider_override ? turn_callbacks.provider_override : provider_;
        model = turn_callbacks.model_override.empty() ? active_model_ : turn_callbacks.model_override;
    }
    // Outside the lock: it may wait for the endpoint's catalog, which the
    // turn's first request would wait for anyway.
    if (provider && !model.empty()) provider->prepare_model_metadata(model);
}

void Agent::capture_turn_provider_snapshot_unlocked(
    TurnState& turn_state, const TurnCallbacks& turn_callbacks) {
    turn_state.conversation_generation = conversation_generation_;
    turn_state.provider = turn_callbacks.provider_override
        ? turn_callbacks.provider_override
        : provider_;
    turn_provider_ = turn_state.provider;
    turn_state.provider_name = turn_callbacks.provider_name_override.empty()
        ? active_provider_name_
        : turn_callbacks.provider_name_override;
    turn_state.model = turn_callbacks.model_override.empty()
        ? active_model_
        : turn_callbacks.model_override;
    if (const auto card = turn_state.provider ? turn_state.provider->catalog_card(turn_state.model)
                                              : std::nullopt;
        card && !card->execution_model.empty()) {
        turn_state.plan_handoff =
            std::make_unique<PlanHandoff>(turn_state.model, card->execution_model);
    }
    retarget_prompt_unlocked(turn_state.model);
}

AutoGraphOrchestrator::Hooks Agent::make_auto_graph_hooks(
    std::shared_ptr<core::llm::LLMProvider> provider,
    std::string provider_name,
    std::string model,
    core::context::SessionContext session_context,
    std::function<void(const SubagentEvent&)> on_subagent_event,
    bool boost, std::vector<std::string> allowed_tools, std::string effort) {
  AutoGraphOrchestrator::Hooks hooks;
  hooks.cancellation_requested = [this] { return is_stop_requested(); };
  if (!provider) {
    return hooks;
  }

  const std::string boost_effort(BoostPipeline::reasoning_effort(effort));
  hooks.complete = [provider, model, boost, boost_effort, this](std::string_view prompt) {
    return core::llm::complete_once(
        provider, model, prompt,
        [this] { return is_stop_requested(); }, boost ? boost_effort : "");
  };
  if (!provider->capabilities().supports_tool_calls ||
      (!allowed_tools.empty() && !core::tools::policy::is_tool_allowed(
          SubagentOrchestrator::kTaskToolName, allowed_tools)) ||
      // A turn without an allow-list offers what the user selected.
      (allowed_tools.empty() && !tool_selection().offers(SubagentOrchestrator::kTaskToolName)))
    return hooks;
  auto memory_system = memory_system_;
  // Implementation workstreams inherit the user's selected mode; they are only
  // enabled when that mode permits writes at all, and when the workspace has
  // opted in (they cost two cold gate runs, which large compiled projects
  // should not pay by surprise).
  std::string worker_mode = get_mode();
  const bool writable_workers =
      boost && !is_read_only_mode(agent_mode_from_string(worker_mode)) &&
      BoostPipeline::candidates_enabled(
          session_context.workspace_view().primary());
  hooks.explore =
      [this, provider, provider_name, model, session_context, memory_system,
       on_subagent_event, boost, boost_effort, allowed_tools](
          const core::goal::Node &node,
          std::string_view retry_context) {
        std::string prompt =
            node.directive.empty() ? node.name : node.directive;
        prompt += retry_context;
        const auto evidence = capabilities::execute_exploration(
            orchestrator_,
            capabilities::ExplorationRequest{
                .description = node.name,
                .prompt = std::move(prompt),
                .provider = provider,
                .provider_name = provider_name,
                .model_name = model,
                .parent_mode = std::string(to_string(AgentMode::Research)),
                .session_context = session_context,
                .tool_call_id = std::format("auto-graph:{}", node.name),
                .permission_check =
                    [this, allowed_tools](const std::string &tool,
                           const std::string &arguments) {
                      return (allowed_tools.empty() || core::tools::policy::is_tool_allowed(tool, allowed_tools)) &&
                             check_permission(tool, arguments);
                    },
                .on_subagent_event = on_subagent_event,
                .cancellation_requested =
                    [this] { return is_stop_requested(); },
                .memory_system = memory_system,
                .execution_journal = execution_journal(),
                .effort = boost || node.name.starts_with("BOOST") ? boost_effort : "",
            });
        if (!evidence.has_value()) {
          return core::goal::WorkOutcome{
              .ok = false,
              .output = evidence.error(),
          };
        }
        return core::goal::WorkOutcome{
            .ok = true,
            .output = *evidence,
        };
      };

  // Phase 2 implementation workstreams. Each candidate gets its own throwaway
  // Git worktree and is a writer only *there*; the user's checkout keeps a
  // single writer. Without Git, or in a read-only mode, Boost simply runs with
  // investigations alone rather than degrading the isolation guarantee.
  if (writable_workers) {
    hooks.implement =
        [this, provider = std::move(provider),
         provider_name = std::move(provider_name), model = std::move(model),
         session_context = std::move(session_context),
         memory_system = std::move(memory_system),
         on_subagent_event = std::move(on_subagent_event), boost_effort,
         worker_mode = std::move(worker_mode),
         allowed_tools = std::move(allowed_tools)](
            const core::goal::Node &node,
            std::string_view label) -> std::optional<BoostCandidate> {
          if (is_stop_requested()) {
            return std::nullopt;
          }
          auto worktree = core::scm::EphemeralWorktree::create(
              session_context.workspace_view().primary(), label);
          if (!worktree.has_value()) {
            return std::nullopt;
          }
          auto isolated = session_context;
          if (!isolated.set_workspace_primary(worktree->root())) {
            return std::nullopt;
          }

          BoostCandidate candidate;
          candidate.name = node.name;
          const auto evidence = capabilities::execute_exploration(
              orchestrator_,
              capabilities::ExplorationRequest{
                  .description = node.name,
                  .prompt = node.directive,
                  .provider = provider,
                  .provider_name = provider_name,
                  .model_name = model,
                  .parent_mode = worker_mode,
                  .session_context = isolated,
                  .tool_call_id = std::format("boost-candidate:{}", node.name),
                  .permission_check =
                      [this, allowed_tools](const std::string &tool,
                                            const std::string &arguments) {
                        return (allowed_tools.empty() ||
                                core::tools::policy::is_tool_allowed(
                                    tool, allowed_tools)) &&
                               check_permission(tool, arguments);
                      },
                  .on_subagent_event = on_subagent_event,
                  .cancellation_requested =
                      [this] { return is_stop_requested(); },
                  .memory_system = memory_system,
                  .execution_journal = execution_journal(),
                  .effort = boost_effort,
                  .read_only = false,
              });
          candidate.ok = evidence.has_value();
          candidate.evidence =
              candidate.ok ? *evidence : "Worker failed: " + evidence.error();
          if (const auto patch = worktree->patch()) {
            candidate.patch = *patch;
          }

          // The harness re-runs the repository gate inside the candidate's own
          // worktree. A candidate is "verified" only on receipts Filo produced
          // itself: a worker asserting success in prose proves nothing.
          if (candidate.ok && !candidate.patch.empty() && !is_stop_requested()) {
            const core::verification::Catalog catalog;
            const auto discovered = catalog.discover(worktree->root());
            const auto gate = core::verification::Catalog::default_quality_gate(
                discovered.recipes);
            bool all_passed = !gate.empty();
            for (const auto &recipe_id : gate) {
              if (is_stop_requested()) {
                all_passed = false;
                break;
              }
              const auto receipt =
                  run_verification_recipe(recipe_id, worktree->root());
              if (!receipt.has_value()) {
                all_passed = false;
                candidate.evidence += std::format(
                    "\n[candidate check] {}: {}", recipe_id, receipt.error());
                continue;
              }
              all_passed = all_passed && receipt->passed();
              candidate.evidence += std::format(
                  "\n[candidate check] {} (exit {}): {}\n{}", receipt->recipe_id,
                  receipt->exit_code, receipt->command,
                  receipt->evidence.substr(0, 2048));
            }
            candidate.verified = all_passed;
          }
          return candidate;
        };
  }
  return hooks;
}

// ---------------------------------------------------------------------------
// Mode management
// ---------------------------------------------------------------------------

void Agent::set_mode(const std::string &mode) {
  const AgentMode parsed = agent_mode_from_string(mode);

  std::lock_guard lock(history_mutex_);
  if (current_mode_ != parsed) {
    current_mode_ = parsed;
    // The prompt states the mode whatever its framing, so it is rebuilt even
    // when the framing stays the same (retarget then leaves it alone).
    mark_stable_prompt_prefix_dirty();
    retarget_prompt_unlocked(active_model_);
    refresh_stable_prompt_state_unlocked();
  }
}

void Agent::set_session_id(std::string session_id) {
    std::lock_guard lock(history_mutex_);
    if (session_context_.session_id != session_id) {
        session_context_.session_id = std::move(session_id);
        mark_stable_prompt_prefix_dirty();
        ++history_revision_;
    }
}

std::size_t Agent::grant_workspace_paths(
    const std::vector<std::filesystem::path>& paths) {
    std::lock_guard lock(history_mutex_);
    const auto directories_before =
        session_context_.workspace_view().additional_directories();
    const auto added = session_context_.extend_workspace(paths);
    // Attached files widen path scope but never reach the system prompt, so
    // attaching one must not rebuild the stable prefix (a rebuild also
    // re-projects memory, whose recall order moves between turns).
    if (added > 0
        && session_context_.workspace_view().additional_directories()
            != directories_before) {
        refresh_stable_prompt_state_unlocked();
    }
    return added;
}

bool Agent::remove_workspace_directory(const std::filesystem::path& directory) {
    std::lock_guard lock(history_mutex_);
    if (!session_context_.remove_workspace_directory(directory)) {
        return false;
    }
    refresh_stable_prompt_state_unlocked();
    return true;
}

bool Agent::change_workspace_root(const std::filesystem::path& new_primary) {
    std::lock_guard lock(history_mutex_);
    const bool changed = session_context_.set_workspace_primary(new_primary);
    if (changed) {
        refresh_stable_prompt_state_unlocked();
    }
    return changed;
}

SessionSettings Agent::session_settings_unlocked() const {
    return SessionSettings{
        .workspace = core::context::workspace_scope(session_context_.workspace_view()),
        .mode = current_mode_,
    };
}

void Agent::append_session_update_unlocked() {
    if (!announced_settings_.has_value()) {
        return;
    }
    auto now = session_settings_unlocked();
    if (now == *announced_settings_) {
        return;
    }
    auto content = render_session_update(*announced_settings_, now);
    announced_settings_ = std::move(now);
    if (content.empty()) {
        return;
    }
    history_.push_back(core::llm::Message{
        .role = "user",
        .content = std::move(content),
        .synthetic = true,
    });
    journal_message_unlocked(history_.back());
}

void Agent::forget_announced_context_unlocked() noexcept {
    project_facts_snapshot_.reset();
    announced_settings_.reset();
    prompt_task_state_.reset();
    announced_task_state_.clear();
}

Agent::StepScope Agent::step_scope_unlocked() {
    append_session_update_unlocked();
    return StepScope{.session = session_context_, .mode = current_mode_};
}

void Agent::follow_step_workspace(TurnState& turn_state,
                                  const core::context::SessionContext& session) {
    const auto version = session.workspace_view().version();
    if (version == turn_state.tracked_workspace_version) {
        return;
    }
    turn_state.tracked_workspace_version = version;
    if (turn_state.change_tracker) {
        turn_state.change_tracker->widen_scope(session.workspace_view().ordered_roots(),
                                               change_observation_filter(session));
    }
}

core::workspace::SessionWorkspace Agent::workspace_snapshot() const {
    return session_context_snapshot().workspace_view();
}

void Agent::set_session_goal(std::optional<core::session::SessionGoal> goal) {
    std::lock_guard lock(history_mutex_);
    session_goal_ = std::move(goal);
    ensure_system_prompt();
    refresh_context_window_snapshot_unlocked();
}

void Agent::set_goal_graph_context_fn(std::function<std::string()> fn) {
    std::lock_guard lock(history_mutex_);
    goal_graph_context_fn_ = std::move(fn);
    ensure_system_prompt();
    refresh_context_window_snapshot_unlocked();
}

void Agent::restore_todos(std::vector<core::session::SessionTodoItem> todos) {
    todo_manager_.restore(std::move(todos));
}

std::vector<core::session::SessionTodoItem> Agent::get_todos() const {
    return todo_manager_.current();
}

std::expected<core::session::SessionTodoItem, std::string>
Agent::add_todo(std::string_view text) {
    return todo_manager_.add(text);
}

std::expected<core::session::SessionTodoItem, std::string>
Agent::set_todo_status(std::string_view selector, core::session::TodoStatus status) {
    return todo_manager_.set_status(selector, status);
}

std::expected<core::session::SessionTodoItem, std::string>
Agent::remove_todo(std::string_view selector) {
    return todo_manager_.remove(selector);
}

std::size_t Agent::clear_completed_todos() {
    return todo_manager_.clear_completed();
}

void Agent::clear_todos() {
    todo_manager_.clear();
}

void Agent::set_memory_thread_policy(core::memory::MemoryThreadPolicy policy) {
    std::lock_guard lock(history_mutex_);
    session_context_.memory_policy = policy;
    refresh_stable_prompt_state_unlocked();
}

core::memory::MemoryThreadPolicy Agent::memory_thread_policy() const {
    std::lock_guard lock(history_mutex_);
    return session_context_.memory_policy;
}

core::session::SessionMemory Agent::session_memory() const {
    const auto& store = memory_system_->semantic();
    return {
        .policy = memory_thread_policy(),
        .store = store.is_off() ? std::string(core::session::kSessionMemoryOff)
                                : store.path().string(),
    };
}

void Agent::restore_session_memory(const std::optional<core::session::SessionMemory>& saved) {
    if (saved) set_memory_thread_policy(saved->policy);
}

std::shared_ptr<core::memory::MemorySystem> Agent::memory_system() const {
    return memory_system_;
}

void Agent::run_memory_review_async(std::function<void(std::string)> status_callback) {
    auto input = [&]() {
        std::lock_guard lock(history_mutex_);
        auto history = history_;
        std::erase_if(history, [](const core::llm::Message& msg) {
            return msg.role == "system";
        });
        return core::memory::MemoryReviewInput{
            .history = std::move(history),
            .session_context = session_context_,
            .thread_policy = session_context_.memory_policy,
            .rate_limit = {},
        };
    }();
    if (provider_) {
        input.rate_limit = provider_->get_last_rate_limit_info();
    }
    // What the review stores comes from this conversation, so the cached
    // prompt prefix is left alone: rebuilding it would re-write the whole
    // conversation to the provider's cache at the next turn. The next
    // conversation picks the new memories up.
    memory_system_->background().review_async(
        std::move(input),
        [status_callback = std::move(status_callback)](
            core::memory::MemoryReviewResult result) {
            if (status_callback && !result.message.empty()) {
                status_callback(std::move(result.message));
            }
        });
}

void Agent::run_memory_maintenance_async(bool force,
                                         std::function<void(std::string)> status_callback) {
    if (!memory_system_) return;
    std::optional<MaintenanceRequest> request;
    {
        std::lock_guard lock(history_mutex_);
        // Workers and side conversations are not where a project is looked
        // after; the conversation the user is in is.
        if (!force && (session_context_.delegation_depth > 0 || journal_actor_ != "agent")) return;
        request.emplace(MaintenanceRequest{
            .tool_manager = skill_manager_,
            .session_context = session_context_,
            .memory_system = memory_system_,
            .conversation_provider = provider_,
            .conversation_provider_name = active_provider_name_,
            .conversation_model = active_model_,
            .force = force,
        });
    }
    if (!force) {
        // Cheap checks first, so an idle turn end does not start a thread:
        // one look per process every few minutes is enough to notice that
        // the interval has passed.
        std::string error;
        const auto settings = memory_system_->semantic().settings(&error);
        if (!error.empty() || !settings.enabled || !settings.maintenance) return;
        static std::atomic<std::int64_t> last_look{0};
        const auto now = std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        auto previous = last_look.load();
        if (previous != 0 && now - previous < 600) return;
        if (!last_look.compare_exchange_strong(previous, now)) return;
    }
    // The lease is taken here, before the thread exists, so a host shutting
    // down either refuses it or waits for the thread and its report.
    auto lease = MaintenanceLease::acquire();
    if (!lease) return;
    std::thread(core::utils::DetachedWorkTracker::track(
        [request = std::move(*request), lease = std::move(*lease), force,
         status_callback = std::move(status_callback)]() mutable {
        const auto outcome = run_memory_maintenance(std::move(request));
        // A background run reports only what it did; an explicit one also why
        // it did nothing.
        if (status_callback && (outcome.ran || force)) status_callback(outcome.summary());
    })).detach();
}

void Agent::run_memory_background_review(
    core::llm::protocols::RateLimitInfo rate_limit,
    std::function<void(const std::string&)> status_log_callback) {
    auto input = [&]() {
        std::lock_guard lock(history_mutex_);
        auto history = history_;
        std::erase_if(history, [](const core::llm::Message& msg) {
            return msg.role == "system";
        });
        return core::memory::MemoryReviewInput{
            .history = std::move(history),
            .session_context = session_context_,
            .thread_policy = session_context_.memory_policy,
            .rate_limit = {},
        };
    }();
    input.rate_limit = std::move(rate_limit);
    // Leaves the cached prompt prefix alone, like run_memory_review_async.
    memory_system_->background().review_async(
        std::move(input),
        [status_log_callback = std::move(status_log_callback)](
            core::memory::MemoryReviewResult result) {
            if (status_log_callback && !result.message.empty()) {
                status_log_callback("\n[" + result.message + "]\n");
            }
        });
}

void Agent::refresh_system_prompt() {
    std::lock_guard lock(history_mutex_);
    refresh_stable_prompt_state_unlocked();
}

Agent::PromptSeed Agent::prompt_seed() {
    std::lock_guard lock(history_mutex_);
    // The plan last built is the one the conversation's requests carry; a
    // rebuild here would re-rank the memory block and describe a prompt the
    // provider never saw. Only a conversation without one builds it.
    if (stable_prompt_prefix_.empty()) refresh_stable_prompt_prefix_unlocked();
    return PromptSeed{
        .framing = prompt_framing_,
        .plan = stable_prompt_plan_,
        .prefix = stable_prompt_prefix_,
        .memory_entry_ids = stable_memory_entry_ids_,
        .workflows = workflow_hints_,
        .settings = prompt_settings_,
        .announced_settings = announced_settings_,
        .task_state = prompt_task_state_,
        .announced_task_state = announced_task_state_,
    };
}

void Agent::adopt_prompt_seed(PromptSeed seed) {
    std::lock_guard lock(history_mutex_);
    prompt_framing_ = std::move(seed.framing);
    stable_prompt_plan_ = std::move(seed.plan);
    stable_prompt_prefix_ = std::move(seed.prefix);
    stable_memory_entry_ids_ = std::move(seed.memory_entry_ids);
    workflow_hints_ = std::move(seed.workflows);
    prompt_settings_ = std::move(seed.settings);
    announced_settings_ = std::move(seed.announced_settings);
    prompt_task_state_ = std::move(seed.task_state);
    announced_task_state_ = std::move(seed.announced_task_state);
    stable_prompt_prefix_dirty_ = false;
    awaiting_insights_ = false;
    ensure_system_prompt();
    refresh_context_window_snapshot_unlocked();
}

void Agent::refresh_stable_prompt_state_unlocked() {
    mark_stable_prompt_prefix_dirty();
    ensure_system_prompt();
    refresh_context_window_snapshot_unlocked();
}

bool Agent::steer(core::llm::Message message, SteeringSender sender) {
    std::lock_guard lock(steering_mutex_);
    if (!steering_open_ || (sender == SteeringSender::User && !user_steering_)) return false;
    message.role = "user";
    steering_.push_back(std::move(message));
    return true;
}

void Agent::open_steering(bool user_messages) {
    std::lock_guard lock(steering_mutex_);
    steering_open_ = true;
    user_steering_ = user_messages;
}

void Agent::close_steering() {
    std::lock_guard lock(steering_mutex_);
    steering_open_ = false;
    user_steering_ = false;
}

std::vector<core::llm::Message> Agent::take_steering() {
    std::lock_guard lock(steering_mutex_);
    return std::exchange(steering_, {});
}

bool Agent::steering_pending() {
    std::lock_guard lock(steering_mutex_);
    return !steering_.empty();
}

bool Agent::steering_pending_or_close() {
    std::lock_guard lock(steering_mutex_);
    if (!steering_.empty()) return true;
    steering_open_ = false;
    user_steering_ = false;
    return false;
}

void Agent::retarget_prompt_unlocked(std::string_view model) {
    const auto card = provider_ ? provider_->catalog_card(model) : std::nullopt;
    auto framing = core::context::prompt_framing_for(
        model, to_string(current_mode_), card ? &*card : nullptr);
    if (prompt_framing_ && prompt_framing_->same_as(*framing)) return;
    prompt_framing_ = std::move(framing);
    refresh_stable_prompt_state_unlocked();
}

core::context::SessionContext Agent::session_context_snapshot() const {
    std::lock_guard lock(history_mutex_);
    return session_context_;
}

void Agent::apply_auto_compact_setting(const core::config::AppConfig& app_config) {
    set_auto_compact_policy(core::context::CompactionTriggerPolicy::from_setting(
        app_config.auto_compact_threshold,
        app_config.auto_compact_threshold_explicit,
        app_config.auto_compact_percent));
}

void Agent::reload_subagent_profiles(const core::config::AppConfig& app_config) {
    std::lock_guard lock(history_mutex_);
    orchestrator_.reload_profiles(app_config);
}

int Agent::sanitize_max_steps_per_turn(int value) noexcept {
    return std::clamp(
        value,
        LoopLimits::kMinMaxStepsPerTurn,
        LoopLimits::kMaxMaxStepsPerTurn);
}

std::string Agent::build_session_state_prompt() const {
    return build_session_state_prompt(provider_, active_model_);
}

std::string Agent::build_session_state_prompt(
    const std::shared_ptr<core::llm::LLMProvider>& provider, std::string_view model) const {
    // Rarely changing: the summary is frozen at compaction, and compaction
    // rewrites the history anyway, so it can ride the cached prompt prefix.
    if (context_summary_.empty()) return {};
    if (native_checkpoint_replayed_unlocked(provider, model)) {
        const std::string companion = checkpoint_companion_sections(context_summary_);
        if (companion.empty()) return {};
        return "\n\nPreserved from earlier conversation context:\n" + companion;
    }
    return "\n\nSummary of earlier conversation context:\n" + context_summary_;
}

bool Agent::native_checkpoint_replayed_unlocked(
    const std::shared_ptr<core::llm::LLMProvider>& provider, std::string_view model) const {
    if (!provider) return false;
    for (const auto& message : history_) {
        for (const auto& item : message.continuation_items) {
            if (item.kind == core::llm::kCheckpointContinuationKind) {
                return provider->replays(item, model);
            }
        }
    }
    return false;
}

std::string Agent::build_task_state_prompt() const {
    std::string block = core::session::GoalManager::prompt_context(session_goal_);
    // The graph engine renders its own (empty when no goal is active) block,
    // so a plain session goal and a running DAG compose without duplication.
    if (goal_graph_context_fn_) {
        block += goal_graph_context_fn_();
    }
    block += todo_manager_.prompt_context();
    return block;
}

const std::string& Agent::prompt_task_state_unlocked() {
    if (!prompt_task_state_.has_value()) {
        prompt_task_state_ = build_task_state_prompt();
        announced_task_state_ = *prompt_task_state_;
    }
    return *prompt_task_state_;
}

void Agent::append_task_state_update_unlocked() {
    if (!prompt_task_state_.has_value()) {
        return;
    }
    auto now = build_task_state_prompt();
    if (now == announced_task_state_) {
        return;
    }
    const auto state = core::utils::str::trim_ascii_view(now);
    std::string content(kTaskStateUpdateHeader);
    content +=
        "The session's goal or task plan changed. This is information, not a new "
        "instruction. It supersedes the task state in the system prompt and in "
        "earlier updates.\n";
    content += state.empty() ? std::string_view("No goal or task plan is active.") : state;
    announced_task_state_ = std::move(now);
    history_.push_back(core::llm::Message{
        .role = "user",
        .content = std::move(content),
        .synthetic = true,
    });
    journal_message_unlocked(history_.back());
}

void Agent::append_project_facts_update_unlocked(
    std::optional<core::context::ProjectFactsSnapshot> current) {
    if (!current.has_value()) {
        return;
    }

    std::string content;
    if (!project_facts_snapshot_.has_value()) {
        content = core::context::render_project_facts(*current);
        if (!content.empty()) {
            content.insert(
                0,
                "Repository snapshot captured at the start of this turn. Later "
                "[Project Context Update] messages supersede only the sections they include.");
        }
    } else {
        content = core::context::render_project_facts_update(
            *project_facts_snapshot_, *current);
    }
    project_facts_snapshot_ = std::move(current);

    if (!content.empty()) {
        for (auto it = history_.rbegin(); it != history_.rend(); ++it) {
            if (!is_repository_context_message(*it)) continue;
            it->input_text.clear();
            break;
        }
        history_.push_back(core::llm::Message{
            .role = "user",
            .content = std::move(content),
            .name = std::string(kRepositoryContextMessageName),
            .input_text = encode_repository_context_state(
                project_facts_snapshot_->status,
                project_facts_snapshot_->tree),
            .synthetic = true,
        });
        journal_message_unlocked(history_.back());
    }
}

void Agent::refresh_stable_prompt_prefix_unlocked() {
    if (!stable_prompt_prefix_dirty_ && !stable_prompt_prefix_.empty()) {
        return;
    }
    // The memory layer owns what its block is ranked against; the Agent only
    // hands over the conversation it owns.
    auto memory_projection = memory_system_->semantic_prompt_projection(
        session_context_,
        core::memory::PromptProjection{
            .relevance_query = core::memory::conversation_relevance_query(history_),
            .tools = {
                .memory = tool_selection_.offers(core::tools::names::kMemory),
                .conversation = tool_selection_.offers(core::tools::names::kConversation),
            },
        });
    awaiting_insights_ = memory_projection.awaiting_insights;
    workflow_hints_ = std::move(memory_projection.workflows);
    stable_prompt_plan_ =
        core::context::ContextBuilder(session_context_)
            .with_mode(to_string(current_mode_))
            .with_framing(prompt_framing_)
            .with_tool_selection(tool_selection_)
            .with_memory_prompt(std::move(memory_projection.block))
            .include_project_context(session_context_.include_project_context)
            .include_project_facts(false)
            .build_plan();
    const bool memory_layer_included = std::ranges::any_of(
        stable_prompt_plan_.layers(), [](const auto& layer) {
            return layer.kind == core::context::ContextLayerKind::Memory
                && !layer.content.empty();
        });
    stable_memory_entry_ids_ = memory_layer_included
        ? std::move(memory_projection.recalled_entry_ids)
        : std::vector<std::string>{};
    stable_prompt_prefix_ = stable_prompt_plan_.render();
    prompt_settings_ = session_settings_unlocked();
    stable_prompt_prefix_dirty_ = false;
}

void Agent::ensure_system_prompt() {
    refresh_stable_prompt_prefix_unlocked();
    std::string prompt = stable_prompt_prefix_;
    prompt += build_session_state_prompt();
    prompt += build_task_state_prompt();

    if (history_.empty() || history_[0].role != "system") {
        history_.insert(history_.begin(), {"system", prompt, "", "", {}});
    } else {
        history_[0].content = prompt;
    }
}

void Agent::refresh_context_window_snapshot_unlocked() noexcept {
    // The whole prompt counts: the system prompt and tools take the same
    // window the conversation does.
    context_window_snapshot_ = core::context::ContextWindowTracker::snapshot(
        history_,
        provider_,
        active_model_,
        context_calibration_unlocked());
    context_window_snapshot_.auto_compact_tokens = auto_compact_tokens_unlocked();
}

void Agent::history_changed_unlocked() noexcept {
    ++history_revision_;
    refresh_context_window_snapshot_unlocked();
}

void Agent::append_steering_unlocked(std::vector<core::llm::Message> messages) {
    if (messages.empty()) return;
    for (auto& message : messages) {
        journal_message_unlocked(message);
        history_.push_back(std::move(message));
    }
    history_changed_unlocked();
}

int32_t Agent::auto_compact_tokens_unlocked() const noexcept {
    return std::max(core::context::ContextWindowTracker::compaction_threshold(
                        auto_compact_policy_, provider_, active_model_,
                        context_window_snapshot_.max_context_tokens),
                    0);
}

void Agent::record_prompt_measurement_unlocked(
    std::string target, const core::context::ContextMeasurement& measurement) {
    context_calibration_.record_on_history(std::move(target), measurement, history_);
}

const core::context::ContextCalibration* Agent::context_calibration_unlocked() noexcept {
    if (!calibration_restore_pending_ || !provider_) return &context_calibration_;
    calibration_restore_pending_ = false;
    try {
        context_calibration_.restore_from_history(
            provider_->context_key(active_model_), history_,
            [this](std::span<const core::llm::Message> measured) {
                return core::context::ContextWindowTracker::estimate_for(
                    std::vector(measured.begin(), measured.end()), provider_, active_model_);
            });
    } catch (...) {
        // Restoring is best effort: the estimate stands until the next reply.
    }
    return &context_calibration_;
}

// ---------------------------------------------------------------------------
// History manipulation
// ---------------------------------------------------------------------------

void Agent::resolve_turn_advisor(
    TurnState& turn_state,
    const TurnCallbacks& turn_callbacks,
    std::span<const core::llm::Message> conversation) {
    if (!turn_state.provider) return;
    const auto plan = advisor_.plan_turn(
        {.provider = *turn_state.provider,
         .provider_name = turn_state.provider_name,
         .model = turn_state.model},
        turn_callbacks.advisor_override, conversation);
    turn_state.advisor = plan.binding;
    turn_state.advisor_refusal = plan.refusal;
}

std::optional<core::llm::AdvisorBinding> Agent::advisor_in_use() const {
    return advisor_.in_use();
}

void Agent::clear_history() {
    std::shared_ptr<core::llm::LLMProvider> provider;
    {
        std::lock_guard lock(history_mutex_);
        ++conversation_generation_;
        journal_unlocked("clear", "{}");
        history_.clear();
        tool_scripts_.clear();
        clear_script_media();
        recent_files_.clear();
        context_summary_.clear();
        forget_announced_context_unlocked();
        consecutive_failure_rounds_ = 0;
        orchestrator_.clear_sessions();
        reset_efficiency_tracking_unlocked();
        prompt_cache_.reset();
        provider = provider_;
        // A cleared history is a new conversation: the advisor it pinned is
        // released with it.
        advisor_.reset();
        ensure_system_prompt();
        history_changed_unlocked();
    }
    if (provider) {
        provider->reset_conversation_state();
    }
}

void Agent::compact_history(std::string summary) {
    std::shared_ptr<core::llm::LLMProvider> provider;
    {
        std::lock_guard lock(history_mutex_);
        auto plan = HistoryCompactionPlanner::plan(
            history_,
            context_summary_,
            compaction_policy(provider_, active_model_));
        const auto active_skill_context = collect_active_skill_context(history_);
        apply_compaction_unlocked(
            std::move(summary),
            std::move(plan),
            active_skill_context);
        provider = provider_;
    }
    if (provider) {
        provider->reset_conversation_state();
    }
}

void Agent::apply_compaction_unlocked(
    std::string summary,
    HistoryCompactionPlan plan,
    std::string active_skill_context,
    std::optional<core::llm::ContinuationItem> checkpoint) {
    if (execution_journal_) {
        core::utils::JsonWriter event;
        {
            auto object = event.object();
            event.kv_str("summary", summary).comma();
            event.kv_num("messages_before", history_.size()).comma();
            event.kv_num("messages_retained", plan.retained_history.size());
        }
        journal_unlocked("compaction", event.view());
    }
    context_summary_ = core::utils::str::trim_ascii_copy(summary);
    append_compaction_section(
        context_summary_,
        kExecutionRecordSection,
        plan.execution_checkpoint);
    append_compaction_section(
        context_summary_,
        kSkillContextSection,
        active_skill_context);
    // The journal still holds every replaced turn word for word (it is what
    // the `conversation` tool reads), so the summary need not be the last word.
    if (execution_journal_ && journal_actor_ == "agent"
        && core::session::is_session_id(session_context_.session_id)) {
        append_compaction_section(
            context_summary_,
            kEarlierTurnsSection,
            std::format("The turns this compaction replaced remain readable word for word: call "
                        "`conversation` with session_id {} (action search with a query, or "
                        "action read).",
                        session_context_.session_id));
    }
    // Read now, so a summary written while idle shows the files as they are
    // when it is applied.
    const auto policy = compaction_policy(provider_, active_model_);
    append_compaction_section(
        context_summary_,
        kCurrentFilesSection,
        current_files_section(recent_files_.by_modification(session_context_),
                              policy.restored_files, policy.restored_file_tokens,
                              session_context_.workspace_view().primary()));

    history_.clear();
    forget_announced_context_unlocked();
    // Efficiency samples describe the old prompt shape and must start a fresh
    // baseline. Execution-owned state (loop breaker, todos, goals, resumable
    // subagents, and tool-result storage) deliberately survives compaction.
    reset_efficiency_tracking_unlocked();
    // The summary starts a new prefix: nothing cached for the old one can be
    // read again, so there is nothing left to keep warm or warn about.
    prompt_cache_.reset();
    // The compacted conversation starts a new one for the advisor: the
    // request's tool list can change again, and a refused advisor may be
    // asked for once more.
    advisor_.reset();
    ensure_system_prompt();
    history_.insert(
        history_.end(),
        std::make_move_iterator(plan.retained_history.begin()),
        std::make_move_iterator(plan.retained_history.end()));
    // The provider's own checkpoint rides on the last retained user message:
    // the model and endpoint that produced it read it there in place of the
    // condensed history; any other provider drops it and reads the summary.
    if (checkpoint.has_value()) {
        const auto last_user = std::ranges::find_if(history_.rbegin(), history_.rend(),
            [](const core::llm::Message& message) { return message.role == "user"; });
        if (last_user != history_.rend()) {
            last_user->continuation_items.push_back(std::move(*checkpoint));
            // The system prompt now carries only what the checkpoint lacks.
            ensure_system_prompt();
        } else {
            core::logging::warn("[compaction] No retained user message to carry the native checkpoint; "
                                "keeping the summary only");
        }
    }
    history_changed_unlocked();
}

void Agent::microcompact_history_unlocked(
    const std::function<void(const std::string&)>& status_log) {
    std::optional<std::chrono::system_clock::time_point> last_exchange;
    if (const auto visit = prompt_cache_.visit(active_provider_name_, active_model_)) {
        last_exchange = visit->last_used;
    }
    const auto report = history_microcompaction::microcompact(
        history_, last_exchange, std::chrono::system_clock::now());
    if (!report.changed()) return;
    // A full re-read of a file whose earlier read was just cleared must
    // return the content, not a stub claiming it is still in context.
    if (report.reads_cleared > 0) {
        tool_output_history::forget_cached_reads(session_context_.session_id);
    }
    if (execution_journal_) {
        core::utils::JsonWriter event;
        {
            auto object = event.object();
            event.kv_str("trigger", report.trigger).comma();
            event.kv_num("tools_cleared", report.tools_cleared).comma();
            event.kv_num("reads_cleared", report.reads_cleared).comma();
            event.kv_num("media_cleared", report.media_cleared).comma();
            event.kv_num("tool_chars_before", report.tool_chars_before).comma();
            event.kv_num("tool_chars_after", report.tool_chars_after).comma();
            event.kv_num("tokens_saved", report.tokens_saved);
        }
        journal_unlocked("microcompaction", event.view());
    }
    // The rewritten prefix invalidates what the cache held for the old one,
    // and the efficiency samples describe the old prompt shape.
    prompt_cache_.reset();
    reset_efficiency_tracking_unlocked();
    history_changed_unlocked();
    if (status_log) {
        status_log(std::format(
            "Microcompaction ({}): cleared {} old tool result(s){} (~{} tokens).",
            report.trigger, report.tools_cleared,
            report.media_cleared > 0
                ? std::format(" and {} media part(s)", report.media_cleared)
                : std::string{},
            report.tokens_saved));
    }
}

std::shared_ptr<const core::llm::ChatRequest> Agent::native_compaction_request_unlocked() const {
    if (!provider_ || !provider_->capabilities().supports_native_compaction) return {};
    const auto replay = current_replay_unlocked();
    if (!replay.has_value() || replay->history_size > history_.size()) return {};
    auto request = std::make_shared<core::llm::ChatRequest>(*replay->request);
    request->messages.insert(request->messages.end(),
        history_.begin() + static_cast<std::ptrdiff_t>(replay->history_size), history_.end());
    return request;
}

void Agent::compact_history_async(
    std::function<void(const std::string&)> text_callback,
    std::function<void()> done_callback,
    HistoryCompactionReason reason) {
    start_manual_compaction(
        std::move(text_callback), std::move(done_callback), {}, reason);
}

void Agent::compact_history_then(
    std::function<void(const std::string&)> status_callback,
    std::function<void(bool compacted)> finished_callback) {
    start_manual_compaction(
        std::move(status_callback), {}, std::move(finished_callback),
        HistoryCompactionReason::Manual);
}

Agent::SendCompaction Agent::compact_before_send(
    std::function<void(const std::string&)> status_callback) {
    // No turn runs here, so a stop still set belongs to the last one.
    clear_stop_request();
    // Shared: the compaction thread may still hold its callback once the
    // answer has woken this one.
    auto finished = std::make_shared<std::promise<bool>>();
    auto applied = finished->get_future();
    compact_history_then(std::move(status_callback),
                         [finished](bool compacted) { finished->set_value(compacted); });
    const bool compacted = applied.get();
    // The summary runs on its own request, which a stop does not cancel: it
    // is paid for by now and kept. The prompt is what the stop withholds.
    if (is_stop_requested()) return SendCompaction::Stopped;
    return compacted ? SendCompaction::Compacted : SendCompaction::NotCompacted;
}

void Agent::record_cold_cache_decision(const PromptCacheAssessment& assessment,
                                       std::string_view question,
                                       std::string_view choice,
                                       std::chrono::milliseconds decided_after) {
    std::lock_guard lock(history_mutex_);
    if (!execution_journal_) return;
    core::utils::JsonWriter event;
    {
        auto object = event.object();
        event.kv_str("question", question).comma();
        event.kv_str("choice", choice).comma();
        event.kv_num("context_tokens", assessment.context_tokens).comma();
        event.kv_num("idle_seconds", assessment.idle.count()).comma();
        event.kv_num("decided_after_ms", decided_after.count());
    }
    journal_unlocked("cold_cache_decision", event.view());
}

void Agent::journal_compaction_attempt(const HistoryCompactionReport& report) const noexcept {
    try {
        std::lock_guard lock(history_mutex_);
        if (!execution_journal_) return;
        core::utils::JsonWriter event;
        {
            auto object = event.object();
            event.kv_str("reason", compaction_reason_name(report.reason)).comma();
            event.kv_str("outcome", compaction_outcome_name(report.outcome)).comma();
            event.kv_str("error", report.error).comma();
            event.kv_bool("continued_cached_request", report.continued_cached_request).comma();
            write_token_usage(event, report.usage);
        }
        journal_unlocked("compaction_attempt", event.view());
    } catch (...) {
        // The record is best-effort.
    }
}

void Agent::start_manual_compaction(
    std::function<void(const std::string&)> text_callback,
    std::function<void()> done_callback,
    std::function<void(bool compacted)> finished_callback,
    HistoryCompactionReason reason) {

    HistoryCompactionPlan plan;
    std::shared_ptr<core::llm::LLMProvider> provider;
    std::string active_skill_context;
    std::string model;
    std::shared_ptr<const core::llm::ChatRequest> native_request;
    std::optional<CachedCompaction> cached;
    std::uint64_t base_revision = 0;
    bool already_compacting = false;
    {
        std::lock_guard lock(history_mutex_);
        already_compacting = compaction_in_progress_;
        if (!already_compacting) {
            plan = HistoryCompactionPlanner::plan(
                history_,
                context_summary_,
                compaction_policy(provider_, active_model_));
            provider = provider_;
            model = active_model_;
            native_request = native_compaction_request_unlocked();
            cached = cached_compaction_unlocked();
            active_skill_context = collect_active_skill_context(history_);
            base_revision = history_revision_;
            compaction_in_progress_ = true;
        }
    }

    if (already_compacting) {
        if (text_callback) {
            text_callback("\n\xe2\x84\xb9  A history compaction is already in progress.\n");
        }
        if (finished_callback) {
            finished_callback(false);
        }
        return;
    }

    launch_compaction_transaction(
        std::move(plan),
        base_revision,
        std::move(active_skill_context),
        std::move(provider),
        std::move(model),
        reason,
        std::move(text_callback),
        std::move(done_callback),
        std::move(finished_callback),
        std::move(native_request),
        std::move(cached));
}

void Agent::launch_compaction_transaction(
    HistoryCompactionPlan plan,
    std::uint64_t base_revision,
    std::string active_skill_context,
    std::shared_ptr<core::llm::LLMProvider> provider,
    std::string model,
    HistoryCompactionReason reason,
    std::function<void(const std::string&)> status_log_callback,
    std::function<void()> done_callback,
    std::function<void(bool compacted)> finished_callback,
    std::shared_ptr<const core::llm::ChatRequest> native_request,
    std::optional<CachedCompaction> cached) {
    auto self = shared_from_this();
    // Continuing the cached request reads the conversation at the cache
    // price; a standalone summary request re-reads all of it at full price.
    // Nobody is there to repeat an automatic one that got no summary.
    auto standalone_history = cached && reason == HistoryCompactionReason::Auto
        ? plan.summary_history : std::vector<core::llm::Message>{};
    auto summary_history = cached ? std::move(cached->answer) : plan.summary_history;
    auto cached_request = cached ? std::move(cached->request) : nullptr;
    const bool cache_prefix = cached && cached->warm;
    auto applied_flag = std::make_shared<std::atomic<bool>>(false);
    history_compactor_.compact_async(
        HistoryCompactionRequest{
            .history = std::move(summary_history),
            .provider = std::move(provider),
            .model = std::move(model),
            .reason = reason,
            .cached_request = std::move(cached_request),
            .standalone_history = std::move(standalone_history),
            .cache_prefix = cache_prefix,
            .native_request = std::move(native_request),
        },
        HistoryCompactionCallbacks{
            .on_status = std::move(status_log_callback),
            .on_summary =
                [self,
                 base_revision,
                 applied_flag,
                 plan = std::move(plan),
                 active_skill_context = std::move(active_skill_context),
                 done_callback = std::move(done_callback)](
                    std::string summary,
                    std::optional<core::llm::ContinuationItem> checkpoint) mutable {
                bool applied = false;
                std::shared_ptr<core::llm::LLMProvider> provider_to_reset;
                {
                    std::lock_guard lock(self->history_mutex_);
                    if (self->history_revision_ == base_revision) {
                        self->apply_compaction_unlocked(
                            std::move(summary),
                            std::move(plan),
                            std::move(active_skill_context),
                            std::move(checkpoint));
                        provider_to_reset = self->provider_;
                        applied = true;
                    }
                }
                if (provider_to_reset) {
                    // Every provider must discard transport continuation handles
                    // after a history rewrite. Reset outside history_mutex_ so
                    // transport locks are never acquired under Agent::history_mutex_.
                    provider_to_reset->reset_conversation_state();
                }
                applied_flag->store(applied, std::memory_order_release);
                if (applied && done_callback) {
                    done_callback();
                }
                return applied
                    ? HistoryCompactionApplyStatus::Applied
                    : HistoryCompactionApplyStatus::Stale;
            },
            .on_report = [self](const HistoryCompactionReport& report) {
                self->journal_compaction_attempt(report);
            },
            .on_finished = [self,
                            applied_flag,
                            finished_callback = std::move(finished_callback)]() {
                std::vector<std::function<void()>> waiting_turns;
                {
                    std::lock_guard lock(self->history_mutex_);
                    self->compaction_in_progress_ = false;
                    waiting_turns.swap(self->after_compaction_);
                }
                if (finished_callback) {
                    finished_callback(applied_flag->load(std::memory_order_acquire));
                }
                for (auto& turn : waiting_turns) turn();
            },
        });
}

// ---------------------------------------------------------------------------
// Prompt cache
// ---------------------------------------------------------------------------

void Agent::record_prompt_cache_exchange(PromptCacheTracker::Exchange exchange) {
    std::lock_guard lock(history_mutex_);
    prompt_cache_.record(std::move(exchange));
}

PromptCacheState Agent::prompt_cache_state_unlocked() const {
    return prompt_cache_.state(
        provider_,
        active_model_,
        static_cast<std::int64_t>(context_window_snapshot_.estimated_context_tokens));
}

PromptCacheState Agent::prompt_cache_state() const {
    std::lock_guard lock(history_mutex_);
    auto state = prompt_cache_state_unlocked();
    state.conversation_turns = static_cast<int>(std::ranges::count_if(
        history_, [](const core::llm::Message& message) {
            return message.role == "user" && !message.synthetic;
        }));
    return state;
}

SwitchCacheEstimate Agent::switch_cache_estimate(std::string_view provider_name,
                                                 std::string_view model) const {
    const auto now = std::chrono::system_clock::now();
    const auto current = PromptCacheGuard::assess(prompt_cache_state(), now);
    std::lock_guard lock(history_mutex_);
    return estimate_switch(current,
                           prompt_cache_.visit(provider_name, model),
                           static_cast<std::int64_t>(context_window_snapshot_.estimated_context_tokens),
                           now);
}

void Agent::restore_prompt_cache_activity(
    std::chrono::system_clock::time_point last_exchange_at,
    std::string_view provider_name,
    std::string_view model) {
    std::lock_guard lock(history_mutex_);
    // Any other provider or model starts from an empty cache.
    if (provider_name != active_provider_name_ || model != active_model_) {
        return;
    }
    prompt_cache_.restore(last_exchange_at, provider_, active_provider_name_, active_model_);
}

namespace {

/// One timer thread for every agent's turn cache keeper. Never destroyed: an
/// agent may be released on it, so it must outlive them all, and process
/// exit has no renewal worth waiting for.
[[nodiscard]] core::utils::DeadlineScheduler& turn_cache_scheduler() {
    static auto* const scheduler = new core::utils::DeadlineScheduler();
    return *scheduler;
}

} // namespace

TurnCacheKeeper& Agent::turn_cache_keeper() {
    std::call_once(turn_cache_keeper_once_, [this] {
        static std::atomic<std::uint64_t> next_keeper{1};
        auto key = std::format("turn-cache-keeper:{}", next_keeper.fetch_add(1));
        // Weak: a timer may fire after the agent is gone.
        const std::weak_ptr<Agent> weak = weak_from_this();
        turn_cache_keeper_ = std::make_shared<TurnCacheKeeper>(TurnCacheKeeper::Dependencies{
            .state = [weak] {
                const auto agent = weak.lock();
                // Between turns the front end's idle watch decides; a wait
                // opened by a late answer after its turn ended stays inert.
                return agent && agent->turn_in_progress() ? agent->prompt_cache_state()
                                                          : PromptCacheState{};
            },
            .settings = [] {
                return prompt_cache_guard_settings(
                    core::config::ConfigManager::get_instance().get_config());
            },
            .renew = [weak](std::function<bool()> still_wanted,
                            std::function<void(TurnCacheKeeper::Renewal)> done) {
                const auto agent = weak.lock();
                if (!agent) {
                    done({.error = "the conversation is gone"});
                    return;
                }
                agent->refresh_prompt_cache_async(
                    [done = std::move(done)](PromptCacheRefresh refresh) {
                        done({.refreshed = refresh.refreshed,
                              .usage = refresh.usage,
                              .error = std::move(refresh.error)});
                    },
                    std::move(still_wanted));
            },
            .schedule = [key](TurnCacheKeeper::Clock::time_point when, std::function<void()> task) {
                turn_cache_scheduler().schedule(key, when, std::move(task));
            },
            .cancel = [key] { turn_cache_scheduler().cancel(key); },
            .now = [] { return std::chrono::system_clock::now(); },
        });
    });
    return *turn_cache_keeper_;
}

void Agent::refresh_prompt_cache_async(std::function<void(PromptCacheRefresh)> done,
                                       std::function<bool()> still_wanted) {
    std::optional<PromptCacheTracker::Replay> replay;
    std::string session_id;
    {
        std::lock_guard lock(history_mutex_);
        replay = prompt_cache_.replay();
        session_id = session_context_.session_id;
    }
    if (!replay.has_value()
        || !PromptCacheGuard::can_keep_warm(replay->provider->prompt_cache_profile(replay->model))) {
        done({.error = "this conversation has no cached request to renew"});
        return;
    }
    // An isolated instance keeps the replay away from the conversation's
    // provider state: a prompt sent meanwhile is neither blocked nor cancelled.
    auto worker = replay->provider->fork_for_parallel_request();
    if (!worker) {
        done({.error = "the provider cannot run a request beside the conversation"});
        return;
    }

    auto self = shared_from_this();
    auto task = [self, request = std::move(replay->request), worker,
                 model = std::move(replay->model), session_id, done,
                 still_wanted = std::move(still_wanted)]() {
        // Checked on this thread, the last moment before anything is paid.
        if (still_wanted && !still_wanted()) {
            done({.error = "no longer wanted"});
            return;
        }
        const auto started_at = std::chrono::system_clock::now();
        bool answered = false;
        std::string error;
        // A replay stopped at its first output must never consume the
        // conversation's server-side thread, so it is always sent unthreaded.
        try {
            auto unthreaded = *request;
            unthreaded.continuation_scope.clear();
            worker->stream_response(unthreaded, [&](const core::llm::StreamChunk& chunk) {
                if (chunk.is_final) {
                    if (chunk.is_error && !answered) {
                        error = core::utils::str::trim_ascii_copy(chunk.content);
                    }
                    return;
                }
                // The first output proves the prompt was read, which is what
                // renews the cache. Generating the rest would only cost tokens.
                if (!answered
                    && (!chunk.content.empty() || !chunk.reasoning_content.empty()
                        || !chunk.tools.empty())) {
                    answered = true;
                    worker->cancel();
                }
            });
        } catch (const std::exception& e) {
            if (!answered) error = e.what();
        } catch (...) {
            if (!answered) error = "unknown provider error";
        }

        PromptCacheRefresh result{
            .refreshed = error.empty(),
            .usage = worker->get_last_usage(),
            .error = std::move(error),
        };
        if (result.refreshed) {
            if (result.usage.has_data()) {
                self->budget_tracker_->record_event({
                    .kind = core::budget::TokenLedgerEventKind::Actual,
                    .source = core::budget::TokenLedgerSource::ModelCall,
                    .session_id = session_id,
                    .actor = "prompt-cache",
                    .model = model,
                    .usage = result.usage,
                    .should_estimate_cost = worker->should_estimate_cost(),
                    .billable = worker->should_estimate_cost(),
                });
            }
            std::lock_guard lock(self->history_mutex_);
            self->prompt_cache_.renewed(request, started_at);
        }
        done(std::move(result));
    };
    try {
        std::thread(core::utils::DetachedWorkTracker::track(std::move(task))).detach();
    } catch (const std::exception& e) {
        done({.error = e.what()});
    }
}

namespace {

/// The messages the history gained after a cached request of
/// `request_size` messages, when they are only its final answer, so a
/// further user message can continue that request. Empty otherwise: an
/// unanswered request, a pending tool call, or a request that no longer
/// leads up to the history.
[[nodiscard]] std::optional<std::vector<core::llm::Message>> final_answer_after(
    const std::vector<core::llm::Message>& history, std::size_t request_size) {
    if (request_size >= history.size()) return std::nullopt;
    std::vector<core::llm::Message> answer(
        history.begin() + static_cast<std::ptrdiff_t>(request_size), history.end());
    const bool final_text = std::ranges::all_of(answer, [](const core::llm::Message& message) {
        return message.role == "assistant" && message.tool_calls.empty();
    });
    if (!final_text) return std::nullopt;
    return answer;
}

/// What followed the first @p request_size messages when a further user
/// message can continue that request: it was answered, and every tool call
/// since has its result.
[[nodiscard]] std::optional<std::vector<core::llm::Message>> settled_messages_after(
    const std::vector<core::llm::Message>& history, std::size_t request_size) {
    if (request_size >= history.size() || history[request_size].role != "assistant") {
        return std::nullopt;
    }
    std::vector<core::llm::Message> settled(
        history.begin() + static_cast<std::ptrdiff_t>(request_size), history.end());
    std::unordered_set<std::string_view> pending;
    for (const auto& message : settled) {
        for (const auto& call : message.tool_calls) pending.insert(call.id);
        if (message.role == "tool") pending.erase(message.tool_call_id);
    }
    if (!pending.empty()) return std::nullopt;
    return settled;
}

/// The latest recorded control item with the same provider, kind, model and
/// endpoint. Only the last one is in effect, so it is the one a new item is
/// compared against.
[[nodiscard]] const core::llm::ContinuationItem* latest_control_item(
    const std::vector<core::llm::Message>& history,
    const core::llm::ContinuationItem& item) {
    for (auto message = history.rbegin(); message != history.rend(); ++message) {
        for (auto recorded = message->continuation_items.rbegin();
             recorded != message->continuation_items.rend(); ++recorded) {
            if (recorded->kind != item.kind) continue;
            if (recorded->provider != item.provider) continue;
            if (recorded->origin_model != item.origin_model) continue;
            if (recorded->origin_service != item.origin_service) continue;
            return &*recorded;
        }
    }
    return nullptr;
}

} // namespace

std::optional<PromptCacheTracker::Replay> Agent::current_replay_unlocked() const {
    auto replay = prompt_cache_.replay();
    if (replay.has_value()
        && (replay->provider != provider_ || replay->model != active_model_)) {
        replay.reset();
    }
    return replay;
}

std::optional<Agent::CachedCompaction> Agent::cached_compaction_unlocked() const {
    if (turn_in_progress_.load(std::memory_order_acquire)) return std::nullopt;
    const auto replay = current_replay_unlocked();
    if (!replay.has_value()) return std::nullopt;
    auto answer = final_answer_after(history_, replay->history_size);
    if (!answer.has_value()) return std::nullopt;
    // Expired: the summary still continues this request, which shows the
    // model the conversation exactly as it ran, but nothing can be read
    // from the cache and nothing written to it would be read again.
    const bool warm = PromptCacheGuard::assess(prompt_cache_state_unlocked(),
                                               std::chrono::system_clock::now())
                          .warmth != PromptCacheWarmth::Expired;
    return CachedCompaction{.request = replay->request, .answer = std::move(*answer), .warm = warm};
}

std::optional<Agent::CachedCompaction> Agent::cached_auto_compaction_unlocked() const {
    const auto replay = current_replay_unlocked();
    if (!replay.has_value()) return std::nullopt;
    // A turn's own output contract would shape or cut the summary.
    if (replay->request->response_format.type != core::llm::ResponseFormat::Type::Text
        || replay->request->max_tokens) {
        return std::nullopt;
    }
    if (PromptCacheGuard::assess(prompt_cache_state_unlocked(), std::chrono::system_clock::now())
            .warmth != PromptCacheWarmth::Warm) {
        return std::nullopt;
    }
    auto settled = settled_messages_after(history_, replay->history_size);
    if (!settled.has_value()) return std::nullopt;
    return CachedCompaction{.request = replay->request, .answer = std::move(*settled), .warm = true};
}

void Agent::summarize_idle_async(std::function<void(const std::string&)> status_callback,
                                 std::function<void(bool kept)> finished_callback) {
    std::optional<PromptCacheTracker::Replay> replay;
    std::optional<std::vector<core::llm::Message>> answer;
    IdleSummary::Summary draft;
    std::shared_ptr<const core::llm::ChatRequest> native_request;
    std::uint64_t base_revision = 0;
    {
        std::lock_guard lock(history_mutex_);
        replay = prompt_cache_.replay();
        if (replay.has_value() && !compaction_in_progress_
            && !turn_in_progress_.load(std::memory_order_acquire)) {
            answer = final_answer_after(history_, replay->history_size);
        }
        if (answer.has_value()) {
            draft.plan = HistoryCompactionPlanner::plan(
                history_, context_summary_, compaction_policy(provider_, active_model_));
            draft.active_skill_context = collect_active_skill_context(history_);
            native_request = native_compaction_request_unlocked();
            base_revision = history_revision_;
        }
        // Claimed last, so nothing that throws can leave the write claimed.
        if (answer.has_value() && !idle_summary_.begin(history_revision_)) {
            answer.reset();
        }
    }
    if (!answer.has_value()) {
        if (finished_callback) finished_callback(false);
        return;
    }

    auto self = shared_from_this();
    auto kept = std::make_shared<std::atomic<bool>>(false);
    const auto started_at = std::chrono::system_clock::now();
    history_compactor_.compact_async(
        HistoryCompactionRequest{
            .history = std::move(*answer),
            .provider = replay->provider,
            .model = replay->model,
            .reason = HistoryCompactionReason::Idle,
            .cached_request = replay->request,
            // Written only while the cache is warm: it reads it back.
            .cache_prefix = true,
            .native_request = std::move(native_request),
        },
        HistoryCompactionCallbacks{
            .on_status = std::move(status_callback),
            .on_summary =
                [self, base_revision, kept, started_at, request = replay->request,
                 draft = std::move(draft)](
                    std::string text,
                    std::optional<core::llm::ContinuationItem> checkpoint) mutable {
                std::lock_guard lock(self->history_mutex_);
                // The summary read the cached prefix, which renewed it.
                self->prompt_cache_.renewed(request, started_at);
                if (self->history_revision_ != base_revision) {
                    return HistoryCompactionApplyStatus::Stale;
                }
                draft.text = std::move(text);
                draft.checkpoint = std::move(checkpoint);
                self->idle_summary_.keep(base_revision, std::move(draft));
                kept->store(true, std::memory_order_release);
                return HistoryCompactionApplyStatus::Applied;
            },
            .on_report = [self](const HistoryCompactionReport& report) {
                self->journal_compaction_attempt(report);
            },
            .on_finished = [self, kept, finished_callback = std::move(finished_callback)]() {
                {
                    std::lock_guard lock(self->history_mutex_);
                    self->idle_summary_.finish();
                }
                if (finished_callback) {
                    finished_callback(kept->load(std::memory_order_acquire));
                }
            },
        });
}

bool Agent::has_idle_summary() const {
    std::lock_guard lock(history_mutex_);
    return idle_summary_.holds(history_revision_);
}

bool Agent::use_idle_summary() {
    std::shared_ptr<core::llm::LLMProvider> provider;
    {
        std::lock_guard lock(history_mutex_);
        auto summary = idle_summary_.take(history_revision_);
        if (!summary.has_value()) return false;
        apply_compaction_unlocked(std::move(summary->text),
                                  std::move(summary->plan),
                                  std::move(summary->active_skill_context),
                                  std::move(summary->checkpoint));
        provider = provider_;
    }
    // As after any compaction: transport continuation handles are reset
    // outside history_mutex_.
    if (provider) {
        provider->reset_conversation_state();
    }
    return true;
}

void Agent::drop_idle_summary() {
    std::lock_guard lock(history_mutex_);
    idle_summary_.clear();
}

void Agent::undo_last() {
    std::lock_guard lock(history_mutex_);
    if (turn_in_progress_.load(std::memory_order_acquire)) {
        return;
    }
    const auto last_user = std::find_if(
        history_.rbegin(),
        history_.rend(),
        [](const core::llm::Message& message) {
            return message.role == "user" && !message.synthetic;
        });
    if (last_user == history_.rend()) {
        return;
    }
    const auto erase_from = std::prev(last_user.base());
    core::utils::JsonWriter event;
    {
        auto object = event.object();
        event.kv_num("messages_removed", std::distance(erase_from, history_.end()));
    }
    journal_unlocked("rewind", event.view());
    history_.erase(erase_from, history_.end());
    // The rewound turn may have carried a session update; the next frozen
    // prompt describes the settings instead.
    announced_settings_.reset();
    ++conversation_generation_;
    history_changed_unlocked();
}

std::string Agent::last_user_message() {
    if (const auto last = last_user_turn(); last.has_value()) {
        return core::llm::message_text_for_display(*last);
    }
    return {};
}

bool Agent::has_user_turn() const {
    return last_user_turn().has_value();
}

std::optional<core::llm::Message> Agent::last_user_turn() const {
    std::lock_guard lock(history_mutex_);
    for (auto it = history_.rbegin(); it != history_.rend(); ++it) {
        if (it->role == "user" && !it->synthetic) {
            return *it;
        }
    }
    return std::nullopt;
}

// ---------------------------------------------------------------------------
// Tool dispatch
// ---------------------------------------------------------------------------

std::optional<core::tools::ToolDefinition> Agent::resolve_tool_definition(
    const std::string& tool_name) {
    namespace names = core::tools::names;
    if (tool_name == names::kExec) return core::tools::exec_argument_definition();
    if (tool_name == names::kWait && !skill_manager_.get_tool_definition(tool_name)) {
        return core::tools::ToolDefinition{
            .name = std::string(names::kWait),
            .description = core::tools::wait_tool_description(),
        };
    }
    if (tool_name == SubagentOrchestrator::kTaskToolName) {
        return orchestrator_.task_tool_definition(
            session_context_snapshot().workspace_view().ordered_roots()).function;
    }
    if (tool_name == names::kWriteTodos) return todo_tool_.get_definition();
    if (tool_name == names::kReadToolResult) return read_tool_result_tool_.get_definition();
    if (tool_name == names::kSelectTools) {
        auto tools = skill_manager_.get_all_tools(session_context_snapshot().transport);
        std::erase_if(tools, [](const core::llm::Tool& tool) {
            return tool.function.loading == core::tools::ToolLoading::loaded;
        });
        return core::tools::select_tools_definition(tools);
    }
    if (tool_name == names::kExitPlanMode) return PlanHandoff::exit_definition();
    if (tool_name == names::kEnterPlanMode) return PlanHandoff::enter_definition();
    if (tool_name == names::kReview) return core::tools::review_tool_definition();
    if (tool_name == names::kAdvisor) return core::llm::advisor::FiloAdvisorHost::tool_definition();
    if (tool_name == names::kRequestUserInputAsync) {
        return core::tools::request_user_input_async_definition();
    }
    if (tool_name == names::kSendMessageToUserAsync) {
        return core::tools::send_message_to_user_async_definition();
    }
    if (tool_name == names::kSleep) return core::tools::sleep_definition();
    if (tool_name == names::kWebRun) {
        std::lock_guard lock(history_mutex_);
        const auto web = prompt_framing_ ? prompt_framing_->standalone_web_search() : std::nullopt;
        if (!web) return std::nullopt;
        return core::tools::web_run_definition(active_model_, web->literature_search);
    }
    return skill_manager_.get_tool_definition(tool_name);
}

bool Agent::is_script_harness_call(const std::string& tool_name) const {
    namespace names = core::tools::names;
    if (tool_name == names::kExec) return true;
    return tool_name == names::kWait && !skill_manager_.get_tool_definition(tool_name);
}

std::string Agent::dispatch_tool(const core::llm::ToolCall& call, const ToolCallScope& scope) {
    auto result = execute_tool_call(call, scope);
    // Every call passes here, a script's own calls included.
    if (!core::tools::is_tool_error(result)) recent_files_.note(call, scope.session_context);
    return result;
}

std::string Agent::execute_tool_call(const core::llm::ToolCall& call, const ToolCallScope& scope) {
    namespace names = core::tools::names;
    const std::string& name = call.function.name;
    // A running tool keeps the computer awake for its turn unless it blocks on
    // the user (AskUserQuestion). A subagent works under a hold of its own, so
    // the thread that waits for one, an exec script's included, waits too:
    // when the subagent asks the user, the turn behind it stands down with it.
    const core::power::WorkingFor working(
        scope.turn_state ? scope.turn_state->wake : std::weak_ptr<core::power::WakeHold>{});
    std::optional<core::power::Waiting> delegating;
    if (name == SubagentOrchestrator::kTaskToolName) {
        delegating.emplace(core::power::WaitingOn::Delegates);
    }
    const std::string& arguments = call.function.arguments;
    if (name == names::kExec) return run_tool_script(call, scope);
    if (name == names::kWait && is_script_harness_call(name)) {
        return resume_tool_script(call, scope);
    }
    if (name == SubagentOrchestrator::kTaskToolName) {
        // A direct call snapshots the conversation before the batch. A script
        // decides to delegate only while it runs, so it snapshots then.
        auto parent_history = scope.parent_history;
        auto parent_summary = scope.parent_summary;
        if (!parent_history) {
            std::lock_guard lock(history_mutex_);
            parent_history = std::make_shared<const std::vector<core::llm::Message>>(history_);
            parent_summary = context_summary_;
        }
        SubagentOrchestrator::RunContext run_context{
            .active_provider_name = scope.provider_name,
            .active_model = scope.model,
            .parent_mode = scope.parent_mode,
            // The conversation the worker is spawned from: the endpoint is
            // told which thread owns it.
            .parent_conversation_scope = conversation_scope().empty()
                ? scope.session_context.session_id
                : conversation_scope(),
            // The turn that spawns the worker, and the root of the tree it
            // belongs to: the endpoint is told which turn owns the worker.
            .parent_turn_id = scope.turn_state->transport_turn_id,
            .root_turn_id = root_turn_id(),
            .session_context = scope.session_context,
            .permission_check = [this](const std::string& tool_name, const std::string& args) {
                return check_permission(tool_name, args);
            },
            .parent_tool_call_id = call.id,
            .on_subagent_event = scope.turn_callbacks->on_subagent_event,
            // Propagate the parent's stop request (Esc, /stop) and a tool
            // interrupt (Ctrl+C) to the delegated worker, so cancelling a turn
            // or this call also cancels the running subagent.
            .cancellation_requested = scope.cancelled,
            .memory_system = memory_system_,
            .execution_journal = execution_journal(),
            // The worker's edits belong to this turn's summary, so it records
            // into the same tracker instead of one that is thrown away with it.
            .change_tracker = scope.turn_state->change_tracker,
            .effort = scope.effort,
            // The worker inherits the advisor and resolves it again against
            // its own model.
            .advisor = scope.turn_state->advisor
                ? scope.turn_state->advisor->selection()
                : std::string{},
            .parent_history = std::move(parent_history),
            .parent_context_summary = std::move(parent_summary),
        };
        return orchestrator_.execute_task(arguments, scope.provider, run_context);
    }
    if (name == names::kWriteTodos) return todo_tool_.execute(arguments, scope.session_context);
    if (name == names::kSleep) {
        const auto duration = core::tools::sleep_duration(arguments);
        if (!duration) {
            return std::format(R"({{"error":"{}"}})", core::utils::escape_json_string(duration.error()));
        }
        // The computer stays awake: the model waits on work that runs on.
        const auto started = std::chrono::steady_clock::now();
        const auto end = core::tools::sleep_until_woken(*duration, [&] {
            return steering_pending() || is_stop_requested() || (scope.cancelled && scope.cancelled());
        });
        return core::tools::sleep_result(std::chrono::steady_clock::now() - started, end);
    }
    if (core::tools::is_async_user_message_tool(name)) {
        if (name == names::kRequestUserInputAsync) {
            auto questions = core::tools::async_user_questions(arguments);
            if (!questions) {
                return std::format(R"({{"error":"{}"}})", core::utils::escape_json_string(questions.error()));
            }
            if (scope.show_user) {
                scope.show_user("\n\n" + core::tools::format_async_user_questions(*questions) + "\n\n");
            }
            if (scope.turn_callbacks && scope.turn_callbacks->on_async_question) {
                core::tools::QuestionRequest request;
                request.tool_call_id = call.id;
                request.session_id = scope.session_context.session_id;
                request.questions = std::move(*questions);
                request.asynchronous = true;
                request.promise = std::make_shared<std::promise<std::optional<std::vector<std::pair<std::string, std::string>>>>>();
                scope.turn_callbacks->on_async_question(std::move(request));
            }
        } else {
            auto message = core::tools::async_user_message(name, arguments);
            if (!message) {
                return std::format(R"({{"error":"{}"}})", core::utils::escape_json_string(message.error()));
            }
            if (scope.show_user) scope.show_user("\n\n" + *message + "\n\n");
        }
        return std::string(core::tools::kAsyncUserMessageAccepted);
    }
    if (name == names::kReadToolResult) {
        return read_tool_result_tool_.execute(arguments, scope.session_context);
    }
    if (name == names::kSelectTools) {
        // Loads from what the step withheld; the step's request decided that.
        if (!scope.request) return R"({"error":"select_tools runs only inside a turn."})";
        return core::tools::execute_select_tools(
            arguments, scope.request->tools, scope.request->withheld_tools);
    }
    if (is_plan_handoff_tool(name)) {
        auto* handoff = scope.turn_state->plan_handoff.get();
        if (!handoff) return R"({"error":"This model works without a separate execution model."})";
        return name == names::kExitPlanMode ? handoff->hand_off(arguments)
                                            : handoff->hand_back(arguments);
    }
    if (name == names::kReview) {
        return core::tools::execute_review_tool(*this, arguments, scope.cancelled);
    }
    if (name == names::kAdvisor) return consult_advisor(call, scope);
    if (name == names::kWebRun) return run_web_run(call, scope);
    return skill_manager_.execute_tool(name, arguments, invocation_context(call, scope));
}

core::tools::ToolInvocationContext Agent::invocation_context(const core::llm::ToolCall& call,
                                                             const ToolCallScope& scope) const {
    return core::tools::ToolInvocationContext{
        .session_context = scope.session_context,
        .tool_call_id = call.id,
        .provider_name = scope.provider_name,
        .model_name = scope.model,
        .provider = scope.provider,
        .cancellation_requested = scope.cancelled,
        .session_stats = session_stats_registry_,
        .change_tracker = scope.turn_state->change_tracker,
    };
}

std::string Agent::run_web_run(const core::llm::ToolCall& call, const ToolCallScope& scope) {
    std::optional<core::context::PromptFraming::StandaloneWebSearch> web;
    std::string recent_input;
    {
        std::lock_guard lock(history_mutex_);
        if (prompt_framing_) web = prompt_framing_->standalone_web_search();
        recent_input = core::tools::web_run_recent_input(history_);
    }
    if (!web) return R"({"error":"web_run is not offered to this model"})";
    return core::tools::execute_web_run(call.function.arguments, invocation_context(call, scope),
                                        std::move(recent_input), web->literature_search);
}

std::string Agent::consult_advisor(const core::llm::ToolCall& call, const ToolCallScope& scope) {
    core::tools::AdvisorConsultationContext context{
        .binding = scope.turn_state->advisor,
        .consultations = &scope.turn_state->advisor_consultations,
        .executor_provider = scope.provider,
        .executor_provider_name = scope.provider_name,
        .conversation = scope.parent_history,
        .summary = scope.parent_summary,
        .prompt_plan = scope.request ? &scope.request->prompt_plan : nullptr,
        .call_id = call.id,
        .session_id = scope.session_context.session_id,
        .turn_id = scope.turn_state->transport_turn_id,
        .cancelled = scope.cancelled,
        .session_stats = session_stats_registry_,
        .budget_tracker = budget_tracker_,
    };
    {
        std::lock_guard lock(history_mutex_);
        // A call from a script decides to consult only while it runs, so it
        // reads the conversation then.
        if (!context.conversation) {
            context.conversation = std::make_shared<const std::vector<core::llm::Message>>(history_);
            context.summary = context_summary_;
        }
        context.conversation_scope = conversation_scope_.empty()
            ? scope.session_context.session_id
            : conversation_scope_;
        context.prompt_cache_key = prompt_cache_key_;
    }
    return core::tools::execute_advisor_tool(call.function.arguments, context);
}

void Agent::note_tool_result(const core::llm::ToolCall& call,
                             const std::optional<core::tools::ToolDefinition>& definition,
                             const std::string& result,
                             TurnState& turn_state) {
    if (turn_state.auto_turn) {
        // A script declares itself destructive so the batch takes the writer
        // lease, but whether it wrote anything is what its nested calls,
        // observed one by one, report.
        const bool script = call.function.name == core::tools::names::kExec;
        auto_turn_coordinator_.observe_tool(
            *turn_state.auto_turn,
            AutoToolObservation{
                .name = call.function.name,
                .arguments = call.function.arguments,
                .result = result,
                .succeeded = !recovery::result_indicates_error(result),
                .mutation_hint = !script && definition.has_value()
                    && definition->annotations.destructive_hint,
                .trusted_verification_receipts =
                    definition.has_value() && definition->trusted_verification_receipts,
            });
    }
    // A committed memory write deliberately leaves the cached prompt prefix
    // alone: the call and its result are already in this conversation, and a
    // rebuilt memory block would re-write the whole conversation to the
    // provider's cache at the next turn.
}

void Agent::run_post_tool_hooks(
    const core::llm::ToolCall& call,
    const core::llm::Message& message,
    const core::context::SessionContext& session_context,
    const std::shared_ptr<core::changes::TurnChangeTracker>& change_tracker) {
    // A hook is a shell command Filo did not scope, and it runs detached: it
    // can rewrite what the tool just wrote, or create files no scope names.
    // The turn says so, and takes one more look before it reports.
    if (core::hooks::dispatch(
            core::hooks::HookEvent::PostToolUse,
            build_tool_hook_payload(call, &message),
            session_context, {}, change_tracker) > 0
        && change_tracker) {
        change_tracker->note_unscoped_mutation("a post-tool hook");
    }
}

ToolApproval Agent::approve_tool_call(
    const core::llm::ToolCall& call,
    std::string_view permission_mode,
    const core::context::SessionContext& session_context,
    const std::shared_ptr<core::changes::TurnChangeTracker>& change_tracker,
    bool script_preapproved) {
    const auto hook = core::hooks::run_pre_tool_use(
        build_tool_hook_payload(call), session_context, {}, change_tracker);
    if (!hook.allowed) return ToolApproval{.hook_block = hook.reason};
    const bool read_only_task = call.function.name == SubagentOrchestrator::kTaskToolName
        && orchestrator_.task_is_read_only(
            call.function.arguments,
            std::string(permission_mode),
            session_context.workspace_view().ordered_roots());
    const bool preapproved = hook.approved || read_only_task || script_preapproved;
    const auto remote = core::config::ConfigManager::get_instance().get_remote_config();
    const auto managed = core::permissions::evaluate_managed_permission(
        remote->permission_policy.get(), call.function.name, call.function.arguments,
        session_context.workspace_view().ordered_roots());
    const bool unmanaged_preapproval = preapproved
        && managed.decision == core::permissions::ManagedPermissionDecision::None
        && !remote->force_read_only;
    return ToolApproval{
        .approved = unmanaged_preapproval
            || check_permission(call.function.name, call.function.arguments,
                                &session_context, &managed),
        .read_only_task = read_only_task,
    };
}

ScriptToolHost Agent::script_host(const core::llm::ToolCall& call, const ToolCallScope& scope) {
    return ScriptToolHost(NestedToolServices{
        .offered = scope.request->tools,
        .withheld = scope.request->withheld_tools,
        .session_context = scope.session_context,
        .resolve = [this](const std::string& name) { return resolve_tool_definition(name); },
        .approve = [this, &scope](const core::llm::ToolCall& nested, bool preapproved) {
            return approve_tool_call(nested, scope.parent_mode, scope.session_context,
                                     scope.turn_state->change_tracker, preapproved);
        },
        .execute = [this, &scope](const core::llm::ToolCall& nested,
                                  const std::optional<core::tools::ToolDefinition>& definition) {
            if (scope.turn_callbacks->on_tool_running) scope.turn_callbacks->on_tool_running(nested);
            if (scope.tool_trace) scope.tool_trace(nested.function.name, nested.function.arguments);
            core::llm::Message message{
                .role = "tool",
                .content = dispatch_tool(nested, scope),
                .name = nested.function.name,
                .tool_call_id = nested.id,
            };
            note_tool_result(nested, definition, message.content, *scope.turn_state);
            run_post_tool_hooks(nested, message, scope.session_context,
                                scope.turn_state->change_tracker);
            return message;
        },
        .on_start = [this, &scope, &call](const core::llm::ToolCall& nested) {
            journal_tool_event("tool_start",
                               core::llm::Message{.role = "assistant", .tool_calls = {nested}},
                               call.id);
            if (scope.turn_callbacks->on_tool_start) scope.turn_callbacks->on_tool_start(nested);
        },
        .on_finish = [this, &scope, &call](const core::llm::ToolCall& nested,
                                           const core::llm::Message& message) {
            journal_tool_event("tool_result", message, call.id);
            if (scope.turn_callbacks->on_tool_finish) {
                scope.turn_callbacks->on_tool_finish(nested, message);
            }
        },
        .cancelled = scope.cancelled,
    });
}

std::string Agent::run_tool_script(const core::llm::ToolCall& call, const ToolCallScope& scope) {
    const auto source = core::tools::source_from_arguments(call.function.arguments);
    if (!source) return R"({"error":"exec needs a script."})";
    auto host = script_host(call, scope);
    // A script may call the tools the step withheld: they are listed in
    // ALL_TOOLS, though the exec description leaves them out.
    auto tools = scope.request->tools;
    tools.insert(tools.end(), scope.request->withheld_tools.begin(), scope.request->withheld_tools.end());
    return keep_script_media(call, tool_scripts_.execute(*source, tools, host));
}

std::string Agent::resume_tool_script(const core::llm::ToolCall& call, const ToolCallScope& scope) {
    auto host = script_host(call, scope);
    return keep_script_media(call, tool_scripts_.resume(call.function.arguments, host));
}

std::string Agent::keep_script_media(const core::llm::ToolCall& call,
                                     core::tools::ToolScriptOutcome outcome) {
    if (!outcome.images.empty()) {
        std::lock_guard lock(script_media_mutex_);
        script_media_[call.id] = std::move(outcome.images);
    }
    return std::move(outcome.output);
}

void Agent::clear_script_media() {
    std::lock_guard lock(script_media_mutex_);
    script_media_.clear();
}

std::vector<core::llm::ContentPart> Agent::take_script_media(const std::string& call_id) {
    std::lock_guard lock(script_media_mutex_);
    const auto found = script_media_.find(call_id);
    if (found == script_media_.end()) return {};
    auto media = std::move(found->second);
    script_media_.erase(found);
    return media;
}

// ---------------------------------------------------------------------------
// Permission helper
// ---------------------------------------------------------------------------


bool Agent::check_permission(const std::string& tool_name, const std::string& args,
                             const core::context::SessionContext* session_context,
                             const core::permissions::ManagedPermissionResult* evaluated) {
    PermissionProfile profile;
    {
        std::lock_guard lock(history_mutex_);
        profile = permission_profile_;
    }

    bool permission_required = needs_permission(tool_name, profile, args);
    const auto remote = core::config::ConfigManager::get_instance().get_remote_config();
    const auto& context = session_context ? *session_context : session_context_;
    const auto managed = evaluated ? *evaluated
        : core::permissions::evaluate_managed_permission(
              remote->permission_policy.get(), tool_name, args, context.workspace_view().ordered_roots());
    if (managed.decision == core::permissions::ManagedPermissionDecision::Deny) return false;
    if (remote->force_read_only && needs_permission(tool_name, PermissionProfile::Restricted, args)) {
        return false;
    }
    if (managed.decision == core::permissions::ManagedPermissionDecision::Ask) {
        permission_required = true;
    }
    const bool profile_intentionally_allows_tool =
        profile == PermissionProfile::Standard
        && core::tools::names::is_file_modification_tool(tool_name);
    if (!permission_required
        && profile != PermissionProfile::Autonomous
        && !profile_intentionally_allows_tool) {
        if (const auto def = skill_manager_.get_tool_definition(tool_name); def.has_value()) {
            const auto& ann = def->annotations;
            permission_required = ann.destructive_hint || ann.open_world_hint;
            // `read` can fetch HTTP(S), so it advertises openWorldHint. Local
            // files and result:// snapshots must stay auto-approved as plain
            // reads always were; only network URLs inherit the open-world gate.
            if (permission_required
                && !ann.destructive_hint
                && core::tools::names::is_read_tool(tool_name)) {
                const auto options = core::tools::read::parse_options(args);
                const bool network = options.has_value()
                    && std::ranges::any_of(options->paths, [](const std::string& path) {
                        return path.starts_with("http://") || path.starts_with("https://");
                    });
                if (!network) permission_required = false;
            }
        }
    }

    if (!permission_required) {
        return true;
    }

    std::function<bool(std::string_view, std::string_view)> fn;
    {
        std::lock_guard lock(history_mutex_);
        fn = permission_fn_;
    }
    if (!fn) {
        // An account ask is not an approval. With no interactive gate (a
        // headless run), fail closed rather than silently granting it.
        return managed.decision != core::permissions::ManagedPermissionDecision::Ask;
    }

    // A gate that asks the user marks the wait (core::power::Waiting),
    // which sets this turn's wake hold aside.
    std::weak_ptr<core::power::WakeHold> wake;
    {
        std::lock_guard lock(turn_wake_mutex_);
        wake = turn_wake_;
    }
    const core::power::WorkingFor working(std::move(wake));

    // PermissionGate exposes one pending prompt at a time. Parallel read-only
    // workers may still request open-world access, so keep those prompts ordered.
    // A request queued behind another waits for that one's answer.
    std::unique_lock permission_lock(permission_check_mutex_, std::try_to_lock);
    if (!permission_lock.owns_lock()) {
        const core::power::Waiting queued;
        permission_lock.lock();
    }
    return fn(tool_name, args);
}

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

void Agent::send_message(const std::string& user_message,
                         std::function<void(const std::string&)> text_callback,
                         std::function<void(const std::string&, const std::string&)> tool_callback,
                         std::function<void()> done_callback) {
    send_message(
        user_message,
        std::move(text_callback),
        std::move(tool_callback),
        std::move(done_callback),
        TurnCallbacks{});
}

void Agent::send_message(const std::string& user_message,
                         std::function<void(const std::string&)> text_callback,
                         std::function<void(const std::string&, const std::string&)> tool_callback,
                         std::function<void()> done_callback,
                         TurnCallbacks turn_callbacks) {
    send_message(
        core::llm::Message{
            .role = "user",
            .content = user_message,
        },
        std::move(text_callback),
        std::move(tool_callback),
        std::move(done_callback),
        std::move(turn_callbacks));
}

void Agent::append_context_updates_unlocked(
    std::optional<core::context::ProjectFactsSnapshot> project_facts) {
    append_project_facts_update_unlocked(std::move(project_facts));
    append_session_update_unlocked();
    append_task_state_update_unlocked();
}

bool Agent::continues_conversation_unlocked() const {
    return std::ranges::any_of(history_, [](const core::llm::Message& message) {
        return message.role == "user" && !message.synthetic;
    });
}

void Agent::send_message(core::llm::Message user_message,
                         std::function<void(const std::string&)> text_callback,
                         std::function<void(const std::string&, const std::string&)> tool_callback,
                         std::function<void()> done_callback) {
    send_message(
        std::move(user_message),
        std::move(text_callback),
        std::move(tool_callback),
        std::move(done_callback),
        TurnCallbacks{});
}

void Agent::send_message(core::llm::Message user_message,
                         std::function<void(const std::string&)> text_callback,
                         std::function<void(const std::string&, const std::string&)> tool_callback,
                         std::function<void()> done_callback,
                         TurnCallbacks turn_callbacks) {
    const core::logging::LogSessionScope log_session(session_id());
    bool expected_idle = false;
    if (!turn_in_progress_.compare_exchange_strong(
            expected_idle,
            true,
            std::memory_order_acq_rel,
            std::memory_order_acquire)) {
        text_callback("\n[Error: another agent turn is already running. Wait for it to finish or stop it before sending a new message.]\n");
        turn_failed_.store(true, std::memory_order_release);
        done_callback();
        return;
    }
    // A summary being written covers the conversation as it stands; a prompt
    // joining it now would make the summary stale and its cost wasted. The
    // turn is claimed already, so it waits for the compaction and then runs.
    {
        std::unique_lock lock(history_mutex_);
        if (compaction_in_progress_) {
            // A stop from here on is meant for this waiting turn.
            clear_stop_request();
            auto status_log = turn_callbacks.on_status_log;
            after_compaction_.push_back(
                [self = shared_from_this(),
                 user_message = std::move(user_message),
                 text_callback = std::move(text_callback),
                 tool_callback = std::move(tool_callback),
                 done_callback = std::move(done_callback),
                 turn_callbacks = std::move(turn_callbacks)]() mutable {
                    self->run_claimed_turn(
                        std::move(user_message), std::move(text_callback),
                        std::move(tool_callback), std::move(done_callback),
                        std::move(turn_callbacks), /*waited_for_compaction=*/true);
                });
            lock.unlock();
            if (status_log) {
                status_log("\n\xe2\x84\xb9  Waiting for the history compaction to finish before sending.\n");
            }
            return;
        }
    }
    run_claimed_turn(std::move(user_message), std::move(text_callback),
                     std::move(tool_callback), std::move(done_callback),
                     std::move(turn_callbacks), /*waited_for_compaction=*/false);
}

void Agent::run_claimed_turn(core::llm::Message user_message,
                             std::function<void(const std::string&)> text_callback,
                             std::function<void(const std::string&, const std::string&)> tool_callback,
                             std::function<void()> done_callback,
                             TurnCallbacks turn_callbacks,
                             bool waited_for_compaction) {
    const core::logging::LogSessionScope log_session(session_id());
    // Awake while the turn works; set aside while it waits for the user.
    auto wake = std::make_shared<core::power::WakeHold>(
        sleep_inhibitor_, "Filo is working on an agent turn");

    auto turn_state = std::make_shared<TurnState>();
    turn_state->wake = wake;
    {
        std::lock_guard lock(turn_wake_mutex_);
        turn_wake_ = wake;
    }
    auto completion = std::make_shared<TurnCompletionState>(std::move(wake));
    auto finish_turn = [this,
                        done_callback = std::move(done_callback),
                        completion = std::move(completion),
                        turn_state,
                        on_turn_changes = turn_callbacks.on_turn_changes]() mutable {
        auto wake = completion->claim_completion();
        if (!wake.has_value()) {
            return;
        }

        const auto turn_changes = publish_turn_changes(turn_state);
        // A message that reached a turn which then stopped or failed stays in
        // the conversation, so the next turn reads it.
        close_steering();
        auto unread_steering = take_steering();
        {
            std::lock_guard lock(history_mutex_);
            append_steering_unlocked(std::move(unread_steering));
            core::utils::JsonWriter event;
            {
                auto object = event.object();
                event.kv_bool("failed", last_turn_failed()).comma();
                event.kv_bool("cancelled", is_stop_requested());
            }
            journal_unlocked("turn_end", event.view());
            turn_provider_.reset();
        }
        turn_state.reset();
        if (!turn_changes.empty() && on_turn_changes) {
            on_turn_changes(turn_changes);
        }

        // The winning callback now owns the assertion through completion.
        // Any callback copies that outlive the turn retain only empty state.
        turn_cache_keeper().wait_ended();
        turn_in_progress_.store(false, std::memory_order_release);
        done_callback();
    };

    // Reset cancellation flag for new turn. A turn that waited for a
    // compaction cleared it when it started waiting: a stop since then is
    // meant for it.
    if (!waited_for_compaction) clear_stop_request();
    turn_failed_.store(false, std::memory_order_release);  // Reset outcome for new turn
    turn_rate_limit_.begin(get_provider());
    if (turn_callbacks.allowed_tools.empty()) {
        turn_callbacks.withheld_tools = tool_selection().withheld();
    }
    if ((waited_for_compaction && is_stop_requested())
        || (turn_callbacks.cancellation_requested && turn_callbacks.cancellation_requested())) {
        request_stop();
        finish_turn();
        return;
    }
    if (user_message.role.empty()) {
        user_message.role = "user";
    }
    const core::llm::Message hook_message = user_message;
    const std::string submitted_text = !user_message.input_text.empty()
        ? user_message.input_text : core::llm::message_text_for_display(user_message);
    const auto boost_task = BoostPipeline::command_task(submitted_text);
    if (boost_task && boost_task->empty()) {
      text_callback("Usage: /boost <task> — deep reasoning and independent verification for one turn.");
      finish_turn();
      return;
    }
    const std::string objective = boost_task ? std::string(*boost_task)
        : core::llm::message_text_for_display(user_message);
    const auto session_context = session_context_snapshot();
    turn_state->change_tracker = make_change_tracker(session_context);
    turn_state->tracked_workspace_version = session_context.workspace_view().version();
    auto project_facts = session_context.include_project_facts
        ? core::context::capture_project_facts(session_context)
        : std::nullopt;
    const std::string auto_repository_context =
        project_facts.has_value()
            ? core::context::render_project_facts(*project_facts)
            : std::string{};
    prepare_turn_model_metadata(turn_callbacks);

    PendingPrompt prompt{
        .message = std::move(user_message),
        .hook_message = hook_message,
        .objective = objective,
        .boost_requested = boost_task.has_value(),
        .session_context = session_context,
        .project_facts = project_facts,
        .auto_repository_context = auto_repository_context,
        .turn_state = turn_state,
        .turn_callbacks = turn_callbacks,
        .text_callback = std::move(text_callback),
        .tool_callback = std::move(tool_callback),
        .finish_turn = std::move(finish_turn),
    };
    // What the next request carries besides the history counts toward
    // compaction: the context updates join first, the prompt is weighed but
    // not summarized. A first prompt has nothing to compact.
    std::size_t incoming_tokens = 0;
    {
        std::lock_guard lock(history_mutex_);
        if (continues_conversation_unlocked()) {
            append_context_updates_unlocked(std::move(project_facts));
            incoming_tokens = core::context::ContextWindowTracker::estimate_for(
                {prompt.message}, provider_, active_model_);
        }
    }
    if (incoming_tokens > 0) {
        auto pending = std::make_shared<PendingPrompt>(std::move(prompt));
        // Lifecycle status, never the answer the turn is about to stream.
        const bool compacting = check_auto_compact(
            turn_callbacks.on_status_log,
            [this, pending](bool) { open_turn(std::move(*pending), is_stop_requested()); },
            CompactionTrigger::WhenDue, incoming_tokens);
        if (compacting) return;
        prompt = std::move(*pending);
    }
    open_turn(std::move(prompt), /*stopped=*/false);
}

void Agent::open_turn(PendingPrompt prompt, bool stopped) {
    std::string mode_snapshot;
    std::optional<AutoModeContext> auto_context;
    bool steerable = false;
    {
        std::lock_guard lock(history_mutex_);
        // Again after a compaction, which forgets what was announced.
        append_context_updates_unlocked(std::move(prompt.project_facts));
        mode_snapshot = std::string(to_string(current_mode_));
        capture_turn_provider_snapshot_unlocked(*prompt.turn_state, prompt.turn_callbacks);
        // The advisor this turn declares, decided once: a turn keeps one tool
        // list for every step it takes.
        resolve_turn_advisor(*prompt.turn_state, prompt.turn_callbacks, history_);
        if (is_auto_mode(current_mode_) || prompt.boost_requested) {
          const auto user_count = std::ranges::count_if(
              history_, [](const core::llm::Message &message) {
                return message.role == "user" && !message.synthetic;
              });
          const bool has_tool_history = std::ranges::any_of(
              history_, [](const core::llm::Message &message) {
                return message.role == "tool";
              });
          auto_context = AutoModeContext{
              .history_tokens = context_window_snapshot_.estimated_context_tokens,
              .turn_count = static_cast<int>(user_count),
              .has_tool_history = has_tool_history,
              .boost_requested = prompt.boost_requested,
          };
        }
        // The cached prefix ranks memories against the prompt that opens the
        // conversation, so that prompt invalidates it exactly once. Later prompts
        // must not: re-ranking every turn would rewrite the prefix and cost the
        // provider's prompt cache.
        const bool opens_conversation = !continues_conversation_unlocked();
        if (execution_journal_) {
            core::utils::JsonWriter context;
            {
                auto object = context.object();
                context.kv_str("working_dir", session_context_.workspace_view().primary().string()).comma();
                context.kv_str("provider", prompt.turn_state->provider_name).comma();
                context.kv_str("model", prompt.turn_state->model).comma();
                context.kv_str("mode", mode_snapshot);
            }
            journal_unlocked("turn_start", context.view());
            journal_tool_results_.clear();
            journal_tool_arguments_.clear();
        }
        journal_message_unlocked(prompt.message);
        history_.push_back(std::move(prompt.message));
        steerable = prompt_framing_ && prompt_framing_->describes_mid_turn_messages();
        // After the prompt joins history: the memory block in the stable prefix
        // is ranked against the conversation, and this prompt is the one that
        // opens it. Everything above reads history as it stood before the turn.
        if (opens_conversation || (awaiting_insights_ && memory_system_->insights_ready())) {
            mark_stable_prompt_prefix_dirty();
        }
        ensure_system_prompt();
        if (!workflow_hints_.empty() && !history_.back().synthetic
            && core::context::allows_memory_prompt(session_context_)) {
            prompt.turn_state->workflow_hint = workflow_hints_.for_turn(history_.back().content);
        }
        history_changed_unlocked();
        consecutive_failure_rounds_ = 0;  // reset loop breaker on new user input
        prompt.turn_state->max_steps = sanitize_max_steps_per_turn(
            prompt.turn_callbacks.max_steps_override.value_or(loop_limits_.max_steps_per_turn));
    }
    if (stopped) {
        prompt.finish_turn();
        return;
    }
    open_steering(steerable);
    // Until its first request the turn re-reads the cache the previous turn
    // left, and planning, hooks and an auto graph may take a while. Only the
    // user's own conversation is kept warm: a delegated worker's requests
    // ask for the short auxiliary lifetime, which its profile does not
    // describe.
    if (holds_user_conversation_ && prompt.session_context.delegation_depth == 0) {
        turn_cache_keeper().wait_began(prompt.turn_callbacks.on_status_log);
    }
    if (auto_context.has_value()) {
      prompt.turn_state->auto_turn = auto_turn_coordinator_.start(
          prompt.objective,
          *auto_context,
          prompt.session_context.workspace_view().primary());
    }
    core::hooks::dispatch(
        core::hooks::HookEvent::UserPromptSubmit,
        build_user_prompt_hook_payload(prompt.hook_message, mode_snapshot),
        prompt.session_context, {}, prompt.turn_state->change_tracker);
    if (prompt.turn_state->auto_turn &&
        prompt.turn_callbacks.on_status_log) {
      prompt.turn_callbacks.on_status_log(std::format(
          "\n[AUTO · {}]\n",
          auto_turn_coordinator_.decision(*prompt.turn_state->auto_turn).reason));
    }
    if (prompt.turn_state->auto_turn) {
      const bool orchestrated =
          auto_turn_coordinator_.decision(*prompt.turn_state->auto_turn).path ==
          AutoExecutionPath::Orchestrated;
      if (orchestrated && prompt.turn_state->provider &&
          prompt.turn_callbacks.on_status_log) {
        prompt.turn_callbacks.on_status_log(
            "\n[AUTO · compiling goal graph and running read-only frontier]\n");
      }
      auto provider = prompt.turn_state->provider;
      const std::string provider_name = prompt.turn_state->provider_name;
      const std::string model = prompt.turn_state->model;

      const auto findings = auto_turn_coordinator_.prepare(
          *prompt.turn_state->auto_turn,
          prompt.objective,
          prompt.auto_repository_context,
          prompt.session_context.workspace_view().primary(),
          make_auto_graph_hooks(
              std::move(provider), provider_name, model, prompt.session_context,
              prompt.turn_callbacks.on_subagent_event,
              auto_turn_coordinator_.decision(*prompt.turn_state->auto_turn).boost,
              prompt.turn_callbacks.allowed_tools,
              turn_effort(get_effort_level(), prompt.turn_callbacks)));
      if (orchestrated && prompt.turn_state->provider &&
          prompt.turn_callbacks.on_status_log) {
        const auto &decision =
            auto_turn_coordinator_.decision(*prompt.turn_state->auto_turn);
        prompt.turn_callbacks.on_status_log(
            decision.boost
                ? std::format("\n[BOOST · {} · {} investigation(s) and {} isolated "
                              "candidate(s) completed]\n",
                              decision.reason, findings,
                              auto_turn_coordinator_.candidate_count(
                                  *prompt.turn_state->auto_turn))
                : std::format(
                      "\n[AUTO · graph ready; {} read-only node(s) completed]\n",
                      findings));
      }
    }
    step(
        std::move(prompt.text_callback),
        std::move(prompt.tool_callback),
        std::move(prompt.finish_turn),
        std::move(prompt.turn_callbacks),
        std::move(prompt.turn_state));
}

// ---------------------------------------------------------------------------
// Core agentic loop step
// ---------------------------------------------------------------------------

bool Agent::record_conversation_control_items(
    const std::shared_ptr<TurnState>& turn_state,
    core::llm::ChatRequest& request,
    const std::shared_ptr<core::llm::LLMProvider>& provider) {
    if (!provider) return true;

    std::vector<core::llm::ContinuationItem> items;
    try {
        items = provider->conversation_control_items(request);
    } catch (const std::exception& e) {
        // A control item is an addition to the request parameters, never a
        // requirement: a provider that cannot build one still sends the
        // request it always sent.
        core::logging::warn(
            "[conversation] Control items unavailable: {}", e.what());
        return true;
    } catch (...) {
        core::logging::warn("[conversation] Control items unavailable");
        return true;
    }
    if (items.empty()) return true;

    std::vector<core::llm::ContinuationItem> pending;
    const bool current = apply_to_history_if_turn_current(
        turn_state, [&](std::vector<core::llm::Message>& history) {
            // Before the first reply, the request's own parameters are the
            // conversation's starting settings.
            const bool unanswered = std::ranges::none_of(
                history, [](const core::llm::Message& message) {
                    return message.role == "assistant";
                });
            for (const auto& item : items) {
                const auto* recorded = latest_control_item(history, item);
                if (recorded && recorded->payload == item.payload) continue;
                // Nothing to retire.
                if (item.retraction && !recorded) continue;
                auto& added = pending.emplace_back(item);
                added.baseline = item.restates_request && !recorded && unanswered;
                added.restates_request = false;
            }
            if (pending.empty()) return;
            // The change rides on the message the selection was made for,
            // after the accepted input.
            auto last_user = std::ranges::find_if(
                history.rbegin(), history.rend(),
                [](const core::llm::Message& message) { return message.role == "user"; });
            if (last_user == history.rend()) {
                core::logging::warn(
                    "[conversation] No user message to carry the provider's control "
                    "items; keeping the request parameters only");
                pending.clear();
                return;
            }
            for (const auto& item : pending) {
                last_user->continuation_items.push_back(item);
            }
        });
    if (!current) return false;
    if (pending.empty()) return true;

    // The request carries a copy of the history: it needs the same items.
    auto last_user = std::ranges::find_if(
        request.messages.rbegin(), request.messages.rend(),
        [](const core::llm::Message& message) { return message.role == "user"; });
    if (last_user != request.messages.rend()) {
        for (const auto& item : pending) {
            last_user->continuation_items.push_back(item);
        }
    }
    return true;
}

bool Agent::record_tool_declarations(
    const std::shared_ptr<TurnState>& turn_state,
    core::llm::ChatRequest& request,
    std::size_t history_size,
    const std::shared_ptr<core::llm::LLMProvider>& provider) {
    // A request that offers no tools (a final handoff) changes nothing the
    // conversation declares.
    if (!provider || request.tools.empty() || history_size == 0
        || history_size > request.messages.size()) {
        return true;
    }
    if (!provider->prompt_cache_profile(request.model).tool_changes_in_conversation) return true;
    const bool current = apply_to_history_if_turn_current(
        turn_state, [&](std::vector<core::llm::Message>& history) {
            if (history_size > history.size()) return;
            core::llm::record_tool_declarations(
                std::span(history).first(history_size), request.tools);
        });
    if (!current) return false;
    // The request carries a copy of the history: it gets the same record.
    core::llm::record_tool_declarations(
        std::span(request.messages).first(history_size), request.tools);
    return true;
}

void Agent::step(std::function<void(const std::string&)> text_callback,
                 std::function<void(const std::string&, const std::string&)> tool_callback,
                 std::function<void()> done_callback,
                 TurnCallbacks turn_callbacks,
                 std::shared_ptr<TurnState> turn_state) {

    if (!turn_state) {
        turn_state = std::make_shared<TurnState>();
        // A turn entered without state still records what it changes: making
        // the summary depend on which caller built the state would silently
        // drop it.
        const auto session_context = session_context_snapshot();
        turn_state->change_tracker = make_change_tracker(session_context);
        turn_state->tracked_workspace_version = session_context.workspace_view().version();
        prepare_turn_model_metadata(turn_callbacks);
        std::lock_guard lock(history_mutex_);
        turn_state->max_steps = sanitize_max_steps_per_turn(
            turn_callbacks.max_steps_override.value_or(loop_limits_.max_steps_per_turn));
        capture_turn_provider_snapshot_unlocked(*turn_state, turn_callbacks);
        resolve_turn_advisor(*turn_state, turn_callbacks, history_);
    }

    if (turn_callbacks.cancellation_requested && turn_callbacks.cancellation_requested()) {
        request_stop();
    }
    if (!is_turn_current(turn_state) || is_stop_requested()) {
        done_callback();
        return;
    }
    // What the user sent since the last request joins the conversation now,
    // after the previous step's tool results.
    if (auto steering = take_steering(); !steering.empty()) {
        std::lock_guard lock(history_mutex_);
        append_steering_unlocked(std::move(steering));
        if (turn_state->plan_handoff) turn_state->plan_handoff->plan_again();
    }

    if (turn_state->transport_turn_id.empty()) {
        const auto sequence = next_transport_turn_id_.fetch_add(1, std::memory_order_relaxed);
        // The turn is scoped to its conversation: a delegated worker numbers
        // its turns apart from the conversation that spawned it.
        const std::string conversation = conversation_scope_.empty()
            ? session_context_snapshot().session_id
            : conversation_scope_;
        turn_state->transport_turn_id = std::format("{}:{}", conversation, sequence);
        // The first turn of a conversation is the root of its tree. A
        // delegated worker inherits the root of the tree it belongs to, so
        // the whole tree is attributed to one turn.
        {
            std::lock_guard lock(history_mutex_);
            if (root_turn_id_.empty()) {
                root_turn_id_ = turn_state->transport_turn_id;
            }
        }
    }

    if (turn_state->auto_turn &&
        auto_turn_coordinator_.decision(*turn_state->auto_turn).boost) {
      turn_state->max_steps = turn_state->max_steps > 0
          ? std::min(turn_state->max_steps, BoostPipeline::kMaxSteps)
          : BoostPipeline::kMaxSteps;
    }
    // A final handoff that called a tool is asked once more, offered none.
    const bool final_handoff_retry = turn_state->final_handoff_without_tools
        && turn_state->steps_taken == turn_state->max_steps;
    if (turn_state->max_steps > 0 && turn_state->steps_taken >= turn_state->max_steps
        && !final_handoff_retry) {
        if (turn_callbacks.on_step_budget_event) turn_callbacks.on_step_budget_event(StepBudgetEvent::Exhausted);
        turn_failed_.store(true, std::memory_order_release);
        const std::string message = std::format(
            "Stopped after reaching the per-turn step limit ({} model steps) without a final response.",
            turn_state->max_steps);
        {
            std::lock_guard lock(history_mutex_);
            history_.push_back({"assistant", message, "", "", {}});
            journal_message_unlocked(history_.back());
            history_changed_unlocked();
        }
        text_callback(message);
        check_auto_compact(turn_callbacks.on_status_log
                               ? turn_callbacks.on_status_log
                               : text_callback);
        done_callback();
        return;
    }
    ++turn_state->steps_taken;

    auto self = shared_from_this();
    // Taken with the request, under one lock: the update the model reads,
    // the prompt this step freezes and the tools it is offered describe the
    // same settings.
    std::optional<StepScope> step;
    core::llm::ChatRequest request;
    std::shared_ptr<core::llm::LLMProvider> provider;
    std::string mode_snapshot;
    std::string provider_name_snapshot;
    std::string session_state_prompt;
    std::string task_state_prompt;
    std::vector<std::string> request_memory_entry_ids;
    std::size_t request_history_size = 0;
    std::optional<core::llm::AdvisorBinding> advisor;
    std::string advisor_refusal;
    bool stale_turn = false;
    {
        std::lock_guard lock(history_mutex_);
        if (turn_state->conversation_generation != conversation_generation_) {
            stale_turn = true;
        } else {
            // Stale tool results leave the history before the request freezes
            // it, so every later step of the loop reads the smaller prefix.
            microcompact_history_unlocked(turn_callbacks.on_status_log);
            step = step_scope_unlocked();
            request.messages = history_;
            // Legacy providers and the journal read the system message. Mirror
            // the plan's turn-only layer on the request copy, never in history.
            if (!turn_state->workflow_hint.empty() && !request.messages.empty()
                && request.messages.front().role == "system") {
                request.messages.front().content += turn_state->workflow_hint;
            }
            request_history_size = history_.size();
            if (turn_state->plan_handoff) turn_state->model = turn_state->plan_handoff->model();
            request.model = turn_state->model;
            request.effort = turn_effort(effort_level_, turn_callbacks);
            if (turn_state->auto_turn &&
                auto_turn_coordinator_.decision(*turn_state->auto_turn).boost) {
              // Copy first: the returned view can reference request.effort's
              // own buffer when the selected effort already exceeds "high".
              request.effort =
                  std::string(BoostPipeline::reasoning_effort(request.effort));
            }
            if (turn_callbacks.max_tokens_override.has_value()) {
                request.max_tokens = turn_callbacks.max_tokens_override;
            }
            if (turn_callbacks.response_format_override.has_value()) {
                request.response_format = *turn_callbacks.response_format_override;
            }
            request.session_id = step->session.session_id;
            request.transport_turn_id = turn_state->transport_turn_id;
            request.subagent_label = subagent_label_;
            request.parent_thread_id = parent_thread_id_;
            request.parent_turn_id = parent_turn_id_;
            request.root_turn_id = root_turn_id_;
            // A delegated worker owns its conversation: it continues its own
            // thread and keeps its own prompt cache, never the ones of the
            // conversation that spawned it.
            request.conversation_scope = conversation_scope_.empty()
                ? step->session.session_id
                : conversation_scope_;
            request.continuation_scope = request.conversation_scope;
            request.prompt_cache_key = prompt_cache_key_;
            request.continue_open_turns = true;
            request.prompt_cache_scope =
                holds_user_conversation_ && step->session.delegation_depth == 0
                ? core::llm::PromptCacheScope::Conversation
                : core::llm::PromptCacheScope::Auxiliary;
            provider = turn_state->provider;
            // The advisor this turn declares. A turn declares one advisor for
            // all of its steps: the request's tool list must not change under
            // a turn, not even between the steps of one tool exchange.
            advisor = turn_state->advisor;
            advisor_refusal = turn_state->advisor_refusal;
            mode_snapshot = std::string(to_string(step->mode));
            // The turn's own provider and model decide whether the
            // checkpoint stands in for the summary.
            session_state_prompt = build_session_state_prompt(turn_state->provider, turn_state->model);
            task_state_prompt = prompt_task_state_unlocked();
            if (turn_state->auto_turn) {
              task_state_prompt +=
                  self->auto_turn_coordinator_.prompt_suffix(
                      *turn_state->auto_turn);
            }
            if (!turn_state->prompt_plan.has_value()) {
                auto plan = stable_prompt_plan_;
                turn_state->memory_entry_ids = stable_memory_entry_ids_;
                // Ordered stable -> dynamic (PromptPlan::append enforces it).
                // The summary precedes live task state so each protocol can
                // place its cache boundary without changing the plan itself.
                plan.append(core::context::ContextLayer{
                    .kind = core::context::ContextLayerKind::ConversationSummary,
                    .stability = core::context::PromptStability::Session,
                    .name = "conversation_summary",
                    .content = std::move(session_state_prompt),
                });
                plan.append(core::context::ContextLayer{
                    .kind = core::context::ContextLayerKind::ConversationState,
                    .stability = core::context::PromptStability::Dynamic,
                    .name = "conversation_state",
                    .content = std::move(task_state_prompt),
                });
                plan.append(core::context::ContextLayer{
                    .kind = core::context::ContextLayerKind::Memory,
                    .stability = core::context::PromptStability::Dynamic,
                    .name = "workflow_checks",
                    .content = turn_state->workflow_hint,
                });
                turn_state->prompt_plan = std::move(plan);
                // A conversation not told about its settings yet is told by
                // this prompt; later changes arrive as session updates.
                if (!announced_settings_.has_value()) {
                    announced_settings_ = prompt_settings_;
                }
            }
            request_memory_entry_ids = turn_state->memory_entry_ids;
            request.prompt_plan = *turn_state->prompt_plan;
            provider_name_snapshot = turn_state->provider_name;
        }
    }
    if (stale_turn) {
        done_callback();
        return;
    }
    const auto& step_session_context = step->session;
    follow_step_workspace(*turn_state, step_session_context);
    // A provider that records how the next answer is produced in the
    // conversation needs those items recorded where the change happened,
    // before the request goes out.
    if (!record_conversation_control_items(turn_state, request, provider)) {
        done_callback();
        return;
    }
    // The advisor a turn asked for and did not get: say so once, in the
    // conversation that asked. A delegated worker stays quiet.
    if (!advisor_refusal.empty() && step_session_context.delegation_depth == 0) {
        if (advisor_.first_report_of(advisor_refusal)) {
            const auto status = std::format("\n[Advisor: {}]\n", advisor_refusal);
            if (turn_callbacks.on_status_log) {
                turn_callbacks.on_status_log(status);
            } else {
                text_callback(status);
            }
        }
    }
    if (const auto invalid = core::llm::validate_tool_transcript(request.messages);
        invalid.has_value()) {
        text_callback(std::format(
            "\n[Internal history error: Filo blocked a malformed tool transcript before it reached the provider: {}]\n",
            invalid->reason));
        turn_failed_.store(true, std::memory_order_release);
        done_callback();
        return;
    }
    if (!provider) {
        text_callback("\n[Error: no active provider configured]\n");
        turn_failed_.store(true, std::memory_order_release);
        done_callback();
        return;
    }
    const auto context_before_edit = core::context::ContextWindowTracker::snapshot(
        request.messages, provider, request.model);
    // What this request carries, so the prompt size its response reports
    // calibrates later estimates for the same target.
    const core::context::ContextMeasurement request_measurement{
        .estimated_tokens = context_before_edit.estimated_context_tokens,
        .anchor = core::llm::conversation::Anchor::of(request.messages),
    };
    if (SemanticHistoryEditor::should_edit(
            context_before_edit.estimated_context_tokens,
            static_cast<std::size_t>(std::max(0, context_before_edit.max_context_tokens)),
            !provider->capabilities().is_local
                && provider->prompt_cache_profile(request.model).remote(),
            static_cast<std::size_t>(std::max(0, request.max_tokens.value_or(0))))) {
        auto edited = SemanticHistoryEditor::edit(std::move(request.messages));
        if (edited.superseded_results > 0) {
            core::logging::debug(
                "[Agent] Semantic context edit removed {} chars from {} superseded tool results",
                edited.characters_removed,
                edited.superseded_results);
        }
        request.messages = std::move(edited.messages);
    }
    if (provider->capabilities().supports_tool_calls) {
        request.tools = skill_manager_.get_all_tools(session_context_snapshot().transport);
        // The turn's advisor, in the shape its host runs it. A tool it adds
        // goes through the turn's tool filter like every other.
        advisor_.declare(request, advisor);
        std::erase_if(request.tools, [&](const core::llm::Tool& tool) {
            return !tool_is_allowed_for_turn(tool.function.name, turn_callbacks)
                || (turn_state->memory_disabled_for_turn
                    && tool.function.name == core::tools::names::kMemory);
        });
        if (tool_is_allowed_for_turn(SubagentOrchestrator::kTaskToolName, turn_callbacks)) {
            request.tools.push_back(orchestrator_.task_tool_definition(
                step_session_context.workspace_view().ordered_roots()));
        }
        if (tool_is_allowed_for_turn(core::tools::names::kWriteTodos, turn_callbacks)) {
            request.tools.push_back(core::llm::Tool{
                .function = todo_tool_.get_definition(),
            });
        }
        if (tool_is_allowed_for_turn(core::tools::names::kReadToolResult, turn_callbacks)) {
            request.tools.push_back(core::llm::Tool{
                .function = read_tool_result_tool_.get_definition(),
            });
        }
        if (tool_is_allowed_for_turn(core::tools::names::kReview, turn_callbacks)) {
            request.tools.push_back(core::llm::Tool{
                .function = core::tools::review_tool_definition(),
            });
        }
        if (turn_state->plan_handoff
            && tool_is_allowed_for_turn(core::tools::names::kExitPlanMode, turn_callbacks)
            && tool_is_allowed_for_turn(core::tools::names::kEnterPlanMode, turn_callbacks)) {
            request.tools.push_back(core::llm::Tool{.function = PlanHandoff::exit_definition()});
            request.tools.push_back(core::llm::Tool{.function = PlanHandoff::enter_definition()});
        }
        std::shared_ptr<const core::context::PromptFraming> framing;
        {
            std::lock_guard lock(history_mutex_);
            framing = prompt_framing_;
        }
        // The framing decides which of these its prompt makes sense of.
        const auto harness_tools = framing ? framing->harness_tools() : std::vector<std::string>{};
        for (const auto& name : harness_tools) {
            if (!tool_is_allowed_for_turn(name, turn_callbacks)) continue;
            if (auto definition = resolve_tool_definition(name)) {
                request.tools.push_back(core::llm::Tool{.function = std::move(*definition)});
            }
        }
        // Codex's web.run takes web_search's place where the model was
        // trained on it; turning web_search off turns it off too.
        if (const auto web = framing ? framing->standalone_web_search() : std::nullopt) {
            for (auto& tool : request.tools) {
                if (tool.function.name != core::tools::names::kWebSearch) continue;
                tool.function = core::tools::web_run_definition(turn_state->model, web->literature_search);
            }
        }
    }

    // Messages from here on are this request's alone (ChatRequest::request_local_messages).
    const std::size_t conversation_messages = request.messages.size();
    if (turn_state->memory_disabled_for_turn) {
        request.messages.push_back(core::llm::Message{
            .role = "user",
            .content = "Memory writes failed repeatedly and memory is unavailable for the rest of this turn. "
                       "Continue the user's task using other tools if needed. Do not claim that a failed "
                       "memory update was saved; if the user explicitly requested it, report the failure.",
            .synthetic = true,
        });
    }

    auto budget_notice = turn_callbacks.reserve_final_step
        ? step_budget::notice(turn_state->steps_taken, turn_state->max_steps,
                              turn_callbacks.final_step_instruction)
        : std::nullopt;
    const bool final_handoff = budget_notice && budget_notice->final_handoff;
    if (budget_notice) {
        request.messages.push_back(core::llm::Message{
            .role = "user", .content = std::move(budget_notice->text), .synthetic = true});
        if (final_handoff && turn_callbacks.on_step_budget_event) {
            turn_callbacks.on_step_budget_event(StepBudgetEvent::Handoff);
        }
    }
    request.request_local_messages = request.messages.size() - conversation_messages;

    if (turn_callbacks.on_step_begin) {
        turn_callbacks.on_step_begin();
    }

    // In PLAN/RESEARCH mode strip write-destructive tools, and the handoff to a
    // model that would use them.
    if (is_read_only_mode(agent_mode_from_string(mode_snapshot))) {
      std::erase_if(request.tools, [](const core::llm::Tool &t) {
        return is_withheld_when_read_only(t.function.name);
      });
    }
    // After every filter, so select_tools lists only tools this request may offer.
    core::tools::offer_deferred_tools(
        request,
        tool_is_allowed_for_turn(core::tools::names::kSelectTools, turn_callbacks),
        static_cast<std::size_t>(std::max(0, context_before_edit.max_context_tokens)));
    // The final handoff keeps the tools earlier steps offered, so the prompt
    // cache still holds, and rejects any call it makes instead.
    if (final_handoff) turn_callbacks.allow_tool_calls = false;
    if (!record_tool_declarations(turn_state, request, request_history_size, provider)) {
        done_callback();
        return;
    }

    {
        std::lock_guard lock(history_mutex_);
        // A final step that withholds tools does not take back what earlier
        // steps offered.
        if (!request.tools.empty()) {
            offered_tool_names_.clear();
            for (const auto& tool : request.tools) offered_tool_names_.push_back(tool.function.name);
        }
        if (execution_journal_) {
            core::llm::ChatRequest context;
            context.model = request.model;
            context.effort = request.effort;
            context.max_tokens = request.max_tokens;
            for (const auto& message : request.messages)
                if (message.role == "system") context.messages.push_back(message);
            const bool new_session = journal_context_session_id_ != session_context_.session_id;
            // The system prompt changes far more often than the tool list,
            // so a record repeats the tools only when they changed.
            auto system = core::llm::Serializer::serialize(context);
            core::llm::ChatRequest tools_only;
            tools_only.tools = request.tools;
            auto tools = core::llm::Serializer::serialize(tools_only);
            // Which part of the prompt changed since the last request: the
            // evidence a prompt-cache miss is traced with.
            auto current = fingerprint(request, tools);
            const bool tools_changed = new_session || tools != journal_request_tools_;
            if (tools_changed || system != journal_request_context_) {
                std::string record;
                if (tools_changed) {
                    context.tools = request.tools;
                    record = core::llm::Serializer::serialize(context);
                } else {
                    record = system;
                    core::session::ExecutionJournal::add_member(record, R"("tools_unchanged":true)");
                }
                journal_unlocked("request_context", record);
                journal_request_context_ = std::move(system);
                journal_request_tools_ = std::move(tools);
                journal_context_session_id_ = session_context_.session_id;
            }
            journal_unlocked("request_prefix",
                             describe_prefix_change(
                                 new_session || !journal_request_fingerprint_
                                     ? nullptr : &*journal_request_fingerprint_,
                                 current));
            journal_request_fingerprint_ = std::move(current);
        }
    }

    // Shared so a provider whose cache a replay renews can keep the exact
    // request for refresh_prompt_cache_async without another copy.
    const auto shared_request =
        std::make_shared<const core::llm::ChatRequest>(std::move(request));
    // This request reads the cache itself, so the turn stops waiting.
    turn_cache_keeper().wait_ended();
    const auto request_started_at = std::chrono::system_clock::now();
    auto assistant_response   = std::make_shared<std::string>();
    auto tool_calls_accum     = std::make_shared<std::vector<core::llm::ToolCall>>();
    auto tool_cost_attribution =
        std::make_shared<std::vector<std::pair<int32_t, int64_t>>>();
    auto reasoning_accum      = std::make_shared<std::string>();
    auto reasoning_protocol_accum = std::make_shared<std::string>();
    auto continuation_accum   =
        std::make_shared<std::vector<core::llm::ContinuationItem>>();
    auto already_stopped      = std::make_shared<std::atomic<bool>>(false);
    // A turn continuation — output-limit recovery, or a completion hook that
    // asks to keep going — must not start while provider->stream_response() is
    // still on the stack. A provider is entitled to hold its own locks across
    // the callback (llama.cpp serializes inference with inference_mutex_), so
    // re-entering stream_response() from inside it self-deadlocks on whichever
    // lock the provider happens to be holding. A continuation requested during
    // the call is parked and run once the call returns; one requested after it
    // (a provider that finishes asynchronously) runs straight away, as nothing
    // is left on this stack to wait for.
    struct ContinuationSlot {
        std::mutex mutex;
        bool stream_returned = false;
        std::function<void()> pending;

        void run_or_park(std::function<void()> continuation) {
            {
                std::lock_guard lock(mutex);
                if (!stream_returned) {
                    pending = std::move(continuation);
                    return;
                }
            }
            continuation();
        }

        void release() {
            std::function<void()> continuation;
            {
                std::lock_guard lock(mutex);
                stream_returned = true;
                continuation = std::move(pending);
            }
            if (continuation) continuation();
        }
    };
    auto pending_continuation = std::make_shared<ContinuationSlot>();
    // Set when the loop guard cut the reply; the final handler goes on from
    // before the loop.
    auto reply_loop = std::make_shared<std::optional<core::llm::ReplyLoopTrip>>();

    auto on_stream_chunk =
        [self, provider, assistant_response, tool_calls_accum, reasoning_accum,
         reasoning_protocol_accum,
         continuation_accum, reply_loop,
         tool_cost_attribution, text_callback, tool_callback, done_callback, turn_callbacks,
         already_stopped, turn_state,
         step_session_context, provider_name_snapshot,
         shared_request, request_started_at, request_history_size, pending_continuation,
         request_measurement](
             const core::llm::StreamChunk& chunk) {

        if (already_stopped->load(std::memory_order_acquire)) {
            return;
        }
        if (!self->is_turn_current(turn_state)) {
            if (!already_stopped->exchange(true, std::memory_order_acq_rel)) {
                done_callback();
            }
            return;
        }

        auto finish_stopped_turn = [&]() {
            if (already_stopped->exchange(true, std::memory_order_acq_rel)) {
                return;
            }
            if (!assistant_response->empty() || !reasoning_accum->empty()
                || !continuation_accum->empty()) {
                core::llm::Message stopped_msg;
                stopped_msg.role = "assistant";
                stopped_msg.content = *assistant_response;
                stopped_msg.reasoning_content = *reasoning_accum;
                stopped_msg.reasoning_protocol = *reasoning_protocol_accum;
                stopped_msg.continuation_items = *continuation_accum;
                self->apply_to_history_if_turn_current(
                    turn_state,
                    [&](std::vector<core::llm::Message>& history) {
                        history.push_back(std::move(stopped_msg));
                    });
            }
            text_callback("\n\n[Generation stopped by user]\n");
            done_callback();
        };

        // Check before processing final chunks too: some transports abort the
        // stream by emitting only a final marker after cancellation.
        if (self->is_stop_requested()) {
            finish_stopped_turn();
            return;
        }

        if (chunk.reset_attempt) {
            {
                std::lock_guard lock(self->history_mutex_);
                if (self->execution_journal_) {
                    auto payload = core::session::ExecutionJournal::message_payload(
                        core::llm::Message{.role = "assistant", .content = *assistant_response,
                            .tool_calls = *tool_calls_accum, .reasoning_content = *reasoning_accum});
                    // Why the attempt restarts (the HTTP status, a cut stream,
                    // a timeout): without it a retry is invisible afterwards.
                    if (!chunk.content.empty()) {
                        core::session::ExecutionJournal::add_member(
                            payload, std::format(R"("reason":"{}")", core::utils::escape_json_string(chunk.content)));
                    }
                    self->journal_unlocked("attempt_reset", payload);
                }
            }
            assistant_response->clear();
            reasoning_accum->clear();
            reasoning_protocol_accum->clear();
            tool_calls_accum->clear();
            continuation_accum->clear();
            if (turn_callbacks.on_attempt_reset) {
                turn_callbacks.on_attempt_reset();
            }
            if (!chunk.content.empty()) {
                if (turn_callbacks.on_status_log) {
                    turn_callbacks.on_status_log(
                        std::format("\n{}\n", chunk.content));
                } else {
                    text_callback(std::format("\n{}\n", chunk.content));
                }
            }
            return;
        }

        // The provider refused the request as larger than its context
        // window, before any output. Compacting the conversation is what
        // fixes that, so the turn compacts once and sends again instead of
        // ending on the error, as MiniMax Code does. Nothing of the refused
        // attempt is kept unless the turn ends on it.
        if (chunk.is_final && chunk.is_error && chunk.context_overflow
            && assistant_response->empty() && reasoning_accum->empty()
            && tool_calls_accum->empty()
            && turn_state->context_overflow_recovery_count < kMaxContextOverflowRecoveryLimit
            && !already_stopped->exchange(true, std::memory_order_acq_rel)) {
            ++turn_state->context_overflow_recovery_count;
            self->session_stats_registry_->record_api_call(step_session_context.session_id, false);
            const std::string status = std::format(
                "\n[{} refused the request as larger than its context window; compacting the "
                "conversation and sending it again.]\n",
                provider_notice_subject(provider_name_snapshot));
            if (turn_callbacks.on_status_log) {
                turn_callbacks.on_status_log(status);
            } else {
                text_callback(status);
            }
            // The turn ends on the refusal, as it would have without the
            // recovery, when the history cannot be compacted.
            auto end_on_refusal = [self, text_callback, done_callback, turn_state,
                                   error = chunk.content] {
                text_callback(error);
                self->turn_failed_.store(true, std::memory_order_release);
                static_cast<void>(self->apply_to_history_if_turn_current(
                    turn_state,
                    [&](std::vector<core::llm::Message>& history) {
                        history.push_back({"assistant", error, "", "", {}});
                    }));
                done_callback();
            };
            pending_continuation->run_or_park([self, text_callback, tool_callback, done_callback,
                                               turn_callbacks, turn_state, end_on_refusal] {
                // The conversation may have moved on while this waited.
                if (!self->is_turn_current(turn_state) || self->is_stop_requested()) {
                    done_callback();
                    return;
                }
                if (!self->compact_then_step(CompactionTrigger::Now, text_callback, tool_callback,
                                             done_callback, turn_callbacks, turn_state,
                                             end_on_refusal)) {
                    end_on_refusal();
                }
            });
            return;
        }

        // Accumulate actual response content
        if (!chunk.content.empty() && !chunk.transport_cut) {
            // A transport notice is not the answer: the turn continues from
            // what arrived, so the notice never becomes part of it. When the
            // turn cannot continue, the final handler shows it.
            *assistant_response += chunk.content;
            text_callback(chunk.content);
        }
        
        // Accumulate provider reasoning separately from visible answer text.
        // Protocol provenance controls whether it may be replayed upstream.
        if (!chunk.reasoning_content.empty()) {
            core::logging::debug("[Agent] Accumulating reasoning_content: '{}'", chunk.reasoning_content.substr(0, 50));
            *reasoning_accum += chunk.reasoning_content;
            if (reasoning_protocol_accum->empty()) {
                *reasoning_protocol_accum = chunk.reasoning_protocol;
            } else if (!chunk.reasoning_protocol.empty()
                       && *reasoning_protocol_accum != chunk.reasoning_protocol) {
                // A single assistant response must come from one wire protocol.
                // If a custom transport violates that invariant, retain the
                // reasoning for display but disable upstream replay.
                *reasoning_protocol_accum = "mixed";
            }
            if (turn_callbacks.on_reasoning) {
                turn_callbacks.on_reasoning(chunk.reasoning_content);
            }
        }
        continuation_accum->insert(
            continuation_accum->end(),
            chunk.continuation_items.begin(),
            chunk.continuation_items.end());

        // A provider-side advisor reported what it did. The event says what
        // happened; the UI decides how to show it.
        if (chunk.advisor_event) {
            // A refusal is the provider declining to run the advisor at all.
            // The conversation keeps going without one.
            if (chunk.advisor_event->state == core::llm::AdvisorCallState::Refused) {
                self->advisor_.provider_refused();
            }
            if (turn_callbacks.on_advisor_event) {
                turn_callbacks.on_advisor_event(*chunk.advisor_event);
            }
        }

        // Accumulate streamed tool-call fragments (OpenAI-style delta streaming)
        for (const auto& t : chunk.tools) {
            core::llm::merge_tool_call_fragment(*tool_calls_accum, t);
        }

        if (!chunk.is_final) return;
        // A transport must have exactly one terminal event. Some cancellation
        // and retry paths can race a final marker with an error marker; only
        // the first one may persist history or launch tools.
        if (already_stopped->exchange(true, std::memory_order_acq_rel)) {
            return;
        }

        // ── Final chunk ──────────────────────────────────────────────────
        // Record API call outcome (is_error is true for HTTP 4XX/5XX or connection errors)
        self->session_stats_registry_->record_api_call(
            step_session_context.session_id,
            !chunk.is_error);
        if (chunk.is_error && !chunk.transport_cut) {
            self->turn_failed_.store(true, std::memory_order_release);
        }
        if (chunk.authentication_recovery.has_value()
            && turn_callbacks.on_authentication_required) {
            turn_callbacks.on_authentication_required(
                *chunk.authentication_recovery);
        }

        // Record token usage in the ledger and session stats.
        {
            auto usage = provider->get_last_usage();
            std::string model = provider->get_last_model();
            const bool should_estimate_cost = provider->should_estimate_cost();
            if (model.empty()) {
                model = turn_state->model;
            }
            const std::string ledger_actor = turn_callbacks.ledger_actor.empty()
                ? std::string("agent")
                : turn_callbacks.ledger_actor;
            if (usage.has_data()) {
                self->budget_tracker_->record_event({
                    .kind = core::budget::TokenLedgerEventKind::Actual,
                    .source = ledger_actor.starts_with("subagent:")
                        ? core::budget::TokenLedgerSource::Subagent
                        : core::budget::TokenLedgerSource::ModelCall,
                    .session_id = step_session_context.session_id,
                    .actor = ledger_actor,
                    .model = model,
                    .usage = usage,
                    .should_estimate_cost = should_estimate_cost,
                    .billable = should_estimate_cost,
                });
            }
            {
                std::lock_guard lock(self->history_mutex_);
                if (self->execution_journal_) {
                    core::utils::JsonWriter event;
                    {
                        auto object = event.object();
                        event.kv_str("provider", provider_name_snapshot).comma();
                        event.kv_str("model", model).comma();
                        if (!shared_request->effort.empty()) {
                            event.kv_str("effort", shared_request->effort).comma();
                        }
                        write_token_usage(event, usage);
                        event.comma();
                        event.kv_bool("failed", chunk.is_error).comma();
                        event.kv_str("stop_reason", chunk.stop_reason).comma();
                        // Why the provider left the turn open, when it did.
                        if (const auto open = open_turn_name(chunk.open_turn); !open.empty()) {
                            event.kv_str("open_turn", open).comma();
                        }
                        event.kv_bool("incomplete_tool_call", chunk.incomplete_tool_call).comma();
                        event.kv_bool("cost_estimated", should_estimate_cost).comma();
                        event.kv_num("cost_micro_usd", core::budget::estimate_cost_micro_usd(usage, model, should_estimate_cost));
                    }
                    self->journal_unlocked("usage", event.view());
                }
            }
            self->session_stats_registry_->record_turn(
                step_session_context.session_id,
                model,
                usage,
                should_estimate_cost);

            if (!tool_calls_accum->empty()) {
                const std::size_t count = tool_calls_accum->size();
                const int64_t completion_cost_micro =
                    core::session::SessionStats::estimate_completion_cost_micro_usd(
                        model, usage.completion_tokens, should_estimate_cost);
                tool_cost_attribution->assign(count, {});
                for (std::size_t i = 0; i < count; ++i) {
                    (*tool_cost_attribution)[i] = {
                        core::session::SessionStats::split_integer_share<int32_t>(
                            usage.completion_tokens, count, i),
                        core::session::SessionStats::split_integer_share<int64_t>(
                            completion_cost_micro, count, i),
                    };
                }
            }

            core::context::ContextWindowSnapshot context_window;
            {
                std::lock_guard lock(self->history_mutex_);
                if (!chunk.is_error && usage.prompt_tokens > 0 && provider) {
                    auto measurement = request_measurement;
                    measurement.prompt_tokens = static_cast<std::size_t>(usage.prompt_tokens);
                    self->record_prompt_measurement_unlocked(
                        provider->context_key(turn_state->model), measurement);
                }
                // Calibrated by the usage just recorded: an estimate can
                // still be far from what the provider counts.
                context_window = core::context::ContextWindowTracker::snapshot(
                    self->history_,
                    provider,
                    turn_state->model,
                    &self->context_calibration_);
                self->efficiency_controller_.record_turn({
                    .prompt_tokens = usage.prompt_tokens,
                    .completion_tokens = usage.completion_tokens,
                    .estimated_history_tokens =
                        context_window.estimated_context_tokens,
                    .max_context_tokens = context_window.max_context_tokens,
                    .provider_is_local = provider ? provider->capabilities().is_local : false,
                    // A cache hit proves it for models the registry lacks.
                    .provider_supports_prompt_caching = usage.cached_prompt_tokens > 0
                        || (!model.empty() && core::llm::ModelRegistry::instance().supports(
                            model,
                            core::llm::ModelCapability::PromptCaching)),
                });
            }
            if (!chunk.is_error) {
                self->record_prompt_cache_exchange(PromptCacheTracker::Exchange{
                    .provider = provider,
                    .provider_name = provider_name_snapshot,
                    .model = turn_state->model,
                    .started_at = request_started_at,
                    .request = shared_request,
                    .usage = usage,
                    .history_size = request_history_size,
                });
                // Until the next request the turn waits on its tools, a
                // subagent or the user, while this cache ages.
                if (shared_request->prompt_cache_scope == core::llm::PromptCacheScope::Conversation
                    && !self->is_stop_requested()) {
                    self->turn_cache_keeper().wait_began(turn_callbacks.on_status_log);
                }
            }
        }

        // Tool-call fragments may omit their id or name while streaming. Once
        // the terminal event arrives, assign missing ids and discard calls
        // which still lack a name before they can enter replay history.
        // Otherwise a later provider switch could turn them into an invalid
        // wire-level tool-use block.
        if (!chunk.is_error && !self->is_stop_requested()) {
            const auto normalization = core::llm::normalize_completed_tool_calls(
                *tool_calls_accum,
                [] { return "call_" + core::utils::random_uuid_v4(); });
            if (normalization.discarded_calls > 0) {
                core::logging::warn(
                    "Discarded {} completed tool call(s) without a replayable id and name from provider '{}'",
                    normalization.discarded_calls,
                    provider_name_snapshot);
            }
        }

        // Persist the assistant message (with validated accumulated tool calls)
        core::llm::Message asst_msg;
        asst_msg.role               = "assistant";
        asst_msg.content            = *assistant_response;
        // A stopped or failed attempt cannot commit provisional tool calls or
        // opaque continuation state. Replaying either would make the next turn
        // depend on a model response that never completed successfully.
        const bool discard_uncommitted_state =
            self->is_stop_requested() || chunk.is_error;
        asst_msg.tool_calls         = discard_uncommitted_state
            ? std::vector<core::llm::ToolCall>{}
            : *tool_calls_accum;
        asst_msg.reasoning_content  = *reasoning_accum;
        asst_msg.reasoning_protocol = *reasoning_protocol_accum;
        asst_msg.continuation_items = discard_uncommitted_state
            ? std::vector<core::llm::ContinuationItem>{}
            : *continuation_accum;

        // A provider-side advisor call can pause the turn: the provider
        // finishes it when the same turn is sent again. The assistant turn
        // keeps the pending call, and its (possibly empty) text stays empty so
        // the turn replays verbatim. No user message is added.
        const auto advisor_support = turn_state->provider
            ? turn_state->provider->advisor_support()
            : nullptr;
        if (!chunk.is_error
            && chunk.server_tool_pending
            && shared_request->advisor.has_value()
            && advisor_support
            && advisor_support->can_pause_turn()
            && turn_state->advisor_resumes < kMaxAdvisorResumes) {
            ++turn_state->advisor_resumes;
            if (!self->apply_to_history_if_turn_current(
                    turn_state,
                    [&](std::vector<core::llm::Message>& history) {
                        history.push_back(asst_msg);
                    })) {
                done_callback();
                return;
            }
            pending_continuation->run_or_park([self, text_callback, tool_callback, done_callback,
                                               turn_callbacks, turn_state] {
                self->step(text_callback, tool_callback, done_callback, turn_callbacks, turn_state);
            });
            return;
        }

        // Resume a turn whose answer was cut short: the partial answer stays
        // in the history, the model is asked to continue from it (unless
        // @p prompt is empty: then the request is simply sent again), and the
        // turn carries on with a fresh request.
        const auto resume_after_cut = [&](std::string status,
                                          std::string_view prompt,
                                          const std::optional<core::llm::ContinuationItem>&
                                              native_prompt = std::nullopt) {
            if (turn_callbacks.on_status_log) {
                turn_callbacks.on_status_log(status);
            } else {
                text_callback(status);
            }

            if (!self->apply_to_history_if_turn_current(
                    turn_state,
                    [&](std::vector<core::llm::Message>& history) {
                        if (!asst_msg.content.empty()
                            || !asst_msg.reasoning_content.empty()
                            || !asst_msg.continuation_items.empty()) {
                            history.push_back(asst_msg);
                        }
                        if (prompt.empty()) return;
                        core::llm::Message ask{
                            .role = "user",
                            .content = std::string(prompt),
                            .synthetic = true,
                        };
                        // The provider's own form of the prompt, which only
                        // the model that asked for it reads.
                        if (native_prompt) ask.continuation_items.push_back(*native_prompt);
                        history.push_back(std::move(ask));
                    })) {
                done_callback();
                return;
            }

            pending_continuation->run_or_park([self, text_callback, tool_callback, done_callback,
                                               turn_callbacks, turn_state] {
                self->take_next_step(text_callback, tool_callback, done_callback, turn_callbacks, turn_state);
            });
        };

        if (!chunk.is_error
            && asst_msg.tool_calls.empty()
            && should_recover_truncated_turn(chunk.stop_reason, chunk.incomplete_tool_call)
            && turn_state->max_output_recovery_count < kMaxOutputRecoveryLimit
            && !self->is_stop_requested()) {
            ++turn_state->max_output_recovery_count;

            resume_after_cut(
                std::format(
                    "\n[{} hit an output limit; continuing automatically ({}/{}).]\n",
                    provider_notice_subject(provider_name_snapshot),
                    turn_state->max_output_recovery_count,
                    kMaxOutputRecoveryLimit),
                asst_msg.content.empty() && !chunk.incomplete_tool_call
                    ? kMaxOutputReasoningRecoveryPrompt
                    : kMaxOutputRecoveryPrompt);
            return;
        }

        // The provider itself saw the reply repeat and cut it, before the
        // local loop guard did.
        if (!chunk.is_error
            && chunk.stop_reason == kRepetitionStopReason
            && asst_msg.tool_calls.empty()
            && turn_state->reply_loop_recovery_count < kMaxReplyLoopRecoveryLimit
            && !self->is_stop_requested()) {
            ++turn_state->reply_loop_recovery_count;
            resume_after_cut(
                std::format("\n[{} cut its reply for repeating itself; continuing ({}/{}).]\n",
                            provider_notice_subject(provider_name_snapshot),
                            turn_state->reply_loop_recovery_count, kMaxReplyLoopRecoveryLimit),
                kReplyLoopRecoveryPrompt);
            return;
        }

        // The stream was lost after the answer had started. What arrived is a
        // prefix of what the model was writing, so the turn is continued from
        // it: the partial answer stays on screen and the model is asked to
        // resume instead of starting over. A cut that had a tool call in
        // flight is excluded — the model was deciding to call a tool, and a
        // user turn in the middle of that is a sequence providers reject.
        if (chunk.transport_cut
            && tool_calls_accum->empty()
            && !asst_msg.content.empty()
            && turn_state->transport_cut_recovery_count < kMaxTransportCutRecoveryLimit
            && !self->is_stop_requested()) {
            ++turn_state->transport_cut_recovery_count;

            resume_after_cut(
                std::format(
                    "\n[{} lost the connection before the answer finished; continuing automatically ({}/{}).]\n",
                    provider_notice_subject(provider_name_snapshot),
                    turn_state->transport_cut_recovery_count,
                    kMaxTransportCutRecoveryLimit),
                kTransportCutRecoveryPrompt);
            return;
        }

        // The reply fell into a loop and was cut. What came before the loop
        // stays and the model is asked to act on it now, as oh-my-pi's
        // thinking-loop guard does; a turn that keeps looping ends.
        if (const auto trip = *reply_loop; trip.has_value() && !self->is_stop_requested()) {
            const std::string subject = provider_notice_subject(provider_name_snapshot);
            if (turn_state->reply_loop_recovery_count < kMaxReplyLoopRecoveryLimit) {
                ++turn_state->reply_loop_recovery_count;
                resume_after_cut(
                    std::format("\n[{}: {}. Continuing from before the loop ({}/{}).]\n",
                                subject, core::llm::reply_loop_description(*trip),
                                turn_state->reply_loop_recovery_count, kMaxReplyLoopRecoveryLimit),
                    kReplyLoopRecoveryPrompt);
                return;
            }
            const std::string notice = "\n[" + core::llm::reply_loop_message(*trip) + "]\n";
            asst_msg.content += notice;
            text_callback(notice);
            self->turn_failed_.store(true, std::memory_order_release);
            static_cast<void>(self->apply_to_history_if_turn_current(
                turn_state,
                [&](std::vector<core::llm::Message>& history) {
                    history.push_back(asst_msg);
                }));
            done_callback();
            return;
        }

        // The provider left the turn open: the model paused before finishing,
        // the server interrupted it, or a content filter blocked the answer.
        // The turn goes on from what arrived instead of ending on a partial
        // answer, with whatever the provider asks the model to hear first.
        // Calls in flight run through the tool path, which also continues it.
        if (!chunk.is_error
            && chunk.open_turn != core::llm::OpenTurn::None
            && asst_msg.tool_calls.empty()
            && !self->is_stop_requested()) {
            const auto recovery = open_turn_recovery(chunk.open_turn);
            int& recoveries = chunk.open_turn == core::llm::OpenTurn::ContentFiltered
                ? turn_state->content_filter_retry_count
                : turn_state->turn_continuation_count;
            const std::string subject = provider_notice_subject(provider_name_snapshot);
            if (recoveries < recovery.limit) {
                ++recoveries;
                resume_after_cut(
                    std::format("\n[{} {}; {} ({}/{}).]\n",
                                subject, recovery.what_happened, recovery.next_action,
                                recoveries, recovery.limit),
                    chunk.open_turn_guidance,
                    chunk.open_turn_guidance_item);
                return;
            }
            const std::string notice = std::format(
                "\n[{} {}, and the automatic continuation limit was reached. "
                "Send a message to continue.]",
                subject, recovery.what_happened);
            asst_msg.content += notice;
            text_callback(notice);
        }

        // The reply ended with no answer and no tool call while nothing says
        // why (a refusal, a paused server tool or a cut are handled above).
        // Asked again instead of ending the turn on nothing, as oh-my-pi does.
        if (!chunk.is_error
            && asst_msg.tool_calls.empty()
            && core::utils::str::trim_ascii_view(asst_msg.content).empty()
            && !should_recover_truncated_turn(chunk.stop_reason, chunk.incomplete_tool_call)
            && chunk.stop_reason != kRepetitionStopReason
            && chunk.stop_reason != "refusal"
            && !chunk.server_tool_pending
            && chunk.open_turn == core::llm::OpenTurn::None
            && turn_state->empty_stop_retry_count < kMaxEmptyStopRetryLimit
            && !self->is_stop_requested()) {
            ++turn_state->empty_stop_retry_count;
            resume_after_cut(
                std::format(
                    "\n[{} ended its reply without an answer or a tool call; asking it to continue ({}/{}).]\n",
                    provider_notice_subject(provider_name_snapshot),
                    turn_state->empty_stop_retry_count,
                    kMaxEmptyStopRetryLimit),
                kEmptyStopRetryPrompt);
            return;
        }

        if (chunk.is_error && chunk.transport_cut) {
            // The cut could not be continued from here — a tool call was in
            // flight, or the turn ran out of recoveries. The answer is what
            // arrived, and the notice says so.
            asst_msg.content += chunk.content;
            text_callback(chunk.content);
            self->turn_failed_.store(true, std::memory_order_release);
        }

        if (!chunk.is_error && asst_msg.tool_calls.empty()) {
            if (asst_msg.content.empty()) {
                asst_msg.content = empty_response_notice(
                    chunk.stop_reason,
                    chunk.incomplete_tool_call,
                    chunk.server_tool_pending,
                    provider_name_snapshot);
                text_callback(asst_msg.content);
            } else if (const std::string notice = truncation_notice(
                           chunk.stop_reason,
                           chunk.incomplete_tool_call,
                           provider_name_snapshot);
                       !notice.empty()) {
                asst_msg.content += notice;
                text_callback(notice);
            }
        }

        core::logging::debug("[Agent] Persisting assistant message: content_len={}, reasoning_len={}, tool_calls_count={}", 
                            asst_msg.content.size(), asst_msg.reasoning_content.size(), asst_msg.tool_calls.size());
        const bool should_persist_assistant =
            !self->is_stop_requested()
            || !asst_msg.content.empty()
            || !asst_msg.tool_calls.empty();
        if (should_persist_assistant
            && !self->apply_to_history_if_turn_current(
                turn_state,
                [&](std::vector<core::llm::Message>& history) {
                    history.push_back(asst_msg);
                })) {
            done_callback();
            return;
        }

        // Check if we were stopped - if so, don't proceed to tool execution
        if (self->is_stop_requested()) {
            done_callback();
            return;
        }

        if (chunk.is_error) {
            done_callback();
            return;
        }

        if (tool_calls_accum->empty()) {
          const auto continue_with = [&](std::string_view status,
                                         std::string message) {
            const std::string rendered_status =
                std::format("\n[{}]\n", status);
            if (turn_callbacks.on_status_log) {
              turn_callbacks.on_status_log(rendered_status);
            } else {
              text_callback(rendered_status);
            }
            if (!self->apply_to_history_if_turn_current(
                    turn_state,
                    [&](std::vector<core::llm::Message> &history) {
                      history.push_back(core::llm::Message{
                          .role = "user",
                          .content = std::move(message),
                          .synthetic = true,
                      });
                    })) {
              done_callback();
              return;
            }
            pending_continuation->run_or_park([self, text_callback, tool_callback, done_callback,
                                               turn_callbacks, turn_state] {
                self->take_next_step(text_callback, tool_callback, done_callback,
                                     turn_callbacks, turn_state);
            });
          };
          const auto fail_with = [&](std::string message) {
            const std::string warning = std::format("\n\n[{}]", message);
            self->turn_failed_.store(true, std::memory_order_release);
            text_callback(warning);
            static_cast<void>(self->apply_to_history_if_turn_current(
                turn_state, [&](std::vector<core::llm::Message> &history) {
                  history.push_back(core::llm::Message{
                      .role = "assistant",
                      .content = warning,
                      .synthetic = true,
                  });
                }));
          };

          // A message the user sent during the turn is answered before the
          // turn is judged complete.
          const auto take_another_step = [&] {
            pending_continuation->run_or_park([self, text_callback, tool_callback, done_callback,
                                               turn_callbacks, turn_state] {
                self->take_next_step(text_callback, tool_callback, done_callback,
                                     turn_callbacks, turn_state);
            });
          };
          if (self->steering_pending()) {
            take_another_step();
            return;
          }

          // The reply said what it would do next and ended there. Asked to
          // go on (oh-my-pi's unexpected-stop retry) while it has tools.
          if (!shared_request->tools.empty()
              && turn_state->unexpected_stop_retry_count < kMaxUnexpectedStopRetryLimit
              && announces_next_action(asst_msg.content)) {
            ++turn_state->unexpected_stop_retry_count;
            continue_with(
                std::format("{} announced its next step and stopped; asking it to go on ({}/{})",
                            provider_notice_subject(provider_name_snapshot),
                            turn_state->unexpected_stop_retry_count,
                            kMaxUnexpectedStopRetryLimit),
                std::string(kUnexpectedStopRetryPrompt));
            return;
          }

          const bool mutation_observed = turn_state->auto_turn &&
              self->auto_turn_coordinator_.mutation_observed(
                  *turn_state->auto_turn);
          const auto context = self->session_context_snapshot();
          const auto run_completion_hooks = [&]() {
            return core::hooks::evaluate_completion(
                build_stop_hook_payload(
                    asst_msg, self->get_mode(), mutation_observed),
                context, turn_state->completion_hooks, {}, turn_state->change_tracker);
          };

          if (turn_state->auto_turn &&
              self->auto_turn_coordinator_.decision(*turn_state->auto_turn).boost &&
              turn_callbacks.on_status_log)
            turn_callbacks.on_status_log("\n[BOOST · checking evidence and independent verification]\n");
          const auto completion = turn_state->auto_turn
              ? self->auto_turn_coordinator_.evaluate_completion(
                    *turn_state->auto_turn,
                    asst_msg.content,
                    context.workspace_view().primary(),
                    run_completion_hooks,
                    [self, turn_callbacks](std::string_view recipe_id,
                                           const std::filesystem::path &root)
                        -> std::expected<core::verification::Receipt, std::string> {
                      if (!tool_is_allowed_for_turn(core::tools::names::kRunVerification, turn_callbacks))
                        return std::unexpected("Verification is excluded by this turn's tool allowlist.");
                      return self->run_verification_recipe(recipe_id, root);
                    })
              : run_completion_hooks();
          if (!completion.status.empty() &&
              completion.action ==
                  core::session::TurnCompletionAction::Complete &&
              turn_callbacks.on_status_log) {
            turn_callbacks.on_status_log(
                std::format("\n[{}]\n", completion.status));
          }
          if (completion.action ==
              core::session::TurnCompletionAction::Continue) {
            turn_state->prompt_plan.reset();
            continue_with(completion.status, completion.message);
            return;
          }
          if (completion.action ==
              core::session::TurnCompletionAction::Fail) {
            fail_with(completion.message);
            done_callback();
            return;
          }
          // Pure text response — we're done, unless a message arrived while
          // completion was judged.
          if (self->steering_pending_or_close()) {
            take_another_step();
            return;
          }
          if (turn_callbacks.on_final_response) turn_callbacks.on_final_response(asst_msg.content);
          if (turn_callbacks.allow_efficiency_rotation) {
            self->run_efficiency_rotation_if_needed(
                turn_callbacks.min_context_utilization_for_rotation);
          }
          if (turn_callbacks.allow_background_memory_review) {
              self->run_memory_background_review(
                  provider ? provider->get_last_rate_limit_info()
                           : core::llm::protocols::RateLimitInfo{},
                  turn_callbacks.on_status_log);
          }
          if (turn_callbacks.allow_background_memory_maintenance) {
              // The user reads the answer: an idle moment to recheck memories.
              auto report = turn_callbacks.on_memory_maintenance;
              self->run_memory_maintenance_async(
                  false, [report](std::string message) {
                      if (report) report("\n[" + message + "]\n");
                  });
          }
          self->check_auto_compact(turn_callbacks.on_status_log
                                       ? turn_callbacks.on_status_log
                                       : text_callback);
          done_callback();
          return;
        }

        // ── Execute tool calls ───────────────────────────────────────────
        std::thread(core::utils::DetachedWorkTracker::track(
            [self, tool_calls_accum, tool_cost_attribution, text_callback,
             tool_callback, done_callback, turn_callbacks, turn_state,
             step_session_context,
             provider_name_snapshot,
             step_request = shared_request]() {
            // Counted because this thread is detached: a tool that never returns
            // must not be able to hang the turn that started it. A caller about to
            // destroy shared state can then wait for it within a bound.
            try {

            // 1. Permission checks (sequential — only one prompt at a time)
            enum class DeniedReason {
                None,
                InvalidArguments,
                BlockedByTurnAllowList,
                ReadOnlyMode,
                Planning,
                MemoryDisabled,
                BlockedByHook,
                UserDenied,
                SkippedAfterEarlierDenial,
            };
            std::vector<bool> approved(tool_calls_accum->size());
            std::vector<bool> read_only_tasks(tool_calls_accum->size(), false);
            std::vector<DeniedReason> denied_reasons(tool_calls_accum->size(), DeniedReason::None);
            std::vector<std::string> hook_denial_reasons(tool_calls_accum->size());
            std::vector<std::string> argument_errors(tool_calls_accum->size());
            // Structured argument-issue bookkeeping for recovery hints.
            std::vector<std::string> argument_parameters(tool_calls_accum->size());
            std::vector<std::string> argument_recovery_hints(tool_calls_accum->size());
            std::vector<bool> replace_invalid_arguments(
                tool_calls_accum->size(), false);
            // Resolved definitions reused by the scheduler pass for recovery
            // bookkeeping (empty where the tool was never found).
            std::vector<std::optional<core::tools::ToolDefinition>> resolved_definitions(
                tool_calls_accum->size());
            std::string permission_mode;
            {
                std::lock_guard lock(self->history_mutex_);
                permission_mode = std::string(to_string(self->current_mode_));
            }
            bool denied_any = false;
            for (size_t i = 0; i < tool_calls_accum->size(); ++i) {
                if (self->is_stop_requested() || !self->is_turn_current(turn_state)) {
                    done_callback();
                    return;
                }
                auto& tc = (*tool_calls_accum)[i];

                // OpenAI-compatible streams may omit a tool-call id on every
                // delta (the model emits arguments first and an id late, or
                // never). An empty tool_call_id is invalid on that wire, so
                // synthesize one before the call is persisted or answered.
                if (tc.id.empty()) {
                    tc.id = "call_" + core::utils::random_uuid_v4();
                }

                // Resolve the contract and settle the argument payload before
                // any gate runs, so the hook, the permission prompt, the
                // transcript and the executor all judge the *same* bytes.
                // Validation cannot deny here: gating must not depend on tool
                // registration, and denial precedence (allow-list, hook, user)
                // is preserved by reporting argument failures further down.
                std::optional<core::tools::schema::ArgumentIssue> argument_issue;
                resolved_definitions[i] = self->resolve_tool_definition(tc.function.name);
                if (resolved_definitions[i].has_value()) {
                    auto normalized = core::tools::schema::validate_arguments(
                        *resolved_definitions[i],
                        tc.function.arguments);
                    if (normalized.has_value()) {
                        tc.function.arguments = std::move(*normalized);
                    } else {
                        argument_issue = std::move(normalized.error());
                        replace_invalid_arguments[i] =
                            argument_issue->code
                                == core::tools::schema::ArgumentIssueCode::InvalidJson
                            || argument_issue->code
                                == core::tools::schema::ArgumentIssueCode::NotAnObject;
                    }
                } else {
                    // An unregistered call cannot be executed. Avoid retaining
                    // malformed arguments in replay history when there is no
                    // schema available to classify them during validation.
                    replace_invalid_arguments[i] =
                        !core::utils::json::is_object(tc.function.arguments);
                }

                self->journal_tool_event(
                    "tool_start", core::llm::Message{.role = "assistant", .tool_calls = {tc}});
                if (turn_callbacks.on_tool_start) {
                    turn_callbacks.on_tool_start(tc);
                }
                if (turn_state->memory_disabled_for_turn
                    && tc.function.name == core::tools::names::kMemory) {
                    approved[i] = false;
                    denied_reasons[i] = DeniedReason::MemoryDisabled;
                    tool_callback(tc.function.name, "[memory unavailable for this turn]");
                    continue;
                }
                // `exec` is not a tool of its own: every call its script makes
                // is gated against this step's offered tools.
                if (!self->is_script_harness_call(tc.function.name)
                    && !tool_is_allowed_for_turn(tc.function.name, turn_callbacks)) {
                    approved[i] = false;
                    denied_reasons[i] = DeniedReason::BlockedByTurnAllowList;
                    tool_callback(tc.function.name, "[blocked by turn tool allow-list]");
                    continue;
                }
                // A conversation that changes mode can still declare the tools
                // the new mode withholds (core/llm/ToolDeclarations.hpp).
                if (is_read_only_mode(agent_mode_from_string(permission_mode))
                    && is_withheld_when_read_only(tc.function.name)) {
                    approved[i] = false;
                    denied_reasons[i] = DeniedReason::ReadOnlyMode;
                    tool_callback(tc.function.name, "[blocked in " + permission_mode + " mode]");
                    continue;
                }
                if (turn_state->plan_handoff
                    && turn_state->plan_handoff->refuses(tc.function.name)
                    && core::llm::find_tool(step_request->tools, core::tools::names::kExitPlanMode)) {
                    approved[i] = false;
                    denied_reasons[i] = DeniedReason::Planning;
                    tool_callback(tc.function.name, "[left to the execution model]");
                    continue;
                }
                if (denied_any) {
                    approved[i] = false;
                    denied_reasons[i] = DeniedReason::SkippedAfterEarlierDenial;
                    tool_callback(tc.function.name, "[skipped after earlier denial]");
                    continue;
                }
                const auto approval = self->approve_tool_call(
                    tc, permission_mode, step_session_context, turn_state->change_tracker);
                if (approval.hook_block) {
                    approved[i] = false;
                    denied_reasons[i] = DeniedReason::BlockedByHook;
                    hook_denial_reasons[i] = *approval.hook_block;
                    denied_any = true;
                    tool_callback(
                        tc.function.name,
                        approval.hook_block->empty()
                            ? "[blocked by PreToolUse hook]"
                            : "[blocked by PreToolUse hook: " + *approval.hook_block + "]");
                    continue;
                }
                read_only_tasks[i] = approval.read_only_task;
                approved[i] = approval.approved;
                if (!approved[i]) {
                    denied_reasons[i] = DeniedReason::UserDenied;
                    denied_any = true;
                    tool_callback(tc.function.name, "[denied by user]");
                    continue;
                }

                // Argument failures are reported only for calls that cleared
                // every approval gate, so an unregistered or mis-shaped call
                // can never pre-empt an allow-list, hook or user denial.
                if (!resolved_definitions[i].has_value()) {
                    approved[i] = false;
                    denied_reasons[i] = DeniedReason::InvalidArguments;
                    argument_errors[i] = "tool not found";
                    tool_callback(tc.function.name, "[invalid tool call: tool not found]");
                    continue;
                }
                if (argument_issue.has_value()) {
                    approved[i] = false;
                    denied_reasons[i] = DeniedReason::InvalidArguments;
                    argument_errors[i] = argument_issue->message;
                    argument_parameters[i] = argument_issue->parameter;
                    if (auto hint = self->note_argument_validation_failure(
                            tc.function.name,
                            *resolved_definitions[i],
                            *argument_issue,
                            tc.function.arguments,
                            *turn_state)) {
                        argument_recovery_hints[i] = std::move(*hint);
                    }
                    tool_callback(
                        tc.function.name,
                        "[invalid tool arguments: " + argument_issue->message + "]");
                    continue;
                }
            }

            if (self->is_stop_requested() || !self->is_turn_current(turn_state)) {
                done_callback();
                return;
            }

            // The assistant message was provisionally persisted before tool
            // validation. Reconcile it now: keep rejected bytes in this live
            // execution for diagnostics, but store a replay-safe transcript
            // and the final synthesized call IDs. The paired tool result below
            // carries the validation error back to the model.
            bool history_reconciled = false;
            if (!self->apply_to_history_if_turn_current(
                    turn_state,
                    [&](std::vector<core::llm::Message>& history) {
                        history_reconciled = reconcile_persisted_tool_calls(
                            history,
                            *tool_calls_accum,
                            replace_invalid_arguments);
                    })) {
                done_callback();
                return;
            }
            if (!history_reconciled) {
                core::logging::error(
                    "Could not reconcile the assistant tool call with the live turn; refusing to continue with an unsafe transcript.");
                self->turn_failed_.store(true, std::memory_order_release);
                done_callback();
                return;
            }

            if (turn_state->auto_turn) {
              std::vector<AutoToolIntent> intents;
              intents.reserve(tool_calls_accum->size());
              for (std::size_t i = 0; i < tool_calls_accum->size(); ++i) {
                const auto &call = (*tool_calls_accum)[i];
                intents.push_back(AutoToolIntent{
                    .name = call.function.name,
                    .arguments = call.function.arguments,
                    .approved = approved[i],
                    .read_only_subagent = read_only_tasks[i],
                    .destructive_hint =
                        resolved_definitions[i].has_value() &&
                        resolved_definitions[i]->annotations.destructive_hint,
                });
              }
              const auto writer =
                  self->auto_turn_coordinator_.prepare_tool_batch(
                      *turn_state->auto_turn,
                      step_session_context.workspace_view().primary(),
                      intents,
                      [self] { return self->is_stop_requested(); });
              if (turn_callbacks.on_status_log) {
                switch (writer) {
                case WorkspaceWriterState::Acquired:
                  turn_callbacks.on_status_log(
                      "\n[AUTO · exclusive repository writer lease "
                      "acquired]\n");
                  break;
                case WorkspaceWriterState::Unavailable:
                  // The batch still runs — the lease is a coordination aid,
                  // not an authorization check — but the user must never be
                  // told exclusion was held when it was not.
                  turn_callbacks.on_status_log(
                      "\n[AUTO · warning: mutating step is running without an "
                      "exclusive repository lease]\n");
                  break;
                case WorkspaceWriterState::NotRequired:
                  break;
                }
              }
            }

            // 2. Execute approved calls through a resource-aware scheduler.
            std::shared_ptr<core::llm::LLMProvider> provider_for_task;
            std::string active_provider_name_for_task;
            std::string active_model_for_task;
            std::string parent_mode_for_task;
            std::shared_ptr<const std::vector<core::llm::Message>> parent_history_for_task;
            std::string parent_summary_for_task;
            // A worker forks the conversation and an advisor reads it, both
            // as it stood before this batch.
            const bool step_delegates = std::ranges::any_of(
                *tool_calls_accum, [](const core::llm::ToolCall& call) {
                    return call.function.name == SubagentOrchestrator::kTaskToolName
                        || call.function.name == core::tools::names::kAdvisor;
                });
            {
                std::lock_guard lock(self->history_mutex_);
                provider_for_task = turn_state->provider;
                active_provider_name_for_task = turn_state->provider_name;
                if (active_provider_name_for_task.empty()) {
                    active_provider_name_for_task = provider_name_snapshot;
                }
                active_model_for_task = turn_state->model;
                parent_mode_for_task =
                    std::string(to_string(self->current_mode_));
                if (step_delegates) {
                    parent_history_for_task =
                        std::make_shared<const std::vector<core::llm::Message>>(self->history_);
                    parent_summary_for_task = self->context_summary_;
                }
            }

            turn_state->deduplicator.begin_step();
            auto dedup_stop_requested = std::make_shared<std::atomic<bool>>(false);
            std::vector<ScheduledToolTask<core::llm::Message>> scheduled_tasks;
            scheduled_tasks.reserve(tool_calls_accum->size());
            std::vector<std::size_t> original_task_index_by_dedup_index;
            original_task_index_by_dedup_index.reserve(tool_calls_accum->size());
            for (size_t i = 0; i < tool_calls_accum->size(); ++i) {
                const auto& tc = (*tool_calls_accum)[i];
                if (!approved[i]) {
                    const bool invalid_arguments =
                        denied_reasons[i] == DeniedReason::InvalidArguments;
                    const bool skipped_after_denial =
                        denied_reasons[i] == DeniedReason::SkippedAfterEarlierDenial;
                    const bool blocked_by_turn_allow_list =
                        denied_reasons[i] == DeniedReason::BlockedByTurnAllowList;
                    const bool memory_disabled = denied_reasons[i] == DeniedReason::MemoryDisabled;
                    const bool blocked_by_hook =
                        denied_reasons[i] == DeniedReason::BlockedByHook;
                    std::string error_payload;
                    if (invalid_arguments) {
                        // Structured rejection payload: the offending parameter
                        // and a recovery hint give the model an immediate,
                        // actionable correction path.
                        core::utils::JsonWriter payload_writer(96);
                        {
                            auto payload = payload_writer.object();
                            payload_writer.kv_str(
                                "error",
                                "Invalid tool arguments: " + argument_errors[i]);
                            if (!argument_parameters[i].empty()) {
                                payload_writer.comma().kv_str(
                                    "parameter", argument_parameters[i]);
                            }
                            if (!argument_recovery_hints[i].empty()) {
                                payload_writer.comma().kv_str(
                                    "recovery_hint", argument_recovery_hints[i]);
                            }
                        }
                        error_payload = std::move(payload_writer).take();
                    } else if (skipped_after_denial) {
                        error_payload =
                            R"({"error":"Tool call skipped after a previous denial in this step."})";
                    } else if (memory_disabled) {
                        error_payload = R"({"error":"Memory is unavailable for the rest of this turn after repeated write failures. Continue the user's task without memory."})";
                    } else if (blocked_by_turn_allow_list) {
                        error_payload =
                            R"({"error":"Tool call blocked by the turn tool allow-list."})";
                    } else if (denied_reasons[i] == DeniedReason::ReadOnlyMode) {
                        error_payload =
                            R"({"error":"This mode is read-only: the tool is not available."})";
                    } else if (denied_reasons[i] == DeniedReason::Planning) {
                        error_payload =
                            R"({"error":"Plan mode is on: the execution model makes the edits. Call exit_plan_mode with the plan."})";
                    } else if (blocked_by_hook) {
                        error_payload = std::format(
                            R"({{"error":"Tool call blocked by PreToolUse hook: {}"}})",
                            core::utils::escape_json_string(hook_denial_reasons[i]));
                    } else {
                        error_payload = R"({"error":"Tool call denied by user."})";
                    }
                    scheduled_tasks.push_back({
                        .accesses = no_tool_access(),
                        .run = [tc, error_payload]() {
                            return core::llm::Message{
                            .role        = "tool",
                            .content     = error_payload,
                            .name        = tc.function.name,
                            .tool_call_id = tc.id,
                            .tool_calls   = {}
                            };
                        },
                    });
                    continue;
                }

                const auto dedup_decision = turn_state->deduplicator.register_call(tc);
                if (dedup_decision.duplicate_in_step) {
                    const std::size_t original_task_index =
                        dedup_decision.original_index < original_task_index_by_dedup_index.size()
                            ? original_task_index_by_dedup_index[dedup_decision.original_index]
                            : i;
                    scheduled_tasks.push_back({
                        .accesses = no_tool_access(),
                        .after = {original_task_index},
                        .run = [tc,
                                original_index = dedup_decision.original_index,
                                deduplicator = &turn_state->deduplicator]() {
                            auto result = deduplicator->duplicate_result(original_index)
                                .value_or(R"({"error":"Tool call deduplicated before the original result was available."})");
                            return core::llm::Message{
                                .role         = "tool",
                                .content      = std::move(result),
                                .name         = tc.function.name,
                                .tool_call_id = tc.id,
                                .tool_calls   = {}
                            };
                        },
                    });
                    continue;
                }

                if (dedup_decision.original_index >= original_task_index_by_dedup_index.size()) {
                    original_task_index_by_dedup_index.resize(dedup_decision.original_index + 1);
                }
                original_task_index_by_dedup_index[dedup_decision.original_index] =
                    scheduled_tasks.size();
                auto planned = plan_tool_call(tc, step_session_context);
                if (read_only_tasks[i]) {
                    planned.accesses = read_all_tool_access();
                }
                scheduled_tasks.push_back({
                    .accesses = std::move(planned.accesses),
                    .run = [self, tc, &tool_callback, &turn_callbacks, &text_callback,
                     dedup_index = dedup_decision.original_index,
                     deduplicator = &turn_state->deduplicator,
                     dedup_stop_requested,
                     recovery_definition = resolved_definitions[i],
                     recovery_turn_state = turn_state.get(),
                     session_context = step_session_context,
                     provider_for_task,
                     active_provider_name_for_task,
                     active_model_for_task,
                     parent_mode_for_task,
                     step_request,
                     parent_history_for_task,
                     parent_summary_for_task]() -> core::llm::Message {
                        if (turn_callbacks.on_tool_running) turn_callbacks.on_tool_running(tc);
                        tool_callback(tc.function.name, tc.function.arguments);
                        // Registered for exactly as long as the call executes,
                        // so interrupt_running_tools() reaches it and nothing
                        // that has not started or already finished.
                        const auto running_call = std::make_shared<RunningToolCall>();
                        {
                            std::lock_guard lock(self->running_tools_mutex_);
                            self->running_tools_.push_back(running_call);
                        }
                        struct RunningToolRegistration {
                            Agent& agent;
                            const std::shared_ptr<RunningToolCall>& call;
                            bool registered = true;
                            void release() {
                                if (!std::exchange(registered, false)) return;
                                std::lock_guard lock(agent.running_tools_mutex_);
                                std::erase(agent.running_tools_, call);
                            }
                            ~RunningToolRegistration() { release(); }
                        } running_registration{*self, running_call};
                        // A tool call ends early on a turn stop (Esc, /stop)
                        // or on an interrupt of just the running tools.
                        const auto tool_cancelled = [self, running_call] {
                            return self->is_stop_requested()
                                || running_call->interrupted.load(std::memory_order_acquire);
                        };
                        std::string result = self->dispatch_tool(tc, ToolCallScope{
                            .session_context = session_context,
                            .provider = provider_for_task,
                            .provider_name = active_provider_name_for_task,
                            .model = active_model_for_task,
                            .parent_mode = parent_mode_for_task,
                            .effort = step_request->effort,
                            .parent_history = parent_history_for_task,
                            .parent_summary = parent_summary_for_task,
                            .turn_state = recovery_turn_state,
                            .turn_callbacks = &turn_callbacks,
                            .request = step_request,
                            .tool_trace = tool_callback,
                            .cancelled = tool_cancelled,
                            .show_user = text_callback,
                        });
                        running_registration.release();
                        if (running_call->interrupted.load(std::memory_order_acquire)) {
                            result = annotate_user_interrupt(std::move(result));
                        }
                        // Taken from the raw result: history compaction may
                        // rewrite the envelope that names the image.
                        auto result_media = tool_result_media(tc.function.name, result, self->session_id());
                        self->journal_tool_event(
                            "tool_result",
                            core::llm::Message{.role = "tool", .content = result, .tool_call_id = tc.id});
                        self->note_tool_result(
                            tc, recovery_definition, result, *recovery_turn_state);
                        if (recovery_definition.has_value()) {
                          self->apply_tool_recovery_outcome(
                              tc, *recovery_definition, *recovery_turn_state,
                              !recovery::result_indicates_error(result), result);
                        }
                        const auto history_limits = tool_output_history::limits_for_tool(
                            tc.function.name,
                            static_cast<std::size_t>(std::max(
                                0,
                                core::config::ConfigManager::get_instance()
                                    .get_config()
                                    .tool_output_token_limit)));
                        auto compact_result = tool_output_history::prepare_for_history(
                            tc.function.name,
                            result,
                            history_limits,
                            core::config::ConfigManager::get_instance()
                                .get_config()
                                .context_compression,
                            core::agent::tool_output_history::Context{
                                .tool_arguments = tc.function.arguments,
                                .session_id = session_context.session_id,
                                .task = [&] {
                                    for (const auto& message : self->history_ | std::views::reverse) {
                                        if (message.role == "user" && !message.synthetic) return std::string_view(message.content);
                                    }
                                    return std::string_view{};
                                }(),
                            });
                        if (compact_result.needs_recovery) {
                            if (auto stored = self->tool_result_store_.store(
                                    session_context.session_id,
                                    tc.id,
                                    result);
                                stored.has_value()) {
                                compact_result.content = compact_result.plain_text
                                    ? ToolResultStore::attach_plain_reference(
                                          std::move(compact_result.content), *stored)
                                    : ToolResultStore::attach_reference(
                                          std::move(compact_result.content), *stored);
                            } else {
                                core::logging::warn(
                                    "[Agent] Could not offload {} result; preserving original: {}",
                                    tc.function.name,
                                    stored.error());
                                compact_result.content = std::move(result);
                            }
                        }
                        result = std::move(compact_result.content);
                        auto dedup_final = deduplicator->finalize_for_model(
                            dedup_index,
                            std::move(result));
                        if (dedup_final.stop_turn) {
                            dedup_stop_requested->store(true, std::memory_order_release);
                        }
                        result = std::move(dedup_final.result);
                        deduplicator->complete_original(dedup_index, result);
                        core::llm::Message message{
                            .role         = "tool",
                            .content      = result,
                            .name         = tc.function.name,
                            .tool_call_id = tc.id,
                            .tool_calls   = {}
                        };
                        std::ranges::move(result_media, std::back_inserter(message.content_parts));
                        std::ranges::move(self->take_script_media(tc.id),
                                          std::back_inserter(message.content_parts));
                        self->run_post_tool_hooks(
                            tc, message, session_context, recovery_turn_state->change_tracker);
                        return message;
                    },
                });
            }

            ToolCallScheduler<core::llm::Message> scheduler;
            auto tool_messages = scheduler.run(
                std::move(scheduled_tasks),
                [self, turn_state, tool_calls_accum, &turn_callbacks](
                    std::size_t index,
                    const core::llm::Message& result) {
                    // The scheduler observes results as they complete. Settle
                    // the corresponding transcript row now instead of making
                    // a fast tool retain its spinner behind a slower sibling.
                    // History is still appended below in call order, once the
                    // complete batch is available.
                    if (!self->is_turn_current(turn_state)
                        || !turn_callbacks.on_tool_finish
                        || index >= tool_calls_accum->size()) {
                        return;
                    }
                    turn_callbacks.on_tool_finish((*tool_calls_accum)[index], result);
                });
            turn_state->deduplicator.end_step();
            if (core::hooks::dispatch(
                    core::hooks::HookEvent::PostToolBatch,
                    build_tool_batch_hook_payload(*tool_calls_accum, tool_messages),
                    step_session_context, {}, turn_state->change_tracker) > 0
                && turn_state->change_tracker) {
                turn_state->change_tracker->note_unscoped_mutation("a post-batch hook");
            }

            const bool stop_requested_after_tools = self->is_stop_requested();
            if (!self->is_turn_current(turn_state)) {
                done_callback();
                return;
            }

            // 3. Collect results and assess failures
            int failure_count = 0;
            int failed_memory_writes = 0;
            int ignored_memory_failures = 0;
            bool memory_write_succeeded = false;
            bool rejected_disabled_memory = false;
            const bool dedup_requested_stop =
                dedup_stop_requested->load(std::memory_order_acquire);
            for (std::size_t i = 0; i < tool_messages.size(); ++i) {
                auto msg = std::move(tool_messages[i]);
                const bool tool_ok = !is_tool_error(msg.content);
                if (!tool_ok) ++failure_count;
                const auto& tool_call = (*tool_calls_accum)[i];
                if (denied_reasons[i] == DeniedReason::MemoryDisabled) {
                    rejected_disabled_memory = true;
                    if (!tool_ok) ++ignored_memory_failures;
                } else if ((approved[i] || denied_reasons[i] == DeniedReason::InvalidArguments)
                           && tool_call.function.name == core::tools::names::kMemory) {
                    const auto action = core::utils::json::string_field(tool_call.function.arguments, "action");
                    if (action == "remember" || action == "update" || action == "merge") {
                        if (tool_ok) memory_write_succeeded = true;
                        else {
                            ++failed_memory_writes;
                            ++ignored_memory_failures;
                        }
                    }
                }
                const int32_t argument_tokens =
                    core::session::SessionStats::estimate_payload_tokens(
                        tool_call.function.arguments);
                const int32_t result_tokens =
                    core::session::SessionStats::estimate_payload_tokens(msg.content);
                self->session_stats_registry_->record_tool_call(
                    step_session_context.session_id,
                    tool_call.function.name,
                    tool_ok,
                    argument_tokens,
                    result_tokens,
                    i < tool_cost_attribution->size()
                        ? (*tool_cost_attribution)[i].first
                        : 0,
                    i < tool_cost_attribution->size()
                        ? (*tool_cost_attribution)[i].second
                        : 0);
                const std::string ledger_actor = turn_callbacks.ledger_actor.empty()
                    ? std::string("agent")
                    : turn_callbacks.ledger_actor;
                self->budget_tracker_->record_event({
                    .kind = core::budget::TokenLedgerEventKind::Estimate,
                    .source = core::budget::TokenLedgerSource::ToolPayload,
                    .session_id = step_session_context.session_id,
                    .actor = ledger_actor,
                    .tool_name = tool_call.function.name,
                    .note = tool_ok ? std::string{} : std::string("tool_error"),
                    .usage = core::llm::TokenUsage{
                        .prompt_tokens = argument_tokens,
                        .completion_tokens = result_tokens,
                        .total_tokens = argument_tokens + result_tokens,
                    },
                    .should_estimate_cost = false,
                    .billable = false,
                    .cost_micro_usd = 0,
                });
                if (!self->apply_to_history_if_turn_current(
                        turn_state,
                        [&](std::vector<core::llm::Message>& history) {
                            history.push_back(msg);
                        })) {
                    done_callback();
                    return;
                }
            }

            // 4. Loop-breaker: stop if all tools failed for N rounds in a row
            if (failed_memory_writes > 0) ++turn_state->memory_write_failure_rounds;
            else if (memory_write_succeeded) turn_state->memory_write_failure_rounds = 0;
            if (turn_state->memory_write_failure_rounds >= 2) {
                turn_state->memory_disabled_for_turn = true;
            }
            // Memory capture is ancillary: its failures have their own bounded
            // recovery and must not trip the general tool loop breaker.
            const int relevant_calls = static_cast<int>(tool_messages.size()) - ignored_memory_failures;
            const bool all_failed = relevant_calls > 0
                && failure_count - ignored_memory_failures == relevant_calls;
            {
                std::lock_guard lock(self->history_mutex_);
                if (all_failed) {
                    ++self->consecutive_failure_rounds_;
                } else if (relevant_calls > 0) {
                    self->consecutive_failure_rounds_ = 0;
                }
            }

            int rounds;
            {
                std::lock_guard lock(self->history_mutex_);
                rounds = self->consecutive_failure_rounds_;
            }

            if (rounds >= kLoopBreakerThreshold) {
                // Notify the TUI and stop recursing
                std::function<void(int)> break_fn;
                {
                    std::lock_guard lock(self->history_mutex_);
                    break_fn = self->on_loop_break_;
                    self->consecutive_failure_rounds_ = 0;
                }
                if (break_fn) break_fn(rounds);
                done_callback();
                return;
            }

            if (stop_requested_after_tools || self->is_stop_requested()) {
                done_callback();
                return;
            }

            // An unsolicited tool call cannot extend a worker's final handoff:
            // it is asked once more for the handoff, this time offered no tools.
            // Its rejection has been paired in history, so this is resumable.
            if (turn_callbacks.reserve_final_step && !turn_callbacks.allow_tool_calls
                && turn_state->max_steps > 0 && turn_state->steps_taken >= turn_state->max_steps) {
                if (!turn_state->final_handoff_without_tools) {
                    turn_state->final_handoff_without_tools = true;
                    self->step(text_callback, tool_callback, done_callback,
                               turn_callbacks, turn_state);
                    return;
                }
                done_callback();
                return;
            }

            // A denial always pauses, even when another call in the same batch
            // attempted to use disabled memory.
            if (denied_any) {
                done_callback();
                return;
            }

            if (rejected_disabled_memory) {
                if (!turn_callbacks.allow_tool_calls
                    || turn_state->final_response_after_repeat_stop_requested) {
                    done_callback();
                    return;
                }
                turn_state->final_response_after_repeat_stop_requested = true;
                auto final_callbacks = turn_callbacks;
                final_callbacks.allow_tool_calls = false;
                self->step(text_callback, tool_callback, done_callback,
                           std::move(final_callbacks), turn_state);
                return;
            }

            if (dedup_requested_stop) {
                if (!turn_state->final_response_after_repeat_stop_requested) {
                    turn_state->final_response_after_repeat_stop_requested = true;
                    auto final_callbacks = turn_callbacks;
                    final_callbacks.allow_tool_calls = false;
                    self->step(
                        text_callback,
                        tool_callback,
                        done_callback,
                        std::move(final_callbacks),
                        turn_state);
                    return;
                }
                done_callback();
                return;
            }

            // 5. Continue the agentic loop
            // A transparent rotation is safe here because the current step's
            // tool results are already in history and the next request can
            // continue from the handoff summary with a leaner working set.
            if (turn_callbacks.allow_efficiency_rotation) {
                self->run_efficiency_rotation_if_needed(
                    turn_callbacks.min_context_utilization_for_rotation);
            }
            self->take_next_step(text_callback, tool_callback, done_callback, turn_callbacks, turn_state);
            } catch (const std::exception& e) {
                core::logging::error("Agent tool loop crashed: {}", e.what());
                text_callback(std::string("\n[Internal tool execution error: ") + e.what() + "]");
                done_callback();
            } catch (...) {
                core::logging::error("Agent tool loop crashed: unknown exception");
                text_callback("\n[Internal tool execution error: unknown exception]");
                done_callback();
            }

        })).detach();
    };

    std::vector<std::string> recalled_memory_entry_ids;
    {
        std::lock_guard lock(history_mutex_);
        if (!turn_state->memory_recall_recorded
            && !request_memory_entry_ids.empty()) {
            turn_state->memory_recall_recorded = true;
            recalled_memory_entry_ids = std::move(request_memory_entry_ids);
        }
    }
    if (!recalled_memory_entry_ids.empty()) {
        std::string recall_error;
        if (!memory_system_->record_prompt_recall(
                step_session_context, recalled_memory_entry_ids, &recall_error)) {
            core::logging::warn(
                "[Memory] Could not record prompt recall metadata: {}", recall_error);
        }
    }

    // A reply stuck in a loop would run on to its output limit. It is cut,
    // the looped output leaves the history so the next request does not show
    // the model its own loop, and the turn goes on from before the loop.
    auto loop_guard = std::make_shared<core::llm::ReplyLoopGuard>();
    auto loop_tripped = std::make_shared<bool>(false);
    auto guarded_chunk =
        [provider, on_stream_chunk, loop_guard, loop_tripped, assistant_response, reply_loop,
         reasoning_accum, reasoning_protocol_accum, tool_calls_accum, continuation_accum](
            const core::llm::StreamChunk& chunk) {
        if (*loop_tripped) return;
        if (chunk.reset_attempt) {
            loop_guard->reset();
        } else if (!chunk.is_error && !chunk.transport_cut) {
            if (auto trip = loop_guard->feed(chunk)) {
                *loop_tripped = true;
                core::logging::warn("[Agent] {} loop detected; cutting the reply",
                                    trip->reasoning ? "Reasoning" : "Text");
                provider->cancel();
                keep_prefix(trip->reasoning ? *reasoning_accum : *assistant_response, trip->loop_start);
                if (reasoning_accum->empty()) reasoning_protocol_accum->clear();
                // Calls and signed reasoning from the cut reply cannot be kept.
                tool_calls_accum->clear();
                continuation_accum->clear();
                *reply_loop = std::move(*trip);
                on_stream_chunk(core::llm::StreamChunk::make_final("reply_loop"));
                return;
            }
        }
        on_stream_chunk(chunk);
    };

    try {
        provider->stream_response(*shared_request, guarded_chunk);
    } catch (const std::exception& e) {
        core::logging::error("Provider threw before streaming started: {}", e.what());
        on_stream_chunk(core::llm::StreamChunk::make_error(
            std::string("\n[Provider startup error: ") + e.what() + "]"));
    } catch (...) {
        core::logging::error("Provider threw before streaming started: unknown exception");
        on_stream_chunk(core::llm::StreamChunk::make_error(
            "\n[Provider startup error: unknown exception]"));
    }

    // stream_response() has returned, so no provider lock is held any more and
    // a continuation the callback asked for may re-enter the provider.
    pending_continuation->release();
}

// ---------------------------------------------------------------------------
// Session persistence helpers
// ---------------------------------------------------------------------------

std::vector<core::llm::Message> Agent::get_history() const {
    std::lock_guard lock(history_mutex_);
    std::vector<core::llm::Message> result;
    result.reserve(history_.size());
    for (const auto& msg : history_) {
        if (msg.role != "system") result.push_back(msg);
    }
    // Keep snapshots safe even when a caller supplied legacy history through
    // an out-of-band path. Normal streamed turns are normalized before their
    // assistant message enters history.
    static_cast<void>(core::llm::repair_tool_transcript(result));
    // Session snapshots must always be replayable. While tools are running,
    // the live history temporarily ends at an assistant tool-use message; save
    // only the last complete prefix. The same rule prevents legacy corruption
    // from being persisted again.
    if (const auto invalid = core::llm::validate_tool_transcript(result);
        invalid.has_value()) {
        result.resize(invalid->message_index);
    }
    return result;
}

bool Agent::append_history_message(core::llm::Message message) {
    sanitize_tool_arguments(message);
    if (message.role == "assistant") {
        const auto discarded = core::llm::discard_non_replayable_tool_calls(
            message.tool_calls);
        if (discarded > 0) {
            core::logging::warn(
                "Discarded {} non-replayable tool call(s) appended outside an agent turn.",
                discarded);
        }
    }
    std::lock_guard lock(history_mutex_);
    if (turn_in_progress_.load(std::memory_order_acquire)) {
        core::logging::warn(
            "Ignored out-of-band history append while an agent turn was active.");
        return false;
    }
    ensure_system_prompt();
    if (message.role.empty()) {
        message.role = "user";
    }
    journal_message_unlocked(message);
    history_.push_back(std::move(message));
    mark_stable_prompt_prefix_dirty();
    history_changed_unlocked();
    return true;
}

void Agent::load_history(std::vector<core::llm::Message> messages,
                         const std::string &context_summary,
                         const std::string &mode,
                         HistoryLoad kind) {
  if (kind == HistoryLoad::Resume && execution_journal_) {
    const auto context = session_context_snapshot();
    const auto root = core::changes::RecoveryStore::session_root(
        execution_journal_->path_for(context.session_id), context.session_id);
    std::vector<std::string> attached;
    for (const auto& message : messages) if (!message.turn_changes.recovery_path.empty())
        attached.push_back(message.turn_changes.recovery_path);
    auto recovered = core::changes::TurnRecovery::pending(root, context.workspace_view().primary(), *skill_manager_.mutation_gate(), attached,
        [context](const std::filesystem::path& path) {
            return !core::tools::detail::check_workspace_access(path, path.string(), context);
        });
    if (!recovered) {
      messages.push_back({.role = "assistant", .content = "Interrupted workspace recovery requires attention: " + recovered.error()});
    } else for (auto& changes : *recovered) {
      changes.id = core::utils::random_uuid_v4();
      messages.push_back({.role = "assistant",
          .content = "Recovered the file inventory of an interrupted turn. Review /changes before using /revert. "
                     "These are observed changes; any earlier verification must be run again.",
          .turn_changes = std::move(changes)});
    }
  }
  // Normalize the caller-owned snapshot before taking the history lock. The
  // input is local to this call, so JSON parsing does not need shared state.
  for (auto& message : messages) sanitize_tool_arguments(message);
  const auto repair = core::llm::repair_tool_transcript(messages);
  if (repair.removed_calls > 0) {
    core::logging::warn(
        "Repaired saved tool transcript by removing {} non-replayable tool call(s), {} paired result(s), and {} empty assistant message(s).",
        repair.removed_calls,
        repair.removed_results,
        repair.removed_empty_messages);
  }

  std::shared_ptr<core::llm::LLMProvider> provider_to_reset;
  {
    std::lock_guard lock(history_mutex_);
    ++conversation_generation_;
    // A set-aside conversation comes back with the values its scripts stored.
    if (kind == HistoryLoad::Resume) tool_scripts_.clear();
    clear_script_media();
    current_mode_ = agent_mode_from_string(mode);
    context_summary_ = context_summary;
    recent_files_.reset(messages, session_context_);
    forget_announced_context_unlocked();
    for (auto it = messages.rbegin(); it != messages.rend(); ++it) {
      if (!is_repository_context_message(*it))
        continue;
      if (const auto state = decode_repository_context_state(it->input_text)) {
        project_facts_snapshot_ = core::context::ProjectFactsSnapshot{
            .status = state->first,
            .tree = state->second,
        };
      }
      break;
    }
    consecutive_failure_rounds_ = 0;
    orchestrator_.clear_sessions();
    reset_efficiency_tracking_unlocked();
    // A replaced conversation has its own cache; a resumed one is re-seeded by
    // restore_prompt_cache_activity once its last activity is known.
    prompt_cache_.reset();
    provider_to_reset = provider_;

    // Remove any stale system message — ensure_system_prompt() inserts a fresh
    // one.
    std::erase_if(messages,
                  [](const core::llm::Message &m) { return m.role == "system"; });
    if (const auto invalid = core::llm::validate_tool_transcript(messages);
        invalid.has_value()) {
      core::logging::warn(
          "Truncated malformed saved tool transcript at history index {}: {}",
          invalid->message_index, invalid->reason);
      messages.resize(invalid->message_index);
    }
    if (execution_journal_ && kind != HistoryLoad::Resume) {
      // A review unit swaps the conversation out and back once per group. The
      // swapped messages are already in the journal, so copying them on every
      // swap only multiplied its size; markers keep the sequence readable.
      core::utils::JsonWriter event;
      {
        auto object = event.object();
        event.kv_num("messages_before", std::ranges::count_if(history_,
            [](const core::llm::Message& m) { return m.role != "system"; })).comma();
        event.kv_num("messages_after", messages.size());
      }
      journal_unlocked(kind == HistoryLoad::Detach ? "detach" : "reattach", event.view());
    } else if (execution_journal_) {
      // A journal that already holds this session recorded its messages as
      // they were made, so a resume names how many it restored instead of
      // copying the whole conversation again (measured ~600 KB a resume).
      const bool recorded = execution_journal_->has_records(session_context_.session_id);
      core::utils::JsonWriter event;
      {
        auto object = event.object();
        event.kv_str("context_summary", context_summary).comma();
        event.kv_str("working_dir", session_context_.workspace_view().primary().string()).comma();
        event.kv_str("origin", "resume_snapshot").comma();
        if (recorded) {
          event.kv_num("message_count", messages.size()).comma();
          event.kv_str("messages_in", "journal");
        } else {
          event.key("messages");
          auto array = event.array();
          bool first = true;
          for (const auto& message : messages) {
            if (!first) event.comma();
            first = false;
            event.raw(core::session::ExecutionJournal::message_payload(message));
          }
        }
      }
      journal_unlocked("resume", event.view());
    }
    history_ = std::move(messages);
    calibration_restore_pending_ = true;
    ++history_revision_;
    refresh_stable_prompt_state_unlocked();
  }
  if (provider_to_reset) {
    provider_to_reset->reset_conversation_state();
  }
}

std::string Agent::get_mode() const {
    std::lock_guard lock(history_mutex_);
    return std::string(to_string(current_mode_));
}

std::string Agent::get_context_summary() const {
    std::lock_guard lock(history_mutex_);
    return context_summary_;
}

core::context::ContextWindowSnapshot Agent::context_window_snapshot() const {
    std::lock_guard lock(history_mutex_);
    return context_window_snapshot_;
}

std::string Agent::get_active_model_name() const {
    std::lock_guard lock(history_mutex_);
    return active_model_;
}

void Agent::set_tool_selection(core::tools::ToolSelection selection) {
    std::lock_guard lock(history_mutex_);
    if (selection == tool_selection_) return;
    tool_selection_ = std::move(selection);
    // The prompt names tools (subagents, memory, the shell rule).
    stable_prompt_prefix_dirty_ = true;
}

void Agent::apply_tool_setting(const core::config::AppConfig& app_config) {
    set_tool_selection(core::tools::ToolSelection::from_setting(app_config.builtin_tools));
}

core::tools::ToolSelection Agent::tool_selection() const {
    std::lock_guard lock(history_mutex_);
    return tool_selection_;
}

void Agent::set_effort_level(std::string effort) {
    std::lock_guard lock(history_mutex_);
    std::erase_if(effort, [](unsigned char ch) {
        return std::isspace(ch);
    });
    std::ranges::transform(effort, effort.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    effort_level_ = std::move(effort);
}

std::string Agent::get_effort_level() const {
    std::lock_guard lock(history_mutex_);
    return effort_level_;
}

core::session::SessionEfficiencyDecision Agent::current_efficiency_decision_unlocked() const {
    return efficiency_controller_.current_decision();
}

void Agent::reset_efficiency_tracking_unlocked() {
    efficiency_controller_.reset();
}

void Agent::run_efficiency_rotation_if_needed(double min_context_utilization_for_rotation) {
    std::function<void(const core::session::SessionEfficiencyDecision&)> efficiency_fn;
    core::session::SessionEfficiencyDecision efficiency_decision;
    {
        std::lock_guard lock(history_mutex_);
        efficiency_decision = current_efficiency_decision_unlocked();
        efficiency_fn = efficiency_decision_fn_;
    }
    const double min_context_utilization = sanitize_context_utilization_threshold(
        min_context_utilization_for_rotation);
    if (efficiency_decision.context_utilization < min_context_utilization) {
        return;
    }
    if (efficiency_decision.action == core::session::SessionEfficiencyDecision::Action::Rotate
        && efficiency_fn) {
        efficiency_fn(efficiency_decision);
    }
}

std::optional<std::string> Agent::note_argument_validation_failure(
    const std::string& tool_name,
    const core::tools::ToolDefinition& definition,
    const core::tools::schema::ArgumentIssue& issue,
    const std::string& failed_arguments,
    TurnState& turn_state) {
    // Bookkeeping first: a second distinct failure for the same tool within
    // one step makes the correction ambiguous and suppresses learning.
    {
        std::lock_guard lock(turn_state.recovery_mutex);
        auto& pending = turn_state.pending_validation_recoveries;
        const auto it = pending.find(tool_name);
        if (it != pending.end() && it->second.step == turn_state.steps_taken) {
            it->second.ambiguous = true;
        } else {
            pending.insert_or_assign(tool_name, PendingValidationRecovery{
                .issue = issue,
                .failed_arguments = failed_arguments,
                .step = turn_state.steps_taken,
                .ambiguous = false,
            });
        }
    }

    // A proven cross-session lesson outranks on-the-spot deduction.
    const auto key = recovery::make_key(tool_name, definition, issue);
    if (auto remembered = memory_system_->tool_recovery().recall(key)) {
        return remembered;
    }
    if (auto deduced = recovery::advise(issue, definition)) {
        return deduced->instruction;
    }
    return std::nullopt;
}

void Agent::apply_tool_recovery_outcome(const core::llm::ToolCall& call,
                                        const core::tools::ToolDefinition& definition,
                                        TurnState& turn_state,
                                        bool executed_ok,
                                        std::string& result) {
    if (!executed_ok) {
        // Surface lessons already proven for this tool contract so the model
        // gets them with the failing result itself.
        const std::vector<std::string> hints =
            memory_system_->tool_recovery().recall_runtime_hints(
                call.function.name,
                recovery::schema_fingerprint(definition));
        if (!hints.empty()) {
            std::string joined;
            for (std::size_t i = 0; i < hints.size(); ++i) {
                if (i > 0) joined += ' ';
                joined += hints[i];
            }
            result = recovery::augment_error_payload(result, joined);
        }
        std::lock_guard lock(turn_state.recovery_mutex);
        auto& pending = turn_state.pending_runtime_recoveries;
        const auto it = pending.find(call.function.name);
        if (it != pending.end() && it->second.step == turn_state.steps_taken) {
            // Another call to this tool already failed in this model step.
            // The last finisher is not a privileged candidate.
            it->second.ambiguous = true;
        } else {
            pending.insert_or_assign(
                call.function.name,
                PendingRuntimeRecovery{
                    .failed_arguments = call.function.arguments,
                    .step = turn_state.steps_taken,
                    .ambiguous = false,
                });
        }
        return;
    }

    // Success closes the fail→success observation loop for this tool. An
    // observation only counts while it is recent: pairing a failure with a
    // success many steps later would attribute an unrelated call's arguments
    // to the earlier mistake and manufacture a bogus lesson.
    const int current_step = turn_state.steps_taken;
    const auto is_fresh = [current_step](int observed_step) {
        return current_step - observed_step
            <= recovery::kMaxObservationStepDistance;
    };

    std::optional<PendingValidationRecovery> pending_validation;
    std::optional<PendingRuntimeRecovery> pending_runtime;
    {
        std::lock_guard lock(turn_state.recovery_mutex);
        if (const auto it =
                turn_state.pending_validation_recoveries.find(call.function.name);
            it != turn_state.pending_validation_recoveries.end()) {
            if (is_fresh(it->second.step)) {
                pending_validation = it->second;
            }
            turn_state.pending_validation_recoveries.erase(it);
        }
        if (const auto it =
                turn_state.pending_runtime_recoveries.find(call.function.name);
            it != turn_state.pending_runtime_recoveries.end()) {
            // A same-step success is a sibling, not a correction. Leave the
            // failure so a later model step can close the loop; drop only
            // stale observations.
            if (is_fresh(it->second.step) && current_step > it->second.step) {
                pending_runtime = it->second;
                turn_state.pending_runtime_recoveries.erase(it);
            } else if (!is_fresh(it->second.step)) {
                turn_state.pending_runtime_recoveries.erase(it);
            }
        }
    }

    if (pending_validation.has_value() && !pending_validation->ambiguous) {
        if (auto lesson = recovery::derive_validation_lesson(
                call.function.name,
                definition,
                pending_validation->issue,
                pending_validation->failed_arguments,
                call.function.arguments)) {
            memory_system_->tool_recovery().record(*lesson);
        }
    }
    if (pending_runtime.has_value() && !pending_runtime->ambiguous) {
        if (auto lesson = recovery::derive_runtime_lesson(
                call.function.name,
                definition,
                pending_runtime->failed_arguments,
                call.function.arguments)) {
            memory_system_->tool_recovery().record(*lesson);
        }
    }
}

void Agent::take_next_step(std::function<void(const std::string&)> text_callback,
                           std::function<void(const std::string&, const std::string&)> tool_callback,
                           std::function<void()> done_callback,
                           TurnCallbacks turn_callbacks,
                           std::shared_ptr<TurnState> turn_state) {
    if (turn_state->provider && turn_state->provider->capabilities().supports_mid_turn_compaction
        && compact_then_step(CompactionTrigger::WhenDue, text_callback, tool_callback,
                             done_callback, turn_callbacks, turn_state)) {
        return;
    }
    step(std::move(text_callback), std::move(tool_callback), std::move(done_callback),
         std::move(turn_callbacks), std::move(turn_state));
}

bool Agent::compact_then_step(CompactionTrigger trigger,
                              std::function<void(const std::string&)> text_callback,
                              std::function<void(const std::string&, const std::string&)> tool_callback,
                              std::function<void()> done_callback,
                              TurnCallbacks turn_callbacks,
                              std::shared_ptr<TurnState> turn_state,
                              std::function<void()> not_compacted) {
    auto self = shared_from_this();
    return check_auto_compact(
        turn_callbacks.on_status_log,
        [self, text_callback, tool_callback, done_callback, turn_callbacks, turn_state,
         not_compacted](bool compacted) {
            if (!self->is_turn_current(turn_state) || self->is_stop_requested()) {
                done_callback();
                return;
            }
            if (!compacted && not_compacted) {
                not_compacted();
                return;
            }
            if (compacted) turn_state->prompt_plan.reset();
            self->step(text_callback, tool_callback, done_callback, turn_callbacks, turn_state);
        },
        trigger);
}

bool Agent::check_auto_compact(std::function<void(const std::string&)> status_log_callback,
                               std::function<void(bool)> finished_callback,
                               CompactionTrigger trigger,
                               std::size_t incoming_tokens) {
    int threshold = 0;
    HistoryCompactionPlan plan;
    std::shared_ptr<core::llm::LLMProvider> provider;
    std::string active_skill_context;
    std::string model;
    std::shared_ptr<const core::llm::ChatRequest> native_request;
    std::optional<CachedCompaction> cached;
    std::uint64_t base_revision = 0;
    core::context::CompactionDecision compaction;
    {
        std::lock_guard lock(history_mutex_);
        if (compaction_in_progress_) return false;
        threshold = auto_compact_policy_.configured_token_threshold;
        // A refused request cannot go out until the conversation is
        // smaller, whatever the trigger setting.
        if (trigger == CompactionTrigger::Now) threshold = std::max(threshold, 1);
        provider = provider_;
        model = active_model_;
        compaction = core::context::ContextWindowTracker::compaction_decision(
            history_,
            provider,
            model,
            auto_compact_policy_,
            context_calibration_unlocked(),
            incoming_tokens);
        if (trigger == CompactionTrigger::Now) compaction.should_compact = true;
        if (threshold > 0 && compaction.should_compact) {
            plan = HistoryCompactionPlanner::plan(
                history_,
                context_summary_,
                compaction_policy(provider_, active_model_));
            active_skill_context = collect_active_skill_context(history_);
            native_request = native_compaction_request_unlocked();
            // A refused request does not fit; its continuation would not either.
            if (trigger == CompactionTrigger::WhenDue) cached = cached_auto_compaction_unlocked();
            base_revision = history_revision_;
            compaction_in_progress_ = true;
        }
    }

    // Auto-compact disabled
    if (threshold <= 0) return false;

    if (!compaction.should_compact) return false;

    launch_compaction_transaction(
        std::move(plan),
        base_revision,
        std::move(active_skill_context),
        std::move(provider),
        std::move(model),
        HistoryCompactionReason::Auto,
        std::move(status_log_callback), {}, std::move(finished_callback),
        std::move(native_request), std::move(cached));
    return true;
}

void Agent::update_session_context(std::function<void(core::context::SessionContext&)> modifier) {
    if (!modifier) {
        return;
    }
    std::lock_guard lock(history_mutex_);
    modifier(session_context_);
    mark_stable_prompt_prefix_dirty();
}

} // namespace core::agent
