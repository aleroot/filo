#include "core/tools/shell/ShellSessions.hpp"
#include "MainApp.hpp"
#include "DirectShellState.hpp"
#include "Autocomplete.hpp"
#include "ActivityTimer.hpp"
#include "Constants.hpp"
#include "HistoryComponent.hpp"
#include "PickerState.hpp"
#include "Conversation.hpp"
#include "CodeBlockRunner.hpp"
#include "CodeBlockRunServices.hpp"
#include "FileSystemPicker.hpp"
#include "ForkTabCloser.hpp"
#include "ForkTabSweeper.hpp"
#include "FileSystemPickerView.hpp"
#include "WorkspaceFolderPicker.hpp"
#include "KeyInput.hpp"
#include "MidTurnSubmit.hpp"
#include "MemoryMenu.hpp"
#include "MouseWheel.hpp"
#include "NotesPanel.hpp"
#include "WorkActivity.hpp"
#include "ModelCatalogStatus.hpp"
#include "ModelCatalogWatch.hpp"
#include "ModelPickerRows.hpp"
#include "ModelPickerSink.hpp"
#include "ModelSelectionHistory.hpp"
#include "SessionReplay.hpp"
#include "core/changes/WorkspaceMutationGate.hpp"
#include "SessionPicker.hpp"
#include "ThreadTabGestures.hpp"
#include "CtrlCPolicy.hpp"
#include "ThreadForker.hpp"
#include "core/fork/ForkMessages.hpp"
#include "core/fork/ForkWorkspace.hpp"
#include "ThreadRuntime.hpp"
#include "SelectionClipboardCopier.hpp"
#include "SelectionDragTracker.hpp"
#include "Text.hpp"
#include "editor/ExternalEditorController.hpp"
#include "viewer/ExternalDiffViewerController.hpp"
#include "PromptInput.hpp"
#include "PromptsPicker.hpp"
#include "BookmarksPanel.hpp"
#include "PromptComponents.hpp"
#include "PromptHighlights.hpp"
#include "QuestionDialogController.hpp"
#include "ThreadModalHost.hpp"
#include "PromptCacheWatch.hpp"
#include "core/utils/DetachedWorkTracker.hpp"
#include "core/utils/Uuid.hpp"
#include "RewindActions.hpp"
#include "RewindPicker.hpp"
#include "RedrawThrottle.hpp"
#include "RemoteActivityPanel.hpp"
#include "StatusFooterLayout.hpp"
#include "UsageDetailsPanel.hpp"
#include "UsageResetController.hpp"
#include "WorkspaceDetailsPanel.hpp"
#include "AnchoredPopover.hpp"
#include "McpServersPanel.hpp"
#include "AgentsVisualizerPanel.hpp"
#include "DocumentPane.hpp"
#include "FaultBarrier.hpp"
#include "TuiTheme.hpp"
#include "core/session/SessionData.hpp"
#include "core/session/ThreadCatalog.hpp"
#include "core/notes/Answers.hpp"
#include "core/notes/NoteReference.hpp"
#include "core/notes/NoteStore.hpp"
#include "core/notes/NotesSource.hpp"
#include "core/work/WorkSession.hpp"
#include "core/llm/OneShotCompletion.hpp"
#include "core/llm/routing/ProviderHealth.hpp"
#include "core/utils/InterprocessFile.hpp"
#include "core/commands/GoalExecutor.hpp"
#include "core/commands/InlineCommands.hpp"
#include "core/commands/MemoryInlineCommand.hpp"
#include "core/workspace/PathVisibility.hpp"
#include "core/goal/GoalEngine.hpp"
#include "core/session/GoalManager.hpp"
#include "core/session/SessionHandoff.hpp"
#include "core/session/SessionReference.hpp"
#include "core/session/SessionReferenceCatalogue.hpp"
#include "core/session/SessionRetention.hpp"
#include "core/net/NetworkTraffic.hpp"
#include "core/session/SessionStats.hpp"
#include "core/session/SessionStore.hpp"
#include "core/session/ActiveSessionLease.hpp"
#include "core/memory/MemoryStore.hpp"
#include "core/scm/ScmFactory.hpp"
#include "core/history/PromptHistoryStore.hpp"
#include "core/utils/PathUtils.hpp"
#include "core/utils/ShellCommand.hpp"
#include <ftxui/component/component.hpp>
#include <ftxui/component/app.hpp>
#include <ftxui/dom/elements.hpp>
#include <ftxui/component/event.hpp>
#include "core/llm/MediaSnapshots.hpp"
#include "core/llm/ModelCatalogDiscovery.hpp"
#include "core/llm/ModelMetadata.hpp"
#include "core/llm/ModelRegistry.hpp"
#include "core/llm/PlanCreditPricing.hpp"
#include "core/llm/ProviderCatalogGrouping.hpp"
#include "core/llm/ProviderCredentialStatus.hpp"
#include "core/llm/ReasoningEffortResolution.hpp"
#include "core/llm/ProviderManager.hpp"
#include "core/llm/advisor/AdvisorService.hpp"
#include "core/llm/ProviderFactory.hpp"
#include "core/llm/providers/RouterProvider.hpp"
#include "core/config/ConfigManager.hpp"
#include "core/config/ConfigSource.hpp"
#include "core/config/ModelDefaultsPersistence.hpp"
#include "core/config/SessionModelOverride.hpp"
#include "core/auth/AuthenticationManager.hpp"
#include "core/auth/AuthBrowserLauncher.hpp"
#include "core/llm/ProviderDefinition.hpp"
#include "core/llm/routing/RouterEngine.hpp"
#include "core/tools/ToolManager.hpp"
#include "core/tools/BuiltinToolRegistry.hpp"
#include "core/tools/GetTimeTool.hpp"
#include "core/tools/shell/ShellExecutorFactory.hpp"
#include "core/tools/SteeringEnforcement.hpp"
#include "core/tools/ApplyPatchTool.hpp"
#include "core/tools/FileSearchTool.hpp"
#include "core/tools/ReadTool.hpp"
#include "core/tools/WriteFileTool.hpp"
#include "core/tools/ListDirectoryTool.hpp"
#include "core/tools/ReplaceTool.hpp"
#include "core/tools/GrepSearchTool.hpp"
#include "core/tools/SearchReplaceTool.hpp"
#include "core/tools/DeleteFileTool.hpp"
#include "core/tools/MoveFileTool.hpp"
#include "core/power/SleepInhibitor.hpp"
#include "core/power/WakeHold.hpp"
#include "core/tools/AskUserQuestionTool.hpp"
#include "core/tools/OpenDocumentTool.hpp"
#include "core/tools/ForkTool.hpp"
#include "core/tools/ActivateSkillTool.hpp"
#include "core/tools/SkillRegistry.hpp"
#ifdef FILO_ENABLE_PYTHON
#include "core/tools/PythonInterpreterTool.hpp"
#include "core/tools/SkillLoader.hpp"
#endif
#include "core/logging/Logger.hpp"
#include "core/landrun/LandrunSettings.hpp"
#include "core/landrun/LandrunPolicyCompiler.hpp"
#include "core/policy/PolicyFamily.hpp"
#include "core/policy/ApprovalChannel.hpp"
#include "core/policy/PolicySnapshot.hpp"
#include "core/agent/Agent.hpp"
#include "core/agent/MemoryMaintenance.hpp"
#include "core/memory/MemorySystem.hpp"
#include "core/agent/PermissionGate.hpp"
#include "core/permissions/PermissionSystem.hpp"
#include "core/budget/BudgetTracker.hpp"
#include "core/budget/TokenUsageFormatters.hpp"
#include "core/mcp/McpConnectionManager.hpp"
#include "core/mcp/McpOAuth.hpp"
#include "core/auth/ui/ConsoleAuthUI.hpp"
#include "core/mcp/RemoteActivity.hpp"
#include "core/context/ContextMentions.hpp"
#include "core/context/SteeringLoader.hpp"
#include "core/commands/CommandExecutor.hpp"
#include "core/commands/ModelInUseNotice.hpp"
#include "core/commands/SkillCommandLoader.hpp"
#include "core/review/ReviewTargets.hpp"
#include "core/commands/SkillTurnResolver.hpp"
#include "core/utils/StringUtils.hpp"
#include "tui/EffortSettingsPage.hpp"
#include "tui/SettingsInput.hpp"
#include "tui/SubagentSettingsPage.hpp"
#include "tui/ToolSettingsPage.hpp"
#include "tui/TerminalImages.hpp"
#include "tui/TerminalTheme.hpp"
#include <atomic>
#include <cstdint>
#include <string>
#include <vector>
#include <array>
#include <charconv>
#include <memory>
#include <format>
#include <chrono>
#include <csignal>
#include <thread>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <expected>
#include <deque>
#include <mutex>
#include <condition_variable>
#include <optional>
#include <future>
#include <algorithm>
#include <ranges>
#include <unordered_map>
#include <unordered_set>
#include <system_error>
#include <cstdio>
#if !defined(_WIN32)
#include <sys/wait.h>
#endif
#include <cpr/cpr.h>

using namespace ftxui;

namespace tui {
namespace {

constexpr std::string_view kEnableTerminalInputModes =
    "\x1B[?2004h"  // Bracketed paste
    "\x1B[>1u"     // Kitty keyboard protocol
    "\x1B[>4;2m";  // modifyOtherKeys level 2

constexpr std::string_view kDisableTerminalInputModes =
    "\x1B[?2004l"
    "\x1B[<u"
    "\x1B[>4;0m";

constexpr auto kExitConfirmWindow = std::chrono::milliseconds(3000);

/// The /settings category that also shows what saved conversations occupy.
constexpr std::string_view kStorageSettingsCategory = "Storage";
constexpr std::string_view kMemorySettingsCategory = "Memory";

/// What saved conversations occupy, largest kind first.
std::string describe_storage_usage(const core::session::StorageUsage& usage) {
    using core::net::format_bytes;
    std::vector<std::pair<std::uintmax_t, std::string>> parts{
        {usage.conversations, std::format("{} conversation{} {}", usage.conversation_count,
                                          usage.conversation_count == 1 ? "" : "s",
                                          format_bytes(usage.conversations))},
        {usage.revert_history, "revert history " + format_bytes(usage.revert_history)},
        {usage.journals, "journals " + format_bytes(usage.journals)},
        {usage.tool_output, "tool output " + format_bytes(usage.tool_output)},
        {usage.media, "media " + format_bytes(usage.media)},
    };
    std::ranges::stable_sort(parts, std::ranges::greater{}, &decltype(parts)::value_type::first);
    std::string text = std::format("On disk: {}{} — ", format_bytes(usage.total()),
                                   usage.complete ? "" : " or more");
    for (std::size_t i = 0; i < parts.size(); ++i) {
        text += (i == 0 ? "" : " · ") + parts[i].second;
    }
    return text;
}

std::string join_context_source_labels(const std::vector<std::string>& source_labels) {
    std::string joined;
    for (const auto& label : source_labels) {
        if (label.empty()) {
            continue;
        }
        if (!joined.empty()) {
            joined += ", ";
        }
        joined += label;
    }
    return compact_single_line(joined, 120);
}

class TerminalInputModeGuard {
public:
    TerminalInputModeGuard() {
        std::cout << kEnableTerminalInputModes << std::flush;
    }

    ~TerminalInputModeGuard() {
        std::cout << kDisableTerminalInputModes << std::flush;
    }
};

class SigintIgnoreGuard {
public:
    SigintIgnoreGuard() : previous_(std::signal(SIGINT, SIG_IGN)) {}
    ~SigintIgnoreGuard() { std::signal(SIGINT, previous_); }

    SigintIgnoreGuard(const SigintIgnoreGuard&) = delete;
    SigintIgnoreGuard& operator=(const SigintIgnoreGuard&) = delete;

private:
    using Handler = void (*)(int);
    Handler previous_ = SIG_DFL;
};

constexpr std::size_t kDirectShellHistoryMaxOutputLength = 10'000;

std::string markdown_code_fence_for(std::string_view value) {
    std::size_t longest_run = 0;
    std::size_t current_run = 0;
    for (const char ch : value) {
        if (ch == '`') {
            ++current_run;
            longest_run = std::max(longest_run, current_run);
        } else {
            current_run = 0;
        }
    }

    return std::string(std::max<std::size_t>(3, longest_run + 1), '`');
}

std::string make_direct_shell_history_content(std::string_view command,
                                              std::string_view result_text) {
    std::string model_content = std::string(trim_ascii(result_text));
    if (model_content.empty()) {
        model_content = "(Command produced no output)";
    } else if (model_content.size() > kDirectShellHistoryMaxOutputLength) {
        model_content =
            model_content.substr(0, kDirectShellHistoryMaxOutputLength)
            + "\n... (truncated)";
    }

    const std::string command_fence = markdown_code_fence_for(command);
    const std::string result_fence = markdown_code_fence_for(model_content);

    return std::format(
        "I ran the following shell command:\n"
        "{}sh\n"
        "{}\n"
        "{}\n\n"
        "This produced the following result:\n"
        "{}\n"
        "{}\n"
        "{}",
        command_fence,
        command,
        command_fence,
        result_fence,
        model_content,
        result_fence);
}

std::string shell_single_quote(std::string_view value) {
    std::string out;
    out.reserve(value.size() + 2);
    out.push_back('\'');
    for (const char ch : value) {
        if (ch == '\'') {
            out += "'\\''";
        } else {
            out.push_back(ch);
        }
    }
    out.push_back('\'');
    return out;
}

bool command_exists_in_path(std::string_view command) {
    if (command.empty()) {
        return false;
    }
#if defined(_WIN32)
    (void)command;
    return false;
#else
    const std::string probe =
        "command -v " + shell_single_quote(command) + " >/dev/null 2>&1";
    return core::utils::process::run_shell_command(probe).exit_code == 0;
#endif
}

std::optional<std::string> run_command_capture(std::string_view command) {
#if defined(_WIN32)
    (void)command;
    return std::nullopt;
#else
    std::string output;
    const auto run = core::utils::process::run_shell_command(
        command, {}, [&](std::string_view chunk) { output.append(chunk); });
    if (run.exit_code != 0) {
        return std::nullopt;
    }
    return output;
#endif
}

std::vector<ReviewBaseRef> filter_review_base_refs(const std::vector<ReviewBaseRef>& refs,
                                                   std::string_view query) {
    const std::string lowered_query = to_lower_ascii(std::string(trim_ascii(query)));
    if (lowered_query.empty()) {
        return refs;
    }

    std::vector<ReviewBaseRef> filtered;
    for (const auto& ref : refs) {
        const std::string lowered_name = to_lower_ascii(ref.name);
        const std::string lowered_description = to_lower_ascii(ref.description);
        if (lowered_name.find(lowered_query) != std::string::npos
            || lowered_description.find(lowered_query) != std::string::npos) {
            filtered.push_back(ref);
        }
    }
    return filtered;
}

bool file_has_content(const std::filesystem::path& path) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) {
        return false;
    }
    return std::filesystem::file_size(path, ec) > 0;
}

void remove_file_if_exists(const std::filesystem::path& path) {
    std::error_code ec;
    std::filesystem::remove(path, ec);
}

std::filesystem::path make_clipboard_output_path(std::string_view extension) {
    static std::atomic<std::uint64_t> counter{0};
    const auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    const std::uint64_t seq = counter.fetch_add(1, std::memory_order_relaxed);
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() / "filo" / "clipboard";
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    return dir / std::format("clipboard-{}-{}.{}", now_ms, seq, extension);
}

bool write_clipboard_image_with_command(const std::string& command,
                                        const std::filesystem::path& out_path) {
#if defined(_WIN32)
    (void)command;
    (void)out_path;
    return false;
#else
    if (core::utils::process::run_shell_command(command).exit_code != 0) {
        remove_file_if_exists(out_path);
        return false;
    }
    if (!file_has_content(out_path)) {
        remove_file_if_exists(out_path);
        return false;
    }
    return true;
#endif
}

std::optional<std::filesystem::path> read_clipboard_image_to_temp() {
#if defined(__APPLE__)
    {
        const auto path = make_clipboard_output_path("png");
        if (command_exists_in_path("pngpaste")) {
            const std::string cmd =
                "pngpaste " + shell_single_quote(path.string()) + " >/dev/null 2>&1";
            if (write_clipboard_image_with_command(cmd, path)) {
                return path;
            }
        }
    }
    {
        const auto path = make_clipboard_output_path("png");
        if (command_exists_in_path("osascript")) {
            const std::string cmd =
                "osascript "
                "-e " + shell_single_quote("set png_data to the clipboard as «class PNGf»") + " "
                "-e " + shell_single_quote(
                    std::string("set file_ref to open for access POSIX file \"")
                    + path.string() + "\" with write permission") + " "
                "-e " + shell_single_quote("set eof file_ref to 0") + " "
                "-e " + shell_single_quote("write png_data to file_ref") + " "
                "-e " + shell_single_quote("close access file_ref")
                + " >/dev/null 2>&1";
            if (write_clipboard_image_with_command(cmd, path)) {
                return path;
            }
        }
    }
#endif

#if defined(__linux__)
    if (command_exists_in_path("wl-paste")) {
        const auto types = run_command_capture("wl-paste --list-types 2>/dev/null");
        if (types.has_value()) {
            if (types->find("image/png") != std::string::npos) {
                const auto path = make_clipboard_output_path("png");
                const std::string cmd =
                    "wl-paste --type image/png > " + shell_single_quote(path.string()) + " 2>/dev/null";
                if (write_clipboard_image_with_command(cmd, path)) {
                    return path;
                }
            }
            if (types->find("image/jpeg") != std::string::npos) {
                const auto path = make_clipboard_output_path("jpg");
                const std::string cmd =
                    "wl-paste --type image/jpeg > " + shell_single_quote(path.string()) + " 2>/dev/null";
                if (write_clipboard_image_with_command(cmd, path)) {
                    return path;
                }
            }
        }
    }

    if (command_exists_in_path("xclip")) {
        const auto targets =
            run_command_capture("xclip -selection clipboard -t TARGETS -o 2>/dev/null");
        if (targets.has_value()) {
            if (targets->find("image/png") != std::string::npos) {
                const auto path = make_clipboard_output_path("png");
                const std::string cmd =
                    "xclip -selection clipboard -t image/png -o > "
                    + shell_single_quote(path.string()) + " 2>/dev/null";
                if (write_clipboard_image_with_command(cmd, path)) {
                    return path;
                }
            }
            if (targets->find("image/jpeg") != std::string::npos) {
                const auto path = make_clipboard_output_path("jpg");
                const std::string cmd =
                    "xclip -selection clipboard -t image/jpeg -o > "
                    + shell_single_quote(path.string()) + " 2>/dev/null";
                if (write_clipboard_image_with_command(cmd, path)) {
                    return path;
                }
            }
        }
    }
#endif

    return std::nullopt;
}

std::optional<std::string> read_clipboard_text() {
#if defined(__APPLE__)
    if (command_exists_in_path("pbpaste")) {
        if (auto out = run_command_capture("pbpaste 2>/dev/null"); out.has_value()) {
            return out;
        }
    }
#endif

#if defined(__linux__)
    if (command_exists_in_path("wl-paste")) {
        if (auto out = run_command_capture("wl-paste --no-newline --type text/plain 2>/dev/null");
            out.has_value()) {
            return out;
        }
    }
    if (command_exists_in_path("xclip")) {
        if (auto out = run_command_capture("xclip -selection clipboard -o 2>/dev/null");
            out.has_value()) {
            return out;
        }
    }
    if (command_exists_in_path("xsel")) {
        if (auto out = run_command_capture("xsel --clipboard --output 2>/dev/null");
            out.has_value()) {
            return out;
        }
    }
#endif

    return std::nullopt;
}

void insert_text_at_cursor(std::string& text, int& cursor, std::string_view chunk) {
    cursor = std::clamp(cursor, 0, static_cast<int>(text.size()));
    text.insert(static_cast<std::size_t>(cursor), chunk);
    cursor += static_cast<int>(chunk.size());
}

void insert_token_with_spacing(std::string& text, int& cursor, std::string_view token) {
    cursor = std::clamp(cursor, 0, static_cast<int>(text.size()));
    const bool need_leading_space =
        cursor > 0 && !std::isspace(static_cast<unsigned char>(text[static_cast<std::size_t>(cursor - 1)]));
    const bool need_trailing_space =
        cursor == static_cast<int>(text.size())
        || !std::isspace(static_cast<unsigned char>(text[static_cast<std::size_t>(cursor)]));

    std::string chunk;
    chunk.reserve(token.size() + 2);
    if (need_leading_space) {
        chunk.push_back(' ');
    }
    chunk.append(token);
    if (need_trailing_space) {
        chunk.push_back(' ');
    }

    insert_text_at_cursor(text, cursor, chunk);
}

/// Holds a turn's file changes between the agent's `on_turn_changes` and the
/// done callback that finalizes the assistant message, and returns the cell
/// that callback moves from.
///
/// Both run on the agent thread one after the other, so the cell needs no lock;
/// the message it is moved into is written under the UI mutex like any other
/// live-message update. Holding the changes back is what keeps the box from
/// appearing under a turn that still looks live.
[[nodiscard]] std::shared_ptr<core::changes::TurnChanges> hold_turn_changes(
    core::agent::Agent::TurnCallbacks& callbacks) {
    auto held = std::make_shared<core::changes::TurnChanges>();
    callbacks.on_turn_changes = [held](const core::changes::TurnChanges& changes) {
        *held = changes;
    };
    return held;
}

/// What a thread's turn signal shows: live work wins, otherwise the outcome
/// of the given settled turn (None renders nothing). A running turn that only
/// waits for the forks or subagent it handed work to says so.
[[nodiscard]] bool turn_waits_on_delegates(const ThreadRuntime& runtime) {
    const auto agent = runtime.agent();
    return runtime.turn_active() && agent && agent->waiting_on_delegates();
}

[[nodiscard]] TurnActivityState turn_activity_state(const ThreadRuntime& runtime,
                                                    TurnCompletionStatus settled) {
    if (runtime.turn_active()) {
        return turn_waits_on_delegates(runtime) ? TurnActivityState::Delegated
                                                : TurnActivityState::Active;
    }
    switch (settled) {
        case TurnCompletionStatus::Succeeded: return TurnActivityState::Completed;
        case TurnCompletionStatus::Failed:    return TurnActivityState::Failed;
        case TurnCompletionStatus::None:      break;
    }
    return TurnActivityState::Idle;
}

/// Asks the user through the thread modal host when a network policy needs a
/// decision.
///
/// The channel is deliberately narrow. It can approve one request or one
/// exact destination for the session, and nothing else: a grant the user did
/// not see is not a grant. The question names the destination and what the
/// operation does, so the answer describes the real capability. It is asked
/// in the chat the request came from, never in whichever chat is visible.
class PromptApprovalChannel final : public core::policy::IApprovalChannel {
public:
    PromptApprovalChannel(ThreadModalHost& modals,
                          std::function<void()> wake,
                          std::function<bool(std::string_view)> has_thread)
        : modals_(modals)
        , wake_(std::move(wake))
        , has_thread_(std::move(has_thread)) {}

    core::policy::ApprovalOutcome request(
        const core::policy::ApprovalRequest& request) override {
        const auto& origin = request.origin;
        if (origin.session_id.empty() || !has_thread_ || !has_thread_(origin.session_id)) {
            // No chat of this interface sent the request, so nobody could
            // see the question. It is denied rather than left hanging.
            return core::policy::ApprovalOutcome::unavailable;
        }
        auto promise = std::make_shared<std::promise<
            std::optional<std::vector<std::pair<std::string, std::string>>>>>();
        auto future = promise->get_future();
        const std::string question = std::format(
            "Allow {} to contact {}:{}?",
            request.subject.id,
            request.resource.host,
            request.resource.port);
        modals_.post_question(core::tools::QuestionRequest{
            .id = core::utils::random_uuid_v4(),
            .questions = {core::tools::QuestionItem{
                .question = question,
                .header = "Network approval",
                .options = {
                    {"Deny", "Block this request."},
                    {"Allow once", "Allow this request only."},
                    {"Allow for this session", "Allow this destination in this chat for up to 12 hours."},
                },
                .body = "The request can send data to this destination, including in its URL. Request contents are not shown.",
            }},
            .session_id = origin.session_id,
            .promise = promise,
        });
        if (wake_) wake_();
        const auto deadline = std::chrono::steady_clock::now() + kApprovalTimeout;
        while (future.wait_for(std::chrono::milliseconds(100)) != std::future_status::ready) {
            const bool stopped = origin.stopped && origin.stopped();
            if (stopped || std::chrono::steady_clock::now() >= deadline) {
                // A question nobody answers must not hold the request open
                // forever: it is withdrawn and the request is denied.
                auto withdrawn = modals_.withdraw_question(origin.session_id, promise);
                if (withdrawn.has_resolution()) withdrawn.resolve();
                return stopped ? core::policy::ApprovalOutcome::cancelled
                               : core::policy::ApprovalOutcome::unavailable;
            }
        }
        const auto answers = future.get();
        if (!answers || answers->size() != 1 || answers->front().first != question)
            return core::policy::ApprovalOutcome::denied;
        const auto& choice = answers->front().second;
        if (choice == "Allow once") return core::policy::ApprovalOutcome::approved_once;
        if (choice == "Allow for this session")
            return core::policy::ApprovalOutcome::approved_for_session;
        return core::policy::ApprovalOutcome::denied;
    }

private:
    // A question nobody answers must not hold a request open forever.
    static constexpr std::chrono::seconds kApprovalTimeout{120};

    ThreadModalHost& modals_;
    std::function<void()> wake_;
    std::function<bool(std::string_view)> has_thread_;
};

} // namespace

RunResult run(RunOptions opts) {
    cpr::Session dummy_session;  // initialise curl

    auto& config_manager     = core::config::ConfigManager::get_instance();
    auto config              = config_manager.get_config();
    // --tools overrides the saved choice for this process only, until the
    // user changes tools in /settings (a newer, equally explicit instruction).
    std::optional<std::string> session_tools_override = opts.startup_tools;
    if (session_tools_override.has_value()) config.builtin_tools = *session_tools_override;
    // Read by the prompt cache watch from worker and timer threads; `config`
    // itself stays UI-thread state.
    std::atomic<core::agent::PromptCacheGuardSettings> prompt_cache_settings{
        core::agent::prompt_cache_guard_settings(config)};
    auto& provider_manager   = core::llm::ProviderManager::get_instance();
    const auto authentication_manager =
        core::auth::AuthenticationManager::create_with_defaults(
            config_manager.get_config_dir());

    core::config::ModelDefaultsPersistence model_defaults{config_manager};
    if (opts.startup_model.has_value()) {
        if (auto applied = core::config::apply_session_model_override(
                config, *opts.startup_model); !applied) {
            core::logging::error("{}", applied.error());
            return {};
        }
    }

    using ModelSelectionMode = tui::ModelSelectionMode;
    using ModelSelectionSnapshot = tui::ModelSelectionSnapshot;

    auto parse_model_selection_mode = [](std::string_view mode) {
        std::string normalized;
        normalized.reserve(mode.size());
        for (const char c : mode) {
            if (!std::isspace(static_cast<unsigned char>(c))
                && c != '-'
                && c != '_') {
                normalized.push_back(static_cast<char>(
                    std::tolower(static_cast<unsigned char>(c))));
            }
        }
        if (normalized == "router") return ModelSelectionMode::Router;
        if (normalized == "auto")   return ModelSelectionMode::Auto;
        return ModelSelectionMode::Manual;
    };

    enum class ApprovalMode {
        Prompt,
        Yolo,
    };

    auto parse_approval_mode = [](std::string_view value) {
        std::string normalized;
        normalized.reserve(value.size());
        for (const char ch : value) {
            if (std::isspace(static_cast<unsigned char>(ch))
                || ch == '-'
                || ch == '_') {
                continue;
            }
            normalized.push_back(static_cast<char>(
                std::tolower(static_cast<unsigned char>(ch))));
        }
        return normalized == "yolo" ? ApprovalMode::Yolo : ApprovalMode::Prompt;
    };

    core::llm::ProviderDescriptorSet registered_providers;
    std::unordered_map<std::string, std::string> provider_default_models;

    for (const auto& [name, pconfig] : config.providers) {
        if (auto provider = core::llm::ProviderFactory::create_provider(name, pconfig)) {
            const auto caps = provider->capabilities();
            provider_manager.register_provider(name, provider);
            registered_providers.insert({name, caps.is_local});
            provider_default_models[name] = pconfig.model;
        }
    }

    std::vector<std::string> sorted_provider_names;
    sorted_provider_names.reserve(registered_providers.size());
    for (const auto& provider : registered_providers) {
        sorted_provider_names.push_back(provider.name);
    }
    std::ranges::sort(sorted_provider_names);

    if (registered_providers.empty()) {
        core::logging::error("Fatal: No providers could be initialised from configuration.");
        return {};
    }

    std::string manual_provider_name = config.default_provider;
    if (!core::llm::contains_provider(registered_providers, manual_provider_name)) {
        manual_provider_name = registered_providers.begin()->name;
    }

    std::string manual_model_name;
    if (const auto it = config.providers.find(manual_provider_name);
        it != config.providers.end()) {
        manual_model_name = it->second.model;
    }

    auto router_engine = std::make_shared<core::llm::routing::RouterEngine>(
        config.router,
        registered_providers);
    auto router_provider_template = std::make_shared<core::llm::providers::RouterProvider>(
        provider_manager,
        router_engine,
        provider_default_models);
    auto router_provider = router_provider_template;

    bool router_available = config.router.enabled && !router_engine->list_policies().empty();

    ModelSelectionMode model_selection_mode = parse_model_selection_mode(config.default_model_selection);
    if ((model_selection_mode == ModelSelectionMode::Router
         || model_selection_mode == ModelSelectionMode::Auto)
        && !router_available) {
        model_selection_mode = ModelSelectionMode::Manual;
    }

    std::string active_router_policy = router_engine->active_policy();
    std::string active_provider_name;
    std::string active_model_name;
    std::string session_effort_value = opts.startup_effort.value_or(std::string{}); // empty => auto/provider default
    // The advisor this session asks for: a model, or "provider/model".
    // Empty => no advisor. The saved setting is the
    // default; --advisor overrides it for this process only.
    std::string session_advisor_value = opts.startup_advisor.value_or(
        config_manager.get_config().advisor_model);
    // The speed this session asks for (FastMode.hpp): --fast for this process,
    // else the saved /fast setting; empty follows each provider's default.
    std::optional<core::llm::Speed> session_speed = opts.startup_speed
        ? opts.startup_speed
        : core::llm::parse_speed(config_manager.get_config().fast_mode);

    std::vector<ModelSelectionSnapshot> recent_model_selections;

    std::shared_ptr<core::llm::LLMProvider> llm_provider;
    if (model_selection_mode == ModelSelectionMode::Router
        || model_selection_mode == ModelSelectionMode::Auto) {
        llm_provider = router_provider;
        active_provider_name = (model_selection_mode == ModelSelectionMode::Auto) ? "auto" : "router";
        active_model_name = active_router_policy.empty()
            ? "policy/<unset>"
            : "policy/" + active_router_policy;
    } else {
        try {
            llm_provider = provider_manager.get_provider(manual_provider_name);
        } catch (const std::exception& e) {
            core::logging::error(
                "Fatal: Could not initialise default provider '{}'. Error: {}",
                manual_provider_name,
                e.what());
            return {};
        }
        active_provider_name = manual_provider_name;
        active_model_name = manual_model_name;
        if (active_model_name.empty() && llm_provider) {
            active_model_name = llm_provider->get_last_model();
        }
    }

    // Providers decide whether live model discovery is supported. For Kimi
    // Code this also refreshes the account-specific K3 context limit.
    core::llm::request_model_catalog_discovery(
        llm_provider,
        {.timeout_ms = 3000});

    bool ui_show_banner = visibility_setting_enabled(config.ui_banner, true);
    bool ui_show_footer = visibility_setting_enabled(config.ui_footer, true);
    bool ui_show_model_info = visibility_setting_enabled(config.ui_model_info, true);
    bool ui_show_context_usage = visibility_setting_enabled(config.ui_context_usage, true);
    bool ui_show_timestamps = visibility_setting_enabled(config.ui_timestamps, true);
    std::atomic_bool ui_show_spinner{
        visibility_setting_enabled(config.ui_spinner, true)};
    bool ui_show_reasoning = visibility_setting_enabled(config.ui_reasoning, true);
    const auto input_height_percent_of = [](const core::config::AppConfig& settings) {
        return settings.ui_input_height_percent > 0 ? settings.ui_input_height_percent
                                                    : core::config::kDefaultInputHeightPercent;
    };
    int ui_input_height_percent = input_height_percent_of(config);
    bool tool_output_expanded = false;

    // The terminal can only be asked for its background here, before FTXUI
    // starts reading the tty, so the answer is kept for later `ui_theme`
    // changes. An explicit theme skips the probe; a later switch to auto then
    // has only COLORFGBG to go on.
    const auto theme_preference_of = [](std::string_view value) {
        return parse_theme_preference(value).value_or(ThemePreference::Auto);
    };
    const std::optional<Theme> detected_terminal_theme =
        theme_preference_of(config.ui_theme) == ThemePreference::Auto
            ? detect_terminal_theme()
            : theme_from_environment();
    const auto apply_theme_setting = [&](std::string_view value) {
        set_active_theme(resolve_theme(theme_preference_of(value), detected_terminal_theme));
    };
    apply_theme_setting(config.ui_theme);

    // One MemorySystem for this TUI process: Agent, MemoryTool, /memory, and
    // thread agents all share it. Not a singleton — owned here and passed down.
    auto memory_system = core::memory::make_memory_system(
        core::memory::MemoryConfig{.tool_recovery = config.tool_recovery});

    // ── Tool registration ───────────────────────────────────────────────────
    auto& tool_manager = core::tools::ToolManager::get_instance();
    std::shared_ptr<core::tools::AskUserQuestionTool> ask_user_tool;
    std::shared_ptr<core::tools::OpenDocumentTool> open_document_tool;
    std::shared_ptr<core::tools::ForkTool> fork_tool;
    auto tool_options = core::tools::agent_builtin_tool_options();
    tool_options.ask_user_question_tool_out = &ask_user_tool;
    tool_options.open_document_tool_out = &open_document_tool;
    tool_options.fork_tool_out = &fork_tool;
    tool_options.memory_store = memory_system->semantic();
    // Skills are workspace-scoped, not cwd-scoped: pass every granted root so
    // the activate_skill schema and Python skill discovery see the whole
    // workspace (executable skills stay limited to the primary by policy).
    tool_options.workspace_roots =
        core::workspace::Workspace::get_instance().ordered_roots();
    core::tools::register_builtin_tools(tool_manager, std::move(tool_options));

    // ── MCP client connections ───────────────────────────────────────────────
    // Background only: servers show as connecting until their handshake ends
    // and their tools join the next request. Startup never waits for them.
    core::mcp::McpConnectionManager::get_instance().connect_all_async(
        config,
        tool_manager,
        llm_provider,
        model_selection_mode == ModelSelectionMode::Manual ? manual_model_name : std::string{});

    // ── Agent ────────────────────────────────────────────────────────────────
    // One session-keyed metrics registry is injected into every Agent. The
    // process composition root also reads it for the exit report.
    auto session_stats_registry =
        core::session::SessionStatsRegistry::shared_instance();
    auto workspace_leases =
        std::make_shared<core::scm::WorkspaceLeaseRegistry>();
    auto agent_session_context = core::context::make_session_context(
        core::workspace::Workspace::get_instance().snapshot(),
        core::context::SessionTransport::cli);
    agent_session_context.steering_policy = opts.steering_policy;
    // Populated by reload_steering() below, once the agent exists: the roots
    // have to be read from the live session context, and there is deliberately
    // only one place that loads steering.
    core::context::SteeringLoadResult steering_context;
    std::string context_sources_label;
    auto agent = std::make_shared<core::agent::Agent>(
        llm_provider,
        tool_manager,
        agent_session_context,
        core::agent::ToolResultStore::default_root(),
        std::shared_ptr<core::power::SleepInhibitor>{},
        session_stats_registry,
        &core::budget::BudgetTracker::get_instance(),
        memory_system,
        workspace_leases);
    agent->set_execution_journal(std::make_shared<core::session::ExecutionJournal>());
    agent->set_active_provider_name(active_provider_name);
    agent->apply_auto_compact_setting(config);
    agent->set_effort_level(session_effort_value);
    agent->set_speed(session_speed);
    agent->apply_tool_setting(config);

    // ── Steering ─────────────────────────────────────────────────────────────
    // Steering is workspace-scoped, not primary-scoped: Fallback mode walks the
    // additional roots when the primary carries none of its own. These three
    // helpers are the *only* place steering is loaded, so every trigger —
    // startup, /workspace change, the /steering picker, the settings panel, the
    // instruction viewer — observes the same roots and the same policy.
    //
    // Roots come from the agent's live session context, never from
    // `agent_session_context`: that is a startup snapshot which nothing
    // refreshes, so reading it after /workspace change reloaded steering
    // against the directory the user had already left.
    auto live_steering_roots = [&agent]() -> std::vector<std::filesystem::path> {
        if (!agent) {
            return {};
        }
        const auto workspace = agent->workspace_snapshot();
        return core::context::collect_steering_roots(
            workspace.primary(), workspace.additional());
    };

    auto reload_steering = [&](const core::context::SteeringPolicy& policy) {
        steering_context = core::context::load_workspace_steering_context(
            live_steering_roots(), policy);
        context_sources_label = join_context_source_labels(steering_context.source_labels);
    };

    auto apply_steering_policy = [&](core::context::SteeringPolicy policy) {
        if (agent) {
            agent->update_session_context([&](core::context::SessionContext& sctx) {
                sctx.steering_policy = policy;
            });
        }
        reload_steering(policy);
    };

    reload_steering(agent_session_context.steering_policy);

    // Set the active model for budget tracking
    if (model_selection_mode == ModelSelectionMode::Router
        || model_selection_mode == ModelSelectionMode::Auto) {
        agent->set_active_model(active_model_name);
    } else if (!manual_model_name.empty()) {
        agent->set_active_model(manual_model_name);
    }

    // ── UI state ─────────────────────────────────────────────────────────────
    auto provider_setup_hint = [&](std::string_view provider_name) -> std::string {
        const auto it = config.providers.find(std::string(provider_name));
        if (it == config.providers.end()) return "";
        return format_provider_setup_hint(
            provider_name, it->second.api_key, it->second.auth_type);
    };

    auto startup_history_message = [&]() {
        if (ui_show_banner) {
            return std::string{};
        }
        std::string summary = format_runtime_status_summary(
            core::llm::provider_display_name(active_provider_name),
            active_model_name,
            static_cast<int>(
                core::mcp::McpConnectionManager::get_instance().configured_count()));
        if (!context_sources_label.empty()) {
            summary += "  —  ";
            summary += context_sources_label;
        }
        if (const auto hint = provider_setup_hint(active_provider_name); !hint.empty()) {
            summary.push_back('\n');
            summary += hint;
        }
        return summary;
    };

    auto selected_messages = std::make_shared<std::vector<UiMessage>>();
    if (const auto message = startup_history_message(); !message.empty()) {
        append_ui_message(*selected_messages, make_system_message(message));
    }

    // Visible composer only. Hidden threads park their draft on ThreadRuntime
    // (same split as ThreadModalHost overlays): one PromptInput, per-tab text.
    std::string input_text;
    int input_cursor_position = 0;
    DoubleEscapeState double_escape_state;
    // Double-press-to-quit confirmation for Ctrl+D on the last remaining
    // thread (empty prompt). Extra tabs close on one empty-prompt Ctrl+D.
    // Stores the key label that armed app exit so the footer hint names
    // the right key, plus the expiry deadline. Ctrl+C quits immediately when idle.
    std::string quit_confirm_key;
    std::chrono::steady_clock::time_point quit_confirm_deadline =
        std::chrono::steady_clock::time_point::min();
    std::mutex  ui_mutex;
    auto direct_shell_state = std::make_shared<DirectShellState>(tool_manager.mutation_observations());
    std::atomic<std::size_t> direct_shell_animation_count{0};
    // Out-of-band quota readings in flight; the status bar's spinner animates.
    std::atomic<std::size_t> quota_reads_in_flight{0};
    struct PendingAuthenticationRecovery {
        ThreadRuntime::Ptr runtime;
        core::llm::AuthenticationRecoveryRequest request;
        core::auth::AuthenticationProviderDescriptor provider;
        std::string retry_text;
        core::agent::Agent::TurnCallbacks retry_callbacks;
    };
    struct AuthenticationRecoveryState {
        std::optional<PendingAuthenticationRecovery> active;
        std::deque<PendingAuthenticationRecovery> queued;
        std::unordered_set<std::string> providers;
        int selected = 0;
    };
    AuthenticationRecoveryState authentication_recovery_state;
    
    // Rate limit tracking for status bar and notifications
    struct RateLimitState {
        core::llm::protocols::RateLimitInfo latest;
        bool quota_notified_limited = false;
        bool quota_notified_low = false;
        bool quota_notified_critical = false;
    };
    RateLimitState rate_limit_state;
    ErrorInbox app_error_inbox;
    ThreadRuntimeRegistry thread_runtimes;
    struct RemoteActivityPanelState {
        bool active = false;
        std::size_t selected = 0;
    };
    RemoteActivityPanelState remote_activity_panel_state;
    Box remote_activity_pill_box{0, -1, 0, -1};
    bool usage_details_panel_active = false;
    Box usage_status_box{0, -1, 0, -1};
    // The review pill shows review (N/M); its detail opens as a footer popover,
    // the same affordance as the usage and workspace pills.
    bool review_details_panel_active = false;
    Box review_status_box{0, -1, 0, -1};
    WorkspaceDetailsPanelState workspace_details_panel_state;
    Box workspace_status_box{0, -1, 0, -1};
    Box security_status_box{0, -1, 0, -1};
    // "MCP servers: N" in the banner opens the connected-server popover.
    McpServersPanelState mcp_servers_panel_state;
    Box mcp_servers_status_box = kEmptyBox;
    Box mcp_servers_popover_box = kEmptyBox;
    // Where the prompt's text sits in the last frame: the wheel there belongs
    // to the prompt, not the transcript. Empty while a panel replaces it.
    Box prompt_input_box = kEmptyBox;
    // The context-sources label ("🤖 AGENTS.md") opens the agent-instructions
    // popover, which drops down from it like the MCP servers one.
    AgentsVisualizerPanelState agents_visualizer_panel_state;
    Box agents_status_box{0, -1, 0, -1};
    Box agents_visualizer_popover_box = kEmptyBox;
    std::vector<Box> agents_tab_hitboxes;
    // Lines of the selected file the popover showed in the last frame.
    int agents_visualizer_page = 1;
    // The status bar's mode pill and the badge's provider/model/effort segments
    // are clickable: each reflects its own hitbox, and a press opens a
    // quick-pick popover that rises from it (the status bar has no room below).
    // Every clickable footer element shows a chevron on hover; the badge
    // segments also lift, and the open one inverts. Guarded by ui_mutex.
    Box mode_badge_box = kEmptyBox;
    Box provider_badge_box = kEmptyBox;
    Box model_badge_box = kEmptyBox;
    Box effort_badge_box = kEmptyBox;
    // "83% Context Left" opens the context popover the same way.
    Box context_status_box = kEmptyBox;
    Box status_quick_pick_box = kEmptyBox;
    std::vector<Box> status_quick_pick_row_boxes;
    tui::StatusQuickPickState status_quick_pick_state;
    // The footer hitbox under the mouse, one of the boxes above or a pill's.
    const Box* hovered_status_box = nullptr;
    // Files opened from a link, a command, or the turn's changes, beside the
    // transcript. Touched only on the UI thread; the flag tells the animation
    // thread to keep a slow redraw going so a file edited on disk refreshes.
    DocumentPaneState document_pane;
    std::atomic<bool> document_pane_open{false};
    std::vector<Box> thread_tab_hitboxes;
    std::vector<std::string> thread_tab_session_ids;
    // A thread renamed in place on its tab (double-click, Option-click, the
    // tab menu or /rename): keys go to the field until Enter, Esc or a click
    // elsewhere. These, like the hitboxes above, are touched only on the UI
    // thread, by the event handler and the renderer.
    struct ThreadTabRename {
        std::string session_id;
        InlineLineEdit edit;
    };
    std::optional<ThreadTabRename> thread_tab_rename;
    ThreadTabClickTracker thread_tab_clicks;
    // A sent prompt being edited in the composer (double-click or Option-click
    // its bubble). Like the tab rename, nothing commits until Enter: Enter
    // rewinds the conversation to that prompt and resends the edited text,
    // Esc restores the draft the composer held. Touched only on the UI thread.
    struct MessageEdit {
        std::string session_id;
        std::string message_id;      // UiMessage being edited (its bubble is marked)
        std::size_t user_ordinal = 0;
        std::size_t history_index = 0;
        std::string original_prompt;
        std::string saved_draft;
        int saved_cursor = 0;
    };
    std::optional<MessageEdit> message_edit;
    ThreadTabMenuState thread_tab_menu;
    Box thread_tab_menu_box = kEmptyBox;
    std::vector<Box> thread_tab_menu_row_boxes;
    std::string hovered_thread_tab;
    // The tab just renamed lights up until this moment (the banner clock
    // repaints at least once a second, which puts it out).
    std::string renamed_thread_tab;
    std::chrono::steady_clock::time_point renamed_thread_tab_until{};
    SelectionClipboardCopier selection_clipboard_copier;
    SelectionDragTracker selection_drag;
    auto screen = App::Fullscreen();
    const auto terminal_env = [](const char* name) -> std::optional<std::string> {
        const char* value = std::getenv(name);
        return value == nullptr ? std::nullopt : std::optional<std::string>(value);
    };
    set_terminal_image_protocol(detect_terminal_image_protocol(
        terminal_env,
        Terminal::ColorSupport() == Terminal::Color::TrueColor));
    set_apple_terminal_widths(detect_apple_terminal_widths(terminal_env));
    // Enable mouse tracking for scrolling and focus.
    screen.TrackMouse(true);
    // By default FTXUI exits the main loop on Ctrl+C even when the component
    // consumes the event (force_handle_ctrl_c_ defaults to true). Disable that
    // so the CatchEvent handler can use Ctrl+C to stop the active terminal
    // command / generation instead of terminating the whole app. If a future
    // event handler ever fails to consume Ctrl+C, FTXUI still exits gracefully
    // because the "!handled" fallback in its dispatch loop remains active.
    screen.ForceHandleCtrlC(false);
    // Auto-copy any text selected via left-click drag to the system clipboard.
    // This is the cross-platform solution: on Linux the Shift+right-click bypass
    // works in xterm-family terminals, but on macOS iTerm2 uses Option/Alt instead.
    // Keep the FTXUI callback non-blocking; selection changes can fire rapidly
    // while dragging/scrolling, and clipboard providers may spawn processes.
    screen.SelectionChange([&screen, &selection_clipboard_copier, &selection_drag]() {
        // FTXUI finalises a selection on every left release, even one that
        // never moved, so a plain click reports the single character under the
        // pointer and would replace the clipboard with it. Only a drag copies.
        if (!selection_drag.dragged()) {
            return;
        }
        selection_clipboard_copier.enqueue(screen.GetSelection());
    });
    std::atomic_bool ui_accepting_events{true};
    // Every substantive UI mutation wakes the event loop and advances this
    // revision. Animation-only frames bypass wake_ui(), allowing the history
    // component to retain one immutable message snapshot across all ticks.
    std::atomic<std::size_t> ui_state_revision{1};
    std::mutex ui_event_post_mutex;
    // Streaming wakes the UI once per delta; merge those into at most ~30
    // redraws a second. Keys and resizes are FTXUI events and stay immediate.
    RedrawThrottle redraw_throttle(kContentRedrawInterval, [&]() {
        std::lock_guard lock(ui_event_post_mutex);
        if (ui_accepting_events.load(std::memory_order_relaxed)) {
            screen.PostEvent(Event::Custom);
        }
    });
    auto wake_ui = [&]() {
        if (!ui_accepting_events.load(std::memory_order_acquire)) {
            return;
        }
        // The revision advances now, so a frame drawn for any reason before
        // the throttled redraw already shows this change.
        ui_state_revision.fetch_add(1, std::memory_order_release);
        redraw_throttle.request();
    };
    // Runs @p task on the UI thread; false once the UI stopped taking work.
    auto post_ui_task = [&](std::function<void()> task) {
        if (!ui_accepting_events.load(std::memory_order_acquire)) {
            return false;
        }
        std::lock_guard lock(ui_event_post_mutex);
        if (!ui_accepting_events.load(std::memory_order_relaxed)) {
            return false;
        }
        screen.Post(std::move(task));
        return true;
    };
    // MCP handshakes finish on background threads; repaint when one does.
    // Detached again before this frame's locals go away, on every exit path.
    auto& mcp_connections = core::mcp::McpConnectionManager::get_instance();
    mcp_connections.set_change_listener([&wake_ui] { wake_ui(); });
    struct McpListenerDetach {
        core::mcp::McpConnectionManager& connections;
        ~McpListenerDetach() { connections.set_change_listener({}); }
    } mcp_listener_detach{mcp_connections};
    auto& remote_activity_hub =
        core::mcp::RemoteActivityHub::get_instance();
    // Owns the whole prompt-editor lifecycle: scratch buffer, backend
    // selection, worker thread and cancellation.
    editor::ExternalEditorController external_editor({
        .wake_ui = [&wake_ui]() { wake_ui(); },
        .with_terminal =
            [&screen](const std::function<void()>& body) { screen.WithRestoredIO(lending_terminal(body))(); },
    });
    // Owns the whole diff-comparer lifecycle: backend selection, session id,
    // worker thread and cancellation.
    viewer::ExternalDiffViewerController diff_comparer({
        .wake_ui = [&wake_ui]() { wake_ui(); },
        .with_terminal =
            [&screen](const std::function<void()>& body) { screen.WithRestoredIO(lending_terminal(body))(); },
    });
    // A note edited in the same configured editor. Its own controller, so the
    // result goes to the note and never into the composer.
    editor::ExternalEditorController notes_editor({
        .wake_ui = [&wake_ui]() { wake_ui(); },
        .with_terminal =
            [&screen](const std::function<void()>& body) { screen.WithRestoredIO(lending_terminal(body))(); },
    });
    // The note being edited (none: a new one) and the hash of the text the
    // editor started from, so an edit never overwrites a change made meanwhile.
    struct PendingNoteEdit {
        std::optional<std::string> id;
        std::uint64_t hash = 0;
    };
    PendingNoteEdit pending_note_edit;
    // Reads and spends the account's banked usage-limit resets for the usage
    // popover, on its own workers.
    UsageResetController usage_resets({.wake_ui = [&wake_ui]() { wake_ui(); }});
    core::logging::Logger::get_instance().use_callback_sink(
        [&thread_runtimes, &app_error_inbox, &wake_ui](core::logging::Level level,
                                                       std::string line,
                                                       std::string session_id) {
            if (level < core::logging::Level::Error) return;
            route_error_to_thread(thread_runtimes, app_error_inbox, session_id,
                                  std::move(line));
            wake_ui();
        });
    TerminalInputModeGuard terminal_input_mode_guard;
    SigintIgnoreGuard sigint_ignore_guard;
    std::atomic<std::size_t> animation_tick = 0;
    std::mutex animation_mutex;
    std::condition_variable animation_cv;
    // Reads @p provider's quota off the UI thread so the status bar shows it
    // before the first reply. The provider tracks the reading's state, which
    // the status bar renders as a spinner, the quota, or a failure mark. The
    // model is the pinned one in Manual mode, otherwise the provider's default.
    auto refresh_quota_in_background = [&](std::shared_ptr<core::llm::LLMProvider> provider) {
        if (!provider) return;
        std::string model = model_selection_mode == ModelSelectionMode::Manual
            ? manual_model_name
            : std::string{};
        quota_reads_in_flight.fetch_add(1, std::memory_order_release);
        animation_cv.notify_one();
        try {
            std::thread(core::utils::DetachedWorkTracker::track(
                [provider = std::move(provider), model = std::move(model),
                 &quota_reads_in_flight, &animation_cv, &wake_ui] {
                    (void)provider->refresh_rate_limit(model);
                    quota_reads_in_flight.fetch_sub(1, std::memory_order_acq_rel);
                    animation_cv.notify_one();
                    wake_ui();
                })).detach();
        } catch (...) {
            // The first reply reports the quota instead.
            quota_reads_in_flight.fetch_sub(1, std::memory_order_acq_rel);
        }
    };
    // The same, once per provider: a thread shown for the first time, or the
    // session's opening provider.
    auto read_quota_once = [&](const std::shared_ptr<core::llm::LLMProvider>& provider) {
        if (provider
            && provider->quota_read_state()
                == core::llm::LLMProvider::QuotaReadState::NotRead) {
            refresh_quota_in_background(provider);
        }
    };
    if (opts.remote_mcp_server_enabled) {
        // Invoked from daemon threads. Capturing run()-local state by reference
        // is safe only because detaching the callback below is a barrier that
        // waits for in-flight invocations; the daemon itself outlives run().
        remote_activity_hub.set_notify_callback([&wake_ui, &animation_cv]() {
            wake_ui();
            animation_cv.notify_one();
        });
    }
    std::function<void()> reset_history_view = [] {};
    // Cancels a pending prompt edit, restoring the composer draft. Assigned
    // once the edit machinery exists; called by paths that replace the
    // conversation or the thread before it is defined.
    std::function<void()> cancel_message_edit_fn = [] {};
    // Scrolls the card with this id to the top of the transcript (a
    // bookmarked reply). Assigned once the history component exists.
    std::function<void(std::string)> reveal_transcript_message = [](std::string) {};
    // Expands a turn's change disclosures and scrolls to that turn on behalf of
    // a host action, so "show me this turn's diffs" reaches the same state a
    // click would, even when the turn is off screen. Assigned once the history
    // component exists.
    std::function<void(const std::vector<std::string>&, std::optional<std::size_t>)>
        reveal_transcript_changes =
            [](const std::vector<std::string>&, std::optional<std::size_t>) {};
    // Whether the configured comparer launches something, which is what makes a
    // file row's "open in comparer" affordance worth drawing. The transcript
    // itself needs no affordance: its rows already open.
    bool diff_comparer_is_external = false;
    auto refresh_diff_comparer = [&]() {
        diff_comparer_is_external = !viewer::select_diff_viewer(
                                        viewer::builtin_diff_comparers(),
                                        config.diff_comparer)
                                         .inline_view();
    };
    refresh_diff_comparer();
    core::commands::CommandExecutor cmd_executor;
    // Load layered prompt skills (global → every workspace root, primary last so
    // it wins collisions) before describe_commands() so skill commands appear in
    // the autocomplete index.
    core::commands::SkillCommandLoader::discover_and_register(
        cmd_executor, core::workspace::Workspace::get_instance().ordered_roots());
    using MentionIndex = std::vector<MentionSuggestion>;
    std::shared_ptr<const MentionIndex> mention_index =
        std::make_shared<const MentionIndex>();
    std::mutex mention_index_mutex;
    auto mention_index_snapshot = [&]() {
        std::lock_guard lock(mention_index_mutex);
        return mention_index;
    };
    std::jthread mention_index_thread;
    std::filesystem::path mention_index_root;
    auto refresh_mention_index = [&]() {
        const auto root = agent->workspace_snapshot().primary();
        if (root == mention_index_root) {
            return;
        }
        mention_index_thread.request_stop();
        if (mention_index_thread.joinable()) {
            mention_index_thread.join();
        }
        mention_index_root = root;
        {
            std::lock_guard lock(mention_index_mutex);
            mention_index = std::make_shared<const MentionIndex>();
        }
        mention_index_thread = std::jthread(
            [root,
             &mention_index,
             &mention_index_mutex,
             &wake_ui](std::stop_token stop_token) {
                auto built = std::make_shared<const MentionIndex>(
                    build_mention_index(root, stop_token));
                if (stop_token.stop_requested()) {
                    return;
                }
                {
                    std::lock_guard lock(mention_index_mutex);
                    mention_index = std::move(built);
                }
                wake_ui();
            });
    };
    refresh_mention_index();
    auto command_index = cmd_executor.describe_commands();
    if (opts.remote_mcp_server_enabled) {
        command_index.push_back(core::commands::CommandDescriptor{
            .name = "/remote",
            .aliases = {},
            .description = "Open inbound MCP client and tool activity.",
            .accepts_arguments = false,
        });
        std::ranges::sort(command_index, {}, &core::commands::CommandDescriptor::name);
    }

    // ── Picker state (shared structure for mention and command pickers) ───────
    // See tui/PickerState.hpp for the struct definition.
    PickerState mention_picker;
    PickerState session_reference_picker;
    PickerState note_reference_picker;
    PickerState command_picker;
    PickerState inline_command_picker;

    // ── Prompt history ────────────────────────────────────────────────────────
    // Persistent history store for input prompts.
    auto history_store = std::make_shared<core::history::PromptHistoryStore>(
        core::history::PromptHistoryStore::default_history_path());
    // Load existing history (silent failure is OK).
    static_cast<void>(history_store->load(nullptr));
    
    // Persistent prompt history with navigation.
    core::history::PersistentPromptHistory prompt_history(history_store);

    const bool command_line_yolo_enabled = opts.startup_trust.trust_all_tools;
    const bool startup_yolo_enabled = command_line_yolo_enabled
        || parse_approval_mode(config.default_approval_mode) == ApprovalMode::Yolo;

    // Session trust rules used for auto-approval in this session.
    // Rules are canonical strings (for example: shell:git, files:write,
    // tool:write_file) and are managed by `/tools` plus the permission overlay.
    std::unordered_set<std::string> startup_session_allow_rules;
    for (const auto& raw_rule : opts.startup_trust.session_allow_rules) {
        const auto normalized = core::permissions::normalize_session_allow_rule(raw_rule);
        if (!normalized.empty()) {
            startup_session_allow_rules.insert(normalized);
        }
    }

    // Thread-owned overlays (questions, permissions). Visibility follows the
    // FTXUI Modal contract: only the currently visible thread paints and
    // receives keys. Hidden threads keep their blocked workers and state.
    ThreadModalHost thread_modals;

    struct ModelPickerState {
        bool active = false;
        int selected = 0; // 0=manual, 1=router, 2=auto
    };
    ModelPickerState model_picker_state;

    struct ModelProviderPickerState {
        bool active = false;
        int selected = 0;
        std::vector<tui::ModelProviderPickerRow> providers;
        bool previous_model_available = false;
    };
    ModelProviderPickerState model_provider_picker_state;

    struct ProviderModelPickerState {
        bool active = false;
        int selected = 0;
        std::string provider_name;
        std::vector<tui::ModelPickerRow> models;
        /// recent_model_selections entry Ctrl+P/Ctrl+N moved to; nullopt
        /// while the walk is on the current model.
        std::optional<std::size_t> history_position;
        tui::ProviderModelPickerKeys keys;
        /// How fresh the list is; drives the chip and its spinner.
        tui::ModelCatalogStatus catalog_status;
    };
    ProviderModelPickerState provider_model_picker_state;
    // Set while the picker chooses a model for something other than the
    // conversation (see ModelPickerSink); spans its provider and model pages.
    // Guarded by ui_mutex like the rest of the picker state.
    std::optional<tui::ModelPickerSink> model_picker_sink;
    // The sink's own current model, nullopt when the picker serves /model.
    const auto model_picker_target = [&]() -> std::optional<tui::ModelSelectionSnapshot> {
        std::lock_guard lock(ui_mutex);
        if (!model_picker_sink) return std::nullopt;
        return model_picker_sink->current;
    };
    // Ends the sink's turn; the caller runs choose or cancel outside the lock.
    const auto take_model_picker_sink = [&]() {
        std::lock_guard lock(ui_mutex);
        return std::exchange(model_picker_sink, std::nullopt);
    };

    struct CommandOptionPickerState {
        bool active = false;
        int selected = 0;
        std::string command_name;
        std::string title;
        std::string current_value;
        std::string help_text;
        std::vector<tui::OptionPickerRow> options;
        std::function<std::string(std::string_view)> on_select = {};
        bool prefill_input = false;
        bool return_to_files = false;
        bool return_to_settings = false;
    };
    CommandOptionPickerState command_option_picker_state;

    struct ProviderPickerState {
        bool active = false;
        int selected = 0;
        std::vector<std::string> providers;
        std::function<void(std::optional<std::string>)> on_select;
    };
    ProviderPickerState provider_picker_state;

    struct ReviewPickerState {
        bool active = false;
        int selected = 0;
        ReviewPickerMode mode = ReviewPickerMode::SelectTarget;
        std::string input_text;
        std::vector<ReviewBaseRef> base_refs;
        std::vector<ReviewBaseRef> filtered_base_refs;
        int selected_base_ref = 0;
        std::function<void(std::optional<std::string>)> on_select;
    };
    ReviewPickerState review_picker_state;

    auto refresh_review_base_refs_locked = [&]() {
        review_picker_state.filtered_base_refs =
            filter_review_base_refs(review_picker_state.base_refs, review_picker_state.input_text);
        if (review_picker_state.filtered_base_refs.empty()) {
            review_picker_state.selected_base_ref = 0;
        } else {
            review_picker_state.selected_base_ref = std::clamp(
                review_picker_state.selected_base_ref,
                0,
                static_cast<int>(review_picker_state.filtered_base_refs.size()) - 1);
        }
    };

    // /review live state lives on ThreadRuntime (ReviewActivity), the same
    // mailbox as prompt drafts and turn_active. The footer popover is visible-
    // thread chrome and closes when the user leaves that thread.

    struct LocalModelPickerState {
        bool active = false;
        int selected = 0;
        std::filesystem::path current_dir;
        std::vector<tui::LocalModelEntry> entries;
    };
    LocalModelPickerState local_model_picker_state;

    // Reusable filesystem browser. The confirmation callback lives *beside* the
    // state rather than inside it: the component stays free of application
    // concerns, and the per-frame state snapshot stays a cheap value copy.
    FileSystemPickerState file_picker_state;
    std::function<void(const std::filesystem::path&, std::string_view)> file_picker_on_confirm;

    SessionPickerState session_picker_state;
    // The project's notebook (/note, Ctrl+Q).
    NotesPanelState notes_panel_state;

    // The prompt history as threads (/prompts, Ctrl+T).
    PromptsPickerState prompts_picker_state;
    // Bookmarks (/bookmarks, /bookmark reply).
    BookmarksPanelState bookmarks_panel_state;

    RewindPickerState rewind_picker_state;
    const auto code_run_script_directory = select_code_run_script_directory(
        opts.landrun_mode,
        opts.landrun_environment.runtime_root,
        std::filesystem::temp_directory_path());
    CodeBlockRunServices code_block_run_services(CodeBlockRunDependencies{
        .runner = core::code::make_interactive_code_runner(),
        .working_directory = [&agent] { return agent->workspace_snapshot().primary(); },
        .script_directory = code_run_script_directory,
        .landrun_policy = [&agent,
                           mode = opts.landrun_mode,
                           compiler = core::landrun::LandrunPolicyCompiler(
                               std::move(opts.landrun_environment))] {
            // Code blocks are agent-authored, so they get the same subtraction
            // the shell does: when the host can enforce it, the kernel decides
            // what is off limits while steering is withheld.
            return core::tools::SteeringEnforcement::for_context(
                       agent->session_context_snapshot())
                .child_policy(compiler.build(agent->workspace_snapshot(), mode));
        },
        .with_restored_terminal = [&screen](std::function<void()> task) {
            auto closure = screen.WithRestoredIO(lending_terminal(std::move(task)));
            closure();
        },
        .copy_to_clipboard = core::commands::copy_text_to_clipboard,
        .transcript_directory = std::filesystem::temp_directory_path()
            / "filo" / "code-runs",
    });
    CodeBlockRunnerController code_block_runner(code_block_run_services);

    struct ConversationSearchState {
        bool active = false;
        std::string query;
        int selected = 0;
        std::vector<tui::ConversationSearchHit> hits;
    };
    ConversationSearchState conversation_search_state;

    // Question/permission state lives in thread_modals so each live thread
    // can wait independently, like a tmux window.

    struct SettingsChoice {
        std::string value;
        std::string label;
    };

    struct SettingsDefinition {
        core::config::ManagedSettingKey key;
        std::string category;
        std::string label;
        std::string description;
        std::vector<SettingsChoice> choices;
        // Set when the value can also be typed (E in the panel).
        std::optional<SettingsCustomInput> custom = std::nullopt;
    };

    struct SettingsPanelState {
        bool active = false;
        std::optional<std::size_t> open_category;
        int selected = 0;          // row within the drilled-in category
        int category_selected = 0; // row within the category overview
        core::config::SettingsScope scope = core::config::SettingsScope::User;
        std::string status_message;
        SettingsTextEntry text_entry; // typing a custom value for the selected row
    };
    SettingsPanelState settings_panel_state;

    int current_mode_idx = 0;
    std::vector<std::pair<std::string, Color>> modes;
    modes.reserve(core::agent::kAgentModes.size());
    for (const auto &descriptor : core::agent::kAgentModes) {
      const Color mode_color = [&]() -> Color {
        switch (descriptor.mode) {
        case core::agent::AgentMode::Auto:
          return Color::Magenta;
        case core::agent::AgentMode::Build:
          return Color::Blue;
        case core::agent::AgentMode::Debug:
          return FillWarn;
        case core::agent::AgentMode::Research:
          return Color::Green;
        case core::agent::AgentMode::Execute:
          return Color::Red;
        }
        return Color::Blue;
      }();
      modes.emplace_back(descriptor.name, mode_color);
    }
    auto normalize_mode = [](std::string mode) {
      return std::string(
          core::agent::to_string(core::agent::agent_mode_from_string(mode)));
    };
    {
        const std::string desired_mode = normalize_mode(config.default_mode);
        for (std::size_t i = 0; i < modes.size(); ++i) {
            if (modes[i].first == desired_mode) {
                current_mode_idx = static_cast<int>(i);
                break;
            }
        }
    }
    agent->set_mode(modes[current_mode_idx].first);
    // Points the mode pill at `mode` and sets it on the agent; an unknown
    // name changes nothing.
    auto switch_agent_mode = [&](std::string_view mode) {
        for (std::size_t i = 0; i < modes.size(); ++i) {
            if (modes[i].first == mode) {
                current_mode_idx = static_cast<int>(i);
                agent->set_mode(modes[i].first);
                return;
            }
        }
    };

    std::vector<SettingsDefinition> settings_definitions;
    {
        std::vector<SettingsChoice> mode_choices;
        mode_choices.reserve(modes.size());
        for (const auto& [mode_name, _] : modes) {
            mode_choices.push_back(SettingsChoice{
                .value = mode_name,
                .label = mode_name,
            });
        }

        std::vector<SettingsChoice> router_policy_choices;
        for (const auto& policy_name : router_engine->list_policies()) {
            router_policy_choices.push_back(SettingsChoice{
                .value = policy_name,
                .label = policy_name,
            });
        }

        const auto visibility_choices = []() {
            return std::vector<SettingsChoice>{
                SettingsChoice{.value = "show", .label = "Show"},
                SettingsChoice{.value = "hide", .label = "Hide"},
            };
        };

        settings_definitions.push_back(SettingsDefinition{
            .key = core::config::ManagedSettingKey::DefaultMode,
            .category = "General",
            .label = "Start Mode",
            .description = "The agent mode Filo should start in for this scope.",
            .choices = std::move(mode_choices),
        });
        settings_definitions.push_back(SettingsDefinition{
            .key = core::config::ManagedSettingKey::DefaultApprovalMode,
            .category = "General",
            .label = "Approval Mode",
            .description = "PROMPT asks before sensitive tools. YOLO auto-approves them.",
            .choices = {
                SettingsChoice{.value = "prompt", .label = "PROMPT"},
                SettingsChoice{.value = "yolo", .label = "YOLO"},
            },
        });
        std::vector<SettingsChoice> mid_turn_submit_choices;
        for (const auto& option : mid_turn_submit_options()) {
            mid_turn_submit_choices.push_back(SettingsChoice{
                .value = std::string(option.token),
                .label = std::string(option.label),
            });
        }
        settings_definitions.push_back(SettingsDefinition{
            .key = core::config::ManagedSettingKey::MidTurnSubmit,
            .category = "General",
            .label = "Mid-Turn Submit",
            .description = "What Enter does while a turn is running. Steer redirects the active "
                           "turn; Queue lets it finish and runs your message next. Option+Enter "
                           "always does the other.",
            .choices = std::move(mid_turn_submit_choices),
        });
        // Driven by the editor catalog, so a new backend shows up here (and only
        // on the platforms that ship it) without touching the settings pane.
        std::vector<SettingsChoice> prompt_editor_choices;
        for (const auto& descriptor : editor::builtin_prompt_editors().descriptors()) {
            prompt_editor_choices.push_back(SettingsChoice{
                .value = std::string(descriptor.id),
                .label = std::string(descriptor.label),
            });
        }
        settings_definitions.push_back(SettingsDefinition{
            .key = core::config::ManagedSettingKey::PromptEditor,
            .category = "General",
            .label = "Prompt Editor",
            .description = "Editor opened by Ctrl+G for the current prompt draft.",
            .choices = std::move(prompt_editor_choices),
        });
        // Driven by the comparer catalog, so a new backend shows up here (and
        // only on the platforms that ship it) without touching the settings
        // pane. The built-in choice is not a catalog entry: nothing is launched
        // for it, the transcript already renders every diff.
        std::vector<SettingsChoice> diff_comparer_choices{SettingsChoice{
            .value = std::string(viewer::builtin_diff_comparer_descriptor().id),
            .label = std::string(viewer::builtin_diff_comparer_descriptor().label),
        }};
        for (const auto& descriptor : viewer::builtin_diff_comparers().descriptors()) {
            diff_comparer_choices.push_back(SettingsChoice{
                .value = std::string(descriptor.id),
                .label = std::string(descriptor.label),
            });
        }
        settings_definitions.push_back(SettingsDefinition{
            .key = core::config::ManagedSettingKey::DiffComparer,
            .category = "General",
            .label = "Diff Comparer",
            .description = "Where Ctrl+X and /changes open a turn's file changes.",
            .choices = std::move(diff_comparer_choices),
        });
        settings_definitions.push_back(SettingsDefinition{
            .key = core::config::ManagedSettingKey::DefaultRouterPolicy,
            .category = "Routing",
            .label = "Default Policy",
            .description = "Pick the router policy new Router/Auto sessions should start from.",
            .choices = std::move(router_policy_choices),
        });
        settings_definitions.push_back(SettingsDefinition{
            .key = core::config::ManagedSettingKey::UiBanner,
            .category = "UI",
            .label = "Startup Banner",
            .description = "Show or hide the Filo banner on startup and after /clear.",
            .choices = visibility_choices(),
        });
        settings_definitions.push_back(SettingsDefinition{
            .key = core::config::ManagedSettingKey::UiFooter,
            .category = "UI",
            .label = "Footer",
            .description = "Show or hide the footer with session status and context info.",
            .choices = visibility_choices(),
        });
        settings_definitions.push_back(SettingsDefinition{
            .key = core::config::ManagedSettingKey::UiModelInfo,
            .category = "UI",
            .label = "Model Badge",
            .description = "Show or hide the active provider/model badge in the footer.",
            .choices = visibility_choices(),
        });
        settings_definitions.push_back(SettingsDefinition{
            .key = core::config::ManagedSettingKey::UiContextUsage,
            .category = "UI",
            .label = "Context Meter",
            .description = "Show or hide the context usage indicator in the footer.",
            .choices = visibility_choices(),
        });
        settings_definitions.push_back(SettingsDefinition{
            .key = core::config::ManagedSettingKey::UiTimestamps,
            .category = "UI",
            .label = "Message Timestamps",
            .description = "Show or hide timestamps on user messages.",
            .choices = visibility_choices(),
        });
        settings_definitions.push_back(SettingsDefinition{
            .key = core::config::ManagedSettingKey::UiSpinner,
            .category = "UI",
            .label = "Activity Spinner",
            .description = "Show or hide the animated spinner while Filo is working.",
            .choices = visibility_choices(),
        });
        settings_definitions.push_back(SettingsDefinition{
            .key = core::config::ManagedSettingKey::UiReasoning,
            .category = "UI",
            .label = "Reasoning",
            .description = "Show or hide the model's collapsible thinking/analyzing disclosure.",
            .choices = visibility_choices(),
        });
        std::vector<SettingsChoice> theme_choices;
        for (const auto& option : theme_preference_options()) {
            theme_choices.push_back(SettingsChoice{
                .value = std::string(option.token),
                .label = std::string(option.label),
            });
        }
        settings_definitions.push_back(SettingsDefinition{
            .key = core::config::ManagedSettingKey::UiTheme,
            .category = "UI",
            .label = "Theme",
            .description = "Colours for a dark or light terminal. Auto asks the terminal at startup.",
            .choices = std::move(theme_choices),
        });
        std::vector<SettingsChoice> input_height_choices;
        for (const auto preset : input_height_presets()) {
            input_height_choices.push_back(SettingsChoice{
                .value = std::string(preset),
                .label = describe_input_height_setting(preset),
            });
        }
        settings_definitions.push_back(SettingsDefinition{
            .key = core::config::ManagedSettingKey::UiInputHeight,
            .category = "UI",
            .label = "Prompt Height",
            .description = "How much of the terminal height the prompt box may grow to "
                           "for a multi-line prompt before it scrolls. E types a custom share.",
            .choices = std::move(input_height_choices),
            .custom = input_height_custom_input(),
        });
        std::vector<SettingsChoice> auto_compact_choices;
        for (const auto preset : auto_compact_presets()) {
            auto_compact_choices.push_back(SettingsChoice{
                .value = std::string(preset),
                .label = describe_auto_compact_setting(preset),
            });
        }
        settings_definitions.push_back(SettingsDefinition{
            .key = core::config::ManagedSettingKey::AutoCompactThreshold,
            .category = "Session",
            .label = "Auto-Compaction",
            .description = "When the conversation is summarised, as a share of the model's "
                           "context window. E types a custom share or token count.",
            .choices = std::move(auto_compact_choices),
            .custom = auto_compact_custom_input(),
        });
        settings_definitions.push_back(SettingsDefinition{
            .key = core::config::ManagedSettingKey::ContextCompression,
            .category = "Session",
            .label = "Tool Compression",
            .description = "How tool output is compacted before it enters context. Light and above "
                           "can select verbatim excerpts from oversized web search and fetched pages.",
            .choices = {
                SettingsChoice{.value = "off",   .label = "Off"},
                SettingsChoice{.value = "light", .label = "Light"},
                SettingsChoice{.value = "full",  .label = "Full"},
                SettingsChoice{.value = "ultra", .label = "Ultra"},
            },
        });
        settings_definitions.push_back(SettingsDefinition{
            .key = core::config::ManagedSettingKey::PromptCacheGuardTokens,
            .category = "Session",
            .label = "Cold-Cache Guard",
            .description = "Context size from which a prompt asks before re-sending an "
                           "expired provider cache. 0 = never ask.",
            .choices = {
                SettingsChoice{.value = "0",      .label = "Disabled"},
                SettingsChoice{.value = "50000",  .label = "50k"},
                SettingsChoice{.value = "100000", .label = "100k (Default)"},
                SettingsChoice{.value = "200000", .label = "200k"},
            },
        });
        settings_definitions.push_back(SettingsDefinition{
            .key = core::config::ManagedSettingKey::PromptCacheNoticeSeconds,
            .category = "Session",
            .label = "Cache Expiry Notice",
            .description = "How long before an idle session's cache expires Filo offers to "
                           "keep it warm or compact. Automatic: a tenth of the cache "
                           "lifetime, at least 1 min (1 min for 5 min, 6 min for 1 h). "
                           "0 = no notice.",
            .choices = {
                SettingsChoice{.value = std::string(core::config::kPromptCacheNoticeAutomatic),
                               .label = "Automatic (Default)"},
                SettingsChoice{.value = "0",   .label = "Disabled"},
                SettingsChoice{.value = "30",  .label = "30 s before"},
                SettingsChoice{.value = "60",  .label = "1 min before"},
                SettingsChoice{.value = "120", .label = "2 min before"},
            },
        });
        settings_definitions.push_back(SettingsDefinition{
            .key = core::config::ManagedSettingKey::PromptCacheKeepWarm,
            .category = "Session",
            .label = "Cache Keep-Warm",
            .description = "At the expiry notice, ask or act without asking. Auto renews the "
                           "cache a few times, more often the longer the conversation (a "
                           "return is likelier), then asks. "
                           "Compact writes a summary from the warm cache and uses it only if "
                           "you come back after the cache has expired.",
            .choices = {
                SettingsChoice{.value = std::string(core::agent::kPromptCacheKeepWarmAsk),
                               .label = "Ask (Default)"},
                SettingsChoice{.value = std::string(core::agent::kPromptCacheKeepWarmAuto),
                               .label = "Auto"},
                SettingsChoice{.value = std::string(core::agent::kPromptCacheKeepWarmCompact),
                               .label = "Compact while idle"},
            },
        });
        settings_definitions.push_back(SettingsDefinition{
            .key = core::config::ManagedSettingKey::ForkTabAutoClose,
            .category = "Session",
            .label = "Close Finished Forks",
            .description = "When the tab of a fork the model started closes by itself, once "
                           "the fork delivered and nobody touched its tab. Its dot empties as "
                           "the time runs out. Tabs you opened, switched to or wrote in, /fork "
                           "copies, and forks still working, asking, halted or blocked stay. "
                           "/resume reopens a closed one.",
            .choices = {
                SettingsChoice{.value = std::string(kForkTabAutoCloseOff), .label = "Never"},
                SettingsChoice{.value = "60",   .label = "After 1 min"},
                SettingsChoice{.value = "180",  .label = "After 3 min (Default)"},
                SettingsChoice{.value = "600",  .label = "After 10 min"},
                SettingsChoice{.value = "1800", .label = "After 30 min"},
            },
        });
        settings_definitions.push_back(SettingsDefinition{
            .key = core::config::ManagedSettingKey::WorkParallelForks,
            .category = "Work mode",
            .label = "Forks at Once",
            .description = "How many queued notes or list items work mode (/note work) keeps "
                           "working at the same time, each a fork on its own branch. More finishes "
                           "sooner and spends quota faster.",
            .choices = {
                SettingsChoice{.value = "1", .label = "1"},
                SettingsChoice{.value = "2", .label = "2 (Default)"},
                SettingsChoice{.value = "3", .label = "3"},
                SettingsChoice{.value = "4", .label = "4"},
            },
        });
        settings_definitions.push_back(SettingsDefinition{
            .key = core::config::ManagedSettingKey::WorkListMode,
            .category = "Work mode",
            .label = "Work Lists",
            .description = "A queued note with several task boxes (the week's work items). In order: "
                           "one fork per item, each starting from the branch of the item before, and "
                           "the list waits when an item does not deliver. Parallel: one fork per item, "
                           "side by side, from the checkout. Whole note: one fork does the list.",
            .choices = {
                SettingsChoice{.value = "in_order", .label = "Item by item, in order (Default)"},
                SettingsChoice{.value = "parallel", .label = "Item by item, in parallel"},
                SettingsChoice{.value = "whole",    .label = "Whole note in one fork"},
            },
        });
        settings_definitions.push_back(SettingsDefinition{
            .key = core::config::ManagedSettingKey::WorkPick,
            .category = "Work mode",
            .label = "Pick Notes",
            .description = "During a run with an end time (/note work until 07:30), when the queue "
                           "is empty, let the model pick open notes nobody queued (at most 6 a run). The "
                           "report marks what it picked and why.",
            .choices = {
                SettingsChoice{.value = "on",  .label = "On (Default)"},
                SettingsChoice{.value = "off", .label = "Off: only what I queue"},
            },
        });
        settings_definitions.push_back(SettingsDefinition{
            .key = core::config::ManagedSettingKey::WorkEndTime,
            .category = "Work mode",
            .label = "End Time",
            .description = "When a run started from the notes panel (U) or with /note work until "
                           "stops: forks are "
                           "stopped and checkpointed, and a report note is written. /note work "
                           "until <time> overrides it.",
            .choices = {
                SettingsChoice{.value = "06:00", .label = "06:00"},
                SettingsChoice{.value = "07:00", .label = "07:00"},
                SettingsChoice{.value = "07:30", .label = "07:30 (Default)"},
                SettingsChoice{.value = "08:00", .label = "08:00"},
                SettingsChoice{.value = "09:00", .label = "09:00"},
            },
        });
        settings_definitions.push_back(SettingsDefinition{
            .key = core::config::ManagedSettingKey::SessionRetentionDays,
            .category = std::string(kStorageSettingsCategory),
            .label = "Conversation Retention",
            .description = "Delete saved conversations idle this long, with their revert history, "
                           "journal and tool output. Renamed and bookmarked conversations are kept. "
                           "User settings only; applied when Filo starts.",
            .choices = {
                SettingsChoice{.value = "0",   .label = "Keep forever (Default)"},
                SettingsChoice{.value = "30",  .label = "30 days"},
                SettingsChoice{.value = "90",  .label = "90 days"},
                SettingsChoice{.value = "180", .label = "180 days"},
                SettingsChoice{.value = "365", .label = "1 year"},
            },
        });
        settings_definitions.push_back(SettingsDefinition{
            .key = core::config::ManagedSettingKey::RevertHistoryDays,
            .category = std::string(kStorageSettingsCategory),
            .label = "Revert History",
            .description = "Delete the file checkpoints behind /revert once a conversation has been "
                           "idle this long; /revert then relies on saved diffs. User settings only; "
                           "applied when Filo starts.",
            .choices = {
                SettingsChoice{.value = "1",  .label = "1 day"},
                SettingsChoice{.value = std::to_string(
                                   core::session::kDefaultRevertHistoryRetention.count()),
                               .label = "7 days (Default)"},
                SettingsChoice{.value = "30", .label = "30 days"},
                SettingsChoice{.value = "0",  .label = "Keep with the conversation"},
            },
        });
        // Choices come from the shared steering-mode table, so this panel can
        // never offer a token that parse_steering_policy() would misread as a
        // path. Custom file/directory steering stays CLI- and command-only
        // because it is parameterized by a path, not a mode.
        std::vector<SettingsChoice> steering_mode_choices;
        for (const auto& option : core::context::steering_mode_options()) {
            steering_mode_choices.push_back(SettingsChoice{
                .value = std::string(option.token),
                .label = std::string(option.label),
            });
        }
        settings_definitions.push_back(SettingsDefinition{
            .key = core::config::ManagedSettingKey::SteeringMode,
            .category = "Context",
            .label = "Steering Mode",
            .description = "Which project steering files load. Fallback walks the workspace "
                           "roots in order and uses the first one that has any.",
            .choices = std::move(steering_mode_choices),
        });
    }

    // Categories in first-appearance order, so registering a setting is the
    // only step needed to give it a home in the /settings overview.
    std::vector<std::string> settings_categories;
    for (const auto& definition : settings_definitions) {
        if (std::ranges::find(settings_categories, definition.category)
            == settings_categories.end()) {
            settings_categories.push_back(definition.category);
        }
    }
    // These categories own their own pages. Memory uses the same store-wide
    // picker as /memory, independent of the selected config overlay.
    settings_categories.emplace_back(kEffortSettingsCategory);
    settings_categories.emplace_back(kAgentsSettingsCategory);
    settings_categories.emplace_back(kToolsSettingsCategory);
    settings_categories.emplace_back(kMemorySettingsCategory);
    const auto is_effort_category = [&](std::size_t category) {
        return settings_categories[category] == kEffortSettingsCategory;
    };
    const auto is_agents_category = [&](std::size_t category) {
        return settings_categories[category] == kAgentsSettingsCategory;
    };
    const auto is_tools_category = [&](std::size_t category) {
        return settings_categories[category] == kToolsSettingsCategory;
    };

    // Overview blurbs; a category without one still renders, with its setting
    // count as the only description.
    const auto settings_category_description = [](std::string_view category) -> std::string {
        static const std::unordered_map<std::string, std::string> kBlurbs = {
            {"General", "Startup behaviour, approvals and the external tools Filo opens."},
            {"Routing", "The router policy new Router/Auto sessions start from."},
            {"UI", "What the interface shows: banner, footer, badges and disclosures."},
            {"Session", "How conversation context is summarised and compacted."},
            {std::string(kMemorySettingsCategory),
             "Recall, automatic capture, Insights and maintenance across projects in this memory store."},
            {std::string(kStorageSettingsCategory),
             "What saved conversations occupy on disk, and how long they and their revert "
             "history are kept."},
            {"Context", "Which project steering files load into the prompt."},
            {"Work mode",
             "How queued notes become forks (/note work): how many at once, how a list of work "
             "items is split, and what a run with an end time picks and when it ends."},
            {std::string(kEffortSettingsCategory),
             "The reasoning effort every provider starts from, each provider's own, and "
             "whether the footer names it."},
            {std::string(kAgentsSettingsCategory),
             "Which model and effort each subagent runs on, /review included."},
            {std::string(kToolsSettingsCategory),
             "The built-in tools the model is offered, from the shell alone to every tool, "
             "and whether each MCP server's tools load up front or on demand."},
        };
        const auto it = kBlurbs.find(std::string(category));
        return it == kBlurbs.end() ? std::string{} : it->second;
    };

    // Definition indices of one category, in registration order: the rows of
    // the drilled-in level of /settings.
    const auto settings_indices_in_category = [&](std::size_t category) {
        std::vector<int> indices;
        for (int i = 0; i < static_cast<int>(settings_definitions.size()); ++i) {
            if (settings_definitions[static_cast<std::size_t>(i)].category
                == settings_categories[category]) {
                indices.push_back(i);
            }
        }
        return indices;
    };

    // ── Session management ────────────────────────────────────────────────────
    auto session_store = std::make_shared<core::session::SessionStore>(
        core::session::SessionStore::default_sessions_dir());

    // Tab names derive from the owning thread's workspace.
    const auto project_base_name_for = [](const std::filesystem::path& root) {
        const auto leaf = root.filename().string();
        return leaf.empty() ? std::string{"thread"} : leaf;
    };

    std::string session_id          = core::session::SessionStore::generate_id();
    std::string session_name;       // optional user-assigned name (/rename)
    std::string session_created_at  = core::session::SessionStore::now_iso8601();
    std::string session_file_path;  // computed after first save
    core::session::GoalManager goal_manager{&core::session::SessionStore::now_iso8601};
    // Graph-based goal engine (/goal plan|run|graph|replan). Constructed lazily
    // on first use so it can capture the fully-built command context.
    std::shared_ptr<core::goal::GoalEngine> goal_engine;
    std::string pending_goal_graph_snapshot;
    // If resuming, compute the path now so we can return it in RunResult.
    auto compute_session_path = [&]() {
        core::session::SessionData tmp;
        tmp.session_id  = session_id;
        tmp.created_at  = session_created_at;
        session_file_path = session_store->compute_path(tmp).string();
    };

    // Resolve the startup session from --resume or --continue.
    // --resume wins over --continue if both are somehow set.
    std::optional<core::session::SessionData> startup_data;
    std::string missing_session_label;   // non-empty → warn when not found
    if (opts.resume_session_id.has_value()) {
        const auto& req = *opts.resume_session_id;
        startup_data = req.empty()
            ? session_store->load_most_recent()
            : session_store->load(req);
        missing_session_label = req.empty()
            ? std::string("most recent")
            : std::string(req);
    } else if (opts.continue_last) {
        // --continue scopes to the current project: only sessions whose
        // working_dir matches the current directory are candidates.  If none
        // exist we start a fresh session silently (no warning).
        startup_data = session_store->load_most_recent_for_project(
            std::filesystem::current_path().string());
    }

    core::session::ActiveSessionLeaseManager session_leases{*session_store};
    if (startup_data.has_value()) {
        auto lease = session_leases.reserve(*startup_data);
        if (lease) {
            lease->commit();
        } else {
            append_ui_message(*selected_messages, make_warning_message(std::format(
                "Session '{}' was not resumed because {}. Starting a fresh session instead.",
                startup_data->session_id,
                lease.error())));
            startup_data.reset();
            missing_session_label.clear();
        }
    }

    if (startup_data.has_value()) {
        auto& data = *startup_data;
        session_id         = data.session_id;
        session_name       = data.name;
        session_created_at = data.created_at;
        goal_manager.restore(data.goal);
        // Deferred: the engine is built on first /goal use, so stash the blob
        // and rehydrate it then.
        pending_goal_graph_snapshot =
            data.goal_graph.has_value() ? data.goal_graph->snapshot : std::string{};
        agent->restore_todos(data.todos);

        // Restore agent state.
        agent->set_session_id(data.session_id);
        agent->load_history(std::move(data.messages), data.context_summary, data.mode);
        agent->restore_session_memory(data.memory);
        agent->restore_prompt_cache(data);
        data.messages = agent->get_history();
        agent->set_session_goal(goal_manager.active_goal());

        // Align mode picker.
        for (std::size_t i = 0; i < modes.size(); ++i) {
            if (modes[i].first == data.mode) {
                current_mode_idx = static_cast<int>(i);
                break;
            }
        }

        // Restore session file path.
        session_file_path = session_store->compute_path(data).string();

        *selected_messages = build_resumed_ui_messages(
            data,
            SessionReplayOptions{.include_continue_hint = true});

        // Warn when a resumed session originated in a different project than
        // the current directory: the agent's history references the old paths
        // but tools will act on the current directory. This is almost never
        // intended, so surface it prominently instead of resuming silently.
        if (auto notice = core::session::SessionStore::working_dir_mismatch_notice(
                data.working_dir, agent->workspace_snapshot().primary().string());
            notice.has_value()) {
            append_ui_message(*selected_messages, make_warning_message(std::move(*notice)));
        }
        if (auto notice = core::session::SessionStore::memory_store_mismatch_notice(
                data.memory, agent->session_memory().store);
            notice.has_value()) {
            append_ui_message(*selected_messages, make_warning_message(std::move(*notice)));
        }
    } else if (!missing_session_label.empty()) {
        // --resume pointed at something that doesn't exist — warn the user.
        append_ui_message(*selected_messages, make_warning_message(
            std::format("Session '{}' not found. Starting a fresh session.",
                missing_session_label)));
    }

    compute_session_path();
    if (!session_leases.retain()) {
        core::session::SessionData fresh_session;
        fresh_session.session_id = session_id;
        fresh_session.created_at = session_created_at;
        auto lease = session_leases.reserve(fresh_session);
        if (!lease) {
            core::logging::error(
                "Could not reserve fresh session '{}': {}",
                session_id, lease.error());
            return {};
        }
        lease->commit();
    }
    // What saved conversations occupy, shown under /settings → Storage. Walking
    // the revert history can take seconds, so it is measured in the background
    // each time /settings opens, never on the UI thread.
    std::mutex storage_usage_mutex;
    std::optional<core::session::StorageUsage> storage_usage;
    std::atomic_bool storage_usage_measuring{false};
    std::jthread storage_usage_probe;
    const auto measure_storage_usage = [&] {
        if (storage_usage_measuring.exchange(true)) return;
        storage_usage_probe = std::jthread([&, store = session_store](std::stop_token stop) {
            auto usage = core::session::measure_storage(*store, stop);
            if (!stop.stop_requested()) {
                std::lock_guard lock(storage_usage_mutex);
                storage_usage = usage;
            }
            storage_usage_measuring.store(false);
            wake_ui();
        });
    };
    const auto storage_usage_snapshot = [&] {
        std::lock_guard lock(storage_usage_mutex);
        return storage_usage;
    };

    // Started only now: the session being resumed holds its lease, so the
    // pass cannot delete what this process is about to use. Exiting stops it
    // between two items and waits for the current one.
    std::jthread storage_retention([store = session_store,
                                    policy = core::session::RetentionPolicy{
                                        .sessions = core::session::parse_retention_days(
                                            config_manager.get_settings_overlay(
                                                core::config::SettingsScope::User).session_retention_days,
                                            std::nullopt),
                                        .revert_history = core::session::parse_retention_days(
                                            config_manager.get_settings_overlay(
                                                core::config::SettingsScope::User).revert_history_days,
                                            core::session::kDefaultRevertHistoryRetention),
                                    }](std::stop_token stop) {
        try {
            const auto report = core::session::apply_retention(
                *store, policy, std::chrono::system_clock::now(), stop);
            if (report.sessions || report.checkpoints || report.leftovers) {
                core::logging::info(
                    "Storage retention deleted {} idle conversation(s), the revert history of {}, "
                    "and {} leftover file(s).",
                    report.sessions, report.checkpoints, report.leftovers);
            }
            if (report.migrated) {
                core::logging::info("Rewrote {} conversation(s) saved by an older Filo as bundles.",
                                    report.migrated);
            }
            for (const auto& error : report.errors) {
                core::logging::debug("Storage retention kept {}", error);
            }
        } catch (const std::exception& error) {
            core::logging::warn("Storage retention failed: {}", error.what());
        }
    });
    core::budget::BudgetTracker::get_instance().reset_session(session_id);
    session_stats_registry->reset(session_id);
    agent->set_session_id(session_id);

    auto current_runtime = std::make_shared<ThreadRuntime>(
        ThreadRuntimeMetadata{
            .session_id = session_id,
            // A named conversation shows its name; any other its project's.
            .thread_name = session_name.empty()
                ? project_base_name_for(agent->workspace_snapshot().primary())
                : session_name,
            .auto_thread_name = session_name.empty(),
            .session_name = session_name,
            .created_at = session_created_at,
            .file_path = session_file_path,
            .provider = active_provider_name,
            .model = active_model_name,
            .model_selection = ModelSelectionSnapshot{
                .mode = model_selection_mode,
                .manual_provider_name = manual_provider_name,
                .manual_model_name = manual_model_name,
                .router_policy = active_router_policy,
            },
            .recent_model_selections = {},
            .yolo_enabled = startup_yolo_enabled,
            .permission_rules = {},
            .goal = startup_data.has_value() ? startup_data->goal : std::nullopt,
            .goal_graph = startup_data.has_value() ? startup_data->goal_graph : std::nullopt,
            .forks = startup_data.has_value() ? startup_data->forks : core::fork::Lineage{},
        },
        agent,
        selected_messages,
        session_leases.retain(session_id));
    // The resumed conversation now lives in the agent and the transcript;
    // this copy would otherwise stay for as long as Filo runs.
    startup_data.reset();
    if (!thread_runtimes.insert(current_runtime)
        || !thread_runtimes.select(session_id)) {
        core::logging::error("Could not initialize the thread runtime registry.");
        return {};
    }

    // Remote MCP clients see the project of every open thread, with the
    // visible thread's primary as theirs. The source reads the registry, so
    // it is cleared before the registry is destroyed.
    core::workspace::Workspace::get_instance().set_remote_source([&thread_runtimes] {
        const auto current = thread_runtimes.current();
        if (!current) {
            return core::workspace::Workspace::get_instance().snapshot();
        }
        std::vector<core::workspace::SessionWorkspace> sessions;
        for (const auto& runtime : thread_runtimes.ordered_snapshot()) {
            sessions.push_back(runtime->agent()->workspace_snapshot());
        }
        return core::workspace::merged_workspace(current->agent()->workspace_snapshot(), sessions);
    });
    struct RemoteWorkspaceSourceReset {
        ~RemoteWorkspaceSourceReset() {
            core::workspace::Workspace::get_instance().set_remote_source({});
        }
    } remote_workspace_source_reset;

    // /settings → Agents. A saved choice reloads every open thread's subagent
    // profiles; /review reads the configuration each time it runs.
    ConfigSubagentModelStore subagent_model_store(
        config_manager, [&agent] { return agent->workspace_snapshot().primary(); });
    SubagentSettingsPage subagent_settings_page(subagent_model_store, [&] {
        const auto& config = config_manager.get_config();
        for (const auto& runtime : thread_runtimes.snapshot()) {
            runtime->agent()->reload_subagent_profiles(config);
        }
    });

    // @p base_name, or the first "base_name N" no live thread uses (the
    // thread @p renamed_id, when given, does not count: it is being renamed).
    auto allocate_thread_name = [&](const std::string& base_name,
                                    std::string_view renamed_id = {}) {
        std::unordered_set<std::string> used_names;
        for (const auto& runtime : thread_runtimes.snapshot()) {
            if (runtime->session_id() == renamed_id) continue;
            if (const auto name = runtime->metadata().thread_name; !name.empty()) {
                used_names.insert(name);
            }
        }
        if (!used_names.contains(base_name)) {
            return base_name;
        }
        for (std::size_t ordinal = 2;; ++ordinal) {
            auto candidate = std::format("{} {}", base_name, ordinal);
            if (!used_names.contains(candidate)) {
                return candidate;
            }
        }
    };
    auto allocate_project_thread_name = [&]() {
        return allocate_thread_name(project_base_name_for(agent->workspace_snapshot().primary()));
    };
    // The banner shows a tab per thread once there are two.
    auto thread_tabs_visible = [&]() {
        return ui_show_banner && thread_runtimes.size() > 1;
    };
    // Where the tab of @p id was last drawn, if it was.
    auto thread_tab_hitbox = [&](std::string_view id) -> const Box* {
        const auto count = std::min(thread_tab_hitboxes.size(), thread_tab_session_ids.size());
        for (std::size_t i = 0; i < count; ++i) {
            if (thread_tab_session_ids[i] == id) return &thread_tab_hitboxes[i];
        }
        return nullptr;
    };

    auto sync_runtime_metadata = [&]() {
        std::optional<core::session::SessionGoalGraph> graph;
        if (goal_engine) {
            const auto status = goal_engine->status();
            if (status.has_graph) {
                graph = core::session::SessionGoalGraph{
                    .plan_version = status.plan_version,
                    .run_state = std::string(core::goal::to_string(status.run_state)),
                    .snapshot = goal_engine->snapshot_json(),
                    .updated_at = core::session::SessionStore::now_iso8601(),
                };
            }
        }
        current_runtime->mutate_metadata([&](ThreadRuntimeMetadata& metadata) {
            metadata.session_id = session_id;
            metadata.session_name = session_name;
            metadata.created_at = session_created_at;
            metadata.file_path = session_file_path;
            metadata.provider = active_provider_name;
            metadata.model = active_model_name;
            metadata.model_selection = ModelSelectionSnapshot{
                .mode = model_selection_mode,
                .manual_provider_name = manual_provider_name,
                .manual_model_name = manual_model_name,
                .router_policy = active_router_policy,
            };
            metadata.recent_model_selections = recent_model_selections;
            metadata.goal = goal_manager.current();
            metadata.goal_graph = std::move(graph);
        });
    };

    // ── Helper lambdas ───────────────────────────────────────────────────────

    // Prompt history is scoped to the visible thread: Up prefers what this
    // thread sent, then the rest of its workspace, then everything else. A
    // fork names its parent, so /prompts lists it under the parent's thread.
    auto prompt_history_scope = [&]() {
        const auto metadata = current_runtime->metadata();
        return core::history::PromptHistoryScope{
            .session_id = session_id,
            .workspace = agent->workspace_snapshot().primary().string(),
            .parent_session_id = metadata.forks.origin ? metadata.forks.origin->parent_id
                                                       : std::string{},
        };
    };

    auto navigate_history_prev = [&]() -> bool {
        return prompt_history.navigate_prev(
            prompt_history_scope(), input_text, input_cursor_position);
    };

    auto navigate_history_next = [&]() -> bool {
        return prompt_history.navigate_next(
            prompt_history_scope(), input_text, input_cursor_position);
    };

    auto clear_screen = [&]() {
        if (agent->turn_in_progress()
            || (direct_shell_state
                && direct_shell_state->has_active_for(session_id))) {
            {
                std::lock_guard lock(ui_mutex);
                append_ui_message(*selected_messages, make_warning_message(
                    "Stop all active work before clearing the session. "
                    "Filo kept the current history intact."));
            }
            wake_ui();
            return;
        }
        current_runtime->reset_turn_state();
        cancel_message_edit_fn();
        {
            std::lock_guard lock(ui_mutex);
            selected_messages->clear();
            current_runtime->mutate_review_activity([](ReviewActivity& state) {
                state = {};
            });
            review_details_panel_active = false;
            if (const auto message = startup_history_message(); !message.empty()) {
                append_ui_message(*selected_messages, make_system_message(message));
            }
            goal_manager.clear();
            goal_engine.reset();
            pending_goal_graph_snapshot.clear();
        }
        reset_history_view();
        animation_cv.notify_one();
        agent->set_session_goal(std::nullopt);
        agent->clear_todos();
        agent->clear_history();
        core::budget::BudgetTracker::get_instance().reset_session(session_id);
        session_stats_registry->reset(session_id);

        // Start a fresh session after /clear, with a proper exclusive lease.
        const std::string new_session_id = core::session::SessionStore::generate_id();
        const std::string new_created_at = core::session::SessionStore::now_iso8601();
        core::session::SessionData fresh;
        fresh.session_id = new_session_id;
        fresh.created_at = new_created_at;
        auto next_lease = session_leases.reserve(fresh);
        if (!next_lease) {
            {
                std::lock_guard lock(ui_mutex);
                append_ui_message(*selected_messages, make_warning_message(std::format(
                    "Could not start a fresh session: {}. History was still cleared, "
                    "but the previous session id was kept.",
                    next_lease.error())));
            }
            wake_ui();
            return;
        }

        const std::string previous_session_id = session_id;
        session_id         = new_session_id;
        session_name.clear();
        session_created_at = new_created_at;
        agent->set_session_id(session_id);
        compute_session_path();
        next_lease->commit();
        current_runtime->set_lease(session_leases.retain(session_id));
        sync_runtime_metadata();
        prompt_history.rename_session(previous_session_id, session_id);
        if (!thread_runtimes.rekey(previous_session_id, session_id)) {
            core::logging::warn(
                "Could not rekey cleared thread runtime {} to {}.",
                previous_session_id,
                session_id);
        }
        // /clear starts over: drop what tools kept for the old conversation
        // (the Python namespace, the shell session) instead of orphaning it.
        if (const auto policy = core::policy::active_policy()) {
            policy->grants()->revoke_session(previous_session_id);
        }
        core::tools::ToolManager::get_instance().clear_session_state(previous_session_id);
        direct_shell_state->clear_session_state(previous_session_id);
        session_leases.release(previous_session_id);
        wake_ui();
    };

    auto append_history = [&](const std::string& str) {
        std::lock_guard lock(ui_mutex);
        if (selected_messages->empty()
            || selected_messages->back().type != MessageType::System) {
            append_ui_message(*selected_messages, make_system_message(str));
        } else {
            selected_messages->back().text += str;
        }
        wake_ui();
    };

    auto append_model_switch_result = [&](const std::string& result) {
        append_history(std::format(
            "\n{}{}\n",
            core::commands::model_switch_mark(result),
            result));
    };

    auto list_active_terminals = [&]() {
        std::vector<core::commands::ActiveTerminalInfo> terminals;
        const auto now = std::chrono::steady_clock::now();
        for (const auto& command : tool_manager.shell_sessions()->active_commands()) {
            if (!core::context::shell_belongs_to_session(command.session_id, session_id)) {
                continue;
            }
            terminals.push_back({
                .session_id = command.session_id,
                .command = command.command,
                .working_dir = command.working_dir,
                .tool_call_id = command.tool_call_id,
                .elapsed = std::chrono::duration_cast<std::chrono::seconds>(
                    now - command.started_at),
            });
        }
        if (const auto direct_shell = direct_shell_state->active_info(session_id)) {
            terminals.push_back({
                .session_id = direct_shell->session_id,
                .command = direct_shell->command,
                .working_dir = direct_shell->working_dir,
                .tool_call_id = direct_shell->tool_call_id,
                .elapsed = std::chrono::duration_cast<std::chrono::seconds>(now - direct_shell->started_at),
            });
        }
        return terminals;
    };

    // Esc, /stop and Ctrl+C are all scoped to the visible thread. Ctrl+C is
    // graded (see CtrlCPolicy.hpp): it reaches other threads only by quitting.
    auto current_thread_has_stoppable_activity = [&]() -> bool {
        return !list_active_terminals().empty()
            || (current_runtime && current_runtime->turn_active())
            || (current_runtime && current_runtime->review_active());
    };

    auto other_threads_working = [&]() -> std::size_t {
        std::size_t working = 0;
        for (const auto& runtime : thread_runtimes.snapshot()) {
            if (runtime == current_runtime || runtime->agent() == agent) {
                continue;
            }
            if (runtime->turn_active()
                || runtime->review_active()
                || direct_shell_state->has_active_for(runtime->session_id())) {
                ++working;
            }
        }
        return working;
    };

    auto stop_current_thread = [&]() -> core::commands::CommandOperationResult {
        if (!current_thread_has_stoppable_activity()) {
            return {.ok = false, .message = "Nothing is currently running."};
        }
        const bool had_terminal = !list_active_terminals().empty();
        const bool had_direct_shell =
            direct_shell_state && direct_shell_state->has_active_for(session_id);

        agent->request_stop();
        if (had_direct_shell && direct_shell_state) {
            [[maybe_unused]] const bool interrupted =
                direct_shell_state->interrupt_active_for(session_id);
        }
        return {
            .ok = true,
            .message = had_terminal
                ? "Stop requested for the active terminal command."
                : "Stop requested for the active generation and any running subagents.",
        };
    };

    // /stop keeps the historical name; it remains the visible-thread stop.
    auto stop_active_terminal = stop_current_thread;

    auto animation_cadence = [&]() -> std::optional<AnimationCadence> {
        // Race fix: this lambda runs on the animation thread while thread
        // swaps (resume_session / start_new_thread) repoint `current_runtime`
        // and `selected_messages` on the UI thread. Read both pointers under
        // ui_mutex so the animation thread never observes a torn swap; all
        // reads below then go through the local strong references.
        ThreadRuntime::Ptr runtime_snapshot;
        std::shared_ptr<std::vector<UiMessage>> messages_snapshot;
        {
            std::lock_guard lock(ui_mutex);
            runtime_snapshot = current_runtime;
            messages_snapshot = selected_messages;
        }
        const bool assistant_active =
            runtime_snapshot && runtime_snapshot->turn_active();
        bool remote_activity_active = false;
        bool remote_completion_fresh = false;
        if (opts.remote_mcp_server_enabled) {
            const auto remote_snapshot = remote_activity_hub.snapshot(false);
            remote_activity_active = std::ranges::any_of(
                remote_snapshot.activities,
                [](const core::mcp::RemoteToolActivity& activity) {
                    return activity.status == core::mcp::RemoteToolStatus::running;
                });
            if (!remote_snapshot.activities.empty()) {
                const auto& latest = remote_snapshot.activities.front();
                remote_completion_fresh =
                    latest.finished_at != std::chrono::steady_clock::time_point{}
                    && std::chrono::steady_clock::now() - latest.finished_at
                        <= std::chrono::seconds{2};
            }
        }
        std::lock_guard lock(ui_mutex);
        const bool review_active =
            runtime_snapshot && runtime_snapshot->review_active();
        const bool conversation_animation_active =
            direct_shell_animation_count.load(std::memory_order_relaxed) > 0
            || quota_reads_in_flight.load(std::memory_order_relaxed) > 0
            || remote_activity_active;
        // Banner thread tabs spin for every running thread, hidden ones too.
        const bool thread_tabs_animating = thread_tabs_visible()
            && thread_runtimes.any_turn_active();
        // The model picker's freshness chip spins while a catalog fetch is
        // in flight, so the page redraws until the list settles.
        const bool picker_catalog_refreshing =
            (provider_model_picker_state.active && provider_model_picker_state.catalog_status.refreshing)
            || (status_quick_pick_state.active && status_quick_pick_state.catalog_status.refreshing);
        bool fallback_animation_active =
            conversation_animation_active || thread_tabs_animating
            || picker_catalog_refreshing;
        if (!assistant_active && !review_active && !fallback_animation_active) {
            // Defensive fallback for restored or externally-updated activity
            // cards that are not owned by the normal assistant/shell counters.
            fallback_animation_active = messages_snapshot
                && conversation_uses_animation(*messages_snapshot, true);
        }
        const auto cadence = select_animation_cadence(
            ui_show_spinner.load(std::memory_order_relaxed),
            assistant_active,
            review_active,
            fallback_animation_active);
        if (!cadence.has_value()
            && (remote_completion_fresh || document_pane_open.load(std::memory_order_relaxed))) {
            return AnimationCadence{
                .period = std::chrono::seconds(1),
                .advance_frame = false,
            };
        }
        if (!cadence.has_value() && ui_show_banner) {
            return AnimationCadence{
                .period = std::chrono::seconds(1),
                .advance_frame = false,
            };
        }
        return cadence;
    };

    auto refresh_conversation_search_locked = [&]() {
        conversation_search_state.hits.clear();

        const std::string query = std::string(trim_ascii(conversation_search_state.query));
        if (query.empty()) {
            conversation_search_state.selected = 0;
            return;
        }

        const std::string lowered_query = to_lower_ascii(query);
        constexpr std::size_t kMaxSearchHits = 256;

        for (std::size_t i = 0; i < selected_messages->size(); ++i) {
            const auto& message = (*selected_messages)[i];
            const std::string searchable = search_text_for_message(message);
            if (searchable.empty()) {
                continue;
            }

            const std::string lowered_text = to_lower_ascii(searchable);
            const std::size_t pos = lowered_text.find(lowered_query);
            if (pos == std::string::npos) {
                continue;
            }

            conversation_search_state.hits.push_back(tui::ConversationSearchHit{
                .message_index = static_cast<int>(i),
                .role = search_role_label(message.type),
                .snippet = build_search_snippet(searchable, pos, lowered_query.size()),
            });

            if (conversation_search_state.hits.size() >= kMaxSearchHits) {
                break;
            }
        }

        if (conversation_search_state.hits.empty()) {
            conversation_search_state.selected = 0;
            return;
        }

        conversation_search_state.selected = std::clamp(
            conversation_search_state.selected,
            0,
            static_cast<int>(conversation_search_state.hits.size()) - 1);
    };
    
    // Helper to check and notify on quota changes (called periodically from render loop)
    auto check_and_notify_quota = [&]() {
        const auto utilization_from_remaining = [](int32_t remaining, int32_t limit) -> float {
            if (limit <= 0) return -1.0f;
            const int32_t used = std::max<int32_t>(0, limit - remaining);
            const float ratio = static_cast<float>(used) / static_cast<float>(limit);
            return std::clamp(ratio, 0.0f, 1.5f);
        };

        const float req_util = utilization_from_remaining(
            rate_limit_state.latest.requests_remaining,
            rate_limit_state.latest.requests_limit);
        const float tok_util = utilization_from_remaining(
            rate_limit_state.latest.tokens_remaining,
            rate_limit_state.latest.tokens_limit);
        float unified_util = 0.0f;
        for (const auto& w : rate_limit_state.latest.usage_windows) {
            unified_util = std::max(unified_util, w.utilization);
        }
        const float api_util = std::max(req_util, tok_util);
        const float max_util = std::max(unified_util, api_util);

        // Maps short labels to human-readable window names for notification messages.
        auto window_name = [](std::string_view label) -> std::string {
            if (label == "4h") return "4-hour window";
            if (label == "5h") return "5-hour window";
            if (label == "7d") return "7-day window";
            if (label == "30d") return "30-day window";
            return std::string(label) + " window";
        };

        auto append_trigger_details = [&](std::string& msg, float threshold) {
            for (const auto& w : rate_limit_state.latest.usage_windows) {
                if (w.utilization >= threshold) {
                    msg += std::format("    {}: {:.0f}% used\n",
                                       window_name(w.label), w.utilization * 100.0f);
                }
            }
            if (req_util >= threshold) {
                msg += std::format("    Request window: {:.0f}% used ({}/{})\n",
                                   req_util * 100.0f,
                                   rate_limit_state.latest.requests_remaining,
                                   rate_limit_state.latest.requests_limit);
            }
            if (tok_util >= threshold) {
                msg += std::format("    Token window: {:.0f}% used ({}/{})\n",
                                   tok_util * 100.0f,
                                   rate_limit_state.latest.tokens_remaining,
                                   rate_limit_state.latest.tokens_limit);
            }
        };

        // Providers that expose no usage windows or numeric limits (notably
        // the QwenCloud Token Plan) can still report a hard 429 rate-limit
        // state. Surface it with its own one-time notification and skip the
        // percentage tiers, which have no data to work with here.
        const bool hard_limited =
            (rate_limit_state.latest.is_rate_limited
             || rate_limit_state.latest.unified_status == "rate_limited")
            && rate_limit_state.latest.usage_windows.empty()
            && rate_limit_state.latest.requests_limit <= 0
            && rate_limit_state.latest.tokens_limit <= 0;

        if (hard_limited) {
            if (!rate_limit_state.quota_notified_limited) {
                rate_limit_state.quota_notified_limited = true;
                std::string msg = "\n\xe2\x9b\x94  Rate limited by the provider";
                if (rate_limit_state.latest.retry_after > 0) {
                    msg += std::format(" (retry in {}s)",
                                       rate_limit_state.latest.retry_after);
                }
                msg += ". The request was blocked. Try again after the "
                       "provider's limit resets.\n";
                append_history(msg);
            }
            return;
        }
        // No longer hard-limited: re-arm the notification for the next time.
        rate_limit_state.quota_notified_limited = false;

        // Check for critical quota (90%+ used)
        if (max_util >= 0.90f) {
            if (!rate_limit_state.quota_notified_critical) {
                rate_limit_state.quota_notified_critical = true;
                std::string msg = "\n\xe2\x9a\xa0  CRITICAL: Rate limit quota critical (90%+ used).\n";
                append_trigger_details(msg, 0.90f);
                append_history(msg);
            }
        }
        // Check for low quota (75%+ used)
        else if (max_util >= 0.75f) {
            if (!rate_limit_state.quota_notified_low) {
                rate_limit_state.quota_notified_low = true;
                std::string msg = "\n\xe2\x84\xb9  Warning: Rate limit quota running low (75%+ used).\n";
                append_trigger_details(msg, 0.75f);
                append_history(msg);
            }
        }
        // Reset notifications when quota recovers (below 50%)
        else if ((unified_util <= 0.0f || unified_util < 0.50f)
                 && (api_util <= 0.0f || api_util < 0.50f)) {
            rate_limit_state.quota_notified_low = false;
            rate_limit_state.quota_notified_critical = false;
        }
    };

    auto is_yolo_mode_enabled = [&]() -> bool {
        std::lock_guard lock(ui_mutex);
        return command_line_yolo_enabled
            || current_runtime->metadata().yolo_enabled;
    };

    auto set_yolo_mode_enabled = [&](bool enabled) {
        {
            std::lock_guard lock(ui_mutex);
            current_runtime->mutate_metadata(
                [enabled, command_line_yolo_enabled](ThreadRuntimeMetadata& metadata) {
                    metadata.yolo_enabled = command_line_yolo_enabled || enabled;
                });
        }
        wake_ui();
        return command_line_yolo_enabled || enabled;
    };

    auto list_tool_rules = [&]() -> std::vector<std::string> {
        std::vector<std::string> rules;
        {
            std::lock_guard lock(ui_mutex);
            const auto metadata = current_runtime->metadata();
            rules.assign(metadata.permission_rules.begin(), metadata.permission_rules.end());
            rules.insert(
                rules.end(),
                startup_session_allow_rules.begin(),
                startup_session_allow_rules.end());
        }
        std::sort(rules.begin(), rules.end());
        rules.erase(std::unique(rules.begin(), rules.end()), rules.end());
        return rules;
    };

    auto add_tool_rule = [&](std::string_view raw_rule)
        -> core::commands::CommandOperationResult {
        const std::string normalized =
            core::permissions::normalize_session_allow_rule(raw_rule);
        if (normalized.empty()) {
            return {
                .ok = false,
                .message = "Trust rule cannot be empty.",
            };
        }

        bool inserted = false;
        {
            std::lock_guard lock(ui_mutex);
            if (!startup_session_allow_rules.contains(normalized)) {
                current_runtime->mutate_metadata([&](ThreadRuntimeMetadata& metadata) {
                    inserted = metadata.permission_rules.insert(normalized).second;
                });
            }
        }

        wake_ui();
        return {
            .ok = true,
            .message = inserted
                ? std::format(
                    "Added `{}` ({})",
                    normalized,
                    core::permissions::describe_session_allow_rule(normalized))
                : std::format(
                    "Rule already active: `{}` ({})",
                    normalized,
                    core::permissions::describe_session_allow_rule(normalized)),
        };
    };

    auto remove_tool_rule = [&](std::string_view raw_rule)
        -> core::commands::CommandOperationResult {
        const std::string normalized =
            core::permissions::normalize_session_allow_rule(raw_rule);
        if (normalized.empty()) {
            return {
                .ok = false,
                .message = "Trust rule cannot be empty.",
            };
        }
        if (startup_session_allow_rules.contains(normalized)) {
            return {
                .ok = false,
                .message = std::format(
                    "Rule `{}` comes from the command line and applies to every thread.",
                    normalized),
            };
        }

        bool removed = false;
        {
            std::lock_guard lock(ui_mutex);
            current_runtime->mutate_metadata([&](ThreadRuntimeMetadata& metadata) {
                removed = metadata.permission_rules.erase(normalized) > 0;
            });
        }

        wake_ui();
        return removed
            ? core::commands::CommandOperationResult{
                .ok = true,
                .message = std::format(
                    "Removed `{}` ({})",
                    normalized,
                    core::permissions::describe_session_allow_rule(normalized)),
            }
            : core::commands::CommandOperationResult{
                .ok = false,
                .message = std::format(
                    "Rule not found: `{}`",
                    normalized),
            };
    };

    auto clear_tool_rules = [&]() -> core::commands::CommandOperationResult {
        std::size_t removed = 0;
        {
            std::lock_guard lock(ui_mutex);
            current_runtime->mutate_metadata([&](ThreadRuntimeMetadata& metadata) {
                removed = metadata.permission_rules.size();
                metadata.permission_rules.clear();
            });
        }
        wake_ui();
        return {
            .ok = true,
            .message = removed == 0
                ? std::string("No trust rules were set.")
                : std::format("Cleared {} trust rule{}.", removed, removed == 1 ? "" : "s"),
        };
    };

    auto router_policy_label = [&]() {
        return active_router_policy.empty()
            ? std::string("policy/<unset>")
            : std::string("policy/") + active_router_policy;
    };

    auto refresh_status_labels = [&]() {
        if (model_selection_mode == ModelSelectionMode::Router) {
            active_provider_name = "router";
            if (router_provider) {
                active_router_policy = router_provider->active_policy();
                const std::string routed_model = router_provider->get_last_model();
                const std::string guardrail_summary = router_provider->last_guardrail_summary();
                active_model_name = router_policy_label();
                if (!routed_model.empty()) {
                    active_model_name += " -> " + routed_model;
                }
                if (!guardrail_summary.empty()) {
                    active_model_name += " [reserve fallback]";
                }
            } else {
                active_model_name = router_policy_label();
            }
            return;
        }

        if (model_selection_mode == ModelSelectionMode::Auto) {
            active_provider_name = "auto";
            if (router_provider) {
                const std::string summary = router_provider->last_route_summary();
                const std::string routed_model = router_provider->get_last_model();
                const std::string guardrail_summary = router_provider->last_guardrail_summary();
                // Format: "auto · [Debugging·0.72] → grok-reasoning" when we have routing info
                if (!routed_model.empty()) {
                    active_model_name = "smart -> " + routed_model;
                } else if (!summary.empty()) {
                    active_model_name = "smart -> " + summary;
                } else {
                    active_model_name = "smart routing";
                }
                if (!guardrail_summary.empty()) {
                    active_model_name += " [reserve fallback]";
                }
            } else {
                active_model_name = "smart routing";
            }
            return;
        }

        active_provider_name = manual_provider_name;
        active_model_name = manual_model_name;
    };

    auto sync_mcp_sampling_backend = [&](std::shared_ptr<core::llm::LLMProvider> provider,
                                         std::string sampling_model) {
        core::mcp::McpConnectionManager::get_instance().update_sampling_backend(
            std::move(provider),
            std::move(sampling_model));
    };

    std::function<void(const ThreadRuntime::Ptr&)> configure_runtime_agent;
    std::function<void(const ThreadRuntime::Ptr&)> configure_runtime_efficiency;
    // The host of the `fork` tool; built once every thread operation it uses exists.
    std::shared_ptr<ThreadForker> thread_forker;
    using SaveResult = std::optional<std::string>;
    std::function<void(const ThreadRuntime::Ptr&)> save_nonempty_thread;

    // An agent for a thread of its own. It works in @p workspace when given
    // (a fork's directory), else in the visible thread's workspace. What
    // @p data does not say (fallback provider, model, effort, steering,
    // journal) comes from @p parent when given, so a fork, which is opened off
    // the UI thread, never reads the visible thread's state; without one it
    // comes from the visible thread, which only the UI thread may read.
    auto make_thread_agent = [&](const core::session::SessionData& data,
                                 const std::optional<core::workspace::WorkspaceSnapshot>& workspace
                                     = std::nullopt,
                                 const std::shared_ptr<core::agent::Agent>& parent = nullptr)
        -> std::expected<std::shared_ptr<core::agent::Agent>, std::string> {
        const auto& source = parent ? parent : agent;
        std::shared_ptr<core::llm::LLMProvider> base_provider;
        try {
            if (!data.provider.empty()
                && core::llm::contains_provider(registered_providers, data.provider)) {
                base_provider = provider_manager.get_provider(data.provider);
            } else {
                base_provider = source->get_provider();
            }
        } catch (const std::exception& error) {
            return std::unexpected(error.what());
        }
        if (!base_provider) {
            return std::unexpected("No provider is available for the thread.");
        }
        const std::string provider_name = !data.provider.empty() ? data.provider
            : parent ? parent->get_active_provider_name()
                     : active_provider_name;

        auto isolated_provider = base_provider->fork_for_parallel_request();
        if (!isolated_provider) {
            return std::unexpected(std::format(
                "Provider '{}' cannot create an isolated concurrent request. "
                "The current thread is still running; wait for it to finish or "
                "select a provider with parallel-request support.",
                provider_name));
        }

        auto context = core::context::make_session_context(
            workspace ? *workspace : source->workspace_snapshot().without_attachments().snapshot(),
            core::context::SessionTransport::cli,
            data.session_id);
        context.steering_policy = source ? source->session_context_snapshot().steering_policy : opts.steering_policy;
        auto created = std::make_shared<core::agent::Agent>(
            std::move(isolated_provider),
            tool_manager,
            std::move(context),
            core::agent::ToolResultStore::default_root(),
            std::shared_ptr<core::power::SleepInhibitor>{},
            session_stats_registry,
            &core::budget::BudgetTracker::get_instance(),
            memory_system,
            workspace_leases);
        created->set_execution_journal(source->execution_journal());
        created->set_active_provider_name(provider_name);
        created->apply_auto_compact_setting(config);
        created->apply_tool_setting(config);
        created->set_active_model(!data.model.empty() ? data.model
            : parent ? parent->get_active_model_name()
                     : active_model_name);
        // A fork runs at its parent's effort, except persistent mode.
        created->set_effort_level(parent
            ? core::llm::spawned_conversation_effort(*created->get_provider(),
                                                     created->get_active_model_name(),
                                                     parent->get_effort_level())
            : session_effort_value);
        created->set_speed(parent ? parent->speed() : session_speed);
        created->load_history(data.messages, data.context_summary, data.mode);
        created->restore_session_memory(data.memory);
        created->restore_prompt_cache(data);
        created->restore_todos(data.todos);
        return created;
    };

    // Human label for a thread: its name when named, else its short id.
    // Used by permission/question overlays to identify hidden requesters.
    auto thread_display_label = [](const ThreadRuntime::Ptr& runtime) -> std::string {
        if (!runtime) {
            return {};
        }
        return runtime->tab_identity().label;
    };

    // Snapshot a live thread's in-memory state into SessionData so resume
    // paths never fall back to stale on-disk data for a runtime that is
    // already loaded (single source of truth = the runtime itself).
    auto live_session_data = [&](const ThreadRuntime::Ptr& runtime)
        -> std::optional<core::session::SessionData> {
        if (!runtime) {
            return std::nullopt;
        }
        const auto metadata = runtime->metadata();
        core::session::SessionData data;
        data.session_id = metadata.session_id;
        data.name = metadata.session_name;
        data.created_at = metadata.created_at;
        data.last_active_at =
            core::session::SessionStore::to_iso8601(runtime->last_activity());
        data.working_dir = runtime->agent()->workspace_snapshot().primary().string();
        data.provider = metadata.provider;
        data.model = metadata.model;
        data.mode = runtime->agent()->get_mode();
        data.context_summary = runtime->agent()->get_context_summary();
        data.messages = runtime->agent()->get_history();
        data.goal = metadata.goal;
        data.goal_graph = metadata.goal_graph;
        data.forks = metadata.forks;
        data.todos = runtime->agent()->get_todos();
        data.memory = runtime->agent()->session_memory();
        data.prompt = runtime->agent()->saved_prompt();
        return data;
    };

    auto reset_composer_chrome = [&]() {
        command_picker.clear();
        inline_command_picker.clear();
        mention_picker.clear();
        session_reference_picker.clear();
        note_reference_picker.clear();
        double_escape_state = {};
        quit_confirm_key.clear();
        quit_confirm_deadline = std::chrono::steady_clock::time_point::min();
    };

    auto adopt_thread_composer = [&](const ThreadRuntime::Ptr& hiding,
                                     const ThreadRuntime::Ptr& showing) {
        if (!hiding || !showing) {
            return;
        }
        exchange_prompt_draft(*hiding, *showing, input_text, input_cursor_position);
        reset_composer_chrome();
    };

    // Opens a saved conversation as a live thread without showing it; a
    // thread already open is returned as it is. @p workspace, when given, is
    // where the thread works (a fork's directory). A fork is named after its
    // assignment; any other named conversation after its name, and the rest
    // after their project.
    auto open_thread = [&](const core::session::SessionData& data,
                           const std::optional<core::workspace::WorkspaceSnapshot>& workspace,
                           const std::shared_ptr<core::agent::Agent>& parent)
        -> std::expected<ThreadRuntime::Ptr, std::string> {
        auto lease = session_leases.reserve(data);
        if (!lease) return std::unexpected(lease.error());
        if (auto open = thread_runtimes.find(data.session_id)) {
            lease->commit();
            return open;
        }
        auto next_agent = make_thread_agent(
            data,
            // A fork reopened later works where it started, not in the
            // visible thread's checkout.
            workspace || !data.forks.origin
                ? workspace
                : core::fork::reopened_workspace(
                      agent->workspace_snapshot().without_attachments().snapshot(),
                      *data.forks.origin, data.working_dir),
            parent);
        if (!next_agent) {
            return std::unexpected(next_agent.error());
        }
        auto next_messages = std::make_shared<std::vector<UiMessage>>(
            build_resumed_ui_messages(data, (*next_agent)->get_history(), {}));
        if (auto notice = core::session::SessionStore::working_dir_mismatch_notice(
                data.working_dir, (*next_agent)->workspace_snapshot().primary().string());
            notice.has_value()) {
            append_ui_message(*next_messages, make_warning_message(std::move(*notice)));
        }
        if (auto notice = core::session::SessionStore::memory_store_mismatch_notice(
                data.memory, (*next_agent)->session_memory().store);
            notice.has_value()) {
            append_ui_message(*next_messages, make_warning_message(std::move(*notice)));
        }
        const bool named = !data.name.empty();
        lease->commit();
        auto opened = std::make_shared<ThreadRuntime>(
            ThreadRuntimeMetadata{
                .session_id = data.session_id,
                .thread_name = named ? allocate_thread_name(data.name)
                                     : allocate_project_thread_name(),
                .auto_thread_name = !named,
                .session_name = data.name,
                .created_at = data.created_at,
                .file_path = session_store->compute_path(data).string(),
                .provider = data.provider,
                .model = data.model,
                .model_selection = ModelSelectionSnapshot{
                    .mode = ModelSelectionMode::Manual,
                    .manual_provider_name = data.provider,
                    .manual_model_name = data.model,
                    .router_policy = {},
                },
                .recent_model_selections = {},
                .yolo_enabled = startup_yolo_enabled,
                .permission_rules = {},
                .goal = data.goal,
                .goal_graph = data.goal_graph,
                .forks = data.forks,
            },
            *next_agent,
            std::move(next_messages),
            session_leases.retain(data.session_id));
        if (!thread_runtimes.insert(opened)) {
            return std::unexpected("Could not register the thread runtime.");
        }
        if (configure_runtime_agent) {
            configure_runtime_agent(opened);
        }
        return opened;
    };

    auto park_current_thread = [&]() {
        sync_runtime_metadata();
        if (save_nonempty_thread) save_nonempty_thread(current_runtime);
    };

    auto show_thread = [&](const ThreadRuntime::Ptr& target_runtime) {
        const auto metadata = target_runtime->metadata();
        const auto outgoing_runtime = current_runtime;
        // A pending prompt edit belongs to the outgoing thread: restore its
        // draft before the composer is adopted, so the switch carries it over.
        cancel_message_edit_fn();
        {
            std::lock_guard lock(ui_mutex);
            status_quick_pick_state = {};
            hovered_status_box = nullptr;
            adopt_thread_composer(outgoing_runtime, target_runtime);
            current_runtime = target_runtime;
            agent = target_runtime->agent();
            llm_provider = agent->get_provider();
            session_effort_value = agent->get_effort_level();
            router_provider = std::dynamic_pointer_cast<
                core::llm::providers::RouterProvider>(llm_provider);
            selected_messages = target_runtime->messages();
            review_details_panel_active = false;
            session_id         = metadata.session_id;
            session_name       = metadata.session_name;
            session_created_at = metadata.created_at;
            session_file_path  = metadata.file_path;
            goal_manager.restore(metadata.goal);
            pending_goal_graph_snapshot =
                metadata.goal_graph.has_value() ? metadata.goal_graph->snapshot : std::string{};
            goal_engine.reset(); // rebuilt against the resumed session
            agent->set_session_goal(goal_manager.active_goal());

            // Align mode picker.
            for (std::size_t i = 0; i < modes.size(); ++i) {
                if (modes[i].first == agent->get_mode()) {
                    current_mode_idx = static_cast<int>(i);
                    break;
                }
            }

            // Restore the selector state owned by this runtime. A thread may
            // be in Manual, Router, or Auto mode independently of every other
            // live thread.
            model_selection_mode = metadata.model_selection.mode;
            manual_provider_name = metadata.model_selection.manual_provider_name;
            manual_model_name = metadata.model_selection.manual_model_name;
            active_router_policy = metadata.model_selection.router_policy;
            recent_model_selections = metadata.recent_model_selections;
            refresh_status_labels();
        }
        static_cast<void>(thread_runtimes.select(session_id));
        reload_steering(agent->session_context_snapshot().steering_policy);
        refresh_mention_index();
        sync_mcp_sampling_backend(
            agent->get_provider(),
            model_selection_mode == ModelSelectionMode::Manual
                ? manual_model_name
                : std::string{});
        read_quota_once(agent->get_provider());
        reset_history_view();
        animation_cv.notify_one();
        wake_ui();
        // A parent opened again hears what its forks delivered meanwhile.
        if (thread_forker) thread_forker->reconcile(target_runtime);
    };

    // Open tabs already own a session lease and a live agent. Switching
    // needs neither a copy of the destination history nor a session reopen.
    // bring_thread_tab_up is Filo bringing a tab on screen (a fork the model
    // opened); switch_thread_tab is the user going there, which makes the
    // tab theirs: it no longer closes by itself (ForkTabCloser).
    auto bring_thread_tab_up = [&](const ThreadRuntime::Ptr& target) {
        if (!target || target == current_runtime) return;
        {
            std::lock_guard lock(ui_mutex);
            session_picker_state = {};
        }
        park_current_thread();
        show_thread(target);
    };
    auto switch_thread_tab = [&](const ThreadRuntime::Ptr& target) {
        if (target) target->claim_tab();
        bring_thread_tab_up(target);
    };

    auto resume_session = [&](const core::session::SessionData& data)
        -> std::optional<std::string> {
        if (data.session_id == session_id) return std::nullopt;
        park_current_thread();
        auto opened = open_thread(data, std::nullopt, nullptr);
        if (!opened) return opened.error();
        show_thread(*opened);
        return std::nullopt;
    };

    auto active_thread_catalogue = [&]() {
        std::vector<core::session::SessionInfo> catalogue;
        for (const auto& runtime : thread_runtimes.ordered_snapshot()) {
            const auto metadata = runtime->metadata();
            core::session::SessionInfo live;
            live.session_id = metadata.session_id;
            live.name = metadata.thread_name;
            live.created_at = metadata.created_at;
            live.last_active_at =
                core::session::SessionStore::to_iso8601(runtime->last_activity());
            live.working_dir = runtime->agent()->workspace_snapshot().primary().string();
            live.provider = metadata.provider;
            live.model = metadata.model;
            live.mode = runtime->agent()->get_mode();
            live.preview = core::session::first_user_message_preview(
                runtime->agent()->get_history());
            live.turn_count =
                session_stats_registry->snapshot(metadata.session_id).turn_count;
            live.path = metadata.file_path;
            catalogue.push_back(std::move(live));
        }
        return catalogue;
    };

    // ── Bookmarks (/bookmark, /bookmarks, B in /sessions and /threads) ────
    // Every change goes through core::session::BookmarkStore, beside the
    // saved conversations.
    auto bookmark_store = [&]() {
        return core::session::BookmarkStore::in(session_store->sessions_dir());
    };
    // An unreadable list shows nothing as bookmarked; it is never rewritten
    // from here, and retention deletes nothing while it cannot be read.
    auto bookmarked_session_ids = [&]() -> std::unordered_set<std::string> {
        auto ids = bookmark_store().bookmarked_sessions();
        if (!ids) {
            core::logging::warn("Bookmarks unavailable: {}", ids.error());
            return {};
        }
        return std::move(*ids);
    };

    // A saved or open conversation, by id.
    auto find_conversation = [&](std::string_view sid) -> std::optional<core::session::SessionInfo> {
        if (sid.empty()) return std::nullopt;
        for (auto&& catalogue : {session_store->list(), active_thread_catalogue()}) {
            if (const auto it = std::ranges::find(catalogue, sid, &core::session::SessionInfo::session_id);
                it != catalogue.end()) {
                return *it;
            }
        }
        return std::nullopt;
    };

    // B in /sessions, /threads and the prompts picker toggles a
    // conversation's own bookmark; those of its replies stay, and keep it
    // starred.
    struct BookmarkToggle {
        std::string status;
        bool starred = false;
    };
    auto toggle_conversation_bookmark = [&](const core::session::SessionInfo& info) -> BookmarkToggle {
        const auto title = core::session::thread_display_title(info);
        if (info.turn_count == 0 && info.preview.empty()) {
            return {.status = "Nothing to bookmark yet: this thread has no conversation."};
        }
        const auto store = bookmark_store();
        const auto now_marked = store.toggle({
            .session_id = info.session_id,
            .title = title,
            .working_dir = info.working_dir,
        });
        const auto sessions = store.bookmarked_sessions();
        return {
            .status = !now_marked ? "\xe2\x9c\x97 " + now_marked.error()
                    : *now_marked ? std::format("\xe2\x98\x85 Bookmarked \xe2\x80\x9c{}\xe2\x80\x9d: "
                                                "listed first, kept by retention.", title)
                                  : std::format("Removed the bookmark of \xe2\x80\x9c{}\xe2\x80\x9d.", title),
            .starred = sessions && sessions->contains(info.session_id),
        };
    };

    auto open_threads_picker = [&]() -> bool {
        auto catalogue = active_thread_catalogue();
        auto bookmarked = bookmarked_session_ids();
        std::string current_id;
        {
            std::lock_guard lock(ui_mutex);
            current_id = session_id;
            open_thread_picker(session_picker_state, std::move(catalogue), current_id,
                               std::move(bookmarked));
        }
        wake_ui();
        return true;
    };

    auto open_sessions_picker = [&]() -> bool {
        auto catalogue = session_store->list();
        if (catalogue.empty()) {
            return false;
        }
        auto bookmarked = bookmarked_session_ids();
        std::string current_id;
        {
            std::lock_guard lock(ui_mutex);
            current_id = session_id;
            open_session_picker(session_picker_state, std::move(catalogue), current_id,
                                std::move(bookmarked));
        }
        wake_ui();
        return true;
    };

    // The bookmarks as /bookmarks lists them: those of conversations still
    // saved or open, this project's first, each titled as it is now.
    auto bookmark_entries = [&]() -> std::expected<std::vector<BookmarkEntry>, std::string> {
        auto bookmarks = bookmark_store().list();
        if (!bookmarks) return std::unexpected(bookmarks.error());
        std::unordered_map<std::string, core::session::SessionInfo> known;
        for (auto& info : session_store->list()) known.emplace(info.session_id, std::move(info));
        // A live thread not saved yet; a saved one keeps its saved title
        // (its name or first prompt, not the thread's tab name).
        for (auto& info : active_thread_catalogue()) known.emplace(info.session_id, std::move(info));
        std::erase_if(*bookmarks, [&](const core::session::Bookmark& bookmark) {
            return !known.contains(bookmark.session_id);
        });
        const auto project = agent->workspace_snapshot().primary().string();
        core::session::order_bookmarks(*bookmarks, project);
        const auto canonical_project = core::session::SessionStore::canonicalize_working_dir(project);
        std::vector<BookmarkEntry> entries;
        entries.reserve(bookmarks->size());
        for (auto& bookmark : *bookmarks) {
            const bool in_project = core::session::bookmark_in_project(bookmark, canonical_project);
            auto title = core::session::thread_display_title(known.at(bookmark.session_id));
            entries.push_back(BookmarkEntry{
                .bookmark = std::move(bookmark),
                .conversation_title = std::move(title),
                .in_project = in_project,
            });
        }
        return entries;
    };

    auto show_bookmarks_panel = [&]() -> bool {
        auto entries = bookmark_entries();
        {
            std::lock_guard lock(ui_mutex);
            open_bookmarks_panel(bookmarks_panel_state,
                                 entries ? std::move(*entries) : std::vector<BookmarkEntry>{}, session_id);
            if (!entries) bookmarks_panel_state.status_message = "\xe2\x9c\x97 " + entries.error();
        }
        wake_ui();
        return true;
    };

    // A bookmark of the visible conversation, titled and placed as it is now.
    auto current_conversation_bookmark = [&]() {
        std::lock_guard lock(ui_mutex);
        return core::session::Bookmark{
            .session_id = session_id,
            .title = session_name.empty()
                ? core::session::first_user_message_preview(agent->get_history())
                : session_name,
            .working_dir = agent->workspace_snapshot().primary().string(),
        };
    };

    auto bookmark_conversation = [&](std::string_view label) -> core::commands::CommandOperationResult {
        if (core::notes::conversation_answers(agent->get_history()).empty()) {
            return {.ok = false, .message = "Nothing to bookmark yet: this conversation has no reply."};
        }
        auto bookmark = current_conversation_bookmark();
        bookmark.label = label;
        const auto added = bookmark_store().put(bookmark);
        if (!added) return {.ok = false, .message = added.error()};
        const auto title = core::session::bookmark_display_title(bookmark);
        if (*added) {
            return {.ok = true, .message = std::format(
                "Bookmarked \xe2\x80\x9c{}\xe2\x80\x9d. /bookmarks lists it; /sessions shows it first.", title)};
        }
        return {.ok = true, .message = label.empty()
            ? std::format("\xe2\x80\x9c{}\xe2\x80\x9d is already bookmarked. /bookmark off removes it.", title)
            : std::format("Bookmark relabelled \xe2\x80\x9c{}\xe2\x80\x9d.", title)};
    };

    auto remove_conversation_bookmark = [&]() -> core::commands::CommandOperationResult {
        std::string sid;
        {
            std::lock_guard lock(ui_mutex);
            sid = session_id;
        }
        const auto removed = bookmark_store().remove(core::session::Bookmark{.session_id = sid});
        if (!removed) return {.ok = false, .message = removed.error()};
        return {.ok = true, .message = *removed
            ? std::string("Bookmark removed. Bookmarks of this conversation's replies stay.")
            : std::string("This conversation is not bookmarked.")};
    };

    auto open_reply_bookmarks = [&]() -> bool {
        auto replies = core::notes::conversation_answers(agent->get_history());
        if (replies.empty()) return false;
        std::string sid;
        {
            std::lock_guard lock(ui_mutex);
            sid = session_id;
        }
        std::unordered_set<std::string> marked;
        auto listed = bookmark_store().list();
        if (listed) {
            for (const auto& bookmark : *listed) {
                if (bookmark.session_id == sid && bookmark.reply) {
                    marked.insert(marked_reply_key(bookmark.reply->fingerprint, bookmark.reply->turn));
                }
            }
        }
        {
            std::lock_guard lock(ui_mutex);
            open_reply_chooser(bookmarks_panel_state, std::move(replies), std::move(marked), sid);
            if (!listed) bookmarks_panel_state.status_message = "\xe2\x9c\x97 " + listed.error();
        }
        wake_ui();
        return true;
    };

    // Bookmarks @p reply of the visible conversation, or removes its bookmark.
    // Returns the panel's status line.
    auto toggle_reply_bookmark = [&](const core::notes::ConversationAnswer& reply) -> std::string {
        auto bookmark = current_conversation_bookmark();
        const auto fingerprint = core::session::reply_fingerprint(reply.answer);
        const auto key = marked_reply_key(fingerprint, reply.turn);
        bookmark.reply = core::session::BookmarkedReply{
            .turn = reply.turn,
            .fingerprint = fingerprint,
            .excerpt = core::session::bookmark_excerpt(reply.answer),
            .prompt = core::session::bookmark_excerpt(reply.prompt, 200),
        };
        const auto now_marked = bookmark_store().toggle(std::move(bookmark));
        if (!now_marked) return "\xe2\x9c\x97 " + now_marked.error();
        std::lock_guard lock(ui_mutex);
        if (!*now_marked) {
            bookmarks_panel_state.marked_replies.erase(key);
            return std::format("Removed the bookmark of turn {}.", reply.turn);
        }
        bookmarks_panel_state.marked_replies.insert(key);
        return std::format("\xe2\x98\x85 Bookmarked the reply of turn {}. /bookmarks opens it.", reply.turn);
    };

    // Opens @p bookmark's conversation (switching to its tab, or resuming it)
    // and scrolls to the reply it marks.
    auto open_bookmark = [&](const core::session::Bookmark& bookmark) {
        std::string current;
        {
            std::lock_guard lock(ui_mutex);
            current = session_id;
        }
        if (bookmark.session_id != current) {
            if (auto runtime = thread_runtimes.find(bookmark.session_id)) {
                switch_thread_tab(runtime);
            } else {
                const auto data = session_store->load_by_id(bookmark.session_id);
                if (!data) {
                    append_history(std::format("\n\xe2\x9c\x97  Failed to load saved session {}.\n",
                                               bookmark.session_id));
                    return;
                }
                if (const auto error = resume_session(*data); error.has_value()) {
                    append_history(std::format("\n\xe2\x9c\x97  {}\n", *error));
                    return;
                }
            }
        }
        if (!bookmark.reply) return;
        std::optional<std::string> card;
        {
            std::lock_guard lock(ui_mutex);
            card = find_bookmarked_reply(*selected_messages, *bookmark.reply);
        }
        if (card) {
            reveal_transcript_message(std::move(*card));
            return;
        }
        {
            std::lock_guard lock(ui_mutex);
            append_ui_message(*selected_messages, make_warning_message(std::format(
                "The bookmarked reply of turn {} is no longer in this conversation: a compaction "
                "summarised it. It began: \xe2\x80\x9c{}\xe2\x80\x9d",
                bookmark.reply->turn, bookmark.reply->excerpt)));
        }
        wake_ui();
    };

    auto open_prompts_picker = [&](std::string_view replace_token = {}) -> bool {
        auto scope = prompt_history_scope();
        auto bookmarked = bookmarked_session_ids();
        {
            std::lock_guard lock(ui_mutex);
            static_cast<void>(history_store->load());
            if (history_store->empty()) return false;
            tui::open_prompts_picker(prompts_picker_state, history_store->records(),
                                     std::move(scope.session_id), std::move(scope.workspace),
                                     std::move(bookmarked));
            prompts_picker_state.replace_token = replace_token;
        }
        prompt_history.reload();
        wake_ui();
        return true;
    };

    auto insert_from_prompt_history = [&](std::string_view token = {}) {
        if (!open_prompts_picker(token)) {
            append_history("\n⚠  No saved prompts are available yet.\n");
        }
        return true;
    };

    auto open_review_picker = [&](std::function<void(std::optional<std::string>)> on_select) {
        auto base_refs = core::scm::ScmFactory::create(agent->workspace_snapshot().primary())->list_branch_refs();
        {
            std::lock_guard lock(ui_mutex);
            review_picker_state.active = true;
            review_picker_state.selected = 0;
            review_picker_state.mode = ReviewPickerMode::SelectTarget;
            review_picker_state.input_text.clear();
            review_picker_state.base_refs = std::move(base_refs);
            review_picker_state.selected_base_ref = 0;
            refresh_review_base_refs_locked();
            review_picker_state.on_select = std::move(on_select);
        }
        wake_ui();
    };

    // Locates the live review card by id. Returns nullptr once the card has
    // been finalized, cleared, or the user switched to another thread.
    auto find_review_card = [](std::vector<UiMessage>& messages,
                               std::string_view card_id) -> UiMessage* {
        if (card_id.empty()) return nullptr;
        for (auto& message : std::ranges::reverse_view(messages)) {
            if (message.type == MessageType::Review && message.id == card_id) {
                return &message;
            }
        }
        return nullptr;
    };

    auto apply_review_activity = [&](const ThreadRuntime::Ptr& runtime,
                                    bool active,
                                    const std::string& hint) {
        if (!runtime) return;
        bool should_begin_turn = false;
        {
            std::lock_guard lock(ui_mutex);
            runtime->mutate_review_activity([&](ReviewActivity& state) {
                const bool was_active = state.active;
                state.active = active;
                if (active) {
                    state.hint = hint;
                    if (!was_active) {
                        state.started_at = std::chrono::steady_clock::now();
                        should_begin_turn = true;
                    }
                } else {
                    state.hint.clear();
                    state.started_at = std::chrono::steady_clock::time_point::min();
                    if (runtime == current_runtime) {
                        review_details_panel_active = false;
                    }
                }
            });
        }
        if (should_begin_turn) {
            const bool owns = runtime->begin_turn();
            runtime->mutate_review_activity([&](ReviewActivity& state) {
                state.owns_turn = owns;
            });
        }
        animation_cv.notify_one();
        wake_ui();
    };

    // Translates engine progress into the transcript's review card. Runs on
    // the review worker thread, so every mutation happens under ui_mutex and
    // ends with a UI wake — the same contract as the tool-activity callbacks.
    auto apply_review_progress = [&](const ThreadRuntime::Ptr& runtime,
                                    const core::review::Progress& progress) {
        if (!runtime) return;
        using core::review::ProgressPhase;
        const auto now = std::chrono::steady_clock::now();
        const auto elapsed_since = [&now](std::chrono::steady_clock::time_point since) {
            if (since == std::chrono::steady_clock::time_point::min()) {
                return std::string{};
            }
            return format_elapsed_compact(
                std::chrono::duration_cast<std::chrono::seconds>(now - since));
        };
        {
            std::lock_guard lock(ui_mutex);
            auto messages = runtime->messages();
            runtime->mutate_review_activity([&](ReviewActivity& state) {
                auto* card = find_review_card(*messages, state.card_message_id);
                auto& view = state.view;
                const auto row_for_group = [&view](std::size_t group_index)
                    -> ReviewGroupRow* {
                    for (auto& row : view.rows) {
                        if (row.group_index == group_index) return &row;
                    }
                    return nullptr;
                };

                switch (progress.phase) {
                    case ProgressPhase::Planned: {
                        view = ReviewProgressView{};
                        view.hint = state.hint;
                        view.planned = true;
                        view.total_groups = progress.group_total;
                        view.files = progress.files;
                        view.changed_lines = progress.changed_lines;
                        view.skipped_files = progress.skipped_files;
                        view.risk_passes = progress.risk_passes;
                        for (const auto& path : progress.skipped_paths) {
                            view.rows.push_back(ReviewGroupRow{
                                .label = path,
                                .state = ReviewGroupRow::State::Skipped,
                                .elapsed = {},
                                .note = "diff too large",
                            });
                        }
                        append_ui_message(*messages, make_review_message(view));
                        state.card_message_id = messages->back().id;
                        card = &messages->back();
                        break;
                    }
                    case ProgressPhase::GroupStarted: {
                        ReviewGroupRow row{
                            .label = progress.label,
                            .state = ReviewGroupRow::State::Running,
                            .elapsed = {},
                            .note = {},
                            .group_index = progress.group_index,
                            .started_at = now,
                        };
                        const auto skipped = std::ranges::find_if(
                            view.rows,
                            [](const ReviewGroupRow& existing) {
                                return existing.state == ReviewGroupRow::State::Skipped;
                            });
                        view.rows.insert(skipped, std::move(row));
                        break;
                    }
                    case ProgressPhase::RiskPass: {
                        if (auto* row = row_for_group(progress.group_index); row != nullptr) {
                            row->state = ReviewGroupRow::State::RiskPass;
                        }
                        break;
                    }
                    case ProgressPhase::GroupFinished: {
                        if (auto* row = row_for_group(progress.group_index); row != nullptr) {
                            row->state = ReviewGroupRow::State::Done;
                            row->findings = progress.findings;
                            row->blocking = progress.blocking_findings;
                            row->elapsed = elapsed_since(row->started_at);
                        }
                        break;
                    }
                    case ProgressPhase::GroupFailed: {
                        if (auto* row = row_for_group(progress.group_index); row != nullptr) {
                            row->state = ReviewGroupRow::State::Failed;
                            row->note = compact_single_line(progress.failure, 96);
                            row->elapsed = elapsed_since(row->started_at);
                        }
                        break;
                    }
                    case ProgressPhase::Summarizing:
                        // Groups are already sealed. Keep the live card open
                        // while the optional synthesizer rewrites the summary.
                        break;
                    case ProgressPhase::Finished: {
                        view.finished = true;
                        view.interrupted = progress.interrupted;
                        view.failure = progress.failure;
                        view.skipped_files = progress.skipped_files;
                        view.elapsed = elapsed_since(state.started_at);
                        for (auto& row : view.rows) {
                            if (row.state == ReviewGroupRow::State::Running
                                || row.state == ReviewGroupRow::State::RiskPass) {
                                row.state = ReviewGroupRow::State::Skipped;
                                row.note = "not reviewed";
                            }
                        }
                        state.card_message_id.clear();
                        break;
                    }
                }

                if (card != nullptr) {
                    card->review = view;
                }
            });
        }
        animation_cv.notify_one();
        wake_ui();
    };

    using SessionBranchIds = std::pair<std::string, std::string>;
    auto branch_session = [&](const std::vector<core::llm::Message>& branch_messages,
                              std::string branch_context)
        -> std::expected<SessionBranchIds, std::string> {
        if (agent->turn_in_progress()
            || (direct_shell_state
                && direct_shell_state->has_active_for(session_id))) {
            return std::unexpected(
                "Stop all active work before replacing or branching its history.");
        }

        auto original_messages = agent->get_history();
        const std::string snap_mode = agent->get_mode();
        const std::string snap_context = agent->get_context_summary();

        std::string old_session_id;
        std::string old_session_name;
        std::string old_created_at;
        std::string provider_name;
        std::string model_name;
        std::optional<core::session::SessionGoal> snap_goal;
        auto snap_todos = agent->get_todos();
        {
            std::lock_guard lock(ui_mutex);
            old_session_id = session_id;
            old_session_name = session_name;
            old_created_at = session_created_at;
            provider_name = active_provider_name;
            model_name = active_model_name;
            snap_goal = goal_manager.current();
        }

        core::session::SessionData original;
        original.session_id      = old_session_id;
        original.name            = old_session_name;
        original.created_at      = old_created_at;
        original.last_active_at  = core::session::SessionStore::now_iso8601();
        original.working_dir     = agent->workspace_snapshot().primary().string();
        original.provider        = provider_name;
        original.model           = model_name;
        original.mode            = snap_mode;
        original.context_summary = snap_context;
        original.goal            = snap_goal;
        original.todos           = snap_todos;
        original.memory          = agent->session_memory();
        original.prompt          = agent->saved_prompt();

        const auto& budget = core::budget::BudgetTracker::get_instance();
        const auto total = budget.session_total(old_session_id);
        original.stats.prompt_tokens = total.prompt_tokens;
        original.stats.completion_tokens = total.completion_tokens;
        original.stats.cost_usd = budget.session_cost_usd(old_session_id);

        const auto stats_snapshot =
            session_stats_registry->snapshot(old_session_id);
        original.stats.turn_count = stats_snapshot.turn_count;
        original.stats.tool_calls_total = stats_snapshot.tool_calls_total;
        original.stats.tool_calls_success = stats_snapshot.tool_calls_success;
        // Copy only the common metadata before attaching either transcript.
        auto branch = original;
        original.messages = std::move(original_messages);
        original.handoff_summary = core::session::build_handoff_summary(original);

        const std::string new_session_id = core::session::SessionStore::generate_id();
        const std::string new_created_at = core::session::SessionStore::now_iso8601();
        branch.session_id = new_session_id;
        branch.name.clear();  // the fork starts unnamed; the original keeps its name
        branch.created_at = new_created_at;
        branch.last_active_at = new_created_at;
        branch.context_summary = std::move(branch_context);
        branch.messages = branch_messages;
        // The forks follow the conversation; the saved original keeps none.
        branch.forks = current_runtime->metadata().forks;
        branch.handoff_summary = core::session::build_handoff_summary(branch);

        auto branch_lease = session_leases.reserve(branch);
        if (!branch_lease) {
            return std::unexpected(std::format(
                "Failed to reserve branch session: {}", branch_lease.error()));
        }

        std::string error;
        const auto save_generation = current_runtime->request_save();
        {
            std::lock_guard save_lock(current_runtime->save_mutex());
            if (!current_runtime->is_latest_save(save_generation)) {
                return std::unexpected("A newer session snapshot superseded the branch request.");
            }
            if (!session_store->save(original, &error)) {
                return std::unexpected(std::format(
                    "Failed to preserve session: {}",
                    error.empty() ? std::string("unknown save error") : error));
            }
            error.clear();
            if (!session_store->save(branch, &error)) {
                return std::unexpected(std::format(
                    "Failed to create session branch: {}",
                    error.empty() ? std::string("unknown save error") : error));
            }
        }

        {
            std::lock_guard lock(ui_mutex);
            session_id = new_session_id;
            session_name.clear();
            session_created_at = new_created_at;
            session_file_path = session_store->compute_path(branch).string();
            branch_lease->commit();
        }
        agent->set_session_id(new_session_id);
        // The live conversation continues under the branch id; its tool state
        // goes with it.
        core::tools::ToolManager::get_instance().move_session_state(
            old_session_id, new_session_id);
        direct_shell_state->move_session_state(old_session_id, new_session_id);
        current_runtime->set_lease(session_leases.retain(new_session_id));
        sync_runtime_metadata();
        prompt_history.rename_session(old_session_id, new_session_id);
        if (!thread_runtimes.rekey(old_session_id, new_session_id)) {
            return std::unexpected("Failed to rekey the branch runtime.");
        }
        if (thread_forker) thread_forker->rekeyed(old_session_id, new_session_id);
        session_leases.release(old_session_id);
        wake_ui();
        return SessionBranchIds{old_session_id, new_session_id};
    };

    // /fork copies the visible conversation into a new thread and switches to
    // it. The original keeps its id and keeps running if it was: a hidden
    // thread runs on. A running turn is copied up to its last complete step,
    // because get_history() only returns a replayable prefix.
    auto fork_session = [&]() -> core::commands::CommandOperationResult {
        sync_runtime_metadata();
        const auto parent = current_runtime;
        auto branch = live_session_data(parent);
        if (!branch) {
            return {.ok = false, .message = "There is no conversation to fork."};
        }
        const std::string parent_id = branch->session_id;
        const std::string parent_label = thread_display_label(parent);
        const bool parent_running = parent->agent()->turn_in_progress();
        const auto parent_selection = parent->metadata();

        branch->session_id = core::session::SessionStore::generate_id();
        branch->name.clear();  // the fork starts unnamed; the original keeps its name
        // A copy is neither the original's fork nor the parent of its forks:
        // those report to the original.
        branch->forks = {};
        branch->created_at = core::session::SessionStore::now_iso8601();
        branch->last_active_at = branch->created_at;
        branch->handoff_summary = core::session::build_handoff_summary(*branch);

        std::string error;
        if (!session_store->save(*branch, &error)) {
            return {.ok = false, .message = std::format(
                "Failed to create the fork: {}",
                error.empty() ? std::string("unknown save error") : error)};
        }
        if (const auto failure = resume_session(*branch); failure.has_value()) {
            return {.ok = false, .message = std::format("Failed to open the fork: {}", *failure)};
        }

        // resume_session opens a saved session in Manual mode; a fork keeps
        // the parent's model selection, as a new thread does.
        {
            std::lock_guard lock(ui_mutex);
            model_selection_mode = parent_selection.model_selection.mode;
            manual_provider_name = parent_selection.model_selection.manual_provider_name;
            manual_model_name = parent_selection.model_selection.manual_model_name;
            active_router_policy = parent_selection.model_selection.router_policy;
            recent_model_selections = parent_selection.recent_model_selections;
            refresh_status_labels();
        }
        sync_runtime_metadata();

        append_history(std::format(
            "\n»  Forked from {} ({}).{} Use /threads to switch back.\n",
            parent_label,
            parent_id,
            parent_running
                ? " It is still running; this copy ends at its last completed step."
                : ""));
        return {.ok = true, .message = std::format(
            "Forked this conversation into thread {} ({}).",
            thread_display_label(current_runtime),
            branch->session_id)};
    };

    configure_runtime_efficiency = [&](const ThreadRuntime::Ptr& runtime) {
      runtime->agent()->set_efficiency_decision_fn(
        [owner = std::weak_ptr{runtime}, session_store, session_stats_registry, direct_shell_state,
         &thread_runtimes, &ui_mutex, &session_id, &session_name, &session_created_at,
         &session_file_path, &active_provider_name, &active_model_name,
         &wake_ui, &goal_manager, &prompt_history, &thread_forker,
         &session_leases](const core::session::SessionEfficiencyDecision& decision) {
            // Rotation rewrites session identity and selected presentation
            // state. Defer it while this runtime is hidden; the next visible
            // turn may evaluate the same pressure again without data loss.
            const auto runtime = owner.lock();
            if (!runtime || thread_runtimes.current() != runtime) {
                return;
            }
            const auto runtime_agent = runtime->agent();
            auto snap_messages = runtime_agent->get_history();
            auto snap_mode = runtime_agent->get_mode();
            auto snap_context = runtime_agent->get_context_summary();
            auto snap_todos = runtime_agent->get_todos();

            core::session::SessionData archived;
            {
                std::lock_guard lock(ui_mutex);
                if (session_id != runtime->session_id()) {
                    return;
                }
                archived.session_id = session_id;
                archived.name = session_name;
                archived.created_at = session_created_at;
                archived.provider = active_provider_name;
                archived.model = active_model_name;
                archived.goal = goal_manager.current();
                archived.todos = std::move(snap_todos);
            }
            archived.last_active_at = core::session::SessionStore::now_iso8601();
            archived.working_dir = runtime_agent->workspace_snapshot().primary().string();
            archived.mode = snap_mode;
            archived.context_summary = snap_context;
            archived.messages = std::move(snap_messages);
            archived.memory = runtime_agent->session_memory();
            archived.handoff_summary = core::session::build_handoff_summary(archived);

            const auto& budget = core::budget::BudgetTracker::get_instance();
            const auto total = budget.session_total(archived.session_id);
            archived.stats.prompt_tokens = total.prompt_tokens;
            archived.stats.completion_tokens = total.completion_tokens;
            archived.stats.cost_usd = budget.session_cost_usd(archived.session_id);
            const auto stats_snapshot =
                session_stats_registry->snapshot(archived.session_id);
            archived.stats.turn_count = stats_snapshot.turn_count;
            archived.stats.tool_calls_total = stats_snapshot.tool_calls_total;
            archived.stats.tool_calls_success = stats_snapshot.tool_calls_success;

            std::string save_error;
            if (!session_store->save(archived, &save_error)) {
                core::logging::warn(
                    "Skipping TUI session rotation for {} because archival save failed: {}",
                    archived.session_id,
                    save_error);
                {
                    std::lock_guard lock(ui_mutex);
                    append_ui_message(*runtime->messages(), make_warning_message(std::format(
                        "Filo skipped an internal session rotation because it could not archive the current segment.\nSession: {}\nReason: {}\nYour full context is still intact and no history was compacted.",
                        archived.session_id,
                        save_error.empty() ? std::string("unknown archival error.") : save_error)));
                }
                wake_ui();
                return;
            }

            const std::string old_session_id = archived.session_id;
            const std::string new_session_id = core::session::SessionStore::generate_id();
            const std::string new_created_at = core::session::SessionStore::now_iso8601();
            core::session::SessionData new_segment;
            new_segment.session_id = new_session_id;
            new_segment.created_at = new_created_at;
            auto new_segment_lease = session_leases.reserve(new_segment);
            if (!new_segment_lease) {
                core::logging::warn(
                    "Skipping TUI session rotation because the new segment could not be reserved: {}",
                    new_segment_lease.error());
                return;
            }

            runtime_agent->compact_history(archived.handoff_summary);
            // Runtime-local identity: always safe — this agent is the only
            // consumer of its own session id.
            runtime_agent->set_session_id(new_session_id);
            // Compaction continues the same conversation: keep its tool state.
            core::tools::ToolManager::get_instance().move_session_state(
                old_session_id, new_session_id);
            direct_shell_state->move_session_state(old_session_id, new_session_id);

            // TOCTOU guard: the selected-thread check at the top of this
            // lambda is advisory only. Re-validate under ui_mutex that this
            // runtime still owns the shared session identity before touching
            // process-wide state; a thread switch in between would otherwise
            // let rotation overwrite another thread's globals.
            bool still_selected = false;
            {
                std::lock_guard lock(ui_mutex);
                still_selected = (session_id == old_session_id);
                if (still_selected) {
                    session_id = new_session_id;
                    session_created_at = new_created_at;
                    session_file_path = session_store->compute_path(new_segment).string();
                }
            }
            if (!still_selected) {
                core::logging::warn(
                    "Thread selection changed mid-rotation; the rotated segment "
                    "continues as a background thread ({})",
                    runtime->session_id());
            } else {
                core::budget::BudgetTracker::get_instance().reset_session(old_session_id);
                // The old segment's stats were persisted into `archived.stats`
                // above; drop them so the registry does not grow per rotation.
                session_stats_registry->reset(old_session_id);
            }

            {
                std::lock_guard lock(ui_mutex);
                const std::string reason = decision.reason.empty()
                    ? std::string("session growth exceeded the efficiency budget.")
                    : decision.reason;
                append_ui_message(*runtime->messages(), make_system_disclosure_message(
                    "Internal session rotated to keep the working set lean (context preserved).",
                    std::format(
                        "Previous segment: {}\nNew segment: {}\nReason: {}",
                        old_session_id,
                        new_session_id,
                        reason)));
                new_segment_lease->commit();
            }
            runtime->set_lease(session_leases.retain(new_session_id));
            runtime->mutate_metadata([&](ThreadRuntimeMetadata& metadata) {
                metadata.session_id = new_session_id;
                metadata.created_at = new_created_at;
                metadata.file_path = session_store->compute_path(new_segment).string();
            });
            prompt_history.rename_session(old_session_id, new_session_id);
            if (!thread_runtimes.rekey(old_session_id, new_session_id)) {
                core::logging::warn(
                    "Could not rekey rotated thread runtime {} to {}.",
                    old_session_id,
                    new_session_id);
            } else if (thread_forker) {
                thread_forker->rekeyed(old_session_id, new_session_id);
            }
            session_leases.release(old_session_id);
            wake_ui();
        });
    };
    configure_runtime_efficiency(current_runtime);

    std::function<std::string()> apply_active_profile_live;
    std::function<std::string()> reload_mcp_live;

    // What a provider and model say about the effort of a turn on them.
    // Presentation only: every answer comes from what is already loaded.
    auto effort_target_for = [&](std::string_view provider_name, std::string_view model_name) {
        EffortTarget target;
        target.provider = std::string(provider_name);
        target.model = std::string(model_name);
        try {
            const auto provider = provider_manager.get_provider(target.provider);
            target.configured = provider->configured_effort();
            target.capabilities = provider->reasoning_capabilities(model_name);
            target.catalog_default = provider->catalog_default_effort(model_name);
        } catch (...) {
            // Router and Auto name no registered provider: nothing is known.
        }
        const auto& providers = config_manager.get_config().providers;
        if (const auto it = providers.find(target.provider); it != providers.end()) {
            target.configured_origin = it->second.reasoning_effort_origin;
        }
        return target;
    };
    // The level the footer badge and the "model in use" notice name.
    auto effort_label_for = [&](const EffortTarget& target) {
        return effort_badge_label(
            resolve_effective_effort(session_effort_value, target),
            effort_badge_mode(config_manager.get_config().ui_effort));
    };
    // The badge's level. Asking the provider on every frame would copy its
    // catalog each time, so the answer is kept until what decides it changes,
    // and refreshed once a second besides: a catalog can publish the model's
    // default after the badge first drew.
    struct EffortBadgeCache {
        std::string key;
        std::chrono::steady_clock::time_point computed_at;
        std::string label;
    };
    EffortBadgeCache effort_badge_cache;

    auto provider_for_current_thread = [&](std::string_view provider_name)
        -> std::expected<std::shared_ptr<core::llm::LLMProvider>, std::string> {
        std::shared_ptr<core::llm::LLMProvider> provider;
        try {
            provider = provider_manager.get_provider(std::string(provider_name));
        } catch (const std::exception& error) {
            return std::unexpected(error.what());
        }

        // Preserve the legacy provider instance in the ordinary one-thread
        // case. Once concurrent runtimes exist, every model switch must use a
        // private provider, just as a separate Filo process would.
        if (thread_runtimes.size() == 1) {
            return provider;
        }
        auto isolated = provider->fork_for_parallel_request();
        if (!isolated) {
            return std::unexpected(std::format(
                "Provider '{}' cannot isolate concurrent thread requests.",
                provider_name));
        }
        return isolated;
    };

    // Friendly subject for the manual model now in use: registry or live-catalog
    // display name and context when we know them, otherwise provider · id.
    // Local GGUF picks stay on the file stem so a colliding alias cannot
    // relabel them as a hosted model.
    auto manual_model_in_use_notice = [&]() {
        const std::string provider = std::string(
            core::llm::provider_display_name(manual_provider_name));
        const std::string& model_id = manual_model_name;
        std::string label;
        int context_tokens = 0;

        auto apply_card = [&](const core::llm::ModelInfo& info) {
            context_tokens = info.context_window;
            if (!info.display_name.empty()) {
                label = info.display_name;
            }
        };

        if (manual_provider_name != "local" && !model_id.empty()) {
            if (const auto info = core::llm::ModelRegistry::instance().lookup(model_id)) {
                apply_card(*info);
            } else {
                const auto snapshot = core::llm::ModelCatalogAvailability::instance()
                    .snapshot(manual_provider_name);
                for (const auto& model : snapshot.models) {
                    if (model.canonical_id == model_id
                        || std::ranges::find(model.aliases, model_id) != model.aliases.end()) {
                        apply_card(model);
                        break;
                    }
                }
            }
        }

        if (label.empty()) {
            label = model_id.empty()
                ? provider + " · <provider default>"
                : provider + " · " + model_id;
        }
        // The window the context gauge measures against: the endpoint's
        // serving window for this model, which can differ from the card.
        if (llm_provider && manual_provider_name != "local") {
            if (const int window = llm_provider->max_context_size_for(model_id); window > 0) {
                context_tokens = window;
            }
        }
        return core::commands::format_model_in_use_notice(
            label, context_tokens,
            effort_label_for(effort_target_for(manual_provider_name, model_id)));
    };

    auto routing_in_use_notice = [&](std::string_view mode_label) {
        const std::string policy = active_router_policy.empty()
            ? std::string("<unset>")
            : active_router_policy;
        return core::commands::format_model_in_use_notice(
            std::format("{} · {}", mode_label, policy),
            0,
            session_effort_value);
    };

    auto activate_manual_mode = [&]() -> std::string {
        auto selected_provider = provider_for_current_thread(manual_provider_name);
        if (!selected_provider) {
            return std::format(
                "Failed to activate Manual mode using '{}': {}",
                manual_provider_name,
                selected_provider.error());
        }
        try {
            auto provider = *selected_provider;
            agent->set_provider(provider);
            agent->set_active_provider_name(manual_provider_name);
            llm_provider = provider;
            model_selection_mode = ModelSelectionMode::Manual;
            agent->set_active_model(manual_model_name);
            sync_mcp_sampling_backend(provider, manual_model_name);
            refresh_status_labels();
            sync_runtime_metadata();
            refresh_quota_in_background(provider);

            std::string message = manual_model_in_use_notice();
            const std::string hint = provider_setup_hint(manual_provider_name);
            if (!hint.empty()) {
                message += "\n   " + hint;
            }
            return message;
        } catch (const std::exception& e) {
            return std::format(
                "Failed to activate Manual mode using '{}': {}",
                manual_provider_name,
                e.what());
        }
    };

    auto activate_router_mode = [&]() -> std::string {
        if (!router_available) {
            return "Router mode is unavailable: add at least one policy in config.router.policies.";
        }
        if (!router_provider_template) {
            return "Router mode is unavailable: router provider was not initialised.";
        }

        auto selected_provider = std::dynamic_pointer_cast<
            core::llm::providers::RouterProvider>(
                router_provider_template->fork_for_parallel_request());
        if (!selected_provider) {
            return "Router mode could not create an isolated provider for this thread.";
        }
        if (!active_router_policy.empty()
            && !selected_provider->set_active_policy(active_router_policy)) {
            return std::format(
                "Router policy '{}' is no longer available.", active_router_policy);
        }
        router_provider = selected_provider;
        model_selection_mode = ModelSelectionMode::Router;
        active_router_policy = selected_provider->active_policy();
        agent->set_provider(router_provider);
        agent->set_active_provider_name("router");
        llm_provider = router_provider;
        agent->set_active_model(router_policy_label());
        sync_mcp_sampling_backend(router_provider, {});
        refresh_status_labels();
        sync_runtime_metadata();

        return routing_in_use_notice("Router");
    };

    auto activate_auto_mode = [&]() -> std::string {
        if (!router_available) {
            return "Auto mode is unavailable: configure config.router with strategy=smart and at least one policy.";
        }
        if (!router_provider_template) {
            return "Auto mode is unavailable: router provider was not initialised.";
        }

        auto selected_provider = std::dynamic_pointer_cast<
            core::llm::providers::RouterProvider>(
                router_provider_template->fork_for_parallel_request());
        if (!selected_provider) {
            return "Auto mode could not create an isolated provider for this thread.";
        }
        if (!active_router_policy.empty()
            && !selected_provider->set_active_policy(active_router_policy)) {
            return std::format(
                "Router policy '{}' is no longer available.", active_router_policy);
        }
        router_provider = selected_provider;
        model_selection_mode = ModelSelectionMode::Auto;
        active_router_policy = selected_provider->active_policy();
        agent->set_provider(router_provider);
        agent->set_active_provider_name("auto");
        llm_provider = router_provider;
        agent->set_active_model("auto");
        sync_mcp_sampling_backend(router_provider, {});
        refresh_status_labels();
        sync_runtime_metadata();

        return routing_in_use_notice("Auto");
    };

    reload_mcp_live = [&]() -> std::string {
        config = config_manager.get_config();
        if (session_tools_override.has_value()) config.builtin_tools = *session_tools_override;
        core::mcp::McpConnectionManager::get_instance().connect_all_async(
            config,
            tool_manager,
            llm_provider,
            model_selection_mode == ModelSelectionMode::Manual
                ? manual_model_name
                : std::string{});

        refresh_status_labels();
        animation_cv.notify_one();
        wake_ui();
        return "Reconnecting MCP servers in the background.";
    };

    apply_active_profile_live = [&]() -> std::string {
        const auto loaded = config_manager.get_config();
        config = loaded;
        if (session_tools_override.has_value()) config.builtin_tools = *session_tools_override;

        core::llm::ProviderDescriptorSet next_registered_providers;
        std::unordered_map<std::string, std::string> next_provider_models;
        for (const auto& [name, pconfig] : config.providers) {
            if (auto provider = core::llm::ProviderFactory::create_provider(name, pconfig)) {
                const auto caps = provider->capabilities();
                provider_manager.register_provider(name, provider);
                next_registered_providers.insert({name, caps.is_local});
                next_provider_models[name] = pconfig.model;
            }
        }

        if (next_registered_providers.empty()) {
            return "the selected profile leaves no usable providers.";
        }

        registered_providers = std::move(next_registered_providers);
        provider_default_models = std::move(next_provider_models);

        router_engine = std::make_shared<core::llm::routing::RouterEngine>(
            config.router,
            registered_providers);
        router_provider_template = std::make_shared<core::llm::providers::RouterProvider>(
            provider_manager,
            router_engine,
            provider_default_models);
        router_provider = router_provider_template;
        router_available = config.router.enabled && !router_engine->list_policies().empty();
        active_router_policy = router_engine->active_policy();

        manual_provider_name = config.default_provider;
        if (!core::llm::contains_provider(registered_providers, manual_provider_name)) {
            manual_provider_name = registered_providers.begin()->name;
        }
        if (const auto it = config.providers.find(manual_provider_name);
            it != config.providers.end()) {
            manual_model_name = it->second.model;
        } else {
            manual_model_name.clear();
        }

        const ModelSelectionMode preferred_mode = parse_model_selection_mode(
            config.default_model_selection);
        if (preferred_mode == ModelSelectionMode::Router) {
            const std::string result = activate_router_mode();
            if (!core::commands::is_model_switch_success(result)) {
                activate_manual_mode();
            }
        } else if (preferred_mode == ModelSelectionMode::Auto) {
            const std::string result = activate_auto_mode();
            if (!core::commands::is_model_switch_success(result)) {
                activate_manual_mode();
            }
        } else {
            activate_manual_mode();
        }

        switch_agent_mode(normalize_mode(config.default_mode));

        set_yolo_mode_enabled(
            parse_approval_mode(config.default_approval_mode) == ApprovalMode::Yolo);

        ui_show_banner = visibility_setting_enabled(config.ui_banner, true);
        ui_show_footer = visibility_setting_enabled(config.ui_footer, true);
        ui_show_model_info = visibility_setting_enabled(config.ui_model_info, true);
        ui_show_context_usage = visibility_setting_enabled(config.ui_context_usage, true);
        ui_show_timestamps = visibility_setting_enabled(config.ui_timestamps, true);
        ui_show_spinner = visibility_setting_enabled(config.ui_spinner, true);
        ui_show_reasoning = visibility_setting_enabled(config.ui_reasoning, true);
        apply_theme_setting(config.ui_theme);
        ui_input_height_percent = input_height_percent_of(config);
        agent->apply_auto_compact_setting(config);
        prompt_cache_settings.store(core::agent::prompt_cache_guard_settings(config));
        agent->reload_subagent_profiles(config);
        agent->apply_tool_setting(config);

        core::mcp::McpConnectionManager::get_instance().connect_all_async(
            config,
            tool_manager,
            llm_provider,
            model_selection_mode == ModelSelectionMode::Manual
                ? manual_model_name
                : std::string{});

        refresh_status_labels();
        animation_cv.notify_one();
        wake_ui();

        return "Applied profile live.";
    };

    // Keep status labels coherent with startup mode.
    refresh_status_labels();

    struct MentionSnapshot {
        std::optional<core::context::ActiveMention> active;
        std::vector<MentionSuggestion> suggestions;
    };

    struct CommandSnapshot {
        bool insert_prompt = false;
        std::optional<core::commands::ActiveCommandToken> active;
        std::vector<CommandSuggestion> suggestions;
    };

    // Saved sessions for the `#` conversation picker. The picker re-queries on
    // every keystroke, so the catalogue is reused for a few seconds (and
    // rebuilt at once when the thread or its project changes) instead of
    // stat-ing every session file per key.
    struct CachedReferenceCatalogue {
        core::session::SessionReferenceCatalogue catalogue;
        std::string key;
        std::chrono::steady_clock::time_point built_at;
    };
    std::optional<CachedReferenceCatalogue> reference_catalogue;
    auto session_reference_catalogue = [&]() -> const core::session::SessionReferenceCatalogue& {
        constexpr auto kTtl = std::chrono::seconds(5);
        const auto now = std::chrono::steady_clock::now();
        const std::string session_id = current_runtime->session_id();
        const auto workspace = current_runtime->agent()->workspace_snapshot();
        const std::string project = workspace.primary().string();
        // Workspace directories, without the single files granted as attachments.
        const auto additional = workspace.additional_directories();
        std::string key = std::format("{}\n{}", session_id, project);
        for (const auto& dir : additional) {
            key += '\n';
            key += dir.string();
        }
        if (!reference_catalogue.has_value() || reference_catalogue->key != key
            || now - reference_catalogue->built_at > kTtl) {
            reference_catalogue = CachedReferenceCatalogue{
                .catalogue = {session_store->list(), project, session_id, additional,
                              bookmarked_session_ids()},
                .key = std::move(key),
                .built_at = now,
            };
        }
        return reference_catalogue->catalogue;
    };

    // The project's notes for the `$` picker, reused the same way.
    struct CachedNoteCatalogue {
        core::notes::NoteReferenceCatalogue catalogue;
        std::string key;
        std::chrono::steady_clock::time_point built_at;
    };
    std::optional<CachedNoteCatalogue> note_catalogue;
    auto note_reference_catalogue = [&]() -> const core::notes::NoteReferenceCatalogue& {
        constexpr auto kTtl = std::chrono::seconds(5);
        const auto now = std::chrono::steady_clock::now();
        std::string key = current_runtime->agent()->workspace_snapshot().primary().string();
        if (!note_catalogue.has_value() || note_catalogue->key != key
            || now - note_catalogue->built_at > kTtl) {
            const auto notes = core::notes::NoteStore::for_workspace(key).list();
            note_catalogue = CachedNoteCatalogue{
                .catalogue = core::notes::NoteReferenceCatalogue(notes ? *notes : std::vector<core::notes::Note>{}),
                .key = std::move(key),
                .built_at = now,
            };
        }
        return note_catalogue->catalogue;
    };

    auto current_mention_snapshot = [&]() -> MentionSnapshot {
        MentionSnapshot snapshot;
        snapshot.active = core::context::find_active_mention(
            input_text,
            static_cast<std::size_t>(std::max(input_cursor_position, 0)));
        if (snapshot.active.has_value()) {
            const auto index = mention_index_snapshot();
            snapshot.suggestions = search_mention_index(
                *index,
                snapshot.active->raw_path,
                kMaxAutocompleteSuggestions);
        }
        return snapshot;
    };

    struct SessionReferenceSnapshot {
        std::optional<core::session::ActiveSessionReference> active;
        std::vector<core::session::SessionReferenceSuggestion> suggestions;
    };

    // `#` opens the conversation picker; it is only "active" while something
    // matches, so `#123`, `#include` or prose after a reference stay quiet.
    auto current_session_reference_snapshot = [&]() -> SessionReferenceSnapshot {
        SessionReferenceSnapshot snapshot;
        auto active = core::session::find_active_session_reference(
            input_text,
            static_cast<std::size_t>(std::max(input_cursor_position, 0)));
        if (!active.has_value()) {
            return snapshot;
        }
        snapshot.suggestions = session_reference_catalogue().search(
            active->query, kMaxAutocompleteSuggestions);
        if (!snapshot.suggestions.empty()) {
            snapshot.active = std::move(active);
        }
        return snapshot;
    };

    auto sync_session_reference_picker = [&](const SessionReferenceSnapshot& snapshot) {
        session_reference_picker.sync(
            snapshot.active.has_value()
                ? std::format("{}|{}", snapshot.active->replace_begin, snapshot.active->query)
                : std::string{},
            static_cast<int>(snapshot.suggestions.size()));
    };

    auto session_reference_picker_visible = [&](const SessionReferenceSnapshot& snapshot) {
        return snapshot.active.has_value() && !session_reference_picker.suppressed;
    };

    auto session_reference_accepts_on_enter = [&](const SessionReferenceSnapshot& snapshot) {
        const auto selected = static_cast<std::size_t>(session_reference_picker.selected);
        return core::session::session_reference_accepts_on_enter(
            snapshot.active->query, snapshot.suggestions[selected].session_id);
    };

    struct NoteReferenceSnapshot {
        std::optional<core::notes::ActiveNoteReference> active;
        std::vector<core::notes::NoteReferenceSuggestion> suggestions;
    };

    // `$` opens the note picker; like `#`, it is only "active" while
    // something matches, so `$5` or `$HOME` stay quiet.
    auto current_note_reference_snapshot = [&]() -> NoteReferenceSnapshot {
        NoteReferenceSnapshot snapshot;
        auto active = core::notes::find_active_note_reference(
            input_text,
            static_cast<std::size_t>(std::max(input_cursor_position, 0)));
        if (!active.has_value()) {
            return snapshot;
        }
        snapshot.suggestions = note_reference_catalogue().search(active->query, kMaxAutocompleteSuggestions);
        if (!snapshot.suggestions.empty()) {
            snapshot.active = std::move(active);
        }
        return snapshot;
    };

    auto sync_note_reference_picker = [&](const NoteReferenceSnapshot& snapshot) {
        note_reference_picker.sync(
            snapshot.active.has_value()
                ? std::format("{}|{}", snapshot.active->replace_begin, snapshot.active->query)
                : std::string{},
            static_cast<int>(snapshot.suggestions.size()));
    };

    auto note_reference_picker_visible = [&](const NoteReferenceSnapshot& snapshot) {
        return snapshot.active.has_value() && !note_reference_picker.suppressed;
    };

    auto note_reference_accepts_on_enter = [&](const NoteReferenceSnapshot& snapshot) {
        const auto selected = static_cast<std::size_t>(note_reference_picker.selected);
        return core::notes::note_reference_accepts_on_enter(snapshot.active->query,
                                                            snapshot.suggestions[selected].id);
    };

    auto accept_selected_note_reference = [&]() -> bool {
        auto snapshot = current_note_reference_snapshot();
        sync_note_reference_picker(snapshot);
        if (!note_reference_picker_visible(snapshot)) {
            return false;
        }
        const auto& suggestion = snapshot.suggestions[static_cast<std::size_t>(note_reference_picker.selected)];
        const auto completed = core::notes::apply_note_reference_completion(input_text, *snapshot.active,
                                                                            suggestion.id);
        input_text = completed.text;
        input_cursor_position = static_cast<int>(completed.cursor);
        note_reference_picker.clear();
        wake_ui();
        return true;
    };

    auto accept_selected_session_reference = [&]() -> bool {
        auto snapshot = current_session_reference_snapshot();
        sync_session_reference_picker(snapshot);
        if (!session_reference_picker_visible(snapshot)) {
            return false;
        }
        const auto& suggestion =
            snapshot.suggestions[static_cast<std::size_t>(session_reference_picker.selected)];
        const auto completed = core::session::apply_session_reference_completion(
            input_text, *snapshot.active, suggestion.session_id);
        input_text = completed.text;
        input_cursor_position = static_cast<int>(completed.cursor);
        session_reference_picker.clear();
        wake_ui();
        return true;
    };

    auto sync_mention_picker = [&](const MentionSnapshot& snapshot) {
        const std::string_view key = snapshot.active.has_value()
            ? (snapshot.active->quoted ? "q|" : "u|")
            : "";
        const std::string full_key = snapshot.active.has_value()
            ? std::string(key) + snapshot.active->raw_path
            : "";
        mention_picker.sync(full_key, static_cast<int>(snapshot.suggestions.size()));
    };

    auto current_command_snapshot = [&]() -> CommandSnapshot {
        CommandSnapshot snapshot;
        const auto cursor = static_cast<std::size_t>(std::max(input_cursor_position, 0));
        if (const auto token = inline_prompts_token(input_text, cursor); !token.empty()) {
            snapshot.insert_prompt = true;
            snapshot.active = core::commands::ActiveCommandToken{
                cursor - token.size(), cursor, std::string(token)};
            snapshot.suggestions.push_back(CommandSuggestion{
                .display_name = "/prompts",
                .insertion_text = "/prompts",
                .description = "Insert a previous prompt at the cursor",
                .aliases_label = {},
            });
            return snapshot;
        }
        snapshot.active = core::commands::find_active_command(input_text, cursor);
        if (snapshot.active.has_value()) {
            snapshot.suggestions = search_command_index(
                command_index,
                snapshot.active->token,
                kMaxAutocompleteSuggestions);
        }
        return snapshot;
    };

    auto sync_command_picker = [&](const CommandSnapshot& snapshot) {
        const std::string key = snapshot.active.has_value() ? snapshot.active->token : "";
        command_picker.sync(key, static_cast<int>(snapshot.suggestions.size()));
    };

    auto accept_selected_mention = [&]() -> bool {
        auto snapshot = current_mention_snapshot();
        sync_mention_picker(snapshot);
        if (!snapshot.active.has_value() || snapshot.suggestions.empty()) {
            return false;
        }

        const auto& suggestion =
            snapshot.suggestions[static_cast<std::size_t>(mention_picker.selected)];
        const auto completed = core::context::apply_mention_completion(
            input_text, *snapshot.active, suggestion.insertion_text);
        input_text = completed.text;
        input_cursor_position = static_cast<int>(completed.cursor);
        mention_picker.key.clear();
        mention_picker.selected = 0;
        wake_ui();
        return true;
    };

    auto accept_selected_command = [&]() -> bool {
        auto snapshot = current_command_snapshot();
        sync_command_picker(snapshot);
        if (!snapshot.active.has_value() || snapshot.suggestions.empty()) {
            return false;
        }

        const auto& suggestion =
            snapshot.suggestions[static_cast<std::size_t>(command_picker.selected)];
        const auto completed = core::commands::apply_command_completion(
            input_text, *snapshot.active, suggestion.insertion_text);
        input_text = completed.text;
        input_cursor_position = static_cast<int>(completed.cursor);
        if (suggestion.accepts_arguments
            && input_cursor_position == static_cast<int>(input_text.size())) {
            input_text.push_back(' ');
            ++input_cursor_position;
        }
        command_picker.key.clear();
        command_picker.selected = 0;
        wake_ui();
        return true;
    };

    auto has_pending_mention_completion = [&]() -> bool {
        auto snapshot = current_mention_snapshot();
        sync_mention_picker(snapshot);
        if (!snapshot.active.has_value() || snapshot.suggestions.empty()) {
            return false;
        }

        const auto& suggestion =
            snapshot.suggestions[static_cast<std::size_t>(mention_picker.selected)];
        return suggestion.insertion_text != snapshot.active->raw_path;
    };

    auto has_pending_command_completion = [&]() -> bool {
        auto snapshot = current_command_snapshot();
        sync_command_picker(snapshot);
        if (!snapshot.active.has_value() || snapshot.suggestions.empty()) {
            return false;
        }

        const auto& suggestion =
            snapshot.suggestions[static_cast<std::size_t>(command_picker.selected)];
        return suggestion.insertion_text != snapshot.active->token;
    };

    auto describe_models = [&]() -> std::string {
        auto join_values = [](const std::vector<std::string>& values) {
            std::string out;
            for (std::size_t i = 0; i < values.size(); ++i) {
                if (i > 0) out += ", ";
                out += values[i];
            }
            return out.empty() ? std::string("<none>") : out;
        };

        std::vector<std::string> provider_names;
        std::vector<std::string> live_provider_models;
        provider_names.reserve(config.providers.size());
        for (const auto& [name, provider_cfg] : config.providers) {
            std::string entry = name;
            if (!provider_cfg.model.empty()) {
                entry += " (" + provider_cfg.model + ")";
            }
            provider_names.push_back(std::move(entry));

            auto snapshot = core::llm::ModelCatalogAvailability::instance().snapshot(name);
            if (!core::llm::is_local_provider(registered_providers, name)
                && snapshot.refresh_due()) {
                try {
                    core::llm::request_model_catalog_discovery(
                        provider_manager.get_provider(name),
                        {.timeout_ms = 1000});
                    snapshot = core::llm::ModelCatalogAvailability::instance().snapshot(name);
                } catch (const std::exception&) {
                }
            }
            if (!snapshot.models.empty()) {
                std::vector<std::string> ids;
                ids.reserve(std::min<std::size_t>(snapshot.models.size(), 12));
                for (const auto& model : snapshot.models) {
                    if (ids.size() == 12) break;
                    ids.push_back(model.canonical_id);
                }
                std::string live = name + ": " + join_values(ids);
                if (snapshot.models.size() > ids.size()) {
                    live += std::format(", +{} more", snapshot.models.size() - ids.size());
                }
                live_provider_models.push_back(std::move(live));
            } else if (snapshot.awaiting_first_catalog()) {
                live_provider_models.push_back(name + ": discovery running");
            }
        }
        std::ranges::sort(provider_names);
        std::ranges::sort(live_provider_models);

        const auto policy_names = router_engine->list_policies();

        const std::string mode =
            model_selection_mode == ModelSelectionMode::Router ? "Router" :
            model_selection_mode == ModelSelectionMode::Auto   ? "Auto"   : "Manual";
        const std::string manual_info = std::format(
            "{} ({})",
            manual_provider_name,
            manual_model_name.empty() ? "<provider default>" : manual_model_name);
        const std::string router_info = router_available
            ? router_policy_label()
            : "<unavailable>";

        return std::format(
            "Mode: {}\n"
            "        Manual: {}\n"
            "        Router: {}\n"
            "        Providers: {}\n"
            "        Live models: {}\n"
            "        Policies: {}",
            mode,
            manual_info,
            router_info,
            join_values(provider_names),
            join_values(live_provider_models),
            join_values(policy_names));
    };

    auto persist_model_preferences = [&]() -> core::config::ModelPersistenceResult {
        if (current_runtime != thread_runtimes.primary()) {
            return core::config::ModelPersistenceResult::non_primary();
        }
        const std::string mode =
            model_selection_mode == ModelSelectionMode::Router ? "router" :
            model_selection_mode == ModelSelectionMode::Auto   ? "auto"   : "manual";
        const std::string specific_model =
            (model_selection_mode == ModelSelectionMode::Manual && !manual_model_name.empty())
                ? manual_model_name
                : "";
        return model_defaults.persist(manual_provider_name, mode, specific_model);
    };

    auto with_model_persistence_notice = [](
        std::string message,
        const core::config::ModelPersistenceResult& persistence) {
        using enum core::config::ModelPersistenceStatus;
        if (persistence.status == SessionOnly) {
            message += std::format("\n   ℹ  {}", persistence.detail);
        } else if (persistence.status == Failed) {
            message += std::format("\n   ⚠  {}", persistence.detail);
        }
        return message;
    };

    auto finish_model_switch_message = [&](
        std::string message,
        const core::config::ModelPersistenceResult& persistence) {
        if (!core::commands::is_model_switch_success(message)) {
            return message;
        }
        message = core::commands::append_model_in_use_source(
            std::move(message),
            persistence.status == core::config::ModelPersistenceStatus::Saved);
        return with_model_persistence_notice(std::move(message), persistence);
    };

    auto with_persisted_model_preferences = [&](std::string message) -> std::string {
        if (!core::commands::is_model_switch_success(message)) {
            return message;
        }
        return finish_model_switch_message(
            std::move(message), persist_model_preferences());
    };

    auto current_model_selection_snapshot = [&]() -> ModelSelectionSnapshot {
        return ModelSelectionSnapshot{
            .mode = model_selection_mode,
            .manual_provider_name = manual_provider_name,
            .manual_model_name = manual_model_name,
            .router_policy = active_router_policy,
        };
    };

    auto record_model_selection_change = [&](const ModelSelectionSnapshot& before) {
        const ModelSelectionSnapshot after = current_model_selection_snapshot();
        if (before != after) {
            record_model_switch(recent_model_selections, before, after);
            sync_runtime_metadata();
        }
    };

    auto finalize_model_switch = [&](const ModelSelectionSnapshot& before,
                                     std::string message) -> std::string {
        if (core::commands::is_model_switch_success(message)) {
            record_model_selection_change(before);
        }
        return with_persisted_model_preferences(std::move(message));
    };

    auto restore_model_selection = [&](const ModelSelectionSnapshot& target) -> std::string {
        switch (target.mode) {
            case ModelSelectionMode::Manual: {
                if (!core::llm::contains_provider(registered_providers, target.manual_provider_name)) {
                    return std::format(
                        "Previous provider '{}' is no longer available.",
                        target.manual_provider_name);
                }
                manual_provider_name = target.manual_provider_name;
                manual_model_name = target.manual_model_name;
                return activate_manual_mode();
            }
            case ModelSelectionMode::Router: {
                if (!target.router_policy.empty()
                    && !router_engine->has_policy(target.router_policy)) {
                    return std::format(
                        "Previous router policy '{}' is no longer available.",
                        target.router_policy);
                }
                active_router_policy = target.router_policy;
                return activate_router_mode();
            }
            case ModelSelectionMode::Auto: {
                if (!target.router_policy.empty()
                    && !router_engine->has_policy(target.router_policy)) {
                    return std::format(
                        "Previous router policy '{}' is no longer available.",
                        target.router_policy);
                }
                active_router_policy = target.router_policy;
                return activate_auto_mode();
            }
        }
        return "Previous model selection could not be restored.";
    };

    auto switch_to_previous_model_selection = [&]() -> std::string {
        if (recent_model_selections.empty()) {
            return "No previous model selection to restore.";
        }

        const ModelSelectionSnapshot before = current_model_selection_snapshot();
        const ModelSelectionSnapshot target = recent_model_selections.front();
        std::string message = restore_model_selection(target);
        if (core::commands::is_model_switch_success(message)) {
            record_model_selection_change(before);
        }
        return with_persisted_model_preferences(std::move(message));
    };

    auto models_equivalent = [&](std::string_view lhs, std::string_view rhs) {
        if (lhs == rhs) {
            return true;
        }
        const auto& registry = core::llm::ModelRegistry::instance();
        const auto lhs_info = registry.lookup(lhs);
        const auto rhs_info = registry.lookup(rhs);
        return lhs_info && rhs_info
            && lhs_info->canonical_id == rhs_info->canonical_id;
    };

    auto compact_model_description = [](const core::llm::ModelInfo& info) {
        std::string description = info.display_name.empty()
            ? info.canonical_id
            : info.display_name;
        if (info.context_window > 0) {
            description += std::format(" · {}k context", info.context_window / 1000);
        }
        if (!info.aliases.empty()) {
            description += " · aliases: ";
            const std::size_t limit = std::min<std::size_t>(info.aliases.size(), 4);
            for (std::size_t i = 0; i < limit; ++i) {
                if (i > 0) description += ", ";
                description += info.aliases[i];
            }
            if (info.aliases.size() > limit) {
                description += std::format(", +{}", info.aliases.size() - limit);
            }
        }
        return description;
    };

    // A vendor group can contain multiple endpoint sources. Model selection
    // does not select an endpoint, so both picker levels resolve the effective
    // source from saved/active configuration before building rows.
    const std::string auth_default_provider =
        config_manager.get_auth_default_provider();
    // A model or thread switch can replace the strings these views point to.
    const auto preferred_sources = [&] {
        return std::array<std::string_view, 3>{
            auth_default_provider, manual_provider_name, config.default_provider};
    };

    // Never waits for the network: a catalog not fetched yet leaves the
    // registry's rows and its id in `loading_catalogs`, so the page opens at
    // once and is rebuilt when the fetch lands. `catalog_status` reports what
    // the snapshots say about the list's freshness, for the page's chip.
    auto provider_model_rows = [&](std::string_view provider_name,
                                   std::span<const std::string_view> preferences,
                                   std::vector<std::string>& loading_catalogs,
                                   tui::ModelCatalogStatus& catalog_status) {
        std::vector<tui::ModelPickerRow> rows;
        std::unordered_set<std::string> seen_selections;
        std::unordered_set<std::string> seen_services;
        std::vector<core::llm::ProviderModelCatalogSnapshot> catalog_snapshots;
        bool default_unlisted = false;
        bool live_list_empty = false;

        auto catalog_group = core::llm::provider_catalog_group_for(
            provider_name, sorted_provider_names, preferences);
        core::llm::retain_preferred_provider_catalog_source(catalog_group, preferences);

        if (catalog_group.sources.empty()) {
            return rows;
        }

        auto add_row = [&](std::string_view service_id,
                           std::string id,
                           std::string selector,
                           std::string source_provider,
                           std::string description,
                           bool provider_default,
                           std::string_view category_label,
                           bool credentials_missing) {
            if (id.empty()) {
                id = "<provider default>";
            }
            const std::string selection_key =
                core::llm::provider_catalog_selection_key(service_id, id);
            if (!seen_selections.insert(selection_key).second) {
                return;
            }
            if (!category_label.empty()) {
                if (!description.empty()) {
                    description += " ";
                }
                description += category_label;
            }
            if (provider_default && !description.empty()) {
                description += " Configured default.";
            } else if (provider_default) {
                description = "Configured default.";
            }
            rows.push_back(tui::ModelPickerRow{
                .id = std::move(id),
                .selector = std::move(selector),
                .source_provider = std::move(source_provider),
                .description = std::move(description),
                .provider_default = provider_default,
                .credentials_missing = credentials_missing,
            });
        };

        // Resolve every source before fetching any catalog. Credential state is
        // a cheap local probe, and it decides both the order rows are emitted
        // in and which service wins when two of them offer the same model ID:
        // an endpoint we hold no key for must never shadow one we can use.
        struct ResolvedCatalogSource {
            const core::llm::ProviderCatalogSource* source = nullptr;
            std::string provider_name;
            const core::config::ProviderConfig* provider_config = nullptr;
            std::shared_ptr<core::llm::LLMProvider> llm_provider;
            core::llm::ProviderCredentialState credential_state =
                core::llm::ProviderCredentialState::Unknown;
        };

        std::vector<ResolvedCatalogSource> resolved_sources;
        resolved_sources.reserve(catalog_group.sources.size());
        for (const auto& source : catalog_group.sources) {
            const auto provider_it = config.providers.find(source.provider_name);
            if (provider_it == config.providers.end()) {
                continue;
            }
            std::shared_ptr<core::llm::LLMProvider> source_llm_provider;
            const core::llm::ProviderCatalogSource* effective_source = &source;
            try {
                source_llm_provider =
                    provider_manager.get_provider(source.provider_name);
                if (const auto metadata = source_llm_provider->metadata()) {
                    if (const auto* resolved =
                            catalog_group.find_source_by_service_id(
                                metadata->service_id)) {
                        effective_source = resolved;
                    }
                }
            } catch (const std::exception&) {
            }
            if (!seen_services.insert(effective_source->service_id).second) {
                continue;
            }
            resolved_sources.push_back(ResolvedCatalogSource{
                .source = effective_source,
                .provider_name = source.provider_name,
                .provider_config = &provider_it->second,
                .llm_provider = source_llm_provider,
                .credential_state =
                    core::llm::provider_credential_state(source_llm_provider),
            });
        }

        std::vector<core::llm::ProviderCredentialState> credential_states;
        credential_states.reserve(resolved_sources.size());
        for (const auto& resolved : resolved_sources) {
            credential_states.push_back(resolved.credential_state);
        }

        for (const std::size_t source_index :
             core::llm::order_by_credential_state(credential_states)) {
            const auto& resolved_source = resolved_sources[source_index];
            const auto& source_provider = resolved_source.provider_name;
            const auto& provider_cfg = *resolved_source.provider_config;
            const std::string configured_default = provider_cfg.model;
            const auto& source_llm_provider = resolved_source.llm_provider;
            const auto* effective_source = resolved_source.source;

            std::string category_text{effective_source->category_label};
            if (const std::string_view credential_note =
                    core::llm::credential_state_note(
                        resolved_source.credential_state);
                !credential_note.empty()) {
                if (!category_text.empty()) {
                    category_text += " ";
                }
                category_text += credential_note;
            }
            const std::string_view category_label = category_text;

            const std::string catalog_id = source_llm_provider
                ? source_llm_provider->metadata()
                      .transform([&](const auto& metadata) {
                          return metadata.service_id.empty()
                              ? source_provider
                              : metadata.service_id;
                      })
                      .value_or(source_provider)
                : source_provider;
            auto snapshot = core::llm::ModelCatalogAvailability::instance().snapshot(catalog_id);
            if (!core::llm::is_local_provider(
                    registered_providers, source_provider)) {
                try {
                    snapshot = core::llm::request_model_catalog_snapshot(
                        source_llm_provider
                            ? source_llm_provider
                            : provider_manager.get_provider(source_provider),
                        source_provider,
                        {.timeout_ms = 2500},
                        std::chrono::milliseconds::zero());
                } catch (const std::exception&) {
                }
                catalog_snapshots.push_back(snapshot);
                // Watch any in-flight refresh, not only the first catalog:
                // a stale list's refresh rebuilds the page when it lands too.
                if (snapshot.refresh_in_progress) {
                    loading_catalogs.push_back(catalog_id);
                }
            }

            const std::string registry_key =
                core::llm::model_registry_provider_key(
                    source_provider, provider_cfg.api_type);
            auto registry_models = effective_source->registry_models(registry_key);
            std::ranges::sort(
                registry_models, {}, &core::llm::ModelInfo::canonical_id);

            auto provider_models = snapshot.models;
            std::erase_if(provider_models, [&](const auto& model) {
                return !effective_source->includes_api_model(
                    model.canonical_id);
            });
            if (snapshot.state == core::llm::ModelCatalogDiscoveryState::Succeeded
                && snapshot.models.empty()) {
                live_list_empty = true;
            }
            const auto resolved = core::llm::resolve_model_catalog(
                provider_models, registry_models);
            if (!configured_default.empty()) {
                const auto default_metadata =
                    core::llm::resolve_model_metadata(
                        configured_default,
                        provider_models,
                        core::llm::ModelRegistry::instance().lookup(
                            configured_default));
                std::string default_description = default_metadata.model
                    ? compact_model_description(*default_metadata.model)
                    : std::string{};
                // The configured default is always offered so a user can get
                // back to it, but when the endpoint published a live catalogue
                // that omits it, say so instead of implying it will work.
                if (resolved.origin == core::llm::ModelMetadataOrigin::ProviderApi
                    && default_metadata.origin
                        != core::llm::ModelMetadataOrigin::ProviderApi) {
                    default_unlisted = true;
                    if (!default_description.empty()) {
                        default_description += " ";
                    }
                    default_description += "Not listed by this endpoint.";
                }
                add_row(
                    effective_source->service_id,
                    configured_default,
                    configured_default,
                    source_provider,
                    std::move(default_description),
                    true,
                    category_label,
                    core::llm::credentials_missing(
                        resolved_source.credential_state));
            }
            for (const auto& model : resolved.models) {
                // /models often supplies only IDs. Preserve API membership
                // while filling missing display metadata from known cards,
                // just as for the configured default above.
                const auto metadata = resolved.origin == core::llm::ModelMetadataOrigin::ProviderApi
                    ? core::llm::resolve_model_metadata(
                        model.canonical_id,
                        provider_models,
                        core::llm::ModelRegistry::instance().lookup(model.canonical_id))
                    : core::llm::ResolvedModelMetadata{};
                add_row(
                    effective_source->service_id,
                    model.canonical_id,
                    model.canonical_id,
                    source_provider,
                    compact_model_description(metadata.model ? *metadata.model : model),
                    models_equivalent(
                        configured_default, model.canonical_id),
                    category_label,
                    core::llm::credentials_missing(
                        resolved_source.credential_state));
            }
        }

        catalog_status = tui::summarize_model_catalogs(catalog_snapshots);
        if (!catalog_status.failed) {
            if (default_unlisted) {
                catalog_status.warning = true;
                catalog_status.note = "default not listed by endpoint";
            } else if (live_list_empty) {
                catalog_status.warning = true;
                catalog_status.note = "endpoint listed no models";
            }
        }

        if (rows.empty()) {
            const auto& source_provider = catalog_group.sources.front().provider_name;
            add_row(catalog_group.sources.front().service_id,
                    "<provider default>",
                    "",
                    source_provider,
                    "Use the provider default configured by the backend.",
                    true,
                    catalog_group.sources.front().category_label,
                    false);
        }

        return rows;
    };

    auto model_provider_rows = [&]() {
        std::vector<tui::ModelProviderPickerRow> rows;
        const auto catalog_groups = core::llm::provider_catalog_groups(
            sorted_provider_names, preferred_sources());
        rows.reserve(catalog_groups.size());
        for (const auto& catalog_group : catalog_groups) {
            if (catalog_group.sources.empty()) {
                continue;
            }

            std::vector<std::string> default_models;
            default_models.reserve(catalog_group.sources.size());
            std::unordered_set<std::string> known_model_ids;
            // A group is usable as soon as one of its endpoints can
            // authenticate, and only counts as unauthenticated when every
            // endpoint explicitly reports a missing credential.
            const auto preferences = preferred_sources();
            auto best = preferences.end();
            std::string endpoint;
            for (const auto& source : catalog_group.sources) {
                const auto& source_provider = source.provider_name;
                const auto provider_it = config.providers.find(source_provider);
                if (provider_it == config.providers.end()) {
                    continue;
                }
                if (const auto& model = provider_it->second.model;
                    !model.empty() && std::ranges::find(default_models, model) == default_models.end()) {
                    default_models.push_back(model);
                }

                std::string catalog_id = source_provider;
                try {
                    const auto provider = provider_manager.get_provider(source_provider);
                    if (!core::llm::credentials_missing(
                            core::llm::provider_credential_state(provider))) {
                        const auto rank = std::ranges::find(preferences, source_provider);
                        if (endpoint.empty() || rank < best) {
                            endpoint = source_provider;
                            best = rank;
                        }
                    }
                    if (const auto metadata = provider->metadata();
                        metadata && !metadata->service_id.empty()) {
                        catalog_id = metadata->service_id;
                    }
                } catch (const std::exception&) {
                    // An unconstructible provider tells us nothing about its
                    // credentials, so do not treat it as authenticated.
                }
                const auto snapshot =
                    core::llm::ModelCatalogAvailability::instance().snapshot(catalog_id);
                const std::string registry_key =
                    core::llm::model_registry_provider_key(
                        source_provider, provider_it->second.api_type);
                auto registry_models = source.registry_models(registry_key);
                auto provider_models = snapshot.models;
                std::erase_if(provider_models, [&](const auto& model) {
                    return !source.includes_api_model(model.canonical_id);
                });
                const auto resolved = core::llm::resolve_model_catalog(
                    provider_models, registry_models);
                for (const auto& model : resolved.models) {
                    known_model_ids.insert(model.canonical_id);
                }
            }

            std::string description;
            if (default_models.empty()) {
                description = "Default: <provider default>";
            } else if (default_models.size() == 1) {
                description = std::format("Default: {}", default_models.front());
            } else {
                description = "Defaults: ";
                for (std::size_t i = 0; i < default_models.size(); ++i) {
                    if (i > 0) {
                        description += ", ";
                    }
                    description += default_models[i];
                }
            }

            const std::size_t known_count = known_model_ids.size();
            if (known_count > 0) {
                description += std::format(" · {} known model{}", known_count, known_count == 1 ? "" : "s");
            }
            if (endpoint.empty()) {
                description += std::format(
                    " · {}",
                    core::llm::credential_state_note(
                        core::llm::ProviderCredentialState::Missing));
            }
            rows.push_back(tui::ModelProviderPickerRow{
                .name = catalog_group.provider_name,
                .description = std::move(description),
                .active = model_selection_mode == ModelSelectionMode::Manual
                    && catalog_group.contains_source_provider(manual_provider_name),
                .credentials_missing = endpoint.empty(),
                .endpoint = std::move(endpoint),
            });
        }

        // Rank providers we can actually talk to first. When nothing is
        // authenticated this is a no-op, so a fresh install still sees the
        // full catalogue in its original order.
        std::ranges::stable_partition(rows, [](const auto& row) {
            return !row.credentials_missing;
        });
        return rows;
    };

    // The provider and model the session currently runs. Every capability
    // the session shows is resolved against this pair.
    auto active_model_target = [&]() -> std::pair<std::string, std::string> {
        const bool manual_mode = model_selection_mode == ModelSelectionMode::Manual;
        const std::string model = manual_mode
            ? manual_model_name
            : (active_model_name.empty() ? manual_model_name : active_model_name);
        const std::string provider = manual_mode
            ? manual_provider_name
            : (active_provider_name.empty() ? manual_provider_name : active_provider_name);
        return {provider, model};
    };

    // The session's provider by name; null when the session has not opened it.
    auto session_provider = [&](std::string_view provider_name)
        -> std::shared_ptr<core::llm::LLMProvider> {
        try {
            return provider_manager.get_provider(std::string(provider_name));
        } catch (...) {
            return {};
        }
    };

    // What @p selection would run as on the session's current model: hosted by
    // the provider, hosted by Filo, or refused.
    auto advisor_plan_for = [&](std::string_view selection) -> core::llm::AdvisorPlan {
        const auto [provider_name, model] = active_model_target();
        const auto provider = session_provider(provider_name);
        if (!provider) {
            return {.refusal = std::format("Provider '{}' is not open.", provider_name)};
        }
        return core::llm::advisor::AdvisorHostChain::standard().resolve(
            {.provider = *provider, .provider_name = provider_name, .model = model}, selection);
    };

    auto describe_advisor_host = [](const core::llm::AdvisorBinding& binding) -> std::string {
        if (binding.host == core::llm::AdvisorHost::Provider) {
            return std::format("{}, run by the provider inside the turn, on its own "
                               "credential and billing", binding.label());
        }
        return std::format("{}, run by Filo: the model consults it as a tool, and its "
                           "advice is readable", binding.label());
    };

    auto active_effort_target = [&]() {
        const auto [provider, model] = active_model_target();
        return effort_target_for(provider, model);
    };

    auto effort_badge = [&]() -> const std::string& {
        const auto [provider, model] = active_model_target();
        std::string key = std::format("{}\x1f{}\x1f{}", provider, model, session_effort_value);
        const auto now = std::chrono::steady_clock::now();
        if (effort_badge_cache.key != key
            || now - effort_badge_cache.computed_at > std::chrono::seconds(1)) {
            effort_badge_cache.label = effort_label_for(effort_target_for(provider, model));
            effort_badge_cache.key = std::move(key);
            effort_badge_cache.computed_at = now;
        }
        return effort_badge_cache.label;
    };

    auto describe_effort = [&]() -> std::string {
        // The file a setting in effect was written in: the workspace's wins
        // over the user's, and config.json or a profile is what remains.
        const auto written_in = [&](const auto& set_in) -> std::string {
            if (set_in(config_manager.get_settings_overlay(
                    core::config::SettingsScope::Workspace))) {
                return "workspace settings";
            }
            if (set_in(config_manager.get_settings_overlay(core::config::SettingsScope::User))) {
                return "user settings";
            }
            return "config";
        };

        EffortStatus status;
        status.session_effort = session_effort_value;
        status.target = active_effort_target();
        status.routed = model_selection_mode != ModelSelectionMode::Manual;
        if (status.target.configured_origin == core::config::EffortOrigin::Provider) {
            status.provider_setting_source =
                written_in([&](const core::config::ManagedSettings& settings) {
                    return settings.provider_efforts.contains(status.target.provider);
                });
        }
        status.shared_level = core::llm::parse_effort_selection(
            config_manager.get_config().reasoning_effort).value_or(std::string{});
        if (!status.shared_level.empty()) {
            status.shared_setting_source =
                written_in([](const core::config::ManagedSettings& settings) {
                    return settings.reasoning_effort.has_value();
                });
        }
        return describe_effort_status(status);
    };

    auto select_effort = [&](std::string_view requested) -> std::string {
        auto trim_ascii = [](std::string_view s) -> std::string_view {
            const auto start = s.find_first_not_of(" \t\r\n");
            if (start == std::string_view::npos) return {};
            const auto end = s.find_last_not_of(" \t\r\n");
            return s.substr(start, end - start + 1);
        };

        const std::string_view trimmed = trim_ascii(requested);
        if (trimmed.empty()) {
            return "Usage: /effort auto|off|low|medium|high|xhigh|max|ultra|persistent";
        }

        const auto parsed = core::llm::parse_effort_selection(trimmed);
        if (!parsed) {
            return std::format("Unknown effort level. Use one of: {}.",
                               core::llm::selectable_effort_levels());
        }
        const std::string& normalized = *parsed;

        if (normalized.empty()) {
            session_effort_value.clear();
            agent->set_effort_level(session_effort_value);
            if (model_selection_mode != ModelSelectionMode::Manual) {
                return "Set effort to auto: each routed provider applies its own default.";
            }
            return std::format("Set effort to auto: {}.",
                               describe_effort_default(active_effort_target()));
        }

        if (normalized == "none") {
            session_effort_value = "none";
            agent->set_effort_level(session_effort_value);
            return "Set effort to off where supported; models with forced reasoning "
                   "use their minimum available effort.";
        }

        session_effort_value = normalized;
        agent->set_effort_level(session_effort_value);

        if (normalized == "max") {
            return "Set effort to max. Models without max support will automatically use high.";
        }
        if (normalized == "xhigh") {
            return "Set effort to xhigh. Unsupported models will automatically use high.";
        }
        if (normalized == "ultra") {
            return "Set effort to ultra. Unsupported models will use max or high.";
        }
        if (normalized == core::llm::kPersistentEffort) {
            return "Set effort to persistent. The model keeps working against a time budget; "
                   "models without persistent mode use their default.";
        }
        return std::format("Set effort to {}.", normalized);
    };

    auto switch_effort = [&](std::string_view requested) -> std::string {
        const auto running_effort = [&] {
            return resolve_effective_effort(session_effort_value, active_effort_target()).runs_as;
        };
        const auto before = running_effort();
        std::string reply = select_effort(requested);
        if (running_effort() != before) {
            reply += prompt_cache::effort_switch_note(core::agent::PromptCacheGuard::assess(
                agent->prompt_cache_state(), std::chrono::system_clock::now()));
        }
        return reply;
    };

    // Whether the active model can run fast where it is served now.
    auto active_fast_mode_support = [&]() -> core::llm::FastModeSupport {
        const auto [provider, model] = active_model_target();
        const auto instance = session_provider(provider);
        if (!instance) return core::llm::FastModeSupport::no("no provider is active");
        try {
            return instance->fast_mode_support(model);
        } catch (const std::exception& error) {
            return core::llm::FastModeSupport::no(error.what());
        }
    };

    // The footer pill asks the provider whether the model can run fast only
    // until a response says what ran; the answer is kept per model.
    struct FastBadgeCache {
        std::string key;
        bool can_run_fast = false;
    } fast_badge_cache;
    auto fast_badge = [&]() -> FastModeBadge {
        if (!agent) return FastModeBadge::Hidden;
        const auto status = agent->speed_status();
        if (status.requested == core::llm::Speed::Fast && !status.last) {
            const auto [provider, model] = active_model_target();
            std::string key = std::format("{}\n{}", provider, model);
            if (key != fast_badge_cache.key) {
                fast_badge_cache = {.key = std::move(key),
                                    .can_run_fast = active_fast_mode_support().available};
            }
        }
        return fast_mode_badge(status.requested, status.last, fast_badge_cache.can_run_fast);
    };

    auto describe_fast_mode = [&]() -> std::string {
        const auto [provider, model] = active_model_target();
        const auto support = active_fast_mode_support();
        const auto status = agent ? agent->speed_status() : core::agent::Agent::SpeedStatus{};
        std::string last = "none yet";
        if (status.last) {
            last = status.last->served == core::llm::Speed::Fast ? "fast" : "standard";
            if (!status.last->note.empty()) last += " (" + status.last->note + ")";
        }
        return std::format(
            "Fast mode: {}\n"
            "        Active provider: {}\n"
            "        Active model: {}\n"
            "        This model: {}\n"
            "        Last response ran at: {}\n"
            "        Fast mode serves the same model faster at about twice the price. "
            "/fast toggles it; /fast on|off sets it.",
            !status.requested ? "provider default"
                : *status.requested == core::llm::Speed::Fast ? "on" : "off",
            provider,
            model.empty() ? "<provider default>" : model,
            support.available ? "can run fast" : "standard speed only — " + support.reason,
            last);
    };

    auto switch_fast_mode = [&](std::string_view requested) -> core::commands::CommandOperationResult {
        const std::string_view trimmed = trim_ascii(requested);
        std::optional<core::llm::Speed> speed;
        if (trimmed.empty()) {
            const auto current = agent ? agent->speed() : session_speed;
            speed = current == core::llm::Speed::Fast ? core::llm::Speed::Standard
                                                      : core::llm::Speed::Fast;
        } else if (!(speed = core::llm::parse_speed(trimmed))) {
            return {.ok = false, .message = "Usage: /fast [on|off|status]"};
        }
        session_speed = speed;
        // Asking again is how a refused fast mode is tried again.
        if (speed == core::llm::Speed::Fast) core::llm::FastModeGate::instance().reopen();
        fast_badge_cache.key.clear();
        if (agent) agent->set_speed(speed);

        std::string message;
        if (speed == core::llm::Speed::Fast) {
            const auto support = active_fast_mode_support();
            const auto [provider, model] = active_model_target();
            message = support.available
                ? std::format("Fast mode on: {} runs faster at about twice the price. Changing "
                              "speed starts a new prompt cache.",
                              model.empty() ? provider : model)
                : std::format("Fast mode on. {} runs at standard speed here ({}); models "
                              "that have fast mode will use it.",
                              model.empty() ? provider : model, support.reason);
        } else {
            message = "Fast mode off: standard speed and price.";
        }
        std::string error;
        if (!config_manager.persist_managed_setting(
                core::config::SettingsScope::User,
                core::config::ManagedSettingKey::FastMode,
                std::string(core::llm::speed_setting_value(*speed)),
                std::nullopt,
                &error)) {
            message += std::format(" Could not save it: {}", error);
        }
        return {.ok = true, .message = std::move(message)};
    };

    // The advisor the session asks for, the one this conversation declares,
    // and who runs it on the model the session runs on.
    auto describe_advisor = [&]() -> std::string {
        const auto [provider, model] = active_model_target();
        std::string running = "none";
        if (agent) {
            if (const auto in_use = agent->advisor_in_use()) running = describe_advisor_host(*in_use);
        }
        std::string native = "none";
        if (const auto instance = session_provider(provider)) {
            if (const auto support = instance->advisor_support()) {
                std::string accepted;
                for (const auto& choice : support->advisor_choices(model)) {
                    core::utils::str::append_separated(accepted, choice, ", ");
                }
                if (!accepted.empty()) native = std::move(accepted);
            }
        }
        std::string next = "none";
        if (!session_advisor_value.empty()) {
            const auto plan = advisor_plan_for(session_advisor_value);
            next = plan.binding ? describe_advisor_host(*plan.binding) : plan.refusal;
        }
        return std::format(
            "Advisor: {}\n"
            "        Next turn: {}\n"
            "        Running in this conversation: {}\n"
            "        Active provider: {}\n"
            "        Active model: {}\n"
            "        Advisors the provider runs itself: {}\n"
            "        Any other model can advise too, run by Filo: "
            "/advisor <model> or /advisor <provider>/<model>.",
            session_advisor_value.empty() ? "none" : session_advisor_value,
            next,
            running,
            provider,
            model.empty() ? "<provider default>" : model,
            native);
    };

    auto switch_advisor = [&](std::string_view requested) -> std::string {
        const auto selection = core::llm::parse_advisor_selection(requested);
        if (trim_ascii(requested).empty()) {
            return "Usage: /advisor <model>|<provider>/<model>|off";
        }
        if (!selection) {
            session_advisor_value.clear();
            std::string error;
            if (!config_manager.persist_managed_setting(
                    core::config::SettingsScope::User,
                    core::config::ManagedSettingKey::AdvisorModel,
                    std::nullopt,
                    std::nullopt,
                    &error)) {
                return std::format("Advisor cleared for this session. "
                                   "Could not save it: {}", error);
            }
            return "Advisor cleared.";
        }

        // The advisor is saved whatever the current model can do with it: it
        // starts as soon as a model that can consult it runs, the way Claude
        // Code's saved advisor does.
        session_advisor_value = *selection;
        std::string error;
        if (!config_manager.persist_managed_setting(
                core::config::SettingsScope::User,
                core::config::ManagedSettingKey::AdvisorModel,
                *selection,
                std::nullopt,
                &error)) {
            return std::format("Advisor set to {} for this session. "
                               "Could not save it: {}", *selection, error);
        }

        const auto [provider, model] = active_model_target();
        const auto plan = advisor_plan_for(*selection);
        if (!plan.binding) {
            return std::format(
                "Advisor set to {}. It does not run on {} yet: {}",
                *selection,
                model.empty() ? std::string("the current model") : model,
                plan.refusal.empty() ? std::string("no host can run it.") : plan.refusal);
        }
        return std::format("Advisor set to {}: {}.", *selection, describe_advisor_host(*plan.binding));
    };

    auto apply_model_selector = [&](std::string_view requested,
                                    bool persist_selection) -> std::string {
        auto trim_ascii = [](std::string_view s) -> std::string_view {
            const auto start = s.find_first_not_of(" \t\r\n");
            if (start == std::string_view::npos) return {};
            const auto end = s.find_last_not_of(" \t\r\n");
            return s.substr(start, end - start + 1);
        };
        const std::string_view trimmed = trim_ascii(requested);
        if (trimmed.empty()) {
            return describe_models();
        }
        if (trimmed == "-") {
            return switch_to_previous_model_selection();
        }

        std::string normalized;
        normalized.reserve(trimmed.size());
        for (const char c : trimmed) {
            if (c == '-' || c == '_' || std::isspace(static_cast<unsigned char>(c))) continue;
            normalized.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
        }

        auto finalize = [&](const ModelSelectionSnapshot& before,
                            std::string message) {
            if (persist_selection) {
                return finalize_model_switch(before, std::move(message));
            }
            if (core::commands::is_model_switch_success(message)) {
                record_model_selection_change(before);
            }
            return message;
        };

        if (normalized == "manual") {
            const ModelSelectionSnapshot before = current_model_selection_snapshot();
            return finalize(before, activate_manual_mode());
        }
        if (normalized == "router") {
            const ModelSelectionSnapshot before = current_model_selection_snapshot();
            return finalize(before, activate_router_mode());
        }
        if (normalized == "auto") {
            const ModelSelectionSnapshot before = current_model_selection_snapshot();
            return finalize(before, activate_auto_mode());
        }

        std::string policy_name(trimmed);
        if (policy_name.starts_with("policy/")) {
            policy_name = policy_name.substr(7);
        }
        if (router_engine->has_policy(policy_name)) {
            if (!router_available) {
                return "Router policy exists but router mode is disabled in configuration.";
            }
            const ModelSelectionSnapshot before = current_model_selection_snapshot();
            active_router_policy = policy_name;
            return finalize(before, activate_router_mode());
        }

        // Allow explicit provider + model overrides in a single command:
        //   /model claude sonnet
        //   /model claude opus
        //   /model claude claude-opus-5
        if (const auto split = trimmed.find_first_of(" \t");
            split != std::string_view::npos) {
            const std::string_view provider_name = trim_ascii(trimmed.substr(0, split));
            const std::string_view model_name = trim_ascii(trimmed.substr(split + 1));
            if (!provider_name.empty() && !model_name.empty()) {
                const auto provider_it = config.providers.find(std::string(provider_name));
                if (provider_it != config.providers.end()) {
                    const ModelSelectionSnapshot before = current_model_selection_snapshot();
                    manual_provider_name = provider_it->first;
                    manual_model_name = std::string(model_name);
                    return finalize(before, activate_manual_mode());
                }
            }
        }

        const auto it = config.providers.find(std::string(trimmed));
        if (it == config.providers.end()) {
            return std::format("Unknown model selector '{}'.\n        {}",
                               trimmed, describe_models());
        }

        const ModelSelectionSnapshot before = current_model_selection_snapshot();
        manual_provider_name = it->first;
        manual_model_name = it->second.model;
        return finalize(before, activate_manual_mode());
    };

    auto switch_provider = [&](std::string_view requested) -> std::string {
        return apply_model_selector(requested, true);
    };

    auto profile_status = [&]() -> std::string {
        const auto& profiles = config_manager.get_profiles();
        const std::string active = config_manager.get_active_profile().empty()
            ? std::string("<none>")
            : config_manager.get_active_profile();

        if (profiles.empty()) {
            return std::format(
                "Active profile: {}\n"
                "        Available profiles: <none>\n"
                "        Define named profiles under `profiles` in your config.json.",
                active);
        }

        std::vector<std::string> names;
        names.reserve(profiles.size());
        for (const auto& [name, profile] : profiles) {
            (void)profile;
            names.push_back(name);
        }
        std::ranges::sort(names);

        auto join_values = [](const std::vector<std::string>& values) {
            std::string out;
            for (std::size_t i = 0; i < values.size(); ++i) {
                if (i > 0) out += ", ";
                out += values[i];
            }
            return out;
        };

        std::string body = std::format("Active profile: {}", active);
        body += "\n        Available profiles:";
        for (const auto& name : names) {
            const auto it = profiles.find(name);
            if (it == profiles.end()) {
                continue;
            }
            std::string line = name;
            if (!it->second.description.empty()) {
                line += " - " + it->second.description;
            }
            if (!it->second.extends_from.empty()) {
                line += " (extends: " + join_values(it->second.extends_from) + ")";
            }
            body += "\n        - " + line;
        }
        body += "\n        Use `/profile <name>` to switch and apply profile immediately.";
        return body;
    };

    auto switch_profile = [&](std::string_view requested) -> std::string {
        auto trim_ascii = [](std::string_view s) -> std::string_view {
            const auto start = s.find_first_not_of(" \t\r\n");
            if (start == std::string_view::npos) return {};
            const auto end = s.find_last_not_of(" \t\r\n");
            return s.substr(start, end - start + 1);
        };

        const std::string_view trimmed = trim_ascii(requested);
        if (trimmed.empty()) {
            return "Usage: /profile <name>|list|status|clear";
        }

        const std::string lowered = core::utils::str::to_lower_ascii_copy(trimmed);
        if (lowered == "list" || lowered == "status" || lowered == "ls") {
            return profile_status();
        }

        std::optional<std::string> next_profile;
        if (lowered == "clear"
            || lowered == "none"
            || lowered == "unset"
            || lowered == "off") {
            next_profile = std::nullopt;
        } else {
            next_profile = std::string(trimmed);
        }

        std::string error;
        if (!config_manager.persist_active_profile(next_profile, agent->workspace_snapshot().primary(), &error)) {
            return std::format("Could not switch profile: {}", error);
        }

        const std::string live_result = apply_active_profile_live
            ? apply_active_profile_live()
            : "live profile application is unavailable in this session.";

        if (!next_profile.has_value()) {
            if (!config_manager.get_active_profile().empty()) {
                if (live_result.starts_with("Applied")) {
                    return std::format(
                        "Could not clear active profile because '{}' is still enforced (via FILO_PROFILE or config active_profile).",
                        config_manager.get_active_profile());
                }
                return std::format(
                    "Could not clear active profile because '{}' is still enforced (via FILO_PROFILE or config active_profile), and {} Restart Filo to fully apply.",
                    config_manager.get_active_profile(),
                    live_result);
            }
            if (live_result.starts_with("Applied")) {
                return "Cleared active profile and applied base configuration live.";
            }
            return std::format(
                "Cleared active profile, but {} Restart Filo to fully apply.",
                live_result);
        }

        if (live_result.starts_with("Applied")) {
            return std::format(
                "Switched active profile to '{}' and applied it live.",
                config_manager.get_active_profile());
        }
        return std::format(
            "Switched active profile to '{}', but {} Restart Filo to fully apply.",
            config_manager.get_active_profile(),
            live_result);
    };

    // The provider list, with `focus_provider`'s row selected, else the
    // provider of the active model.
    auto open_model_provider_list = [&](std::string_view focus_provider) -> bool {
        auto providers = model_provider_rows();
        if (providers.empty()) {
            return false;
        }
        const bool previous_model_available = !model_picker_target()
            && older_model_choice(recent_model_selections, std::nullopt).has_value();
        {
            std::lock_guard lock(ui_mutex);
            model_provider_picker_state.providers = std::move(providers);
            model_provider_picker_state.active = true;
            model_provider_picker_state.previous_model_available = previous_model_available;
            const auto& rows = model_provider_picker_state.providers;
            auto focused = std::ranges::find_if(rows, [&](const auto& row) {
                return !focus_provider.empty() && row.name == focus_provider;
            });
            if (focused == rows.end()) {
                focused = std::ranges::find_if(rows, &tui::ModelProviderPickerRow::active);
            }
            model_provider_picker_state.selected = focused == rows.end()
                ? 0
                : static_cast<int>(std::distance(rows.begin(), focused));
            provider_model_picker_state.active = false;
            model_picker_state.active = false;
        }
        wake_ui();
        return true;
    };

    // Rebuilds a model page once the catalogs it opened without arrive.
    std::function<void(const std::string&)> reload_provider_model_page;
    std::function<void()> reload_quick_models;
    tui::ModelCatalogWatch model_catalog_watch;

    // Beside each model row: what the switch does to the prompt cache, priced
    // for the endpoint that serves it. Returns whether some switch rewrites
    // the cache (Ctrl+P offers compact-then-switch for those). Shared by the
    // Ctrl+P model page and the status badge's quick-pick so both agree.
    auto decorate_model_switch_hints = [&](std::vector<tui::ModelPickerRow>& rows,
                                           std::string_view provider_name) -> bool {
        if (!agent) return false;
        // Plan credits per provider: only a ChatGPT Codex endpoint has them.
        const auto credits_for = [&](const std::shared_ptr<core::llm::LLMProvider>& llm,
                                     std::string_view provider, std::string_view model)
            -> std::optional<core::llm::PlanCreditRates> {
            const auto endpoint = llm ? llm->metadata() : std::nullopt;
            if (!endpoint) return std::nullopt;
            const auto configured = config.providers.find(std::string(provider));
            return core::llm::plan_credit_rates(
                *endpoint,
                configured == config.providers.end() ? std::string_view{}
                                                     : configured->second.service_tier,
                model);
        };
        const auto current_credits = credits_for(
            agent->get_provider(), agent->get_active_provider_name(),
            agent->get_active_model_name());
        bool some_switch_rewrites = false;
        for (auto& row : rows) {
            if (row.active || row.id.empty() || row.id.front() == '<') continue;
            const std::string source = row.source_provider.empty()
                ? std::string(provider_name) : row.source_provider;
            const auto estimate = agent->switch_cache_estimate(source, row.id);
            tui::prompt_cache::SwitchPrice price;
            try {
                if (const auto llm = provider_manager.get_provider(source)) {
                    price.plan_quota = !llm->should_estimate_cost();
                    price.target_credits = credits_for(llm, source, row.id);
                    price.current_credits = current_credits;
                }
            } catch (const std::exception&) {
                // Unpriced: the hint names the tokens only.
            }
            if (const auto info = core::llm::ModelRegistry::instance().lookup(row.id);
                info && info->pricing.input_per_mtok > 0) {
                price.usd_per_million = info->pricing.has_prompt_caching()
                    ? info->pricing.prompt_caching_write_per_mtok
                    : info->pricing.input_per_mtok;
            }
            row.cache_hint = tui::prompt_cache::switch_hint(estimate, price);
            some_switch_rewrites = some_switch_rewrites
                || estimate.cost == core::agent::SwitchCacheCost::Rewrite;
        }
        return some_switch_rewrites;
    };

    // One provider's models with the row that switches to `focus` selected.
    // Without a focus it is the active model when that belongs to this
    // provider, else the first row. `history_position` is the
    // recent_model_selections entry `focus` came from, if any. Rows are
    // marked (active/previous) only here, so every page agrees.
    auto open_provider_model_page = [&](std::string provider_name,
                                        std::optional<ModelSelectionSnapshot> focus,
                                        bool opened_from_providers,
                                        std::optional<std::size_t> history_position) -> bool {
        std::vector<std::string> loading_catalogs;
        tui::ModelCatalogStatus catalog_status;
        auto rows = provider_model_rows(
            provider_name, preferred_sources(), loading_catalogs, catalog_status);
        if (rows.empty()) {
            return false;
        }
        // A sink's target has its own current model and no history.
        const auto target = model_picker_target();
        const ModelSelectionSnapshot current = target ? *target : current_model_selection_snapshot();
        const std::span<const ModelSelectionSnapshot> recent = target
            ? std::span<const ModelSelectionSnapshot>{}
            : std::span<const ModelSelectionSnapshot>(recent_model_selections);
        if (!focus && is_model_selection(current)
            && core::llm::provider_catalog_group_name(current.manual_provider_name)
                == provider_name) {
            focus = current;
        }
        const std::size_t focus_row =
            focus ? focus_model_row(rows, *focus, models_equivalent) : 0;
        mark_model_rows(rows, current, recent, models_equivalent);
        // Beside each other model: what the switch does to the prompt cache.
        // A sink chooses for another target, whose cache this is not.
        const bool some_switch_rewrites =
            !target && decorate_model_switch_hints(rows, provider_name);
        const tui::ProviderModelPickerKeys keys{
            .escape_returns_to_providers = opened_from_providers,
            .older_model =
                older_model_choice(recent, history_position).has_value(),
            .newer_model = history_position.has_value(),
            .compact_then_switch = some_switch_rewrites,
        };
        {
            std::lock_guard lock(ui_mutex);
            provider_model_picker_state.active = true;
            provider_model_picker_state.provider_name = provider_name;
            provider_model_picker_state.models = std::move(rows);
            provider_model_picker_state.selected = static_cast<int>(focus_row);
            provider_model_picker_state.history_position = history_position;
            provider_model_picker_state.keys = keys;
            provider_model_picker_state.catalog_status = std::move(catalog_status);
            model_provider_picker_state.active = false;
            model_picker_state.active = false;
        }
        model_catalog_watch.watch(std::move(loading_catalogs), [&, provider = provider_name] {
            post_ui_task([&, provider] { reload_provider_model_page(provider); });
        });
        wake_ui();
        return true;
    };

    // Rebuilds `provider_name`'s page in place, keeping the selected model.
    reload_provider_model_page = [&](const std::string& provider_name) {
        std::optional<ModelSelectionSnapshot> focus;
        bool opened_from_providers = false;
        std::optional<std::size_t> history_position;
        {
            std::lock_guard lock(ui_mutex);
            const auto& page = provider_model_picker_state;
            if (!page.active || page.provider_name != provider_name) {
                return;
            }
            const auto selected = static_cast<std::size_t>(page.selected);
            // A placeholder row (empty selector) is not a model to keep.
            if (selected < page.models.size() && !page.models[selected].selector.empty()) {
                const auto& row = page.models[selected];
                focus = ModelSelectionSnapshot{
                    .mode = ModelSelectionMode::Manual,
                    .manual_provider_name = row.source_provider,
                    .manual_model_name = row.selector,
                };
            }
            opened_from_providers = page.keys.escape_returns_to_providers;
            history_position = page.history_position;
        }
        open_provider_model_page(provider_name, focus, opened_from_providers, history_position);
    };

    // One builder per status quick-pick. Provider and model rows come from the
    // same builders as the picker pages, so both lists agree; the effort
    // ladder is its own, read through the shared effort resolution.
    auto fill_quick_pick_modes = [&](tui::StatusQuickPickState& next) {
        next.title = "Agent mode";
        for (std::size_t i = 0; i < core::agent::kAgentModes.size(); ++i) {
            const auto& descriptor = core::agent::kAgentModes[i];
            next.rows.push_back(tui::StatusQuickPickRow{
                .label = std::string(descriptor.name),
                .hint = std::string(descriptor.description),
                .value = std::string(descriptor.name),
                .active = static_cast<int>(i) == current_mode_idx,
            });
        }
    };
    auto fill_quick_pick_providers = [&](tui::StatusQuickPickState& next) {
        next.title = "Switch provider";
        for (const auto& row : model_provider_rows()) {
            next.rows.push_back(tui::StatusQuickPickRow{
                .label = std::string(core::llm::provider_display_name(row.name)),
                .hint = row.description,
                .value = row.endpoint,
                .active = row.active,
                .disabled = row.credentials_missing,
            });
        }
    };
    auto fill_quick_pick_models = [&](tui::StatusQuickPickState& next) {
        // Router and Auto have no catalog of their own. Offer the thread's
        // manual provider, as choosing a specific model returns to manual.
        const auto current = current_model_selection_snapshot();
        const auto group = core::llm::provider_catalog_group_name(current.manual_provider_name);
        next.title = std::string(core::llm::provider_display_name(group));
        std::vector<std::string> loading_catalogs;
        // Stay on the endpoint the badge names, even when the saved login
        // default is another service in the same provider group.
        const std::array<std::string_view, 1> endpoint{current.manual_provider_name};
        auto rows = provider_model_rows(group, endpoint, loading_catalogs, next.catalog_status);
        if (is_model_selection(current)) {
            (void)focus_model_row(rows, current, models_equivalent);
            mark_model_rows(rows, current, {}, models_equivalent);
        }
        decorate_model_switch_hints(rows, group);
        model_catalog_watch.watch(std::move(loading_catalogs), [&] {
            post_ui_task(reload_quick_models);
        });
        for (const auto& row : rows) {
            next.rows.push_back(tui::StatusQuickPickRow{
                .label = row.id,
                .hint = row.cache_hint.empty() ? row.description : row.cache_hint,
                .value = model_row_selector(row, group),
                .active = row.active,
                .disabled = row.credentials_missing,
            });
        }
    };
    auto fill_quick_pick_efforts = [&](tui::StatusQuickPickState& next) {
        next.title = "Reasoning effort";
        const auto target = active_effort_target();
        const auto add = [&](std::string label, std::string value, std::string note, bool active) {
            bool disabled = false;
            // What the model would actually run: a level it cannot honour is
            // dimmed out, a mapped one says what it becomes.
            if (value != "auto") {
                const auto effort = resolve_effective_effort(value, target);
                using Kind = core::llm::ReasoningEffortResolutionKind;
                switch (effort.resolution) {
                    case Kind::UnsupportedFallback:
                        disabled = true;
                        note = "not supported · runs as " + effort.runs_as;
                        break;
                    case Kind::UnsupportedProviderDefault:
                        disabled = true;
                        note = "not supported here";
                        break;
                    case Kind::Mapped:
                    case Kind::RequiredMinimum:
                        note = "runs as " + effort.runs_as;
                        break;
                    case Kind::ProviderDefault:
                    case Kind::Exact:
                        break;
                }
            }
            next.rows.push_back(tui::StatusQuickPickRow{
                .label = std::move(label),
                .hint = std::move(note),
                .value = std::move(value),
                .active = active,
                .disabled = disabled,
            });
        };
        add("Auto", "auto", describe_effort_default(target), session_effort_value.empty());
        add("Off", "off", "", session_effort_value == "none");
        for (const auto level : core::llm::kEffortLevels) {
            add(std::string(tui::effort_level_label(level)), std::string(level),
                "", session_effort_value == level);
        }
        add("Persistent", std::string(core::llm::kPersistentEffort),
            "one request, until its time budget runs out",
            session_effort_value == core::llm::kPersistentEffort);
    };

    auto fill_quick_pick_context = [&](tui::StatusQuickPickState& next) {
        next.title = agent->get_active_model_name();
        next.rows.push_back(tui::StatusQuickPickRow{
            .label = "Compact now",
            .hint = "summarize older turns to free space",
            .value = "compact",
        });
    };

    // The status badge's quick-pick: a lightweight sibling of Ctrl+P that
    // applies on Enter or a row click; the deep picker keeps the history walk
    // and compact-then-switch. Opens over the transcript, rising from the
    // clicked segment, and closes every sibling popover.
    auto open_status_quick_pick = [&](tui::StatusPopoverKind kind, std::string_view focus = {}) {
        tui::StatusQuickPickState next{.active = true, .kind = kind};
        switch (kind) {
            case tui::StatusPopoverKind::Mode: fill_quick_pick_modes(next); break;
            case tui::StatusPopoverKind::Provider: fill_quick_pick_providers(next); break;
            case tui::StatusPopoverKind::Model: fill_quick_pick_models(next); break;
            case tui::StatusPopoverKind::Effort: fill_quick_pick_efforts(next); break;
            case tui::StatusPopoverKind::Context: fill_quick_pick_context(next); break;
        }
        next.focus(focus);
        bool close_usage = false;
        {
            std::lock_guard lock(ui_mutex);
            status_quick_pick_state = std::move(next);
            status_quick_pick_row_boxes.clear();
            close_usage = usage_details_panel_active;
            mcp_servers_panel_state.active = false;
            agents_visualizer_panel_state.active = false;
            workspace_details_panel_state.active = false;
            usage_details_panel_active = false;
            review_details_panel_active = false;
            remote_activity_panel_state.active = false;
        }
        if (close_usage) usage_resets.close();
        wake_ui();
    };

    reload_quick_models = [&] {
        std::string focus;
        {
            std::lock_guard lock(ui_mutex);
            const auto& page = status_quick_pick_state;
            if (!page.active || page.kind != tui::StatusPopoverKind::Model) return;
            if (!page.rows.empty()) focus = page.rows[page.selected].value;
        }
        open_status_quick_pick(tui::StatusPopoverKind::Model, focus);
    };

    // The model page of `selection`'s provider, with its row selected.
    auto open_model_page_for = [&](const ModelSelectionSnapshot& selection,
                                   bool opened_from_providers,
                                   std::optional<std::size_t> history_position) -> bool {
        return open_provider_model_page(
            core::llm::provider_catalog_group_name(selection.manual_provider_name),
            selection,
            opened_from_providers,
            history_position);
    };

    // Ctrl+P / Ctrl+N inside the picker: move the selection to the model the
    // thread used before (older) or back towards the current one (newer). It
    // only moves the selection; Enter still makes the switch. Entries whose
    // provider can no longer list models are skipped. Past the oldest model
    // (or with no history at all) Ctrl+P goes up to the provider list.
    auto walk_model_history = [&](bool older) -> bool {
        if (model_picker_target()) {
            return false;
        }
        std::optional<std::size_t> position;
        bool opened_from_providers = true;
        std::optional<std::string> page_provider;
        {
            std::lock_guard lock(ui_mutex);
            if (provider_model_picker_state.active) {
                position = provider_model_picker_state.history_position;
                opened_from_providers =
                    provider_model_picker_state.keys.escape_returns_to_providers;
                page_provider = provider_model_picker_state.provider_name;
            }
        }
        const std::vector<ModelSelectionSnapshot> recent = recent_model_selections;
        const ModelSelectionSnapshot current = current_model_selection_snapshot();
        while (older || position) {
            const std::optional<std::size_t> target = older
                ? older_model_choice(recent, position)
                : newer_model_choice(recent, *position);
            if (older && !target) {
                return page_provider && open_model_provider_list(*page_provider);
            }
            if (!target) {
                // Back on the current selection. A router/auto selection
                // has no model row, so the walk ends on the provider list.
                return is_model_selection(current)
                    ? open_model_page_for(current, opened_from_providers, std::nullopt)
                    : open_model_provider_list({});
            }
            if (open_model_page_for(recent[*target], opened_from_providers, target)) {
                return true;
            }
            position = target;
        }
        return false;
    };

    // Ctrl+P and /model: open on the active model so the common moves (keep
    // it, pick a sibling, Ctrl+P to the previous one) need no navigation. A
    // router or auto selection has no model row, so it opens on providers.
    // With a sink the picker chooses for that target instead (see
    // ModelPickerSink); /model itself never carries one over.
    auto open_model_picker_with = [&](std::optional<tui::ModelPickerSink> sink) -> bool {
        {
            std::lock_guard lock(ui_mutex);
            model_picker_sink = std::move(sink);
        }
        const auto target = model_picker_target();
        const ModelSelectionSnapshot current = target ? *target : current_model_selection_snapshot();
        if (is_model_selection(current)
            && open_model_page_for(current, false, std::nullopt)) {
            return true;
        }
        return open_model_provider_list({});
    };
    auto open_model_picker = [&]() -> bool { return open_model_picker_with(std::nullopt); };

    // Build a sorted listing for the local model file browser.
    // Directories come first (sorted), then .gguf files (sorted).
    // ".." is prepended unless dir is a filesystem root.
    auto list_gguf_entries = [](const std::filesystem::path& dir)
        -> std::vector<tui::LocalModelEntry>
    {
        std::vector<tui::LocalModelEntry> result;

        // ".." entry to navigate up
        const auto parent = dir.parent_path();
        if (parent != dir) {
            result.push_back({"..", parent, true});
        }

        std::vector<tui::LocalModelEntry> subdirs, files;
        std::error_code ec;
        for (const auto& fs_entry : std::filesystem::directory_iterator(dir, ec)) {
            if (ec) { ec.clear(); continue; }
            const auto& p = fs_entry.path();
            const std::string fname = p.filename().string();
            if (fname.empty() || fname.front() == '.') continue; // skip hidden

            std::error_code ec2;
            if (fs_entry.is_directory(ec2) && !ec2) {
                subdirs.push_back({fname + "/", p, true});
            } else if (!fs_entry.is_directory(ec2)) {
                std::string ext = p.extension().string();
                std::ranges::transform(ext, ext.begin(),
                    [](unsigned char c){ return static_cast<char>(std::tolower(c)); });
                if (ext == ".gguf") {
                    files.push_back({fname, p, false});
                }
            }
        }
        std::ranges::sort(subdirs, {}, &tui::LocalModelEntry::name);
        std::ranges::sort(files,   {}, &tui::LocalModelEntry::name);
        for (auto& d : subdirs) result.push_back(std::move(d));
        for (auto& f : files)   result.push_back(std::move(f));
        return result;
    };

    auto open_local_model_picker = [&]() {
        std::filesystem::path start_dir;
        // Start at parent of the currently configured local model if there is one.
        {
            const auto it = config.providers.find("local");
            if (it != config.providers.end() && it->second.local && !it->second.local->model_path.empty()) {
                const auto parent = std::filesystem::path(it->second.local->model_path).parent_path();
                std::error_code ec;
                if (std::filesystem::is_directory(parent, ec) && !ec) {
                    start_dir = parent;
                }
            }
        }
        if (start_dir.empty()) {
            const char* home = std::getenv("HOME");
            start_dir = (home && *home) ? std::filesystem::path(home) : std::filesystem::current_path();
        }
        {
            std::lock_guard lock(ui_mutex);
            local_model_picker_state.current_dir = start_dir;
            local_model_picker_state.entries     = list_gguf_entries(start_dir);
            local_model_picker_state.selected    = 0;
            local_model_picker_state.active      = true;
            model_picker_state.active            = false; // close model picker
            model_provider_picker_state.active   = false;
            provider_model_picker_state.active   = false;
        }
        wake_ui();
    };

    auto select_local_model = [&](const std::filesystem::path& gguf_path) -> std::string {
        const std::string model_path_str = gguf_path.string();
        const std::string model_label    = gguf_path.stem().string();

        core::config::ProviderConfig local_cfg;
        local_cfg.api_type = core::config::ApiType::LlamaCppLocal;
        local_cfg.model    = model_label;
        local_cfg.local    = core::config::LocalModelConfig{
            .model_path = model_path_str,
        };

        auto new_provider = core::llm::ProviderFactory::create_provider("local", local_cfg);
        if (!new_provider) {
            return "Local model support is not compiled in. Rebuild with FILO_ENABLE_LLAMACPP=ON.";
        }
        provider_manager.register_provider("local", std::move(new_provider));
        config.providers["local"] = local_cfg;

        const ModelSelectionSnapshot before = current_model_selection_snapshot();
        manual_provider_name = "local";
        manual_model_name    = model_label;

        std::string result = activate_manual_mode();
        if (core::commands::is_model_switch_success(result)) {
            record_model_selection_change(before);
            result = finish_model_switch_message(
                std::move(result),
                current_runtime == thread_runtimes.primary()
                    ? model_defaults.persist_local(model_path_str, model_label)
                    : core::config::ModelPersistenceResult::non_primary());
        }
        return result;
    };

    auto managed_setting_value = [&](const core::config::ManagedSettings& settings,
                                     core::config::ManagedSettingKey key)
        -> std::optional<std::string> {
        switch (key) {
            case core::config::ManagedSettingKey::DefaultMode:
                return settings.default_mode;
            case core::config::ManagedSettingKey::DefaultApprovalMode:
                return settings.default_approval_mode;
            case core::config::ManagedSettingKey::DefaultRouterPolicy:
                return settings.default_router_policy;
            case core::config::ManagedSettingKey::PromptEditor:
                return settings.prompt_editor;
            case core::config::ManagedSettingKey::DiffComparer:
                return settings.diff_comparer;
            case core::config::ManagedSettingKey::UiBanner:
                return settings.ui_banner;
            case core::config::ManagedSettingKey::UiFooter:
                return settings.ui_footer;
            case core::config::ManagedSettingKey::UiModelInfo:
                return settings.ui_model_info;
            case core::config::ManagedSettingKey::UiContextUsage:
                return settings.ui_context_usage;
            case core::config::ManagedSettingKey::UiTimestamps:
                return settings.ui_timestamps;
            case core::config::ManagedSettingKey::UiSpinner:
                return settings.ui_spinner;
            case core::config::ManagedSettingKey::UiReasoning:
                return settings.ui_reasoning;
            case core::config::ManagedSettingKey::UiEffort:
                return settings.ui_effort;
            case core::config::ManagedSettingKey::ReasoningEffort:
                return settings.reasoning_effort;
            case core::config::ManagedSettingKey::UiTheme:
                return settings.ui_theme;
            case core::config::ManagedSettingKey::UiInputHeight:
                return settings.ui_input_height;
            case core::config::ManagedSettingKey::AutoCompactThreshold:
                return settings.auto_compact_threshold;
            case core::config::ManagedSettingKey::ContextCompression:
                return settings.context_compression;
            case core::config::ManagedSettingKey::AdvisorModel:
                return settings.advisor_model;
            case core::config::ManagedSettingKey::FastMode:
                return settings.fast_mode;
            case core::config::ManagedSettingKey::SteeringMode:
                return settings.steering_mode;
            case core::config::ManagedSettingKey::PromptCacheGuardTokens:
                return settings.prompt_cache_guard_tokens;
            case core::config::ManagedSettingKey::PromptCacheNoticeSeconds:
                return settings.prompt_cache_notice_seconds;
            case core::config::ManagedSettingKey::PromptCacheKeepWarm:
                return settings.prompt_cache_keep_warm;
            case core::config::ManagedSettingKey::SessionRetentionDays:
                return settings.session_retention_days;
            case core::config::ManagedSettingKey::RevertHistoryDays:
                return settings.revert_history_days;
            case core::config::ManagedSettingKey::BuiltinTools:
                return settings.builtin_tools;
            case core::config::ManagedSettingKey::WorkParallelForks:
                return settings.work_parallel_forks;
            case core::config::ManagedSettingKey::WorkListMode:
                return settings.work_list_mode;
            case core::config::ManagedSettingKey::WorkPick:
                return settings.work_pick;
            case core::config::ManagedSettingKey::WorkEndTime:
                return settings.work_end_time;
            case core::config::ManagedSettingKey::ForkTabAutoClose:
                return settings.fork_tab_auto_close;
            case core::config::ManagedSettingKey::MidTurnSubmit:
                return settings.mid_turn_submit;
        }
        return std::nullopt;
    };

    auto effective_setting_value = [&](core::config::ManagedSettingKey key) -> std::string {
        const auto& effective = config_manager.get_config();
        switch (key) {
            case core::config::ManagedSettingKey::DefaultMode:
                return effective.default_mode;
            case core::config::ManagedSettingKey::DefaultApprovalMode:
                return effective.default_approval_mode.empty()
                    ? std::string("prompt")
                    : effective.default_approval_mode;
            case core::config::ManagedSettingKey::DefaultRouterPolicy:
                return effective.router.default_policy;
            case core::config::ManagedSettingKey::PromptEditor:
                return effective.prompt_editor.empty()
                    ? std::string("system")
                    : effective.prompt_editor;
            case core::config::ManagedSettingKey::DiffComparer:
                return effective.diff_comparer.empty()
                    ? std::string(viewer::default_diff_comparer_id())
                    : effective.diff_comparer;
            case core::config::ManagedSettingKey::UiBanner:
                return effective.ui_banner;
            case core::config::ManagedSettingKey::UiFooter:
                return effective.ui_footer;
            case core::config::ManagedSettingKey::UiModelInfo:
                return effective.ui_model_info;
            case core::config::ManagedSettingKey::UiContextUsage:
                return effective.ui_context_usage;
            case core::config::ManagedSettingKey::UiTimestamps:
                return effective.ui_timestamps;
            case core::config::ManagedSettingKey::UiSpinner:
                return effective.ui_spinner;
            case core::config::ManagedSettingKey::UiReasoning:
                return effective.ui_reasoning;
            case core::config::ManagedSettingKey::UiEffort:
                return effective.ui_effort;
            case core::config::ManagedSettingKey::ReasoningEffort:
                return effective.reasoning_effort;
            case core::config::ManagedSettingKey::UiTheme:
                return effective.ui_theme;
            case core::config::ManagedSettingKey::UiInputHeight:
                return core::config::input_height_setting_token(effective);
            case core::config::ManagedSettingKey::AutoCompactThreshold:
                return core::config::auto_compact_setting_token(effective);
            case core::config::ManagedSettingKey::ContextCompression:
                return effective.context_compression.empty()
                    ? std::string("off")
                    : effective.context_compression;
            case core::config::ManagedSettingKey::SteeringMode:
                // Unset means no persisted preference, so --steering and then
                // the built-in default decide. Spelled literally, exactly like
                // every other builtin fallback in this function.
                return effective.steering_mode.empty()
                    ? std::string("default")
                    : effective.steering_mode;
            case core::config::ManagedSettingKey::PromptCacheGuardTokens:
                return std::to_string(
                    core::agent::prompt_cache_guard_settings(effective).min_context_tokens);
            case core::config::ManagedSettingKey::PromptCacheNoticeSeconds: {
                const auto lead = core::agent::prompt_cache_guard_settings(effective).notice_lead;
                return lead.has_value() ? std::to_string(lead->count())
                                        : std::string(core::config::kPromptCacheNoticeAutomatic);
            }
            case core::config::ManagedSettingKey::PromptCacheKeepWarm:
                return std::string(core::agent::prompt_cache_keep_warm_token(
                    core::agent::prompt_cache_guard_settings(effective).keep_warm));
            case core::config::ManagedSettingKey::SessionRetentionDays:
            case core::config::ManagedSettingKey::RevertHistoryDays: {
                // User-only: workspace files never decide what is deleted.
                const auto& user = config_manager.get_settings_overlay(
                    core::config::SettingsScope::User);
                const auto days = key == core::config::ManagedSettingKey::SessionRetentionDays
                    ? core::session::parse_retention_days(user.session_retention_days, std::nullopt)
                    : core::session::parse_retention_days(
                          user.revert_history_days, core::session::kDefaultRevertHistoryRetention);
                return std::to_string(days ? days->count() : 0);
            }
            case core::config::ManagedSettingKey::AdvisorModel:
                return effective.advisor_model;
            case core::config::ManagedSettingKey::FastMode:
                return effective.fast_mode;
            case core::config::ManagedSettingKey::BuiltinTools:
                return effective.builtin_tools;
            case core::config::ManagedSettingKey::WorkParallelForks:
                return std::to_string(core::work::work_settings_from(effective.work_parallel_forks, {}).max_forks);
            case core::config::ManagedSettingKey::WorkListMode:
                return std::string(core::notes::to_string(
                    core::notes::parse_list_mode(effective.work_list_mode).value_or(core::notes::ListMode::InOrder)));
            case core::config::ManagedSettingKey::WorkPick:
                return core::work::work_settings_from({}, effective.work_pick).pick ? "on" : "off";
            case core::config::ManagedSettingKey::WorkEndTime:
                return effective.work_end_time.empty() ? std::string(core::work::kDefaultEndTime)
                                                        : effective.work_end_time;
            case core::config::ManagedSettingKey::ForkTabAutoClose:
                return fork_tab_close_token(fork_tab_close_delay(effective.fork_tab_auto_close));
            case core::config::ManagedSettingKey::MidTurnSubmit:
                return std::string(mid_turn_submit_token(
                    parse_mid_turn_submit_mode(effective.mid_turn_submit)));
        }
        return {};
    };

    auto setting_choice_label = [&](const SettingsDefinition& definition,
                                    std::string_view value) -> std::string {
        for (const auto& choice : definition.choices) {
            if (choice.value == value) {
                return choice.label;
            }
        }
        if (definition.custom) {
            return definition.custom->describe(value);
        }
        return std::string(value);
    };

    auto apply_effective_settings = [&](const core::config::AppConfig& before,
                                        const core::config::AppConfig& after)
        -> std::optional<std::string> {
        config.default_mode = after.default_mode;
        config.default_approval_mode = after.default_approval_mode;
        config.prompt_editor = after.prompt_editor;
        config.diff_comparer = after.diff_comparer;
        refresh_diff_comparer();
        config.router.default_policy = after.router.default_policy;
        config.ui_banner = after.ui_banner;
        config.ui_footer = after.ui_footer;
        config.ui_model_info = after.ui_model_info;
        config.ui_context_usage = after.ui_context_usage;
        config.ui_timestamps = after.ui_timestamps;
        config.ui_spinner = after.ui_spinner;
        config.ui_reasoning = after.ui_reasoning;
        config.ui_effort = after.ui_effort;
        config.reasoning_effort = after.reasoning_effort;
        // A provider reads its default effort when it builds a request, and
        // shares it with the instances forked from it: the new level applies
        // to every open conversation from its next turn.
        for (const auto& [name, provider] : after.providers) {
            if (const auto mine = config.providers.find(name); mine != config.providers.end()) {
                mine->second.reasoning_effort = provider.reasoning_effort;
                mine->second.reasoning_effort_origin = provider.reasoning_effort_origin;
            }
            const auto was = before.providers.find(name);
            if (was != before.providers.end()
                && was->second.reasoning_effort == provider.reasoning_effort) {
                continue;
            }
            try {
                provider_manager.get_provider(name)->set_configured_effort(
                    provider.reasoning_effort);
            } catch (const std::exception&) {
                // Configured but not registered (no usable definition): nothing runs on it.
            }
        }
        effort_badge_cache.key.clear();
        config.ui_theme = after.ui_theme;
        config.ui_input_height_percent = after.ui_input_height_percent;
        config.context_compression = after.context_compression;
        config.steering_mode = after.steering_mode;
        config.prompt_cache_guard_tokens = after.prompt_cache_guard_tokens;
        config.prompt_cache_notice_seconds = after.prompt_cache_notice_seconds;
        config.prompt_cache_keep_warm = after.prompt_cache_keep_warm;
        config.fork_tab_auto_close = after.fork_tab_auto_close;
        config.mid_turn_submit = after.mid_turn_submit;
        prompt_cache_settings.store(core::agent::prompt_cache_guard_settings(after));
        config.auto_compact_threshold = after.auto_compact_threshold;
        config.auto_compact_threshold_explicit = after.auto_compact_threshold_explicit;
        config.auto_compact_percent = after.auto_compact_percent;
        agent->apply_auto_compact_setting(after);

        if (before.default_mode != after.default_mode) {
            switch_agent_mode(normalize_mode(after.default_mode));
        }

        if (before.default_approval_mode != after.default_approval_mode) {
            set_yolo_mode_enabled(parse_approval_mode(after.default_approval_mode) == ApprovalMode::Yolo);
        }

        if (before.steering_mode != after.steering_mode) {
            // `after` is already the merged user+workspace value, and a blank one
            // parses to Default — the correct "nothing persisted" answer. An
            // explicit --steering still wins at startup; editing the setting
            // afterwards is a newer and equally explicit instruction.
            apply_steering_policy(core::context::parse_steering_policy(after.steering_mode));
        }

        if (before.router.default_policy != after.router.default_policy
            && !after.router.default_policy.empty()) {
            if (!router_engine->has_policy(after.router.default_policy)) {
                return std::format(
                    "Router policy '{}' is not available in this session.",
                    after.router.default_policy);
            }
            active_router_policy = after.router.default_policy;
            if (model_selection_mode == ModelSelectionMode::Router) {
                static_cast<void>(activate_router_mode());
            } else if (model_selection_mode == ModelSelectionMode::Auto) {
                static_cast<void>(activate_auto_mode());
            } else {
                sync_runtime_metadata();
            }
        }

        ui_show_banner = visibility_setting_enabled(after.ui_banner, true);
        ui_show_footer = visibility_setting_enabled(after.ui_footer, true);
        ui_show_model_info = visibility_setting_enabled(after.ui_model_info, true);
        ui_show_context_usage = visibility_setting_enabled(after.ui_context_usage, true);
        ui_show_timestamps = visibility_setting_enabled(after.ui_timestamps, true);
        ui_show_spinner = visibility_setting_enabled(after.ui_spinner, true);
        ui_show_reasoning = visibility_setting_enabled(after.ui_reasoning, true);
        apply_theme_setting(after.ui_theme);
        ui_input_height_percent = input_height_percent_of(after);
        animation_cv.notify_one();

        return std::nullopt;
    };

    auto persist_settings_value = [&](int definition_index,
                                      std::optional<std::string> value) {
        if (definition_index < 0
            || definition_index >= static_cast<int>(settings_definitions.size())) {
            return;
        }

        const auto scope = settings_panel_state.scope;
        const auto& definition =
            settings_definitions[static_cast<std::size_t>(definition_index)];
        const auto before = config_manager.get_config();
        std::string error;
        if (!config_manager.persist_managed_setting(scope,
                                                    definition.key,
                                                    value,
                                                    agent->workspace_snapshot().primary(),
                                                    &error)) {
            std::lock_guard lock(ui_mutex);
            settings_panel_state.status_message = settings_save_failed(scope, error);
            wake_ui();
            return;
        }

        const auto after = config_manager.get_config();
        std::string status = settings_saved(
            scope,
            std::format("{} · {}", definition.category, definition.label),
            value.transform([&](const std::string& stored) {
                return setting_choice_label(definition, stored);
            }));
        if (const auto live_apply_warning = apply_effective_settings(before, after);
            live_apply_warning.has_value()) {
            status += std::format(" ({})", *live_apply_warning);
        }

        {
            std::lock_guard lock(ui_mutex);
            settings_panel_state.status_message = std::move(status);
        }
        wake_ui();
    };

    // /settings → Effort lists the services the model picker selects from:
    // the conversation's first, then every one with a usable credential or a
    // level of its own in a settings file. Presets that are aliases of one
    // service stay out, as they do in the picker.
    auto effort_provider_facts = [&]() {
        const auto& loaded = config_manager.get_config();
        const auto [active_provider, active_model] = active_model_target();
        std::vector<EffortProviderFacts> facts;
        const auto add = [&](const std::string& name, bool only_with_credentials) {
            if (std::ranges::contains(facts, name, &EffortProviderFacts::name)) return;
            const auto configured = loaded.providers.find(name);
            if (configured == loaded.providers.end()) return;
            std::shared_ptr<core::llm::LLMProvider> provider;
            try {
                provider = provider_manager.get_provider(name);
            } catch (const std::exception&) {
                return;
            }
            if (only_with_credentials
                && core::llm::credentials_missing(
                    core::llm::provider_credential_state(provider))) {
                return;
            }
            EffortProviderFacts entry;
            entry.name = name;
            entry.active = name == active_provider;
            entry.model = entry.active ? active_model : configured->second.model;
            entry.capabilities = provider->reasoning_capabilities(entry.model);
            entry.catalog_default = provider->catalog_default_effort(entry.model);
            facts.push_back(std::move(entry));
        };
        add(active_provider, false);
        for (const auto& group :
             core::llm::provider_catalog_groups(sorted_provider_names, preferred_sources())) {
            for (const auto& source : group.sources) {
                add(source.provider_name, true);
            }
        }
        for (const auto scope :
             {core::config::SettingsScope::User, core::config::SettingsScope::Workspace}) {
            for (const auto& [name, _] : config_manager.get_settings_overlay(scope).provider_efforts) {
                add(name, false);
            }
        }
        return facts;
    };
    ConfigEffortSettingsStore effort_settings_store(
        config_manager,
        [&agent] { return agent->workspace_snapshot().primary(); },
        effort_provider_facts);
    EffortSettingsPage effort_settings_page(
        effort_settings_store, [&](const core::config::AppConfig& before) {
            return apply_effective_settings(before, config_manager.get_config())
                .value_or(std::string{});
        });

    // /settings → Tools. A save reaches every open conversation from its next
    // request, and an MCP server's loading takes effect without reconnecting.
    ConfigToolSettingsStore tool_settings_store(
        config_manager,
        [&agent] { return agent->workspace_snapshot().primary(); },
        [&tool_manager](std::string_view name) {
            // The Agent serves these itself; the rest exist once registered.
            return name == core::tools::names::kTask || name == core::tools::names::kWriteTodos
                || name == core::tools::names::kReview
                || tool_manager.has_tool(std::string(name));
        },
        [] {
            std::vector<McpServerToolFacts> servers;
            for (const auto& status : core::mcp::McpConnectionManager::get_instance().server_statuses()) {
                servers.push_back(McpServerToolFacts{
                    .name = status.name,
                    .tools = status.tools,
                    .connected = status.state == core::mcp::McpServerState::connected,
                });
            }
            return servers;
        });
    auto apply_selection_to_conversations = [&](const core::config::AppConfig& cfg) {
        agent->apply_tool_setting(cfg);
        for (const auto& runtime : thread_runtimes.snapshot()) {
            runtime->agent()->apply_tool_setting(cfg);
        }
    };
    ToolSettingsPage tool_settings_page(
        tool_settings_store, [&](const core::config::AppConfig& before) {
            const auto& after = config_manager.get_config();
            // A save that did not change the built-in choice leaves --tools in
            // force; one that did is the user's newer instruction.
            if (!session_tools_override.has_value() || before.builtin_tools != after.builtin_tools) {
                session_tools_override.reset();
                config.builtin_tools = after.builtin_tools;
                apply_selection_to_conversations(after);
            }
            auto& mcp = core::mcp::McpConnectionManager::get_instance();
            for (const auto& server : after.mcp_servers) {
                const auto was = std::ranges::find(before.mcp_servers, server.name,
                                                   &core::config::McpServerConfig::name);
                const auto mine = std::ranges::find(config.mcp_servers, server.name,
                                                    &core::config::McpServerConfig::name);
                if (was == before.mcp_servers.end() || was->loading != server.loading) {
                    mcp.set_loading(server.name, server.loading);
                    if (mine != config.mcp_servers.end()) mine->loading = server.loading;
                }
                const auto off_before = was == before.mcp_servers.end()
                    ? std::vector<std::string>{} : was->disabled_tools;
                if (mine != config.mcp_servers.end()) mine->disabled_tools = server.disabled_tools;
                for (const auto& tool : server.disabled_tools) {
                    if (!std::ranges::contains(off_before, tool)) mcp.set_tool_enabled(server.name, tool, false);
                }
                for (const auto& tool : off_before) {
                    if (!std::ranges::contains(server.disabled_tools, tool)) mcp.set_tool_enabled(server.name, tool, true);
                }
            }
            return std::string("applies from each conversation's next request");
        });

    // What a key on a page with Save/Back/Notice actions (Effort, Tools)
    // asked for.
    auto apply_settings_page_action = [&](auto& page, auto action) {
        using Kind = typename decltype(action)::Kind;
        std::string status = std::move(action.message);
        if (action.kind == Kind::Save) {
            status = page.save(settings_panel_state.scope, action);
        }
        {
            std::lock_guard lock(ui_mutex);
            if (action.kind == Kind::Back) {
                settings_panel_state.open_category = std::nullopt;
            } else if (!status.empty()) {
                settings_panel_state.status_message = std::move(status);
            }
        }
        wake_ui();
    };

    // Back on the Agents page, with `status` (when given) as its message.
    auto show_subagent_settings = [&](std::string status) {
        {
            std::lock_guard lock(ui_mutex);
            settings_panel_state.active = true;
            if (!status.empty()) settings_panel_state.status_message = std::move(status);
        }
        wake_ui();
    };

    // What a key on the Agents page asked for. Choose hands the model picker
    // a sink, so the pick is saved for the subagent and the page comes back.
    auto apply_subagent_settings_action = [&](SubagentSettingsPage::Action action) {
        using Kind = SubagentSettingsPage::Action::Kind;
        const auto scope = settings_panel_state.scope;
        switch (action.kind) {
            case Kind::Back: {
                std::lock_guard lock(ui_mutex);
                settings_panel_state.open_category = std::nullopt;
                return;
            }
            case Kind::Notice:
                show_subagent_settings(std::move(action.message));
                return;
            case Kind::SetEffort:
                show_subagent_settings(subagent_settings_page.save_effort(
                    scope, action.subagent, std::move(action.effort)));
                return;
            case Kind::Clear:
                show_subagent_settings(subagent_settings_page.clear(scope, action.subagent));
                return;
            case Kind::Choose:
                break;
        }
        {
            std::lock_guard lock(ui_mutex);
            settings_panel_state.active = false;
        }
        const std::string name = action.subagent;
        const bool opened = open_model_picker_with(ModelPickerSink{
            .purpose = std::format("Choose the model {} runs on ({} settings).",
                                   name, settings_scope_label(scope)),
            .current = subagent_model_selection(
                config_manager.get_config(), action.current, current_model_selection_snapshot()),
            .choose = [&, scope, name](std::string provider, std::string model) {
                show_subagent_settings(subagent_settings_page.save_model(
                    scope, name, std::move(provider), std::move(model)));
            },
            .cancel = [&] { show_subagent_settings("Model unchanged."); },
        });
        if (!opened) {
            static_cast<void>(take_model_picker_sink());
            show_subagent_settings("No provider is configured to choose a model from.");
        }
    };

    static constexpr std::array<std::string_view, 4> kCompressionModes{
        "off", "light", "full", "ultra"
    };
    static constexpr std::string_view kCompressionModeList = "off, light, full, ultra";

    auto normalize_compression_mode = [&](std::string_view requested)
        -> std::optional<std::string> {
        std::string normalized;
        normalized.reserve(requested.size());
        for (const char ch : requested) {
            if (ch == '-' || ch == '_' || std::isspace(static_cast<unsigned char>(ch))) {
                continue;
            }
            normalized.push_back(static_cast<char>(
                std::tolower(static_cast<unsigned char>(ch))));
        }
        if (normalized == "none" || normalized == "disabled") {
            normalized = "off";
        } else if (normalized == "on") {
            normalized = "light";
        } else if (normalized == "max") {
            normalized = "ultra";
        }

        if (std::ranges::find(kCompressionModes, normalized) != kCompressionModes.end()) {
            return normalized;
        }
        return std::nullopt;
    };

    auto describe_compression = [&]() -> std::string {
        const auto& effective = config_manager.get_config();
        const std::string mode = effective.context_compression.empty()
            ? std::string("off")
            : effective.context_compression;
        return std::format(
            "Compression: {}\n"
            "        Modes: {}\n"
            "        Light and above can extract excerpts from oversized web results.\n"
            "        Use /compression <mode> or /compression to open the selector.",
            mode,
            kCompressionModeList);
    };

    auto switch_compression = [&](std::string_view requested) -> std::string {
        const auto normalized = normalize_compression_mode(requested);
        if (!normalized.has_value()) {
            return std::format("Unknown compression mode. Use one of: {}.", kCompressionModeList);
        }

        const auto before = config_manager.get_config();
        std::string error;
        if (!config_manager.persist_managed_setting(
                core::config::SettingsScope::Workspace,
                core::config::ManagedSettingKey::ContextCompression,
                *normalized,
                agent->workspace_snapshot().primary(),
                &error)) {
            return std::format("Could not save compression mode: {}", error);
        }

        const auto after = config_manager.get_config();
        if (const auto live_apply_warning = apply_effective_settings(before, after);
            live_apply_warning.has_value()) {
            return std::format(
                "Set compression to {}. Warning: {}",
                *normalized,
                *live_apply_warning);
        }
        return std::format(
            "Set compression to {}. Future tool outputs will use this mode.",
            *normalized);
    };

    // Replaces the primary working directory for /workspace change: chdirs
    // the process, rebases the process-wide default workspace, and rebases
    // the active thread's session
    // workspace. Lives at the composition root because only it may touch
    // process-global state (cwd, the Workspace singleton); the agent itself
    // only owns its own SessionContext (see Agent::change_workspace_root).
    auto change_workspace_root = [&](std::string_view requested_path)
        -> core::commands::CommandOperationResult {
        if (requested_path.empty()) {
            return {.ok = false, .message = "Provide a directory to switch to."};
        }

        std::error_code ec;
        const auto resolved = agent->workspace_snapshot().resolve_path(
            std::filesystem::path(requested_path));
        if (!std::filesystem::is_directory(resolved, ec)) {
            return {
                .ok = false,
                .message = std::format("'{}' is not an existing directory.", std::string(requested_path)),
            };
        }

        if (core::landrun::LandrunSettings::instance().enabled()) {
            const char* home_value = std::getenv("HOME");
            if (home_value && *home_value
                && core::landrun::is_landrun_path_within(
                       resolved,
                       core::workspace::SessionWorkspace::normalize_path(home_value))) {
                return {
                    .ok = false,
                    .message =
                        "Refusing to switch into a directory that would expose the entire "
                        "home directory under secure mode. Pick a project directory, or "
                        "restart with --sandbox off.",
                };
            }
        }

        std::filesystem::current_path(resolved, ec);
        if (ec) {
            return {
                .ok = false,
                .message = std::format("Could not switch to '{}': {}", resolved.string(), ec.message()),
            };
        }

        const auto previous = core::workspace::Workspace::get_instance().snapshot();
        core::workspace::Workspace::get_instance().initialize(
            resolved, previous.additional, previous.enforce, previous.scratch);
        core::tools::SkillRegistry::grant_package_read_roots(core::workspace::Workspace::get_instance());

        // set_primary is a no-op when the target equals the current root
        // (e.g. the session was already rebased by a prior call); either way
        // the process and process-wide default above have been updated, so
        // report success regardless of whether the session-level root moved.
        if (agent) {
            agent->change_workspace_root(resolved);
            // change_workspace_root has already rebased the session, so
            // reload_steering() picks the new primary (and its additional roots)
            // up through live_steering_roots().
            reload_steering(agent->session_context_snapshot().steering_policy);
        }

        // Only the active thread moved workspace; other tab names stay put.
        thread_runtimes.retitle_auto_named_thread(current_runtime->session_id(),
                                                  project_base_name_for(resolved));
        refresh_mention_index();

        return {
            .ok = true,
            .message = std::format("Switched the working directory to '{}'.", resolved.string()),
        };
    };

    // ── Reusable filesystem browser ──────────────────────────────────────────
    // One entry point for every feature that needs a path from the user. The
    // caller supplies *what* it wants (`FileSystemPickerRequest`) and *what to
    // do with the answer*; overlay bookkeeping and the keyboard contract are
    // handled once, here and in FileSystemPicker.

    auto file_picker_quick_roots = [&agent]() -> std::vector<FileSystemQuickRoot> {
        std::vector<FileSystemQuickRoot> roots;
        if (agent) {
            const auto workspace = agent->workspace_snapshot();
            if (!workspace.primary().empty()) {
                roots.push_back({.label = "Workspace", .path = workspace.primary()});
            }
            for (const auto& extra : workspace.additional()) {
                std::error_code ec;
                if (std::filesystem::is_directory(extra, ec) && !ec) {
                    roots.push_back({.label = extra.filename().string(), .path = extra});
                }
            }
        }
        if (const auto home = core::utils::path::home_directory(); !home.empty()) {
            roots.push_back({.label = "Home", .path = home});
        }
        return roots;
    };

    auto open_file_picker = [&](FileSystemPickerRequest request,
                               std::function<void(const std::filesystem::path&, std::string_view)> on_confirm) {
        if (request.quick_roots.empty()) {
            request.quick_roots = file_picker_quick_roots();
        }
        // An empty start directory is fine: the component falls back through
        // the working directory, the home directory, and finally the root.
        {
            std::lock_guard lock(ui_mutex);
            open_file_system_picker(file_picker_state, std::move(request));
            file_picker_on_confirm = std::move(on_confirm);
            // Only one bottom panel can own the keyboard at a time.
            command_option_picker_state.active = false;
            model_picker_state.active = false;
            model_provider_picker_state.active = false;
            provider_model_picker_state.active = false;
            local_model_picker_state.active = false;
            settings_panel_state.active = false;
        }
        wake_ui();
    };

    // Drops an added folder from the session; the primary can only be changed.
    auto remove_workspace_directory = [&](std::string_view requested_path)
        -> core::commands::CommandOperationResult {
        if (!agent) {
            return {.ok = false, .message = "No agent available to change the workspace."};
        }
        const auto resolved = agent->workspace_snapshot().resolve_path(
            std::filesystem::path(requested_path));
        if (!agent->remove_workspace_directory(resolved)) {
            return {.ok = false,
                    .message = std::format(
                        "'{}' is not an added folder. Only added folders can be removed; "
                        "the primary folder can only be changed.",
                        resolved.string())};
        }
        reload_steering(agent->session_context_snapshot().steering_policy);
        refresh_mention_index();
        return {.ok = true,
                .message = std::format("Removed '{}' from this workspace. Its files stay on disk.",
                                       resolved.string())};
    };

    auto apply_workspace_folder = [&](std::string_view action, const std::filesystem::path& chosen) {
        if (action == "remove") {
            const auto result = remove_workspace_directory(chosen.string());
            append_history(std::format("\n{}  {}\n", result.ok ? "✓" : "✗", result.message));
            return;
        }
        if (action == "change") {
            const auto result = change_workspace_root(chosen.string());
            append_history(std::format(
                "\n{}\n",
                result.ok ? "\xe2\x9c\x93  " + result.message
                          : "\xe2\x9c\x97  " + result.message));
            return;
        }
        const auto added = agent->grant_workspace_paths({chosen});
        if (added > 0) {
            refresh_mention_index();
        }
        append_history(std::format(
            "\n{}\n",
            added > 0
                ? std::format("\xe2\x9c\x93  Added '{}' to the workspace.{}", chosen.string(),
                              agent->turn_in_progress()
                                  ? " The running turn is told at its next step."
                                  : "")
                : std::format(
                    "\xe2\x9c\x97  '{}' was not added. It must be an existing directory "
                    "that isn't already in scope.",
                    chosen.string())));
    };

    // Ctrl+S chooses the folder first. Explicit /workspace actions skip the menu.
    auto open_workspace_directory_picker = [&](std::string_view action) -> bool {
        if (!agent) {
            return false;
        }
        if (action == "remove") {
            // Removing needs no browsing: the candidates are exactly the added folders.
            const auto workspace = agent->workspace_snapshot();
            auto options = workspace_removal_options(workspace);
            if (options.empty()) {
                append_history("\nℹ  No added folders to remove. The primary folder can only be changed.\n");
                return true;
            }
            CommandOptionPickerState menu{
                .active = true,
                .command_name = "/workspace",
                .title = "REMOVE WORKSPACE FOLDER",
                .current_value = core::utils::path::abbreviate_user_path(workspace.primary()),
                .help_text = "Files stay on disk. Esc closes this panel.",
                .options = std::move(options),
                .on_select = [&](std::string_view folder) -> std::string {
                    apply_workspace_folder("remove", std::filesystem::path(folder));
                    return {};
                },
            };
            {
                std::lock_guard lock(ui_mutex);
                file_picker_state.active = false;
                command_option_picker_state = std::move(menu);
            }
            wake_ui();
            return true;
        }
        auto request = workspace_folder_picker(agent->workspace_snapshot(), action);
        auto select_folder = [&, action = std::string(action)](const std::filesystem::path& folder,
                                                               std::string_view shortcut) {
            if (!action.empty()) {
                apply_workspace_folder(action, folder);
                return;
            }
            const auto workspace = agent->workspace_snapshot();
            const auto chosen = workspace.resolve_path(folder);
            if (!shortcut.empty()) {
                // A refused quick action keeps the browser open, filter and cursor intact.
                if (auto refusal = workspace_folder_action_refusal(workspace, chosen, shortcut);
                    !refusal.empty()) {
                    std::lock_guard lock(ui_mutex);
                    file_picker_state.active = true;
                    file_picker_state.status = std::move(refusal);
                    return;
                }
                apply_workspace_folder(shortcut, chosen);
                return;
            }
            CommandOptionPickerState menu{
                .active = true,
                .command_name = "/workspace",
                .title = "WORKSPACE",
                .current_value = core::utils::path::abbreviate_user_path(workspace.primary()),
                .help_text = "Esc back · Selected folder  " + core::utils::path::abbreviate_user_path(chosen),
                .options = workspace_folder_actions(workspace, chosen),
                .on_select = [&, chosen](std::string_view action) -> std::string {
                    apply_workspace_folder(action, chosen);
                    return {};
                },
                .return_to_files = true,
            };
            std::lock_guard lock(ui_mutex);
            if (menu.options.empty()) {
                file_picker_state.active = true;
                file_picker_state.status = "Already the primary folder. Choose another folder.";
                return;
            }
            command_option_picker_state = std::move(menu);
        };
        open_file_picker(std::move(request), std::move(select_folder));
        return true;
    };

    /// Ctrl+B: pick a file from disk and drop it into the prompt as an
    /// `@mention`, so attaching context no longer requires drag-and-drop.
    auto open_attachment_picker = [&]() {
        const std::filesystem::path workspace_root =
            agent ? agent->workspace_snapshot().primary() : std::filesystem::path{};
        open_file_picker(
            FileSystemPickerRequest{
                .title = "ATTACH FILE",
                .hint = "The file you choose is inserted into the prompt "
                        "as an @mention.",
                .target = FileSystemPickerTarget::File,
                .start_directory = workspace_root,
            },
            [&, workspace_root](const std::filesystem::path& chosen, std::string_view) {
                // Workspace-relative mentions keep prompts short and portable;
                // files outside it fall back to the absolute path.
                std::error_code ec;
                const auto relative = workspace_root.empty()
                    ? std::filesystem::path{}
                    : std::filesystem::relative(chosen, workspace_root, ec);
                const bool inside = !ec && !relative.empty()
                    && !relative.generic_string().starts_with("..");
                const std::string mention_path =
                    inside ? relative.generic_string() : chosen.generic_string();

                std::lock_guard lock(ui_mutex);
                auto cursor = static_cast<std::size_t>(std::clamp(
                    input_cursor_position, 0, static_cast<int>(input_text.size())));
                // Keep the mention a standalone token when it lands after a word.
                if (cursor > 0
                    && !core::utils::ascii::is_space(
                        static_cast<unsigned char>(input_text[cursor - 1]))) {
                    input_text.insert(cursor, " ");
                    ++cursor;
                }
                // Reuse the mention formatter so quoting and trailing-space
                // rules match the `@` autocomplete exactly.
                const auto completed = core::context::apply_mention_completion(
                    input_text,
                    core::context::ActiveMention{
                        .replace_begin = cursor,
                        .replace_end = cursor,
                        .raw_path = {},
                    },
                    mention_path);
                input_text = completed.text;
                input_cursor_position = static_cast<int>(completed.cursor);
            });
    };

    std::function<bool()> open_steering_picker;
    std::function<bool(tui::MemoryMenuPage, std::string_view, bool)> open_memory_picker;

    // The values of the commands that take one of a closed set. The option
    // picker lists them, and an inline command accepts exactly these values.
    auto command_value_menu =
        [&](std::string_view command_name) -> std::optional<CommandOptionPickerState> {
        CommandOptionPickerState menu;
        menu.command_name = std::string(command_name);
        if (command_name == "/effort") {
            menu.title = "EFFORT";
            menu.current_value = session_effort_value.empty()
                ? std::string("auto")
                : session_effort_value;
            menu.help_text =
                "Esc closes this panel. The defaults are in /settings \u2192 Effort (/effort defaults).";
            menu.options = {
                {.value = "auto", .label = "Auto",
                 .description = model_selection_mode == ModelSelectionMode::Manual
                     ? std::format("Follow the default: {}.",
                                   describe_effort_default(active_effort_target()))
                     : std::string("Follow each routed provider's default.")},
                {.value = "low", .label = "Low", .description = "Prefer faster, lighter reasoning when supported."},
                {.value = "medium", .label = "Medium", .description = "Use balanced reasoning effort when supported."},
                {.value = "high", .label = "High", .description = "Use deeper reasoning effort when supported."},
                {.value = "xhigh", .label = "XHigh", .description = "Use extra-high reasoning effort when supported."},
                {.value = "max", .label = "Max", .description = "Request maximum effort; unsupported models fall back to high."},
                {.value = "ultra", .label = "Ultra", .description = "Request maximum reasoning with automatic delegation when supported."},
                {.value = "persistent", .label = "Persistent", .description = "Keep working on one request against a time budget (GPT-6.3 Astra); other models use their default."},
            };
            menu.on_select = switch_effort;
        } else if (command_name == "/compression" || command_name == "/compress") {
            menu.title = "COMPRESSION";
            menu.current_value = normalize_compression_mode(
                config_manager.get_config().context_compression).value_or("off");
            menu.help_text = "Esc closes this panel.";
            menu.options = {
                {.value = "off", .label = "Off", .description = "Keep tool outputs exact until the hard history-size clamp."},
                {.value = "light", .label = "Light", .description = "Summarize only oversized read and shell outputs."},
                {.value = "full", .label = "Full", .description = "Use read caching plus command-family summaries for common shell output."},
                {.value = "ultra", .label = "Ultra", .description = "Use the tightest built-in budgets for high token pressure."},
            };
            menu.on_select = switch_compression;
        } else if (command_name == "/advisor") {
            // The advisors the provider runs itself first: they share the
            // turn and its prompt cache. Then every configured provider's
            // model, which Filo runs.
            const auto [provider, model] = active_model_target();
            menu.title = "ADVISOR";
            menu.current_value = session_advisor_value.empty()
                ? std::string("off")
                : session_advisor_value;
            menu.help_text =
                "The model consults its advisor at its decision points. "
                "Type /advisor <provider>/<model> for one not listed. Esc closes this panel.";
            menu.options = {
                {.value = "off", .label = "No advisor",
                 .description = "Run every turn on the main model alone."},
            };
            const auto listed = [&](std::string_view value) {
                return std::ranges::any_of(menu.options, [&](const auto& option) {
                    return option.value == value;
                });
            };
            if (const auto instance = session_provider(provider)) {
                if (const auto support = instance->advisor_support()) {
                    for (const auto& choice : support->advisor_choices(model)) {
                        menu.options.push_back({
                            .value = choice,
                            .label = choice,
                            .description = "Run by the provider inside the turn.",
                        });
                    }
                }
            }
            std::vector<std::pair<std::string, std::string>> configured;
            for (const auto& [name, settings] : config_manager.get_config().providers) {
                if (!settings.model.empty()) configured.emplace_back(name, settings.model);
            }
            std::ranges::sort(configured);
            for (const auto& [name, configured_model] : configured) {
                auto value = std::format("{}/{}", name, configured_model);
                if (listed(value)) continue;
                menu.options.push_back({
                    .value = value,
                    .label = std::format("{} · {}", name, configured_model),
                    .description = "Run by Filo; its advice is readable.",
                });
            }
            if (!session_advisor_value.empty() && !listed(session_advisor_value)) {
                menu.options.push_back({
                    .value = session_advisor_value,
                    .label = session_advisor_value,
                    .description = "The advisor this session asks for.",
                });
            }
            menu.on_select = switch_advisor;
        } else {
            return std::nullopt;
        }
        return menu;
    };

    auto open_command_option_picker = [&](std::string_view command_name) -> bool {
        CommandOptionPickerState next;
        next.active = true;
        next.command_name = std::string(command_name);

        if (auto menu = command_value_menu(command_name)) {
            next = std::move(*menu);
            next.active = true;
        } else if (command_name == "/memory") {
            return open_memory_picker && open_memory_picker(tui::MemoryMenuPage::Overview, {}, false);
        } else if (command_name == "/advisor") {
            return false;
        } else if (command_name == "/workspace" || command_name == "/dir" || command_name == "/dirs") {
            next.command_name = "/workspace";
            next.title = "WORKSPACE";
            if (agent) {
                next.current_value = core::utils::path::abbreviate_user_path(agent->workspace_snapshot().primary());
            }
            next.help_text = "Ctrl+S opens the folder browser directly. Esc closes this panel.";
            const auto policy = agent ? agent->session_context_snapshot().steering_policy : core::context::SteeringPolicy{};
            next.options = {
                {.value = "add", .label = "Add directory",
                 .description = "Grant this session read/write access to another directory."},
                {.value = "change", .label = "Change directory",
                 .description = "Switch the primary working directory (like restarting in a new folder)."},
                {.value = "steering", .label = "Steering files...",
                 .description = std::format("Inspect mode, switch to custom folder/file, or load/unload files (Current: {}).",
                                            core::context::format_steering_policy(policy))},
                {.value = "manage", .label = "Manage folders (Ctrl+S)",
                 .description = "Browse folders to add, change or remove."},
            };
            if (const auto added = agent ? agent->workspace_snapshot().additional_directories().size() : 0;
                added > 0) {
                next.options.insert(next.options.begin() + 2, {
                    .value = "remove", .label = "Remove directory",
                    .description = std::format("Drop one of the {} added folder{} from this session.",
                                               added, added == 1 ? "" : "s")});
            }
            next.on_select = [&](std::string_view value) -> std::string {
                if (value == "steering") {
                    if (open_steering_picker) {
                        open_steering_picker();
                    }
                    return {};
                }
                open_workspace_directory_picker(value == "manage" ? std::string_view{} : value);
                return {};
            };
        } else if (command_name == "/steering" || command_name == "/agents" || command_name == "/steer") {
            if (open_steering_picker) {
                return open_steering_picker();
            }
            return false;
        } else {
            return false;
        }

        for (std::size_t i = 0; i < next.options.size(); ++i) {
            next.options[i].active = next.options[i].value == next.current_value;
            if (next.options[i].active) {
                next.selected = static_cast<int>(i);
            }
        }

        {
            std::lock_guard lock(ui_mutex);
            command_option_picker_state = std::move(next);
        }
        wake_ui();
        return true;
    };

    open_steering_picker = [&]() -> bool {
        const auto policy = agent ? agent->session_context_snapshot().steering_policy : core::context::SteeringPolicy{};
        reload_steering(policy);

        CommandOptionPickerState next;
        next.active = true;
        next.command_name = "/steering";
        next.title = "STEERING FILES";
        // current_value is rendered verbatim in the panel header, so it stays
        // human-readable; which mode row is marked is decided by comparing the
        // enum below. The original code string-matched every row against this
        // header text, which is why nothing was ever marked active.
        next.current_value = policy.format();
        next.help_text =
            policy.mode == core::context::SteeringMode::Fallback
                    && !steering_context.root.empty()
                ? std::format("Fallback root: {}  ·  Enter: apply  Esc: close",
                              steering_context.root.string())
                : std::format("Current: {}  ·  Enter: apply  Esc: close", policy.format());

        // One row per selectable mode, straight from the shared table so this
        // menu can never offer a mode the parser does not understand. Row values
        // reuse the canonical tokens, so a choice round-trips through the CLI
        // and settings.json unchanged.
        for (const auto& option : core::context::steering_mode_options()) {
            next.options.push_back({
                .value = std::format("mode:{}", option.token),
                .label = std::string(option.label),
                .description = std::string(option.description),
                .active = option.mode == policy.mode,
            });
        }

        for (const auto& file : steering_context.files) {
            const std::string action_val = (file.enabled ? "unload:" : "load:") + file.label;
            const std::string status_label = file.enabled ? "[✓] " + file.label : "[✗] " + file.label + " (unloaded)";
            const std::string desc = file.enabled
                ? "Currently loaded in prompt context. Select to UNLOAD."
                : "Currently excluded from prompt context. Select to LOAD.";
            next.options.push_back({
                .value = action_val,
                .label = status_label,
                .description = desc,
                .active = file.enabled,
            });
        }

        next.options.push_back({
            .value = "view",
            .label = "View instruction contents...",
            .description = "Open the Agent Instructions viewer to inspect file contents.",
        });

        next.on_select = [&](std::string_view value) -> std::string {
            auto cur_policy = agent ? agent->session_context_snapshot().steering_policy : core::context::SteeringPolicy{};
            if (value.starts_with("mode:")) {
                // Only the mode is swapped: per-file unloads are a separate,
                // deliberate choice and must survive a mode change. The token
                // goes back through the shared parser rather than a local switch.
                cur_policy.mode =
                    core::context::parse_steering_policy(value.substr(5)).mode;
            } else if (value.starts_with("unload:")) {
                cur_policy.disable_source(value.substr(7));
            } else if (value.starts_with("load:")) {
                cur_policy.enable_source(value.substr(5));
            } else if (value == "view") {
                std::lock_guard lock(ui_mutex);
                agents_visualizer_panel_state.active = true;
                agents_visualizer_panel_state.scroll_offset = 0;
                mcp_servers_panel_state.active = false;
                status_quick_pick_state.active = false;
                return {};
            }
            apply_steering_policy(cur_policy);
            return {};
        };

        // Park the cursor on the mode currently in effect. File rows keep the
        // loaded/unloaded state they were built with.
        for (std::size_t i = 0; i < next.options.size(); ++i) {
            if (next.options[i].value.starts_with("mode:") && next.options[i].active) {
                next.selected = static_cast<int>(i);
                break;
            }
        }

        {
            std::lock_guard lock(ui_mutex);
            command_option_picker_state = std::move(next);
        }
        wake_ui();
        return true;
    };

    auto open_settings_picker = [&]() -> bool {
        if (settings_definitions.empty()) {
            return false;
        }
        {
            std::lock_guard lock(ui_mutex);
            settings_panel_state.active = true;
            settings_panel_state.text_entry.cancel();
            settings_panel_state.open_category = std::nullopt;
            settings_panel_state.category_selected = std::clamp(
                settings_panel_state.category_selected,
                0,
                static_cast<int>(settings_categories.size()) - 1);
            settings_panel_state.status_message =
                "Edit scoped app preferences here. Use /model for provider and session routing choices.";
        }
        effort_settings_page.open();
        tool_settings_page.open();
        measure_storage_usage();
        wake_ui();
        return true;
    };

    // `/settings effort`, `/effort defaults`: the panel, already on a category.
    auto open_settings_category = [&](std::string_view name) -> bool {
        const auto wanted = core::utils::str::to_lower_ascii_copy(
            core::utils::str::trim_ascii_view(name));
        const auto found = std::ranges::find_if(settings_categories, [&](const std::string& category) {
            return core::utils::str::to_lower_ascii_copy(category) == wanted;
        });
        if (found == settings_categories.end()) return false;
        if (*found == kMemorySettingsCategory) {
            return open_memory_picker(tui::MemoryMenuPage::Settings, {}, false);
        }
        if (!open_settings_picker()) return false;
        const auto category = static_cast<std::size_t>(found - settings_categories.begin());
        if (is_agents_category(category)) {
            subagent_settings_page.open();
        }
        if (is_tools_category(category)) {
            tool_settings_page.open();
        }
        {
            std::lock_guard lock(ui_mutex);
            settings_panel_state.open_category = category;
            settings_panel_state.category_selected = static_cast<int>(category);
            settings_panel_state.selected = 0;
        }
        wake_ui();
        return true;
    };

    auto settings_status = [&]() -> std::string {
        const auto& effective = config_manager.get_config();
        const auto user_path = config_manager.get_settings_path(
            core::config::SettingsScope::User,
            agent->workspace_snapshot().primary());
        const auto workspace_path = config_manager.get_settings_path(
            core::config::SettingsScope::Workspace,
            agent->workspace_snapshot().primary());

        return std::format(
            "Effective settings\n"
            "Start mode: {}\n"
            "Approval mode: {}\n"
            "Default router policy: {}\n"
            "Startup banner: {}\n"
            "Footer: {}\n"
            "Footer model badge: {}\n"
            "Footer context meter: {}\n"
            "Message timestamps: {}\n"
            "Activity spinner: {}\n"
            "Tool compression: {}\n"
            "User settings file: {}\n"
            "Workspace settings file: {}\n"
            "Model defaults are managed separately via `/model`.",
            effective.default_mode,
            effective.default_approval_mode.empty() ? std::string("prompt")
                                                    : effective.default_approval_mode,
            effective.router.default_policy.empty() ? std::string("<unset>")
                                                    : effective.router.default_policy,
            effective.ui_banner,
            effective.ui_footer,
            effective.ui_model_info,
            effective.ui_context_usage,
            effective.ui_timestamps,
            effective.ui_spinner,
            effective.context_compression.empty() ? std::string("off")
                                                  : effective.context_compression,
            user_path.string(),
            workspace_path.string());
    };

    // ── Permission gate wiring ───────────────────────────────────────────────

    // Notify fn: called from the worker thread when a permission is requested.
    core::agent::PermissionGate::get_instance().set_notify_fn([&]() {
        wake_ui();  // wake up the render loop
    });

    // A dialog may wait for hours, and a session is otherwise saved only when
    // its turn ends: save it as the wait begins, so a crash, a kill or a dead
    // battery while nobody answers loses nothing that came before the
    // question. The save runs on the UI thread, like every other one.
    auto save_while_waiting = [&](std::string session_id) {
        static_cast<void>(post_ui_task([&, session_id = std::move(session_id)] {
            const auto runtime = thread_runtimes.find(session_id);
            if (runtime && save_nonempty_thread) save_nonempty_thread(runtime);
        }));
    };

    // A runtime owns its agent. Callbacks stored on the agent must only
    // borrow the runtime for the duration of a call, even on hidden tabs.
    auto make_permission_fn = [&](const ThreadRuntime::Ptr& runtime) {
        return [&, owner = std::weak_ptr{runtime}](
                   std::string_view tool_name, std::string_view args) -> bool {
        const auto runtime = owner.lock();
        if (!runtime) return false;
        bool yolo_enabled = false;
        {
            yolo_enabled = command_line_yolo_enabled
                || runtime->metadata().yolo_enabled;
        }
        if (yolo_enabled) {
            {
                std::lock_guard lock(ui_mutex);
                // Keep YOLO approvals inside the current tool card instead of
                // flooding the system-history stream.
                auto messages = runtime->messages();
                for (auto msg_it = messages->rbegin(); msg_it != messages->rend(); ++msg_it) {
                    if (msg_it->type != MessageType::Assistant || !msg_it->pending) {
                        continue;
                    }

                    bool marked = false;
                    for (auto tool_it = msg_it->tools.rbegin();
                         tool_it != msg_it->tools.rend();
                         ++tool_it) {
                        if (tool_it->name == tool_name
                            && tool_it->args == args
                            && !tool_it->auto_approved) {
                            tool_it->auto_approved = true;
                            marked = true;
                            break;
                        }
                    }
                    if (marked) {
                        break;
                    }
                }
            }
            wake_ui();
            return true;
        }

        // Check session trust rules ("don't ask again for this").
        bool is_allowed = false;
        {
            const auto metadata = runtime->metadata();
            const auto matches = [&](const auto& rules) {
                return std::ranges::any_of(rules, [&](const auto& allow_rule) {
                    return core::permissions::session_allow_rule_matches(
                        allow_rule,
                        tool_name,
                        args);
                });
            };
            is_allowed = matches(startup_session_allow_rules)
                || matches(metadata.permission_rules);
        }
        if (is_allowed) {
            // Auto-approved via session allow-list - no status message needed
            // (tool activity card already shows status progression)
            return true;
        }

        // One permission prompt per session. Other threads keep working; a
        // second tool on this same thread waits for the current prompt.
        // From here the turn waits for the user: the computer may sleep, and
        // the conversation is saved in case the wait outlasts this process.
        const core::power::Waiting waiting;
        auto slot_guard = thread_modals.acquire_permission_slot(runtime->session_id());
        if (!slot_guard) {
            return false;
        }
        save_while_waiting(runtime->session_id());

        // Block this worker thread on a promise resolved by the TUI.
        auto prom = std::make_shared<std::promise<bool>>();
        auto fut  = prom->get_future();

        thread_modals.post_permission(PermissionPrompt{
            .session_id = runtime->session_id(),
            .tool_name = std::string(tool_name),
            // Keep full arguments so the permission panel can parse/render
            // a structured, user-friendly preview instead of truncated JSON.
            .args_preview = std::string(args),
            // The overlay is a fixed-height panel, so it clamps explicitly
            // rather than relying on the model to arrive pre-truncated.
            .diff_preview = clamp_diff_preview(
                build_tool_diff_preview(tool_name, args),
                kPermissionDiffPreviewMaxLines),
            .selected = 0,
            .remember_rule =
                core::permissions::make_session_allow_rule(tool_name, args),
            .allow_label = make_allow_label(tool_name, args),
            .promise = prom,
        });
        wake_ui();
        return fut.get();
        };
    };

    // ── AskUserQuestion callback ─────────────────────────────────────────────
    ask_user_tool->setQuestionCallback([&](core::tools::QuestionRequest request) {
        if (request.session_id.empty()) {
            if (auto current = thread_runtimes.current()) {
                request.session_id = current->session_id();
            }
        }
        auto session = request.session_id;
        thread_modals.post_question(std::move(request));
        save_while_waiting(std::move(session));
        wake_ui();
    });

    auto append_runtime_history = [&](const ThreadRuntime::Ptr& runtime,
                                      const std::string& str) {
        std::lock_guard lock(ui_mutex);
        auto messages = runtime->messages();
        if (messages->empty() || messages->back().type != MessageType::System) {
            append_ui_message(*messages, make_system_message(str));
        } else {
            messages->back().text += str;
        }
        animation_cv.notify_one();
        wake_ui();
    };

    // ── Prompt cache watch ───────────────────────────────────────────────────
    // Cold-cache questions use the same per-thread dialog as AskUserQuestion,
    // and their notes land in the thread's transcript like every other status.
    // The renderer publishes whether the visible composer holds a draft, so a
    // notice never takes the keyboard from someone mid-sentence.
    std::atomic_bool composer_has_draft{false};
    PromptCacheWatch prompt_cache_watch(
        PromptCacheWatch::Dependencies{
            .post_question =
                [&](std::string session_id,
                    core::tools::QuestionItem question,
                    QuestionDialogPromise promise) {
                    thread_modals.post_question(core::tools::QuestionRequest{
                        .id = core::utils::random_uuid_v4(),
                        .questions = {std::move(question)},
                        .session_id = std::move(session_id),
                        .promise = std::move(promise),
                    });
                    wake_ui();
                },
            .withdraw_question =
                [&](std::string_view session_id, const QuestionDialogPromise& promise) {
                    auto withdrawn = thread_modals.withdraw_question(session_id, promise);
                    if (!withdrawn.has_resolution()) {
                        return false;
                    }
                    withdrawn.resolve();
                    wake_ui();
                    return true;
                },
            .countdown_question =
                [&](std::string_view session_id, const QuestionDialogPromise& promise, int seconds) {
                    auto result = thread_modals.countdown_question(session_id, promise, seconds);
                    if (result.has_resolution()) result.resolve();
                    wake_ui();
                },
            .notify =
                [&](const ThreadRuntime::Ptr& runtime, std::string text) {
                    append_runtime_history(runtime, text);
                },
            .settings = [&]() { return prompt_cache_settings.load(); },
            .composer_in_use =
                [&](std::string_view session_id) {
                    const auto visible = thread_runtimes.current();
                    return visible && visible->session_id() == session_id
                        && composer_has_draft.load(std::memory_order_relaxed);
                },
        });

    auto update_ui_message = [&](const ThreadRuntime::Ptr& runtime,
                                 std::string_view message_id,
                                 auto&& updater) {
        {
            std::lock_guard lock(ui_mutex);
            auto messages = runtime->messages();
            auto it = std::ranges::find_if(*messages, [&](const UiMessage& message) {
                return message.id == message_id;
            });
            if (it == messages->end()) {
                return;
            }

            updater(*it);
        }
        animation_cv.notify_one();
        wake_ui();
    };

    auto update_live_assistant_message =
        [&](const ThreadRuntime::Ptr& runtime,
            const std::shared_ptr<LiveAssistantTimeline>& timeline,
            auto&& updater) {
        {
            std::lock_guard lock(ui_mutex);
            if (auto* message = timeline->current(*runtime->messages())) {
                updater(*message);
            }
        }
        animation_cv.notify_one();
        wake_ui();
    };

    enum class EmptyHistory { Save, Skip };
    auto save_runtime_snapshot = [&](ThreadRuntime::Ptr runtime,
                                     EmptyHistory empty = EmptyHistory::Save)
        -> std::future<SaveResult> {
        auto completion_promise = std::make_shared<std::promise<SaveResult>>();
        auto completion_future = completion_promise->get_future();
        if (!runtime) {
            completion_promise->set_value(std::string{"No thread runtime to save."});
            return completion_future;
        }
        auto runtime_agent = runtime->agent();
        // Checking emptiness separately would copy and validate the entire
        // transcript twice on every tab switch.
        auto snap_messages = runtime_agent->get_history();
        if (empty == EmptyHistory::Skip && snap_messages.empty()) {
            completion_promise->set_value(std::nullopt);
            return completion_future;
        }
        // Stamp the live activity-phase duration onto the persisted assistant
        // messages so a resumed session can still render "Thought for Ns"
        // disclosures. The duration lives on the UI message; match it back to
        // the wire message by its reasoning text (both carry the same
        // accumulated chain of thought).
        {
            std::unordered_map<std::string, std::string> elapsed_by_reasoning;
            {
                std::lock_guard lock(ui_mutex);
                for (const auto& m : *runtime->messages()) {
                    if (m.type == MessageType::Assistant && m.finalized
                        && !m.reasoning_elapsed.empty() && !m.reasoning_text.empty()) {
                        elapsed_by_reasoning.emplace(
                            m.reasoning_text,
                            m.reasoning_elapsed);
                    }
                }
            }
            for (auto& m : snap_messages) {
                if (m.role == "assistant" && !m.reasoning_content.empty()) {
                    if (const auto it = elapsed_by_reasoning.find(m.reasoning_content);
                        it != elapsed_by_reasoning.end()) {
                        m.reasoning_elapsed = it->second;
                    }
                }
            }
        }
        const auto snap_mode = runtime_agent->get_mode();
        const auto snap_context = runtime_agent->get_context_summary();
        const auto snap_memory = runtime_agent->session_memory();
        auto snap_prompt = runtime_agent->saved_prompt();
        const auto working_dir = runtime_agent->workspace_snapshot().primary().string();

        if (thread_runtimes.current() == runtime) {
            std::lock_guard lock(ui_mutex);
            sync_runtime_metadata();
        }
        const auto metadata = runtime->metadata();
        auto snap_todos = runtime_agent->get_todos();

        const std::uint64_t generation = runtime->request_save();
        const auto& budget = core::budget::BudgetTracker::get_instance();
        const auto total = budget.session_total(metadata.session_id);
        const double cost = budget.session_cost_usd(metadata.session_id);
        const auto stats = session_stats_registry->snapshot(metadata.session_id);

        runtime->begin_save();
        try {
          std::thread(core::utils::DetachedWorkTracker::track([session_store, runtime, metadata,
                     working_dir,
                     snap_messages = std::move(snap_messages),
                     snap_mode, snap_context, snap_memory,
                     snap_prompt = std::move(snap_prompt),
                     snap_todos = std::move(snap_todos),
                     total, cost, stats,
                     generation,
                     completion_promise]() mutable {
            struct SaveCompletion {
                ThreadRuntime::Ptr runtime;
                ~SaveCompletion() { runtime->finish_save(); }
            } completion{runtime};
            const auto complete = [&](SaveResult result) noexcept {
                try {
                    completion_promise->set_value(std::move(result));
                } catch (...) {
                    // The writer must never let promise bookkeeping escape
                    // its detached thread entry point.
                }
            };
            try {
                // Keep this session exclusive until its detached snapshot completes.
                const auto session_lease = runtime->lease();
                (void)session_lease;

                core::session::SessionData data;
                data.session_id        = metadata.session_id;
                data.name              = metadata.session_name;
                data.created_at        = metadata.created_at;
                data.last_active_at    = core::session::SessionStore::now_iso8601();
                data.working_dir       = working_dir;
                data.provider          = metadata.provider;
                data.model             = metadata.model;
                data.mode              = snap_mode;
                data.context_summary   = snap_context;
                // Moved, not copied: the conversation may hold megabytes.
                data.messages          = std::move(snap_messages);
                data.goal              = metadata.goal;
                data.goal_graph        = metadata.goal_graph;
                data.forks             = metadata.forks;
                data.todos             = std::move(snap_todos);
                data.memory            = snap_memory;
                data.prompt            = std::move(snap_prompt);
                data.stats.prompt_tokens     = total.prompt_tokens;
                data.stats.completion_tokens = total.completion_tokens;
                data.stats.cost_usd          = cost;
                data.stats.turn_count         = stats.turn_count;
                data.stats.tool_calls_total   = stats.tool_calls_total;
                data.stats.tool_calls_success = stats.tool_calls_success;
                data.handoff_summary          = core::session::build_handoff_summary(data);

                std::lock_guard save_lock(runtime->save_mutex());
                if (!runtime->is_latest_save(generation)) {
                    complete(std::nullopt);
                    return;
                }

                std::string error;
                if (session_store->save(data, &error)) {
                    complete(std::nullopt);
                    return;
                }
                const std::string message = error.empty()
                    ? std::string{"unknown save error"}
                    : std::move(error);
                core::logging::warn(
                    "Failed to save session snapshot {}: {}",
                    metadata.session_id,
                    message);
                complete(message);
            } catch (const std::exception& error) {
                const std::string message = std::format(
                    "Session snapshot threw an exception: {}", error.what());
                core::logging::warn(
                    "Failed to save session snapshot {}: {}",
                    metadata.session_id,
                    message);
                complete(message);
            } catch (...) {
                const std::string message =
                    "Session snapshot threw an unknown exception.";
                core::logging::warn(
                    "Failed to save session snapshot {}: {}",
                    metadata.session_id,
                    message);
                complete(message);
            }
          })).detach();
        } catch (const std::exception& error) {
            runtime->finish_save();
            const std::string message = std::format(
                "Could not start session snapshot writer: {}", error.what());
            core::logging::warn(
                "Failed to start session snapshot writer {}: {}",
                metadata.session_id,
                message);
            try {
                completion_promise->set_value(message);
            } catch (...) {
            }
        }
        return completion_future;
    };

    save_nonempty_thread = [&](const ThreadRuntime::Ptr& runtime) {
        save_runtime_snapshot(runtime, EmptyHistory::Skip);
    };

    auto save_session_snapshot = [&]() {
        save_runtime_snapshot(current_runtime);
    };

    // One name per thread: the tab, /threads and /resume all read it. A name
    // another tab has gets " 2", " 3"... Empty restores the automatic name
    // (the project's) and clears the saved one.
    auto rename_thread = [&](const std::string& target_id, std::string_view requested)
        -> core::commands::CommandOperationResult {
        const auto runtime = thread_runtimes.find(target_id);
        if (!runtime) {
            return {.ok = false,
                    .message = std::format("Thread {} is no longer open.", target_id)};
        }
        const std::string wanted{trim_ascii(requested)};
        if (wanted.empty()) {
            runtime->mutate_metadata([](ThreadRuntimeMetadata& metadata) {
                metadata.auto_thread_name = true;
                metadata.session_name.clear();
            });
            thread_runtimes.retitle_auto_named_thread(
                target_id,
                project_base_name_for(runtime->agent()->workspace_snapshot().primary()));
        } else {
            const std::string name = allocate_thread_name(wanted, target_id);
            runtime->mutate_metadata([&](ThreadRuntimeMetadata& metadata) {
                metadata.thread_name = name;
                metadata.auto_thread_name = false;
                metadata.session_name = name;
            });
        }
        const auto metadata = runtime->metadata();
        if (runtime == current_runtime) {
            std::lock_guard lock(ui_mutex);
            session_name = metadata.session_name;
        }
        save_runtime_snapshot(runtime);
        if (wanted.empty()) {
            return {.ok = true, .message = std::format(
                "Name cleared: the thread is called '{}' again.", metadata.thread_name)};
        }
        const auto taken_note = metadata.thread_name == wanted
            ? std::string{}
            : std::format(" ('{}' is another tab's name)", wanted);
        return {.ok = true, .message = std::format(
            "Thread renamed to '{}'{}. Resume it later with /resume {} or filo -r {}.",
            metadata.thread_name, taken_note, metadata.thread_name, metadata.thread_name)};
    };

    // The in-place editor on a tab, opened by a double-click, an Option-click,
    // the tab menu or /rename.
    auto begin_thread_tab_rename = [&](const std::string& target_id) {
        const auto runtime = thread_runtimes.find(target_id);
        if (!runtime) return;
        thread_tab_menu.active = false;
        thread_tab_rename = ThreadTabRename{
            .session_id = target_id,
            .edit = begin_inline_edit(runtime->metadata().thread_name),
        };
        wake_ui();
    };
    // Enter, or a click elsewhere. An untouched name stays as it was, so an
    // automatic name keeps following its project.
    auto commit_thread_tab_rename = [&]() {
        if (!thread_tab_rename) return;
        const auto pending = std::move(*thread_tab_rename);
        thread_tab_rename.reset();
        wake_ui();
        const auto runtime = thread_runtimes.find(pending.session_id);
        if (runtime && runtime->metadata().thread_name == trim_ascii(pending.edit.text)) return;
        const auto result = rename_thread(pending.session_id, pending.edit.text);
        if (!result.ok) {
            append_history(std::format("\n\xe2\x9c\x97  {}\n", result.message));
            return;
        }
        renamed_thread_tab = pending.session_id;
        renamed_thread_tab_until = std::chrono::steady_clock::now() + std::chrono::milliseconds(700);
    };

    // Attach the interface's approval channel to the policies. Until this
    // happens every request that needs a decision is denied, so a headless
    // session and a session whose interface never came up behave the same.
    if (!opts.policies.empty()) {
        auto channel = std::make_shared<PromptApprovalChannel>(
            thread_modals,
            [&] { wake_ui(); },
            [&](std::string_view session_id) {
                return thread_runtimes.find(session_id) != nullptr;
            });
        for (const auto& policy : opts.policies) {
            policy->attach_approval_channel(channel);
        }
    }

    configure_runtime_agent = [&](const ThreadRuntime::Ptr& runtime) {
        runtime->agent()->set_permission_fn(make_permission_fn(runtime));
        runtime->agent()->set_loop_break_fn([&, owner = std::weak_ptr{runtime}](int rounds) {
            const auto runtime = owner.lock();
            if (!runtime) return;
            append_runtime_history(runtime, std::format(
                "\n\xe2\x9a\xa0  Agent paused after {} consecutive tool failures"
                " \xe2\x80\x94 provide guidance or /clear to start fresh.\n",
                rounds));
        });
        configure_runtime_efficiency(runtime);
    };
    configure_runtime_agent(current_runtime);

    // Archive the current conversation (if any) and open a blank thread.
    // Agentty-compatible: Ctrl+N / /new. Distinct from /clear which also
    // resets history but does not guarantee a durable snapshot first.
    auto start_new_thread = [&]() -> std::optional<std::string> {
        const bool has_history = !agent->get_history().empty();
        const std::string next_thread_name = allocate_project_thread_name();
        const std::string previous_title = thread_display_label(current_runtime);

        const std::string new_session_id = core::session::SessionStore::generate_id();
        const std::string new_created_at = core::session::SessionStore::now_iso8601();
        core::session::SessionData fresh;
        fresh.session_id = new_session_id;
        fresh.created_at = new_created_at;
        fresh.provider = active_provider_name;
        fresh.model = active_model_name;
        fresh.mode = agent->get_mode();
        auto next_lease = session_leases.reserve(fresh);
        if (!next_lease) {
            return std::format("Could not start a new thread: {}", next_lease.error());
        }

        auto next_agent = make_thread_agent(fresh);
        if (!next_agent) {
            return std::format("Could not start a new thread: {}", next_agent.error());
        }

        auto next_messages = std::make_shared<std::vector<UiMessage>>();
        std::string notice = "New thread started.";
        if (has_history) {
            notice = std::format(
                "Saved previous thread ({}) and started a new one. "
                "Use /threads to switch threads.",
                previous_title);
        }
        append_ui_message(*next_messages, make_system_message(
            std::format("\n»  {}\n", notice)));
        if (const auto message = startup_history_message(); !message.empty()) {
            append_ui_message(*next_messages, make_system_message(message));
        }

        next_lease->commit();
        auto next_runtime = std::make_shared<ThreadRuntime>(
            ThreadRuntimeMetadata{
                .session_id = new_session_id,
                .thread_name = next_thread_name,
                .auto_thread_name = true,
                .session_name = {},
                .created_at = new_created_at,
                .file_path = session_store->compute_path(fresh).string(),
                .provider = active_provider_name,
                .model = active_model_name,
                .model_selection = ModelSelectionSnapshot{
                    .mode = model_selection_mode,
                    .manual_provider_name = manual_provider_name,
                    .manual_model_name = manual_model_name,
                    .router_policy = active_router_policy,
                },
                .recent_model_selections = recent_model_selections,
                .yolo_enabled = startup_yolo_enabled,
                .permission_rules = {},
                .goal = std::nullopt,
                .goal_graph = std::nullopt,
            },
            *next_agent,
            std::move(next_messages),
            session_leases.retain(new_session_id));
        if (!thread_runtimes.insert(next_runtime)) {
            return std::string("Could not register the new thread runtime.");
        }
        configure_runtime_agent(next_runtime);

        sync_runtime_metadata();
        if (has_history) {
            save_session_snapshot();
        }

        {
            std::lock_guard lock(ui_mutex);
            adopt_thread_composer(current_runtime, next_runtime);
            current_runtime = next_runtime;
            agent = next_runtime->agent();
            llm_provider = agent->get_provider();
            session_effort_value = agent->get_effort_level();
            router_provider = std::dynamic_pointer_cast<
                core::llm::providers::RouterProvider>(llm_provider);
            selected_messages = next_runtime->messages();
            // Review state is on the runtime, not the visible page. Closing
            // the popover is the only visible-thread chrome to reset.
            review_details_panel_active = false;
            session_picker_state = {};
            goal_manager.clear();
            goal_engine.reset();
            pending_goal_graph_snapshot.clear();
            session_id = new_session_id;
            session_name.clear();
            session_created_at = new_created_at;
            session_file_path = session_store->compute_path(fresh).string();
        }

        static_cast<void>(thread_runtimes.select(new_session_id));
        read_quota_once(agent->get_provider());
        reset_history_view();
        animation_cv.notify_one();
        core::budget::BudgetTracker::get_instance().reset_session(new_session_id);
        wake_ui();
        return std::nullopt;
    };

    auto thread_has_active_work = [&](const ThreadRuntime::Ptr& runtime) {
        if (!runtime) {
            return false;
        }
        const std::string target_session_id = runtime->session_id();
        const bool has_active_shell = std::ranges::any_of(
            tool_manager.shell_sessions()->active_commands(),
            [&](const auto& command) {
                return core::context::shell_belongs_to_session(
                    command.session_id, target_session_id);
            });
        return runtime->turn_active()
            || runtime->review_active()
            || runtime->queued_turn_count() > 0
            || runtime->workers_in_flight() > 0
            || has_active_shell
            || (direct_shell_state
                && direct_shell_state->has_active_for(target_session_id));
    };

    // Archive and release one live runtime without deleting its saved
    // session. The last remaining thread cannot be closed (that is quit).
    // Closing the queue head promotes the next living thread to primary.
    auto close_thread = [&](std::string_view target_session_id)
        -> std::optional<std::string> {
        const std::string target{target_session_id};
        auto runtime = thread_runtimes.find(target);
        if (!runtime) {
            return std::format(
                "Active thread {} is no longer available.", target);
        }
        if (thread_runtimes.size() <= 1) {
            return "The last thread cannot be closed.";
        }
        if (thread_has_active_work(runtime)) {
            return "Stop the thread's active work before closing it.";
        }
        ThreadRuntime::Ptr next;
        if (runtime == thread_runtimes.current()) {
            next = thread_runtimes.successor(target);
            if (!next) {
                return "No other thread is available.";
            }
        }

        // Archive once before switching. The successor is already live and
        // leased, so neither history needs another snapshot for the switch.
        if (auto error = save_runtime_snapshot(runtime, EmptyHistory::Skip).get()) {
            return std::format("Could not archive thread {}: {}",
                               thread_display_label(runtime), *error);
        }
        if (next) show_thread(next);
        // Older superseded saves may still be winding down. Do not release
        // their runtime/lease until every writer has passed its completion
        // guard.
        runtime->wait_until_saved();
        if (!thread_runtimes.erase(target)) {
            return "The thread became active while it was being closed.";
        }
        prompt_history.forget_session(target);

        prompt_cache_watch.forget(target);
        auto dismissed_overlay = thread_modals.erase_session(target);
        if (dismissed_overlay.has_resolution()) {
            dismissed_overlay.resolve();
        }

        runtime->set_lease(nullptr);
        session_leases.release(target);
        if (const auto policy = core::policy::active_policy()) {
            policy->grants()->revoke_session(target);
        }
        core::tools::ToolManager::get_instance().clear_session_state(target);
        direct_shell_state->clear_session_state(target);
        session_stats_registry->reset(target);
        core::budget::BudgetTracker::get_instance().reset_session(target);
        return std::nullopt;
    };

    // ── Finished fork tabs ───────────────────────────────────────────────────
    // Each fork the model starts opens a tab; once the fork delivered and its
    // tab sat untouched for the configured delay, the tab closes by itself.
    ForkTabSweeper fork_tab_sweeper(thread_runtimes, ForkTabSweeper::Port{
        .delay = [&] { return fork_tab_close_delay(config.fork_tab_auto_close); },
        .busy =
            [&](const ThreadRuntime::Ptr& runtime) {
                return thread_has_active_work(runtime)
                    || thread_modals.waiting(runtime->session_id())
                    || !runtime->prompt_draft().text.empty();
            },
        .close = [&](std::string_view id) { return close_thread(id); },
        .notify =
            [&](const ThreadRuntime::Ptr& runtime, std::string line) {
                append_runtime_history(runtime, line);
            },
        .repaint = [&] { wake_ui(); },
        .post = [&](std::function<void()> task) { return post_ui_task(std::move(task)); },
    });
    fork_tab_sweeper.start();

    // Ctrl+D on an empty prompt closes the visible tab, like a terminal.
    // The last remaining thread is quit, not close. Closing the queue head
    // promotes the successor, which then owns saved model defaults.
    auto close_current_thread = [&]() -> std::optional<std::string> {
        auto closing_runtime = thread_runtimes.current();
        if (!closing_runtime) {
            return "No thread is currently selected.";
        }
        return close_thread(closing_runtime->session_id());
    };

    auto latest_completed_assistant_output = [&]() {
        std::lock_guard lock(ui_mutex);
        return latest_completed_assistant_source(*selected_messages);
    };

    auto open_code_blocks = [&](std::optional<std::size_t> one_based_block)
        -> core::commands::CommandOperationResult {
        if (current_runtime->turn_active()) {
            return {.ok = false, .message = "Stop the active turn before running response code."};
        }
        const std::string response = latest_completed_assistant_output();
        if (response.empty()) {
            return {.ok = false, .message = "There is no completed assistant response to inspect."};
        }

        auto opened = code_block_runner.open(response, one_based_block);
        if (!opened) {
            return {.ok = false, .message = std::move(opened.error())};
        }
        wake_ui();
        return {.ok = true, .message = {}};
    };

    // ── Diff comparer ────────────────────────────────────────────────────────
    // What the comparison being opened needs once it settles. UI thread only:
    // it is set when a comparison opens and consumed when that comparison
    // settles, and only one comparison runs at a time.
    struct PendingComparison {
        /// The conversation that opened it; its draft gets the comments.
        ThreadRuntime::Ptr runtime;
        /// The turn it belongs to. A turn that is gone means the conversation
        /// moved on while the comparer was open, and the answer is stale.
        std::string turn_id;
        /// Comments belong to the comparison they were made in, as in Lampo's
        /// own chat. Comments on the whole conversation have no turn to keep them.
        bool keeps_comments = false;
        /// The turn's comments the comparer was shown.
        std::vector<core::review::Annotation> shown;
    };
    std::optional<PendingComparison> pending_comparison;

    // Applies what a comparison produced once it settled: review comments join
    // the draft of the conversation that opened it (never sent on their own),
    // and success stays silent. Omissions are reported when the review opens,
    // before a detached comparer can hold the session until its window closes.
    auto apply_comparer_outcome = [&](const viewer::ViewerOutcome& outcome) {
        auto pending = std::exchange(pending_comparison, std::nullopt);
        if (!pending) return;
        auto runtime = pending->runtime;
        std::string comments = outcome.comments;
        if (outcome.annotations) {
            // The turn as the transcript holds it; it is gone when the
            // conversation moved on while the comparer was open.
            const auto with_turn = [&](auto&& use) {
                std::lock_guard lock(ui_mutex);
                auto& messages = *runtime->messages();
                const auto turn = std::ranges::find_if(messages, [&](const UiMessage& message) {
                    return message.turn_changes.id == pending->turn_id;
                });
                return use(turn == messages.end() ? nullptr : &turn->turn_changes);
            };
            std::vector<core::review::Annotation> held;
            const bool current = pending->turn_id.empty() || with_turn([&](auto* turn) {
                if (turn && pending->keeps_comments) held = turn->annotations;
                return turn != nullptr;
            });
            if (!current) return;
            // Each comment reaches the prompt once, in the turn it was added.
            auto review = core::review::merge_review(held, pending->shown, *outcome.annotations);
            comments += core::review::render_annotation_prompt(review.added);
            if (pending->keeps_comments
                && runtime->agent()->set_turn_annotations(pending->turn_id, review.kept)) {
                with_turn([&](auto* turn) {
                    if (turn) turn->annotations = std::move(review.kept);
                    return true;
                });
                save_runtime_snapshot(runtime);
            }
        }
        if (!comments.empty()) {
            comments = normalize_newlines(comments);
            const auto append = [&](std::string& text, int& cursor) {
                if (text.empty()) comments.erase(0, comments.find_first_not_of('\n'));
                else if (text.back() != '\n' && comments.front() != '\n') text += '\n';
                text += comments;
                cursor = static_cast<int>(text.size());
            };
            if (thread_runtimes.current() == runtime) {
                append(input_text, input_cursor_position);
            } else {
                auto draft = runtime->prompt_draft();
                append(draft.text, draft.cursor);
                runtime->set_prompt_draft(std::move(draft));
            }
        }
        const auto notice = [&](std::string text) {
            std::lock_guard lock(ui_mutex);
            append_ui_message(*runtime->messages(), make_system_message(std::move(text)));
        };
        if (outcome.notice.has_value()) {
            notice(std::format(
                "\n{}  {}\n",
                outcome.notice->success ? "✓" : "✗",
                outcome.notice->message));
        }
        wake_ui();
    };

    // Hands one comparison to the configured backend. Terminal backends answer
    // inline; a detached one publishes through take_outcome() once the other
    // application has answered. `message_index` locates the turn in the
    // transcript, for the built-in comparer to scroll to.
    auto open_comparison = [&](TurnComparison comparison,
                               std::optional<std::size_t> message_index) {
        if (diff_comparer.busy()) return;
        if (diff_comparer_is_external) {
            if (const auto omissions = comparison_omissions(comparison); !omissions.empty()) {
                append_history(std::format("\nℹ  {}\n", omissions));
            }
        }
        pending_comparison = PendingComparison{
            .runtime = current_runtime,
            .turn_id = comparison.turn_id,
            .keeps_comments = !comparison.whole_conversation && !comparison.turn_id.empty(),
            .shown = comparison.annotations,
        };
        if (const auto outcome = diff_comparer.open(
                config.diff_comparer, comparison.patch, comparison.annotations)) {
            if (outcome->inline_view) {
                // The transcript is the configured comparer, so opening it means
                // revealing what it already holds, where it holds it.
                reveal_transcript_changes(comparison.disclosure_keys, message_index);
            }
            apply_comparer_outcome(*outcome);
            return;
        }
        wake_ui();  // Draw the overlay while the detached session runs.
    };

    // Ctrl+X and /changes: the most recent turn that changed files. When that is
    // not the latest turn the user is told so, or old changes would pass for
    // what the model just did.
    auto open_latest_changes = [&]() -> core::commands::CommandOperationResult {
        const bool turn_running = current_runtime->turn_active();
        std::optional<TurnComparison> comparison;
        TurnWithChanges latest;
        {
            std::lock_guard lock(ui_mutex);
            latest = latest_turn_with_changes(*selected_messages);
            if (latest.message != nullptr) {
                comparison = turn_comparison(*latest.message);
            }
        }
        if (latest.message == nullptr) {
            return {.ok = false,
                    .message = turn_running
                        ? "The current turn is still running, and no earlier turn changed files."
                        : "No turn in this conversation has changed files yet."};
        }
        if (latest.superseded) {
            append_history(turn_running
                ? "\nℹ  The current turn is still running; showing the latest finished "
                  "turn that changed files.\n"
                : "\nℹ  The latest turn changed no files; showing the most recent turn "
                  "that did.\n");
        }
        if (!comparison.has_value()) {
            return {.ok = false,
                    .message = "That turn changed files, but none of them has a diff to show "
                               "(binary, too large or over the diff budget)."};
        }
        open_comparison(std::move(*comparison), latest.index);
        return {.ok = true, .message = {}};
    };

    // Ctrl+Shift+X and /changes all: every turn netted into one diff per file,
    // from the workspace as the conversation found it to the workspace now.
    // The turns are copied out first, so the files are read and diffed without
    // holding the UI lock.
    auto open_conversation_changes = [&]() -> core::commands::CommandOperationResult {
        // A running turn has edited files it has not reported yet, so they
        // would compare as changed outside the conversation.
        if (current_runtime->turn_active()) {
            return {.ok = false,
                    .message = "The current turn is still running; open the conversation's "
                               "changes once it finishes."};
        }
        ConversationTurns source;
        {
            std::lock_guard lock(ui_mutex);
            source = conversation_turns(*selected_messages);
        }
        auto comparison = conversation_comparison(
            source, agent->workspace_snapshot().primary());
        if (!comparison) {
            return {.ok = false, .message = std::move(comparison.error())};
        }
        open_comparison(std::move(*comparison), source.first_index);
        return {.ok = true, .message = {}};
    };

    // A link to a local file opens it in the document pane; relative paths
    // are the workspace's. Any other link goes to the browser.
    const auto open_document = [&](const DocumentTarget& target) {
        const auto base = agent ? agent->session_context_snapshot().workspace_view().primary()
                                : agent_session_context.workspace_view().primary();
        document_pane.show(resolve_document_target(target, base));
        document_pane_open.store(true, std::memory_order_relaxed);
        wake_ui();
    };
    // open_document, the agent's way to show a file: only the conversation on
    // screen may, and it takes nothing from the user (show_for_agent). The
    // call waits for the UI thread, so the model learns what the user sees.
    open_document_tool->set_opener([&](const core::tools::DocumentRequest& request) {
        using core::tools::DocumentDisplay;
        auto answer = std::make_shared<std::promise<DocumentDisplay>>();
        auto display = answer->get_future();
        // The task and a timed-out caller race to claim the request: a task
        // that loses must not show a pane the model was told is unavailable.
        auto claimed = std::make_shared<std::atomic<bool>>(false);
        const bool posted = post_ui_task([&, answer, claimed, request] {
            if (claimed->exchange(true)) {
                return;
            }
            const auto visible = thread_runtimes.current();
            if (!visible || visible->session_id() != request.session_id) {
                answer->set_value(DocumentDisplay::elsewhere);
                return;
            }
            const bool can_split = document_pane_split_width(Terminal::Size().dimx).has_value();
            const auto placement = document_pane.show_for_agent(
                DocumentTarget{.path = request.path, .line = request.line}, can_split);
            document_pane_open.store(document_pane.open, std::memory_order_relaxed);
            wake_ui();
            using Placement = DocumentPaneState::Placement;
            answer->set_value(placement == Placement::front    ? DocumentDisplay::shown
                              : placement == Placement::behind ? DocumentDisplay::behind
                                                               : DocumentDisplay::hidden);
        });
        if (!posted) {
            return DocumentDisplay::unavailable;
        }
        if (display.wait_for(std::chrono::seconds(5)) != std::future_status::ready
            && !claimed->exchange(true)) {
            return DocumentDisplay::unavailable;
        }
        try {
            return display.get();
        } catch (const std::future_error&) {
            return DocumentDisplay::unavailable;  // The UI dropped the task on exit.
        }
    });
    const auto open_link = [&](std::string_view href) {
        if (const auto target = parse_document_link(href)) {
            open_document(*target);
        } else {
            core::auth::open_browser(href);
        }
    };
    // /open [path[:line]]: a file in the pane, or the pane as it was left.
    const auto open_document_command = [&](std::string_view argument)
        -> core::commands::CommandOperationResult {
        if (argument.empty()) {
            if (document_pane.reader.empty()) {
                return {.message = "Usage: /open <path>[:line]. Clicking a file link opens one too."};
            }
            document_pane.open = true;
            document_pane.focused = true;
            document_pane_open.store(true, std::memory_order_relaxed);
            wake_ui();
            return {.ok = true};
        }
        const auto target = parse_document_link(argument);
        if (!target) return {.message = std::format("'{}' is not a file path.", argument)};
        open_document(*target);
        return {.ok = true};
    };

    auto open_changes = [&](core::commands::ChangesScope scope) {
        return scope == core::commands::ChangesScope::Conversation
            ? open_conversation_changes()
            : open_latest_changes();
    };

    // /revert: put back the files the most recent turn changed. The revert
    // plans every file before writing any, so a turn whose files have moved on
    // is refused whole rather than half undone. The conversation is left alone:
    // /rewind owns that, and a revert that also rewrote history would hide the
    // turn whose work it just undid.
    auto revert_latest_turn_files = [&]() -> core::commands::CommandOperationResult {
        if (current_runtime->turn_active()) {
            return {.ok = false,
                    .message = "Stop the active turn before reverting its files."};
        }
        core::changes::TurnChanges changes;
        std::string message_id;
        {
            std::lock_guard lock(ui_mutex);
            const auto latest = latest_turn_with_changes(*selected_messages);
            if (latest.message == nullptr) {
                return {.ok = false,
                        .message = "No turn in this conversation has changed files yet."};
            }
            if (latest.message->turn_changes.reverted) {
                return {.ok = false,
                        .message = "That turn's changes were already reverted."};
            }
            changes = latest.message->turn_changes;
            message_id = latest.message->id;
        }

        const auto result = core::changes::revert_turn(
            changes, agent->workspace_snapshot().primary(), *tool_manager.mutation_gate(),
            [&](std::span<const std::filesystem::path>) {
                return tool_manager.shell_sessions()->quiesce_session(session_id)
                    && direct_shell_state->quiesce_session(session_id);
            });
        if (!result.reverted()) {
            return {.ok = false, .message = describe_revert(result)};
        }

        // The summary stays — it is still what the turn did — and now says the
        // workspace no longer matches it, in this transcript and on resume.
        agent->mark_latest_turn_changes_reverted();
        {
            std::lock_guard lock(ui_mutex);
            for (auto& message : *selected_messages) {
                if (message.id == message_id) {
                    message.turn_changes.reverted = true;
                    break;
                }
            }
        }
        save_runtime_snapshot(current_runtime);
        wake_ui();
        // A revert can only cover what the summary recorded, and the summary
        // said what it could not. Repeating that here is what keeps a clean
        // looking tree from passing for a complete one.
        std::string message = describe_revert(result);
        if (const auto omissions = revert_omissions(changes); !omissions.empty()) {
            message += " " + omissions;
        }
        return {.ok = true, .message = std::move(message)};
    };

    // The per-file affordance in a turn's change box: one file, one comparison.
    auto open_file_change = [&](std::string_view key) {
        const auto ref = parse_turn_file_change_open_key(key);
        if (!ref.has_value()) {
            return;
        }
        if (ref->action == FileChangeAction::view) {
            // The file as it is now; a path the row shows relative is the
            // workspace's.
            open_document(DocumentTarget{.path = ref->path});
            return;
        }

        std::optional<TurnComparison> comparison;
        std::optional<std::size_t> message_index;
        {
            std::lock_guard lock(ui_mutex);
            const auto& messages = *selected_messages;
            const auto turn = std::ranges::find_if(
                messages,
                [&ref](const UiMessage& message) { return message.id == ref->message_id; });
            if (turn != messages.end()) {
                comparison = turn_comparison(*turn, ref->path);
                message_index = static_cast<std::size_t>(turn - messages.begin());
            }
        }
        if (!comparison.has_value()) {
            append_history(std::format("\n✗  '{}' has no diff to show.\n", ref->path));
            wake_ui();
            return;
        }
        open_comparison(std::move(*comparison), message_index);
    };

    auto open_rewind_menu = [&]() -> bool {
        if (current_runtime->turn_active()) {
            append_history("\nℹ  Stop the active turn before rewinding.\n");
            return true;
        }

        const auto history = agent->get_history();
        std::lock_guard lock(ui_mutex);
        const bool opened = open_rewind_picker(rewind_picker_state, history);
        wake_ui();
        return opened;
    };

    // The rewind core shared by the picker and prompt editing: branch the
    // session, then truncate the agent history and the visible transcript to
    // just before the target prompt. What happens next is the caller's: the
    // picker loads the prompt into the composer, an edit resends it.
    auto rewind_conversation_to = [&](const RewindPickerOption& target)
        -> std::expected<SessionBranchIds, std::string> {
        auto history = agent->get_history();
        if (target.history_index >= history.size()
            || history[target.history_index].role != "user") {
            return std::unexpected("The selected rewind point is no longer available.");
        }
        history.resize(target.history_index);
        const auto mode = agent->get_mode();
        auto branch = branch_session(history, {});
        if (!branch) return std::unexpected(branch.error());
        agent->load_history(std::move(history), {}, mode,
                            core::agent::Agent::HistoryLoad::Rewind);
        {
            std::lock_guard lock(ui_mutex);
            (void)truncate_ui_before_user_turn(*selected_messages, target.user_ordinal);
        }
        return branch;
    };

    auto rewind_to_message = [&](const RewindPickerOption& target) {
        if (current_runtime->turn_active()) {
            append_history("\nℹ  Stop the active turn before rewinding.\n");
            return;
        }

        bool ui_target_exists = false;
        {
            std::lock_guard lock(ui_mutex);
            const auto user_count = std::ranges::count_if(
                *selected_messages,
                [](const UiMessage& message) { return message.type == MessageType::User; });
            ui_target_exists = target.user_ordinal < static_cast<std::size_t>(user_count);
        }
        if (!ui_target_exists) {
            append_history("\n✗  The selected rewind point is not present in the visible conversation.\n");
            return;
        }

        const auto branch = rewind_conversation_to(target);
        if (!branch) {
            append_history(std::format("\n✗  {}\n", branch.error()));
            return;
        }
        {
            std::lock_guard lock(ui_mutex);
            input_text = target.prompt;
            input_cursor_position = static_cast<int>(input_text.size());
        }
        reset_history_view();
        append_history(std::format(
            "\n↶  Rewound into session {}. The selected prompt is ready to edit; "
            "the original remains in session {}.\n",
            branch->second,
            branch->first));
    };

    auto list_todos = [&]() {
        return agent->get_todos();
    };

    auto add_todo = [&](std::string_view text) -> core::commands::CommandOperationResult {
        const std::string trimmed_text = std::string(trim_ascii(text));
        if (trimmed_text.empty()) {
            return {.ok = false, .message = "Todo text cannot be empty."};
        }

        auto added = agent->add_todo(trimmed_text);
        if (!added.has_value()) return {.ok = false, .message = added.error()};
        save_session_snapshot();
        return {.ok = true, .message = std::format("Added todo {{{}}}.", added->id)};
    };

    auto set_todo_completed = [&](std::string_view selector, bool completed)
        -> core::commands::CommandOperationResult {
        auto updated = agent->set_todo_status(
            selector,
            completed ? core::session::TodoStatus::Completed
                      : core::session::TodoStatus::Pending);
        if (!updated.has_value()) return {.ok = false, .message = updated.error()};
        const auto todo_label = updated->id.empty()
            ? updated->text
            : std::format("{{{}}}", updated->id);
        save_session_snapshot();
        return {
            .ok = true,
            .message = completed
                ? std::format("Marked todo {} complete.", todo_label)
                : std::format("Reopened todo {}.", todo_label),
        };
    };

    auto remove_todo = [&](std::string_view selector) -> core::commands::CommandOperationResult {
        auto removed = agent->remove_todo(selector);
        if (!removed.has_value()) return {.ok = false, .message = removed.error()};
        const auto todo_label = removed->id.empty()
            ? removed->text
            : std::format("{{{}}}", removed->id);
        save_session_snapshot();
        return {.ok = true, .message = std::format("Removed todo {}.", todo_label)};
    };

    auto clear_completed_todos = [&]() -> core::commands::CommandOperationResult {
        const auto removed = agent->clear_completed_todos();
        save_session_snapshot();
        return {
            .ok = true,
            .message = removed == 0
                ? "No completed todos to clear."
                : std::format("Cleared {} completed todo(s).", removed),
        };
    };

    auto current_goal = [&]() -> std::optional<core::session::SessionGoal> {
        std::lock_guard lock(ui_mutex);
        return goal_manager.current();
    };

    auto set_goal = [&](std::string_view objective) -> core::commands::CommandOperationResult {
        core::session::SessionGoal updated;
        {
            std::lock_guard lock(ui_mutex);
            auto maybe_goal = goal_manager.set(objective);
            if (!maybe_goal.has_value()) {
                return {.ok = false, .message = "Goal objective cannot be empty."};
            }
            updated = *maybe_goal;
        }
        agent->set_session_goal(updated);
        save_session_snapshot();
        return {.ok = true, .message = "Goal set."};
    };

    auto set_goal_status = [&](std::string_view raw_status,
                               std::string_view note) -> core::commands::CommandOperationResult {
        const std::string status = to_lower_ascii(std::string(trim_ascii(raw_status)));
        if (status != "active" && status != "blocked" && status != "complete") {
            return {.ok = false, .message = "Unknown goal status."};
        }
        const auto goal_status = core::session::goal_status_from_string(status);

        core::session::SessionGoal updated;
        {
            std::lock_guard lock(ui_mutex);
            auto maybe_goal = goal_manager.set_status(goal_status, note);
            if (!maybe_goal.has_value()) {
                return {.ok = false, .message = "No goal is set."};
            }
            updated = *maybe_goal;
        }
        agent->set_session_goal(core::session::is_active(updated.status)
            ? std::optional<core::session::SessionGoal>{updated}
            : std::nullopt);
        save_session_snapshot();
        if (status == "complete") {
            return {.ok = true, .message = "Goal marked complete."};
        }
        if (status == "blocked") {
            return {.ok = true, .message = "Goal marked blocked."};
        }
        return {.ok = true, .message = "Goal resumed."};
    };

    auto clear_goal = [&]() -> core::commands::CommandOperationResult {
        {
            std::lock_guard lock(ui_mutex);
            if (!goal_manager.has_goal()) {
                return {.ok = true, .message = "No goal to clear."};
            }
            goal_manager.clear();
        }
        agent->set_session_goal(std::nullopt);
        if (goal_engine) {
            goal_engine->clear();
        }
        save_session_snapshot();
        return {.ok = true, .message = "Goal cleared."};
    };

    // Lazily builds (and rehydrates) the session's goal-graph engine. The
    // engine only needs the agent and a transcript sink, so it is constructed
    // from a minimal context rather than the full command context.
    auto goal_engine_accessor = [&]() -> std::shared_ptr<void> {
        std::shared_ptr<core::goal::GoalEngine> engine;
        bool created = false;
        {
            std::lock_guard lock(ui_mutex);
            if (!goal_engine) {
                core::commands::CommandContext engine_ctx;
                engine_ctx.agent = agent;
                engine_ctx.append_history_fn = append_history;
                goal_engine = core::commands::GoalExecutor::make_engine(engine_ctx);

                if (!pending_goal_graph_snapshot.empty()) {
                    if (const auto restored =
                            goal_engine->restore_snapshot(pending_goal_graph_snapshot);
                        !restored.has_value()) {
                        core::logging::warn("Failed to restore goal graph: {}", restored.error());
                    }
                    pending_goal_graph_snapshot.clear();
                }
                created = true;
            }
            engine = goal_engine;
        }

        // Publish the graph into the agent's system prompt so a work turn sees
        // the objective and frontier, not just its own directive. Done outside
        // ui_mutex: this takes the agent's history lock, and the agent takes
        // ui_mutex from its streaming callbacks. The capture is weak because
        // the engine's hooks already hold a strong reference to the agent.
        if (created) {
            agent->set_goal_graph_context_fn(
                [weak = std::weak_ptr<core::goal::GoalEngine>(engine)] {
                    const auto live = weak.lock();
                    return live ? live->prompt_context() : std::string{};
                });
        }
        return engine;
    };

    auto current_memory_store = [memory_system, &agent]() {
        return memory_system->semantic(agent->session_context_snapshot());
    };
    auto memory_state = [current_memory_store]() {
        return current_memory_store().load();
    };

    auto memory_thread_policy = [&agent]() {
        return agent->memory_thread_policy();
    };

    auto set_memory_thread_policy =
        [&agent](core::memory::MemoryThreadPolicy policy)
            -> core::commands::CommandOperationResult {
        agent->set_memory_thread_policy(policy);
        return {.ok = true, .message = "Thread memory policy updated."};
    };

    auto run_memory_review = [&agent, append_history]() -> core::commands::CommandOperationResult {
        agent->run_memory_review_async([append_history](std::string message) {
            if (!message.empty()) {
                append_history("\n[" + message + "]\n");
            }
        });
        return {.ok = true, .message = "Memory background review queued."};
    };

    // Background memory checks report after their turn ended, possibly while
    // Filo is closing: every report goes through this gate, closed at shutdown
    // once maintenance has stopped (or stopped waiting), so none reaches the
    // composition root after it is torn down.
    struct MaintenanceReports {
        std::mutex mutex;
        bool open = true;
    };
    auto maintenance_reports = std::make_shared<MaintenanceReports>();
    auto report_maintenance = [maintenance_reports, &append_history](const std::string& message) {
        std::lock_guard lock(maintenance_reports->mutex);
        if (maintenance_reports->open && !message.empty()) append_history(message);
    };

    auto run_memory_maintenance = [&agent, report_maintenance]() -> core::commands::CommandOperationResult {
        agent->run_memory_maintenance_async(true, [report_maintenance](std::string message) {
            report_maintenance("\n[" + message + "]\n");
        });
        return {.ok = true, .message = "Memory maintenance started in the background."};
    };

    auto set_memory_settings =
        [memory_system](core::memory::MemorySettings settings)
            -> core::commands::CommandOperationResult {
        std::string error;
        if (!memory_system->semantic().save_settings(settings, &error)) {
            return {.ok = false, .message = error};
        }
        if (!settings.enabled) {
            return {.ok = true, .message = "Memory disabled."};
        }
        if (settings.auto_capture || settings.background_review) {
            return {.ok = true, .message = "Memory and automatic capture enabled."};
        }
        return {.ok = true, .message = "Memory context enabled."};
    };

    auto add_memory = [current_memory_store](std::string_view content)
        -> core::commands::CommandOperationResult {
        auto result = current_memory_store().remember(content, "project", {}, "manual");
        return {.ok = result.ok, .message = result.message};
    };

    auto forget_memory = [current_memory_store](std::string_view selector)
        -> core::commands::CommandOperationResult {
        auto result = current_memory_store().forget(selector);
        return {.ok = result.ok, .message = result.message};
    };

    auto clean_memory = [current_memory_store]() -> core::commands::CommandOperationResult {
        auto result = current_memory_store().clean();
        return {.ok = result.ok, .message = result.message};
    };

    auto clear_memory = [current_memory_store]() -> core::commands::CommandOperationResult {
        auto result = current_memory_store().clear();
        return {.ok = result.ok, .message = result.message};
    };

    auto save_memory_markdown =
        [current_memory_store](std::filesystem::path path) -> core::commands::CommandOperationResult {
        auto result = current_memory_store().save_markdown(path);
        return {.ok = result.ok, .message = result.message};
    };

    auto load_memory_markdown =
        [current_memory_store](std::filesystem::path path) -> core::commands::CommandOperationResult {
        auto result = current_memory_store().load_markdown(path);
        return {.ok = result.ok, .message = result.message};
    };

    auto bind_memory_commands = [&](core::commands::CommandContext& ctx) {
        ctx.memory_state_fn = memory_state;
        ctx.audit_insights_fn = [memory_system](const core::memory::MemorySettings& settings) {
            return memory_system->audit_insights(settings);
        };
        ctx.set_memory_settings_fn = set_memory_settings;
        ctx.memory_thread_policy_fn = memory_thread_policy;
        ctx.set_memory_thread_policy_fn = set_memory_thread_policy;
        ctx.run_memory_review_fn = run_memory_review;
        ctx.run_memory_maintenance_fn = run_memory_maintenance;
        ctx.add_memory_fn = add_memory;
        ctx.forget_memory_fn = forget_memory;
        ctx.clean_memory_fn = clean_memory;
        ctx.clear_memory_fn = clear_memory;
        ctx.save_memory_markdown_fn = save_memory_markdown;
        ctx.load_memory_markdown_fn = load_memory_markdown;
    };
    auto execute_memory_command = [&](std::string command) {
        core::commands::CommandContext ctx{
            .text = std::move(command),
            .clear_input_fn = [] {},
            .append_history_fn = append_history,
            .agent = agent,
            .session_stats_registry = session_stats_registry,
        };
        bind_memory_commands(ctx);
        cmd_executor.try_execute(ctx.text, ctx);
    };

    open_memory_picker = [&](tui::MemoryMenuPage page, std::string_view entry_id,
                             bool from_settings) -> bool {
        const auto context = agent->session_context_snapshot();
        std::string error;
        const auto state = memory_system->semantic(context).load(&error);
        if (!error.empty()) {
            append_history(std::format("\n✗  {}\n", error));
            return true;
        }
        auto menu = tui::build_memory_menu(page, state, context.memory_policy,
                                          context.workspace_view().primary().string(), entry_id);
        CommandOptionPickerState next{
            .active = true,
            .command_name = "/memory",
            .title = std::move(menu.title),
            .current_value = std::move(menu.current),
            .help_text = menu.help.empty() ? "↑/↓ select · Enter apply/open · Esc close" : std::move(menu.help),
            .options = std::move(menu.options),
            .on_select = {},
        };
        next.return_to_settings = from_settings;
        next.on_select = [&, page, from_settings](std::string_view value) -> std::string {
            if (value == "page:overview") open_memory_picker(tui::MemoryMenuPage::Overview, {}, false);
            else if (value == "page:entries") open_memory_picker(tui::MemoryMenuPage::Entries, {}, false);
            else if (value == "page:settings") open_memory_picker(tui::MemoryMenuPage::Settings, {}, false);
            else if (value == "page:session") open_memory_picker(tui::MemoryMenuPage::Session, {}, false);
            else if (value.starts_with("entry:")) open_memory_picker(tui::MemoryMenuPage::Entry, value.substr(6), false);
            else if (value.starts_with("input:")) {
                std::lock_guard lock(ui_mutex);
                input_text = std::string(value.substr(6));
                input_cursor_position = static_cast<int>(input_text.size());
            } else if (value == "import") {
                open_file_picker({
                    .title = "IMPORT MEMORY",
                    .hint = "Import reviewed Markdown memories into the current project.",
                    .target = FileSystemPickerTarget::File,
                    .start_directory = agent->workspace_snapshot().primary(),
                    .extensions = {".md", ".markdown"},
                }, [&](const std::filesystem::path& path, std::string_view) {
                    execute_memory_command("/memory load " + path.string());
                    open_memory_picker(tui::MemoryMenuPage::Entries, {}, false);
                });
            } else if (value.starts_with("/memory ")) {
                execute_memory_command(std::string(value));
                if (value != "/memory status" && value != "/memory insights") {
                    open_memory_picker(page == tui::MemoryMenuPage::Entry
                        ? tui::MemoryMenuPage::Entries : page, {}, from_settings);
                }
            }
            return {};
        };
        {
            std::lock_guard lock(ui_mutex);
            if (command_option_picker_state.title == next.title && !next.options.empty()) {
                next.selected = std::min(command_option_picker_state.selected,
                                         static_cast<int>(next.options.size()) - 1);
            }
            command_option_picker_state = std::move(next);
        }
        wake_ui();
        return true;
    };

    // ── Notes (/note, Ctrl+Q) ────────────────────────────────────────────
    // The panel reads the notebook when it opens and after every action;
    // every change goes through core::notes::NoteStore.

    std::function<void(ThreadRuntime::Ptr,
                       std::string,
                       core::agent::Agent::TurnCallbacks)> submit_agent_turn;

    // ── Work mode ────────────────────────────────────────────────────────
    // While it is on, the notes queued in the notebook start as forks of the
    // thread that turned it on. core::work::WorkSession runs it on a thread
    // of its own (core::work::WorkRunner decides what starts and looks after
    // the forks; core::notes::NotesSource turns notes into tasks); this app
    // only answers its questions about threads (work_host) and shows it.
    // Forks inherit the parent's approvals, so a fork with YOLO off waits for
    // the user.
    std::string work_mode_caller;    // Guarded by ui_mutex.
    std::string work_mode_notebook;  // Guarded by ui_mutex.
    std::mutex work_mode_mutex;      // Guards work_session.
    std::shared_ptr<core::work::WorkSession> work_session;
    std::shared_ptr<core::power::SleepInhibitor> work_awake;
    auto current_work = [&] {
        std::lock_guard lock(work_mode_mutex);
        return work_session;
    };
    auto work_mode_on = [&] {
        const auto session = current_work();
        return session && session->running();
    };
    // What the notes panel shows of work mode. Reads the forks, so it is
    // called without ui_mutex held.
    struct WorkView {
        std::map<std::string, core::work::WorkForkState> fork_states;
        /// Threads waiting for the user or at work, and the forks the model
        /// started: the Work view's other rows.
        std::vector<WorkActivity> activity;
        std::string status;
        /// The notebook work mode works from: its caller's, which is not the
        /// visible tab's when the user reads another project.
        std::string notebook;
    };
    // Work mode's lines belong to the thread that turned it on, not to the
    // thread on screen: by day the user reads a fork while work mode reports.
    auto append_work_history = [&](const std::string& str) {
        std::lock_guard lock(ui_mutex);
        const auto caller = thread_runtimes.find(work_mode_caller);
        auto& messages = caller ? *caller->messages() : *selected_messages;
        if (messages.empty() || messages.back().type != MessageType::System) {
            append_ui_message(messages, make_system_message(str));
        } else {
            messages.back().text += str;
        }
        wake_ui();
    };
    // What the notes panel shows of work mode: where each fork the notes name
    // stands, whichever thread started it and whether it is open, and the
    // status of a run. Reads the forks, so it is called without ui_mutex held.
    auto describe_work = [&](const NotesCatalog& catalog) {
        std::string caller;
        std::string visible;
        {
            std::lock_guard lock(ui_mutex);
            visible = session_id;
            caller = work_mode_caller.empty() ? session_id : work_mode_caller;
        }
        const auto session = current_work();
        WorkView view;
        if (thread_forker) {
            view.fork_states = fork_states(*thread_forker, core::notes::forks_named(catalog.notes));
            view.activity = gather_work_activity(thread_runtimes.ordered_snapshot(),
                                                 thread_modals.waiting_session_ids(), visible, *thread_forker);
        }
        if (session) {
            view.notebook = session->location();
        } else if (const auto runtime = thread_runtimes.find(caller)) {
            view.notebook = core::notes::NoteStore::for_workspace(
                                runtime->agent()->workspace_snapshot().primary())
                                .directory()
                                .string();
        }
        if (session && session->running()) {
            view.status = core::work::status_line(session->summary(), std::chrono::system_clock::now())
                + " · W stops it";
        }
        return view;
    };
    // The work view as the notes panel shows it: the status names the
    // notebook work mode works from when it is not the visible tab's.
    auto work_view_for = [&](const std::string& notebook, const NotesCatalog& catalog) {
        auto work = describe_work(catalog);
        if (!work.status.empty() && work.notebook != notebook) {
            work.status += " · from " + work.notebook;
        }
        return work;
    };
    auto current_note_store = [&]() {
        return core::notes::NoteStore::for_workspace(agent->workspace_snapshot().primary());
    };
    auto open_notes = [&]() -> bool {
        const auto store = current_note_store();
        auto catalog = load_notes_catalog(store);
        if (!catalog) {
            append_history(std::format("\n✗  {}\n", catalog.error()));
            return true;
        }
        auto answers = core::notes::conversation_answers(agent->get_history());
        auto work = work_view_for(store.directory().string(), *catalog);
        {
            std::lock_guard lock(ui_mutex);
            notes_panel_state.list_mode = core::notes::parse_list_mode(config_manager.get_config().work_list_mode)
                                              .value_or(core::notes::ListMode::InOrder);
            notes_panel_state.activity = std::move(work.activity);
            open_notes_panel(notes_panel_state, std::move(*catalog), store.directory().string(),
                             std::move(answers));
            notes_panel_state.fork_states = std::move(work.fork_states);
            notes_panel_state.work_status = std::move(work.status);
            session_picker_state = {};
            command_option_picker_state.active = false;
        }
        wake_ui();
        return true;
    };
    // A nullopt status keeps the panel's message (a refresh, not a result).
    auto reload_notes = [&](std::optional<std::string> status) {
        const auto store = current_note_store();
        auto catalog = load_notes_catalog(store);
        auto work = work_view_for(store.directory().string(), catalog ? *catalog : NotesCatalog{});
        {
            std::lock_guard lock(ui_mutex);
            if (catalog) reload_notes_panel(notes_panel_state, std::move(*catalog));
            refresh_notes_activity(notes_panel_state, std::move(work.activity));
            if (!catalog) notes_panel_state.status_message = catalog.error();
            else if (status) notes_panel_state.status_message = std::move(*status);
            notes_panel_state.fork_states = std::move(work.fork_states);
            notes_panel_state.work_status = std::move(work.status);
        }
        wake_ui();
    };
    // The Work view's rows change with every turn, not only with notes:
    // while it is shown they are looked at again every two seconds, from the
    // catalogue already read (no notebook read).
    auto refresh_work_rows = [&] {
        std::shared_ptr<const NotesCatalog> catalog;
        std::string notebook;
        {
            std::lock_guard lock(ui_mutex);
            if (!notes_panel_state.active || notes_panel_state.view != NotesView::Work) return;
            catalog = notes_panel_state.catalog;
            notebook = notes_panel_state.notebook;
        }
        auto work = work_view_for(notebook, *catalog);
        {
            std::lock_guard lock(ui_mutex);
            if (!notes_panel_state.active) return;
            notes_panel_state.fork_states = std::move(work.fork_states);
            notes_panel_state.work_status = std::move(work.status);
            refresh_notes_activity(notes_panel_state, std::move(work.activity));
        }
        wake_ui();
    };
    std::jthread work_rows_thread([&](std::stop_token stop) {
        std::mutex wait_mutex;
        std::condition_variable_any wake;
        while (!stop.stop_requested()) {
            std::unique_lock lock(wait_mutex);
            if (wake.wait_for(lock, stop, std::chrono::seconds(2), [] { return false; })) break;
            if (stop.stop_requested()) break;
            bool shown = false;
            {
                std::lock_guard ui_lock(ui_mutex);
                shown = notes_panel_state.active && notes_panel_state.view == NotesView::Work;
            }
            if (shown) post_ui_task(refresh_work_rows);
        }
    });
    auto note_result = [&](const std::expected<core::notes::Note, std::string>& result,
                           std::string_view verb) {
        reload_notes(result ? std::format("{} “{}”.", verb, result->title) : result.error());
    };
    auto apply_note_editor_outcome = [&](const editor::EditorOutcome& outcome) {
        if (outcome.notice.has_value() && !outcome.notice->success) {
            reload_notes(outcome.notice->message);
            return;
        }
        if (!outcome.text.has_value()) {
            reload_notes("Nothing saved.");
            return;
        }
        const auto store = current_note_store();
        const auto text = normalize_newlines(*outcome.text);
        if (!pending_note_edit.id) {
            if (text.find_first_not_of(" \t\r\n") == std::string::npos) {
                reload_notes("Nothing written, so no note was saved.");
                return;
            }
            note_result(store.create({.title = {}, .body = text, .source = "typed"}), "Saved");
            return;
        }
        note_result(store.replace_text(*pending_note_edit.id, text, pending_note_edit.hash), "Saved");
    };
    auto open_note_editor = [&](std::optional<core::notes::Note> note) {
        std::string draft;
        pending_note_edit = {};
        if (note) {
            const auto text = core::utils::read_file(note->path);
            if (!text) {
                reload_notes(std::format("Cannot read {}.", note->path.string()));
                return;
            }
            draft = *text;
            pending_note_edit = {.id = note->id,
                                 .hash = core::notes::parse_note(draft, {}).content_hash};
        }
        if (const auto outcome = notes_editor.open(config.prompt_editor, draft)) {
            apply_note_editor_outcome(*outcome);
        } else {
            wake_ui();  // Draw the overlay while the detached session runs.
        }
    };

    // What work mode's runner asks of this app about the fork threads.
    core::work::FunctionWorkHost work_host;
    // What a fork's agent says about its last turn, read alike by work mode
    // and the fork tool; nullopt when its thread is not open.
    auto fork_turn_signals = [&](std::string_view fork_id) -> std::optional<core::fork::TurnSignals> {
        const auto runtime = thread_runtimes.find(std::string(fork_id));
        if (!runtime) return std::nullopt;
        core::fork::TurnSignals signals;
        signals.waiting_for_user = thread_modals.waiting(fork_id);
        signals.asked = thread_modals.asked(fork_id);
        const auto fork_agent = runtime->agent();
        signals.failed = fork_agent && fork_agent->last_turn_failed();
        // A usage limit the provider reported in that turn says when it
        // lifts; other failures, and older limits, do not.
        if (signals.failed && !signals.waiting_for_user) {
            if (const auto limit = fork_agent->last_turn_rate_limit()) {
                signals.quota_back = core::llm::routing::rate_limit_cooldown_deadline(
                    *limit, std::chrono::system_clock::now());
            }
        }
        return signals;
    };
    work_host.on_turn = [&](std::string_view fork_id) {
        core::work::WorkHost::Turn turn;
        const auto runtime = thread_runtimes.find(std::string(fork_id));
        if (!runtime) return turn;
        const auto signals = fork_turn_signals(fork_id).value_or(core::fork::TurnSignals{});
        turn.exists = true;
        turn.active = runtime->turn_active();
        turn.waiting_for_user = signals.waiting_for_user;
        turn.failed = signals.failed;
        turn.quota_back = signals.quota_back;
        return turn;
    };
    work_host.on_send = [&](std::string_view fork_id, std::string prompt) {
        if (const auto runtime = thread_runtimes.find(std::string(fork_id))) {
            runtime->agent()->clear_stop_request();
        }
        // begin_or_queue owns the turn slot until finish_turn: on the UI
        // thread, as every turn starts.
        post_ui_task([&thread_runtimes, &submit_agent_turn, id = std::string(fork_id),
                      text = std::move(prompt)] {
            const auto runtime = thread_runtimes.find(id);
            if (!runtime || runtime->turn_active()) return;
            PendingAgentTurn turn{.text = text};
            if (runtime->begin_or_queue(turn)) {
                submit_agent_turn(runtime, std::move(turn.text), std::move(turn.callbacks));
            }
        });
    };
    work_host.on_open = [&](std::string_view fork_id) {
        post_ui_task([&, id = std::string(fork_id)] {
            if (thread_runtimes.find(id)) return;
            if (const auto data = session_store->load_by_id(id)) {
                if (const auto opened = open_thread(*data, std::nullopt, nullptr); !opened) {
                    append_work_history(std::format("\n⚠  Work mode could not open fork {}: {}\n", id, opened.error()));
                } else {
                    // Work mode opened it to continue it, not the user.
                    (*opened)->entrust_tab_to_model();
                }
            }
        });
    };
    work_host.on_stop = [&](std::string_view fork_id) {
        if (const auto runtime = thread_runtimes.find(std::string(fork_id))) runtime->agent()->request_stop();
    };
    // Every line work mode writes follows a change: an open notes panel
    // shows it as it happens.
    work_host.on_report = [&](std::string text) {
        append_work_history(text);
        post_ui_task([&] {
            bool shown = false;
            {
                std::lock_guard lock(ui_mutex);
                shown = notes_panel_state.active;
            }
            if (shown) reload_notes(std::nullopt);
        });
    };
    work_host.on_complete = [&](std::string prompt,
                                std::function<bool()> cancelled) -> std::expected<std::string, std::string> {
        std::string caller;
        {
            std::lock_guard lock(ui_mutex);
            caller = work_mode_caller;
        }
        const auto runtime = thread_runtimes.find(caller);
        if (!runtime) return std::unexpected("the thread that turned work mode on is closed");
        const auto caller_agent = runtime->agent();
        return core::llm::complete_once(caller_agent->get_provider(), caller_agent->get_active_model_name(),
                                        prompt, cancelled);
    };
    work_host.on_checkpoint = [](const std::filesystem::path& worktree, std::string message) {
        return core::work::checkpoint_worktree(worktree, message);
    };
    // The thread that turned work mode on must still be there, on the
    // notebook it started with: a closed thread or a changed workspace ends
    // the run, while its forks keep working.
    work_host.on_cannot_continue = [&]() -> std::optional<std::string> {
        std::string caller;
        std::string notebook;
        {
            std::lock_guard lock(ui_mutex);
            caller = work_mode_caller;
            notebook = work_mode_notebook;
        }
        const auto runtime = thread_runtimes.find(caller);
        if (!runtime) return "the thread that turned it on is closed";
        if (core::notes::NoteStore::for_workspace(runtime->agent()->workspace_snapshot().primary())
                .directory()
                .string()
            != notebook) {
            return "its thread changed workspace, so the notebook it works from moved. Turn it on again there";
        }
        return std::nullopt;
    };
    // Deliveries the parent has not heard reach it as they do for any fork.
    work_host.on_after_pass = [&] {
        std::string caller;
        {
            std::lock_guard lock(ui_mutex);
            caller = work_mode_caller;
        }
        if (const auto runtime = thread_runtimes.find(caller)) thread_forker->reconcile(runtime);
    };

    auto set_work_mode = [&](core::commands::WorkModeRequest wanted) -> core::commands::CommandOperationResult {
        const bool on = wanted.on.value_or(!work_mode_on());
        if (!on) {
            const auto session = current_work();
            if (!session || !session->running()) return {.ok = true, .message = "Work mode is off."};
            // The run writes its report as it ends; stopping waits for it.
            session->stop();
            wake_ui();
            return {.ok = true, .message = "Work mode off. The forks it started keep their threads; the report "
                                           "is in this thread."};
        }
        if (work_mode_on()) {
            return {.ok = true, .message = "Work mode is already on: W (or /note work off) stops it first."};
        }
        if (!thread_forker) return {.ok = false, .message = "Work mode needs forks, which this session cannot start."};
        if (current_runtime->metadata().forks.origin) {
            return {.ok = false,
                    .message = "Work mode starts forks, and a fork cannot start forks: turn it on from a "
                               "main thread."};
        }
        const auto& config = config_manager.get_config();
        const auto until = wanted.until != core::commands::kWorkUntilEndTime ? wanted.until
            : config.work_end_time.empty()                                    ? std::string(core::work::kDefaultEndTime)
                                                                              : config.work_end_time;
        const auto settings = core::work::with_end_time(
            core::work::work_settings_from(config.work_parallel_forks, config.work_pick), until,
            std::chrono::system_clock::now());
        if (!settings) return {.ok = false, .message = settings.error()};
        const auto store = current_note_store();
        {
            std::lock_guard lock(ui_mutex);
            work_mode_caller = session_id;
            work_mode_notebook = store.directory().string();
        }
        if (!work_awake) work_awake = core::power::make_sleep_inhibitor();
        auto started = core::work::WorkSession::start(
            std::make_unique<core::notes::NotesSource>(
                store, core::notes::parse_list_mode(config.work_list_mode).value_or(core::notes::ListMode::InOrder)),
            *thread_forker, work_host, session_id, *settings, {.awake = work_awake});
        if (!started) return {.ok = false, .message = started.error()};
        std::string message = (*started)->start_text();
        {
            std::lock_guard lock(work_mode_mutex);
            work_session = std::move(*started);
        }
        if (!is_yolo_mode_enabled()) {
            message += " Forks ask before sensitive tools; with YOLO off (Ctrl+Y) they wait for you.";
        }
        return {.ok = true, .message = std::move(message)};
    };
    auto perform_notes_action = [&](const NotesPanelEventResult& result) {
        using core::notes::NoteStatus;
        const auto store = current_note_store();
        const auto close_panel = [&] {
            std::lock_guard lock(ui_mutex);
            notes_panel_state.active = false;
        };
        switch (result.action) {
        case NotesAction::None:
        case NotesAction::Close:
            break;
        case NotesAction::Open:
            close_panel();
            open_document(DocumentTarget{
                .path = result.note->path,
                .line = result.line ? std::optional<int>(static_cast<int>(*result.line)) : std::nullopt,
            });
            break;
        case NotesAction::Edit:
            open_note_editor(result.note);
            break;
        case NotesAction::New:
            open_note_editor(std::nullopt);
            break;
        case NotesAction::SaveAnswer: {
            std::shared_ptr<const std::vector<core::notes::ConversationAnswer>> answers;
            {
                std::lock_guard lock(ui_mutex);
                answers = notes_panel_state.answers;
            }
            if (result.answer_index < answers->size()) {
                note_result(store.create(core::notes::answer_note((*answers)[result.answer_index],
                                                                  agent->session_id())),
                            "Saved the answer as");
            }
            break;
        }
        case NotesAction::Import:
        case NotesAction::ImportItems: {
            const auto mode = result.action == NotesAction::Import ? core::notes::ImportMode::Whole
                                                                    : core::notes::ImportMode::OpenItems;
            open_file_picker({
                .title = mode == core::notes::ImportMode::Whole ? "IMPORT INTO NOTES" : "COLLECT OPEN ITEMS",
                .hint = mode == core::notes::ImportMode::Whole
                    ? "A Markdown or text document becomes a note. /note import --items <folder> reads a folder."
                    : "The document's open items ([ ], TODO:, Idea:, …) become one note, each linked to its line.",
                .target = FileSystemPickerTarget::File,
                .start_directory = agent->workspace_snapshot().primary(),
                .extensions = {".md", ".markdown", ".txt"},
            }, [&, mode](const std::filesystem::path& path, std::string_view) {
                note_result(current_note_store().import_document(path, mode), "Imported");
            });
            break;
        }
        case NotesAction::ToggleDone:
            // A reopened note is to be done again: the fork that did it is
            // history, and its delivery must not close the note again.
            note_result(store.update(result.note->id,
                                     result.note->status == NoteStatus::Open
                                         ? core::notes::NoteChange{.status = NoteStatus::Done}
                                         : core::notes::NoteChange{.status = NoteStatus::Open,
                                                                   .fork = std::string{}}),
                        result.note->status == NoteStatus::Open ? "Done:" : "Reopened");
            break;
        case NotesAction::CompleteItem:
            if (result.line) {
                note_result(store.complete_item(result.note->id, *result.line, result.item_text),
                            "Checked off an item of");
            }
            break;
        case NotesAction::ToggleQueued: {
            const bool queue = !result.note->queued;
            note_result(store.update(result.note->id, {.queued = queue}),
                        queue ? (work_mode_on() ? "Queued; work mode starts it soon:" : "Queued (W: work mode, U: work until the end time):")
                              : "Out of the queue:");
            break;
        }
        case NotesAction::ToggleArchive: {
            const bool archive = result.note->status != NoteStatus::Archived;
            note_result(store.update(result.note->id,
                                     {.status = archive ? NoteStatus::Archived : NoteStatus::Open}),
                        archive ? "Archived" : "Restored");
            break;
        }
        case NotesAction::Remove: {
            const auto removed = store.remove(result.note->id);
            reload_notes(removed ? std::format("Moved “{}” to .filo/notes/.trash.", result.note->title)
                                 : removed.error());
            break;
        }
        case NotesAction::Mention: {
            std::lock_guard lock(ui_mutex);
            insert_token_with_spacing(input_text, input_cursor_position,
                                      core::notes::note_reference_text(result.note->id));
            notes_panel_state.active = false;
            break;
        }
        case NotesAction::ToggleWork:
            reload_notes(set_work_mode({}).message);
            break;
        case NotesAction::StartUntil:
            reload_notes(set_work_mode({.on = true, .until = std::string(core::commands::kWorkUntilEndTime)}).message);
            break;
        case NotesAction::Reload:
            reload_notes("Reloaded.");
            break;
        case NotesAction::ImportDropped: {
            // Dropped on the Work view, the notes are queued too.
            const auto imported = core::notes::import_documents(store, result.paths, core::notes::ImportMode::Whole,
                                                                result.queue);
            std::string status;
            for (const auto& note : imported.notes) {
                status += (status.empty() ? "Imported “" : ", “") + note.title + "”";
            }
            if (!imported.notes.empty()) {
                status += !result.queue ? ". q queues it for work mode."
                    : work_mode_on()    ? " and queued: work mode starts it soon."
                                        : " and queued. W starts work mode.";
            }
            for (const auto& error : imported.errors) status += (status.empty() ? "" : " ") + error;
            reload_notes(std::move(status));
            if (!imported.notes.empty()) {
                std::lock_guard lock(ui_mutex);
                select_notes_panel_note(notes_panel_state, imported.notes.back().id);
            }
            break;
        }
        case NotesAction::OpenThread: {
            const auto& fork = result.forks.front();
            if (const auto runtime = thread_runtimes.find(fork)) {
                close_panel();
                park_current_thread();
                show_thread(runtime);
            } else if (const auto data = session_store->load_by_id(fork)) {
                close_panel();
                if (const auto error = resume_session(*data)) append_history(std::format("\n✗  {}\n", *error));
            } else {
                reload_notes(std::format("Fork {} no longer exists.", fork));
            }
            wake_ui();
            break;
        }
        case NotesAction::LandForks: {
            // A fork lands through the thread that started it, in that
            // thread's checkout: opened in a tab of its own when it is closed
            // (after a restart, say).
            const auto found = thread_forker ? thread_forker->find_forks({result.forks.front()})
                                             : std::vector<ThreadForker::FoundFork>{};
            const auto parent = found.empty() ? std::string{} : found.front().parent_id;
            if (parent.empty()) {
                reload_notes("The thread that started this note's forks is gone, so they cannot land from here.");
                break;
            }
            if (!thread_runtimes.find(parent)) {
                const auto data = session_store->load_by_id(parent);
                const auto opened = data ? open_thread(*data, std::nullopt, nullptr)
                                         : std::expected<ThreadRuntime::Ptr, std::string>(
                                               std::unexpected("its conversation is no longer saved"));
                if (!opened) {
                    reload_notes(std::format("The thread that started these forks could not open: {}", opened.error()));
                    break;
                }
            }
            const auto landed = thread_forker->land(parent, core::fork::LandOrder{.forks = result.forks});
            if (!landed) {
                reload_notes(landed.error());
                break;
            }
            reload_notes(core::fork::landing_summary(*landed));
            break;
        }
        }
        wake_ui();
    };

    auto add_mcp_server = [&](const core::config::McpServerConfig& server,
                              core::config::SettingsScope scope)
        -> core::commands::CommandOperationResult {
        std::string error;
        if (!core::config::ConfigManager::get_instance().persist_mcp_server(
                server,
                scope,
                agent->workspace_snapshot().primary(),
                &error)) {
            return {.ok = false, .message = error};
        }
        std::string oauth_note;
        if (core::mcp::mcp_server_wants_oauth(server)
            && !core::mcp::has_mcp_oauth_session(
                   server.name,
                   core::config::ConfigManager::get_instance().get_config_dir())) {
            std::string login_error;
            std::string login_success;
            auto run_login = [&]() {
                try {
                    core::auth::ui::ConsoleAuthUI ui;
                    (void)core::mcp::login_mcp_oauth(
                        server.name,
                        server.url,
                        core::config::ConfigManager::get_instance().get_config_dir(),
                        core::mcp::McpOAuthLoginOptions{
                            .preferred_scopes = server.oauth_scopes,
                            .client_id = server.oauth_client_id,
                            .client_secret = server.oauth_client_secret,
                            .ui = &ui,
                        });
                    login_success = "OAuth login complete.";
                } catch (const std::exception& e) {
                    login_error = e.what();
                }
            };
            auto closure = screen.WithRestoredIO(lending_terminal(run_login));
            closure();
            if (login_error.empty()) {
                const std::string reload_message = reload_mcp_live();
                return {
                    .ok = true,
                    .message = std::format(
                        "Saved MCP server '{}' to the {} overlay. {} {}",
                        server.name,
                        scope == core::config::SettingsScope::User ? "user" : "workspace",
                        login_success,
                        reload_message),
                };
            }
            oauth_note = std::format(
                " OAuth is required — run `/mcp login {}` ({}).",
                server.name,
                login_error);
        }

        const std::string reload_message = reload_mcp_live();
        return {
            .ok = true,
            .message = std::format(
                "Saved MCP server '{}' to the {} overlay. {}{}",
                server.name,
                scope == core::config::SettingsScope::User ? "user" : "workspace",
                reload_message,
                oauth_note),
        };
    };

    auto remove_mcp_server = [&](std::string_view server_name,
                                 core::config::SettingsScope scope)
        -> core::commands::CommandOperationResult {
        std::string error;
        if (!core::config::ConfigManager::get_instance().remove_mcp_server(
                server_name,
                scope,
                agent->workspace_snapshot().primary(),
                &error)) {
            return {.ok = false, .message = error};
        }
        const std::string reload_message = reload_mcp_live();
        return {
            .ok = true,
            .message = std::format(
                "Removed MCP server '{}' from the {} overlay. {}",
                std::string(server_name),
                scope == core::config::SettingsScope::User ? "user" : "workspace",
                reload_message),
        };
    };

    auto list_mcp_servers = [&]() {
        return core::config::ConfigManager::get_instance().get_config().mcp_servers;
    };

    auto login_mcp_server = [&](std::string_view server_name)
        -> core::commands::CommandOperationResult {
        const std::string name(server_name);
        const auto servers = core::config::ConfigManager::get_instance().get_config().mcp_servers;
        const auto it = std::find_if(
            servers.begin(), servers.end(),
            [&](const core::config::McpServerConfig& s) { return s.name == name; });
        if (it == servers.end()) {
            return {.ok = false, .message = "Unknown MCP server '" + name + "'."};
        }
        if (it->transport != "http" || it->url.empty()) {
            return {.ok = false,
                    .message = "MCP OAuth login requires an http server with a url."};
        }

        std::string error;
        std::string success;
        auto run_login = [&]() {
            try {
                core::auth::ui::ConsoleAuthUI ui;
                (void)core::mcp::login_mcp_oauth(
                    name,
                    it->url,
                    core::config::ConfigManager::get_instance().get_config_dir(),
                    core::mcp::McpOAuthLoginOptions{
                        .preferred_scopes = it->oauth_scopes,
                        .client_id = it->oauth_client_id,
                        .client_secret = it->oauth_client_secret,
                        .ui = &ui,
                    });
                success = "Authenticated with '" + name + "'.";
            } catch (const std::exception& e) {
                error = e.what();
            }
        };

        auto closure = screen.WithRestoredIO(lending_terminal(run_login));
        closure();

        if (!error.empty()) {
            return {.ok = false, .message = error};
        }
        const std::string reload_message = reload_mcp_live();
        return {
            .ok = true,
            .message = success + " " + reload_message,
        };
    };

    auto logout_mcp_server = [&](std::string_view server_name)
        -> core::commands::CommandOperationResult {
        const std::string name(server_name);
        try {
            const auto& config = core::config::ConfigManager::get_instance();
            if (const auto source = config.get_config_source()) {
                source->claim_credential(core::mcp::mcp_oauth_provider_id(name));
            }
            core::mcp::logout_mcp_oauth(name, config.get_config_dir());
            const std::string reload_message = reload_mcp_live();
            return {
                .ok = true,
                .message = "Cleared OAuth session for '" + name + "'. " + reload_message,
            };
        } catch (const std::exception& e) {
            return {.ok = false, .message = e.what()};
        }
    };

    auto make_turn_callbacks =
        [&](const ThreadRuntime::Ptr& runtime,
            std::shared_ptr<LiveAssistantTimeline> timeline) {
        core::agent::Agent::TurnCallbacks callbacks;
        callbacks.on_async_question = [runtime, &thread_modals, &wake_ui](
            core::tools::QuestionRequest request) {
            request.session_id = runtime->session_id();
            thread_modals.post_async_question(std::move(request));
            wake_ui();
        };
        // The advisor the session asks for. The agent validates the pairing
        // against the provider and keeps the advisor for the conversation.
        callbacks.advisor_override = session_advisor_value;
        callbacks.on_step_begin = [runtime, timeline,
                                   &ui_mutex,
                                   &animation_cv,
                                   &wake_ui]() {
            {
                std::lock_guard lock(ui_mutex);
                auto& timers = runtime->activity_timers();
                const std::string previous_id(timeline->current_message_id());
                std::string previous_elapsed;
                if (timeline->step_started()) {
                    previous_elapsed = format_elapsed_compact(
                        timers.elapsed(previous_id)
                            .value_or(std::chrono::seconds{0}));
                }
                UiMessage* message =
                    timeline->begin_step(*runtime->messages(), std::move(previous_elapsed));
                if (message == nullptr) {
                    timers.stop(previous_id);
                } else if (message->id != previous_id) {
                    timers.stop(previous_id);
                    timers.start(message->id);
                }
            }
            animation_cv.notify_one();
            wake_ui();
        };
        callbacks.on_reasoning =
            [runtime, timeline, &update_live_assistant_message](
                const std::string& delta) {
                update_live_assistant_message(runtime, timeline, [&](UiMessage& message) {
                    // Reasoning that arrives after finalization is dropped; a
                    // completed card must not reopen its live thinking box.
                    if (message.finalized) {
                        return;
                    }
                    // Streamed reasoning belongs to the Thinking phase.
                    message.reasoning_kind = UiMessage::ActivityKind::Thinking;
                    message.reasoning_active = true;
                    message.activity_recorded = true;
                    message.reasoning_text += delta;
                });
            };
        callbacks.on_tool_start =
            [runtime, timeline, &update_live_assistant_message](
                const core::llm::ToolCall& tool_call) {
                update_live_assistant_message(runtime, timeline, [&](UiMessage& message) {
                    if (message.finalized) {
                        return;
                    }
                    message.pending = true;
                    message.thinking = false;
                    message.show_activity_status = true;
                    message.tools.push_back(make_tool_activity(
                        tool_call.id,
                        tool_call.function.name,
                        tool_call.function.arguments,
                        summarize_tool_arguments(
                            tool_call.function.name,
                            tool_call.function.arguments)));
                    // Pending until on_tool_running: approval or a conflicting
                    // sibling can hold it back, and the spinner means it runs.
                });
            };
        callbacks.on_tool_running =
            [runtime, timeline, &update_live_assistant_message](
                const core::llm::ToolCall& tool_call) {
                update_live_assistant_message(runtime, timeline, [&](UiMessage& message) {
                    if (message.finalized) {
                        return;
                    }
                    if (auto* tool = find_tool_activity(message, tool_call.id);
                        tool != nullptr && tool->status == ToolActivity::Status::Pending) {
                        tool->status = ToolActivity::Status::Executing;
                    }
                });
            };
        callbacks.on_tool_finish =
            [runtime, timeline, &update_live_assistant_message](
                const core::llm::ToolCall& tool_call,
                const core::llm::Message& result) {
                update_live_assistant_message(runtime, timeline, [&](UiMessage& message) {
                    auto* tool = find_tool_activity(message, tool_call.id);

                    if (tool == nullptr) {
                        message.tools.push_back(make_tool_activity(
                            tool_call.id,
                            tool_call.function.name,
                            tool_call.function.arguments,
                            summarize_tool_arguments(
                                tool_call.function.name,
                                tool_call.function.arguments)));
                        tool = &message.tools.back();
                    } else {
                        tool->args = tool_call.function.arguments;
                        tool->description = summarize_tool_arguments(
                            tool_call.function.name,
                            tool_call.function.arguments);
                    }

                    apply_tool_result(*tool, result.content);

                    bool has_pending_tools = false;
                    for (const auto& t : message.tools) {
                        if (t.status == ToolActivity::Status::Pending ||
                            t.status == ToolActivity::Status::Executing) {
                            has_pending_tools = true;
                            break;
                        }
                    }
                    if (!has_pending_tools && message.pending) {
                        message.thinking = true;
                        message.show_activity_status = true;
                    }
                });
            };
        callbacks.on_advisor_event =
            [runtime, timeline, &update_live_assistant_message](
                const core::llm::AdvisorEvent& event) {
                update_live_assistant_message(runtime, timeline, [&](UiMessage& message) {
                    if (message.finalized) {
                        return;
                    }
                    // A provider-hosted advisor is a server tool: it shows up with the
                    // other tools of the turn.
                    const std::string id = "advisor:" + event.advisor_model;
                    auto* tool = find_tool_activity(message, id);
                    if (tool == nullptr) {
                        message.tools.push_back(make_tool_activity(
                            id,
                            "advisor",
                            "{}",
                            event.advisor_model.empty()
                                ? "Consulting the advisor"
                                : "Consulting " + event.advisor_model));
                        tool = &message.tools.back();
                    }
                    switch (event.state) {
                    case core::llm::AdvisorCallState::Pending:
                        tool->status = ToolActivity::Status::Executing;
                        break;
                    case core::llm::AdvisorCallState::Reviewed:
                        tool->status = ToolActivity::Status::Succeeded;
                        tool->result.summary = event.guidance_readable
                            ? "The advisor reviewed the conversation."
                            : "The advisor reviewed the conversation. Its guidance "
                              "stays with the provider.";
                        break;
                    case core::llm::AdvisorCallState::Unavailable:
                        tool->status = ToolActivity::Status::Failed;
                        tool->result.summary = event.error_code.empty()
                            ? "The advisor could not advise."
                            : "The advisor could not advise: " + event.error_code;
                        break;
                    case core::llm::AdvisorCallState::Refused:
                        tool->status = ToolActivity::Status::Failed;
                        tool->result.summary = event.detail.empty()
                            ? "The provider refused to run the advisor."
                            : "The provider refused to run the advisor: "
                              + event.detail;
                        break;
                    }
                });
            };
        callbacks.on_subagent_event =
            [runtime, timeline, &update_live_assistant_message](
                const core::agent::SubagentEvent& event) {
                if (event.parent_tool_call_id.empty() || event.task_id.empty()) {
                    return;
                }

                update_live_assistant_message(runtime, timeline, [&](UiMessage& message) {
                    auto* parent_tool = find_tool_activity(message, event.parent_tool_call_id);
                    if (parent_tool == nullptr) {
                        message.tools.push_back(make_tool_activity(
                            event.parent_tool_call_id,
                            std::string(core::agent::SubagentOrchestrator::kTaskToolName),
                            "{}",
                            event.description));
                        parent_tool = &message.tools.back();
                        parent_tool->status = ToolActivity::Status::Executing;
                    }

                    auto* subagent = find_subagent_activity(*parent_tool, event.task_id);
                    if (subagent == nullptr) {
                        ToolActivity::SubagentActivity created;
                        created.id = event.task_id;
                        created.worker_name = event.worker_name;
                        created.description = event.description;
                        created.provider = event.provider_name;
                        created.model = event.model_name;
                        parent_tool->subagents.push_back(std::move(created));
                        subagent = &parent_tool->subagents.back();
                    }

                    if (!event.worker_name.empty()) subagent->worker_name = event.worker_name;
                    if (!event.description.empty()) subagent->description = event.description;
                    if (!event.provider_name.empty()) subagent->provider = event.provider_name;
                    if (!event.model_name.empty()) subagent->model = event.model_name;
                    subagent->steps = std::max(subagent->steps, event.steps);
                    subagent->tool_calls = std::max(subagent->tool_calls, event.tool_calls);
                    subagent->failed_tool_calls = std::max(subagent->failed_tool_calls, event.failed_tool_calls);

                    auto upsert_child_tool = [&]() -> ToolActivity::ChildToolActivity* {
                        if (event.tool_call_id.empty()) {
                            return nullptr;
                        }
                        for (auto& child_tool : subagent->recent_tools) {
                            if (child_tool.id == event.tool_call_id) {
                                return &child_tool;
                            }
                        }
                        ToolActivity::ChildToolActivity child;
                        child.id = event.tool_call_id;
                        child.name = event.tool_name;
                        child.args = event.tool_arguments;
                        child.description = summarize_tool_arguments(event.tool_name, event.tool_arguments);
                        child.status = ToolActivity::Status::Executing;
                        subagent->recent_tools.push_back(std::move(child));
                        constexpr std::size_t kMaxSubagentTools = 12;
                        if (subagent->recent_tools.size() > kMaxSubagentTools) {
                            subagent->recent_tools.erase(subagent->recent_tools.begin());
                        }
                        return &subagent->recent_tools.back();
                    };

                    switch (event.kind) {
                        case core::agent::SubagentEvent::Kind::Started:
                        case core::agent::SubagentEvent::Kind::Progress:
                            subagent->status = ToolActivity::Status::Executing;
                            parent_tool->status = ToolActivity::Status::Executing;
                            break;
                        case core::agent::SubagentEvent::Kind::TextDelta:
                            if (!event.text_delta.empty()) {
                                subagent->latest_text += event.text_delta;
                                constexpr std::size_t kMaxLatestText = 1200;
                                if (subagent->latest_text.size() > kMaxLatestText) {
                                    subagent->latest_text.erase(
                                        0,
                                        subagent->latest_text.size() - kMaxLatestText);
                                }
                            }
                            subagent->status = ToolActivity::Status::Executing;
                            parent_tool->status = ToolActivity::Status::Executing;
                            break;
                        case core::agent::SubagentEvent::Kind::ToolStarted:
                            if (auto* child_tool = upsert_child_tool()) {
                                child_tool->status = ToolActivity::Status::Pending;
                            }
                            subagent->status = ToolActivity::Status::Executing;
                            parent_tool->status = ToolActivity::Status::Executing;
                            break;
                        case core::agent::SubagentEvent::Kind::ToolRunning:
                            if (auto* child_tool = upsert_child_tool();
                                child_tool != nullptr
                                && child_tool->status == ToolActivity::Status::Pending) {
                                child_tool->status = ToolActivity::Status::Executing;
                            }
                            subagent->status = ToolActivity::Status::Executing;
                            parent_tool->status = ToolActivity::Status::Executing;
                            break;
                        case core::agent::SubagentEvent::Kind::ToolFinished:
                            if (auto* child_tool = upsert_child_tool()) {
                                // The probe exists only to derive a status from
                                // apply_tool_result and is then discarded, so
                                // skip the diff build (and its file read).
                                ToolActivity probe = make_tool_activity(
                                    child_tool->id,
                                    child_tool->name,
                                    child_tool->args,
                                    child_tool->description,
                                    /*build_diff_preview=*/false);
                                apply_tool_result(probe, event.tool_result);
                                child_tool->status = probe.status;
                            }
                            subagent->status = ToolActivity::Status::Executing;
                            parent_tool->status = ToolActivity::Status::Executing;
                            break;
                        case core::agent::SubagentEvent::Kind::Finished:
                        case core::agent::SubagentEvent::Kind::Partial:
                            subagent->status = event.kind == core::agent::SubagentEvent::Kind::Partial
                                ? ToolActivity::Status::Partial : ToolActivity::Status::Succeeded;
                            subagent->summary = event.summary;
                            break;
                        case core::agent::SubagentEvent::Kind::Failed:
                            subagent->status = ToolActivity::Status::Failed;
                            subagent->summary = event.summary.empty()
                                ? "Subagent failed before producing a final summary."
                                : event.summary;
                            break;
                        case core::agent::SubagentEvent::Kind::Cancelled:
                            subagent->status = ToolActivity::Status::Cancelled;
                            subagent->summary = event.summary.empty()
                                ? "Subagent was cancelled."
                                : event.summary;
                            break;
                    }

                    if (!message.finalized) {
                        message.pending = true;
                        message.thinking = false;
                        message.show_activity_status = true;
                    }
                });
            };
        // Route out-of-band lifecycle status (auto-compaction progress) to the
        // standalone history log rather than the streaming assistant-message
        // chunk callback. Emitting status through the chunk callback would
        // pollute the assistant response body and re-mark the finalized message
        // as pending, which leaves the UI stuck on "Analyzing..." and breaks
        // /copy ("Nothing to copy yet").
        callbacks.on_status_log = [runtime, &append_runtime_history](const std::string& status) {
            append_runtime_history(runtime, status);
        };
        callbacks.on_attempt_reset =
            [runtime, timeline, &update_live_assistant_message]() {
                update_live_assistant_message(runtime, timeline, [&](UiMessage& message) {
                    if (message.finalized) {
                        return;
                    }
                    message.text.clear();
                    message.assistant_source_text.clear();
                    message.reasoning_text.clear();
                    message.reasoning_active = false;
                    message.tools.clear();
                    message.pending = true;
                    message.thinking = false;
                    message.show_activity_status = true;
                });
            };
        callbacks.allow_efficiency_rotation = true;
        callbacks.allow_background_memory_maintenance = true;
        callbacks.on_memory_maintenance = report_maintenance;
        callbacks.min_context_utilization_for_rotation = 0.75;
        return callbacks;
    };

    // ── Agent turn submission ─────────────────────────────────────────────────
    // Extracted so that SkillCommand can inject an expanded prompt as a full
    // agent turn (with user message card + tool cards) via send_user_message_fn.

    // A typed prompt as the agent reads it: @ mentions expanded, attached
    // media pinned, and absolute mentions granted to the workspace.
    auto make_prompt_message = [&](const ThreadRuntime::Ptr& runtime,
                                   const std::string& text,
                                   const std::filesystem::path& base_dir) {
        auto agent = runtime->agent();
        std::optional<core::llm::MediaSnapshots> media_snapshots;
        if (session_store) {
            if (auto directory = core::session::SessionStore::media_dir(
                    session_store->sessions_dir(), runtime->session_id());
                !directory.empty()) {
                media_snapshots.emplace(std::move(directory));
            }
        }
        const auto note_store = core::notes::NoteStore::for_workspace(agent->workspace_snapshot().primary());
        const auto expanded_prompt = core::context::expand_prompt(
            text,
            base_dir,
            {.session_store = session_store.get(),
             .current_session_id = runtime->session_id(),
             .note_store = &note_store,
             .media_snapshots = media_snapshots ? &*media_snapshots : nullptr});
        // An absolute @ mention is an explicit user selection. Finder
        // drag-and-drop arrives through bracketed paste in this form.
        agent->grant_workspace_paths(expanded_prompt.explicit_path_mentions);

        core::llm::Message user_message;
        user_message.role = "user";
        user_message.content = expanded_prompt.display_text;
        user_message.input_text = text;
        if (core::llm::message_has_media_input(expanded_prompt.content_parts)) {
            user_message.content_parts = expanded_prompt.content_parts;
        }
        return user_message;
    };

    auto submit_or_queue_agent_turn =
        [&](std::string text,
            core::agent::Agent::TurnCallbacks turn_callbacks,
            MidTurnSubmitMode mid_turn_mode = MidTurnSubmitMode::Steer) {
            if (text.empty()) {
                return;
            }

            auto runtime = current_runtime;
            // A prompt the user sends makes the tab theirs.
            runtime->claim_tab();
            // A plain prompt sent while a turn runs joins that turn when the
            // model's prompt tells it how to treat such a message; a command
            // that sets its own model, effort, or tools always waits.
            const bool plain_prompt = !turn_callbacks.provider_override
                && turn_callbacks.model_override.empty()
                && turn_callbacks.effort_override.empty()
                && turn_callbacks.effort_floor.empty()
                && turn_callbacks.allowed_tools.empty();
            if (mid_turn_mode == MidTurnSubmitMode::Steer && plain_prompt && runtime->turn_active()
                && runtime->agent()->steer(make_prompt_message(
                    runtime, text, runtime->agent()->workspace_snapshot().primary()))) {
                {
                    std::lock_guard lock(ui_mutex);
                    append_ui_message(*runtime->messages(),
                                      make_user_message(text, current_time_str()));
                }
                wake_ui();
                return;
            }
            PendingAgentTurn pending{
                .text = std::move(text),
                .callbacks = std::move(turn_callbacks),
            };
            const bool should_submit_now = runtime->begin_or_queue(pending);

            if (!should_submit_now) {
                if (mid_turn_mode == MidTurnSubmitMode::Queue) {
                    append_runtime_history(
                        runtime,
                        std::format("\n↪  Queued for after the current turn: {}\n",
                                    compact_single_line(pending.text, 72)));
                } else {
                    runtime->request_stop();
                    append_runtime_history(
                        runtime,
                        "\n↪  Steering queued; stopping the current turn.\n");
                }
                wake_ui();
                return;
            }
            submit_agent_turn(
                runtime,
                std::move(pending.text),
                std::move(pending.callbacks));
        };

    // ── Editing a sent prompt ────────────────────────────────────────────────
    // Double-click (or Option-click) a user bubble: the composer loads the
    // original prompt and the bubble is marked. Enter rewinds the conversation
    // to just before that prompt — branching the session exactly as the rewind
    // picker does — and resends the edited text; Esc restores the draft.
    auto cancel_message_edit_locked = [&]() {
        if (!message_edit) return;
        input_text = message_edit->saved_draft;
        input_cursor_position = message_edit->saved_cursor;
        message_edit.reset();
    };
    auto cancel_message_edit = [&]() {
        if (!message_edit) return;
        cancel_message_edit_locked();
        wake_ui();
    };
    cancel_message_edit_fn = cancel_message_edit;

    auto begin_message_edit = [&](std::string_view message_id) {
        if (current_runtime->turn_active()) {
            append_history("\nℹ  Stop the active turn before editing a message.\n");
            return;
        }
        // Replacing an edit in progress restores the draft first, so the user
        // never loses what the composer held before the first double-click.
        cancel_message_edit();
        std::size_t ordinal = 0;
        bool found = false;
        std::string bubble_text;
        bool unaligned = false;
        std::size_t visible_user_count = 0;
        {
            std::lock_guard lock(ui_mutex);
            for (const auto& message : *selected_messages) {
                if (message.type != MessageType::User) continue;
                ++visible_user_count;
                unaligned |= message.prompt_not_sent;
                if (message.id == message_id) {
                    found = true;
                    bubble_text = message.text;
                } else if (!found) {
                    ++ordinal;
                }
            }
        }
        if (!found) return;
        const auto history = agent->get_history();
        const auto history_user_count = std::ranges::count_if(history, [](const auto& message) {
            return message.role == "user" && !message.synthetic;
        });
        if (unaligned || visible_user_count != static_cast<std::size_t>(history_user_count)) {
            append_history("\n✗  The visible conversation differs from its history; this message cannot be edited.\n");
            return;
        }
        const auto target = rewind_target_for_user_ordinal(history, ordinal);
        if (!target.has_value()) {
            append_history("\n✗  That message is no longer editable.\n");
            return;
        }
        // The visible transcript and the agent history can diverge: a send that
        // never started leaves its bubble on screen while the prompt never
        // reached the agent, shifting every later ordinal. Only edit when the
        // resolved turn really is the clicked prompt, so a shifted count can
        // never rewind and resend at the wrong point. A live bubble holds the
        // raw input_text; a resumed one holds the wire content.
        const auto& turn = history[target->history_index];
        if (bubble_text != turn.input_text && bubble_text != turn.content) {
            append_history("\n✗  That message can't be edited right now.\n");
            return;
        }
        message_edit = MessageEdit{
            .session_id = current_runtime->session_id(),
            .message_id = std::string(message_id),
            .user_ordinal = ordinal,
            .history_index = target->history_index,
            .original_prompt = target->prompt,
            .saved_draft = input_text,
            .saved_cursor = input_cursor_position,
        };
        input_text = target->prompt;
        input_cursor_position = static_cast<int>(input_text.size());
        double_escape_state = {};
        wake_ui();
    };

    auto commit_message_edit = [&]() {
        if (!message_edit) return;
        if (input_text.empty()) return;  // as a normal empty submit: nothing sends
        if (current_runtime->turn_active()) {
            cancel_message_edit();
            append_history("\nℹ  Stop the active turn before editing a message.\n");
            return;
        }
        // The conversation must still hold the edited prompt where it was when
        // the edit began (a compaction or another rewind may have moved it).
        auto history = agent->get_history();
        const auto target = rewind_target_for_user_ordinal(history, message_edit->user_ordinal);
        if (!target.has_value() || target->history_index != message_edit->history_index
            || target->prompt != message_edit->original_prompt) {
            cancel_message_edit();
            append_history("\n✗  The edited message is no longer available; the draft was restored.\n");
            return;
        }
        std::string text = input_text;
        const auto branch = rewind_conversation_to(*target);
        if (!branch) {
            append_history(std::format("\n✗  {}\n", branch.error()));
            return;  // the edit stays open: Esc cancels, Enter tries again
        }
        cancel_message_edit();
        reset_history_view();
        prompt_history.save(prompt_history_scope(), text);
        append_history(std::format(
            "\n↶  Rewound into session {} and resent the edited prompt; "
            "the original remains in session {}.\n",
            branch->second,
            branch->first));
        // The edited text is a prompt, never a command: it resends through the
        // normal turn path, with the same effort raise a typed prompt gets.
        core::agent::Agent::TurnCallbacks callbacks;
        if (core::llm::ultrathink_requested(text)) {
            callbacks.effort_floor = core::llm::kUltrathinkEffort;
        }
        submit_or_queue_agent_turn(std::move(text), std::move(callbacks));
    };

    // Closes a turn whose cards are on screen but whose prompt never reached
    // the agent (the worker could not start, or the user cancelled a cold-cache
    // send): the cards end as a stopped turn, @p note explains why, and the
    // thread moves on to its next queued turn.
    auto settle_unstarted_turn = [&](const ThreadRuntime::Ptr& runtime,
                                     const std::shared_ptr<LiveAssistantTimeline>& live_timeline,
                                     const std::string& user_message_id,
                                     UiMessage note) {
        {
            std::lock_guard lock(ui_mutex);
            for (auto& message : *runtime->messages()) {
                if (message.id == user_message_id && message.type == MessageType::User) {
                    message.prompt_not_sent = true;
                    break;
                }
            }
            runtime->activity_timers().stop(
                std::string(live_timeline->current_message_id()));
            std::string turn_elapsed;
            if (const auto elapsed =
                    runtime->activity_timers().elapsed(user_message_id)) {
                turn_elapsed = format_elapsed_compact(*elapsed);
                stamp_user_turn_elapsed(
                    *runtime->messages(),
                    user_message_id,
                    turn_elapsed);
            }
            runtime->activity_timers().stop(user_message_id);
            if (auto* assistant =
                    live_timeline->current(*runtime->messages())) {
                assistant->timestamp = current_time_str();
                if (!turn_elapsed.empty()) {
                    assistant->activity_elapsed = turn_elapsed;
                }
            }
            live_timeline->finish(
                *runtime->messages(),
                {},
                true);
            append_ui_message(*runtime->messages(), std::move(note));
        }
        animation_cv.notify_one();
        if (auto next_turn = runtime->finish_turn(false); next_turn.has_value()) {
            submit_agent_turn(
                runtime,
                std::move(next_turn->text),
                std::move(next_turn->callbacks));
        }
        wake_ui();
    };

    submit_agent_turn = [&](ThreadRuntime::Ptr runtime,
                            std::string text,
                            core::agent::Agent::TurnCallbacks turn_callbacks) {
        if (text.empty()) {
            return;
        }
        std::string timestamp = current_time_str();
        std::string assistant_message_id;
        std::string user_message_id;
        {
            std::lock_guard lock(ui_mutex);
            auto messages = runtime->messages();
            append_ui_message(*messages, make_user_message(text, timestamp));
            user_message_id = messages->back().id;
            append_ui_message(*messages, make_assistant_message("", "", true));
            assistant_message_id = messages->back().id;
        }
        auto live_timeline =
            std::make_shared<LiveAssistantTimeline>(assistant_message_id);
        if (thread_runtimes.current() == runtime) {
            reset_history_view();
        }
        runtime->activity_timers().start(assistant_message_id);
        runtime->activity_timers().start(user_message_id);
        animation_cv.notify_one();
        wake_ui();

        auto effective_callbacks = make_turn_callbacks(runtime, live_timeline);
        auto turn_changes = hold_turn_changes(effective_callbacks);
        auto retry_callbacks = turn_callbacks;
        effective_callbacks.provider_override = std::move(turn_callbacks.provider_override);
        effective_callbacks.model_override = std::move(turn_callbacks.model_override);
        effective_callbacks.effort_override = std::move(turn_callbacks.effort_override);
        effective_callbacks.effort_floor = std::move(turn_callbacks.effort_floor);
        effective_callbacks.allowed_tools = std::move(turn_callbacks.allowed_tools);
        effective_callbacks.allow_efficiency_rotation = turn_callbacks.allow_efficiency_rotation;
        effective_callbacks.allow_background_memory_maintenance =
            turn_callbacks.allow_background_memory_maintenance;
        effective_callbacks.on_memory_maintenance = turn_callbacks.on_memory_maintenance;
        if (turn_callbacks.min_context_utilization_for_rotation > 0.0) {
            effective_callbacks.min_context_utilization_for_rotation =
                turn_callbacks.min_context_utilization_for_rotation;
        }
        effective_callbacks.on_authentication_required =
            [runtime,
             retry_text = text,
             retry_callbacks = std::move(retry_callbacks),
             &authentication_recovery_state,
             &authentication_manager,
             &ui_mutex,
             &wake_ui](
                const core::llm::AuthenticationRecoveryRequest& request) {
                if (request.provider_id.empty()) {
                    return;
                }
                const auto provider =
                    authentication_manager.describe_provider(request.provider_id);
                if (!provider.has_value()) {
                    return;
                }
                {
                    std::lock_guard lock(ui_mutex);
                    if (!authentication_recovery_state.providers
                             .insert(provider->credential_id)
                             .second) {
                        return;
                    }

                    PendingAuthenticationRecovery pending{
                        .runtime = runtime,
                        .request = request,
                        .provider = *provider,
                        .retry_text = retry_text,
                        .retry_callbacks = retry_callbacks,
                    };
                    if (!authentication_recovery_state.active.has_value()) {
                        authentication_recovery_state.active = std::move(pending);
                        authentication_recovery_state.selected = 0;
                    } else {
                        authentication_recovery_state.queued.push_back(
                            std::move(pending));
                    }
                }
                wake_ui();
            };

        runtime->begin_worker();
        try {
          std::thread(core::utils::DetachedWorkTracker::track([text = std::string(text),
                     base_dir = runtime->agent()->workspace_snapshot().primary(),
                     session_store,
                     runtime,
                     effective_callbacks = std::move(effective_callbacks),
                     live_timeline,
                     turn_changes,
                     user_message_id,
                     &update_live_assistant_message,
                     &make_prompt_message,
                     &submit_agent_turn,
                     &settle_unstarted_turn,
                     &prompt_cache_watch,
                     &thread_forker,
                     &ui_mutex,
                     &animation_cv,
                     &wake_ui,
                     &save_runtime_snapshot]() mutable {
            struct WorkerCompletion {
                ThreadRuntime::Ptr runtime;
                ~WorkerCompletion() { runtime->finish_worker(); }
            } worker_completion{runtime};
            const core::logging::LogSessionScope log_session(runtime->session_id());
            auto agent = runtime->agent();

            // Puts the prompt back in the composer instead of sending it.
            const auto withhold = [&](std::string note) {
                runtime->return_prompt(text);
                settle_unstarted_turn(runtime, live_timeline, user_message_id,
                                      make_system_message(std::move(note)));
            };
            // A prompt over a heavy, expired prompt cache re-sends the whole
            // context at full price; ask first. Blocks only this worker.
            const bool send = [&] {
                using SendCompaction = core::agent::Agent::SendCompaction;
                switch (prompt_cache_watch.confirm_send(runtime)) {
                case prompt_cache::SendChoice::Send:
                    return true;
                case prompt_cache::SendChoice::Cancel:
                    break;
                case prompt_cache::SendChoice::CompactThenSend:
                    switch (agent->compact_before_send(effective_callbacks.on_status_log)) {
                    case SendCompaction::Compacted:
                        return true;
                    case SendCompaction::Stopped:
                        withhold(prompt_cache::compaction_stopped_notice());
                        return false;
                    case SendCompaction::NotCompacted:
                        // The user chose not to pay for the whole context;
                        // a failed summary must not pay for it on their behalf.
                        if (prompt_cache_watch.confirm_uncompacted_send(runtime)
                            == prompt_cache::SendChoice::Send) {
                            return true;
                        }
                        break;
                    }
                    break;
                }
                withhold(prompt_cache::not_sent_notice());
                return false;
            }();
            if (!send) return;
            // The Agent applies an `ultrathink` floor against the live session
            // effort; this only reports what the turn will do.
            if (effective_callbacks.effort_override.empty()
                && !effective_callbacks.effort_floor.empty()
                && effective_callbacks.on_status_log) {
                if (const auto raised = core::llm::raised_effort(
                        agent->get_effort_level(), effective_callbacks.effort_floor)) {
                    // Capabilities are empty when unknown (router mode, or a
                    // protocol that reports none), so only a known mapping is named.
                    const auto provider = agent->get_provider();
                    const auto model = agent->get_active_model_name();
                    const auto capabilities = provider && !model.empty()
                        ? provider->reasoning_capabilities(model)
                        : core::llm::ReasoningCapabilities{};
                    const bool known = capabilities.supports_effort()
                        || capabilities.supports(core::llm::ReasoningCapability::ToggleOnly);
                    const auto effective = known
                        ? core::llm::resolve_reasoning_effort(*raised, capabilities).effective
                        : *raised;
                    const std::string note = effective != *raised
                        ? std::format(
                              "ultrathink: this turn asks for {} effort, which {} runs "
                              "as {}; your /effort setting is unchanged.",
                              *raised, model, effective)
                        : std::format(
                              "ultrathink: this turn asks for {} effort{}; your /effort "
                              "setting is unchanged.",
                              *raised,
                              known ? "" : " where the model supports it");
                    effective_callbacks.on_status_log(
                        std::format("\n\xe2\x84\xb9  {}\n", note));
                }
            }
            const auto user_message = make_prompt_message(runtime, text, base_dir);

            agent->send_message(user_message,
                [runtime, live_timeline,
                 &update_live_assistant_message](const std::string& chunk) {
                    update_live_assistant_message(runtime, live_timeline, [&](UiMessage& message) {
                        // Never revert a finalized assistant message back to
                        // pending. Late/out-of-band callbacks (e.g. compaction
                        // status racing the done callback) must not resurrect
                        // the "Analyzing..." spinner or block /copy.
                        if (!message.finalized
                            && runtime->turn_active()) {
                            message.pending = true;
                        }
                        if (message.thinking) {
                            message.thinking = false;
                            message.show_activity_status = true;
                        }

                        // Keep provider bytes separate from display-only pause markers.
                        message.assistant_source_text += chunk;

                        if (message.text.empty()) {
                            message.text = chunk;
                        } else {
                            message.text += chunk;
                        }
                    });
                },
                [](const std::string&, const std::string&) {},
                [runtime, live_timeline, agent, user_message_id, turn_changes,
                 &submit_agent_turn,
                 &prompt_cache_watch,
                 &thread_forker,
                 &ui_mutex,
                 &animation_cv,
                 &wake_ui,
                 &save_runtime_snapshot]() {
                    const bool was_stopped = agent->is_stop_requested();
                    // A turn only counts as successfully completed when it was
                    // neither cancelled (ESC/Ctrl+C) nor ended with an error.
                    const bool turn_succeeded = !was_stopped && !agent->last_turn_failed();
                    {
                        std::lock_guard lock(ui_mutex);
                        const std::string current_id(
                            live_timeline->current_message_id());
                        const std::string reasoning_elapsed =
                            format_elapsed_compact(
                                runtime->activity_timers().elapsed(current_id)
                                    .value_or(std::chrono::seconds{0}));
                        runtime->activity_timers().stop(current_id);
                        std::string turn_elapsed;
                        if (const auto elapsed =
                                runtime->activity_timers().elapsed(user_message_id)) {
                            turn_elapsed = format_elapsed_compact(*elapsed);
                            stamp_user_turn_elapsed(
                                *runtime->messages(),
                                user_message_id,
                                turn_elapsed);
                        }
                        runtime->activity_timers().stop(user_message_id);
                        if (auto* assistant =
                                live_timeline->current(*runtime->messages())) {
                            assistant->timestamp = current_time_str();
                            if (!turn_elapsed.empty()) {
                                assistant->activity_elapsed = turn_elapsed;
                            }
                            assistant->turn_changes = std::move(*turn_changes);
                        }
                        live_timeline->finish(
                            *runtime->messages(),
                            reasoning_elapsed,
                            was_stopped);
                    }
                    animation_cv.notify_one();
                    wake_ui();
                    save_runtime_snapshot(runtime);
                    prompt_cache_watch.track(runtime);
                    if (auto next_turn = runtime->finish_turn(turn_succeeded);
                        next_turn.has_value()) {
                        submit_agent_turn(runtime,
                                          std::move(next_turn->text),
                                          std::move(next_turn->callbacks));
                    }
                    // News from forks that waited for this turn to end.
                    if (thread_forker) {
                        thread_forker->reconcile(runtime);
                        // A fork whose turn ended without delivering tells its
                        // parent why, so a failed fork is never a dead end.
                        thread_forker->turn_ended(runtime);
                    }
                },
                std::move(effective_callbacks));
          })).detach();
        } catch (const std::exception& error) {
            runtime->finish_worker();
            settle_unstarted_turn(
                runtime,
                live_timeline,
                user_message_id,
                make_warning_message(std::format(
                    "Could not start the agent worker: {}",
                    error.what())));
        }
    };

    // ── fork ──────────────────────────────────────────────────────────────────
    // The model forks its conversation into threads of this TUI. ThreadForker
    // holds the rules; these are the thread operations it runs them with.
    // A fork answers to the user as its parent does: same model selection,
    // effort and standing approvals (YOLO included). Resuming a halted fork
    // also moves it onto the parent's current provider — the one known to
    // work after a switch — with an isolated request so the two never share
    // cancel or rate-limit state.
    auto adopt_parent_model = [&](const ThreadRuntime::Ptr& parent, const ThreadRuntime::Ptr& fork) {
        const auto parent_agent = parent->agent();
        const auto fork_agent = fork->agent();
        const auto from = parent->metadata();
        // The approvals follow the parent whatever the provider does.
        fork->mutate_metadata([&](ThreadRuntimeMetadata& metadata) {
            metadata.yolo_enabled = from.yolo_enabled;
            metadata.permission_rules = from.permission_rules;
        });
        if (!parent_agent || !fork_agent) return;
        try {
            const auto provider_name = parent_agent->get_active_provider_name();
            auto base = core::llm::contains_provider(registered_providers, provider_name)
                ? provider_manager.get_provider(provider_name)
                : parent_agent->get_provider();
            if (!base) return;
            auto isolated = base->fork_for_parallel_request();
            // Keep the fork's own provider, and the record of it, when the
            // parent's cannot be cloned.
            if (!isolated) return;
            fork_agent->set_provider(isolated);
            fork_agent->set_active_provider_name(provider_name);
            fork_agent->set_active_model(parent_agent->get_active_model_name());
            // The effort the parent runs at now, as a new fork starts with it.
            fork_agent->set_effort_level(core::llm::spawned_conversation_effort(
                *isolated, fork_agent->get_active_model_name(), parent_agent->get_effort_level()));
            fork_agent->set_speed(parent_agent->speed());
        } catch (const std::exception&) {
            return;
        }
        // The record says what the fork now runs on, and only once it does.
        fork->mutate_metadata([&](ThreadRuntimeMetadata& metadata) {
            metadata.model_selection = from.model_selection;
            metadata.recent_model_selections = from.recent_model_selections;
            metadata.provider = from.provider;
            metadata.model = from.model;
        });
    };
    thread_forker = std::make_shared<ThreadForker>(thread_runtimes, ThreadForker::Port{
        .snapshot = [&](const ThreadRuntime::Ptr& runtime) { return live_session_data(runtime); },
        .workspace =
            [](const ThreadRuntime::Ptr& runtime) { return runtime->agent()->workspace_snapshot(); },
        .load = [&](std::string_view id) { return session_store->load_by_id(id); },
        .open =
            [&](const core::session::SessionData& data,
                const core::workspace::WorkspaceSnapshot& workspace,
                const ThreadRuntime::Ptr& parent) -> std::expected<ThreadRuntime::Ptr, std::string> {
            std::string error;
            if (!session_store->save(data, &error)) {
                return std::unexpected(error.empty() ? std::string("the session could not be saved")
                                                     : error);
            }
            auto opened = open_thread(data, workspace, parent->agent());
            if (!opened) {
                // No thread holds the fork, so its session would only point
                // at a worktree the forker is about to remove.
                static_cast<void>(session_store->remove(data.session_id));
                return opened;
            }
            // A fork answers to the user as its parent does: same model
            // selection, effort and standing approvals (YOLO included).
            const auto from = parent->metadata();
            (*opened)->mutate_metadata([&](ThreadRuntimeMetadata& metadata) {
                metadata.model_selection = from.model_selection;
                metadata.recent_model_selections = from.recent_model_selections;
                metadata.yolo_enabled = from.yolo_enabled;
                metadata.permission_rules = from.permission_rules;
            });
            // The model opened this tab, not the user.
            (*opened)->entrust_tab_to_model();
            wake_ui();
            return opened;
        },
        .submit =
            [&](const ThreadRuntime::Ptr& runtime, std::string prompt) {
                PendingAgentTurn pending{.text = std::move(prompt)};
                if (runtime->begin_or_queue(pending)) {
                    submit_agent_turn(runtime, std::move(pending.text), std::move(pending.callbacks));
                }
                wake_ui();
            },
        .tell =
            [](const ThreadRuntime::Ptr& runtime, core::llm::Message message) {
                const auto runtime_agent = runtime->agent();
                return runtime_agent->turn_in_progress()
                    ? runtime_agent->steer(std::move(message),
                                           core::agent::Agent::SteeringSender::Filo)
                    : runtime_agent->append_history_message(std::move(message));
            },
        .save =
            [&](const ThreadRuntime::Ptr& runtime) {
                static_cast<void>(save_runtime_snapshot(runtime));
            },
        .notify =
            [&](const ThreadRuntime::Ptr& runtime, std::string line) {
                append_runtime_history(runtime, line);
            },
        .show =
            [&](const ThreadRuntime::Ptr& runtime) {
                static_cast<void>(post_ui_task([&, runtime] {
                    if (runtime && thread_runtimes.find(runtime->session_id()) == runtime) {
                        bring_thread_tab_up(runtime);
                    }
                }));
            },
        .share_prompt =
            [](const ThreadRuntime::Ptr& parent, const ThreadRuntime::Ptr& fork) {
                fork->agent()->adopt_prompt_seed(parent->agent()->prompt_seed());
            },
        .signals = [&](std::string_view fork_id) {
            return fork_turn_signals(fork_id).value_or(core::fork::TurnSignals{});
        },
        .reopen =
            [&](std::string_view fork_id, const ThreadRuntime::Ptr& parent)
            -> std::expected<ThreadRuntime::Ptr, std::string> {
            const auto data = session_store->load_by_id(fork_id);
            if (!data) return std::unexpected("its conversation no longer exists");
            auto opened = open_thread(*data, std::nullopt, parent->agent());
            if (opened) {
                adopt_parent_model(parent, *opened);
                (*opened)->entrust_tab_to_model();
            }
            return opened;
        },
        .adopt_model = adopt_parent_model,
        .worktrees_dir = core::session::SessionStore::worktrees_dir(session_store->sessions_dir()),
        .now = [] { return core::session::SessionStore::now_iso8601(); },
        .new_id = [] { return core::session::SessionStore::generate_id(); },
    });
    fork_tool->set_host(thread_forker);
    // The conversation Filo opened with hears what its forks delivered while
    // it was closed, once the screen runs.
    static_cast<void>(post_ui_task([&, opened_with = current_runtime] {
        thread_forker->reconcile(opened_with);
    }));

    auto submit_skill_turn = [&](const std::string& text,
                                 const std::string& model_hint,
                                 const std::vector<std::string>& allowed_tools,
                                 MidTurnSubmitMode mid_turn_mode = MidTurnSubmitMode::Steer) {
        const auto resolution = core::commands::detail::resolve_skill_turn(
            model_hint,
            allowed_tools,
            active_provider_name);
        if (!resolution.warning.empty()) {
            append_history(std::format("\n⚠  {}\n", resolution.warning));
        }
        submit_or_queue_agent_turn(text, std::move(resolution.callbacks), mid_turn_mode);
    };

    auto submit_direct_shell_command = [&](std::string command) {
        if (command.empty()) {
            return;
        }
        if (agent->turn_in_progress()) {
            append_history(
                "\nℹ  Stop the active agent turn before starting a direct shell command.\n");
            return;
        }

        std::string message_id;
        std::string direct_shell_session_id;
        auto runtime = current_runtime;
        {
            std::lock_guard lock(ui_mutex);
            append_ui_message(
                *runtime->messages(),
                make_shell_command_message(command, current_time_str(), true));
            message_id = runtime->messages()->back().id;
            direct_shell_session_id = session_id;
        }
        direct_shell_animation_count.fetch_add(1, std::memory_order_release);
        reset_history_view();
        animation_cv.notify_one();
        wake_ui();

        const std::string working_dir = runtime->agent()->workspace_snapshot().primary().string();
        direct_shell_state->begin_worker();
        try {
          std::thread(core::utils::DetachedWorkTracker::track([command = std::move(command),
                     working_dir,
                     direct_shell_session_id = std::move(direct_shell_session_id),
                     message_id = std::move(message_id),
                     runtime,
                     direct_shell_state,
                     &direct_shell_animation_count,
                     &save_runtime_snapshot,
                     &update_ui_message]() mutable {
            struct WorkerCompletion {
                std::shared_ptr<DirectShellState> state;
                ~WorkerCompletion() { state->finish_worker(); }
            } completion{direct_shell_state};
            auto result = direct_shell_state->run(
                command, working_dir, std::move(direct_shell_session_id));

            if (result.exit_code != 0) {
                if (!result.output.empty() && result.output.back() != '\n') {
                    result.output.push_back('\n');
                }
                result.output += std::format("Command exited with status {}.", result.exit_code);
            }

            const std::string shell_history_content =
                make_direct_shell_history_content(command, result.output);

            direct_shell_animation_count.fetch_sub(1, std::memory_order_acq_rel);
            update_ui_message(runtime, message_id, [&](UiMessage& message) {
                if (message.type != MessageType::ShellCommand) {
                    return;
                }
                message.secondary_text = std::move(result.output);
                message.pending = false;
                message.finalized = true;
                message.stopped = result.exit_code != 0;
            });

            if (auto agent = runtime->agent()) {
                agent->append_history_message(core::llm::Message{
                    .role = "user",
                    .content = shell_history_content,
                    .synthetic = true,
                });
                save_runtime_snapshot(runtime);
            }
          })).detach();
        } catch (const std::exception& error) {
            direct_shell_state->finish_worker();
            direct_shell_animation_count.fetch_sub(1, std::memory_order_acq_rel);
            update_ui_message(runtime, message_id, [&](UiMessage& message) {
                message.secondary_text = error.what();
                message.pending = false;
                message.finalized = true;
                message.stopped = true;
            });
        }
    };

    // ── Prompt tokens ────────────────────────────────────────────────────────
    // What the draft will do on send — inline commands, `@` attachments, `#`
    // conversations, `ultrathink` — coloured in the input (tui/PromptHighlights.hpp).

    // The commands a prompt may carry anywhere. Their values are the option
    // picker's (command_value_menu), so what the picker offers is exactly what
    // a prompt may set; anything else after the name stays prose.
    struct CachedInlineCatalog {
        core::commands::InlineCommandCatalog catalog;
        std::chrono::steady_clock::time_point built_at;
    };
    std::optional<CachedInlineCatalog> inline_catalog_cache;
    auto inline_command_catalog = [&]() -> const core::commands::InlineCommandCatalog& {
        constexpr auto kTtl = std::chrono::seconds(1);
        const auto now = std::chrono::steady_clock::now();
        if (inline_catalog_cache.has_value() && now - inline_catalog_cache->built_at < kTtl) {
            return inline_catalog_cache->catalog;
        }

        std::vector<core::commands::InlineCommandSpec> specs;
        const auto add_menu = [&](std::string_view name,
                                  std::string_view description,
                                  std::vector<core::commands::InlineCommandValue> extra) {
            const auto menu = command_value_menu(name);
            if (!menu.has_value()) return;
            core::commands::InlineCommandSpec spec{
                .name = std::string(name),
                .description = std::string(description),
                .values = {},
                .current_value = menu->current_value,
            };
            for (const auto& option : menu->options) {
                spec.values.push_back({.value = option.value, .description = option.description});
            }
            spec.values.append_range(std::move(extra));
            specs.push_back(std::move(spec));
        };
        add_menu("/effort", "Reasoning effort for the turns that follow",
                 {{.value = "off", .description = "Turn reasoning off where the model allows it."}});
        add_menu("/compression", "How much tool output is condensed", {});
        add_menu("/advisor", "The model the provider consults inside a turn", {});
        specs.push_back({
            .name = "/yolo",
            .description = "Approve tool calls without asking",
            .values = {
                {.value = "on", .description = "Approve every tool call without asking."},
                {.value = "off", .description = "Ask before tools that need approval."},
            },
            .current_value = is_yolo_mode_enabled() ? "on" : "off",
        });
        if (agent) specs.push_back(core::commands::memory_inline_command(agent->memory_thread_policy()));

        inline_catalog_cache = CachedInlineCatalog{
            .catalog = core::commands::InlineCommandCatalog(std::move(specs)),
            .built_at = now,
        };
        return inline_catalog_cache->catalog;
    };

    tui::PromptTokenCache prompt_token_cache;
    auto prompt_tokens = [&](std::string_view prompt,
                             std::size_t cursor) -> const std::vector<tui::PromptToken>& {
        const auto base_dir = current_runtime->agent()->workspace_snapshot().primary();
        // Built once per scan, on the first mention: reading .agentignore is
        // only worth it when the draft names a file.
        auto classify = [base_dir, visibility = std::optional<core::workspace::PathVisibility>{}](
                            const core::context::MentionToken& mention) mutable {
            if (!visibility.has_value()) {
                visibility = core::workspace::AgentIgnorePathVisibilityFactory{}.for_root(base_dir);
            }
            return core::context::classify_mention(mention, base_dir, &*visibility);
        };
        const tui::PromptTokenSources sources{
            .commands = &inline_command_catalog(),
            .classify_mention = std::move(classify),
            .conversation_title = [&](const core::session::SessionReferenceToken& token)
                -> std::optional<std::string> {
                if (auto row = session_reference_catalogue().resolve(token)) return row->title;
                return std::nullopt;
            },
            .note_title = [&](const core::notes::NoteReferenceToken& token) -> std::optional<std::string> {
                if (auto row = note_reference_catalogue().resolve(token)) return row->title;
                return std::nullopt;
            },
            .ultrathink = true,
        };
        return prompt_token_cache.tokens(prompt, cursor, sources);
    };

    // A command just changed a current value the chips show.
    auto forget_prompt_tokens = [&]() {
        inline_catalog_cache.reset();
        prompt_token_cache.invalidate();
    };

    // The inline picker: command names typed mid-prompt, then their values.
    struct InlineCommandSnapshot {
        std::optional<core::commands::ActiveInlineCommand> active;
        std::vector<core::commands::InlineCommandSuggestion> suggestions;
    };

    auto current_inline_command_snapshot = [&]() -> InlineCommandSnapshot {
        InlineCommandSnapshot snapshot;
        const auto& catalog = inline_command_catalog();
        snapshot.active = core::commands::find_active_inline_command(
            input_text,
            static_cast<std::size_t>(std::max(input_cursor_position, 0)),
            catalog);
        if (snapshot.active.has_value()) {
            snapshot.suggestions = core::commands::suggest_inline_commands(
                *snapshot.active, catalog, kMaxAutocompleteSuggestions);
        }
        if (snapshot.suggestions.empty()) snapshot.active.reset();
        return snapshot;
    };

    // A new list starts on the value the setting has now.
    auto sync_inline_command_picker = [&](const InlineCommandSnapshot& snapshot) {
        const std::string key = snapshot.active.has_value()
            ? std::format("{}|{}", snapshot.active->replace_begin, snapshot.active->query)
            : std::string{};
        const bool fresh = key != inline_command_picker.key;
        inline_command_picker.sync(key, static_cast<int>(snapshot.suggestions.size()));
        if (!fresh) return;
        const auto current = std::ranges::find_if(
            snapshot.suggestions, &core::commands::InlineCommandSuggestion::current);
        if (current != snapshot.suggestions.end()) {
            inline_command_picker.selected =
                static_cast<int>(current - snapshot.suggestions.begin());
        }
    };

    auto inline_command_picker_visible = [&](const InlineCommandSnapshot& snapshot) {
        return snapshot.active.has_value() && !inline_command_picker.suppressed;
    };

    // Enter completes a name, and a value that is not typed out yet; on a
    // finished value it sends, so `/effort high` + Enter does not stall.
    auto inline_command_accepts_on_enter = [&](const InlineCommandSnapshot& snapshot) {
        const auto& active = *snapshot.active;
        if (active.part == core::commands::ActiveInlineCommand::Part::Name) return true;
        const auto& selected =
            snapshot.suggestions[static_cast<std::size_t>(inline_command_picker.selected)];
        const std::string_view typed = std::string_view(input_text).substr(
            active.replace_begin, active.replace_end - active.replace_begin);
        return selected.insertion != typed;
    };

    auto accept_selected_inline_command = [&]() -> bool {
        auto snapshot = current_inline_command_snapshot();
        sync_inline_command_picker(snapshot);
        if (!inline_command_picker_visible(snapshot)) return false;
        const auto& suggestion =
            snapshot.suggestions[static_cast<std::size_t>(inline_command_picker.selected)];
        const auto completed = core::commands::apply_inline_completion(
            input_text, *snapshot.active, suggestion.insertion);
        input_text = completed.text;
        input_cursor_position = static_cast<int>(completed.cursor);
        inline_command_picker.clear();
        wake_ui();
        return true;
    };

    auto inline_command_picker_title = [&](const InlineCommandSnapshot& snapshot) -> std::string {
        if (snapshot.active->part == core::commands::ActiveInlineCommand::Part::Name) {
            return "INLINE COMMANDS";
        }
        std::string title = snapshot.active->command.substr(1);
        std::ranges::transform(title, title.begin(), [](unsigned char ch) {
            return static_cast<char>(std::toupper(ch));
        });
        return title;
    };

    // ── Input component ──────────────────────────────────────────────────────
    auto input_option = InputOption();
    input_option.transform = [](InputState state) {
        if (state.is_placeholder) {
            return state.element | color(ColorTextMuted);
        }
        return state.element | color(tui::ColorYellowBright);
    };
    input_option.multiline = false;
    input_option.cursor_position = &input_cursor_position;

    auto submit_composer_input = [&](SubmitGesture gesture) {
        // If permission overlay is active, ignore normal input submission
        {
            std::lock_guard lock(ui_mutex);
            if (thread_modals.question_visible(session_id)
                || thread_modals.permission_visible(session_id)
                || model_picker_state.active
                || model_provider_picker_state.active
                || provider_model_picker_state.active
                || command_option_picker_state.active
                || provider_picker_state.active
                || review_picker_state.active
                || local_model_picker_state.active
                || rewind_picker_state.active
                || code_block_runner.active()
                || conversation_search_state.active
                || settings_panel_state.active
                || remote_activity_panel_state.active
                || status_quick_pick_state.active
                || prompts_picker_state.active
                || bookmarks_panel_state.active
                || file_picker_state.active
                || session_picker_state.active
                || notes_panel_state.active) return;
        }
        // A pending prompt edit owns Enter: it rewinds and resends the edited
        // text, never runs it as a command.
        if (message_edit) {
            commit_message_edit();
            return;
        }
        if (input_text.empty()) return;
        std::string text = input_text;
        input_text.clear();
        input_cursor_position = 0;
        prompt_history.save(prompt_history_scope(), text);

        const MidTurnSubmitMode submit_mode = resolve_mid_turn_submit(
            parse_mid_turn_submit_mode(config.mid_turn_submit), gesture);

        // /remote takes no arguments; tolerate trailing whitespace/arguments
        // so it behaves like every other picker-advertised command.
        const std::string_view trimmed_command = trim_ascii(text);
        if (opts.remote_mcp_server_enabled
            && (trimmed_command == "/remote"
                || trimmed_command.starts_with("/remote "))) {
            {
                std::lock_guard lock(ui_mutex);
                remote_activity_panel_state.active = true;
                remote_activity_panel_state.selected = 0;
                status_quick_pick_state.active = false;
            }
            wake_ui();
            return;
        }

        const auto origin_runtime = current_runtime;
        core::commands::CommandContext ctx{
            .text             = text,
            .clear_input_fn   = []() {},
            .append_history_fn = [origin_runtime, &append_runtime_history](const std::string& str) {
                append_runtime_history(origin_runtime, str);
            },
            .append_assistant_sections_fn =
                [origin_runtime, &ui_mutex, &wake_ui](const std::string& text,
                                                      std::vector<core::llm::DisplaySection> sections) {
                    std::lock_guard lock(ui_mutex);
                    auto message = make_assistant_message(text, current_time_str(), false);
                    message.sections = std::move(sections);
                    append_ui_message(*origin_runtime->messages(), std::move(message));
                    wake_ui();
                },
            .agent            = origin_runtime->agent(),
            .session_stats_registry = session_stats_registry,
            .clear_screen_fn  = clear_screen,
            .quit_fn          = screen.ExitLoopClosure(),
            .model_status_fn  = describe_models,
            .switch_model_fn  = switch_provider,
            .refresh_providers_fn = apply_active_profile_live,
            .profile_status_fn = profile_status,
            .switch_profile_fn = switch_profile,
            .effort_status_fn = describe_effort,
            .switch_effort_fn = switch_effort,
            .advisor_status_fn = describe_advisor,
            .switch_advisor_fn = switch_advisor,
            .fast_mode_status_fn = describe_fast_mode,
            .switch_fast_mode_fn = switch_fast_mode,
            .compression_status_fn = describe_compression,
            .switch_compression_fn = switch_compression,
            .open_model_picker_fn = open_model_picker,
            .open_command_option_picker_fn = open_command_option_picker,
            .open_directory_picker_fn = open_workspace_directory_picker,
            .open_settings_picker_fn = open_settings_picker,
            .open_settings_category_fn = open_settings_category,
            .open_threads_picker_fn = open_threads_picker,
            .open_sessions_picker_fn = open_sessions_picker,
            .start_new_thread_fn = [&]() {
                if (const auto err = start_new_thread(); err.has_value()) {
                    append_history(std::format("\n✗  {}\n", *err));
                }
            },
            .open_prompts_picker_fn = open_prompts_picker,
            .resume_session_fn = [&](std::string_view id_or_idx) {
                // Prefer an already-loaded runtime: its in-memory state is
                // authoritative, and a brand-new thread may not exist on
                // disk yet. Only fall back to the store for cold sessions.
                if (!id_or_idx.empty()) {
                    if (auto runtime = thread_runtimes.find(id_or_idx)) {
                        switch_thread_tab(runtime);
                        return;
                    }
                }
                const auto data_opt = id_or_idx.empty()
                    ? session_store->load_most_recent()
                    : session_store->load(id_or_idx);
                if (!data_opt.has_value()) {
                    append_history(std::format(
                        "\n\xe2\x9c\x97  Session '{}' not found. Use /sessions to list available sessions.\n",
                        id_or_idx.empty() ? std::string("most recent") : std::string(id_or_idx)));
                    return;
                }
                if (const auto resume_error = resume_session(*data_opt);
                    resume_error.has_value()) {
                    append_history(std::format("\n✗  {}\n", *resume_error));
                }
            },
            .rename_session_fn = [&](std::string_view new_name) {
                return rename_thread(current_runtime->session_id(), new_name);
            },
            // With tabs on screen the name is edited on its tab; otherwise
            // the composer offers `/rename <name>` to edit and send.
            .begin_rename_fn = [&]() {
                if (thread_tabs_visible()) {
                    begin_thread_tab_rename(current_runtime->session_id());
                    return true;
                }
                const auto metadata = current_runtime->metadata();
                input_text = "/rename "
                    + (metadata.auto_thread_name ? std::string{} : metadata.thread_name);
                input_cursor_position = static_cast<int>(input_text.size());
                wake_ui();
                return true;
            },
            .session_name_fn = [&]() {
                std::lock_guard lock(ui_mutex);
                return session_name;
            },
            .bookmark_conversation_fn = bookmark_conversation,
            .remove_conversation_bookmark_fn = remove_conversation_bookmark,
            .open_reply_bookmarks_fn = open_reply_bookmarks,
            .open_bookmarks_panel_fn = show_bookmarks_panel,
            .open_provider_picker_fn = [&](std::vector<std::string> providers,
                                           std::function<void(std::optional<std::string>)> on_select) {
                std::lock_guard lock(ui_mutex);
                provider_picker_state.active   = true;
                provider_picker_state.selected  = 0;
                provider_picker_state.providers = std::move(providers);
                provider_picker_state.on_select = std::move(on_select);
                wake_ui();
            },
            .open_review_picker_fn = open_review_picker,
            .dispatch_async_fn = [](std::function<void()> task) {
                std::thread(core::utils::DetachedWorkTracker::track(std::move(task))).detach();
            },
            .settings_status_fn = settings_status,
            .yolo_mode_enabled_fn = is_yolo_mode_enabled,
            .set_yolo_mode_enabled_fn = set_yolo_mode_enabled,
            .tool_rules = {
                .list = list_tool_rules,
                .add = add_tool_rule,
                .remove = remove_tool_rule,
                .clear = clear_tool_rules,
            },
            .fork_session_fn = fork_session,
            .open_rewind_picker_fn = open_rewind_menu,
            .suspend_tui_fn   = [&](std::function<void()> task) {
                // Suspends the TUI loop and restores standard I/O for the duration of the task.
                auto closure = screen.WithRestoredIO(lending_terminal(task));
                closure();
            },
            .latest_assistant_output_fn = latest_completed_assistant_output,
            .history_store_fn = history_store,
            .clear_history_fn = [&]() {
                prompt_history.clear();
            },
            // Skill commands (SkillCommand) use this to inject an expanded
            // prompt as a full agent turn with TUI message cards and tool
            // activity panels, identical to normal user input.
            .send_user_message_fn = [&, submit_mode](const std::string& message) {
                submit_or_queue_agent_turn(message, {}, submit_mode);
            },
            .set_review_activity_fn = [origin_runtime, &apply_review_activity, &submit_agent_turn](
                                         bool active, const std::string& hint) {
                bool should_finish_turn = false;
                if (!active) {
                    const auto snap = origin_runtime->review_activity();
                    should_finish_turn = snap.active && snap.owns_turn;
                }
                apply_review_activity(origin_runtime, active, hint);
                if (should_finish_turn) {
                    origin_runtime->mutate_review_activity([](ReviewActivity& state) {
                        state.owns_turn = false;
                    });
                    if (auto next = origin_runtime->finish_turn(true); next.has_value()) {
                        submit_agent_turn(origin_runtime,
                                          std::move(next->text),
                                          std::move(next->callbacks));
                    }
                }
            },
            .review_progress_fn = [origin_runtime, &apply_review_progress](
                                      const core::review::Progress& progress) {
                apply_review_progress(origin_runtime, progress);
            },
            .send_user_skill_message_fn = [&, submit_mode](const std::string& skill_text,
                                                            const std::string& model_hint,
                                                            const std::vector<std::string>& allowed_tools) {
                submit_skill_turn(skill_text, model_hint, allowed_tools, submit_mode);
            },
            .list_todos_fn = list_todos,
            .add_todo_fn = add_todo,
            .set_todo_completed_fn = set_todo_completed,
            .remove_todo_fn = remove_todo,
            .clear_completed_todos_fn = clear_completed_todos,
            .current_goal_fn = current_goal,
            .set_goal_fn = set_goal,
            .set_goal_status_fn = set_goal_status,
            .clear_goal_fn = clear_goal,
            .goal_engine_fn = goal_engine_accessor,
            .save_goal_graph_fn = save_session_snapshot,
            .list_mcp_servers_fn = list_mcp_servers,
            .add_mcp_server_fn = add_mcp_server,
            .remove_mcp_server_fn = remove_mcp_server,
            .login_mcp_server_fn = login_mcp_server,
            .logout_mcp_server_fn = logout_mcp_server,
            .list_active_terminals_fn = list_active_terminals,
            .stop_active_terminal_fn = stop_active_terminal,
            .direct_shell_command_fn = submit_direct_shell_command,
            .open_code_block_runner_fn = open_code_blocks,
            .open_diff_comparer_fn = open_changes,
            .open_document_fn = open_document_command,
            .revert_turn_files_fn = revert_latest_turn_files,
            .change_workspace_root_fn = change_workspace_root,
            .remove_workspace_directory_fn = remove_workspace_directory,
            .steering_policy_fn = [&]() {
                return agent ? agent->session_context_snapshot().steering_policy : core::context::SteeringPolicy{};
            },
            .set_steering_policy_fn = [&](core::context::SteeringPolicy pol) -> core::commands::CommandOperationResult {
                if (!agent) {
                    return {.ok = false, .message = "No active agent session."};
                }
                apply_steering_policy(pol);
                return {.ok = true, .message = std::format("Steering policy set to {}.", pol.format())};
            },
            .open_steering_picker_fn = open_steering_picker,
            .open_notes_panel_fn = open_notes,
            .set_work_mode_fn = set_work_mode,
        };

        bind_memory_commands(ctx);

        // Inline commands are applied first, each exactly as if typed on its
        // own line; the rest of the prompt is what the model receives.
        if (auto inline_commands = core::commands::extract_inline_commands(
                text, inline_command_catalog());
            !inline_commands.invocations.empty()) {
            for (const auto& invocation : inline_commands.invocations) {
                ctx.text = invocation.command_line();
                cmd_executor.try_execute(ctx.text, ctx);
            }
            forget_prompt_tokens();
            text = std::move(inline_commands.prompt);
            if (text.empty()) return;
            ctx.text = text;
        }
        if (cmd_executor.try_execute(text, ctx)) return;

        // Only a prompt the user typed can say `ultrathink`: skill bodies and
        // command-built prompts never raise effort.
        core::agent::Agent::TurnCallbacks typed_callbacks;
        if (core::llm::ultrathink_requested(text)) {
            typed_callbacks.effort_floor = core::llm::kUltrathinkEffort;
        }
        submit_or_queue_agent_turn(std::move(text), std::move(typed_callbacks), submit_mode);
    };

    input_option.on_enter = [&]() {
        submit_composer_input(SubmitGesture::Default);
    };

    // Ctrl+G — hand the draft to the configured prompt editor.
    auto apply_editor_outcome = [&](const editor::EditorOutcome& outcome) {
        if (outcome.text.has_value()) {
            input_text = normalize_newlines(*outcome.text);
            input_cursor_position = static_cast<int>(input_text.size());
        }
        if (outcome.notice.has_value()) {
            append_history(std::format(
                "\n{}  {}\n",
                outcome.notice->success ? "✓" : "✗",
                outcome.notice->message));
        }
        wake_ui();
    };

    // True while a dialog or picker owns the screen, so a global shortcut must
    // not launch something behind it.
    auto modal_owns_screen_locked = [&]() {
        return thread_modals.question_visible(session_id)
            || thread_modals.permission_visible(session_id)
            || model_picker_state.active
            || model_provider_picker_state.active
            || provider_model_picker_state.active
            || command_option_picker_state.active
            || provider_picker_state.active
            || review_picker_state.active
            || local_model_picker_state.active
            || rewind_picker_state.active
            || code_block_runner.active()
            || conversation_search_state.active
            || file_picker_state.active
            || settings_panel_state.active;
    };
    auto modal_owns_screen = [&]() {
        std::lock_guard lock(ui_mutex);
        return modal_owns_screen_locked();
    };
    auto blocks_status_quick_pick_locked = [&]() {
        return modal_owns_screen_locked() || session_picker_state.active
            || notes_panel_state.active || prompts_picker_state.active
            || bookmarks_panel_state.active
            || (authentication_recovery_state.active
                && authentication_recovery_state.active->runtime == current_runtime);
    };

    auto open_external_editor = [&]() -> bool {
        if (modal_owns_screen()) {
            return true;
        }

        // Terminal backends answer inline; detached ones report through
        // take_outcome() once the user is done in the other application.
        if (const auto outcome = external_editor.open(config.prompt_editor, input_text)) {
            apply_editor_outcome(*outcome);
        } else {
            wake_ui();  // Draw the overlay while the detached session runs.
        }
        return true;
    };

    // The comparer counterpart of open_external_editor: same guard, but the
    // payload is what the turns changed rather than the current draft.
    auto open_diff_comparer = [&](core::commands::ChangesScope scope) -> bool {
        if (modal_owns_screen()) {
            return true;
        }
        if (const auto result = open_changes(scope); !result.ok && !result.message.empty()) {
            append_history(std::format("\n✗  {}\n", result.message));
        }
        return true;
    };

    auto execute_selected_command = [&]() -> bool {
        auto snapshot = current_command_snapshot();
        sync_command_picker(snapshot);
        if (!snapshot.active.has_value() || snapshot.suggestions.empty()) {
            return false;
        }

        const auto& suggestion =
            snapshot.suggestions[static_cast<std::size_t>(command_picker.selected)];
        const auto completed = core::commands::apply_command_completion(
            input_text, *snapshot.active, suggestion.insertion_text);
        input_text = completed.text;
        input_cursor_position = static_cast<int>(completed.cursor);
        command_picker.key.clear();
        command_picker.selected = 0;
        input_option.on_enter();
        return true;
    };

    auto quit_confirm_active = [&]() -> bool {
        if (quit_confirm_key.empty()) {
            return false;
        }
        if (std::chrono::steady_clock::now() > quit_confirm_deadline) {
            quit_confirm_key.clear();
            quit_confirm_deadline = std::chrono::steady_clock::time_point::min();
            return false;
        }
        return true;
    };

    auto reset_quit_confirm = [&]() {
        quit_confirm_key.clear();
        quit_confirm_deadline = std::chrono::steady_clock::time_point::min();
    };

    // Second consecutive press of the same key within the confirmation window
    // confirms the quit; any first (or mismatched) press arms it and shows the
    // "Press <key> again to quit" footer hint instead.
    auto confirm_quit_or_arm = [&](std::string_view key_label) -> bool {
        if (quit_confirm_active() && quit_confirm_key == key_label) {
            return true;
        }
        quit_confirm_key = key_label;
        quit_confirm_deadline = std::chrono::steady_clock::now() + kExitConfirmWindow;
        wake_ui();
        return false;
    };

    auto input_component = PromptInput(
        &input_text, "Ask anything", input_option,
        [&](std::string_view content, std::size_t cursor) {
            return tui::prompt_input_spans(prompt_tokens(content, cursor));
        },
        // Fullscreen: FTXUI sizes the frame from Terminal::Size() right after
        // this render, so the cap always matches the frame it is drawn in.
        [&]() {
            return prompt_input_max_visible_lines(
                Terminal::Size().dimy, ui_input_height_percent);
        },
        // Past the draft's own rows each wheel gesture recalls one prompt,
        // like Up/Down, but only while that replaces nothing the user typed;
        // with a typed draft it scrolls the transcript instead. The rest of a
        // gesture is still claimed, so a gesture never moves both.
        [&, gate = WheelStepGate{}](int direction) mutable {
            if (!prompt_history.owns_input(prompt_history_scope(), input_text)) {
                return false;
            }
            if (gate.admit(direction, WheelStepGate::Clock::now())) {
                static_cast<void>(direction < 0 ? navigate_history_prev()
                                                : navigate_history_next());
            }
            return true;
        });
    // One visible PromptInput, bound to the visible thread's composer. Drafts
    // for hidden threads live on ThreadRuntime and are exchanged on tab switch.
    // Question editors live on ThreadModalHost and are dispatched manually.
    // Putting them in the FTXUI tree would leak a hidden thread's input
    // component into the visible session (the FTXUI Modal anti-pattern).
    auto input_stack = input_component;
    std::size_t history_snapshot_revision = 0;
    auto history_snapshot = std::make_shared<const std::vector<UiMessage>>();
    auto history_component = Make<HistoryComponent>(
        std::function<HistoryComponent::MessageSnapshot()>{[&]() {
            const auto revision = ui_state_revision.load(std::memory_order_acquire);
            if (history_snapshot_revision != revision) {
                std::lock_guard lock(ui_mutex);
                history_snapshot =
                    std::make_shared<const std::vector<UiMessage>>(*selected_messages);
                history_snapshot_revision = revision;
            }
            return history_snapshot;
        }},
        std::cref(animation_tick),
        [&]() {
            return ConversationRenderOptions{
                .show_timestamps = ui_show_timestamps,
                .show_spinner = ui_show_spinner.load(std::memory_order_relaxed),
                .expand_system_details = tool_output_expanded,
                .expand_tool_results = tool_output_expanded,
                .show_reasoning = ui_show_reasoning,
                .show_diff_comparer_affordance = diff_comparer_is_external,
                .show_document_affordance = true,
                .editing_user_message_id = message_edit ? message_edit->message_id : std::string{},
                .tool_result_preview_max_lines = kToolResultPreviewMaxLines,
                // scroll_pos set by component
                .scroll_anchor = nullptr,
                .activity_elapsed = [&current_runtime](std::string_view message_id) {
                    const auto elapsed =
                        current_runtime->activity_timers().elapsed(message_id);
                    return elapsed.has_value() ? format_elapsed_compact(*elapsed) : std::string{};
                },
                .waiting_on_delegates = [&current_runtime]() {
                    return turn_waits_on_delegates(*current_runtime);
                },
            };
        }
    );
    reset_history_view = [history_component]() {
        history_component->ResetToBottom();
    };
    reveal_transcript_message = [history_component](std::string message_id) {
        history_component->RevealMessage(std::move(message_id));
    };
    reveal_transcript_changes =
        [history_component, &ui_mutex, &selected_messages](
            const std::vector<std::string>& keys,
            std::optional<std::size_t> message_index) {
            history_component->ExpandDisclosures(keys);
            if (!message_index.has_value()) {
                return;
            }
            std::size_t message_count = 0;
            {
                std::lock_guard lock(ui_mutex);
                message_count = selected_messages->size();
            }
            history_component->JumpToMessage(*message_index, message_count);
        };
    history_component->SetLinkOpener([&open_link, &modal_owns_screen](std::string_view href) {
        if (!modal_owns_screen()) open_link(href);
    });

    // A file row's affordance opens just that change in the configured
    // comparer, unless a dialog or picker owns the screen.
    history_component->SetFileChangeActionOpener(
        [&open_file_change, &modal_owns_screen](std::string_view key) {
            if (!modal_owns_screen()) {
                open_file_change(key);
            }
        });

    // A double-click (or Option-click) on a sent prompt asks to edit it, the
    // transcript's counterpart of the tab rename gesture.
    history_component->SetUserMessageEditOpener(
        [&begin_message_edit, &modal_owns_screen](std::string_view key) {
            if (!modal_owns_screen()) {
                begin_message_edit(user_message_id_from_key(key));
            }
        });

    // The banner popovers drop over the transcript and the document pane sits
    // beside it (or replaces it): the wheel and clicks there are theirs, as
    // the wheel over the prompt is the prompt's.
    // Boxes are reset every frame, so a closed popover covers nothing.
    history_component->SetPointerCover(
        [&mcp_servers_popover_box, &agents_visualizer_popover_box, &status_quick_pick_box,
         &thread_tab_menu_box, &document_pane, &prompt_input_box](int x, int y) {
            return mcp_servers_popover_box.Contain(x, y)
                || agents_visualizer_popover_box.Contain(x, y)
                || status_quick_pick_box.Contain(x, y)
                || thread_tab_menu_box.Contain(x, y)
                || (document_pane.open && document_pane.pane_box.Contain(x, y))
                || prompt_input_box.Contain(x, y);
        });

    auto navigate_thread_tabs = [&](ThreadTabShortcut shortcut) {
        // Several keypresses can arrive between renders. Resolve each one
        // against the live selection in the same queue order as the banner.
        const auto tabs = thread_runtimes.ordered_snapshot();
        if (tabs.size() < 2) return;
        using Kind = ThreadTabShortcut::Kind;
        if (shortcut.kind == Kind::Number) {
            if (shortcut.number >= 1 && shortcut.number <= tabs.size()) {
                switch_thread_tab(tabs[shortcut.number - 1]);
            }
            return;
        }
        const auto current = std::ranges::find(tabs, current_runtime);
        if (current == tabs.end()) return;
        const auto index = static_cast<std::size_t>(current - tabs.begin());
        const auto step = shortcut.kind == Kind::Next ? 1 : tabs.size() - 1;
        switch_thread_tab(tabs[(index + step) % tabs.size()]);
    };

    // ── Event handling ───────────────────────────────────────────────────────
    // Between the terminal's bracketed-paste markers every key is pasted text.
    bool bracketed_paste_open = false;
    auto component = CatchEvent(input_stack, [&](Event event) {
        // The transcript sits above this handler and answers a few mouse events
        // first, but never one that starts a selection (claiming a press
        // cancels it), so every press FTXUI can select from is seen here.
        selection_drag.observe(event);
        // FTXUI suspends Filo on Ctrl+Z; the shell it returns to may draw
        // over the pictures the terminal was showing.
        if (event == Event::CtrlZ) forget_terminal_images();
        reset_double_escape_on_non_escape(double_escape_state, event);
        if (event == Event::Special("\x1B[200~")) {
            bracketed_paste_open = true;
            // Pasted digits belong to the composer, never to a quick-pick.
            std::lock_guard lock(ui_mutex);
            status_quick_pick_state.active = false;
        } else if (event == Event::Special("\x1B[201~")) {
            bracketed_paste_open = false;
        }

        // A detached editor session owns the prompt: apply its result as soon
        // as it lands, and swallow every key except the cancel gesture.
        if (auto outcome = external_editor.take_outcome()) {
            apply_editor_outcome(*outcome);
            return true;
        }
        if (external_editor.busy()) {
            if (event == Event::Escape || is_ctrl_c_event(event)) {
                external_editor.cancel();
            }
            return true;
        }

        // A detached comparer session owns the keys the same way until the
        // review ends; its result is the reviewer's comments, if any.
        if (auto outcome = diff_comparer.take_outcome()) {
            apply_comparer_outcome(*outcome);
            return true;
        }
        if (diff_comparer.busy()) {
            if (event == Event::Escape || is_ctrl_c_event(event)) {
                diff_comparer.cancel();
            }
            return true;
        }
        if (auto outcome = notes_editor.take_outcome()) {
            apply_note_editor_outcome(*outcome);
            return true;
        }
        if (notes_editor.busy()) {
            if (event == Event::Escape || is_ctrl_c_event(event)) {
                notes_editor.cancel();
            }
            return true;
        }

        // A prompt a worker handed back (a cancelled cold-cache send) lands
        // in the composer of its own thread once that thread is on screen.
        if (auto returned = current_runtime->take_returned_prompt()) {
            input_text = input_text.empty()
                ? std::move(*returned)
                : std::move(*returned) + "\n" + input_text;
            input_cursor_position = static_cast<int>(input_text.size());
        }

        // A pending prompt edit cannot outlive its thread or survive a turn
        // starting. Thread switches restore the draft before adopting another
        // composer; an in-place session change must restore it here.
        if (message_edit && message_edit->session_id != current_runtime->session_id()) {
            cancel_message_edit();
        }
        if (message_edit && current_runtime->turn_active()) {
            cancel_message_edit();
        }

        // A refresh notification is not input, and must not be reported as
        // handled either — see is_refresh_notification. Returning here also
        // keeps it away from the modal handlers below, which claim every event
        // and would requeue it from inside the same FTXUI task drain.
        // Keep asynchronous editor/comparer outcomes above this guard.
        if (is_refresh_notification(event)) {
            return false;
        }

        // ── Thread tabs: renaming in place, and the tab menu ─────────────────
        // Both come before every other handler: while one is open it is what
        // the user is talking to.
        // The tab went away meanwhile: its thread closed, or the tabs did.
        const bool thread_tabs_shown = thread_tabs_visible();
        if (thread_tab_rename
            && (!thread_tabs_shown || !thread_runtimes.find(thread_tab_rename->session_id))) {
            thread_tab_rename.reset();
        }
        if (thread_tab_menu.active
            && (!thread_tabs_shown || !thread_runtimes.find(thread_tab_menu.session_id))) {
            thread_tab_menu.active = false;
        }
        if (thread_tab_rename && !event.is_mouse()) {
            // A pasted line break must not save a half-pasted name.
            const Event key = bracketed_paste_open && event == Event::Return
                ? Event::Character(' ')
                : event;
            const auto outcome = handle_inline_edit_event(thread_tab_rename->edit, key);
            if (outcome == InlineEditResult::Commit) {
                commit_thread_tab_rename();
            } else if (outcome == InlineEditResult::Cancel) {
                thread_tab_rename.reset();
            }
            wake_ui();
            return true;
        }
        if (thread_tab_rename && event.mouse().motion == Mouse::Pressed
            && (event.mouse().button == Mouse::Left || event.mouse().button == Mouse::Right
                || event.mouse().button == Mouse::Middle)) {
            const auto& mouse = event.mouse();
            const Box* field = thread_tab_hitbox(thread_tab_rename->session_id);
            if (field && field->Contain(mouse.x, mouse.y)) {
                if (mouse.button == Mouse::Left) {
                    // The field starts after the tab's leading space.
                    place_inline_edit_cursor(thread_tab_rename->edit,
                                             mouse.x - field->x_min - 1,
                                             thread_tab_edit_width(thread_tab_rename->edit));
                    wake_ui();
                }
                return true;
            }
            // A click anywhere else saves the name, then does what it does.
            commit_thread_tab_rename();
        }

        std::string dismissed_thread_tab_menu;
        if (thread_tab_menu.active) {
            const std::string menu_session_id = thread_tab_menu.session_id;
            const auto outcome = handle_thread_tab_menu_event(
                thread_tab_menu, event, thread_tab_menu_box, thread_tab_menu_row_boxes);
            if (!thread_tab_menu.active) wake_ui();
            if (outcome.chosen) {
                switch (*outcome.chosen) {
                    case ThreadTabMenuAction::Rename:
                        begin_thread_tab_rename(menu_session_id);
                        break;
                    case ThreadTabMenuAction::Bookmark: {
                        const auto catalogue = active_thread_catalogue();
                        const auto info = std::ranges::find(
                            catalogue, menu_session_id, &core::session::SessionInfo::session_id);
                        if (info != catalogue.end()) {
                            append_history(std::format(
                                "\n{}\n", toggle_conversation_bookmark(*info).status));
                        }
                        break;
                    }
                    case ThreadTabMenuAction::Close:
                        if (const auto error = close_thread(menu_session_id)) {
                            append_history(std::format("\n\xe2\x9c\x97  {}\n", *error));
                        }
                        break;
                }
                return true;
            }
            if (outcome.consumed) {
                wake_ui();
                return true;
            }
            if (!thread_tab_menu.active) dismissed_thread_tab_menu = menu_session_id;
        }

        // The topmost popover gets the event before the document pane and
        // controls under it. An outside press dismisses it and passes through.
        const auto badge_at = [&](int x, int y) -> std::optional<tui::StatusPopoverKind> {
            if (mode_badge_box.Contain(x, y)) return tui::StatusPopoverKind::Mode;
            if (provider_badge_box.Contain(x, y)) return tui::StatusPopoverKind::Provider;
            if (model_badge_box.Contain(x, y)) return tui::StatusPopoverKind::Model;
            if (effort_badge_box.Contain(x, y)) return tui::StatusPopoverKind::Effort;
            if (context_status_box.Contain(x, y)) return tui::StatusPopoverKind::Context;
            return std::nullopt;
        };
        const auto status_box_at = [&](int x, int y) -> const Box* {
            for (const Box* box : {&mode_badge_box, &provider_badge_box, &model_badge_box,
                                   &effort_badge_box, &usage_status_box, &review_status_box,
                                   &remote_activity_pill_box, &security_status_box,
                                   &workspace_status_box, &context_status_box}) {
                if (box->Contain(x, y)) return box;
            }
            return nullptr;
        };
        std::optional<tui::StatusPopoverKind> open_badge;
        std::optional<std::string> apply_value;
        tui::StatusPopoverKind apply_kind = tui::StatusPopoverKind::Model;
        bool consumed = false;
        bool redraw = false;
        {
            std::lock_guard lock(ui_mutex);
            const bool blocked = (status_quick_pick_state.active || event.is_mouse())
                && blocks_status_quick_pick_locked();
            if (blocked) {
                status_quick_pick_state.active = false;
                hovered_status_box = nullptr;
            } else if (event.is_mouse()) {
                const auto& mouse = event.mouse();
                const Box* hovered = status_box_at(mouse.x, mouse.y);
                redraw = hovered_status_box != hovered;
                hovered_status_box = hovered;
                const auto over = badge_at(mouse.x, mouse.y);
                if (over && mouse.button == Mouse::Left && mouse.motion == Mouse::Pressed) {
                    if (status_quick_pick_state.active && status_quick_pick_state.kind == *over) {
                        status_quick_pick_state.active = false;
                    } else {
                        open_badge = over;
                    }
                    consumed = true;
                }
            }
            if (!consumed && status_quick_pick_state.active) {
                apply_kind = status_quick_pick_state.kind;
                consumed = tui::handle_status_quick_pick_event(
                    status_quick_pick_state, event, status_quick_pick_box,
                    status_quick_pick_row_boxes, apply_value);
                redraw = redraw || !status_quick_pick_state.active;
            }
        }
        if (open_badge) {
            open_status_quick_pick(*open_badge);
            return true;
        }
        if (apply_value) {
            switch (apply_kind) {
                case tui::StatusPopoverKind::Mode:
                    switch_agent_mode(*apply_value);
                    break;
                case tui::StatusPopoverKind::Effort:
                    append_history("\n" + switch_effort(*apply_value) + "\n");
                    break;
                case tui::StatusPopoverKind::Context: {
                    const auto origin_runtime = current_runtime;
                    agent->compact_history_async(
                        [origin_runtime, &append_runtime_history](const std::string& str) {
                            append_runtime_history(origin_runtime, str);
                        });
                    break;
                }
                case tui::StatusPopoverKind::Provider:
                case tui::StatusPopoverKind::Model:
                    append_model_switch_result(apply_model_selector(*apply_value, true));
                    break;
            }
        }
        if (redraw || consumed) wake_ui();
        if (consumed) return true;

        if (event.is_mouse()
            && event.mouse().button == Mouse::Left
            && event.mouse().motion == Mouse::Pressed
            && mcp_servers_status_box.Contain(event.mouse().x, event.mouse().y)) {
            {
                std::lock_guard lock(ui_mutex);
                mcp_servers_panel_state = {.active = !mcp_servers_panel_state.active};
                workspace_details_panel_state.active = false;
                usage_details_panel_active = false;
                review_details_panel_active = false;
                agents_visualizer_panel_state.active = false;
                remote_activity_panel_state.active = false;
            }
            wake_ui();
            return true;
        }

        if (event.is_mouse()
            && event.mouse().button == Mouse::Left
            && event.mouse().motion == Mouse::Pressed
            && security_status_box.Contain(event.mouse().x, event.mouse().y)) {
            {
                std::lock_guard lock(ui_mutex);
                const bool was_open = workspace_details_panel_state.active
                    && workspace_details_panel_state.security;
                workspace_details_panel_state = {.active = !was_open, .security = true};
                mcp_servers_panel_state.active = false;
                usage_details_panel_active = false;
                review_details_panel_active = false;
                agents_visualizer_panel_state.active = false;
                remote_activity_panel_state.active = false;
            }
            wake_ui();
            return true;
        }

        if (event.is_mouse()) {
            // Which tab the pointer is over: the banner names its gestures.
            const auto& mouse = event.mouse();
            const std::size_t target_count = std::min(
                thread_tab_hitboxes.size(),
                thread_tab_session_ids.size());
            std::optional<std::size_t> target;
            for (std::size_t i = 0; i < target_count; ++i) {
                if (thread_tab_hitboxes[i].Contain(mouse.x, mouse.y)) {
                    target = i;
                    break;
                }
            }
            const std::string hovered = target ? thread_tab_session_ids[*target] : std::string{};
            if (hovered != hovered_thread_tab) {
                hovered_thread_tab = hovered;
                wake_ui();
            }
            if (!target && mouse.motion == Mouse::Pressed) {
                thread_tab_clicks.forget();
            }
            if (target) {
                const std::string target_id = thread_tab_session_ids[*target];
                const bool showing = current_runtime && current_runtime->session_id() == target_id;
                switch (thread_tab_clicks.press(target_id, showing, mouse,
                                                std::chrono::steady_clock::now())) {
                    case ThreadTabGesture::None:
                        break;
                    case ThreadTabGesture::Select:
                        switch_thread_tab(thread_runtimes.find(target_id));
                        return true;
                    case ThreadTabGesture::Rename:
                        begin_thread_tab_rename(target_id);
                        return true;
                    case ThreadTabGesture::Menu:
                        // A second right-click on the tab closes its menu.
                        if (dismissed_thread_tab_menu != target_id) {
                            if (const auto runtime = thread_runtimes.find(target_id)) {
                                open_thread_tab_menu(
                                    thread_tab_menu, target_id,
                                    bookmarked_session_ids().contains(target_id),
                                    thread_has_active_work(runtime)
                                        ? std::optional<std::string>("busy")
                                        : std::nullopt);
                                wake_ui();
                            }
                        }
                        return true;
                }
            }
        }

        if (event.is_mouse()
            && event.mouse().button == Mouse::Left
            && event.mouse().motion == Mouse::Pressed
            && workspace_status_box.Contain(event.mouse().x, event.mouse().y)) {
            {
                std::lock_guard lock(ui_mutex);
                const bool was_open = workspace_details_panel_state.active
                    && !workspace_details_panel_state.security;
                workspace_details_panel_state = {.active = !was_open};
                mcp_servers_panel_state.active = false;
                usage_details_panel_active = false;
                agents_visualizer_panel_state.active = false;
                remote_activity_panel_state.active = false;
            }
            wake_ui();
            return true;
        }

        if (event.is_mouse()
            && event.mouse().button == Mouse::Left
            && event.mouse().motion == Mouse::Pressed
            && usage_status_box.Contain(event.mouse().x, event.mouse().y)) {
            const auto* definition =
                core::llm::find_builtin_provider_definition(active_provider_name);
            const auto rate_limit_info = llm_provider->get_last_rate_limit_info();
            // The failure mark reads the quota again.
            if (!rate_limit_info.has_data()
                && llm_provider->quota_read_state()
                    == core::llm::LLMProvider::QuotaReadState::Failed) {
                refresh_quota_in_background(llm_provider);
                wake_ui();
                return true;
            }
            const bool has_live_quota = !rate_limit_info.usage_windows.empty()
                || rate_limit_info.requests_limit > 0
                || rate_limit_info.tokens_limit > 0;

            // Providers that do not publish quota data through the chat API
            // expose their account page as the status-bar usage action. Keep
            // this entirely declarative: no provider-specific TUI branches and
            // no reliance on private console APIs.
            if (definition != nullptr && definition->has_usage_dashboard()
                && !has_live_quota) {
                core::auth::open_browser(definition->usage_dashboard_url);
                return true;
            }

            bool opened = false;
            {
                std::lock_guard lock(ui_mutex);
                usage_details_panel_active = !usage_details_panel_active;
                opened = usage_details_panel_active;
                mcp_servers_panel_state.active = false;
                workspace_details_panel_state.active = false;
                review_details_panel_active = false;
            }
            if (opened) {
                usage_resets.open(llm_provider->usage_resets(), std::string(active_provider_name));
            } else {
                usage_resets.close();
            }
            wake_ui();
            return true;
        }

        if (event.is_mouse()
            && event.mouse().button == Mouse::Left
            && event.mouse().motion == Mouse::Pressed
            && review_status_box.Contain(event.mouse().x, event.mouse().y)) {
            {
                std::lock_guard lock(ui_mutex);
                review_details_panel_active = !review_details_panel_active;
                mcp_servers_panel_state.active = false;
                usage_details_panel_active = false;
                workspace_details_panel_state.active = false;
                agents_visualizer_panel_state.active = false;
                remote_activity_panel_state.active = false;
            }
            wake_ui();
            return true;
        }

        bool review_panel_was_active = false;
        {
            std::lock_guard lock(ui_mutex);
            if (review_details_panel_active) {
                if (is_panel_dismiss_event(event)) {
                    review_details_panel_active = false;
                    review_panel_was_active = true;
                }
            }
        }
        if (review_panel_was_active) {
            wake_ui();
            return true;
        }

        bool usage_panel_open = false;
        {
            std::lock_guard lock(ui_mutex);
            usage_panel_open = usage_details_panel_active;
        }
        // The resets section takes its keys and clicks first: its dialog
        // claims every event, so Esc cancels it before it would close the
        // popover.
        if (usage_panel_open && usage_resets.handle_event(event)) {
            wake_ui();
            return true;
        }
        bool usage_panel_was_active = false;
        {
            std::lock_guard lock(ui_mutex);
            if (usage_details_panel_active) {
                if (is_panel_dismiss_event(event)) {
                    usage_details_panel_active = false;
                    usage_panel_was_active = true;
                }
            }
        }
        if (usage_panel_was_active) {
            usage_resets.close();
            wake_ui();
            return true;
        }

        if (event.is_mouse()
            && event.mouse().button == Mouse::Left
            && event.mouse().motion == Mouse::Pressed
            && agents_status_box.Contain(event.mouse().x, event.mouse().y)) {
            {
                std::lock_guard lock(ui_mutex);
                agents_visualizer_panel_state.active = !agents_visualizer_panel_state.active;
                mcp_servers_panel_state.active = false;
                workspace_details_panel_state.active = false;
                if (agents_visualizer_panel_state.active) {
                    const auto pol = agent ? agent->session_context_snapshot().steering_policy : agent_session_context.steering_policy;
                    reload_steering(pol);
                    agents_visualizer_panel_state.scroll_offset = 0;
                }
            }
            wake_ui();
            return true;
        }

        auto agents_event = AgentsVisualizerEventResult::ignored;
        bool agents_popover_dismissed = false;
        {
            std::lock_guard lock(ui_mutex);
            if (agents_visualizer_panel_state.active) {
                agents_event = handle_agents_visualizer_panel_event(
                    agents_visualizer_panel_state, event, steering_context.files,
                    agents_visualizer_popover_box, agents_tab_hitboxes);
                agents_popover_dismissed = !agents_visualizer_panel_state.active;
                if (agents_event == AgentsVisualizerEventResult::toggle_selected_file && agent) {
                    const auto& cur = steering_context.files[agents_visualizer_panel_state.selected_file];
                    auto pol = agent->session_context_snapshot().steering_policy;
                    if (cur.enabled) {
                        pol.disable_source(cur.label);
                    } else {
                        pol.enable_source(cur.label);
                    }
                    apply_steering_policy(pol);
                }
            }
        }
        if (agents_event != AgentsVisualizerEventResult::ignored || agents_popover_dismissed) {
            wake_ui();
        }
        if (agents_event != AgentsVisualizerEventResult::ignored) {
            return true;
        }

        // The document pane: the mouse over it, and the keys while it holds
        // them. A dialog or picker on screen comes first.
        if (document_pane.open && !modal_owns_screen()) {
            const auto action = handle_document_pane_event(document_pane, event);
            document_pane_open.store(document_pane.open, std::memory_order_relaxed);
            if (action.kind == DocumentPaneAction::Kind::open_url
                || action.kind == DocumentPaneAction::Kind::open_file) {
                core::auth::open_browser(action.url);
            }
            if (action.kind == DocumentPaneAction::Kind::copy) {
                const auto error = core::commands::copy_text_to_clipboard(action.text);
                document_pane.notice = error
                    ? std::format("\xe2\x9c\x97 Copy failed: {}", *error)
                    : std::string("\xe2\x9c\x93 Copied the document to the clipboard");
            }
            if (action.kind == DocumentPaneAction::Kind::select) {
                // Unclaimed, so FTXUI's mouse selection runs over the pane.
                wake_ui();
                return false;
            }
            if (action.kind != DocumentPaneAction::Kind::ignored) {
                wake_ui();
                return true;
            }
        }

        if (opts.remote_mcp_server_enabled
            && event.is_mouse()
            && event.mouse().button == Mouse::Left
            && event.mouse().motion == Mouse::Pressed
            && remote_activity_pill_box.Contain(event.mouse().x, event.mouse().y)) {
            bool closed = false;
            {
                std::lock_guard lock(ui_mutex);
                closed = remote_activity_panel_state.active;
                remote_activity_panel_state.active = !closed;
                mcp_servers_panel_state.active = false;
                workspace_details_panel_state.active = false;
                if (!closed) {
                    remote_activity_panel_state.selected = 0;
                }
            }
            if (closed) {
                remote_activity_hub.acknowledge_errors();
            }
            wake_ui();
            return true;
        }

        bool workspace_event_handled = false;
        {
            std::lock_guard lock(ui_mutex);
            if (workspace_details_panel_state.active) {
                const auto policy = core::policy::active_policy();
                const auto& sandbox = core::landrun::LandrunSettings::instance();
                workspace_event_handled = handle_workspace_details_event(
                    workspace_details_panel_state, event,
                    workspace_details_panel_state.security
                        ? security_detail_entries(sandbox.mode(), sandbox.excluded_paths(), policy.get()).size()
                        : workspace_details_entry_count(agent->workspace_snapshot().snapshot()));
            }
        }
        if (workspace_event_handled) {
            wake_ui();
            return true;
        }

        bool mcp_servers_event_handled = false;
        bool mcp_servers_popover_dismissed = false;
        {
            std::lock_guard lock(ui_mutex);
            if (mcp_servers_panel_state.active) {
                mcp_servers_event_handled = handle_mcp_servers_panel_event(
                    mcp_servers_panel_state, event,
                    core::mcp::McpConnectionManager::get_instance().server_statuses().size(),
                    mcp_servers_popover_box);
                mcp_servers_popover_dismissed = !mcp_servers_panel_state.active;
            }
        }
        if (mcp_servers_event_handled || mcp_servers_popover_dismissed) {
            wake_ui();
        }
        if (mcp_servers_event_handled) {
            return true;
        }

        bool remote_panel_was_active = false;
        bool remote_panel_closed = false;
        {
            std::lock_guard lock(ui_mutex);
            if (remote_activity_panel_state.active) {
                remote_panel_was_active = true;
                // Metadata-only: the row count is all this needs, and payloads
                // can run to tens of kilobytes per entry.
                const auto activity_count =
                    remote_activity_hub.snapshot(false).activities.size();
                if (event == Event::Escape) {
                    remote_activity_panel_state.active = false;
                    remote_panel_closed = true;
                } else if (event == Event::ArrowUp && activity_count > 0) {
                    remote_activity_panel_state.selected =
                        remote_activity_panel_state.selected == 0
                            ? activity_count - 1
                            : remote_activity_panel_state.selected - 1;
                } else if (event == Event::ArrowDown && activity_count > 0) {
                    remote_activity_panel_state.selected =
                        (remote_activity_panel_state.selected + 1) % activity_count;
                } else if (event == Event::Character('c')
                           || event == Event::Character('C')) {
                    remote_activity_hub.clear_completed();
                    remote_activity_panel_state.selected = 0;
                }
            }
        }
        if (remote_panel_closed) {
            // Acknowledged on close rather than on open: the badge exists to
            // pull the user into the panel, so clearing it on entry would hide
            // failures that arrive while the panel is on screen. Called outside
            // ui_mutex because it notifies, which re-enters the UI wake path.
            remote_activity_hub.acknowledge_errors();
        }
        if (remote_panel_was_active) {
            wake_ui();
            return true;
        }

        if (event == Event::Escape
            || event == Event::Character('c')
            || event == Event::Character('C')
            || event == Event::Character('x')
            || event == Event::Character('X')) {
            std::lock_guard lock(ui_mutex);
            bool dismissed = false;
            if (current_runtime && !current_runtime->errors().empty()) {
                current_runtime->errors().clear();
                dismissed = true;
            }
            if (!app_error_inbox.empty()) {
                app_error_inbox.clear();
                dismissed = true;
            }
            if (dismissed) return true;
        }

        const auto code_block_outcome = code_block_runner.handle(
            event,
            is_ctrl_c_event(event) || is_ctrl_r_event(event));
        if (code_block_outcome.handled) {
            if (code_block_outcome.attachment.has_value()) {
                insert_token_with_spacing(
                    input_text,
                    input_cursor_position,
                    std::format("@\"{}\"", code_block_outcome.attachment->string()));
            }
            if (code_block_outcome.notice.has_value()) {
                append_history(std::format(
                    "\n{}  {}\n",
                    code_block_outcome.notice->success ? "✓" : "✗",
                    code_block_outcome.notice->message));
            }
            wake_ui();
            return true;
        }

        RewindPickerEventResult rewind_result;
        {
            std::lock_guard lock(ui_mutex);
            rewind_result = handle_rewind_picker_event(
                rewind_picker_state,
                event,
                is_ctrl_c_event(event));
        }
        if (rewind_result.handled) {
            if (rewind_result.selection.has_value()) {
                switch (rewind_result.selection->action) {
                case RewindPickerOption::Action::RewindToMessage:
                    rewind_to_message(*rewind_result.selection);
                    break;
                case RewindPickerOption::Action::SummarizeAndCompact:
                    compact_history_from_rewind(
                        *agent,
                        current_runtime->turn_active(),
                        append_history,
                        save_session_snapshot);
                    break;
                case RewindPickerOption::Action::Cancel:
                    break;
                }
            }
            wake_ui();
            return true;
        }

        // ── OAuth reauthentication dialog ───────────────────────────────
        // Provider callbacks arrive on worker threads. The prompt state is
        // populated there, but browser/device login must run here on the TUI
        // event thread so WithRestoredIO can safely hand terminal ownership
        // back to the interactive authentication flow.
        std::optional<PendingAuthenticationRecovery> authentication_recovery;
        bool authentication_recovery_was_active = false;
        bool authentication_recovery_accepted = false;
        {
            std::lock_guard lock(ui_mutex);
            if (authentication_recovery_state.active.has_value()
                && authentication_recovery_state.active->runtime
                && authentication_recovery_state.active->runtime->session_id()
                    == session_id) {
                authentication_recovery_was_active = true;
                if (event == Event::ArrowUp || event == Event::ArrowDown) {
                    authentication_recovery_state.selected =
                        authentication_recovery_state.selected == 0 ? 1 : 0;
                } else if (event == Event::Character('1')
                           || event == Event::Character('y')
                           || event == Event::Character('Y')) {
                    authentication_recovery_accepted = true;
                    authentication_recovery =
                        std::move(authentication_recovery_state.active);
                    authentication_recovery_state.active.reset();
                } else if (event == Event::Return) {
                    authentication_recovery_accepted =
                        authentication_recovery_state.selected == 0;
                    authentication_recovery =
                        std::move(authentication_recovery_state.active);
                    authentication_recovery_state.active.reset();
                } else if (event == Event::Character('2')
                           || event == Event::Character('n')
                           || event == Event::Character('N')
                           || event == Event::Escape
                           || is_ctrl_c_event(event)) {
                    authentication_recovery =
                        std::move(authentication_recovery_state.active);
                    authentication_recovery_state.active.reset();
                }
            }
        }
        if (authentication_recovery_was_active) {
            if (!authentication_recovery.has_value()) {
                wake_ui();
                return true;
            }

            const auto& provider = authentication_recovery->provider;
            bool login_succeeded = false;
            std::string login_error;

            if (authentication_recovery_accepted) {
                auto authenticate = [&]() {
                    try {
                        authentication_manager.login(provider.login_provider,
                            config_manager.get_config_source().get());
                        login_succeeded = true;
                    } catch (const std::exception& error) {
                        login_error = error.what();
                    } catch (...) {
                        login_error = "Unknown authentication error.";
                    }
                };
                screen.WithRestoredIO(lending_terminal(authenticate))();
            }

            if (!authentication_recovery_accepted) {
                append_history(std::format(
                    "\nℹ  {} remains signed out. Reconnect any time with `/auth {}`.\n",
                    provider.display_name,
                    provider.login_provider));
            } else if (!login_succeeded) {
                append_history(std::format(
                    "\n✗  Could not reconnect {}: {}\n"
                    "ℹ  Try again with `/auth {}`.\n",
                    provider.display_name,
                    login_error.empty() ? std::string("Unknown error.") : login_error,
                    provider.login_provider));
            } else if (authentication_recovery->request.retry_safe
                       && !authentication_recovery->retry_text.empty()) {
                append_history(std::format(
                    "\n✓  {} reconnected. Retrying your request…\n",
                    provider.display_name));
                // Remove the failed user/error pair from model history before
                // replaying. The transcript keeps the visible diagnostic, but
                // the provider receives one clean copy of the user request.
                auto retry_runtime = authentication_recovery->runtime;
                retry_runtime->agent()->undo_last();
                if (retry_runtime->begin_turn()) {
                    submit_agent_turn(
                        retry_runtime,
                        std::move(authentication_recovery->retry_text),
                        std::move(authentication_recovery->retry_callbacks));
                }
            } else {
                append_history(std::format(
                    "\n✓  {} reconnected. The interrupted request was not replayed "
                    "because output may already have started; use `/retry` when ready.\n",
                    provider.display_name));
            }

            {
                std::lock_guard lock(ui_mutex);
                authentication_recovery_state.providers.erase(
                    provider.credential_id);
                if (!authentication_recovery_state.active.has_value()
                    && !authentication_recovery_state.queued.empty()) {
                    authentication_recovery_state.active =
                        std::move(authentication_recovery_state.queued.front());
                    authentication_recovery_state.queued.pop_front();
                    authentication_recovery_state.selected = 0;
                }
            }
            input_component->TakeFocus();
            wake_ui();
            return true;
        }

        // A pending question or approval belongs to its thread. Let the
        // user leave it pending and come back, just like clicking another tab.
        const auto tab_shortcut = bracketed_paste_open
            ? std::nullopt : thread_tab_shortcut(event);
        if (tab_shortcut && (thread_modals.permission_visible(session_id)
                             || thread_modals.question_visible(session_id))) {
            navigate_thread_tabs(*tab_shortcut);
            return true;
        }

        // ── Permission overlay keypresses ────────────────────────────────
        // Hidden-thread prompts do not steal keys: handle_permission_event
        // is a no-op unless the visible session owns the overlay.
        auto perm_result = thread_modals.handle_permission_event(
            session_id,
            event,
            is_ctrl_c_event(event),
            is_ctrl_y_event(event));
        if (perm_result.handled) {
            ThreadRuntime::Ptr permission_runtime;
            if (!perm_result.origin_session_id.empty()) {
                permission_runtime = thread_runtimes.find(perm_result.origin_session_id);
            }
            if (perm_result.stop_agent) {
                if (permission_runtime) {
                    permission_runtime->request_stop();
                } else {
                    agent->request_stop();
                }
            }
            if (perm_result.has_resolution()) {
                if (perm_result.always_allow && !perm_result.remember_rule.empty()) {
                    if (!permission_runtime) {
                        permission_runtime = current_runtime;
                    }
                    permission_runtime->mutate_metadata(
                        [&](ThreadRuntimeMetadata& metadata) {
                            metadata.permission_rules.insert(perm_result.remember_rule);
                        });
                }
                if (perm_result.enable_yolo) {
                    if (!permission_runtime) {
                        permission_runtime = current_runtime;
                    }
                    permission_runtime->mutate_metadata(
                        [](ThreadRuntimeMetadata& metadata) {
                            metadata.yolo_enabled = true;
                        });
                    append_history(
                        "\n\xe2\x9a\xa0  Approval mode set to YOLO: sensitive tools will auto-run.\n");
                }
                if (perm_result.approved == false) {
                    append_history(
                        "\n\xe2\x84\xb9  Tool call rejected. Share a suggestion and Filo will adapt.\n");
                }
                if (perm_result.restore_main_input_focus) {
                    input_component->TakeFocus();
                }
                perm_result.resolve();
            }
            return true;
        }

        // ── Question dialog input handling ───────────────────────────────
        // Hidden-thread questions do not steal keys: handle_question_event
        // is a no-op unless the visible session owns the dialog.
        auto question_result = thread_modals.handle_question_event(
            session_id,
            event,
            is_ctrl_c_event(event));
        if (question_result.handled) {
            if (question_result.restore_main_input_focus
                && !thread_modals.question_visible(session_id)) {
                input_component->TakeFocus();
            }
            if (question_result.stop_agent) {
                if (auto origin = thread_runtimes.find(
                        question_result.origin_session_id)) {
                    origin->request_stop();
                } else {
                    agent->request_stop();
                }
            }
            if (question_result.asynchronous && question_result.answers) {
                std::string answer;
                for (const auto& [question, response] : *question_result.answers) {
                    if (!answer.empty()) answer += "\n\n";
                    answer += question + "\n" + response;
                }
                question_result.resolve();
                submit_or_queue_agent_turn(std::move(answer), {});
            } else {
                question_result.resolve();
            }
            return true;
        }

        bool review_picker_was_active = false;
        bool review_picker_cancelled = false;
        std::optional<std::string> review_picker_request;
        std::function<void(std::optional<std::string>)> review_picker_on_select;
        {
            std::lock_guard lock(ui_mutex);
            if (review_picker_state.active) {
                review_picker_was_active = true;

                if (review_picker_state.mode == ReviewPickerMode::SelectTarget) {
                    const auto apply_review_option = [&](int index) {
                        const auto options = core::review::review_menu_options();
                        if (index < 0 || index >= static_cast<int>(options.size())) {
                            return;
                        }
                        review_picker_state.selected = index;
                        const auto& option = options[static_cast<std::size_t>(index)];
                        switch (option.follow_up) {
                            case core::review::ReviewMenuFollowUp::None:
                                review_picker_request = std::string(option.request);
                                review_picker_on_select =
                                    std::move(review_picker_state.on_select);
                                review_picker_state.active = false;
                                break;
                            case core::review::ReviewMenuFollowUp::BaseBranch:
                                review_picker_state.mode = ReviewPickerMode::EnterBaseBranch;
                                review_picker_state.input_text.clear();
                                break;
                            case core::review::ReviewMenuFollowUp::CustomPrompt:
                                review_picker_state.mode = ReviewPickerMode::EnterCustomPrompt;
                                review_picker_state.input_text.clear();
                                break;
                        }
                    };

                    if (event == Event::ArrowUp) {
                        review_picker_state.selected = core::review::step_review_menu_index(
                            review_picker_state.selected, -1);
                    } else if (event == Event::ArrowDown) {
                        review_picker_state.selected = core::review::step_review_menu_index(
                            review_picker_state.selected, 1);
                    } else if (event == Event::Return) {
                        apply_review_option(review_picker_state.selected);
                    } else if (event == Event::Escape) {
                        review_picker_cancelled = true;
                        review_picker_on_select = std::move(review_picker_state.on_select);
                        review_picker_state.active = false;
                    } else if (event.is_character() && event.character().size() == 1) {
                        const char ch = event.character().front();
                        if (ch >= '1' && ch <= '9') {
                            apply_review_option(ch - '1');
                        }
                    }
                } else if (event == Event::Escape) {
                    review_picker_state.mode = ReviewPickerMode::SelectTarget;
                    review_picker_state.input_text.clear();
                    review_picker_state.selected_base_ref = 0;
                    refresh_review_base_refs_locked();
                } else if (review_picker_state.mode == ReviewPickerMode::EnterBaseBranch
                           && event == Event::ArrowUp
                           && !review_picker_state.filtered_base_refs.empty()) {
                    review_picker_state.selected_base_ref =
                        (review_picker_state.selected_base_ref
                         + static_cast<int>(review_picker_state.filtered_base_refs.size()) - 1)
                        % static_cast<int>(review_picker_state.filtered_base_refs.size());
                } else if (review_picker_state.mode == ReviewPickerMode::EnterBaseBranch
                           && event == Event::ArrowDown
                           && !review_picker_state.filtered_base_refs.empty()) {
                    review_picker_state.selected_base_ref =
                        (review_picker_state.selected_base_ref + 1)
                        % static_cast<int>(review_picker_state.filtered_base_refs.size());
                } else if (event == Event::Backspace || event == Event::Delete) {
                    erase_last_utf8_codepoint(review_picker_state.input_text);
                    if (review_picker_state.mode == ReviewPickerMode::EnterBaseBranch) {
                        refresh_review_base_refs_locked();
                    }
                } else if (event == Event::Return) {
                    const std::string_view trimmed =
                        trim_ascii(review_picker_state.input_text);
                    if (review_picker_state.mode == ReviewPickerMode::EnterBaseBranch) {
                        if (!review_picker_state.filtered_base_refs.empty()) {
                            const int selected_ref = std::clamp(
                                review_picker_state.selected_base_ref,
                                0,
                                static_cast<int>(review_picker_state.filtered_base_refs.size()) - 1);
                            review_picker_request = std::format(
                                "base {}",
                                review_picker_state.filtered_base_refs[static_cast<std::size_t>(selected_ref)].name);
                            review_picker_on_select = std::move(review_picker_state.on_select);
                            review_picker_state.active = false;
                        } else if (!trimmed.empty()) {
                            review_picker_request = std::format("base {}", std::string(trimmed));
                            review_picker_on_select = std::move(review_picker_state.on_select);
                            review_picker_state.active = false;
                        }
                    } else if (!trimmed.empty()) {
                        review_picker_request = std::string(trimmed);
                        review_picker_on_select = std::move(review_picker_state.on_select);
                        review_picker_state.active = false;
                    }
                } else if (event.is_character()) {
                    const std::string input = event.character();
                    if (!input.empty()) {
                        const unsigned char first =
                            static_cast<unsigned char>(input.front());
                        const bool is_control = input.size() == 1 && std::iscntrl(first);
                        if (!is_control) {
                            review_picker_state.input_text += input;
                            if (review_picker_state.mode == ReviewPickerMode::EnterBaseBranch) {
                                review_picker_state.selected_base_ref = 0;
                                refresh_review_base_refs_locked();
                            }
                        }
                    }
                }
            }
        }
        if (review_picker_was_active) {
            if (review_picker_on_select) {
                if (review_picker_request.has_value()) {
                    review_picker_on_select(*review_picker_request);
                } else if (review_picker_cancelled) {
                    review_picker_on_select(std::nullopt);
                }
            }
            return true;
        }

        bool settings_panel_was_active = false;
        bool open_memory_settings = false;
        std::optional<int> settings_cycle_direction;
        std::optional<int> settings_selected_index;
        std::optional<core::config::SettingsScope> settings_scope;
        bool settings_reset = false;
        std::optional<std::string> settings_custom_text;
        std::optional<SubagentSettingsPage::Action> agents_action;
        std::optional<EffortSettingsPage::Action> effort_action;
        std::optional<ToolSettingsPage::Action> tools_action;
        {
            std::lock_guard lock(ui_mutex);
            if (settings_panel_state.active) {
                settings_panel_was_active = true;
                const bool overview = !settings_panel_state.open_category.has_value();
                const std::vector<int> visible_settings = overview
                    ? std::vector<int>{}
                    : settings_indices_in_category(*settings_panel_state.open_category);
                int& row_selection = overview
                    ? settings_panel_state.category_selected
                    : settings_panel_state.selected;
                const int row_count = overview
                    ? static_cast<int>(settings_categories.size())
                    : static_cast<int>(visible_settings.size());
                // One wrap-around mover serves both navigation levels.
                const auto move_selection = [&](int delta) {
                    if (row_count > 0) {
                        row_selection = (row_selection + delta + row_count) % row_count;
                    }
                };
                const auto drill_into = [&](int row) {
                    settings_panel_state.category_selected = row;
                    if (settings_categories[static_cast<std::size_t>(row)] == kMemorySettingsCategory) {
                        settings_panel_state.active = false;
                        open_memory_settings = true;
                        return;
                    }
                    settings_panel_state.open_category = static_cast<std::size_t>(row);
                    settings_panel_state.selected = 0;
                    if (is_agents_category(static_cast<std::size_t>(row))) {
                        subagent_settings_page.open();
                    }
                    if (is_effort_category(static_cast<std::size_t>(row))) {
                        effort_settings_page.open();
                    }
                    if (is_tools_category(static_cast<std::size_t>(row))) {
                        tool_settings_page.open();
                    }
                };
                const bool agents_page =
                    !overview && is_agents_category(*settings_panel_state.open_category);
                const bool effort_page =
                    !overview && is_effort_category(*settings_panel_state.open_category);
                const bool tools_page =
                    !overview && is_tools_category(*settings_panel_state.open_category);

                auto& text_entry = settings_panel_state.text_entry;
                if (text_entry.active()) {
                    switch (text_entry.handle(event)) {
                        case SettingsTextEntry::Outcome::Submitted:
                            settings_custom_text = text_entry.text();
                            break;
                        case SettingsTextEntry::Outcome::Cancelled:
                            settings_panel_state.status_message = "Custom value discarded.";
                            break;
                        case SettingsTextEntry::Outcome::Editing:
                            break;
                    }
                } else if (agents_page && event != Event::Tab) {
                    // Every other key is the page's: the rows below index
                    // managed settings, which this category has none of.
                    agents_action = subagent_settings_page.handle(
                        event, settings_panel_state.scope);
                } else if (effort_page && event != Event::Tab) {
                    effort_action = effort_settings_page.handle(
                        event, settings_panel_state.scope);
                } else if (tools_page && event != Event::Tab) {
                    tools_action = tool_settings_page.handle(
                        event, settings_panel_state.scope);
                } else if (event == Event::ArrowUp) {
                    move_selection(-1);
                } else if (event == Event::ArrowDown) {
                    move_selection(1);
                } else if (overview
                           && (event == Event::Return || event == Event::ArrowRight)) {
                    drill_into(row_selection);
                } else if (!overview && event == Event::ArrowLeft) {
                    settings_cycle_direction = -1;
                } else if (!overview
                           && (event == Event::ArrowRight || event == Event::Return)) {
                    settings_cycle_direction = 1;
                } else if (event == Event::Tab) {
                    settings_panel_state.scope =
                        settings_panel_state.scope == core::config::SettingsScope::User
                            ? core::config::SettingsScope::Workspace
                            : core::config::SettingsScope::User;
                    settings_panel_state.status_message = std::format(
                        "{} scope selected.",
                        settings_scope_label(settings_panel_state.scope));
                } else if (!overview
                           && (event == Event::Backspace || event == Event::Delete)) {
                    settings_reset = true;
                } else if (!overview
                           && (event == Event::Character('e') || event == Event::Character('E'))) {
                    const auto& custom = settings_definitions[static_cast<std::size_t>(
                        visible_settings[static_cast<std::size_t>(row_selection)])].custom;
                    if (custom) {
                        text_entry.begin();
                        settings_panel_state.status_message = std::format(
                            "Type a value ({}). Enter saves, Esc cancels.", custom->hint);
                    } else {
                        settings_panel_state.status_message =
                            std::string(kListedValuesOnlyNotice);
                    }
                } else if (event == Event::Escape) {
                    // Like /model: Esc walks one level up, and closes from the top.
                    if (overview) {
                        settings_panel_state.active = false;
                    } else {
                        settings_panel_state.open_category = std::nullopt;
                    }
                } else {
                    for (int n = 1; n <= std::min(row_count, 9); ++n) {
                        if (event == Event::Character(static_cast<char>('0' + n))) {
                            if (overview) {
                                drill_into(n - 1);
                            } else {
                                row_selection = n - 1;
                            }
                            break;
                        }
                    }
                }

                if (!overview
                    && (settings_cycle_direction.has_value() || settings_reset
                        || settings_custom_text.has_value())) {
                    settings_selected_index =
                        visible_settings[static_cast<std::size_t>(row_selection)];
                    settings_scope = settings_panel_state.scope;
                }
            }
        }
        if (settings_panel_was_active) {
            if (open_memory_settings) {
                // Opening a picker takes ui_mutex, so do it after releasing the panel lock.
                open_memory_picker(tui::MemoryMenuPage::Settings, {}, true);
                return true;
            }
            if (agents_action) {
                apply_subagent_settings_action(std::move(*agents_action));
                return true;
            }
            if (effort_action) {
                apply_settings_page_action(effort_settings_page, std::move(*effort_action));
                return true;
            }
            if (tools_action) {
                apply_settings_page_action(tool_settings_page, std::move(*tools_action));
                return true;
            }
            if (settings_selected_index.has_value()
                && settings_scope.has_value()
                && *settings_selected_index >= 0
                && *settings_selected_index < static_cast<int>(settings_definitions.size())) {
                const auto& definition =
                    settings_definitions[static_cast<std::size_t>(*settings_selected_index)];
                const auto scoped_value = managed_setting_value(
                    config_manager.get_settings_overlay(*settings_scope),
                    definition.key);
                if (settings_custom_text.has_value() && definition.custom) {
                    if (auto parsed = definition.custom->parse(*settings_custom_text)) {
                        persist_settings_value(*settings_selected_index, std::move(parsed));
                    } else {
                        std::lock_guard lock(ui_mutex);
                        settings_panel_state.status_message = std::format(
                            "'{}' is not a valid {} value. Try {}.",
                            *settings_custom_text, definition.label, definition.custom->hint);
                    }
                } else if (settings_reset) {
                    if (scoped_value.has_value()) {
                        persist_settings_value(*settings_selected_index, std::nullopt);
                    } else {
                        std::lock_guard lock(ui_mutex);
                        settings_panel_state.status_message =
                            std::string(kAlreadyInheritingNotice);
                    }
                } else if (settings_cycle_direction.has_value() && !definition.choices.empty()) {
                    const std::string current_value = scoped_value.value_or(
                        effective_setting_value(definition.key));
                    int current_index = 0;
                    for (std::size_t i = 0; i < definition.choices.size(); ++i) {
                        if (definition.choices[i].value == current_value) {
                            current_index = static_cast<int>(i);
                            break;
                        }
                    }
                    const int next_index =
                        (current_index
                         + *settings_cycle_direction
                         + static_cast<int>(definition.choices.size()))
                        % static_cast<int>(definition.choices.size());
                    persist_settings_value(
                        *settings_selected_index,
                        definition.choices[static_cast<std::size_t>(next_index)].value);
                }
            }
            return true;
        }

        bool command_option_picker_was_active = false;
        std::optional<std::string> command_option_choice;
        std::function<std::string(std::string_view)> command_option_on_select;
        bool command_option_prefill = false;
        {
            std::lock_guard lock(ui_mutex);
            if (command_option_picker_state.active) {
                command_option_picker_was_active = true;
                const int option_count =
                    static_cast<int>(command_option_picker_state.options.size());
                if (is_ctrl_letter_event(event, 's')
                    && command_option_picker_state.command_name == "/workspace"
                    && !command_option_picker_state.return_to_files) {
                    command_option_choice = "manage";
                    command_option_on_select = command_option_picker_state.on_select;
                    command_option_picker_state.active = false;
                } else if (event == Event::ArrowUp) {
                    if (option_count > 0) {
                        command_option_picker_state.selected =
                            (command_option_picker_state.selected + option_count - 1)
                            % option_count;
                    }
                } else if (event == Event::ArrowDown) {
                    if (option_count > 0) {
                        command_option_picker_state.selected =
                            (command_option_picker_state.selected + 1) % option_count;
                    }
                } else if (event == Event::Return) {
                    if (option_count > 0) {
                        command_option_choice =
                            command_option_picker_state
                                .options[static_cast<std::size_t>(
                                    command_option_picker_state.selected)]
                                .value;
                        command_option_on_select = command_option_picker_state.on_select;
                        command_option_prefill = command_option_picker_state.prefill_input;
                        command_option_picker_state.active = false;
                    }
                } else if (event == Event::Escape) {
                    command_option_picker_state.active = false;
                    if (command_option_picker_state.return_to_files) {
                        file_picker_state.active = true;
                    } else if (command_option_picker_state.return_to_settings) {
                        settings_panel_state.active = true;
                    }
                } else {
                    for (int n = 1; n <= std::min(option_count, 9); ++n) {
                        if (event == Event::Character(static_cast<char>('0' + n))) {
                            command_option_choice =
                                command_option_picker_state
                                    .options[static_cast<std::size_t>(n - 1)]
                                    .value;
                            command_option_on_select = command_option_picker_state.on_select;
                            command_option_prefill = command_option_picker_state.prefill_input;
                            command_option_picker_state.active = false;
                            break;
                        }
                    }
                }
            }
        }
        if (command_option_picker_was_active) {
            if (command_option_choice.has_value() && command_option_on_select) {
                const std::string result = command_option_on_select(*command_option_choice);
                if (result.empty()) {
                    // The handler took over the interaction (e.g. it opened a
                    // follow-up picker) and will report its own outcome.
                } else if (command_option_prefill) {
                    std::lock_guard lock(ui_mutex);
                    input_text = result;
                    input_cursor_position = static_cast<int>(input_text.size());
                } else {
                    const bool success =
                        core::commands::is_model_switch_success(result)
                        || result.starts_with("Set")
                        || result.starts_with("Cleared")
                        || result.starts_with("Applied");
                    append_history(std::format(
                        "\n{}{}\n",
                        core::commands::result_mark(success, result),
                        result));
                }
            }
            return true;
        }

        NotesPanelEventResult notes_panel_result;
        {
            std::lock_guard lock(ui_mutex);
            if (notes_panel_state.active) {
                notes_panel_result = handle_notes_panel_event(notes_panel_state, event);
            }
        }
        if (notes_panel_result.handled) {
            perform_notes_action(notes_panel_result);
            return true;
        }

        SessionPickerEventResult session_picker_result;
        SessionPickerResource session_picker_resource =
            SessionPickerResource::SavedSessions;
        {
            std::lock_guard lock(ui_mutex);
            if (session_picker_state.active) {
                session_picker_resource = session_picker_state.resource;
                session_picker_result = handle_session_picker_event(session_picker_state, event);
                if (!session_picker_state.active && session_picker_result.action != SessionPickerAction::Open) {
                    session_picker_state = {};
                }
            }
        }
        if (session_picker_result.handled) {
            if (session_picker_result.action == SessionPickerAction::NewThread) {
                if (const auto err = start_new_thread(); err.has_value()) {
                    append_history(std::format("\n✗  {}\n", *err));
                }
                return true;
            }
            if (session_picker_result.action == SessionPickerAction::CloseThread
                && session_picker_result.filtered_index.has_value()) {
                std::string sid;
                std::string query;
                int selected = 0;
                {
                    std::lock_guard lock(ui_mutex);
                    const auto idx = static_cast<std::size_t>(
                        *session_picker_result.filtered_index);
                    if (idx < session_picker_state.filtered.size()) {
                        sid = session_picker_state.filtered[idx].session_id;
                    }
                    query = session_picker_state.query;
                    selected = session_picker_state.selected;
                }
                if (sid.empty()) {
                    return true;
                }
                if (const auto error = close_thread(sid); error.has_value()) {
                    std::lock_guard lock(ui_mutex);
                    session_picker_state.status_message = *error;
                    return true;
                }

                auto catalogue = active_thread_catalogue();
                std::lock_guard lock(ui_mutex);
                auto bookmarked = std::move(session_picker_state.bookmarked);
                open_thread_picker(session_picker_state, std::move(catalogue), session_id,
                                   std::move(bookmarked));
                session_picker_state.query = std::move(query);
                refresh_session_picker_filter(session_picker_state);
                session_picker_state.selected = std::min(
                    selected,
                    std::max(0,
                        static_cast<int>(session_picker_state.filtered.size()) - 1));
                session_picker_state.status_message =
                    std::format("Closed active thread {}", sid);
                return true;
            }
            if (session_picker_result.action == SessionPickerAction::Delete
                && session_picker_result.filtered_index.has_value()) {
                std::string error;
                std::string sid;
                std::string current_id;
                {
                    std::lock_guard lock(ui_mutex);
                    const auto idx = static_cast<std::size_t>(*session_picker_result.filtered_index);
                    if (idx < session_picker_state.filtered.size()) {
                        sid = session_picker_state.filtered[idx].session_id;
                    }
                    current_id = session_id;
                }
                if (sid.empty()) {
                    return true;
                }
                if (sid == current_id) {
                    append_history(
                        "\n✗  Cannot delete the session owned by the current active thread.\n");
                    return true;
                }
                if (thread_runtimes.find(sid)) {
                    append_history(
                        "\n✗  Cannot delete a saved session while it belongs to an active thread.\n");
                    return true;
                }
                if (session_store->remove(sid, &error)) {
                    session_stats_registry->reset(sid);
                    core::budget::BudgetTracker::get_instance().reset_session(sid);
                    auto catalogue = session_store->list();
                    std::lock_guard lock(ui_mutex);
                    const auto query = session_picker_state.query;
                    const auto selected = session_picker_state.selected;
                    auto bookmarked = std::move(session_picker_state.bookmarked);
                    bookmarked.erase(sid);  // Its bookmarks went with it.
                    open_session_picker(session_picker_state, std::move(catalogue), current_id,
                                        std::move(bookmarked));
                    session_picker_state.query = query;
                    refresh_session_picker_filter(session_picker_state);
                    if (session_picker_state.sessions.empty()) {
                        session_picker_state.active = false;
                    }
                    session_picker_state.selected = std::min(
                        selected,
                        std::max(0, static_cast<int>(session_picker_state.filtered.size()) - 1));
                    session_picker_state.status_message =
                        std::format("Deleted saved session {}", sid);
                } else {
                    append_history(std::format("\n✗  Failed to delete session: {}\n", error));
                }
                return true;
            }
            if (session_picker_result.action == SessionPickerAction::ToggleBookmark
                && session_picker_result.filtered_index.has_value()) {
                std::optional<core::session::SessionInfo> info;
                {
                    std::lock_guard lock(ui_mutex);
                    const auto idx = static_cast<std::size_t>(*session_picker_result.filtered_index);
                    if (idx < session_picker_state.filtered.size()) {
                        info = session_picker_state.filtered[idx];
                    }
                }
                if (!info) return true;
                auto toggled = toggle_conversation_bookmark(*info);
                {
                    std::lock_guard lock(ui_mutex);
                    set_session_picker_bookmark(session_picker_state, info->session_id, toggled.starred);
                    session_picker_state.status_message = std::move(toggled.status);
                }
                wake_ui();
                return true;
            }
            if (session_picker_result.action == SessionPickerAction::RenameCommit
                && session_picker_result.filtered_index.has_value()) {
                std::string sid;
                {
                    std::lock_guard lock(ui_mutex);
                    const auto idx = static_cast<std::size_t>(*session_picker_result.filtered_index);
                    if (idx < session_picker_state.filtered.size()) {
                        sid = session_picker_state.filtered[idx].session_id;
                    }
                }
                if (!sid.empty()) {
                    const auto result = rename_thread(sid, session_picker_result.rename_name);
                    if (!result.ok) {
                        append_history(std::format("\n✗  {}\n", result.message));
                        return true;
                    }
                    static_cast<void>(open_threads_picker());
                }
                return true;
            }
            if (session_picker_result.action == SessionPickerAction::Open
                && session_picker_result.filtered_index.has_value()) {
                core::session::SessionInfo info;
                {
                    std::lock_guard lock(ui_mutex);
                    const auto idx = static_cast<std::size_t>(*session_picker_result.filtered_index);
                    if (idx < session_picker_state.filtered.size()) {
                        info = std::move(session_picker_state.filtered[idx]);
                    }
                    session_picker_state = {};
                }
                if (!info.session_id.empty()) {
                    if (const auto runtime = thread_runtimes.find(info.session_id)) {
                        switch_thread_tab(runtime);
                        return true;
                    }
                    const auto data_opt = session_picker_resource == SessionPickerResource::ActiveThreads
                        ? std::nullopt : session_store->load_by_id(info.session_id);
                    if (data_opt) {
                        if (const auto resume_error = resume_session(*data_opt);
                            resume_error.has_value()) {
                            append_history(std::format("\n✗  {}\n", *resume_error));
                        }
                    } else {
                        append_history(
                            session_picker_resource == SessionPickerResource::ActiveThreads
                                ? std::format(
                                      "\n✗  Active thread {} is no longer available.\n",
                                      info.session_id)
                                : std::format(
                                      "\n✗  Failed to load saved session {}.\n",
                                      info.session_id));
                    }
                }
            }
            return true;
        }

        std::optional<BookmarksPanelEventResult> bookmarks_event;
        {
            std::lock_guard lock(ui_mutex);
            if (bookmarks_panel_state.active) {
                bookmarks_event = handle_bookmarks_panel_event(bookmarks_panel_state, event);
                if (bookmarks_event->action == BookmarksPanelAction::Close
                    || bookmarks_event->action == BookmarksPanelAction::Open) {
                    bookmarks_panel_state = {};
                }
            }
        }
        if (bookmarks_event) {
            // The store is used outside ui_mutex: it takes its own
            // cross-process lock.
            switch (bookmarks_event->action) {
            case BookmarksPanelAction::Open:
                open_bookmark(*bookmarks_event->bookmark);
                break;
            case BookmarksPanelAction::Remove:
            case BookmarksPanelAction::Relabel: {
                const auto& bookmark = *bookmarks_event->bookmark;
                std::string status;
                if (bookmarks_event->action == BookmarksPanelAction::Remove) {
                    const auto removed = bookmark_store().remove(bookmark);
                    status = removed ? std::string("Bookmark removed; the conversation stays.")
                                     : "\xe2\x9c\x97 " + removed.error();
                } else {
                    const auto relabelled = bookmark_store().relabel(bookmark, bookmarks_event->label);
                    status = !relabelled  ? "\xe2\x9c\x97 " + relabelled.error()
                           : !*relabelled ? std::string("That bookmark was removed meanwhile.")
                           : bookmarks_event->label.empty() ? std::string("Label cleared.")
                                                            : std::string("Label saved.");
                }
                auto entries = bookmark_entries();
                std::lock_guard lock(ui_mutex);
                if (entries) reload_bookmarks_panel(bookmarks_panel_state, std::move(*entries));
                else status = "\xe2\x9c\x97 " + entries.error();
                bookmarks_panel_state.status_message = std::move(status);
                break;
            }
            case BookmarksPanelAction::ToggleReply: {
                auto status = toggle_reply_bookmark(*bookmarks_event->reply);
                std::lock_guard lock(ui_mutex);
                bookmarks_panel_state.status_message = std::move(status);
                break;
            }
            case BookmarksPanelAction::None:
            case BookmarksPanelAction::Close:
                break;
            }
            wake_ui();
            return true;
        }

        std::optional<PromptsPickerEventResult> prompts_event;
        {
            std::lock_guard lock(ui_mutex);
            if (prompts_picker_state.active) {
                prompts_event = handle_prompts_picker_event(prompts_picker_state, event);
                if (prompts_event->action == PromptsPickerAction::Use) {
                    prompts_picker_state.insert_selection(
                        input_text, input_cursor_position, prompts_event->entry->text);
                }
                if (prompts_event->action == PromptsPickerAction::Use
                    || prompts_event->action == PromptsPickerAction::Close) {
                    prompts_picker_state = {};
                }
            }
        }
        if (prompts_event) {
            // The clipboard and the store are used outside ui_mutex: the
            // store takes its own cross-process lock.
            if (prompts_event->action == PromptsPickerAction::Copy) {
                const auto err = core::commands::copy_text_to_clipboard(prompts_event->entry->text);
                std::lock_guard lock(ui_mutex);
                prompts_picker_state.status_message =
                    err ? std::format("\xe2\x9c\x97 Copy failed: {}", *err)
                        : std::string("\xe2\x9c\x93 Copied to clipboard");
            } else if (prompts_event->action == PromptsPickerAction::Delete) {
                std::string error;
                const bool removed =
                    history_store->remove_and_save(*prompts_event->entry, prompts_event->index, &error);
                {
                    std::lock_guard lock(ui_mutex);
                    if (removed) {
                        reload_prompts_picker(prompts_picker_state, history_store->records());
                        prompts_picker_state.status_message = "\xe2\x9c\x93 Deleted from history";
                    } else {
                        prompts_picker_state.status_message =
                            std::format("\xe2\x9c\x97 Failed to delete prompt: {}", error);
                    }
                }
                prompt_history.reload();
                wake_ui();
            } else if (prompts_event->action == PromptsPickerAction::ToggleBookmark) {
                // Prompt history outlives conversations: one no longer saved
                // is refused.
                const auto& sid = prompts_event->entry->session_id;
                const auto info = find_conversation(sid);
                auto toggled = info ? toggle_conversation_bookmark(*info)
                                    : BookmarkToggle{.status = "That prompt's conversation is no longer "
                                                               "saved: nothing to bookmark."};
                {
                    std::lock_guard lock(ui_mutex);
                    if (info) set_prompts_picker_bookmark(prompts_picker_state, sid, toggled.starred);
                    prompts_picker_state.status_message = std::move(toggled.status);
                }
                wake_ui();
            }
            return true;
        }

        bool model_picker_was_active = false;
        std::optional<int> model_choice;
        bool open_local_picker_from_model = false;

        bool provider_model_picker_was_active = false;
        std::optional<int> provider_model_choice;
        std::string provider_model_provider_name;
        std::vector<tui::ModelPickerRow> provider_model_rows_snapshot;
        std::optional<std::string> return_to_model_providers;
        std::optional<bool> walk_older_model;
        bool provider_model_picker_closed = false;
        bool compact_before_switch = false;
        {
            std::lock_guard lock(ui_mutex);
            if (provider_model_picker_state.active) {
                provider_model_picker_was_active = true;
                const int count = static_cast<int>(provider_model_picker_state.models.size());
                if (event == Event::ArrowUp) {
                    if (count > 0) {
                        provider_model_picker_state.selected =
                            (provider_model_picker_state.selected + count - 1) % count;
                    }
                } else if (event == Event::ArrowDown) {
                    if (count > 0) {
                        provider_model_picker_state.selected =
                            (provider_model_picker_state.selected + 1) % count;
                    }
                } else if (event == Event::Return) {
                    if (count > 0) {
                        provider_model_choice = provider_model_picker_state.selected;
                        provider_model_provider_name = provider_model_picker_state.provider_name;
                        provider_model_rows_snapshot = provider_model_picker_state.models;
                        provider_model_picker_state.active = false;
                    }
                } else if (!model_picker_sink && (is_ctrl_p_event(event) || is_ctrl_n_event(event))) {
                    walk_older_model = is_ctrl_p_event(event);
                } else if (!model_picker_sink && provider_model_picker_state.keys.compact_then_switch
                           && (event == Event::Character('c') || event == Event::Character('C'))) {
                    if (count > 0) {
                        compact_before_switch = true;
                        provider_model_choice = provider_model_picker_state.selected;
                        provider_model_provider_name = provider_model_picker_state.provider_name;
                        provider_model_rows_snapshot = provider_model_picker_state.models;
                        provider_model_picker_state.active = false;
                    }
                } else if (event == Event::ArrowLeft || event == Event::Backspace
                           || (model_picker_sink && is_ctrl_p_event(event))) {
                    // A sink's target has no model history to walk.
                    return_to_model_providers = provider_model_picker_state.provider_name;
                } else if (event == Event::Escape) {
                    provider_model_picker_state.active = false;
                    if (provider_model_picker_state.keys.escape_returns_to_providers) {
                        return_to_model_providers = provider_model_picker_state.provider_name;
                    } else {
                        provider_model_picker_closed = true;
                    }
                } else {
                    for (int n = 1; n <= std::min(count, 9); ++n) {
                        if (event == Event::Character(static_cast<char>('0' + n))) {
                            provider_model_choice = n - 1;
                            provider_model_provider_name = provider_model_picker_state.provider_name;
                            provider_model_rows_snapshot = provider_model_picker_state.models;
                            provider_model_picker_state.active = false;
                            break;
                        }
                    }
                }
            }
        }
        if (walk_older_model) {
            walk_model_history(*walk_older_model);
            return true;
        }
        if (return_to_model_providers) {
            open_model_provider_list(*return_to_model_providers);
            return true;
        }
        if (provider_model_picker_was_active) {
            if (provider_model_choice.has_value()
                && static_cast<std::size_t>(*provider_model_choice) < provider_model_rows_snapshot.size()) {
                const auto& row = provider_model_rows_snapshot[static_cast<std::size_t>(*provider_model_choice)];
                const std::string effective_provider =
                    model_row_provider(row, provider_model_provider_name);
                if (auto sink = take_model_picker_sink()) {
                    sink->choose(effective_provider, row.selector);
                    return true;
                }
                const std::string selector = model_row_selector(row, provider_model_provider_name);
                if (compact_before_switch && !row.active && agent) {
                    // Summarise on the current model while its cache is warm
                    // (a cache read), so the new model receives the summary
                    // instead of re-reading the whole conversation uncached.
                    const auto compacting = agent;
                    const auto from = compacting->get_active_provider_name() + " "
                        + compacting->get_active_model_name();
                    append_history(std::format(
                        "\n\xe2\x84\xb9  Compacting on the current model before switching to {}\xe2\x80\xa6\n",
                        row.id));
                    compacting->compact_history_then(
                        append_history,
                        [&, compacting, selector, from](bool compacted) {
                            post_ui_task([&, compacting, selector, from, compacted] {
                                if (agent != compacting) {
                                    append_history("\n\xe2\x84\xb9  Not switched: another thread is active now.\n");
                                    return;
                                }
                                // A choice made while it compacted wins.
                                if (compacting->get_active_provider_name() + " "
                                        + compacting->get_active_model_name() != from) {
                                    append_history("\n\xe2\x84\xb9  Not switched: the model was changed meanwhile.\n");
                                    return;
                                }
                                if (!compacted) {
                                    append_history(tui::prompt_cache::compact_before_switch_skipped_notice());
                                }
                                append_model_switch_result(apply_model_selector(selector, true));
                            });
                        });
                    return true;
                }
                const std::string result = apply_model_selector(selector, true);
                append_model_switch_result(result);
            } else if (provider_model_picker_closed) {
                if (auto sink = take_model_picker_sink()) sink->cancel();
            }
            return true;
        }

        bool model_provider_picker_was_active = false;
        std::optional<int> model_provider_choice;
        std::vector<tui::ModelProviderPickerRow> model_provider_rows_snapshot;
        bool model_provider_picker_closed = false;
        {
            std::lock_guard lock(ui_mutex);
            if (model_provider_picker_state.active) {
                model_provider_picker_was_active = true;
                const int count = static_cast<int>(model_provider_picker_state.providers.size());
                if (event == Event::ArrowUp) {
                    if (count > 0) {
                        model_provider_picker_state.selected =
                            (model_provider_picker_state.selected + count - 1) % count;
                    }
                } else if (event == Event::ArrowDown) {
                    if (count > 0) {
                        model_provider_picker_state.selected =
                            (model_provider_picker_state.selected + 1) % count;
                    }
                } else if (event == Event::Return || event == Event::ArrowRight) {
                    if (count > 0) {
                        model_provider_choice = model_provider_picker_state.selected;
                        model_provider_rows_snapshot = model_provider_picker_state.providers;
                        model_provider_picker_state.active = false;
                    }
                } else if (event == Event::Escape) {
                    model_provider_picker_state.active = false;
                    model_provider_picker_closed = true;
                } else if (!model_picker_sink && is_ctrl_p_event(event)) {
                    walk_older_model = true;
                } else if (!model_picker_sink
                           && (event == Event::Character('l') || event == Event::Character('L'))) {
                    open_local_picker_from_model = true;
                    model_provider_picker_state.active = false;
                } else {
                    for (int n = 1; n <= std::min(count, 9); ++n) {
                        if (event == Event::Character(static_cast<char>('0' + n))) {
                            model_provider_choice = n - 1;
                            model_provider_rows_snapshot = model_provider_picker_state.providers;
                            model_provider_picker_state.active = false;
                            break;
                        }
                    }
                }
            }
        }
        if (open_local_picker_from_model) {
            open_local_model_picker();
            return true;
        }
        if (walk_older_model) {
            walk_model_history(true);
            return true;
        }
        if (model_provider_picker_was_active) {
            if (model_provider_choice.has_value()
                && static_cast<std::size_t>(*model_provider_choice) < model_provider_rows_snapshot.size()) {
                const bool opened = open_provider_model_page(
                    model_provider_rows_snapshot[static_cast<std::size_t>(*model_provider_choice)].name,
                    std::nullopt,
                    true,
                    std::nullopt);
                model_provider_picker_closed = !opened;
            }
            if (model_provider_picker_closed) {
                if (auto sink = take_model_picker_sink()) sink->cancel();
            }
            return true;
        }

        {
            std::lock_guard lock(ui_mutex);
            if (model_picker_state.active) {
                model_picker_was_active = true;
                if (event == Event::ArrowUp) {
                    model_picker_state.selected = (model_picker_state.selected + 2) % 3;
                } else if (event == Event::ArrowDown) {
                    model_picker_state.selected = (model_picker_state.selected + 1) % 3;
                } else if (event == Event::Character('1')) {
                    model_choice = 0;
                    model_picker_state.active = false;
                } else if (event == Event::Character('2')) {
                    model_choice = 1;
                    model_picker_state.active = false;
                } else if (event == Event::Character('3')) {
                    model_choice = 2;
                    model_picker_state.active = false;
                } else if (event == Event::Return) {
                    model_choice = model_picker_state.selected;
                    model_picker_state.active = false;
                } else if (event == Event::Escape) {
                    model_picker_state.active = false;
                } else if (event == Event::Character('l') || event == Event::Character('L')) {
                    open_local_picker_from_model = true;
                    model_picker_state.active = false;
                }
            }
        }
        if (open_local_picker_from_model) {
            open_local_model_picker();
            return true;
        }
        if (model_picker_was_active) {
            if (model_choice.has_value()) {
                const ModelSelectionSnapshot before = current_model_selection_snapshot();
                std::string result =
                    (*model_choice == 0) ? activate_manual_mode() :
                    (*model_choice == 2) ? activate_auto_mode()   :
                                          activate_router_mode();
                const bool success = core::commands::is_model_switch_success(result);
                if (success) {
                    record_model_selection_change(before);
                    result = with_persisted_model_preferences(std::move(result));
                }
                append_model_switch_result(result);
            }
            return true;
        }

        bool provider_picker_was_active = false;
        std::optional<int> provider_choice;
        std::function<void(std::optional<std::string>)> provider_on_select;
        std::vector<std::string> provider_list;
        {
            std::lock_guard lock(ui_mutex);
            if (provider_picker_state.active) {
                provider_picker_was_active = true;
                const int count = static_cast<int>(provider_picker_state.providers.size());
                if (event == Event::ArrowUp) {
                    if (count > 0) {
                        provider_picker_state.selected = (provider_picker_state.selected + count - 1) % count;
                    }
                } else if (event == Event::ArrowDown) {
                    if (count > 0) {
                        provider_picker_state.selected = (provider_picker_state.selected + 1) % count;
                    }
                } else if (event == Event::Return) {
                    if (count > 0) {
                        provider_choice     = provider_picker_state.selected;
                        provider_list       = provider_picker_state.providers;
                        provider_on_select  = std::move(provider_picker_state.on_select);
                        provider_picker_state.active = false;
                    }
                } else if (event == Event::Escape) {
                    provider_on_select = std::move(provider_picker_state.on_select);
                    provider_picker_state.active = false;
                } else {
                    // Quick-select by number key
                    for (int n = 1; n <= std::min(count, 9); ++n) {
                        if (event == Event::Character(static_cast<char>('0' + n))) {
                            provider_choice     = n - 1;
                            provider_list       = provider_picker_state.providers;
                            provider_on_select  = std::move(provider_picker_state.on_select);
                            provider_picker_state.active = false;
                            break;
                        }
                    }
                }
            }
        }
        if (provider_picker_was_active) {
            if (provider_choice.has_value() && provider_on_select) {
                provider_on_select(provider_list[static_cast<std::size_t>(*provider_choice)]);
            } else if (!provider_choice.has_value() && provider_on_select) {
                provider_on_select(std::nullopt);
            }
            return true;
        }

        // ── Filesystem browser (folder / file picker) ─────────────────────────
        // The component owns the whole keyboard contract; MainApp only decides
        // what a confirmed path means, via the callback registered on open.
        FileSystemPickerEventResult file_picker_result;
        std::function<void(const std::filesystem::path&, std::string_view)> file_picker_confirm;
        {
            std::lock_guard lock(ui_mutex);
            if (file_picker_state.active) {
                file_picker_result =
                    handle_file_system_picker_event(file_picker_state, event);
                if (file_picker_result.action == FileSystemPickerAction::Confirm
                    && file_picker_state.request.opens_actions) {
                    // Esc from the action menu resumes the exact filter and cursor.
                    file_picker_confirm = file_picker_on_confirm;
                } else if (file_picker_result.action != FileSystemPickerAction::None) {
                    file_picker_confirm = std::exchange(file_picker_on_confirm, {});
                }
            }
        }
        if (file_picker_result.handled) {
            // Invoked outside the lock: handlers may re-enter the UI state.
            if (file_picker_result.action == FileSystemPickerAction::Confirm
                && file_picker_confirm) {
                file_picker_confirm(file_picker_result.path, file_picker_result.shortcut);
            }
            wake_ui();
            return true;
        }

        // ── Local model picker ────────────────────────────────────────────────
        bool local_model_picker_was_active = false;
        std::optional<std::filesystem::path> local_model_selected_path;
        std::filesystem::path navigate_into_dir;
        bool navigate_up = false;
        {
            std::lock_guard lock(ui_mutex);
            if (local_model_picker_state.active) {
                local_model_picker_was_active = true;
                const int count = static_cast<int>(local_model_picker_state.entries.size());
                if (event == Event::ArrowUp) {
                    if (count > 0) {
                        local_model_picker_state.selected =
                            (local_model_picker_state.selected + count - 1) % count;
                    }
                } else if (event == Event::ArrowDown) {
                    if (count > 0) {
                        local_model_picker_state.selected =
                            (local_model_picker_state.selected + 1) % count;
                    }
                } else if (event == Event::Return) {
                    if (count > 0) {
                        const auto& entry =
                            local_model_picker_state.entries[
                                static_cast<std::size_t>(local_model_picker_state.selected)];
                        if (entry.is_directory) {
                            navigate_into_dir = entry.path;
                        } else {
                            local_model_selected_path = entry.path;
                            local_model_picker_state.active = false;
                        }
                    }
                } else if (event == Event::Escape) {
                    const auto parent = local_model_picker_state.current_dir.parent_path();
                    if (parent == local_model_picker_state.current_dir) {
                        local_model_picker_state.active = false;
                    } else {
                        navigate_up = true;
                    }
                }
            }
        }
        if (!navigate_into_dir.empty()) {
            auto new_entries = list_gguf_entries(navigate_into_dir);
            {
                std::lock_guard lock(ui_mutex);
                local_model_picker_state.current_dir = navigate_into_dir;
                local_model_picker_state.entries     = std::move(new_entries);
                local_model_picker_state.selected    = 0;
            }
            wake_ui();
            return true;
        }
        if (navigate_up) {
            const auto parent = [&]() {
                std::lock_guard lock(ui_mutex);
                return local_model_picker_state.current_dir.parent_path();
            }();
            auto new_entries = list_gguf_entries(parent);
            {
                std::lock_guard lock(ui_mutex);
                local_model_picker_state.current_dir = parent;
                local_model_picker_state.entries     = std::move(new_entries);
                local_model_picker_state.selected    = 0;
            }
            wake_ui();
            return true;
        }
        if (local_model_picker_was_active) {
            if (local_model_selected_path.has_value()) {
                const std::string result = select_local_model(*local_model_selected_path);
                append_model_switch_result(result);
            }
            return true;
        }

        bool search_panel_was_active = false;
        std::optional<int> search_jump_index;
        {
            std::lock_guard lock(ui_mutex);
            if (conversation_search_state.active) {
                search_panel_was_active = true;
                bool query_changed = false;

                if (event == Event::Escape || is_ctrl_f_event(event)) {
                    conversation_search_state.active = false;
                } else if (event == Event::ArrowUp) {
                    if (!conversation_search_state.hits.empty()) {
                        const int count = static_cast<int>(conversation_search_state.hits.size());
                        conversation_search_state.selected =
                            (conversation_search_state.selected + count - 1) % count;
                    }
                } else if (event == Event::ArrowDown) {
                    if (!conversation_search_state.hits.empty()) {
                        const int count = static_cast<int>(conversation_search_state.hits.size());
                        conversation_search_state.selected =
                            (conversation_search_state.selected + 1) % count;
                    }
                } else if (event == Event::Return) {
                    if (!conversation_search_state.hits.empty()) {
                        const auto& hit = conversation_search_state.hits[
                            static_cast<std::size_t>(conversation_search_state.selected)];
                        search_jump_index = hit.message_index;
                        conversation_search_state.active = false;
                    }
                } else if (event == Event::Backspace || event == Event::Delete) {
                    if (erase_last_utf8_codepoint(conversation_search_state.query)) {
                        query_changed = true;
                    }
                } else if (event.is_character()) {
                    const std::string input = event.character();
                    if (!input.empty()) {
                        const unsigned char first =
                            static_cast<unsigned char>(input.front());
                        const bool is_control = input.size() == 1 && std::iscntrl(first);
                        if (!is_control) {
                            conversation_search_state.query += input;
                            query_changed = true;
                        }
                    }
                }

                if (query_changed) {
                    refresh_conversation_search_locked();
                }
            }
        }
        if (search_panel_was_active) {
            if (search_jump_index.has_value() && *search_jump_index >= 0) {
                std::size_t message_count = 0;
                {
                    std::lock_guard lock(ui_mutex);
                    message_count = selected_messages->size();
                }
                history_component->JumpToMessage(
                    static_cast<std::size_t>(*search_jump_index),
                    message_count);
            }
            wake_ui();
            return true;
        }

        if (is_ctrl_f_event(event)) {
            {
                std::lock_guard lock(ui_mutex);
                conversation_search_state.active = true;
                conversation_search_state.selected = 0;
                refresh_conversation_search_locked();
            }
            wake_ui();
            return true;
        }

        if (is_ctrl_letter_event(event, 'b')) {  // Ctrl+B — browse for an attachment
            open_attachment_picker();
            return true;
        }

        if (is_ctrl_r_event(event)) {  // Ctrl+R — run code from the latest response
            const auto result = open_code_blocks(std::nullopt);
            if (!result.ok) {
                append_history(std::format("\n✗  {}\n", result.message));
            }
            return true;
        }

        if (event == Event::Escape
            && current_runtime->turn_active()) {
            [[maybe_unused]] const auto ignored = stop_active_terminal();
            return true;
        }

        // Pasted text goes straight to the prompt: a pasted Return or Tab must
        // not run or accept a picker entry, and scanning the whole prompt for
        // pickers on every pasted byte made a long paste quadratic. The
        // pickers catch up on the next frame.
        if (bracketed_paste_open) {
            return false;
        }

        if (tab_shortcut) {
            navigate_thread_tabs(*tab_shortcut);
            return true;
        }

        auto command_snapshot = current_command_snapshot();
        sync_command_picker(command_snapshot);
        // While a prompt edit is pending the composer holds a prompt, not a
        // command line: Enter belongs to the edit, so no command picker opens.
        if (!message_edit && !command_snapshot.suggestions.empty() && !command_picker.suppressed) {
            if (event == Event::Return && command_snapshot.insert_prompt) {
                return insert_from_prompt_history(command_snapshot.active->token);
            }
            if (event == Event::Return
                && command_snapshot.active.has_value()
                && trim_ascii(input_text) == command_snapshot.active->token) {
                // Submit a command-only input directly from the autocomplete
                // layer. Letting an exact command fall through to the focused
                // Input component required a second navigation event on some
                // terminals after the command opened an overlay.
                return execute_selected_command();
            }
            if (event == Event::Return && has_pending_command_completion()) {
                return accept_selected_command();
            }
            if (event == Event::Tab) {
                return accept_selected_command();
            }
            if (event == Event::ArrowDown) {
                command_picker.navigate_down(static_cast<int>(command_snapshot.suggestions.size()));
                return true;
            }
            // Escape dismisses the command picker so user can navigate history.
            // suppress() keeps the key so sync() won't re-show the picker
            // until the input text actually changes.
            if (event == Event::Escape) {
                command_picker.suppress();
                return true;
            }
            if (event == Event::ArrowUp) {
                command_picker.navigate_up(static_cast<int>(command_snapshot.suggestions.size()));
                return true;
            }
        }

        auto inline_snapshot = current_inline_command_snapshot();
        sync_inline_command_picker(inline_snapshot);
        if (!message_edit && inline_command_picker_visible(inline_snapshot)) {
            const int count = static_cast<int>(inline_snapshot.suggestions.size());
            if (event == Event::Tab
                || (event == Event::Return && inline_command_accepts_on_enter(inline_snapshot))) {
                return accept_selected_inline_command();
            }
            if (event == Event::ArrowDown) {
                inline_command_picker.navigate_down(count);
                return true;
            }
            if (event == Event::ArrowUp) {
                inline_command_picker.navigate_up(count);
                return true;
            }
            // Dismissed until the token changes, so prose that starts like a
            // command can still be sent as typed.
            if (event == Event::Escape) {
                inline_command_picker.suppress();
                return true;
            }
        }

        auto mention_snapshot = current_mention_snapshot();
        sync_mention_picker(mention_snapshot);
        if (!mention_snapshot.suggestions.empty()) {
            if (event == Event::Return && has_pending_mention_completion()) {
                return accept_selected_mention();
            }
            if (event == Event::Tab) {
                return accept_selected_mention();
            }
            if (event == Event::ArrowDown) {
                mention_picker.navigate_down(static_cast<int>(mention_snapshot.suggestions.size()));
                return true;
            }
            if (event == Event::ArrowUp) {
                mention_picker.navigate_up(static_cast<int>(mention_snapshot.suggestions.size()));
                return true;
            }
        } else {
            auto reference_snapshot = current_session_reference_snapshot();
            sync_session_reference_picker(reference_snapshot);
            if (session_reference_picker_visible(reference_snapshot)) {
                const int count = static_cast<int>(reference_snapshot.suggestions.size());
                if (event == Event::Tab
                    || (event == Event::Return
                        && session_reference_accepts_on_enter(reference_snapshot))) {
                    return accept_selected_session_reference();
                }
                if (event == Event::ArrowDown) {
                    session_reference_picker.navigate_down(count);
                    return true;
                }
                if (event == Event::ArrowUp) {
                    session_reference_picker.navigate_up(count);
                    return true;
                }
                // Dismissed until the query changes, so a `#tag` that happens
                // to match a title never blocks sending the prompt.
                if (event == Event::Escape) {
                    session_reference_picker.suppress();
                    return true;
                }
            }
            auto note_snapshot = current_note_reference_snapshot();
            sync_note_reference_picker(note_snapshot);
            if (note_reference_picker_visible(note_snapshot)) {
                const int count = static_cast<int>(note_snapshot.suggestions.size());
                if (event == Event::Tab
                    || (event == Event::Return && note_reference_accepts_on_enter(note_snapshot))) {
                    return accept_selected_note_reference();
                }
                if (event == Event::ArrowDown) {
                    note_reference_picker.navigate_down(count);
                    return true;
                }
                if (event == Event::ArrowUp) {
                    note_reference_picker.navigate_up(count);
                    return true;
                }
                // Dismissed until the query changes, so `$TERM` matching a
                // note's title never blocks sending the prompt.
                if (event == Event::Escape) {
                    note_reference_picker.suppress();
                    return true;
                }
            }
        }

        // A pending prompt edit is what Esc cancels first: the draft comes
        // back and the conversation is untouched.
        if (message_edit && event == Event::Escape) {
            cancel_message_edit();
            return true;
        }

        // An open document pane is the nearest thing Esc can dismiss once a
        // running turn and the pickers have had it (the focused pane handles
        // its own Esc above). F6 or /open brings it back.
        if (event == Event::Escape && document_pane.open) {
            document_pane.close();
            document_pane_open.store(false, std::memory_order_relaxed);
            wake_ui();
            return true;
        }

        if (event == Event::Escape) {
            if (!record_escape_press(double_escape_state)) {
                return true;
            }

            command_picker.key.clear();
            command_picker.selected = 0;
            command_picker.suppress();
            mention_picker.key.clear();
            mention_picker.selected = 0;

            if (!input_text.empty()) {
                prompt_history.save(prompt_history_scope(), input_text,
                                    core::history::PromptKind::Draft);
                input_text.clear();
                input_cursor_position = 0;
                append_history("\n↶  Draft cleared. Press Up to restore it.\n");
                wake_ui();
                return true;
            }

            open_rewind_menu();
            return true;
        }

        // Option+Enter / Alt+Enter submits using the alternate mid-turn mode
        // (queues when default is Steer; steers when default is Queue).
        if (is_alt_enter_event(event)) {
            submit_composer_input(SubmitGesture::Alternate);
            return true;
        }

        if (event == Event::F2) {
            current_mode_idx = (current_mode_idx + 1) % static_cast<int>(modes.size());
            agent->set_mode(modes[current_mode_idx].first);
            return true;
        }
        if (is_ctrl_letter_event(event, 's')) {
            return open_workspace_directory_picker({});
        }
        // Ctrl+Q — the project's notes. Flow control is off in raw mode, so
        // the terminal passes it through, and no other binding claims it.
        if (is_ctrl_letter_event(event, 'q')) {
            if (modal_owns_screen()) return true;
            return open_notes();
        }
        if (is_ctrl_p_event(event)) {
            return open_model_picker();
        }
        if (is_ctrl_t_event(event)) {
            return insert_from_prompt_history();
        }
        // Ctrl+N — start a new thread (agentty-compatible). Archives the current
        // conversation so it remains switchable via /threads.
        if (is_ctrl_n_event(event)) {
            if (const auto err = start_new_thread(); err.has_value()) {
                append_history(std::format("\n✗  {}\n", *err));
            }
            return true;
        }
        // Enhanced-keyboard Ctrl+J / Ctrl+H aliases open the thread browser.
        if (is_ctrl_j_event(event) || is_ctrl_h_event(event)) {
            open_threads_picker();
            return true;
        }
        if (is_ctrl_l_event(event)) {  // Ctrl+L — clear screen (same as /clear)
            clear_screen();
            return true;
        }
        // Ctrl+G matches Claude Code's external-editor binding.
        if (is_ctrl_g_event(event)) {
            return open_external_editor();
        }
        // Gemini CLI binds Ctrl+X to the same external editor as Ctrl+G. Filo
        // gives the draft Ctrl+G alone and spends Ctrl+X on the other thing
        // worth opening: what the last turn changed. Ctrl+Shift+X widens it to
        // the whole conversation where the terminal can report Shift; a legacy
        // one sends Ctrl+X's byte for both, and /changes all covers it.
        if (is_ctrl_x_event(event)) {
            return open_diff_comparer(core::commands::ChangesScope::LatestTurn);
        }
        if (is_ctrl_shift_x_event(event)) {
            return open_diff_comparer(core::commands::ChangesScope::Conversation);
        }
        if (is_ctrl_v_event(event)) {  // Ctrl+V — paste clipboard content / image
            if (const auto image_path = read_clipboard_image_to_temp(); image_path.has_value()) {
                const std::string mention = std::format(
                    "@\"{}\"",
                    image_path->string());
                insert_token_with_spacing(input_text, input_cursor_position, mention);
                append_history(std::format(
                    "\n\xe2\x84\xb9  Pasted clipboard image as context: {}\n",
                    image_path->string()));
                wake_ui();
                return true;
            }

            if (const auto text = read_clipboard_text(); text.has_value() && !text->empty()) {
                insert_text_at_cursor(
                    input_text,
                    input_cursor_position,
                    normalize_newlines(*text));
                wake_ui();
                return true;
            }

            append_history(
                "\n\xe2\x9c\x97  Clipboard paste is unavailable (no compatible clipboard provider found).\n");
            wake_ui();
            return true;
        }
        if (is_ctrl_y_event(event)) {  // Ctrl+Y — toggle YOLO approvals
            const bool enable_yolo = !is_yolo_mode_enabled();
            set_yolo_mode_enabled(enable_yolo);
            append_history(enable_yolo
                ? "\n\xe2\x9a\xa0  Approval mode set to YOLO: sensitive tools will auto-run.\n"
                : "\n\xe2\x84\xb9  Approval mode set to PROMPT: sensitive tools require confirmation.\n");
            return true;
        }
        if (is_ctrl_o_event(event)) {  // Ctrl+O — toggle verbose output expansion
            tool_output_expanded = !tool_output_expanded;
            append_history(tool_output_expanded
                ? "\n\xe2\x84\xb9  Verbose output view set to EXPANDED: full tool output and all disclosure details are visible.\n"
                : "\n\xe2\x84\xb9  Verbose output view set to COMPACT: long output is collapsed (you can still click disclosure rows).\n");
            return true;
        }
        if (is_ctrl_c_event(event)) {
            // Graded and scoped to this tab: the running tool, else the
            // session, else the app (confirmed when other tabs are working).
            const bool direct_shell_running =
                direct_shell_state->has_active_for(session_id);
            const std::size_t others_working = other_threads_working();
            const auto action = decide_ctrl_c({
                .tool_running = direct_shell_running || agent->tools_running(),
                .session_running = current_thread_has_stoppable_activity(),
                .other_threads_working = others_working,
            });
            if (action == CtrlCAction::InterruptTool) {
                reset_quit_confirm();
                const bool shell_interrupted = direct_shell_running
                    && direct_shell_state->interrupt_active_for(session_id);
                const bool tools_interrupted = agent->interrupt_running_tools();
                if (tools_interrupted || shell_interrupted) {
                    const bool session_running = current_runtime
                        && (current_runtime->turn_active()
                            || current_runtime->review_active());
                    append_history(session_running
                        ? "\n»  Interrupted the running tool; the session continues. "
                          "Press Ctrl+C again to stop the session.\n"
                        : "\n»  Interrupted the running command.\n");
                    return true;
                }
                // The tool finished before the press reached it: the press
                // belongs to the level below.
            }
            if (action == CtrlCAction::InterruptTool
                || action == CtrlCAction::StopSession) {
                reset_quit_confirm();
                if (const auto result = stop_current_thread(); result.ok) {
                    append_history(std::format("\n»  {}\n", result.message));
                }
                return true;
            }
            if (action == CtrlCAction::ConfirmExit
                && !confirm_quit_or_arm("Ctrl+C")) {
                append_history(std::format(
                    "\n»  {} other thread{} still working. Press Ctrl+C again to quit "
                    "and stop {}.\n",
                    others_working,
                    others_working == 1 ? " is" : "s are",
                    others_working == 1 ? "it" : "them"));
                return true;
            }
            screen.ExitLoopClosure()();
            return true;
        }

        // Up/Down arrows with no active autocomplete → navigate history
        if (event == Event::ArrowUp) {
            return navigate_history_prev();
        }
        if (event == Event::ArrowDown) {
            return navigate_history_next();
        }

        // ── Ctrl+D: delete-right; close the visible tab or confirm app exit ─
        if (is_ctrl_d_event(event)) {
            if (!input_text.empty()) {
                // Normalize terminal-specific Ctrl+D variants through PromptInput's
                // canonical control-byte handler.
                reset_quit_confirm();
                input_component->OnEvent(Event::Special({4}));
                return true;
            }

            if (thread_runtimes.size() > 1) {
                reset_quit_confirm();
                if (const auto error = close_current_thread();
                    error.has_value()) {
                    append_history(std::format("\n✗  {}\n", *error));
                }
                return true;
            }

            if (confirm_quit_or_arm("Ctrl+D")) {
                screen.ExitLoopClosure()();
            }
            return true;
        }

        // ── History panel scroll ─────────────────────────────────────────────
        // Route mouse wheel events to the history component (even when input
        // focused), unless the prompt under the pointer takes them. The box is
        // checked here because the input keeps its last one while a panel
        // replaces it on screen.
        if (event.is_mouse()) {
            if (wheel_direction(event) != 0
                && prompt_input_box.Contain(event.mouse().x, event.mouse().y)
                && input_component->OnEvent(event)) {
                return true;
            }
            if (history_component->HandleWheel(event)) return true;
        }

        // Page Up / Page Down also scroll history (large step).
        if (event == Event::PageUp) {
            history_component->ScrollPageUp();
            return true;
        }
        if (event == Event::PageDown) {
            history_component->ScrollPageDown();
            return true;
        }

        return false;
    });
    auto main_container = Container::Vertical({
        history_component | flex,
        component
    });
    // Focus the input AFTER the container is built so TakeFocus() can propagate
    // up through the component tree correctly.
    input_component->TakeFocus();

    // ── Renderer ─────────────────────────────────────────────────────────────
    // An exception from a frame or a key used to abort the process and lose
    // the turn in flight; the barrier logs it and keeps the session running.
    const FaultBarrier fault_barrier;
    auto renderer = Renderer(main_container, fault_barrier.guard_render([&]() {
        composer_has_draft.store(!input_text.empty(), std::memory_order_relaxed);
        refresh_status_labels();
        auto command_snapshot = current_command_snapshot();
        sync_command_picker(command_snapshot);
        auto inline_snapshot = current_inline_command_snapshot();
        sync_inline_command_picker(inline_snapshot);
        auto mention_snapshot = current_mention_snapshot();
        sync_mention_picker(mention_snapshot);
        auto reference_snapshot = current_session_reference_snapshot();
        sync_session_reference_picker(reference_snapshot);
        auto note_snapshot = current_note_reference_snapshot();
        sync_note_reference_picker(note_snapshot);
        
        bool                   perm_active = false;
        bool                   model_picker_active = false;
        bool                   model_provider_picker_active = false;
        bool                   provider_model_picker_active = false;
        bool                   command_option_picker_active = false;
        bool                   provider_picker_active = false;
        bool                   review_picker_active = false;
        bool                   review_activity_active = false;
        bool                   review_details_panel_visible = false;
        ReviewProgressView     review_view_snapshot;
        bool                   settings_panel_active = false;
        bool                   authentication_recovery_active = false;
        std::string            perm_tool, perm_args, perm_allow_label;
        std::string            review_activity_hint;
        std::string            settings_panel_status;
        std::string            authentication_recovery_provider;
        std::string            authentication_recovery_reason;
        bool                   authentication_recovery_retry_safe = false;
        ToolDiffPreview        perm_diff;
        int                    perm_selected = 0;
        int                    model_picker_selected = 0;
        int                    model_provider_picker_selected = 0;
        int                    provider_model_picker_selected = 0;
        int                    command_option_picker_selected = 0;
        int                    provider_picker_selected = 0;
        int                    review_picker_selected = 0;
        int                    settings_panel_selected = 0;
        std::optional<std::size_t> settings_panel_open_category;
        int                    authentication_recovery_selected = 0;
        std::vector<std::string> provider_picker_providers;
        std::vector<tui::ModelProviderPickerRow> model_provider_picker_providers;
        std::vector<tui::ModelPickerRow> provider_model_picker_models;
        std::string provider_model_picker_provider;
        tui::ProviderModelPickerKeys provider_model_picker_keys;
        tui::ModelCatalogStatus provider_model_picker_catalog_status;
        bool model_provider_picker_previous_model = false;
        std::string model_picker_purpose;
        std::string            command_option_picker_title;
        std::string            command_option_picker_current;
        std::string            command_option_picker_help;
        std::vector<tui::OptionPickerRow> command_option_picker_options;
        ReviewPickerMode       review_picker_mode = ReviewPickerMode::SelectTarget;
        std::string            review_picker_input;
        std::vector<ReviewBaseRef> review_picker_base_refs;
        int                    review_picker_base_ref_selected = 0;
        std::chrono::steady_clock::time_point review_activity_started_at =
            std::chrono::steady_clock::time_point::min();
        core::config::SettingsScope settings_panel_scope = core::config::SettingsScope::User;
        std::optional<std::string> settings_panel_typed;
        bool                            local_model_picker_active   = false;
        int                             local_model_picker_selected = 0;
        std::string                     local_model_picker_dir;
        std::vector<tui::LocalModelEntry> local_model_picker_entries;
        FileSystemPickerState           file_picker_snapshot;
        bool                            session_picker_active = false;
        NotesPanelState                 notes_panel_snapshot;
        int                             session_picker_selected = 0;
        SessionPickerResource           session_picker_resource =
            SessionPickerResource::SavedSessions;
        std::vector<core::session::SessionInfo> session_picker_filtered;
        std::string                     session_picker_current_id;
        std::string                     session_picker_query;
        bool                            session_picker_filter_active = false;
        bool                            session_picker_rename_active = false;
        InlineLineEdit                  session_picker_rename_editor;
        std::string                     session_picker_status;
        std::unordered_set<std::string> session_picker_running_ids;
        std::unordered_set<std::string> session_picker_bookmarked;
        PromptsPickerState prompts_picker_snapshot;
        BookmarksPanelState bookmarks_panel_snapshot;
        bool                            rewind_picker_active = false;
        int                             rewind_picker_selected = 0;
        std::vector<RewindPickerOption> rewind_picker_options;
        CodeBlockRunnerState            code_block_runner_snapshot;
        bool                            conversation_search_active = false;
        int                             conversation_search_selected = 0;
        std::string                     conversation_search_query;
        std::vector<tui::ConversationSearchHit> conversation_search_hits;
        bool                            stderr_panel_active = false;
        std::vector<std::string>        stderr_panel_lines;
        bool                            remote_activity_panel_active = false;
        std::size_t                     remote_activity_panel_selected = 0;
        bool                            usage_panel_visible = false;
        WorkspaceDetailsPanelState      workspace_panel_snapshot;
        McpServersPanelState            mcp_servers_panel_snapshot;
        AgentsVisualizerPanelState      agents_visualizer_snapshot;
        tui::StatusQuickPickState       status_quick_pick_render;
        const Box*                      hovered_status_render = nullptr;
        std::size_t                     queued_turn_count = 0;
        std::string                     external_session_status;
        const int mcp_server_count = static_cast<int>(
            core::mcp::McpConnectionManager::get_instance().configured_count());
        {
            std::lock_guard lock(ui_mutex);
            if (conversation_search_state.active) {
                refresh_conversation_search_locked();
            }
            if (auto prompt = thread_modals.permission_view(session_id)) {
                perm_active       = true;
                perm_tool         = prompt->tool_name;
                perm_args         = prompt->args_preview;
                perm_diff         = prompt->diff_preview;
                perm_selected     = prompt->selected;
                perm_allow_label  = prompt->allow_label;
            }
            model_picker_active   = model_picker_state.active;
            model_picker_selected = model_picker_state.selected;
            model_provider_picker_active = model_provider_picker_state.active;
            model_provider_picker_selected = model_provider_picker_state.selected;
            if (model_provider_picker_active) model_provider_picker_providers = model_provider_picker_state.providers;
            provider_model_picker_active = provider_model_picker_state.active;
            provider_model_picker_selected = provider_model_picker_state.selected;
            provider_model_picker_provider = provider_model_picker_state.provider_name;
            if (provider_model_picker_active) provider_model_picker_models = provider_model_picker_state.models;
            provider_model_picker_keys = provider_model_picker_state.keys;
            provider_model_picker_catalog_status = provider_model_picker_state.catalog_status;
            model_provider_picker_previous_model =
                model_provider_picker_state.previous_model_available;
            model_picker_purpose = model_picker_sink ? model_picker_sink->purpose : std::string{};
            command_option_picker_active = command_option_picker_state.active;
            command_option_picker_selected = command_option_picker_state.selected;
            command_option_picker_title = command_option_picker_state.title;
            command_option_picker_current = command_option_picker_state.current_value;
            command_option_picker_help = command_option_picker_state.help_text;
            if (command_option_picker_active) command_option_picker_options = command_option_picker_state.options;
            provider_picker_active    = provider_picker_state.active;
            provider_picker_selected  = provider_picker_state.selected;
            if (provider_picker_active) provider_picker_providers = provider_picker_state.providers;
            review_picker_active = review_picker_state.active;
            review_picker_selected = review_picker_state.selected;
            review_picker_mode = review_picker_state.mode;
            review_picker_input = review_picker_state.input_text;
            if (review_picker_active) review_picker_base_refs = review_picker_state.filtered_base_refs;
            review_picker_base_ref_selected = review_picker_state.selected_base_ref;
            {
                auto review = current_runtime->review_activity();
                review_activity_active = review.active;
                review_activity_hint = review.hint;
                review_activity_started_at = review.started_at;
                review_view_snapshot = std::move(review.view);
            }
            review_details_panel_visible =
                review_details_panel_active && review_activity_active;
            settings_panel_active = settings_panel_state.active;
            settings_panel_open_category = settings_panel_state.open_category;
            settings_panel_selected = settings_panel_state.open_category.has_value()
                ? settings_panel_state.selected
                : settings_panel_state.category_selected;
            settings_panel_scope = settings_panel_state.scope;
            settings_panel_status = settings_panel_state.status_message;
            settings_panel_typed = settings_panel_state.text_entry.active()
                ? std::optional<std::string>(settings_panel_state.text_entry.text())
                : std::nullopt;
            authentication_recovery_active =
                authentication_recovery_state.active.has_value()
                && authentication_recovery_state.active->runtime
                && authentication_recovery_state.active->runtime->session_id()
                    == session_id;
            if (authentication_recovery_active) {
                authentication_recovery_provider =
                    authentication_recovery_state.active->provider.display_name;
                authentication_recovery_reason =
                    authentication_recovery_state.active->request.reason;
                authentication_recovery_retry_safe =
                    authentication_recovery_state.active->request.retry_safe;
                authentication_recovery_selected =
                    authentication_recovery_state.selected;
            }
            local_model_picker_active   = local_model_picker_state.active;
            local_model_picker_selected = local_model_picker_state.selected;
            local_model_picker_dir      = local_model_picker_state.current_dir.string();
            if (local_model_picker_active) local_model_picker_entries = local_model_picker_state.entries;
            if (file_picker_state.active) file_picker_snapshot = file_picker_state;
            session_picker_active = session_picker_state.active;
            if (notes_panel_state.active) notes_panel_snapshot = notes_panel_state;
            session_picker_selected = session_picker_state.selected;
            session_picker_resource = session_picker_state.resource;
            if (session_picker_active) session_picker_filtered = session_picker_state.filtered;
            session_picker_current_id = session_picker_state.current_session_id;
            session_picker_query = session_picker_state.query;
            session_picker_filter_active =
                session_picker_state.mode == SessionPickerMode::Filter;
            session_picker_rename_active =
                session_picker_state.mode == SessionPickerMode::Rename;
            session_picker_rename_editor = session_picker_state.rename_editor;
            session_picker_status = session_picker_state.status_message;
            if (session_picker_active) session_picker_bookmarked = session_picker_state.bookmarked;
            prompts_picker_snapshot = prompts_picker_state;
            if (bookmarks_panel_state.active) bookmarks_panel_snapshot = bookmarks_panel_state;
            rewind_picker_active = rewind_picker_state.active;
            rewind_picker_selected = rewind_picker_state.selected;
            rewind_picker_options = rewind_picker_state.options;
            code_block_runner_snapshot = code_block_runner.state();
            conversation_search_active = conversation_search_state.active;
            conversation_search_selected = conversation_search_state.selected;
            conversation_search_query = conversation_search_state.query;
            if (conversation_search_active) conversation_search_hits = conversation_search_state.hits;
            stderr_panel_lines = app_error_inbox.snapshot();
            if (current_runtime) {
                auto thread_errors = current_runtime->errors().snapshot();
                stderr_panel_lines.insert(stderr_panel_lines.end(),
                    std::make_move_iterator(thread_errors.begin()),
                    std::make_move_iterator(thread_errors.end()));
            }
            stderr_panel_active = !stderr_panel_lines.empty();
            remote_activity_panel_active = remote_activity_panel_state.active;
            remote_activity_panel_selected = remote_activity_panel_state.selected;
            usage_panel_visible = usage_details_panel_active;
            workspace_panel_snapshot = workspace_details_panel_state;
            mcp_servers_panel_snapshot = mcp_servers_panel_state;
            if (mcp_server_count == 0) {
                mcp_servers_panel_state.active = false;
                mcp_servers_panel_snapshot.active = false;
            }
            agents_visualizer_snapshot = agents_visualizer_panel_state;
            if ((status_quick_pick_state.active || hovered_status_box)
                && blocks_status_quick_pick_locked()) {
                status_quick_pick_state.active = false;
                hovered_status_box = nullptr;
            }
            if (status_quick_pick_state.active) status_quick_pick_render = status_quick_pick_state;
            hovered_status_render = hovered_status_box;
            queued_turn_count = current_runtime->queued_turn_count();
        }
        auto remote_activity_snapshot = opts.remote_mcp_server_enabled
            ? remote_activity_hub.snapshot(remote_activity_panel_active)
            : core::mcp::RemoteActivitySnapshot{};
        if (opts.remote_mcp_server_enabled
            && remote_activity_snapshot.server_state
                == core::mcp::RemoteServerState::disabled) {
            // The daemon thread may not have published its first lifecycle
            // event yet, but the composition root has already enabled it.
            remote_activity_snapshot.server_state =
                core::mcp::RemoteServerState::starting;
        }
        // At most one external session runs at a time: while either is busy the
        // event loop swallows every key but the cancel gesture.
        external_session_status = external_editor.status_label();
        if (external_session_status.empty()) {
            external_session_status = diff_comparer.status_label();
        }
        if (external_session_status.empty()) {
            external_session_status = notes_editor.status_label();
        }
        if (session_picker_active) session_picker_running_ids = thread_runtimes.running_session_ids();

        std::vector<ThreadTab> thread_tabs;
        thread_tab_session_ids.clear();
        if (thread_tabs_visible()) {
            const auto runtimes = thread_runtimes.ordered_snapshot();
            const auto selected_runtime = thread_runtimes.current();
            thread_tabs.reserve(runtimes.size());
            thread_tab_session_ids.reserve(runtimes.size());
            for (const auto& runtime : runtimes) {
                auto tab = runtime->tab_identity();
                const bool renaming = thread_tab_rename
                    && thread_tab_rename->session_id == tab.session_id;
                thread_tabs.push_back(ThreadTab{
                    .label = std::move(tab.label),
                    .active = runtime == selected_runtime,
                    .activity = turn_activity_state(*runtime, runtime->unseen_completion()),
                    .waiting = thread_modals.waiting(tab.session_id),
                    .closing = fork_tab_sweeper.closing(runtime),
                    .rename = renaming ? std::optional(thread_tab_rename->edit) : std::nullopt,
                    .hovered = hovered_thread_tab == tab.session_id,
                    .just_renamed = renamed_thread_tab == tab.session_id
                        && std::chrono::steady_clock::now() < renamed_thread_tab_until,
                });
                thread_tab_session_ids.push_back(std::move(tab.session_id));
            }
        }

        const bool question_dialog_active = thread_modals.question_visible(session_id);
        
        auto history_el = history_component->Render() | flex;
        if (document_pane.open && !document_pane.reader.empty()) {
            document_pane.reader.refresh(std::chrono::steady_clock::now());
            auto pane = render_document_pane(document_pane);
            if (const auto width = document_pane_split_width(Terminal::Size().dimx)) {
                history_el = hbox({
                    std::move(history_el) | flex,
                    separator() | color(ColorTextMuted),
                    text(" "),
                    std::move(pane) | size(WIDTH, EQUAL, *width - 2),
                }) | flex;
            } else {
                // Too narrow to share: the pane takes the transcript's place
                // until it is closed.
                history_el = std::move(pane) | flex;
            }
        }

        // The row above the tabs: the keys of a name being edited.
        std::string_view thread_tab_hint;
        if (thread_tab_rename) {
            thread_tab_hint = "Enter save \xc2\xb7 Esc cancel \xc2\xb7 Empty restores the automatic name";
        }

        Element banner_el = emptyElement();
        if (ui_show_banner) {
            banner_el = render_startup_banner_panel(
                core::llm::provider_display_name(active_provider_name),
                active_model_name.empty() ? "<provider default>" : active_model_name,
                mcp_server_count,
                context_sources_label,
                provider_setup_hint(active_provider_name),
                current_time_str(),
                thread_tabs,
                &thread_tab_hitboxes,
                PopoverTrigger{.hitbox = &agents_status_box,
                               .open = agents_visualizer_snapshot.active},
                ui_show_spinner.load(std::memory_order_relaxed),
                animation_tick.load(std::memory_order_relaxed),
                PopoverTrigger{.hitbox = &mcp_servers_status_box,
                               .open = mcp_servers_panel_snapshot.active},
                thread_tab_hint);
        } else {
            agents_status_box = {0, -1, 0, -1};
            mcp_servers_status_box = kEmptyBox;
            thread_tab_hitboxes.clear();
            thread_tab_session_ids.clear();
        }

        // ── Rate limit and context info for bottom panel & status bar ──
        const std::string visible_session_id = current_runtime->session_id();
        std::string budget_str =
            core::budget::BudgetTracker::get_instance().status_string(
                visible_session_id);
        const auto context_window = agent->context_window_snapshot();
        const int32_t ctx_pct = context_window.remaining_pct;

        const Color ctx_color = context_left_color(ctx_pct);
        
        // Get rate limit info from the current provider (for Anthropic/OAuth users)
        auto rate_limit_info = llm_provider->get_last_rate_limit_info();
        
        // Update our local rate limit state for quota notifications
        {
            std::lock_guard lock(ui_mutex);
            rate_limit_state.latest = rate_limit_info;
        }
        // Check for quota notifications
        check_and_notify_quota();

        // Billing behavior belongs to the active provider. Usage windows remain
        // a fallback for aggregate/router providers that expose subscription quota.
        const bool is_subscription = !llm_provider->should_estimate_cost()
            || !rate_limit_info.usage_windows.empty();
        const double plan_credits = is_subscription
            ? core::budget::BudgetTracker::get_instance().session_plan_credits(
                  visible_session_id)
            : 0.0;

        const auto visible_workspace = agent->workspace_snapshot();

        // ── Permission overlay ───────────────────────────────────────────
        Element bottom_el;
        bool composer_panel_shown = false;
        prompt_input_box = kEmptyBox;
        if (!external_session_status.empty()) {
            bottom_el = render_default_prompt_panel(
                hbox({
                    text(external_session_status) | color(ColorTextSecondary) | xflex,
                    text("Esc to cancel") | color(ColorTextMuted),
                }),
                {});
        } else if (workspace_panel_snapshot.active) {
            const auto max_lines = std::clamp(Terminal::Size().dimy / 2 - 5, 1, 12);
            if (workspace_panel_snapshot.security) {
                const auto policy = core::policy::active_policy();
                const auto& sandbox = core::landrun::LandrunSettings::instance();
                bottom_el = render_security_details_panel(
                    security_detail_entries(sandbox.mode(), sandbox.excluded_paths(), policy.get()),
                    workspace_panel_snapshot.selected, max_lines);
            } else {
                bottom_el = render_workspace_details_panel(
                    visible_workspace.snapshot(), workspace_panel_snapshot.selected, max_lines);
            }
        } else if (usage_panel_visible) {
            auto total = core::budget::BudgetTracker::get_instance().session_total(
                visible_session_id);
            double cost = core::budget::BudgetTracker::get_instance().session_cost_usd(
                visible_session_id);
            const auto reset_view = usage_resets.view();
            bottom_el = render_usage_details_panel(
                rate_limit_info,
                core::llm::provider_display_name(active_provider_name),
                active_model_name,
                effort_badge(),
                is_subscription,
                total,
                cost,
                ctx_pct,
                plan_credits,
                &reset_view,
                &usage_resets.hitboxes());
        } else if (review_details_panel_visible) {
            auto& review_view = review_view_snapshot;
            if (review_view.elapsed.empty()
                && review_activity_started_at
                    != std::chrono::steady_clock::time_point::min()) {
                review_view.elapsed = format_elapsed_compact(
                    std::chrono::duration_cast<std::chrono::seconds>(
                        std::chrono::steady_clock::now() - review_activity_started_at));
            }
            if (review_view.hint.empty()) {
                review_view.hint = review_activity_hint;
            }
            bottom_el = render_review_details_panel(
                review_view,
                animation_tick.load(std::memory_order_relaxed),
                ui_show_spinner.load(std::memory_order_relaxed),
                std::clamp(Terminal::Size().dimy / 2 - 6, 1, 12));
        } else if (remote_activity_panel_active) {
            bottom_el = render_remote_activity_panel(
                remote_activity_snapshot,
                remote_activity_panel_selected);
        } else if (authentication_recovery_active) {
            bottom_el = render_authentication_recovery_panel(
                authentication_recovery_provider,
                authentication_recovery_reason,
                authentication_recovery_retry_safe,
                authentication_recovery_selected);
        } else if (settings_panel_active) {
            const auto& scope_overlay =
                config_manager.get_settings_overlay(settings_panel_scope);
            const std::string scope_path = config_manager.get_settings_path(
                settings_panel_scope,
                agent->workspace_snapshot().primary()).string();
            // Pages with a row per provider or tool can outgrow the terminal:
            // draw as many rows as fit under the startup banner, and scroll.
            const int scrolling_page_rows = std::clamp((Terminal::Size().dimy - 26) / 2, 3, 12);
            if (settings_panel_open_category.has_value()
                && is_agents_category(*settings_panel_open_category)) {
                bottom_el = render_settings_panel(
                    settings_scope_label(settings_panel_scope),
                    config_manager.get_subagent_overlay_path(
                        settings_panel_scope, agent->workspace_snapshot().primary()).string(),
                    kAgentsSettingsCategory,
                    subagent_settings_page.panel_rows(settings_panel_scope),
                    subagent_settings_page.selected(),
                    settings_panel_status,
                    subagent_settings_page.note(settings_panel_scope));
            } else if (settings_panel_open_category.has_value()
                       && is_effort_category(*settings_panel_open_category)) {
                const std::string session_note = session_effort_value.empty()
                    ? std::string{}
                    : std::format(
                          "This conversation runs at {} (/effort). The levels below apply "
                          "once /effort is auto, and to every other conversation.",
                          effort_badge());
                bottom_el = render_settings_panel(
                    settings_scope_label(settings_panel_scope),
                    scope_path,
                    kEffortSettingsCategory,
                    effort_settings_page.panel_rows(settings_panel_scope),
                    effort_settings_page.selected(),
                    settings_panel_status,
                    session_note,
                    scrolling_page_rows);
            } else if (settings_panel_open_category.has_value()
                       && is_tools_category(*settings_panel_open_category)) {
                bottom_el = render_settings_panel(
                    settings_scope_label(settings_panel_scope),
                    scope_path,
                    kToolsSettingsCategory,
                    tool_settings_page.panel_rows(settings_panel_scope),
                    tool_settings_page.selected(),
                    settings_panel_status,
                    session_tools_override
                        ? std::format("This process runs --tools {}. The rows below show the "
                                      "saved choice and apply once you change tools here. {}",
                                      core::tools::tool_selection_label(
                                          core::tools::ToolSelection::from_setting(*session_tools_override)),
                                      tool_settings_page.note(settings_panel_scope))
                        : tool_settings_page.note(settings_panel_scope),
                    scrolling_page_rows);
            } else if (settings_panel_open_category.has_value()) {
                std::vector<SettingsPanelRow> settings_rows;
                for (const int index :
                     settings_indices_in_category(*settings_panel_open_category)) {
                    const auto& definition =
                        settings_definitions[static_cast<std::size_t>(index)];
                    const auto scoped_value =
                        managed_setting_value(scope_overlay, definition.key);
                    const bool selected =
                        static_cast<int>(settings_rows.size()) == settings_panel_selected;
                    settings_rows.push_back(SettingsPanelRow{
                        .label = definition.label,
                        .value = setting_choice_label(
                            definition,
                            scoped_value.value_or(effective_setting_value(definition.key))),
                        .description = definition.description,
                        .inherited = !scoped_value.has_value(),
                        .custom_hint = definition.custom ? definition.custom->hint : "",
                        .typed = selected ? settings_panel_typed : std::nullopt,
                    });
                }

                const auto& category = settings_categories[*settings_panel_open_category];
                std::string note;
                if (category == kStorageSettingsCategory) {
                    const auto usage = storage_usage_snapshot();
                    note = usage ? describe_storage_usage(*usage) : "On disk: measuring…";
                }
                bottom_el = render_settings_panel(
                    settings_scope_label(settings_panel_scope),
                    scope_path,
                    category,
                    settings_rows,
                    settings_panel_selected,
                    settings_panel_status,
                    note);
            } else {
                std::vector<SettingsCategoryRow> category_rows;
                category_rows.reserve(settings_categories.size());
                for (std::size_t category = 0; category < settings_categories.size();
                     ++category) {
                    const auto indices = settings_indices_in_category(category);
                    int set_in_scope = 0;
                    for (const int index : indices) {
                        if (managed_setting_value(
                                scope_overlay,
                                settings_definitions[static_cast<std::size_t>(index)].key)
                                .has_value()) {
                            ++set_in_scope;
                        }
                    }
                    std::size_t row_count = indices.size();
                    if (is_agents_category(category)) {
                        const auto& agents = subagent_settings_page.rows(settings_panel_scope);
                        row_count = agents.size();
                        set_in_scope = static_cast<int>(std::ranges::count_if(
                            agents, [](const auto& row) { return !row.inherited; }));
                    }
                    std::string effort_summary;
                    if (is_effort_category(category)) {
                        const auto& effort_rows = effort_settings_page.rows(settings_panel_scope);
                        row_count = effort_rows.size();
                        set_in_scope = static_cast<int>(std::ranges::count_if(
                            effort_rows, [](const auto& row) { return !row.inherited; }));
                        if (!effort_rows.empty()) {
                            effort_summary = std::format(
                                " · all providers: {}", effort_rows.front().value);
                        }
                    }
                    std::string summary = std::format(
                        "{} {}", row_count, is_agents_category(category) ? "agents" : "settings");
                    summary += effort_summary;
                    if (set_in_scope > 0) {
                        summary += std::format(" · {} set in this scope", set_in_scope);
                    }
                    if (is_tools_category(category)) {
                        summary = tool_settings_page.overview(settings_panel_scope);
                    }
                    if (settings_categories[category] == kMemorySettingsCategory) {
                        summary = "Shared across projects";
                    }
                    if (settings_categories[category] == kStorageSettingsCategory) {
                        const auto usage = storage_usage_snapshot();
                        summary += usage ? std::format(" · {}{} on disk",
                                                       core::net::format_bytes(usage->total()),
                                                       usage->complete ? "" : " or more")
                                         : std::string(" · measuring disk use…");
                    }
                    category_rows.push_back(SettingsCategoryRow{
                        .name = settings_categories[category],
                        .summary = std::move(summary),
                        .description =
                            settings_category_description(settings_categories[category]),
                    });
                }

                bottom_el = render_settings_categories_panel(
                    settings_scope_label(settings_panel_scope),
                    scope_path,
                    category_rows,
                    settings_panel_selected,
                    settings_panel_status,
                    scrolling_page_rows);
            }
        } else if (question_dialog_active) {
            bottom_el = thread_modals.render_question(session_id);
        } else if (code_block_runner_snapshot.active) {
            bottom_el = render_code_block_runner_panel(code_block_runner_snapshot);
        } else if (rewind_picker_active) {
            bottom_el = render_rewind_picker_panel(
                rewind_picker_options,
                rewind_picker_selected);
        } else if (conversation_search_active) {
            bottom_el = render_conversation_search_panel(
                conversation_search_query,
                conversation_search_hits,
                conversation_search_selected);
        } else if (notes_panel_snapshot.active) {
            bottom_el = render_notes_panel(notes_panel_snapshot);
        } else if (session_picker_active) {
            bottom_el = render_session_picker_panel(
                session_picker_filtered,
                session_picker_selected,
                session_picker_resource,
                session_picker_current_id,
                session_picker_query,
                session_picker_filter_active,
                session_picker_rename_active,
                &session_picker_rename_editor,
                session_picker_status,
                session_picker_running_ids,
                session_picker_bookmarked);
        } else if (bookmarks_panel_snapshot.active) {
            bottom_el = render_bookmarks_panel(bookmarks_panel_snapshot);
        } else if (prompts_picker_snapshot.active) {
            bottom_el = render_prompts_picker(prompts_picker_snapshot);
        } else if (provider_model_picker_active) {
            bottom_el = render_provider_model_picker_panel(
                provider_model_picker_provider,
                provider_model_picker_models,
                provider_model_picker_selected,
                provider_model_picker_keys,
                model_picker_purpose,
                provider_model_picker_catalog_status,
                ui_show_spinner.load(std::memory_order_relaxed),
                animation_tick.load(std::memory_order_relaxed));
        } else if (model_provider_picker_active) {
            constexpr bool kLocalModelAvailable =
#ifdef FILO_ENABLE_LLAMACPP
                true;
#else
                false;
#endif
            bottom_el = render_model_provider_picker_panel(
                model_provider_picker_providers,
                model_provider_picker_selected,
                kLocalModelAvailable && model_picker_purpose.empty(),
                model_provider_picker_previous_model,
                model_picker_purpose);
        } else if (provider_picker_active) {
            bottom_el = render_provider_selection_panel(provider_picker_providers,
                                                        provider_picker_selected);
        } else if (review_picker_active) {
            bottom_el = render_review_picker_panel(
                review_picker_mode,
                review_picker_selected,
                review_picker_input,
                review_picker_base_refs,
                review_picker_base_ref_selected);
        } else if (file_picker_snapshot.active) {
            bottom_el = render_file_system_picker_panel(file_picker_snapshot);
        } else if (local_model_picker_active) {
            bottom_el = render_local_model_picker_panel(
                local_model_picker_dir,
                local_model_picker_entries,
                local_model_picker_selected);
        } else if (command_option_picker_active) {
            bottom_el = render_option_selection_panel(
                command_option_picker_title,
                command_option_picker_options,
                command_option_picker_selected,
                command_option_picker_current,
                command_option_picker_help);
        } else if (model_picker_active) {
            const std::string manual_description = std::format(
                "Use a fixed preset: {} ({})",
                manual_provider_name,
                manual_model_name.empty() ? "<provider default>" : manual_model_name);
            const std::string router_description = router_available
                ? "Policy-driven routing: uses your configured fallback/load-balance rules."
                : "Router unavailable: configure config.router.policies first.";
            const std::string auto_description = router_available
                ? "Intelligent routing: classifies each request and picks the best model tier."
                : "Auto unavailable: requires a configured router with strategy=smart.";
            constexpr bool kLocalModelAvailable =
#ifdef FILO_ENABLE_LLAMACPP
                true;
#else
                false;
#endif
            bottom_el = render_model_selection_panel(
                model_picker_selected,
                manual_description,
                router_description,
                auto_description,
                router_policy_label(),
                router_available,
                kLocalModelAvailable);
        } else if (perm_active) {
            bottom_el = render_permission_prompt_panel(
                perm_tool,
                perm_args,
                perm_diff,
                perm_allow_label,
                perm_selected);
        } else {
            composer_panel_shown = true;
            Element input_el =
                input_component->Render() | color(tui::ColorYellowBright) | xflex
                | reflect(prompt_input_box);

            if (!message_edit && command_snapshot.active.has_value() && !command_snapshot.suggestions.empty() && !command_picker.suppressed) {
                bottom_el = render_command_prompt_panel(
                    command_snapshot.suggestions,
                    command_picker.selected,
                    std::move(input_el),
                    input_text);
            } else if (!message_edit && inline_command_picker_visible(inline_snapshot)) {
                bottom_el = render_inline_command_prompt_panel(
                    inline_snapshot.suggestions,
                    inline_command_picker.selected,
                    inline_command_picker_title(inline_snapshot),
                    std::move(input_el),
                    input_text);
            } else if (mention_snapshot.active.has_value() && !mention_snapshot.suggestions.empty()) {
                bottom_el = render_mention_prompt_panel(
                    mention_snapshot.suggestions,
                    mention_picker.selected,
                    std::move(input_el),
                    input_text);
            } else if (session_reference_picker_visible(reference_snapshot)) {
                bottom_el = render_session_reference_prompt_panel(
                    reference_snapshot.suggestions,
                    session_reference_picker.selected,
                    reference_snapshot.active->query,
                    session_reference_accepts_on_enter(reference_snapshot),
                    std::move(input_el),
                    input_text);
            } else if (note_reference_picker_visible(note_snapshot)) {
                bottom_el = render_note_reference_prompt_panel(
                    note_snapshot.suggestions,
                    note_reference_picker.selected,
                    note_snapshot.active->query,
                    note_reference_accepts_on_enter(note_snapshot),
                    std::move(input_el),
                    input_text);
            } else {
                bottom_el = render_default_prompt_panel(std::move(input_el), input_text);
            }
        }

        // The pending prompt edit names its commit and cancel keys above the
        // composer, so the user knows what Enter now does.
        if (message_edit && composer_panel_shown) {
            bottom_el = vbox({
                hbox({
                    text(" ✎ Editing a sent prompt ") | color(ColorQuestionCyan) | bold,
                    text(" Enter rewinds & resends · Esc cancels ") | color(ColorTextMuted),
                }),
                std::move(bottom_el),
            });
        }

        // ── Status bar ───────────────────────────────────────────────────
        const std::size_t tick = animation_tick.load(std::memory_order_relaxed);
        const bool response_in_progress = current_runtime->turn_active();

        // Format current working directory for display
        auto format_cwd = [&visible_workspace]() -> std::string {
            try {
                auto cwd = visible_workspace.primary();
                const char* home = std::getenv("HOME");
                if (home != nullptr) {
                    std::string cwd_str = cwd.string();
                    std::string home_str(home);
                    if (cwd_str == home_str) {
                        return "~";
                    }
                    if (cwd_str.starts_with(home_str + "/")) {
                        return "~" + cwd_str.substr(home_str.length());
                    }
                }
                return cwd.string();
            } catch (...) {
                return "";
            }
        };

        // A clickable footer element: hovering it shows ▾, an open one ▴.
        const auto footer_hotspot = [&](Box& box, bool open) {
            return tui::StatusHotspot{
                .hitbox = &box,
                .hovered = hovered_status_render == &box,
                .open = open,
            };
        };
        const auto quick_pick_hotspot = [&](Box& box, tui::StatusPopoverKind kind) {
            return footer_hotspot(box, status_quick_pick_render.active
                                           && status_quick_pick_render.kind == kind);
        };

        // Build right side of status bar: current folder + context left.
        // How much of it is spelled out depends on the footer density, which
        // is picked once the width is known (see first_that_fits below).
        workspace_status_box = {0, -1, 0, -1};
        security_status_box = {0, -1, 0, -1};
        Element security_el;
        std::string cwd_str;
        std::string workspace_suffix;
        if (!quit_confirm_active()) {
            const bool policy_active = static_cast<bool>(core::policy::active_policy());
            const bool sandbox_active = core::landrun::LandrunSettings::instance().enabled();
            const auto security_label = format_security_status_label(sandbox_active, policy_active);
            if (!security_label.empty()) {
                const bool open = workspace_panel_snapshot.active
                    && workspace_panel_snapshot.security;
                security_el =
                    render_status_hotspot(security_label,
                                          footer_hotspot(security_status_box, open))
                    | color(open ? Color(ColorYellowBright) : ColorTextSecondary);
            }
            cwd_str = format_cwd();
            const auto workspace_count = workspace_details_workspace_count(
                visible_workspace.snapshot());
            if (workspace_count > 1) {
                workspace_suffix = std::format(" (+{})", workspace_count - 1);
            }
        }
        const auto render_right = [&](const StatusFooterDensity& density) -> Element {
            if (quit_confirm_active()) {
                return text(" Press " + quit_confirm_key + " again to quit ")
                    | color(ColorTextMuted);
            }
            Elements right_items;
            if (security_el) {
                right_items.push_back(security_el);
            }
            if (!cwd_str.empty() && density.show_workspace) {
                const bool open = workspace_panel_snapshot.active
                    && !workspace_panel_snapshot.security;
                right_items.push_back(
                    render_status_hotspot(
                        format_workspace_status_label(
                            elide_workspace_path(cwd_str, density.workspace_kept_components)
                            + workspace_suffix),
                        footer_hotspot(workspace_status_box, open))
                    | color(open ? Color(ColorYellowBright) : ColorTextSecondary));
            }
            // Context left percentage
            if (ui_show_context_usage && ctx_pct >= 0) {
                right_items.push_back(
                    render_status_hotspot(
                        format_context_left_label(ctx_pct, density.context_label),
                        quick_pick_hotspot(context_status_box, tui::StatusPopoverKind::Context))
                    | color(ctx_color));
            }
            if (right_items.empty()) {
                return text("");
            }
            return hbox(std::move(right_items));
        };

        // For subscription users: show token counts but hide the dollar cost
        // (window utilization replaces it in rate_limit_el).
        Element budget_el = text("");
        if (!budget_str.empty()) {
            if (is_subscription) {
                auto total = core::budget::BudgetTracker::get_instance().session_total(
                    visible_session_id);
                const std::string token_usage = format_subscription_token_usage(
                    total,
                    !rate_limit_info.usage_windows.empty(),
                    plan_credits);
                if (!token_usage.empty()) {
                    budget_el = text("  " + token_usage) | color(ColorTextSecondary);
                }
            } else {
                budget_el = text("  " + budget_str) | color(ColorTextSecondary);
            }
        }

        // Build rate limit status element.
        // Subscription users with unified windows: iterate and display each window.
        // OpenAI-style subscription (no unified windows): show token window utilization %.
        // API key users: show raw remaining counts.
        Element rate_limit_el = text("");
        if (!rate_limit_info.usage_windows.empty()) {
            // Each window carries its own severity colour, so a healthy 5h
            // window is not painted with the 7d window's warning.
            rate_limit_el = render_usage_window_status(rate_limit_info);
        } else if (rate_limit_info.requests_limit > 0 || rate_limit_info.tokens_limit > 0
                   || rate_limit_info.requests_remaining > 0 || rate_limit_info.tokens_remaining > 0) {
            if (is_subscription && rate_limit_info.tokens_limit > 0) {
                // Non-Anthropic subscription: show token window utilization %.
                const float token_util = std::clamp(
                    1.0f - static_cast<float>(rate_limit_info.tokens_remaining)
                           / static_cast<float>(rate_limit_info.tokens_limit),
                    0.0f, 1.0f);
                rate_limit_el = text(std::format(" T:{:.0f}%", token_util * 100.0f))
                                | color(quota_utilization_color(token_util));
            } else {
                // API key users: show raw remaining counts.
                Color rate_color = Color::Green;
                if (rate_limit_info.requests_remaining < 10 || rate_limit_info.tokens_remaining < 1000) {
                    rate_color = Color::Red;
                } else if (rate_limit_info.requests_remaining < 25 || rate_limit_info.tokens_remaining < 5000) {
                    rate_color = ColorWarn;
                }
                rate_limit_el = text(std::format(" R:{} T:{}",
                                                 rate_limit_info.requests_remaining,
                                                 rate_limit_info.tokens_remaining))
                                | color(rate_color);
            }
        } else if (rate_limit_info.is_rate_limited
                   || rate_limit_info.unified_status == "rate_limited") {
            // No usage windows or numeric limits are available, but the provider
            // has blocked the request (e.g. a QwenCloud Token Plan 429). Surface
            // the state honestly in red instead of leaving the slot blank.
            std::string label = " Rate limited";
            if (rate_limit_info.retry_after > 0) {
                label += " " + std::to_string(rate_limit_info.retry_after) + "s";
            }
            label += " ";
            rate_limit_el = text(label) | color(Color::Red);
        }

        const auto* active_provider_definition =
            core::llm::find_builtin_provider_definition(active_provider_name);
        const bool has_live_quota = !rate_limit_info.usage_windows.empty()
            || rate_limit_info.requests_limit > 0
            || rate_limit_info.tokens_limit > 0;
        const bool has_usage_dashboard = active_provider_definition != nullptr
            && active_provider_definition->has_usage_dashboard()
            && !has_live_quota;
        Element usage_dashboard_el = text("");

        // Before any quota is known, the slot says whether one is on its way
        // (a spinner while the usage endpoint is read) or could not be read
        // (a red cross; clicking it reads again).
        using QuotaReadState = core::llm::LLMProvider::QuotaReadState;
        const QuotaReadState quota_read_state = rate_limit_info.has_data()
            ? QuotaReadState::Read
            : llm_provider->quota_read_state();

        if (quota_read_state == QuotaReadState::Reading) {
            rate_limit_el = text(" "
                                 + (ui_show_spinner.load(std::memory_order_relaxed)
                                        ? std::string(tool_status_spinner(tick))
                                        : std::string("○"))
                                 + " ")
                | color(ColorTextMuted);
            usage_status_box = {0, -1, 0, -1};
        } else if (quota_read_state == QuotaReadState::Failed) {
            rate_limit_el = text(" ✗ ") | color(ColorToolFail) | reflect(usage_status_box);
        } else if (has_usage_dashboard) {
            // This deliberately appears even before the first response. It
            // gives Token Plan users a persistent, obvious route to their
            // provider-owned balance page when there is no public quota API.
            usage_dashboard_el = text(" ↗ ")
                | color(ColorYellowBright)
                | reflect(usage_status_box);
        } else if (rate_limit_info.has_data()) {
            rate_limit_el = render_status_hotspot(
                std::move(rate_limit_el),
                footer_hotspot(usage_status_box, usage_panel_visible));
        } else {
            usage_status_box = {0, -1, 0, -1};
        }

        Element guardrail_el = text("");
        const bool router_managed_mode =
            model_selection_mode == ModelSelectionMode::Router
            || model_selection_mode == ModelSelectionMode::Auto;
        if (router_managed_mode && router_provider) {
            const std::string guardrail_summary = router_provider->last_guardrail_summary();
            if (!guardrail_summary.empty()) {
                guardrail_el = text(" GR " + compact_single_line(guardrail_summary, 72) + " ")
                               | bgcolor(FillWarn) | color(Color::Black);
            }
        }

        Element review_activity_el = text("");
        if (review_activity_active) {
            // The status-bar review widget is deliberately static. Progress
            // events update its count; activity animation belongs elsewhere.
            review_activity_el = render_status_hotspot(
                "  " + review_status_pill_label(review_view_snapshot) + " ",
                footer_hotspot(review_status_box, review_details_panel_visible))
                | color(review_details_panel_visible
                            ? Color(ColorYellowBright)
                            : Color(ColorTextSecondary));
        } else {
            review_status_box = {0, -1, 0, -1};
        }

        Element queued_turn_el = text("");
        if (queued_turn_count > 0) {
            queued_turn_el =
                text(std::format(" queued:{} ", queued_turn_count))
                | bgcolor(FillWarn)
                | color(Color::Black);
        }
        
        const Element mode_el =
            render_status_hotspot(std::string(" ") + modes[current_mode_idx].first + " ",
                                  quick_pick_hotspot(mode_badge_box, tui::StatusPopoverKind::Mode))
                | ftxui::bold | bgcolor(modes[current_mode_idx].second) | color(Color::White);
        const Element turn_activity_el = render_turn_activity_indicator(
            turn_activity_state(*current_runtime,
                                current_runtime->completion_status()),
            ui_show_spinner.load(std::memory_order_relaxed),
            tick);
        // The inbound MCP server status is a standalone affordance: instead of
        // stacking it after the turn indicators, it gets its own centered slot
        // in the status bar (composed below).
        const RemoteFooterStatus remote_mcp_status = opts.remote_mcp_server_enabled
            ? format_remote_footer_status(remote_activity_snapshot)
            : RemoteFooterStatus{};
        const bool show_status_footer =
            ui_show_footer
            || usage_panel_visible
            || status_quick_pick_render.active
            || workspace_panel_snapshot.active
            || response_in_progress
            || review_activity_active
            || opts.remote_mcp_server_enabled
            || queued_turn_count > 0;

        // One complete status bar per density, richest first; first_that_fits
        // draws the first one the terminal is wide enough for. Elements that
        // never change with the density are shared between the candidates.
        const auto render_status = [&](const StatusFooterDensity& density) -> Element {
            Element left_el = text("");
            if (show_status_footer) {
                Elements left_items;
                left_items.push_back(mode_el);
                if (ui_show_model_info) {
                    using tui::StatusPopoverKind;
                    left_items.push_back(render_model_status_badge(
                        density.show_provider
                            ? core::llm::provider_display_name(active_provider_name)
                            : std::string_view{},
                        active_model_name,
                        density.show_effort ? std::string_view(effort_badge())
                                            : std::string_view{},
                        density.show_provider,
                        density.show_effort,
                        quick_pick_hotspot(provider_badge_box, StatusPopoverKind::Provider),
                        quick_pick_hotspot(model_badge_box, StatusPopoverKind::Model),
                        quick_pick_hotspot(effort_badge_box, StatusPopoverKind::Effort)));
                    if (const auto fast = fast_badge(); fast != FastModeBadge::Hidden) {
                        left_items.push_back(render_fast_mode_badge(fast));
                    }
                }
                left_items.push_back(usage_dashboard_el);
                left_items.push_back(density.show_usage_totals ? budget_el : text(""));
                // Below the most compact density nothing is left to give up,
                // so the model and the rate windows (xflex_shrink) are cut
                // before the mode, the activity glyph and the warnings.
                left_items.push_back(rate_limit_el | xflex_shrink);
                left_items.push_back(turn_activity_el);
                left_items.push_back(guardrail_el);
                left_items.push_back(queued_turn_el);
                left_items.push_back(review_activity_el);
                left_el = hbox(std::move(left_items));
            }
            if (!remote_mcp_status.label.empty()) {
                return render_centered_footer(
                    std::move(left_el),
                    render_status_hotspot(
                        render_remote_footer_status(remote_mcp_status, density.remote_detail),
                        footer_hotspot(remote_activity_pill_box, remote_activity_panel_active)),
                    render_right(density));
            }
            return hbox({
                std::move(left_el) | xflex,
                render_right(density),
            });
        };

        auto status_el = text("");
        if (show_status_footer || quit_confirm_active()) {
            Elements candidates;
            for (const auto& density :
                 status_footer_densities(workspace_path_components(cwd_str))) {
                candidates.push_back(render_status(density));
            }
            status_el = first_that_fits(std::move(candidates)) | xflex;
        }

        Elements window_rows;
        window_rows.reserve(5);
        if (ui_show_banner) {
            window_rows.push_back(std::move(banner_el));
        }
        window_rows.push_back(std::move(history_el));
        if (stderr_panel_active) {
            window_rows.push_back(render_stderr_panel(stderr_panel_lines));
        }
        window_rows.push_back(std::move(bottom_el));
        window_rows.push_back(std::move(status_el));

        // The frame takes the graphic value; content that sets no colour of
        // its own keeps the text-strength one (identical on a dark theme).
        auto app_window = UiWindow(
            text(std::format(" {} ", kAppVersion)) | color(ColorYellowBright) | ftxui::bold,
            vbox(std::move(window_rows)) | color(ColorYellowBright)
        ) | color(graphic(ColorYellowBright));
        // Banner popovers drop down and status popovers rise above the
        // footer. Only the open popover should intercept transcript clicks.
        mcp_servers_popover_box = kEmptyBox;
        agents_visualizer_popover_box = kEmptyBox;
        status_quick_pick_box = kEmptyBox;
        // Only the density that fits lays its badge out (FirstThatFits), so
        // the segments start empty each frame and hidden ones claim no clicks.
        mode_badge_box = kEmptyBox;
        context_status_box = kEmptyBox;
        provider_badge_box = kEmptyBox;
        model_badge_box = kEmptyBox;
        effort_badge_box = kEmptyBox;
        const auto rows_below = [&](const Box& anchor) {
            return Terminal::Size().dimy - std::max(0, anchor.y_max) - 2;
        };
        thread_tab_menu_box = kEmptyBox;
        if (thread_tab_menu.active) {
            if (const Box* tab = thread_tab_hitbox(thread_tab_menu.session_id)) {
                // Tabs sit at the right of the banner: the menu grows left.
                app_window = overlay_popover_below(
                    std::move(app_window),
                    render_thread_tab_menu(thread_tab_menu, &thread_tab_menu_row_boxes),
                    tab,
                    PopoverPlacement{.preferred_width = 26, .min_width = 24,
                                     .align = PopoverAlign::end},
                    &thread_tab_menu_box);
            }
        }
        if (mcp_servers_panel_snapshot.active) {
            // ~6 rows go to the popover's frame, hint and the bottom margin.
            const int popover_body_lines =
                std::clamp(rows_below(mcp_servers_status_box) - 6, 3, 22);
            return overlay_popover_below(
                std::move(app_window),
                render_mcp_servers_panel(
                    core::mcp::McpConnectionManager::get_instance().server_statuses(),
                    mcp_servers_panel_snapshot.selected,
                    std::chrono::system_clock::now(),
                    popover_body_lines),
                &mcp_servers_status_box,
                PopoverPlacement{},
                &mcp_servers_popover_box);
        }
        if (agents_visualizer_snapshot.active) {
            // A document reader: it takes the height under the label, and its
            // right edge follows the label at the right of the banner.
            agents_visualizer_page = agents_visualizer_page_lines(
                steering_context.files.size(), rows_below(agents_status_box));
            return overlay_popover_below(
                std::move(app_window),
                render_agents_visualizer_panel(
                    steering_context.files,
                    agents_visualizer_snapshot.selected_file,
                    agents_visualizer_snapshot.scroll_offset,
                    &agents_tab_hitboxes,
                    agents_visualizer_page,
                    &agents_visualizer_panel_state.metrics),
                &agents_status_box,
                PopoverPlacement{.preferred_width = 110,
                                 .min_width = 72,
                                 .align = PopoverAlign::end},
                &agents_visualizer_popover_box);
        }
        if (status_quick_pick_render.active) {
            // The status bar has no room below: the quick-pick rises from its
            // segment, over the transcript. Chrome takes 6 rows and the two
            // overflow notes up to 2 more; the rest goes to the rows.
            const Box* anchor = &model_badge_box;
            if (status_quick_pick_render.kind == tui::StatusPopoverKind::Mode) {
                anchor = &mode_badge_box;
            } else if (status_quick_pick_render.kind == tui::StatusPopoverKind::Context) {
                anchor = &context_status_box;
            } else if (status_quick_pick_render.kind == tui::StatusPopoverKind::Provider) {
                anchor = &provider_badge_box;
            } else if (status_quick_pick_render.kind == tui::StatusPopoverKind::Effort) {
                anchor = &effort_badge_box;
            }
            const bool context_report =
                status_quick_pick_render.kind == tui::StatusPopoverKind::Context;
            const int body_rows = std::clamp(Terminal::Size().dimy - 11, 1, 10);
            app_window = overlay_popover_above(
                std::move(app_window),
                render_status_quick_pick(status_quick_pick_render, body_rows,
                                         &status_quick_pick_row_boxes,
                                         ui_show_spinner.load(std::memory_order_relaxed), tick,
                                         context_report
                                             // The breakdown's 7 rows need a tall
                                             // terminal; the rest fits a short one.
                                             ? render_context_window_summary(
                                                   context_window, Terminal::Size().dimy >= 27)
                                             : nullptr),
                anchor,
                // The context label sits at the right end of the bar.
                PopoverPlacement{.preferred_width = 76, .min_width = 56,
                                 .align = context_report ? PopoverAlign::end
                                                         : PopoverAlign::start},
                &status_quick_pick_box);
        }
        return with_terminal_images(std::move(app_window));
    }));

    // The opening provider's quota, before the first prompt.
    read_quota_once(llm_provider);

    std::jthread animation_thread([&](std::stop_token stop_token) {
        while (!stop_token.stop_requested()) {
            std::unique_lock lock(animation_mutex);
            animation_cv.wait(lock, [&]() {
                return stop_token.stop_requested()
                    || animation_cadence().has_value();
            });
            if (stop_token.stop_requested()) {
                break;
            }

            const auto cadence = animation_cadence();
            if (!cadence.has_value()) {
                continue;
            }
            const bool state_changed = animation_cv.wait_for(
                lock,
                cadence->period,
                [&]() {
                    return stop_token.stop_requested()
                        || animation_cadence() != cadence;
                });
            if (state_changed) {
                continue;
            }
            lock.unlock();

            if (cadence->advance_frame) {
                animation_tick.fetch_add(1, std::memory_order_relaxed);
            }
            // No application event changed; request a render frame directly.
            // This avoids routing animation-only wakes through the event queue.
            screen.RequestAnimationFrame();
        }
    });

    screen.Loop(fault_barrier.guard_events(renderer));
    if (const auto release = release_terminal_images(); !release.empty()) {
        std::cout << release << std::flush;
    }

    // Force-dismiss any interactive blockers before the idle barriers, or a
    // waiting worker would block shutdown forever (permission slot queue,
    // unanswered question dialog, queued steering turns).
    thread_modals.request_shutdown();
    // After the modal host released its waiters: a cache notice waiting on
    // an answer has its answer now, and no new one can be posted.
    prompt_cache_watch.shutdown();

    // Detached turn launchers only retain runtime-owned state, but their TUI
    // callbacks still reference this composition root. Stop and join logically
    // (via the runtime idle barrier) before any captured service is destroyed.
    thread_runtimes.request_stop_all();
    core::config::ConfigManager::get_instance().cancel_remote_refresh();
    // A background memory check reports into this composition root; it is
    // cancelled and waited for before anything it reaches is destroyed.
    if (!core::agent::stop_memory_maintenance(std::chrono::seconds(10))) {
        core::logging::warn("A background memory check did not stop within 10 seconds");
    }
    {
        std::lock_guard lock(maintenance_reports->mutex);
        maintenance_reports->open = false;
    }
    direct_shell_state->interrupt_active();
    thread_runtimes.wait_until_all_idle();
    direct_shell_state->wait_until_idle();
    thread_runtimes.wait_until_all_saved();

    // Commands run off the UI thread (/review, /goal, /retry) capture this
    // frame by reference, and other detached work uses the process's
    // singletons. None of it may outlive what it uses. Those commands watch
    // the session agent's stop flag, which only a running turn would have
    // raised above and which each new agent turn clears, so it is raised
    // again until the work is gone. Work still running at the limit ends
    // the process here, before anything it uses is destroyed.
    {
        auto& detached = core::utils::DetachedWorkTracker::instance();
        const auto give_up_at = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        for (;;) {
            for (const auto& runtime : thread_runtimes.snapshot()) {
                if (const auto agent = runtime->agent()) agent->request_stop();
            }
            if (detached.wait_for_idle(std::chrono::milliseconds(250))
                || std::chrono::steady_clock::now() >= give_up_at) {
                break;
            }
        }
        core::utils::DetachedWorkTracker::settle_or_exit_now(std::chrono::milliseconds(0), 0);
    }

    if (opts.remote_mcp_server_enabled) {
        // Barrier: blocks until no daemon thread is inside the callback, so the
        // captured locals below can be destroyed safely as run() unwinds.
        remote_activity_hub.set_notify_callback({});
    }
    animation_thread.request_stop();
    animation_cv.notify_one();
    animation_thread.join();
    // The work-mode worker captures locals declared after it: join it here,
    // before they are destroyed.
    if (const auto session = current_work()) session->stop();
    work_rows_thread.request_stop();
    work_rows_thread = {};

    ui_accepting_events.store(false, std::memory_order_release);
    redraw_throttle.stop();
    {
        std::lock_guard lock(ui_event_post_mutex);
    }
    mention_index_thread.request_stop();

    core::logging::Logger::get_instance().clear_callback_sink();
    core::agent::PermissionGate::get_instance().set_notify_fn({});
    ask_user_tool->setQuestionCallback({});
    open_document_tool->set_opener({});
    fork_tool->set_host({});
    thread_forker->close();
    for (const auto& runtime : thread_runtimes.snapshot()) {
        runtime->agent()->set_permission_fn({});
        runtime->agent()->set_loop_break_fn({});
        runtime->agent()->set_efficiency_decision_fn({});
    }

    if (mention_index_thread.joinable()) {
        mention_index_thread.join();
    }

    // Shut down MCP connections gracefully.
    core::mcp::McpConnectionManager::get_instance().shutdown_all();

    return RunResult{
        .session_id        = session_id,
        .session_file_path = session_file_path,
    };
}

} // namespace tui
