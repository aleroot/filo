#pragma once

#include "DiffPreview.hpp"
#include "core/changes/FileChange.hpp"
#include "core/changes/TurnRevert.hpp"
#include "core/llm/DisplaySection.hpp"
#include "Constants.hpp"
#include "ReviewCard.hpp"
#include <ftxui/dom/elements.hpp>
#include <ftxui/screen/box.hpp>
#include <atomic>
#include <chrono>
#include <expected>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tui {

// ============================================================================
// Tool Activity (Individual Tool Call)
// ============================================================================

struct ToolActivity {
    enum class Status { 
        Pending,      // Waiting to execute
        Executing,    // Currently running
        Succeeded,    // Completed successfully
        Failed,       // Error occurred
        Denied,       // User denied permission
        Cancelled,    // Cancelled by user/system
        Partial       // Stopped with a resumable handoff
    };

    struct Result {
        std::string summary;                // Tool output/result
        std::string raw_payload;
        std::optional<int> exit_code;       // Terminal command exit status (when available)
        bool truncated = false;             // True when output was truncated upstream
        std::size_t omitted_chars = 0;      // Bytes history dropped from an oversized result

        [[nodiscard]] bool empty() const noexcept {
            return summary.empty();
        }

        void clear() {
            summary.clear();
            raw_payload.clear();
            exit_code.reset();
            truncated = false;
            omitted_chars = 0;
        }
    };

    struct ChildToolActivity {
        std::string id;
        std::string name;
        std::string args;
        std::string description;
        Status status = Status::Pending;
    };

    struct SubagentActivity {
        std::string id;
        std::string worker_name;
        std::string description;
        std::string provider;
        std::string model;
        std::string latest_text;
        std::string summary;
        std::vector<ChildToolActivity> recent_tools;
        int steps = 0;
        int tool_calls = 0;
        int failed_tool_calls = 0;
        Status status = Status::Executing;
    };

    std::string id;                      // Unique tool call ID
    std::string name;                    // Tool name (e.g., "read")
    std::string args;                    // JSON arguments
    std::string description;             // Human-readable summary
    Result result;                       // Structured tool output metadata
    ToolDiffPreview diff_preview;        // Diff preview for file operations
    bool auto_approved = false;          // True when bypassed via YOLO/allow-list
    Status status = Status::Pending;
    
    // Progress tracking for long-running tools
    std::optional<int> progress;
    std::optional<int> progress_total;
    std::string progress_message;

    // Nested subagent activity for task/delegation tools.
    std::vector<SubagentActivity> subagents;
};

// ============================================================================
// Message Types (Gemini CLI Parity)
// ============================================================================

enum class MessageType {
    User,           // User message (prompt)
    Assistant,      // Assistant text response
    Info,           // ℹ Informational status message
    Warning,        // ⚠ Warning message
    Error,          // ✗ Error message
    ToolGroup,      // Group of tool calls (bordered container)
    ShellCommand,   // User-submitted ! command and local output
    System,         // Generic system message
    Review,         // Live /review progress card
};

// ============================================================================
// Unified Message Structure
// ============================================================================

struct UiMessage {
    // Core identity
    MessageType type = MessageType::System;
    std::string id = {};                      // Unique identifier
    bool prompt_not_sent = false;             // Visible bubble absent from agent history.
    
    // Content (varies by type)
    std::string text;                    // Primary text content
    std::string secondary_text = {};          // Secondary/subtitle text
    std::string disclosure_text = {};         // Optional expandable details (collapsed by default)
    // Assistant messages laid out in parts (a review: one per comment, each
    // with collapsed reasons). Replaces `text` in the transcript when set;
    // `text` stays the complete plain form for search and copy.
    std::vector<core::llm::DisplaySection> sections = {};
    std::string icon = {};                    // Custom icon override
    std::size_t repeat_count = 1;        // Number of collapsed consecutive duplicates
    
    // Visual styling
    std::optional<ftxui::Color> custom_color = {};
    int margin_top = 0;
    int margin_bottom = 0;
    
    // Assistant-specific fields
    std::vector<ToolActivity> tools = {};     // Tool calls in this turn
    std::string assistant_source_text = {};   // Exact provider text; excludes presentation markers
    bool pending = false;                // Still streaming/receiving
    bool finalized = false;              // Turn completed; must not revert to pending
    bool thinking = false;               // Show thinking indicator
    bool show_activity_status = false;   // Show a neutral working-status prefix
    bool stopped = false;                // Generation was stopped by user
    std::string activity_elapsed = {};        // Live thinking timer, or completed turn duration

    // Activity disclosure (display-only; never part of the visible answer body).
    //
    // A disclosure exists only when the provider streamed separate reasoning
    // text. Generic model/tool activity uses the neutral working-status UI;
    // it must never masquerade as reasoning or borrow the lightbulb icon.
    // Reasoning text is never replayed as answer content; the wire-level replay
    // is governed separately by the serializer.
    enum class ActivityKind { Thinking, Analyzing };
    ActivityKind reasoning_kind = ActivityKind::Thinking;  // Semantic label of the phase
    std::string reasoning_text = {};          // Accumulated reasoning (may stream in; may be empty)
    bool reasoning_active = false;       // Currently in the live activity phase
    std::string reasoning_elapsed = {};       // e.g. "7s" — phase duration once finished
    bool activity_recorded = false;      // A reasoning disclosure exists for this turn
    
    // Net file changes of the user turn this message ends, with the fidelity
    // flags that say what the summary could not establish (see
    // core::changes::TurnChangeTracker). Empty on every other message.
    core::changes::TurnChanges turn_changes;

    // ToolGroup-specific
    bool tool_group_border_top = true;
    bool tool_group_border_bottom = true;

    // Review-specific: per-file progress of a running or finished /review.
    ReviewProgressView review = {};
    
    // Metadata
    std::string timestamp = {};
    
    // Helper methods
    bool is_system_feedback() const {
        return type == MessageType::Info || 
               type == MessageType::Warning || 
               type == MessageType::Error;
    }
    
    bool has_tools() const {
        return !tools.empty();
    }
};

bool remove_latest_ui_turn(std::vector<UiMessage>& messages);

[[nodiscard]] std::string latest_completed_assistant_source(
    const std::vector<UiMessage>& messages);

/// Removes the selected user turn and every visible message after it.
/// Returns false when the requested user ordinal is not present.
bool truncate_ui_before_user_turn(
    std::vector<UiMessage>& messages,
    std::size_t user_ordinal);

// ============================================================================
// Conversation State (History Separation - Gemini CLI Style)
// ============================================================================

struct ConversationState {
    // Completed conversation history (immutable past)
    std::vector<UiMessage> history;
    
    // Current turn (being built up)
    std::vector<UiMessage> pending;
    
    // Helper to get all messages for rendering
    std::vector<UiMessage> all_messages() const {
        std::vector<UiMessage> result;
        result.reserve(history.size() + pending.size());
        result.insert(result.end(), history.begin(), history.end());
        result.insert(result.end(), pending.begin(), pending.end());
        return result;
    }
    
    // Commit pending items to history (called when turn completes)
    void commit_pending() {
        history.insert(history.end(), pending.begin(), pending.end());
        pending.clear();
    }
    
    // Clear all messages
    void clear() {
        history.clear();
        pending.clear();
    }
    
    // Check if there's an active assistant turn
    bool has_active_turn() const {
        for (const auto& msg : pending) {
            if (msg.type == MessageType::Assistant && msg.pending) {
                return true;
            }
        }
        return false;
    }
};

// ============================================================================
// Live Assistant Step Timeline
// ============================================================================

/// Owns the UI-message boundary between model steps inside one user turn.
///
/// Agent tool loops may issue several provider requests before the user turn is
/// complete. Persistence stores each provider response as a distinct assistant
/// message; the live transcript must do the same or all tool calls and all text
/// collapse into one card and can no longer be rendered chronologically.
///
/// The caller is responsible for synchronization. MainApp accesses an instance
/// only while holding its UI mutex.
class LiveAssistantTimeline {
public:
    explicit LiveAssistantTimeline(std::string initial_message_id)
        : current_message_id_(std::move(initial_message_id)) {}

    [[nodiscard]] const std::string& current_message_id() const noexcept {
        return current_message_id_;
    }

    [[nodiscard]] bool step_started() const noexcept {
        return step_started_;
    }

    /// Starts a provider step. The first call reuses the pending placeholder;
    /// later calls finalize the previous step and append a new pending message.
    /// Returns nullptr when the turn was already finished or its message was
    /// removed (for example by /clear while cancellation was winding down).
    UiMessage* begin_step(std::vector<UiMessage>& messages,
                          std::string previous_reasoning_elapsed = {});

    /// Returns the currently active assistant step, or nullptr after finish or
    /// when the transcript no longer contains it.
    UiMessage* current(std::vector<UiMessage>& messages);

    /// Finalizes the last provider step and closes the timeline.
    void finish(std::vector<UiMessage>& messages,
                std::string reasoning_elapsed,
                bool stopped);

private:
    static void finalize_step(UiMessage& message,
                              std::string reasoning_elapsed,
                              bool stopped);

    std::string current_message_id_;
    bool step_started_ = false;
};

// ============================================================================
// Render Options
// ============================================================================

// The history component owns this state and the scroll decorator updates it
// with FTXUI's real, post-markdown layout height. Keeping the held focus line
// in this coordinate space prevents streamed content below the viewport from
// moving what the user is reading.
/// Where the next frame that shows a card has to put it on the screen.
struct ConversationCardPlacement {
    /// The view waits while no card has this id (its transcript is not shown
    /// yet).
    std::string message_id;
    /// The card's row to draw at the top of the screen, negative when the card
    /// starts below it.
    int top_row = 0;
    /// Set when a disclosure of the card opens: the view then scrolls on, as
    /// far as its header allows, to show the rows that opened under it.
    struct Opening {
        int header_row = 0;
        int closed_height = 0;  // of the whole card, before it opened
    };
    std::optional<Opening> opening = {};
};

struct ConversationScrollAnchor {
    int content_height = 1;
    int focus_y = 1;
    bool follow_bottom = true;
    // Cleared once the card is in its place.
    std::optional<ConversationCardPlacement> placement = {};
    // Follow the bottom again if the next frame reaches it.
    bool follow_if_at_bottom = false;
};

struct ConversationRenderOptions {
    bool        show_timestamps = true;
    bool        show_spinner = true;
    bool        expand_system_details = false;
    bool        expand_tool_results = false;
    // Reasoning disclosure. When false, chain-of-thought is never rendered.
    // When true, it stays collapsed until the user expands it.
    bool        show_reasoning = true;
    // Draws the per-file affordance that opens one change in an external
    // comparer. Off when the configured comparer is the transcript itself,
    // because then the row already does everything the affordance would.
    bool        show_diff_comparer_affordance = false;
    // Draws the per-file affordance that shows the file as it is now in the
    // document pane. Off where no pane exists.
    bool        show_document_affordance = false;
    std::unordered_map<std::string, bool>* system_disclosure_expanded = nullptr;
    std::unordered_map<std::string, ftxui::Box>* system_disclosure_hitboxes = nullptr;
    // The user prompt being edited in the composer, if any: its bubble is
    // marked so the user sees which message Enter will rewind and resend.
    std::string editing_user_message_id;
    std::size_t tool_result_preview_max_lines = kToolResultPreviewMaxLines;
    // Diff lines drawn in an expanded tool card (0 = every line the model kept).
    // Collapsed cards draw no diff at all, so this is purely a ceiling on how
    // tall one deliberately opened card may become.
    std::size_t tool_diff_expanded_max_lines = kToolDiffExpandedMaxLines;
    // Max reasoning lines shown while streaming (0 = unlimited). The collapsed
    // finished box always shows the full text on expand.
    std::size_t reasoning_stream_preview_max_lines = kReasoningStreamPreviewMaxLines;
    float       scroll_pos = 1.0f;  // 0.0 = top, 1.0 = bottom
    std::shared_ptr<ConversationScrollAnchor> scroll_anchor = nullptr;

    // Optional live render state. HistoryComponent supplies these so animated
    // glyphs and elapsed labels can update inside an otherwise immutable,
    // cached transcript tree. Direct render callers may omit them and retain
    // the snapshot values passed to render_history_content().
    const std::atomic<std::size_t>* animation_tick = nullptr;
    std::function<std::string(std::string_view)> activity_elapsed = {};
    // True while the shown turn only waits for work it handed off: its
    // running tool cards then show kDelegatedWaitGlyph instead of spinning.
    std::function<bool()> waiting_on_delegates = {};
};

// ============================================================================
// Factory Functions
// ============================================================================

// User message
UiMessage make_user_message(std::string text, std::string timestamp = {});

/// Records the completed-turn duration on the user question identified by
/// `message_id`, so the yellow prompt bubble can pair start time with elapsed.
void stamp_user_turn_elapsed(std::vector<UiMessage>& messages,
                             std::string_view message_id,
                             std::string elapsed);

/// Disclosure key of the details under section @p index of an assistant
/// message laid out in sections (a review comment's "Why this was flagged").
[[nodiscard]] std::string assistant_section_key(std::string_view message_id,
                                                std::size_t index);

/// Disclosure key of one file in a turn's file-change box.
[[nodiscard]] std::string turn_file_change_key(std::string_view message_id,
                                               std::string_view path);

/// Disclosure key of what a turn changed outside the project it ran in. The
/// box lists the project's own files and keeps these in one closed group
/// box of its own.
[[nodiscard]] std::string turn_file_change_group_key(std::string_view message_id);

/// A turn's changes split the way the change box draws them: the files of
/// the project it ran in, and everything else. The pointers refer to the
/// changes they were split from, so the groups must not outlive them.
///
/// The tracker reports a path beneath the project relative to it, and every
/// other path — another loaded project, or none at all — in full, so a rooted
/// path is the one that does not belong to the project the box lists.
struct TurnChangeGroups {
    std::vector<const core::changes::FileChange*> project;
    std::vector<const core::changes::FileChange*> outside;
};

/// Split a turn's changes by the project they belong to. One rule, shared by
/// the box that draws them and the height it is measured at, so what the box
/// lists and what it groups cannot disagree.
[[nodiscard]] TurnChangeGroups group_turn_changes_by_project(
    const core::changes::TurnChanges& changes);

/// What a file row's affordance does.
enum class FileChangeAction {
    compare,  ///< Open the change in the configured external comparer.
    view,     ///< Show the file as it is now in the document pane.
};

/// Key of an affordance that acts on one file of a turn's file-change box.
/// It is distinct from the disclosure key because a single row carries both:
/// clicking the row expands it, clicking an affordance acts elsewhere.
[[nodiscard]] std::string turn_file_change_open_key(
    std::string_view message_id,
    std::string_view path,
    FileChangeAction action = FileChangeAction::compare);

/// True for a key `turn_file_change_open_key` produced.
[[nodiscard]] bool is_turn_file_change_open_key(std::string_view key);

/// Hitbox key of a user prompt's bubble. The transcript reflects one per user
/// message so a double-click (or an Option-click) can ask to edit it.
[[nodiscard]] std::string user_message_hitbox_key(std::string_view message_id);
/// True for a key `user_message_hitbox_key` produced.
[[nodiscard]] bool is_user_message_key(std::string_view key);
/// The UiMessage id a user-bubble key carries; empty when it is not one.
[[nodiscard]] std::string_view user_message_id_from_key(std::string_view key);

/// The turn, file and action an affordance key names.
struct TurnFileChangeRef {
    std::string message_id;
    std::string path;
    FileChangeAction action = FileChangeAction::compare;
};

/// Splits an affordance key back into what it names; nullopt for any other key.
[[nodiscard]] std::optional<TurnFileChangeRef> parse_turn_file_change_open_key(
    std::string_view key);

/// The most recent turn that changed files, and where it sits.
struct TurnWithChanges {
    /// Borrows the searched messages; nullptr when no turn changed files.
    const UiMessage* message = nullptr;
    /// Position of `message` in the searched messages.
    std::size_t index = 0;
    /// A user turn started after it, so it is not the latest turn: a reviewer
    /// has to be told, or they would read old changes as the latest ones.
    bool superseded = false;
};

[[nodiscard]] TurnWithChanges latest_turn_with_changes(const std::vector<UiMessage>& messages);
// The result borrows the messages, so a temporary would leave it dangling.
TurnWithChanges latest_turn_with_changes(const std::vector<UiMessage>&& messages) = delete;

/// Changes shaped for a comparer — one turn's, or the whole conversation's: the
/// patch to hand to an external application, the disclosures that show the
/// same changes inline, and what the patch cannot contain.
struct TurnComparison {
    /// Git-shaped unified diff; never empty.
    std::string patch;
    /// Disclosure key of every file the patch describes.
    std::vector<std::string> disclosure_keys;
    /// Changed files the patch leaves out because they carry no diff.
    std::size_t undiffed = 0;
    /// Gaps the turn itself declared, worded as the change box words them.
    std::vector<std::string> caveats;
    /// Nets every turn of the conversation rather than showing one.
    bool whole_conversation = false;
    /// The turn the comparison belongs to: the one it shows, or the latest
    /// when it nets the conversation. A reply for a turn that is gone is stale.
    std::string turn_id = {};
    /// The turn's review comments on the files in this comparison. Empty for
    /// the whole conversation: comments made there have no turn to keep them.
    std::vector<core::review::Annotation> annotations = {};
};

/// One sentence naming what `comparison` leaves out, or empty when it is the
/// whole turn. An external comparer shows only the patch, so this is the only
/// place the reviewer learns the patch is not everything.
[[nodiscard]] std::string comparison_omissions(const TurnComparison& comparison);

/// Everything `message` can send to a comparer, or nullopt when its turn has no
/// change an external comparer could show.
[[nodiscard]] std::optional<TurnComparison> turn_comparison(const UiMessage& message);

/// Only the named file of that turn, or nullopt when it carries no diff.
[[nodiscard]] std::optional<TurnComparison> turn_comparison(
    const UiMessage& message,
    std::string_view path);

/// The turns a conversation comparison nets, copied out of the transcript so
/// the comparison can be built without holding it.
struct ConversationTurns {
    /// Every turn that changed files and was not reverted, oldest first.
    std::vector<core::changes::TurnChanges> turns;
    /// Disclosure key of every file those turns show a diff for.
    std::vector<std::string> disclosure_keys;
    /// Position of the earliest of them in the searched messages.
    std::optional<std::size_t> first_index;
};

[[nodiscard]] ConversationTurns conversation_turns(const std::vector<UiMessage>& messages);

/// Everything the conversation changed, one net diff per file from its state
/// before the first turn touched it to its state in `workspace_root` now (see
/// core::changes::conversation_changes). The error says why there is nothing
/// to open.
[[nodiscard]] std::expected<TurnComparison, std::string> conversation_comparison(
    const ConversationTurns& source,
    const std::filesystem::path& workspace_root);

/// One transcript line for a revert: what went back, or what stopped it. The
/// mark that says whether it worked belongs to the command, not to this
/// sentence.
[[nodiscard]] std::string describe_revert(const core::changes::RevertResult& result);

/// What a revert inherits from the summary it was built from: a turn that could
/// not list every file it touched cannot put every file back, and saying so is
/// the only thing standing between the reader and a false sense of a clean
/// slate. Empty for a summary that was complete.
[[nodiscard]] std::string revert_omissions(const core::changes::TurnChanges& changes);

/// Rows a file-change box draws before it counts instead of listing. The
/// model keeps every file; only the box is bounded.
inline constexpr std::size_t kMaxRenderedFileChanges = 25;

// Direct shell command submitted with !cmd
UiMessage make_shell_command_message(std::string command,
                                     std::string timestamp = {},
                                     bool pending = true);

// Assistant message
UiMessage make_assistant_message(std::string text = {}, 
                                  std::string timestamp = {},
                                  bool pending = false);

// Status messages (Gemini CLI style)
UiMessage make_info_message(std::string text, 
                            std::optional<std::string> secondary_text = std::nullopt);
UiMessage make_warning_message(std::string text);
UiMessage make_error_message(std::string text);

// Tool group message
UiMessage make_tool_group_message(std::vector<ToolActivity> tools,
                                   bool border_top = true,
                                   bool border_bottom = true);

// Review progress card
UiMessage make_review_message(ReviewProgressView review);

// System message
UiMessage make_system_message(std::string text);
UiMessage make_system_disclosure_message(std::string summary,
                                         std::string details);
void append_ui_message(std::vector<UiMessage>& messages, UiMessage message);

// Tool activity factory
ToolActivity make_tool_activity(std::string id,
                                 std::string name,
                                 std::string args,
                                 std::string description = {},
                                 bool build_diff_preview = true);

// ============================================================================
// Tool Disclosure
// ============================================================================
//
// The transcript renderer and the mouse handler must agree on whether a tool's
// body is expanded. Both derive it from these pure functions rather than the
// renderer publishing state, so rendering stays free of side effects and safe
// to cache.

/// True when a tool has anything to show below its header.
[[nodiscard]] bool tool_has_disclosure_body(const ToolActivity& tool);

/// Whether a tool's body starts expanded, absent an explicit user toggle.
/// Outcomes that need attention (failures, diffs, live subagents) open by
/// default; routine successes stay collapsed.
[[nodiscard]] bool tool_disclosure_defaults_expanded(const ToolActivity& tool);

/// Stable key identifying a tool's disclosure toggle. `index_in_message`
/// disambiguates repeated calls that share a name and description but carry no
/// id, which would otherwise collide within a single tool group.
[[nodiscard]] std::string tool_disclosure_key(const ToolActivity& tool,
                                              std::size_t index_in_message);

/// Stable key for the nested raw-result disclosure inside a tool card.
/// Machine-oriented JSON stays independently collapsible even when the outer
/// card opens automatically to show a short diff.
[[nodiscard]] std::string tool_raw_result_disclosure_key(
    const ToolActivity& tool,
    std::size_t index_in_message);

// ============================================================================
// Utility Functions
// ============================================================================

auto local_time_str(std::chrono::system_clock::time_point time) -> std::string;
auto current_time_str() -> std::string;

std::string summarize_tool_arguments(std::string_view tool_name, std::string_view tool_args);
std::string format_tool_description(std::string_view tool_name, std::string_view tool_args);
/// The files a patch touches, deduplicated in patch order: "a.cpp, b.hpp +2 more",
/// or "patch" when it names none. The `*** Begin Patch` envelope line is never a target.
std::string patch_targets_summary(std::string_view patch);
void apply_tool_result(ToolActivity& tool, std::string_view result_payload);

// Tool result summary (for backward compat in tests)
struct ToolResultSummary {
    enum class State { Succeeded, Failed, Denied };
    State state = State::Succeeded;
    std::string preview;
};

ToolResultSummary summarize_tool_result(std::string_view result);

// Tool status helpers
ftxui::Color tool_status_color(ToolActivity::Status status);
std::string_view tool_status_icon(ToolActivity::Status status);
std::string_view tool_status_label(ToolActivity::Status status);
std::string_view tool_status_spinner(std::size_t tick);
/// Still glyph of a running turn, and of its running tool calls, while all it
/// does is wait for work it handed off (forks, a subagent). It never spins:
/// the work happens elsewhere, where the spinner is.
inline constexpr std::string_view kDelegatedWaitGlyph = "◌";
/// The running signal shared by the tool cards, the footer and the thread
/// tabs: kDelegatedWaitGlyph while the turn only waits on delegated work,
/// otherwise the spinner frame, or the static executing glyph when animation
/// is off, so every live activity in the UI looks and moves the same.
std::string_view running_signal_glyph(bool delegated, bool animate, std::size_t tick);

// Allow-list helpers
std::string make_allow_key(std::string_view tool_name, std::string_view tool_args);
std::string make_allow_label(std::string_view tool_name, std::string_view tool_args);

// Tool lookup
ToolActivity* find_tool_activity(UiMessage& message, std::string_view tool_id);
const ToolActivity* find_tool_activity(const UiMessage& message, std::string_view tool_id);
ToolActivity::SubagentActivity* find_subagent_activity(ToolActivity& tool,
                                                       std::string_view subagent_id);
const ToolActivity::SubagentActivity* find_subagent_activity(const ToolActivity& tool,
                                                             std::string_view subagent_id);

// Animation frames
std::string_view thinking_pulse_frame(std::size_t tick);
std::string_view spinner_frame(std::size_t tick);
bool message_uses_animation(const UiMessage& message, bool show_spinner);
bool conversation_uses_animation(const std::vector<UiMessage>& messages, bool show_spinner);

// ============================================================================
// Rendering Functions
// ============================================================================

// Wrap already-built transcript content in the scrollable viewport: a focus
// anchor that pins a given content line, a scrollbar indicator, and a vertical
// frame. Cheap to re-apply every frame — pair it with a cached content tree so
// that scrolling never rebuilds the transcript.
ftxui::Element apply_scroll_viewport(
    ftxui::Element content,
    float scroll_pos,
    std::shared_ptr<ConversationScrollAnchor> scroll_anchor = {});

// Build the transcript Element tree (every message card). This is the expensive
// step — markdown parsing, tool cards, borders — and is independent of both the
// terminal width (FTXUI wraps at layout time) and the current scroll offset.
// Callers that scroll the same content frame-to-frame should cache its result.
ftxui::Element render_history_content(const std::vector<UiMessage>& messages,
                                      std::size_t tick,
                                      ConversationRenderOptions options = {});

// Build one complete transcript card, including its type-specific trailing
// spacing. Shared by the canonical full renderer and the virtualized viewport
// so message appearance has one source of truth.
ftxui::Element render_history_message(const UiMessage& message,
                                      std::size_t tick,
                                      const ConversationRenderOptions& options);

// Build the full panel: cached-friendly content plus the scroll viewport.
// Kept for direct callers and tests; internally delegates to render_history_content.
ftxui::Element render_history_panel(const std::vector<UiMessage>& messages,
                                    std::size_t tick,
                                    ConversationRenderOptions options = {});

// Render specific message types
ftxui::Element render_user_message(const UiMessage& msg, 
                                   const ConversationRenderOptions& options);
ftxui::Element render_shell_command_message(const UiMessage& msg,
                                            std::size_t tick,
                                            const ConversationRenderOptions& options);
ftxui::Element render_assistant_message(const UiMessage& msg,
                                        std::size_t tick,
                                        const ConversationRenderOptions& options);
ftxui::Element render_info_message(const UiMessage& msg);
ftxui::Element render_warning_message(const UiMessage& msg);
ftxui::Element render_error_message(const UiMessage& msg);
ftxui::Element render_tool_group(const UiMessage& msg,
                                 std::size_t tick,
                                 const ConversationRenderOptions& options);
ftxui::Element render_system_message(const UiMessage& msg,
                                     const ConversationRenderOptions& options);

} // namespace tui
