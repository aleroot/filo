#pragma once

#include "AnchoredPopover.hpp"
#include "Autocomplete.hpp"
#include "DiffPreview.hpp"
#include "InlineLineEdit.hpp"
#include "CodeBlockRunner.hpp"
#include "ModelCatalogStatus.hpp"
#include "RewindPicker.hpp"
#include "core/commands/InlineCommands.hpp"
#include "core/context/ContextWindowTracker.hpp"
#include "core/llm/Models.hpp"
#include "core/scm/SourceControlProvider.hpp"
#include "core/notes/NoteReference.hpp"
#include "core/session/SessionReferenceCatalogue.hpp"
#include "core/session/SessionStore.hpp"
#include <ftxui/dom/elements.hpp>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>
#include <utility>

namespace tui {

enum class SessionPickerResource;

struct SettingsPanelRow {
    std::string label;
    std::string value;
    std::string description;
    bool inherited = false;
    /// Example input when the value can also be typed (E); empty otherwise.
    std::string custom_hint;
    /// What Enter opens a chooser for ("model"); empty when Left/Right
    /// cycles the value instead.
    std::string chooser;
    /// What Left/Right changes on a row with a chooser ("effort").
    std::string cycled;
    /// The text being typed for this row, if any.
    std::optional<std::string> typed;
};

/// One row of the /settings category overview: the first navigation level,
/// mirroring how /model lists providers before their models.
struct SettingsCategoryRow {
    std::string name;
    /// Setting counts for the row title, e.g. "4 settings · 1 set in this scope".
    std::string summary;
    std::string description;
};

struct LocalModelEntry {
    std::string name;              // display name: "dirname/" or "model.gguf"
    std::filesystem::path path;    // full absolute path
    bool is_directory;
};

struct ModelProviderPickerRow {
    std::string name;
    std::string description;
    bool active = false;
    /// No usable credential was found for any service in this provider group.
    bool credentials_missing = false;
    /// Configured endpoint to use when switching directly to this group.
    std::string endpoint = {};
};

struct ModelPickerRow {
    std::string id;
    std::string selector;
    std::string source_provider = {};
    std::string description;
    bool active = false;
    /// The model the thread ran before the current one (Ctrl+P's first stop).
    bool previous = false;
    bool provider_default = false;
    /// The endpoint serving this row has no usable credential configured.
    bool credentials_missing = false;
    /// What switching to this model does to the prompt cache ("cache warm,
    /// 3m left", "re-sends 160k ≈ $0.80"); empty when nothing to say.
    std::string cache_hint = {};
};

struct OptionPickerRow {
    std::string value;
    std::string label;
    std::string description;
    bool active = false;
};

struct ConversationSearchHit {
    int message_index = -1;
    std::string role;
    std::string snippet;
};

/// Lifecycle of an assistant turn as shown by the footer and the thread tabs.
enum class TurnActivityState {
    Idle,       ///< No turn activity to report: renders nothing.
    Active,     ///< A turn is running: animated quadrant-filling circle.
    Delegated,  ///< A turn is running but only waits for forks or a
                ///< subagent it handed work to: a still dotted circle.
    Completed,  ///< The last turn finished successfully.
    Failed,     ///< The last turn was cancelled or errored.
};

/// Columns of the name field a tab widens into while it is renamed in place
/// (the tab adds a space on either side): the name and its cursor, at least
/// as wide as a tab label and at most kThreadTabEditWidth.
inline constexpr int kThreadTabEditMinWidth = 16;
inline constexpr int kThreadTabEditWidth = 28;
[[nodiscard]] int thread_tab_edit_width(const InlineLineEdit& edit);

struct ThreadTab {
    std::string label;
    bool active = false;
    /// Active spins the same circle as the tool rows on every tab; Delegated
    /// holds a still dotted circle while the work runs elsewhere. Completed
    /// and Failed mean a finished turn the user has not looked at yet: a
    /// hidden tab shows a filled dot coloured by the outcome until selected.
    TurnActivityState activity = TurnActivityState::Idle;
    /// True when a hidden thread is waiting on a question or permission.
    bool waiting = false;
    /// Set on the tab of a finished fork the model started that will close
    /// by itself: the share of its wait still ahead, 1 down to 0. The tab
    /// fades and its dot empties as the time runs out.
    std::optional<double> closing = std::nullopt;
    /// Set while the user renames this tab in place: the field drawn instead
    /// of the label.
    std::optional<InlineLineEdit> rename = std::nullopt;
    /// The pointer is over the tab.
    bool hovered = false;
    /// The tab was renamed a moment ago and lights up to confirm it.
    bool just_renamed = false;
};

using ReviewBaseRef = core::scm::BranchRef;

enum class ReviewPickerMode {
    SelectTarget,
    EnterBaseBranch,
    EnterCustomPrompt,
};

[[nodiscard]] std::string format_workspace_status_label(
    std::string_view workspace_path);
[[nodiscard]] std::string format_security_status_label(bool sandbox_active,
                                                       bool network_policy_active);

[[nodiscard]] std::string format_runtime_status_summary(
    std::string_view provider_name,
    std::string_view model_name,
    int mcp_server_count);

/// Compact footer badge for the active provider/model, optionally naming the
/// effort level (see tui::effort_badge_label). An empty `effort_level` is
/// omitted so the badge stays `provider · model`. Internal value
/// `none` is shown as `off` to match the `/effort` command language. An empty
/// `provider_name` leaves the provider out (narrow status bars).
[[nodiscard]] std::string format_model_status_badge(
    std::string_view provider_name,
    std::string_view model_name,
    std::string_view effort_level = {});

/// Which status-bar element a quick-pick popover serves. Context shows a
/// report of the context window above its one action.
enum class StatusPopoverKind { Mode, Provider, Model, Effort, Context };

/// One clickable status-bar element. `hitbox` receives its cells during layout
/// (reset it to kEmptyBox each frame); `hovered`/`open` draw a chevron (▾ on
/// hover, ▴ while open) in the element's trailing cell, which is blank at
/// rest, so the status bar's width never changes.
struct StatusHotspot {
    ftxui::Box* hitbox = nullptr;
    bool hovered = false;
    bool open = false;
};

/// `label` followed by the hotspot's chevron cell, reflecting its hitbox.
[[nodiscard]] ftxui::Element render_status_hotspot(ftxui::Element label,
                                                   const StatusHotspot& hotspot);
/// The same for a text label, whose trailing padding space becomes the
/// chevron cell, so a padded pill keeps its width.
[[nodiscard]] ftxui::Element render_status_hotspot(std::string_view label,
                                                   const StatusHotspot& hotspot);

/// The status badge split into clickable provider/model/effort segments. At
/// rest it reads exactly as `format_model_status_badge`; an empty label (or a
/// false `show_*`) drops that segment. Each segment reflects its own hitbox so
/// a click can open the matching quick-pick popover; hover also lifts its
/// fill, and the open one inverts.
[[nodiscard]] ftxui::Element render_model_status_badge(
    std::string_view provider_name,
    std::string_view model_name,
    std::string_view effort_level,
    bool show_provider,
    bool show_effort,
    const StatusHotspot& provider,
    const StatusHotspot& model,
    const StatusHotspot& effort);

/// The footer's fast mode pill, beside the model badge.
enum class FastModeBadge {
    Hidden,
    /// `↯ fast`: the last response ran fast, or fast mode is on and the
    /// model can run fast.
    Fast,
    /// `↯ standard`, muted: fast mode is on, but the model ran (or will run)
    /// at standard speed: it has none, or the provider cooled it down.
    Standard,
};

/// Which pill to draw. @p model_can_run_fast is only read before the first
/// response tells what actually happened.
[[nodiscard]] FastModeBadge fast_mode_badge(std::optional<core::llm::Speed> requested,
                                            const std::optional<core::llm::SpeedOutcome>& last,
                                            bool model_can_run_fast) noexcept;
[[nodiscard]] ftxui::Element render_fast_mode_badge(FastModeBadge badge);

/// One row of a status quick-pick popover.
struct StatusQuickPickRow {
    std::string label;
    /// Dimmed secondary text: a cache cost, a default model, an effort note.
    std::string hint;
    /// What applying this row passes back to the caller.
    std::string value;
    /// The current selection.
    bool active = false;
    /// Drawn dimmed and skipped: the model cannot run it, or no credential.
    bool disabled = false;
};

/// The quick-pick popover that rises from a status-badge segment: a titled,
/// bordered list that applies a choice on Enter or a row click.
struct StatusQuickPickState {
    bool active = false;
    StatusPopoverKind kind = StatusPopoverKind::Model;
    std::string title;
    std::vector<StatusQuickPickRow> rows;
    int selected = 0;
    ModelCatalogStatus catalog_status;

    /// Preserve a highlighted value on refresh, else prefer the current choice.
    void focus(std::string_view value = {});
};

/// Renders the popover body, windowed to `max_visible_rows`. When `row_boxes`
/// is given it is resized to the row count and each visible row's cells are
/// reflected into its slot (the rest stay empty), so a click maps to a row.
/// A `summary` is drawn above the rows, under its own separator.
[[nodiscard]] ftxui::Element render_status_quick_pick(
    const StatusQuickPickState& state,
    int max_visible_rows,
    std::vector<ftxui::Box>* row_boxes = nullptr,
    bool animate = false,
    std::size_t tick = 0,
    ftxui::Element summary = nullptr);

/// The colour of a "N% left" reading: red under 25%, amber under 50%.
[[nodiscard]] ftxui::Color context_left_color(int32_t remaining_pct);

/// The context popover's report: how full the window is, what fills it, and
/// where auto-compaction starts. Without `detailed` (short terminals) the
/// breakdown of what fills it is left out.
[[nodiscard]] ftxui::Element render_context_window_summary(
    const core::context::ContextWindowSnapshot& snapshot, bool detailed = true);

/// The popover's keyboard/mouse contract, mirroring the MCP popover: arrows /
/// j/k / wheel move (skipping disabled rows), Home/End jump, Return or a row
/// click applies (setting `apply_value` to the chosen row's value and closing),
/// Esc/q or an outside left-press dismisses. Returns true when consumed.
bool handle_status_quick_pick_event(StatusQuickPickState& state,
                                    ftxui::Event event,
                                    const ftxui::Box& popover_box,
                                    std::span<const ftxui::Box> row_boxes,
                                    std::optional<std::string>& apply_value);

/// Return setup guidance only when the selected provider has no usable
/// configured credential. OAuth-backed Grok profiles are already ready even
/// though they intentionally have no API key.
[[nodiscard]] std::string format_provider_setup_hint(
    std::string_view provider_name,
    std::string_view api_key,
    std::string_view auth_type);

/// Compact token counters for subscription providers. Cache and reasoning
/// details are useful when no quota window is available, but become noise once
/// the footer can show the provider's authoritative utilization windows.
/// A positive @p plan_credits (plans metered in credits) is appended as the
/// session's estimated consumption.
[[nodiscard]] std::string format_subscription_token_usage(
    const core::llm::TokenUsage& usage,
    bool has_usage_windows,
    double plan_credits = 0.0);

/// Compact footer signal for the assistant turn. While a turn runs it shows
/// the same quadrant-filling circle animation as the tool call rows; once the
/// work is finished it settles on a static outcome glyph, mirroring a
/// completed subagent: a tick on success, a cross when the turn was cancelled
/// or ended with an error. Returns an empty element when there is no turn
/// activity to report. When animation is disabled an active turn shows the
/// tool rows' static executing glyph.
ftxui::Element render_turn_activity_indicator(TurnActivityState state,
                                              bool animate,
                                              std::size_t tick);

ftxui::Element render_default_prompt_panel(ftxui::Element input_line,
                                           std::string_view input_text);

ftxui::Element render_prompt_box(ftxui::Element input_line,
                                 ftxui::Color accent);

ftxui::Element render_command_prompt_panel(const std::vector<CommandSuggestion>& suggestions,
                                           int selected_index,
                                           ftxui::Element input_line,
                                           std::string_view input_text);

ftxui::Element render_mention_prompt_panel(const std::vector<MentionSuggestion>& suggestions,
                                           int selected_index,
                                           ftxui::Element input_line,
                                           std::string_view input_text);

/// The inline command picker: the commands a prompt can carry, or the values
/// of one of them. @p title names what is listed ("INLINE COMMANDS", "EFFORT").
ftxui::Element render_inline_command_prompt_panel(
    const std::vector<core::commands::InlineCommandSuggestion>& suggestions,
    int selected_index,
    std::string_view title,
    ftxui::Element input_line,
    std::string_view input_text);

/// The `#` conversation picker: title (query terms emphasised), turns and
/// relative age, then id, `#N` shortcut, project, model and the local
/// date/time. @p enter_accepts picks the key hint (Enter may send instead).
ftxui::Element render_session_reference_prompt_panel(
    const std::vector<core::session::SessionReferenceSuggestion>& suggestions,
    int selected_index,
    std::string_view query,
    bool enter_accepts,
    ftxui::Element input_line,
    std::string_view input_text);

/// The `$` note picker: title (query terms emphasised), status when not
/// open and relative age, then `$id`, tags and the local date/time.
/// @p enter_accepts picks the key hint (Enter may send instead).
ftxui::Element render_note_reference_prompt_panel(
    const std::vector<core::notes::NoteReferenceSuggestion>& suggestions,
    int selected_index,
    std::string_view query,
    bool enter_accepts,
    ftxui::Element input_line,
    std::string_view input_text);

/// @p origin_label is optional decoration. Isolation is owned by
/// ThreadModalHost: a prompt only paints on its origin thread.
ftxui::Element render_permission_prompt_panel(std::string_view tool_name,
                                              std::string_view args_preview,
                                              const ToolDiffPreview& diff_preview,
                                              std::string_view allow_label,
                                              int selected_index,
                                              std::string_view origin_label = {});

ftxui::Element render_startup_banner_panel(std::string_view provider_name,
                                           std::string_view model_name,
                                           int mcp_server_count,
                                           std::string_view context_sources_label,
                                           std::string_view provider_setup_hint,
                                           std::string_view clock_label = {},
                                           const std::vector<ThreadTab>& thread_tabs = {},
                                           std::vector<ftxui::Box>* thread_tab_hitboxes = nullptr,
                                           const PopoverTrigger& context_sources_trigger = {},
                                           bool animate = false,
                                           std::size_t tick = 0,
                                           const PopoverTrigger& mcp_servers_trigger = {},
                                           std::string_view thread_tab_hint = {});

ftxui::Element render_model_selection_panel(int selected_index,
                                            std::string_view manual_description,
                                            std::string_view router_description,
                                            std::string_view auto_description,
                                            std::string_view router_policy,
                                            bool router_available,
                                            bool local_model_available);

ftxui::Element render_model_provider_picker_panel(
    const std::vector<ModelProviderPickerRow>& providers,
    int selected_index,
    bool local_model_available,
    bool previous_model_available = false,
    std::string_view purpose = {});

/// Keys the model page currently honours, so its footer only advertises
/// what will do something.
struct ProviderModelPickerKeys {
    /// Esc steps back to the provider list (the user came from there)
    /// instead of closing the picker.
    bool escape_returns_to_providers = true;
    /// Ctrl+P has an earlier model to move to; otherwise it goes up to the
    /// provider list.
    bool older_model = false;
    /// Ctrl+N has a newer model to move to (the walk is not on the current one).
    bool newer_model = false;
    /// `c` compacts on the current model, while its cache is warm, before
    /// switching: some row would otherwise re-send the whole context.
    bool compact_then_switch = false;
};

/// A non-empty @p purpose says what the choice is for when it is not the
/// conversation's model (see ModelPickerSink). @p catalog_status reports how
/// fresh the list is (see ModelCatalogStatus); @p animate and @p tick drive
/// its spinner, as in the startup banner.
ftxui::Element render_provider_model_picker_panel(
    std::string_view provider_name,
    const std::vector<ModelPickerRow>& models,
    int selected_index,
    const ProviderModelPickerKeys& keys = {},
    std::string_view purpose = {},
    const ModelCatalogStatus& catalog_status = {},
    bool animate = false,
    std::size_t tick = 0);

ftxui::Element render_option_selection_panel(std::string_view title,
                                             const std::vector<OptionPickerRow>& options,
                                             int selected_index,
                                             std::string_view current_value,
                                             std::string_view help_text);

ftxui::Element render_provider_selection_panel(const std::vector<std::string>& providers,
                                               int selected_index);

ftxui::Element render_authentication_recovery_panel(
    std::string_view provider_name,
    std::string_view reason,
    bool retry_safe,
    int selected_index);

/// Second level of the /settings drill-down: the settings of one category.
/// @p category_label is the breadcrumb shown next to the scope; a non-empty
/// @p note is shown above the settings. With @p max_visible_rows > 0 only
/// that many rows are drawn, scrolled to keep the selected one in view.
ftxui::Element render_settings_panel(std::string_view scope_label,
                                     std::string_view scope_path,
                                     std::string_view category_label,
                                     const std::vector<SettingsPanelRow>& rows,
                                     int selected_index,
                                     std::string_view status_message,
                                     std::string_view note = {},
                                     int max_visible_rows = 0);

/// First level of the /settings drill-down: one row per category.
ftxui::Element render_settings_categories_panel(std::string_view scope_label,
                                                std::string_view scope_path,
                                                const std::vector<SettingsCategoryRow>& categories,
                                                int selected_index,
                                                std::string_view status_message,
                                                int max_visible_rows = 0);

ftxui::Element render_local_model_picker_panel(std::string_view current_dir,
                                               const std::vector<LocalModelEntry>& entries,
                                               int selected_index);

/// Shared renderer whose explicit resource controls thread-vs-session chrome.
/// @p filtered is the currently visible catalogue.
ftxui::Element render_session_picker_panel(
    const std::vector<core::session::SessionInfo>& filtered,
    int selected_index,
    SessionPickerResource resource,
    std::string_view current_session_id = {},
    std::string_view query = {},
    bool filter_active = false,
    bool rename_active = false,
    const InlineLineEdit* rename_editor = nullptr,
    std::string_view status_message = {},
    const std::unordered_set<std::string>& running_session_ids = {},
    const std::unordered_set<std::string>& bookmarked_session_ids = {});

ftxui::Element render_review_picker_panel(ReviewPickerMode mode,
                                          int selected_index,
                                          std::string_view input_text,
                                          const std::vector<ReviewBaseRef>& base_refs = {},
                                          int selected_base_ref = 0);

ftxui::Element render_conversation_search_panel(
    std::string_view query,
    const std::vector<ConversationSearchHit>& hits,
    int selected_index);

ftxui::Element render_rewind_picker_panel(
    const std::vector<RewindPickerOption>& options,
    int selected_index);

ftxui::Element render_code_block_runner_panel(const CodeBlockRunnerState& state);

ftxui::Element render_stderr_panel(const std::vector<std::string>& lines);

} // namespace tui
