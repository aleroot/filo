#include "Conversation.hpp"
#include "Constants.hpp"
#include "MarkdownRenderer.hpp"
#include "MarkdownBlockCache.hpp"
#include "StringUtils.hpp"
#include "Text.hpp"
#include "TextLayout.hpp"
#include "ToolResultParsing.hpp"
#include "TuiTheme.hpp"
#include "core/permissions/PermissionSystem.hpp"
#include "core/changes/ConversationChanges.hpp"
#include "core/agent/TruncatedToolOutput.hpp"
#include "core/changes/PatchExport.hpp"
#include "core/tools/PatchTargets.hpp"
#include "core/tools/ToolDiffUtils.hpp"
#include "core/tools/ToolNames.hpp"
#include "core/tools/ToolManager.hpp"
#include "core/tools/read/ReadTypes.hpp"
#include "core/utils/JsonUtils.hpp"
#include "core/utils/StringUtils.hpp"

#include <ftxui/dom/elements.hpp>
#include <ftxui/dom/node.hpp>
#include <ftxui/dom/selection.hpp>
#include <ftxui/screen/screen.hpp>
#include <ftxui/screen/string.hpp>
#include <simdjson.h>
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <ctime>
#include <format>
#include <iterator>
#include <system_error>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <utility>

using namespace ftxui;

namespace tui {

namespace {

/// Markdown whose links the transcript can open: their boxes are recorded
/// beside the disclosures', under @p scope, whenever the caller collects them.
[[nodiscard]] Element render_linked_markdown(std::string_view text,
                                             ftxui::Color base,
                                             const ConversationRenderOptions& options,
                                             std::string scope) {
    return render_markdown(text, MarkdownRenderOptions{
        .base_color = base,
        .links = {.hitboxes = options.system_disclosure_hitboxes, .scope = std::move(scope)},
    });
}

} // namespace

namespace {

// A small reactive leaf for fixed-size animation fields and elapsed labels.
// The surrounding transcript DOM remains immutable and cacheable; only this
// leaf reads live state during FTXUI's normal layout/render pass.
//
// Selection handling mirrors ftxui::text(): FTXUI only calls Select() while a
// selection is active, so the per-frame state is reset in ComputeRequirement()
// (which always runs) to avoid leaking a stale highlight into the next frame.
class LiveText final : public ftxui::Node {
public:
    explicit LiveText(std::function<std::string()> value)
        : value_(std::move(value)) {}

    void ComputeRequirement() override {
        refresh();
        sel_start_ = -1;  // Reset each frame; Select() repopulates when active.
        requirement_ = {};
        requirement_.min_x = static_cast<int>(glyphs_.size());
        requirement_.min_y = 1;
    }

    void Select(ftxui::Selection& selection) override {
        if (ftxui::Box::Intersection(selection.GetBox(), box_).IsEmpty()) {
            return;
        }
        // LiveText is always a single line, so the selection on this node is a
        // single contiguous horizontal range. Saturate it against our row and
        // record the exact cells so Render() highlights and the clipboard copy
        // stay per-cell, identical to ftxui::text().
        const ftxui::Box row_box{box_.x_min, box_.x_max, box_.y_min, box_.y_min};
        if (ftxui::Box::Intersection(selection.GetBox(), row_box).IsEmpty()) {
            return;
        }
        const ftxui::Selection row_sel = selection.SaturateHorizontal(row_box);
        sel_start_ = row_sel.GetBox().x_min;
        sel_end_ = row_sel.GetBox().x_max;

        std::string part;
        int x = box_.x_min;
        for (const auto& glyph : glyphs_) {
            if (x > box_.x_max) {
                break;
            }
            if (sel_start_ <= x && x <= sel_end_) {
                part += glyph;
            }
            ++x;
        }
        selection.AddPart(part, box_.y_min, sel_start_, sel_end_);
    }

    void Render(ftxui::Screen& screen) override {
        // Use the value captured during ComputeRequirement() so glyph count
        // and assigned geometry stay coherent for the entire FTXUI frame.
        int x = box_.x_min;
        for (const auto& glyph : glyphs_) {
            if (x > box_.x_max) {
                break;
            }
            auto& cell = screen.CellAt(x, box_.y_min);
            cell.character = glyph;
            if (sel_start_ != -1 && x >= sel_start_ && x <= sel_end_) {
                screen.GetSelectionStyle()(cell);
            }
            ++x;
        }
    }

private:
    void refresh() {
        std::string next = value_();
        if (next == text_) {
            return;
        }
        text_ = std::move(next);
        glyphs_ = ftxui::Utf8ToGlyphs(text_);
    }

    std::function<std::string()> value_;
    std::string text_;
    std::vector<std::string> glyphs_;
    int sel_start_ = -1;
    int sel_end_ = -1;
};

ftxui::Element live_text(std::function<std::string()> value) {
    return std::make_shared<LiveText>(std::move(value));
}

// A single-glyph leaf whose glyph is fixed but whose foreground color is
// recomputed every frame. Used for the "breathing" lightbulb: the bulb stays
// on-screen (no jarring on/off flicker) and instead smoothly glows brighter and
// dimmer in sync with the thinking dots. Kept deliberately tiny — no selection
// handling — since it is a decorative indicator, never selectable text.
class LiveColorText final : public ftxui::Node {
public:
    LiveColorText(std::string glyph, std::function<ftxui::Color()> color)
        : glyph_(std::move(glyph)), color_(std::move(color)) {
        glyphs_ = ftxui::Utf8ToGlyphs(glyph_);
    }

    void ComputeRequirement() override {
        requirement_ = {};
        requirement_.min_x = static_cast<int>(glyphs_.size());
        requirement_.min_y = 1;
    }

    void Render(ftxui::Screen& screen) override {
        const ftxui::Color fg = color_();
        int x = box_.x_min;
        for (const auto& glyph : glyphs_) {
            if (x > box_.x_max) {
                break;
            }
            auto& cell = screen.CellAt(x, box_.y_min);
            cell.character = glyph;
            cell.foreground_color = fg;
            ++x;
        }
    }

private:
    std::string glyph_;
    std::vector<std::string> glyphs_;
    std::function<ftxui::Color()> color_;
};

ftxui::Element live_color_text(std::string glyph, std::function<ftxui::Color()> color) {
    return std::make_shared<LiveColorText>(std::move(glyph), std::move(color));
}

// The animation frame to draw now: the live tick when the transcript has one,
// otherwise the tick it was built with.
std::size_t live_frame(const std::atomic<std::size_t>* tick, std::size_t fallback_tick) {
    return tick != nullptr ? tick->load(std::memory_order_relaxed) : fallback_tick;
}

ftxui::Element pulse_text(std::string prefix,
                          std::size_t fallback_tick,
                          const ConversationRenderOptions& options) {
    const auto* tick = options.animation_tick;
    return live_text([
        prefix = std::move(prefix), tick, fallback_tick
    ]() {
        return prefix + std::string(thinking_pulse_frame(live_frame(tick, fallback_tick)));
    });
}

ftxui::Element status_spinner_text(std::size_t fallback_tick,
                                   const ConversationRenderOptions& options) {
    const auto* tick = options.animation_tick;
    return live_text([tick, fallback_tick]() {
        return std::string(tool_status_spinner(live_frame(tick, fallback_tick)));
    });
}

// The status glyph of a running tool card. While the shown turn only waits
// for work it handed off, every running card holds kDelegatedWaitGlyph still
// instead of spinning; read each frame, as the spinner's tick is.
ftxui::Element running_tool_icon(std::size_t fallback_tick,
                                 const ConversationRenderOptions& options) {
    return live_text([tick = options.animation_tick,
                      fallback_tick,
                      animate = options.show_spinner,
                      delegated = options.waiting_on_delegates]() {
        return std::string(running_signal_glyph(delegated && delegated(),
                                                animate,
                                                live_frame(tick, fallback_tick)));
    });
}

// A lightbulb prefix that gently "breathes" while an activity phase is live.
// Rather than a hard on/off blink (which reads as a glitch and fights the
// rhythm of the thinking dots), the bulb stays on-screen and its color is
// smoothly interpolated between a dim amber and a bright glow over the SAME
// 6-frame period as thinking_pulse_frame(). Peak brightness lines up with the
// fullest dots, so the bulb and the "..." pulse feel like one coherent effect.
// Trailing spacing matches render_lightbulb_prefix so layout is identical.
ftxui::Element render_live_lightbulb_prefix(const ConversationRenderOptions& options,
                                            std::size_t fallback_tick) {
    const auto* tick = options.animation_tick;
    auto glow = live_color_text("💡", [tick, fallback_tick]() -> ftxui::Color {
        const auto frame = live_frame(tick, fallback_tick);
        // Triangle wave over the 6-frame dots cycle: phase 0 (no dots) is
        // dimmest, phase 3 (full "...") is brightest, then eases back down.
        constexpr std::size_t kPeriod = 6;
        const std::size_t phase = frame % kPeriod;
        const std::size_t half = kPeriod / 2;  // 3
        const std::size_t up = phase <= half ? phase : (kPeriod - phase);
        const float t = static_cast<float>(up) / static_cast<float>(half);  // 0..1
        // Interpolate dim amber -> bright glow. Keeps the bulb clearly visible
        // at its dimmest so it never appears to vanish. On a light background
        // a glow reads as deepening, so the light range runs pale -> dark.
        const bool light = active_theme() == Theme::Light;
        const RgbColor dim = light ? RgbColor{205, 180, 120} : RgbColor{150, 110, 20};
        const RgbColor peak = light ? RgbColor{150, 100, 0} : RgbColor{255, 246, 90};
        const auto lerp = [t](unsigned char lo, unsigned char hi) -> int {
            return static_cast<int>(lo + (hi - lo) * t);
        };
        return ftxui::Color::RGB(
            static_cast<uint8_t>(lerp(dim.red, peak.red)),
            static_cast<uint8_t>(lerp(dim.green, peak.green)),
            static_cast<uint8_t>(lerp(dim.blue, peak.blue)));
    });
    return hbox({
        std::move(glow),
        ftxui::text("  "),
    });
}

// Generic agent progress is intentionally distinct from model reasoning. The
// neutral spinner says the turn is still active without implying that there is
// hidden thought text to reveal.
ftxui::Element render_working_prefix(bool active,
                                     const ConversationRenderOptions& options,
                                     std::size_t fallback_tick) {
    if (!active) {
        return ftxui::text("  ");
    }
    Element glyph = options.show_spinner
        ? status_spinner_text(fallback_tick, options)
        : ftxui::text("○");
    return hbox({
        std::move(glyph) | ftxui::color(ColorTextMuted) | dim,
        ftxui::text(" "),
    });
}

} // namespace

bool remove_latest_ui_turn(std::vector<UiMessage>& messages) {
    for (auto it = messages.rbegin(); it != messages.rend(); ++it) {
        if (it->type == MessageType::User || it->type == MessageType::ShellCommand) {
            messages.erase(it.base() - 1, messages.end());
            return true;
        }
    }
    return false;
}

std::string latest_completed_assistant_source(
    const std::vector<UiMessage>& messages) {
    for (auto it = messages.rbegin(); it != messages.rend(); ++it) {
        if (it->type == MessageType::Assistant && !it->pending && !it->text.empty()) {
            return it->assistant_source_text.empty()
                ? it->text
                : it->assistant_source_text;
        }
    }
    return {};
}

bool truncate_ui_before_user_turn(
    std::vector<UiMessage>& messages,
    std::size_t user_ordinal) {

    std::size_t current = 0;
    const auto target = std::ranges::find_if(messages, [&](const UiMessage& message) {
        if (message.type != MessageType::User) return false;
        return current++ == user_ordinal;
    });
    if (target == messages.end()) return false;
    messages.erase(target, messages.end());
    return true;
}

UiMessage* LiveAssistantTimeline::current(std::vector<UiMessage>& messages) {
    if (current_message_id_.empty()) {
        return nullptr;
    }
    const auto it = std::ranges::find_if(messages, [&](const UiMessage& message) {
        return message.type == MessageType::Assistant
            && message.id == current_message_id_;
    });
    return it == messages.end() ? nullptr : &*it;
}

void LiveAssistantTimeline::finalize_step(
    UiMessage& message,
    std::string reasoning_elapsed,
    bool stopped) {
    message.pending = false;
    message.finalized = true;
    message.thinking = false;
    message.stopped = stopped;
    message.reasoning_active = false;
    if (!message.reasoning_text.empty() && message.reasoning_elapsed.empty()) {
        message.reasoning_elapsed = std::move(reasoning_elapsed);
        if (message.reasoning_elapsed.empty()) {
            message.reasoning_elapsed = "0s";
        }
    }
    if (!message.text.empty() || !message.tools.empty()) {
        message.show_activity_status = true;
    }
}

UiMessage* LiveAssistantTimeline::begin_step(
    std::vector<UiMessage>& messages,
    std::string previous_reasoning_elapsed) {
    UiMessage* active = current(messages);
    if (active == nullptr || active->finalized) {
        current_message_id_.clear();
        return nullptr;
    }

    if (!step_started_) {
        step_started_ = true;
        active->pending = true;
        active->thinking = true;
        return active;
    }

    finalize_step(*active, std::move(previous_reasoning_elapsed), false);
    append_ui_message(messages, make_assistant_message("", "", true));
    current_message_id_ = messages.back().id;
    return &messages.back();
}

void LiveAssistantTimeline::finish(
    std::vector<UiMessage>& messages,
    std::string reasoning_elapsed,
    bool stopped) {
    UiMessage* active = current(messages);
    current_message_id_.clear();
    if (active != nullptr) {
        finalize_step(*active, std::move(reasoning_elapsed), stopped);
    }
}

namespace {

/// Collapses @p text onto one line and bounds it to @p max_len bytes, cutting
/// on a codepoint boundary so a multi-byte glyph is never split.
std::string truncate_preview(std::string_view text, std::size_t max_len = kToolPreviewMaxLen) {
    constexpr std::string_view kMarker = "...";
    std::string cleaned = core::utils::str::collapse_ascii_whitespace_copy(text);
    if (cleaned.size() <= max_len) {
        return cleaned;
    }
    if (max_len <= kMarker.size()) {
        return core::tools::read::bounded_prefix(cleaned, max_len);
    }
    return core::tools::read::bounded_prefix(cleaned, max_len - kMarker.size())
        + std::string(kMarker);
}

/// One-line argument summary for a tool header. Scripts and heredocs span
/// lines, which a single-row header cannot draw, so whitespace collapses; the
/// width is left to the renderer, which elides to the space it really has.
std::string tool_description_line(std::string_view text) {
    return truncate_preview(text, kToolDescriptionMaxBytes);
}

bool has_output_truncation_marker(std::string_view output) {
    return output.find("[OUTPUT TRUNCATED AT") != std::string_view::npos;
}

// ============================================================================
// Message ID Generation
// ============================================================================

std::string generate_message_id() {
    static std::random_device rd;
    static std::mt19937 gen(rd());
    static std::uniform_int_distribution<> dis(0, 15);
    
    std::string id;
    id.reserve(16);
    for (int i = 0; i < 16; ++i) {
        id += "0123456789abcdef"[dis(gen)];
    }
    return id;
}

// ============================================================================
// Rendering Helpers
// ============================================================================

Element render_text_lines_preserving_newlines(std::string_view content, Color text_color) {
    std::vector<std::string> lines = split_lines(display_text(content));
    if (lines.empty()) {
        lines.emplace_back();
    }

    std::vector<Element> rows;
    rows.reserve(lines.size());
    for (const auto& line : lines) {
        if (line.empty()) {
            rows.push_back(ftxui::text(""));
            continue;
        }

        std::size_t indent_len = 0;
        while (indent_len < line.size()
               && (line[indent_len] == ' ' || line[indent_len] == '\t')) {
            ++indent_len;
        }

        if (indent_len > 0 && indent_len < line.size()) {
            rows.push_back(
                hbox({
                    ftxui::text(line.substr(0, indent_len)) | ftxui::color(text_color),
                    paragraph(line.substr(indent_len)) | ftxui::color(text_color) | xflex
                }) | xflex);
        } else {
            rows.push_back(paragraph(line) | ftxui::color(text_color) | xflex);
        }
    }

    return vbox(std::move(rows)) | xflex;
}

struct LimitedTextResult {
    std::string text;
    std::size_t hidden_lines = 0;
};

LimitedTextResult clamp_tool_result_lines(std::string_view content, std::size_t max_lines) {
    const std::vector<std::string> lines = split_lines(std::string(content));
    if (lines.size() <= max_lines || max_lines == 0) {
        return {
            .text = std::string(content),
            .hidden_lines = 0,
        };
    }

    std::string clamped;
    std::size_t used_lines = 0;
    for (const auto& line : lines) {
        if (used_lines >= max_lines) {
            break;
        }
        if (!clamped.empty()) {
            clamped.push_back('\n');
        }
        clamped += line;
        ++used_lines;
    }

    return {
        .text = std::move(clamped),
        .hidden_lines = lines.size() - max_lines,
    };
}

// ============================================================================
// Tool Presentation
// ============================================================================

/// Acknowledgement `apply_tool_result` substitutes when a tool reports success
/// without a message. Renderers key off it to avoid showing a bare "Done" next
/// to a diff that already says everything.
inline constexpr std::string_view kDoneSummary = "Done";

/// Web-search snippets are prose; anything longer just pushes the next result
/// off screen.
inline constexpr std::size_t kWebSnippetPreviewChars = 240;

/// A listed memory is one fact among dozens; the full text is one expansion away.
inline constexpr std::size_t kMemoryListPreviewChars = 240;

/// Ceiling on the JSON a finished tool may retain for its structured renderer.
/// Transcripts live for the whole session, so a runaway payload must not be
/// held twice; past this size the tool falls back to plain-text rendering.
inline constexpr std::size_t kMaxRetainedRawPayloadBytes = 512 * 1024;

/// Semantic grouping that selects a tool's specialized result renderer.
enum class ToolPresentationKind {
    Read,
    Write,
    Edit,
    Shell,
    Grep,
    Files,
    Directory,
    WebSearch,
    WebFetch,
    Todo,
    Review,
    Memory,
    Question,
    Task,
    Generic,
};

/// Selects the result renderer. Display titles come from tool definitions.
ToolPresentationKind tool_presentation_kind(std::string_view name) {
    using namespace core::tools::names;
    using Kind = ToolPresentationKind;
    if (is_read_tool(name)) return Kind::Read;
    if (name == kWriteFile) return Kind::Write;
    if (name == kApplyPatch || name == kSearchReplace || is_replace_tool(name)
        || name == kDeleteFile || name == kMoveFile || name == kCreateDirectory) {
        return Kind::Edit;
    }
    if (is_terminal_tool(name) || name == kPython) return Kind::Shell;
    if (name == kGrepSearch) return Kind::Grep;
    if (name == kFileSearch) return Kind::Files;
    if (name == kListDirectory) return Kind::Directory;
    if (name == kWebSearch) return Kind::WebSearch;
    if (name == kFetchUrl) return Kind::WebFetch;
    if (name == kWriteTodos) return Kind::Todo;
    if (name == kReview) return Kind::Review;
    if (name == kMemory) return Kind::Memory;
    if (name == kAskUserQuestion) return Kind::Question;
    if (is_subagent_tool(name)) return Kind::Task;
    return Kind::Generic;
}

/// True for tools whose renderer reads JSON fields that `apply_tool_result`
/// discards when it collapses a payload down to a display string. Those tools
/// keep the original JSON in `Result::raw_payload`; see `apply_tool_result`.
bool tool_result_needs_raw_payload(std::string_view name) {
    switch (tool_presentation_kind(name)) {
        case ToolPresentationKind::Grep:
        case ToolPresentationKind::Files:
        case ToolPresentationKind::Directory:
        case ToolPresentationKind::WebSearch:
        case ToolPresentationKind::WebFetch:
        case ToolPresentationKind::Todo:
        case ToolPresentationKind::Review:
        case ToolPresentationKind::Memory:
        case ToolPresentationKind::Question:
            return true;
        case ToolPresentationKind::Read:
        case ToolPresentationKind::Write:
        case ToolPresentationKind::Edit:
        case ToolPresentationKind::Shell:
        case ToolPresentationKind::Task:
        case ToolPresentationKind::Generic:
            return false;
    }
    return false;
}

/// The JSON a structured renderer should parse: the retained original when the
/// summary no longer contains it, otherwise the summary itself.
std::string_view tool_result_payload(const ToolActivity& tool) {
    return tool.result.raw_payload.empty()
        ? std::string_view{tool.result.summary}
        : std::string_view{tool.result.raw_payload};
}

/// Joins parts for display. `last_separator` is what reads best before the
/// final part — " and " for a list of files, nothing for a list of gaps — and
/// defaults to the ordinary separator.
std::string join_with(const std::vector<std::string>& parts,
                      std::string_view separator,
                      std::string_view last_separator = {}) {
    std::string joined;
    for (std::size_t i = 0; i < parts.size(); ++i) {
        if (i > 0) {
            joined += i + 1 == parts.size() && !last_separator.empty()
                ? last_separator
                : separator;
        }
        joined += parts[i];
    }
    return joined;
}

using namespace tool_results;

/// First line requested by a `read` call, so the transcript's gutter
/// matches the file's real line numbers. Defaults to 1.
std::int64_t read_start_line(std::string_view tool_args) {
    std::int64_t start_line = 1;
    with_json_object(tool_args, [&](simdjson::dom::object object) {
        for (const auto field : {"offset_line", "start_line", "offset"}) {
            std::int64_t value = 0;
            if (object[field].get(value) == simdjson::SUCCESS && value > 0) {
                start_line = value;
                return;
            }
        }
    });
    return start_line;
}

/// Reads the decimal run that starts at `text`, or 0 when there is none.
std::size_t leading_count(std::string_view text) {
    std::size_t value = 0;
    const auto* first = text.data();
    const auto* last = first + std::min<std::size_t>(text.size(), 16);
    const auto [ptr, ec] = std::from_chars(first, last, value);
    return ec == std::errc{} && ptr != first ? value : 0;
}

/// Line count for a read card. Compressed and cached summaries state the size
/// of the source they replaced; counting their own text made
/// `Chat.swift:2820+220` look like a 120-line file and an unchanged re-read
/// look like a one-line file.
std::size_t read_result_line_count(std::string_view summary) {
    constexpr std::string_view kOriginalMarker = "Original lines: ";
    if (summary.starts_with("[full read summary]")
        || summary.starts_with("[light read summary]")) {
        const auto pos = summary.find(kOriginalMarker);
        if (pos != std::string_view::npos && pos < 96) {
            if (const auto value = leading_count(summary.substr(pos + kOriginalMarker.size()))) {
                return value;
            }
        }
    }
    // `[cached read] <path> unchanged (221 lines, 12081 chars, read 2x, ...)`.
    // The path is unbounded, so the marker is searched across the whole line.
    if (summary.starts_with("[cached read]")) {
        constexpr std::string_view kCachedMarker = " unchanged (";
        const auto pos = summary.find(kCachedMarker);
        if (pos != std::string_view::npos) {
            if (const auto value = leading_count(summary.substr(pos + kCachedMarker.size()))) {
                return value;
            }
        }
    }
    return visible_line_count(summary);
}

/// Everything a tool's header and body need, parsed exactly once per frame.
/// The header previously parsed the payload to compute a count and the body
/// parsed it again to build rows — two full simdjson passes per tool per frame.
struct ToolResultView {
    ToolPresentationKind         kind = ToolPresentationKind::Generic;
    std::vector<SearchResultRow> search_rows;
    std::vector<PathResultRow>   path_rows;
    std::vector<WebResultRow>    web_rows;
    std::vector<TodoRow>         todo_rows;
    FetchMetadata                fetch;
    ReviewResult                 review;
    MemoryResult                 memory;
    QuestionAnswers              answers;
    /// Any other JSON result, laid out as labelled fields.
    std::vector<JsonFieldRow>    json_fields;
    std::size_t                  read_line_count = 0;
    std::int64_t                 read_start_line = 1;
    std::optional<std::string>    read_description;
    std::string                  read_range;
    std::size_t                  diff_additions = 0;
    std::size_t                  diff_deletions = 0;
    /// True when the payload parsed into the shape this tool's renderer expects.
    bool                         payload_parsed = false;
};

std::string summarize_read_arguments(const core::tools::read::Options& options);

ToolResultView build_tool_result_view(const ToolActivity& tool) {
    ToolResultView view;
    view.kind = tool_presentation_kind(tool.name);
    std::string payload_scratch;
    const std::string_view payload =
        display_text_view(tool_result_payload(tool), payload_scratch);
    std::string args_scratch;
    const std::string_view args = display_text_view(tool.args, args_scratch);

    switch (view.kind) {
        case ToolPresentationKind::Read:
            view.read_line_count = read_result_line_count(tool.result.summary);
            view.read_start_line = read_start_line(args);
            if (auto options = core::tools::read::parse_options(args);
                options && options->sliced) {
                view.read_range = std::format("offset {}", options->offset_line);
                if (options->limit_lines) {
                    view.read_range += std::format("+{}", options->limit_lines);
                }
                // Keep the range separate in cards, including replayed calls
                // whose stored description still attaches it to the filename.
                options->sliced = false;
                view.read_description = summarize_read_arguments(*options);
            }
            break;
        case ToolPresentationKind::Write:
        case ToolPresentationKind::Edit:
            // Read the totals off the model, never off what is drawn: a card
            // showing 10 of 26 diff lines must still report the whole change.
            view.diff_additions = tool.diff_preview.added_count;
            view.diff_deletions = tool.diff_preview.deleted_count;
            break;
        case ToolPresentationKind::Grep:
            view.payload_parsed = parse_search_rows(payload, view.search_rows);
            break;
        case ToolPresentationKind::Files:
        case ToolPresentationKind::Directory:
            view.payload_parsed = parse_path_rows(payload, view.path_rows);
            break;
        case ToolPresentationKind::WebSearch:
            view.payload_parsed = parse_web_rows(payload, view.web_rows);
            break;
        case ToolPresentationKind::WebFetch:
            view.payload_parsed = parse_fetch_metadata(payload, view.fetch);
            break;
        case ToolPresentationKind::Todo:
            // The result echoes the persisted plan; the arguments are the only
            // source while the call is still pending.
            view.payload_parsed = parse_todo_rows(payload, view.todo_rows)
                || parse_todo_rows(args, view.todo_rows);
            break;
        case ToolPresentationKind::Review:
            view.payload_parsed = parse_review_result(payload, view.review);
            break;
        case ToolPresentationKind::Memory:
            // `status` and `clean` have no card of their own; their fields do.
            view.payload_parsed = parse_memory_result(payload, view.memory)
                || parse_json_fields(payload, view.json_fields);
            break;
        case ToolPresentationKind::Question:
            view.payload_parsed = parse_question_answers(payload, args, view.answers);
            break;
        case ToolPresentationKind::Generic:
            view.payload_parsed = parse_json_fields(payload, view.json_fields);
            break;
        case ToolPresentationKind::Shell:
        case ToolPresentationKind::Task:
            break;
    }
    return view;
}

// ============================================================================
// Tool Header Metric
// ============================================================================

std::string count_label(std::size_t count,
                        std::string_view singular,
                        std::string_view plural) {
    return std::format("{} {}", count, count == 1 ? singular : plural);
}

/// Compact detail for the right edge of a tool header, e.g. "12 matches".
/// Returns empty when there is nothing meaningful to report — every metric is
/// only trustworthy for a successful call, so failures deliberately fall through
/// to the status label in `tool_result_metric`.
std::string tool_metric_detail(const ToolActivity& tool, const ToolResultView& view) {
    const bool succeeded = tool.status == ToolActivity::Status::Succeeded;
    const bool structured = succeeded && view.payload_parsed;

    switch (view.kind) {
        case ToolPresentationKind::Read:
            // An excerpt's line count is the excerpt's, not the file's.
            return succeeded && tool.result.omitted_chars == 0
                ? count_label(view.read_line_count, "line", "lines")
                : std::string{};
        case ToolPresentationKind::Write:
        case ToolPresentationKind::Edit:
            if (succeeded && (view.diff_additions != 0 || view.diff_deletions != 0)) {
                return std::format("+{} -{}", view.diff_additions, view.diff_deletions);
            }
            return {};
        case ToolPresentationKind::Shell:
            // A cancelled command still carries the exit status of the process we
            // killed, so reporting it would claim a clean exit for an abort.
            if ((succeeded || tool.status == ToolActivity::Status::Failed)
                && tool.result.exit_code.has_value()) {
                return std::format("exit {}", *tool.result.exit_code);
            }
            return {};
        case ToolPresentationKind::Grep:
            return structured ? count_label(view.search_rows.size(), "match", "matches")
                              : std::string{};
        case ToolPresentationKind::Files:
            return structured ? count_label(view.path_rows.size(), "file", "files")
                              : std::string{};
        case ToolPresentationKind::Directory:
            return structured ? count_label(view.path_rows.size(), "entry", "entries")
                              : std::string{};
        case ToolPresentationKind::WebSearch:
            return structured ? count_label(view.web_rows.size(), "result", "results")
                              : std::string{};
        case ToolPresentationKind::WebFetch:
            return view.fetch.parsed && view.fetch.status_code != 0
                ? std::to_string(view.fetch.status_code)
                : std::string{};
        case ToolPresentationKind::Todo:
            return succeeded && !view.todo_rows.empty()
                ? count_label(view.todo_rows.size(), "item", "items")
                : std::string{};
        case ToolPresentationKind::Review: {
            if (!structured) return {};
            const auto& review = view.review;
            if (review.empty) return "nothing to review";
            std::vector<std::string> parts;
            if (!review.reviewer.empty()) parts.push_back(review.reviewer);
            if (!review.blocking.empty()) {
                parts.push_back(std::format("{} blocking", review.blocking.size()));
            }
            if (!review.follow_ups.empty()) {
                parts.push_back(count_label(review.follow_ups.size(), "follow-up", "follow-ups"));
            }
            if (review.blocking.empty() && review.follow_ups.empty()) {
                parts.emplace_back("no issues");
            }
            if (review.incomplete) parts.emplace_back("incomplete");
            return join_with(parts, " · ");
        }
        case ToolPresentationKind::Memory: {
            if (!structured || !view.json_fields.empty()) return {};
            const auto& memory = view.memory;
            if (!memory.listing) return memory.outcome;
            const auto shown = memory.entries.size();
            if (std::cmp_greater(memory.total, shown)) {
                return std::format("{} of {} entries", shown, memory.total);
            }
            return count_label(shown, "entry", "entries");
        }
        case ToolPresentationKind::Question:
            if (!structured) return {};
            return view.answers.answers.empty()
                ? std::string("dismissed")
                : count_label(view.answers.answers.size(), "answer", "answers");
        case ToolPresentationKind::Task:
            return tool.subagents.empty()
                ? std::string{}
                : count_label(tool.subagents.size(), "agent", "agents");
        case ToolPresentationKind::Generic:
            return {};
    }
    return {};
}

/// Header metric with a guaranteed non-empty result for finished calls: a
/// failed, denied or cancelled tool always shows its status even when no
/// domain-specific metric could be computed.
std::string tool_result_metric(const ToolActivity& tool, const ToolResultView& view) {
    if (tool.status == ToolActivity::Status::Pending
        || tool.status == ToolActivity::Status::Executing) {
        return {};
    }
    std::string detail = tool_metric_detail(tool, view);
    if (tool.status == ToolActivity::Status::Partial) return detail.empty() ? "Partial" : "Partial · " + detail;
    return detail.empty() ? std::string(tool_status_label(tool.status)) : std::move(detail);
}


Element render_lightbulb_prefix(bool show) {
    if (!show) {
        return ftxui::text("    ");
    }
    return hbox({
        ftxui::text("💡") | ftxui::color(ColorYellowBright),
        ftxui::text("  "),
    });
}

std::string format_message_time_label(std::string_view timestamp,
                                      std::string_view elapsed) {
    if (!timestamp.empty() && !elapsed.empty()) {
        return std::format("{} · {}", timestamp, elapsed);
    }
    if (!timestamp.empty()) {
        return std::string(timestamp);
    }
    if (!elapsed.empty()) {
        return std::string(elapsed);
    }
    return {};
}

Element user_message_bubble(std::string_view content,
                            std::string_view timestamp,
                            std::string_view elapsed,
                            bool editing = false) {
    auto body = render_text_lines_preserving_newlines(content, ColorText);
    auto time_label = format_message_time_label(timestamp, elapsed);
    // The prompt being edited keeps its own chrome colour so the user sees
    // which message the composer now belongs to.
    const auto border = editing ? UiBorder(ColorQuestionCyan) : UiBorder(ColorYellowBright);
    if (editing) {
        return vbox({
            hbox({ filler(), ftxui::text("✎ editing") | ftxui::color(ColorQuestionCyan) | ftxui::bold }),
            std::move(body),
        }) | border;
    }
    if (time_label.empty()) {
        return body | border;
    }
    // Keep the clock/elapsed row inside the yellow question box so start time
    // and completed-turn duration share the same chrome as the prompt itself.
    return vbox({
        hbox({ filler(), ftxui::text(std::move(time_label)) | ftxui::color(ColorTextMuted) }),
        std::move(body),
    }) | border;
}

// ============================================================================
// Gemini CLI Style Status Message Rendering
// ============================================================================

Element render_info_badge(std::string_view icon, Color badge_color) {
    return ftxui::text(std::string(icon)) | ftxui::color(badge_color) | ftxui::bold;
}

Element render_status_text(std::string_view text_content, Color text_color, std::size_t indent_width = 3) {
    std::vector<std::string> lines = split_lines(display_text(text_content));
    if (lines.empty()) {
        return ftxui::text("") | ftxui::color(text_color);
    }

    std::vector<Element> rows;
    rows.reserve(lines.size());
    
    for (std::size_t i = 0; i < lines.size(); ++i) {
        const auto& line = lines[i];
        if (line.empty()) {
            rows.push_back(ftxui::text(""));
            continue;
        }
        
        if (i == 0) {
            rows.push_back(paragraph(std::string(line)) | ftxui::color(text_color) | xflex);
        } else {
            rows.push_back(
                hbox({
                    ftxui::text(std::string(indent_width, ' ')),
                    paragraph(std::string(line)) | ftxui::color(text_color) | xflex
                }));
        }
    }
    
    return vbox(std::move(rows));
}

// ============================================================================
// Tool Group Rendering (Gemini CLI Style)
// ============================================================================

std::size_t specialized_preview_limit(const ConversationRenderOptions& options,
                                      std::size_t compact_floor = 20) {
    if (options.expand_tool_results) return 0;
    return std::max(options.tool_result_preview_max_lines, compact_floor);
}

Element placeholder_text(std::string_view label) {
    return ftxui::text(std::string(label)) | ftxui::color(ColorTextMuted) | dim;
}

/// Shared skeleton for every list-shaped tool renderer: clamp to the compact
/// preview limit, emit rows, and footer the elided remainder. `emit_row` appends
/// one *or more* elements per item, so renderers that interleave group headings
/// (grep) or multi-line entries (web search) use the same path as flat lists.
template <typename EmitRow>
Element render_limited_rows(std::size_t total,
                            const ConversationRenderOptions& options,
                            std::string_view overflow_noun,
                            EmitRow&& emit_row) {
    const std::size_t limit = specialized_preview_limit(options);
    const std::size_t shown = limit == 0 ? total : std::min(total, limit);

    std::vector<Element> rows;
    rows.reserve(shown + 1);
    for (std::size_t i = 0; i < shown; ++i) {
        emit_row(rows, i);
    }
    if (shown < total) {
        rows.push_back(
            ftxui::text(std::format("  … {} more {}", total - shown, overflow_noun))
            | ftxui::color(ColorTextMuted)
            | dim);
    }
    return vbox(std::move(rows)) | xflex;
}

Element render_numbered_tool_text(std::string_view content,
                                  std::int64_t start_line,
                                  const ConversationRenderOptions& options) {
    // Views into `content`; the caller owns the buffer for the duration of the
    // call, and only the lines actually shown are copied into elements.
    std::string content_scratch;
    auto lines = split_lines_view(display_text_view(content, content_scratch));
    while (!lines.empty() && lines.back().empty()) lines.pop_back();
    if (lines.empty()) {
        return placeholder_text("No content");
    }

    const std::size_t limit = specialized_preview_limit(options);
    const std::size_t shown = limit == 0 ? lines.size() : std::min(lines.size(), limit);
    const std::int64_t last_line = start_line + static_cast<std::int64_t>(shown) - 1;
    const std::size_t number_width = std::format("{}", last_line).size();

    return render_limited_rows(
        lines.size(), options, "lines",
        [&](std::vector<Element>& rows, std::size_t i) {
            rows.push_back(
                hbox({
                    ftxui::text(std::format(
                        "{:>{}}", start_line + static_cast<std::int64_t>(i), number_width))
                        | ftxui::color(ColorTextMuted),
                    ftxui::text(" │ ") | ftxui::color(ColorYellowDark) | dim,
                    paragraph(std::string(lines[i])) | ftxui::color(ColorTextSecondary) | xflex,
                }) | xflex);
        });
}

Element render_search_results(const ToolResultView& view,
                              const ConversationRenderOptions& options) {
    if (view.search_rows.empty()) {
        return placeholder_text("No matches");
    }

    std::string current_path;
    return render_limited_rows(
        view.search_rows.size(), options, "matches",
        [&](std::vector<Element>& rows, std::size_t i) {
            const auto& match = view.search_rows[i];
            if (match.path != current_path) {
                current_path = match.path;
                rows.push_back(
                    ftxui::text(current_path)
                    | ftxui::color(ColorYellowDark)
                    | ftxui::bold);
            }
            rows.push_back(
                hbox({
                    ftxui::text(std::format("{:>5}", match.line))
                        | ftxui::color(ColorTextMuted),
                    ftxui::text(" │ ") | ftxui::color(ColorYellowDark) | dim,
                    paragraph(match.text) | ftxui::color(ColorTextSecondary) | xflex,
                }) | xflex);
        });
}

Element render_path_results(const ToolResultView& view,
                            const ConversationRenderOptions& options) {
    if (view.path_rows.empty()) {
        return placeholder_text("No results");
    }
    return render_limited_rows(
        view.path_rows.size(), options, "entries",
        [&](std::vector<Element>& rows, std::size_t i) {
            rows.push_back(
                hbox({
                    ftxui::text(std::format("{} ", view.path_rows[i].marker))
                        | ftxui::color(ColorYellowDark),
                    ftxui::text(view.path_rows[i].path)
                        | ftxui::color(ColorTextSecondary)
                        | xflex,
                }) | xflex);
        });
}

Element render_web_results(const ToolResultView& view,
                           const ConversationRenderOptions& options) {
    if (view.web_rows.empty()) {
        return placeholder_text("No results");
    }
    return render_limited_rows(
        view.web_rows.size(), options, "results",
        [&](std::vector<Element>& rows, std::size_t i) {
            const auto& result = view.web_rows[i];
            rows.push_back(
                hbox({
                    ftxui::text(std::format("{}  ", i + 1)) | ftxui::color(ColorYellowDark),
                    paragraph(result.title)
                        | ftxui::color(ColorTextSecondary)
                        | ftxui::bold
                        | xflex,
                }) | xflex);
            if (!result.url.empty()) {
                rows.push_back(
                    hbox({
                        ftxui::text("   "),
                        paragraph(result.url) | ftxui::color(ColorTextMuted) | dim | xflex,
                    }) | xflex);
            }
            if (!result.snippet.empty()) {
                rows.push_back(
                    hbox({
                        ftxui::text("   "),
                        paragraph(truncate_preview(result.snippet, kWebSnippetPreviewChars))
                            | ftxui::color(ColorTextSecondary)
                            | xflex,
                    }) | xflex);
            }
        });
}

Element render_todo_results(const ToolResultView& view) {
    if (view.todo_rows.empty()) {
        return placeholder_text("Plan updated");
    }

    std::vector<Element> rows;
    rows.reserve(view.todo_rows.size());
    for (const auto& todo : view.todo_rows) {
        const bool done = todo.status == "completed";
        const bool active = todo.status == "in_progress";
        const std::string_view marker = done ? "✓" : active ? "●" : "○";
        const Color marker_color = done
            ? static_cast<Color>(ColorToolDone)
            : active ? static_cast<Color>(ColorYellowBright)
                     : static_cast<Color>(ColorToolPending);
        Element content = paragraph(todo.content)
            | ftxui::color(done ? ColorTextMuted : ColorTextSecondary)
            | xflex;
        if (done) content = std::move(content) | dim;
        rows.push_back(
            hbox({
                ftxui::text(std::format("{} ", marker)) | ftxui::color(marker_color),
                std::move(content),
            }) | xflex);
    }
    return vbox(std::move(rows)) | xflex;
}

Element render_fetch_result(const ToolActivity& tool,
                            const ToolResultView& view,
                            const ConversationRenderOptions& options) {
    if (!view.fetch.parsed) {
        return render_text_lines_preserving_newlines(tool.result.summary, ColorTextSecondary);
    }

    std::vector<std::string> metadata;
    if (view.fetch.status_code != 0) {
        metadata.push_back(std::to_string(view.fetch.status_code));
    }
    if (!view.fetch.content_type.empty()) metadata.push_back(view.fetch.content_type);
    if (view.fetch.truncated) metadata.emplace_back("truncated");

    std::vector<Element> rows;
    if (!view.fetch.title.empty()) {
        rows.push_back(
            paragraph(view.fetch.title) | ftxui::color(ColorTextSecondary) | ftxui::bold | xflex);
    }
    if (!metadata.empty()) {
        rows.push_back(
            ftxui::text(join_with(metadata, " · "))
            | ftxui::color(ColorYellowDark)
            | dim);
    }
    // The description already shows the URL for most fetches; repeating it is noise.
    if (!view.fetch.url.empty() && view.fetch.url != tool.description) {
        rows.push_back(paragraph(view.fetch.url) | ftxui::color(ColorTextMuted) | dim | xflex);
    }

    const auto display = options.expand_tool_results
        ? LimitedTextResult{.text = tool.result.summary, .hidden_lines = 0}
        : clamp_tool_result_lines(tool.result.summary, specialized_preview_limit(options));
    if (!display.text.empty()) {
        rows.push_back(separator() | ftxui::color(ColorTextMuted) | dim);
        rows.push_back(render_text_lines_preserving_newlines(display.text, ColorTextSecondary));
    }
    if (display.hidden_lines > 0) {
        rows.push_back(
            ftxui::text(std::format("… {} more lines", display.hidden_lines))
            | ftxui::color(ColorTextMuted)
            | dim);
    }
    return vbox(std::move(rows)) | xflex;
}

/// One entry of a structured card: a marked headline, a muted meta line, the
/// text itself, and an optional dimmed note. Review findings, memory facts,
/// and question answers are all drawn through it, so they read alike.
struct DetailItem {
    std::string_view marker;
    Color            marker_color = ColorTextMuted;
    std::string      title;
    std::string      meta;
    std::string      body;
    Color            body_color = ColorTextSecondary;
    std::string      note;
};

Element indented_text(const std::string& content, Color color) {
    return hbox({
        ftxui::text("    "),
        render_text_lines_preserving_newlines(content, color) | xflex,
    }) | xflex;
}

void append_detail_item(std::vector<Element>& rows, const DetailItem& item) {
    // The marker heads whichever line comes first, so an item without a
    // title still lines up with its neighbours.
    const bool titled = !item.title.empty();
    Element headline = titled
        ? paragraph(item.title) | ftxui::color(ColorText) | ftxui::bold
        : paragraph(item.meta) | ftxui::color(ColorYellowDark);
    rows.push_back(
        hbox({
            ftxui::text(std::format("  {} ", item.marker)) | ftxui::color(item.marker_color),
            std::move(headline) | xflex,
        }) | xflex);
    if (titled && !item.meta.empty()) {
        rows.push_back(hbox({
            ftxui::text("    "),
            paragraph(item.meta) | ftxui::color(ColorYellowDark) | xflex,
        }) | xflex);
    }
    if (!item.body.empty()) rows.push_back(indented_text(item.body, item.body_color));
    if (!item.note.empty()) rows.push_back(indented_text(item.note, ColorTextMuted) | dim);
}

void append_section_heading(std::vector<Element>& rows,
                            std::string_view heading,
                            std::size_t count,
                            Color color) {
    if (!rows.empty()) rows.push_back(ftxui::text(""));
    rows.push_back(
        ftxui::text(std::format("{} ({})", heading, count)) | ftxui::color(color) | ftxui::bold);
}

/// Colour of a finding's marker: what must be fixed reads red, what may wait
/// reads amber, and polish stays quiet.
Color review_severity_color(std::string_view severity) {
    if (severity == "critical" || severity == "high") return ColorToolFail;
    if (severity == "medium") return ColorWarn;
    return ColorTextMuted;
}

std::string finding_location(const ReviewFindingRow& finding) {
    if (finding.path.empty()) return {};
    std::string location = finding.path;
    if (finding.line_start > 0) {
        location += std::format(":{}", finding.line_start);
        if (finding.line_end > finding.line_start) {
            location += std::format("-{}", finding.line_end);
        }
    }
    return location;
}

void append_review_findings(std::vector<Element>& rows,
                            std::string_view heading,
                            Color heading_color,
                            const std::vector<ReviewFindingRow>& findings) {
    if (findings.empty()) return;
    append_section_heading(rows, heading, findings.size(), heading_color);
    for (std::size_t i = 0; i < findings.size(); ++i) {
        const auto& finding = findings[i];
        if (i > 0) rows.push_back(ftxui::text(""));
        std::vector<std::string> meta;
        if (!finding.severity.empty()) meta.push_back(finding.severity);
        if (!finding.category.empty() && finding.category != "unset") {
            meta.push_back(finding.category);
        }
        if (auto location = finding_location(finding); !location.empty()) {
            meta.push_back(std::move(location));
        }
        append_detail_item(rows, {
            .marker = "●",
            .marker_color = review_severity_color(finding.severity),
            .title = finding.title,
            .meta = join_with(meta, " · "),
            .body = finding.body,
            .note = finding.rationale.empty() ? std::string{} : "Why: " + finding.rationale,
        });
    }
}

Element render_review_result(const ReviewResult& review) {
    std::vector<Element> rows;
    if (!review.error.empty()) {
        rows.push_back(paragraph(review.error) | ftxui::color(ColorToolFail) | xflex);
    }
    if (!review.commits_base.empty()) {
        std::string scope = std::format(
            "{} since {}",
            count_label(static_cast<std::size_t>(review.commits), "commit", "commits"),
            review.commits_base);
        if (!review.commits_from.empty() && !review.commits_to.empty()) {
            scope += std::format(" ({}..{})",
                                 review.commits_from.substr(0, 7),
                                 review.commits_to.substr(0, 7));
        }
        rows.push_back(placeholder_text(scope));
    }
    if (review.empty) {
        rows.push_back(placeholder_text(review.commits_base.empty()
                                            ? "No changes to review."
                                            : "No committed changes to review."));
    } else if (review.error.empty()
               && review.blocking.empty() && review.follow_ups.empty()) {
        rows.push_back(
            ftxui::text(review.incomplete
                            ? "✓ No issues in the parts that were reviewed."
                            : "✓ No issues found.")
            | ftxui::color(ColorToolDone));
    }
    if (review.fallback_files > 0) {
        std::string note = std::format(
            "{} reviewed by {} instead",
            count_label(static_cast<std::size_t>(review.fallback_files), "file", "files"),
            review.fallback_reviewer.empty() ? std::string("the conversation's model")
                                             : review.fallback_reviewer);
        if (!review.fallback_reason.empty()) note += " — " + review.fallback_reason;
        rows.push_back(paragraph(note) | ftxui::color(ColorWarn) | xflex);
    }
    if (review.files_outside_paths > 0) {
        rows.push_back(placeholder_text(std::format(
            "Limited to the requested paths; {} not included.",
            count_label(static_cast<std::size_t>(review.files_outside_paths),
                        "other changed file", "other changed files"))));
    }
    append_review_findings(rows, "Blocking", ColorToolFail, review.blocking);
    append_review_findings(rows, "Follow-ups", ColorYellowDark, review.follow_ups);
    if (!review.unreviewed.empty()) {
        append_section_heading(rows, "Not reviewed", review.unreviewed.size(), ColorWarn);
        for (const auto& unit : review.unreviewed) {
            append_detail_item(rows, {
                .marker = "⊘",
                .marker_color = ColorWarn,
                .meta = unit.reason.empty() ? unit.unit : unit.unit + " — " + unit.reason,
            });
        }
    } else if (review.incomplete) {
        rows.push_back(ftxui::text(""));
        rows.push_back(
            ftxui::text("Some files could not be reviewed.") | ftxui::color(ColorWarn));
    }
    return vbox(std::move(rows)) | xflex;
}

DetailItem memory_detail_item(const MemoryEntryRow& entry, std::size_t max_chars) {
    std::vector<std::string> meta;
    if (!entry.id.empty()) meta.push_back(entry.id);
    if (!entry.scope.empty()) meta.push_back(entry.scope);
    return {
        .marker = "●",
        .marker_color = ColorYellowDark,
        .meta = join_with(meta, " · "),
        .body = max_chars == 0 ? entry.content : truncate_preview(entry.content, max_chars),
    };
}

Element render_memory_result(const MemoryResult& memory,
                             const ConversationRenderOptions& options) {
    if (!memory.listing) {
        // A saved or revised fact is short and is the whole point of the
        // call, so it is shown in full.
        std::vector<Element> rows;
        for (const auto& entry : memory.entries) {
            append_detail_item(rows, memory_detail_item(entry, 0));
        }
        if (rows.empty()) return placeholder_text(memory.outcome);
        return vbox(std::move(rows)) | xflex;
    }
    if (memory.entries.empty()) return placeholder_text("No memories");
    const std::size_t preview_chars =
        options.expand_tool_results ? 0 : kMemoryListPreviewChars;
    return render_limited_rows(
        memory.entries.size(), options, "entries",
        [&](std::vector<Element>& rows, std::size_t i) {
            append_detail_item(rows, memory_detail_item(memory.entries[i], preview_chars));
        });
}

Element render_question_answers(const QuestionAnswers& answers) {
    std::vector<Element> rows;
    for (const auto& answer : answers.answers) {
        const bool headed = !answer.header.empty();
        append_detail_item(rows, {
            .marker = "?",
            .marker_color = ColorQuestionCyan,
            .title = headed ? answer.header : answer.question,
            .meta = headed ? answer.question : std::string{},
            .body = "→ " + answer.answer,
            .body_color = ColorText,
        });
    }
    if (rows.empty()) {
        return placeholder_text(answers.note.empty()
                                    ? std::string_view{"Dismissed without an answer."}
                                    : std::string_view{answers.note});
    }
    return vbox(std::move(rows)) | xflex;
}

/// Labels line up in one column; a label longer than the cap just pushes its
/// own value right rather than widening every row.
Element render_json_fields(const std::vector<JsonFieldRow>& fields,
                           const ConversationRenderOptions& options) {
    constexpr int kMaxLabelColumn = 28;
    int label_column = 0;
    for (const auto& field : fields) {
        if (field.value.empty()) continue;
        label_column = std::max(label_column,
                                field.depth * 2 + ftxui::string_width(field.label));
    }
    label_column = std::min(label_column, kMaxLabelColumn);

    return render_limited_rows(
        fields.size(), options, "fields",
        [&](std::vector<Element>& rows, std::size_t i) {
            const auto& field = fields[i];
            std::string label = std::string(static_cast<std::size_t>(field.depth) * 2, ' ')
                + field.label;
            if (field.value.empty()) {
                rows.push_back(ftxui::text(std::move(label))
                               | ftxui::color(ColorYellowDark)
                               | ftxui::bold);
                return;
            }
            const int padding = std::max(0, label_column - ftxui::string_width(label));
            label += std::string(static_cast<std::size_t>(padding) + 2, ' ');
            rows.push_back(hbox({
                ftxui::text(std::move(label)) | ftxui::color(ColorTextMuted),
                render_text_lines_preserving_newlines(field.value, ColorTextSecondary) | xflex,
            }) | xflex);
        });
}

Element render_tool_header(const ToolActivity& tool,
                           const ToolResultView& view,
                           const std::string& disclosure_key,
                           std::size_t tick,
                           const ConversationRenderOptions& options,
                           int /*terminal_width*/,
                           Color /*border_color*/,
                           bool /*is_first*/,
                           bool expandable,
                           bool expanded) {
    const Color status_color = tui::tool_status_color(tool.status);
    Element icon_el = tool.status == ToolActivity::Status::Executing
        ? running_tool_icon(tick, options)
        : ftxui::text(std::string(tui::tool_status_icon(tool.status)));
    Element status_el = hbox({ftxui::text(" "), std::move(icon_el), ftxui::text(" ")})
                      | ftxui::color(status_color) | ftxui::bold;

    // Chevron plus label form the click target. Reflecting the whole header row
    // instead would swallow clicks across the full terminal width and break
    // FTXUI's text selection on every tool line.
    Element toggle_el = hbox({
        expandable
            ? ftxui::text(expanded ? "▼ " : "▶ ") | ftxui::color(ColorYellowDark) | dim
            : ftxui::text("  "),
        ftxui::text(core::tools::ToolManager::get_instance()
                        .get_tool_title(tool.name).value_or(tool.name))
            | ftxui::bold
            | ftxui::color(ColorYellowBright),
    });
    if (expandable && options.system_disclosure_hitboxes != nullptr) {
        auto& box = (*options.system_disclosure_hitboxes)[disclosure_key];
        toggle_el = std::move(toggle_el) | reflect(box);
    }

    std::vector<Element> header_items;
    header_items.push_back(std::move(status_el));
    header_items.push_back(std::move(toggle_el));

    if (tool.auto_approved) {
        header_items.push_back(ftxui::text("  "));
        header_items.push_back(
            ftxui::text("auto-approved") | ftxui::color(ColorYellowDark) | dim);
    }

    const auto& description = view.read_description
        ? *view.read_description : tool.description;
    if (!description.empty()) {
        header_items.push_back(ftxui::text("  "));
        header_items.push_back(
            elided_text(display_text(description)) | ftxui::color(ColorTextMuted) | xflex);
    }

    // Right-edge label. A collapsed card is the only thing standing between the
    // reader and the change, so a diff that chose to stay closed must say how
    // big it is — otherwise "collapsed by default" reads as "silently hidden".
    std::vector<std::string> trailing;
    if (!view.read_range.empty()) {
        trailing.push_back(view.read_range);
    }
    if (tool.status != ToolActivity::Status::Pending &&
        tool.status != ToolActivity::Status::Executing) {
        trailing.push_back(tool_result_metric(tool, view));
    }
    if (tool.result.omitted_chars != 0) {
        trailing.push_back(
            core::agent::tool_output_history::describe_omission(tool.result.omitted_chars));
    }
    if (!expanded && tool.diff_preview.total_line_count > kToolDiffAutoExpandMaxLines) {
        trailing.push_back(std::format("{} diff lines", tool.diff_preview.total_line_count));
    }
    std::erase_if(trailing, [](const std::string& part) { return part.empty(); });

    if (!trailing.empty()) {
        header_items.push_back(filler());
        header_items.push_back(
            ftxui::text(join_with(trailing, " · "))
            | ftxui::color(status_color)
            | dim);
    }

    return hbox(std::move(header_items)) | xflex;
}

Element render_tool_progress(const ToolActivity& tool) {
    if (!tool.progress.has_value() || !tool.progress_total.has_value()) {
        return emptyElement();
    }
    
    const int progress = *tool.progress;
    const int total = *tool.progress_total;
    const float ratio = total > 0 ? static_cast<float>(progress) / total : 0.0f;
    const int filled = static_cast<int>(ratio * 20);
    const int empty = 20 - filled;
    
    std::string bar = std::format("[{}{}] {}/{} {}",
        std::string(filled, '#'),
        std::string(empty, '-'),
        progress,
        total,
        tool.progress_message);
    
    return ftxui::text(bar) | ftxui::color(ColorYellowDark);
}

Element render_tool_result(const ToolActivity& tool,
                           const ToolResultView& view,
                           const ConversationRenderOptions& options,
                           int /*terminal_width*/) {
    if (tool.result.empty()) {
        return emptyElement();
    }

    const bool is_error = tool.status == ToolActivity::Status::Failed ||
                          tool.status == ToolActivity::Status::Denied;
    const Color text_color = is_error ? static_cast<Color>(ColorToolFail) : Color{ColorTextSecondary};

    // A review keeps its own layout even when it failed part-way: the units
    // that did finish still report findings worth reading.
    if (view.kind == ToolPresentationKind::Review && view.payload_parsed) {
        return render_review_result(view.review);
    }

    // Specialized renderers assume a well-formed success payload. Anything else
    // — failed, denied, cancelled mid-write — falls back to plain text so a
    // partial or non-JSON body is shown verbatim instead of as "No results".
    // A list renderer is only trusted with a payload it parsed: an empty one
    // would claim "No matches" for output it simply could not read.
    if (tool.status == ToolActivity::Status::Succeeded) {
        const bool parsed = view.payload_parsed;
        switch (view.kind) {
            case ToolPresentationKind::Read:
                // An excerpt's second half would be numbered from the wrong
                // line, so it reads as plain text instead.
                if (tool.result.omitted_chars != 0) break;
                return render_numbered_tool_text(
                    tool.result.summary, view.read_start_line, options);
            case ToolPresentationKind::Grep:
                if (parsed) return render_search_results(view, options);
                break;
            case ToolPresentationKind::Files:
            case ToolPresentationKind::Directory:
                if (parsed) return render_path_results(view, options);
                break;
            case ToolPresentationKind::WebSearch:
                if (parsed) return render_web_results(view, options);
                break;
            case ToolPresentationKind::WebFetch:
                return render_fetch_result(tool, view, options);
            case ToolPresentationKind::Todo:
                return render_todo_results(view);
            case ToolPresentationKind::Memory:
                if (!view.json_fields.empty()) return render_json_fields(view.json_fields, options);
                if (parsed) return render_memory_result(view.memory, options);
                break;
            case ToolPresentationKind::Question:
                if (parsed) return render_question_answers(view.answers);
                break;
            case ToolPresentationKind::Generic:
                if (parsed) return render_json_fields(view.json_fields, options);
                break;
            case ToolPresentationKind::Review:
            case ToolPresentationKind::Write:
            case ToolPresentationKind::Edit:
            case ToolPresentationKind::Shell:
            case ToolPresentationKind::Task:
                break;
        }
    }

    const bool is_terminal_output = view.kind == ToolPresentationKind::Shell
        && core::tools::names::is_terminal_tool(tool.name);
    std::vector<Element> rows;
    if (is_terminal_output) {
        rows.push_back(ftxui::text("Output") | ftxui::color(ColorYellowDark) | ftxui::bold);
    }

    const std::size_t preview_lines = options.tool_result_preview_max_lines == 0
        ? kToolResultPreviewMaxLines
        : options.tool_result_preview_max_lines;
    const LimitedTextResult display_result = options.expand_tool_results
        ? LimitedTextResult{
            .text = tool.result.summary,
            .hidden_lines = 0,
        }
        : clamp_tool_result_lines(tool.result.summary, preview_lines);
    rows.push_back(render_text_lines_preserving_newlines(display_result.text, text_color));

    if (display_result.hidden_lines > 0) {
        rows.push_back(
            ftxui::text(std::format(
                "... {} more lines hidden to keep the conversation readable.",
                display_result.hidden_lines))
            | ftxui::color(ColorTextMuted)
            | dim);
    }

    if (tool.result.truncated) {
        rows.push_back(
            ftxui::text("Output was truncated after reaching the terminal output limit.")
            | ftxui::color(ColorWarn)
            | dim);
    }

    Element content = vbox(std::move(rows)) | xflex;
    if (is_terminal_output) {
        content = content | UiBorder(ColorTextMuted);
    }
    return content;
}

/// A successful edit can return transport/storage metadata rather than a
/// human-facing acknowledgement (for example, the truncation envelope used for
/// oversized tool results). The diff remains the useful result; keep this
/// machine-oriented JSON available without letting it dominate an auto-opened
/// edit card.
bool edit_result_is_raw_json(const ToolActivity& tool,
                             const ToolResultView& view) {
    if (tool.status != ToolActivity::Status::Succeeded
        || tool.diff_preview.empty()
        || tool.result.summary.empty()
        || tool.result.summary == kDoneSummary
        || (view.kind != ToolPresentationKind::Write
            && view.kind != ToolPresentationKind::Edit)) {
        return false;
    }

    return with_json_object(tool.result.summary, [](simdjson::dom::object) {});
}

Element render_raw_tool_result_disclosure(
    const ToolActivity& tool,
    const ToolResultView& view,
    std::string_view disclosure_key,
    const ConversationRenderOptions& options,
    int terminal_width) {
    bool expanded = options.expand_tool_results;
    if (!expanded && options.system_disclosure_expanded != nullptr) {
        if (const auto it =
                options.system_disclosure_expanded->find(std::string(disclosure_key));
            it != options.system_disclosure_expanded->end()) {
            expanded = it->second;
        }
    }

    Element toggle = hbox({
        ftxui::text(expanded ? "▼ " : "▶ ") | ftxui::color(ColorTextMuted) | dim,
        ftxui::text("Raw result") | ftxui::color(ColorTextSecondary),
        filler(),
        ftxui::text("JSON") | ftxui::color(ColorTextMuted) | dim,
    }) | xflex;
    if (options.system_disclosure_hitboxes != nullptr) {
        auto& box =
            (*options.system_disclosure_hitboxes)[std::string(disclosure_key)];
        toggle = std::move(toggle) | reflect(box);
    }

    std::vector<Element> rows;
    rows.push_back(std::move(toggle));
    if (expanded) {
        rows.push_back(separator() | ftxui::color(ColorTextMuted) | dim);
        rows.push_back(render_tool_result(tool, view, options, terminal_width));
    }
    return vbox(std::move(rows)) | UiBorder(ColorTextMuted);
}

/// Draws a diff at the budget the current disclosure state allows.
/// `max_lines == 0` means "draw everything the model kept".
Element render_tool_diff_preview(const ToolDiffPreview& preview, std::size_t max_lines) {
    if (preview.empty()) {
        return emptyElement();
    }

    const auto& all_lines = preview.lines();
    const std::size_t shown = max_lines == 0
        ? all_lines.size()
        : std::min(all_lines.size(), max_lines);
    const std::size_t hidden = preview.total_line_count - shown;

    std::vector<Element> rows;
    if (!preview.title.empty()) {
        rows.push_back(ftxui::text(std::format("Diff: {}", display_text(preview.title))) | 
                      ftxui::color(ColorYellowDark) | ftxui::bold);
    }

    std::string line_scratch;
    for (const auto& line : std::span{all_lines}.first(shown)) {
        Color line_color = ColorTextSecondary;
        std::string prefix = "  ";
        
        switch (line.kind) {
            case DiffLineKind::Add:
                line_color = ColorDiffAdd;
                prefix = "+ ";
                break;
            case DiffLineKind::Delete:
                line_color = ColorDiffDelete;
                prefix = "- ";
                break;
            case DiffLineKind::Hunk:
                line_color = ColorDiffHunk;
                prefix = "@@ ";
                break;
            case DiffLineKind::Header:
                line_color = ColorTextMuted;
                prefix = "  ";
                break;
            default:
                break;
        }
        
        rows.push_back(
            hbox({
                ftxui::text(prefix) | ftxui::color(line_color),
                ftxui::text(std::string(display_text_view(line.content, line_scratch)))
                    | ftxui::color(line_color) | xflex
            }));
    }
    
    if (hidden > 0) {
        // Be explicit about which kind of "more" this is: a display budget the
        // card chose, or a change so large the model never kept the rest. The
        // second case must not imply that another click would reveal it.
        const std::string note = shown < all_lines.size()
            ? std::format("... {} more lines — showing the first {} of {}",
                          hidden, shown, preview.total_line_count)
            : std::format("... {} more lines — diff too large to display in full", hidden);
        rows.push_back(ftxui::text(note) | dim | ftxui::color(ColorTextMuted));
    }
    
    return vbox(std::move(rows)) | UiBorder(ColorTextMuted);
}

std::string subagent_status_label(const ToolActivity::SubagentActivity& subagent) {
    if (subagent.status == ToolActivity::Status::Executing) {
        std::string label = "running";
        if (subagent.steps > 0) {
            label += std::format(" · {} {}", subagent.steps, subagent.steps == 1 ? "step" : "steps");
        }
        if (subagent.tool_calls > 0) {
            label += std::format(" · {} {}", subagent.tool_calls, subagent.tool_calls == 1 ? "tool" : "tools");
        }
        return label;
    }
    if (subagent.status == ToolActivity::Status::Partial) return "partial · resumable";
    if (subagent.status == ToolActivity::Status::Succeeded) {
        return subagent.tool_calls > 0
            ? std::format("completed · {} {}", subagent.tool_calls, subagent.tool_calls == 1 ? "tool" : "tools")
            : "completed";
    }
    if (subagent.status == ToolActivity::Status::Cancelled) {
        return "cancelled";
    }
    return "failed";
}

Element render_subagent_activity(const ToolActivity::SubagentActivity& subagent,
                                 std::size_t tick,
                                 const ConversationRenderOptions& options) {
    const bool running = subagent.status == ToolActivity::Status::Executing;
    const Color status_color = tool_status_color(subagent.status);
    Element icon = running && options.show_spinner
        ? status_spinner_text(tick, options)
        : ftxui::text(std::string(tool_status_icon(subagent.status)));

    std::vector<Element> header;
    header.push_back(ftxui::text("  "));
    header.push_back(std::move(icon) | ftxui::color(status_color) | ftxui::bold);
    header.push_back(ftxui::text(" @"));
    header.push_back(ftxui::text(subagent.worker_name.empty() ? "subagent" : subagent.worker_name)
                     | ftxui::bold
                     | ftxui::color(ColorYellowBright));
    if (!subagent.description.empty()) {
        header.push_back(ftxui::text("  "));
        header.push_back(elided_text(tool_description_line(subagent.description))
                         | ftxui::color(ColorTextSecondary)
                         | xflex);
    } else {
        header.push_back(filler());
    }
    header.push_back(ftxui::text("  "));
    header.push_back(ftxui::text(subagent_status_label(subagent)) | ftxui::color(status_color));

    std::vector<Element> rows;
    rows.push_back(hbox(std::move(header)) | xflex);

    if (!subagent.provider.empty() || !subagent.model.empty()) {
        const std::string runtime = subagent.provider.empty()
            ? subagent.model
            : (subagent.model.empty()
                ? subagent.provider
                : std::format("{} · {}", subagent.provider, subagent.model));
        rows.push_back(
            hbox({
                ftxui::text("    "),
                ftxui::text(runtime) | ftxui::color(ColorTextMuted) | dim,
            }));
    }

    const std::size_t max_tools = options.expand_tool_results ? subagent.recent_tools.size() : std::min<std::size_t>(subagent.recent_tools.size(), 4);
    // recent_tools keeps only the latest calls; the run's count covers every
    // finished one, and the calls not yet finished are on top of it.
    const auto unfinished_tools = static_cast<std::size_t>(std::ranges::count_if(
        subagent.recent_tools, [](const auto& tool) {
            return tool.status == ToolActivity::Status::Pending
                || tool.status == ToolActivity::Status::Executing;
        }));
    const std::size_t total_tools = std::max(
        subagent.recent_tools.size(),
        static_cast<std::size_t>(std::max(subagent.tool_calls, 0)) + unfinished_tools);
    const std::size_t hidden_tools = total_tools - max_tools;
    for (std::size_t i = subagent.recent_tools.size() - max_tools; i < subagent.recent_tools.size(); ++i) {
        const auto& tool = subagent.recent_tools[i];
        rows.push_back(
            hbox({
                ftxui::text("    "),
                ftxui::text(std::string(tool_status_icon(tool.status))) | ftxui::color(tool_status_color(tool.status)),
                ftxui::text(" "),
                ftxui::text(core::tools::ToolManager::get_instance()
                                .get_tool_title(tool.name).value_or(tool.name)) | ftxui::color(ColorYellowDark),
                ftxui::text(tool.description.empty() ? "" : "  "),
                elided_text(tool.description) | ftxui::color(ColorTextMuted) | xflex,
            }) | xflex);
    }
    if (hidden_tools > 0) {
        rows.push_back(
            hbox({
                ftxui::text("    "),
                ftxui::text(std::format("{} earlier tool {} hidden", hidden_tools, hidden_tools == 1 ? "call" : "calls"))
                | ftxui::color(ColorTextMuted)
                | dim,
            }));
    }

    if (!subagent.summary.empty() && subagent.status != ToolActivity::Status::Executing) {
        rows.push_back(
            hbox({
                ftxui::text("    "),
                paragraph(truncate_preview(subagent.summary, options.expand_tool_results ? 1200 : 180))
                    | ftxui::color(ColorTextSecondary)
                    | xflex,
            }) | xflex);
    } else if (running && !subagent.latest_text.empty() && options.expand_tool_results) {
        rows.push_back(
            hbox({
                ftxui::text("    "),
                paragraph(truncate_preview(subagent.latest_text, 320))
                    | ftxui::color(ColorTextMuted)
                    | xflex,
            }) | xflex);
    }

    return vbox(std::move(rows));
}

Element render_subagent_group(const ToolActivity& tool,
                              std::size_t tick,
                              const ConversationRenderOptions& options) {
    if (tool.subagents.empty()) {
        return emptyElement();
    }

    std::vector<Element> rows;
    rows.push_back(ftxui::text(tool.subagents.size() == 1 ? "Subagent" : "Subagents")
                   | ftxui::color(ColorYellowDark)
                   | ftxui::bold);
    for (const auto& subagent : tool.subagents) {
        rows.push_back(render_subagent_activity(subagent, tick, options));
    }
    return vbox(std::move(rows));
}

struct AssistantActivityState {
    bool has_executing_tools = false;
    bool has_completed_tools = false;
    bool show_thinking = false;
};

AssistantActivityState compute_assistant_activity_state(const UiMessage& msg) {
    AssistantActivityState state;
    for (const auto& tool : msg.tools) {
        // A pending call (awaiting approval or a running sibling) is tool
        // work too: the turn is not back to thinking while it waits.
        if (tool.status == ToolActivity::Status::Executing
            || tool.status == ToolActivity::Status::Pending) {
            state.has_executing_tools = true;
        } else if (tool.status == ToolActivity::Status::Succeeded ||
                   tool.status == ToolActivity::Status::Partial ||
                   tool.status == ToolActivity::Status::Failed) {
            state.has_completed_tools = true;
        }
        for (const auto& subagent : tool.subagents) {
            if (subagent.status == ToolActivity::Status::Executing) {
                state.has_executing_tools = true;
            } else if (subagent.status == ToolActivity::Status::Succeeded ||
                       subagent.status == ToolActivity::Status::Partial ||
                       subagent.status == ToolActivity::Status::Failed ||
                       subagent.status == ToolActivity::Status::Cancelled) {
                state.has_completed_tools = true;
            }
        }
    }

    state.show_thinking = msg.thinking ||
        (msg.pending && state.has_completed_tools && !state.has_executing_tools);
    return state;
}

Element render_tool_item(const ToolActivity& tool,
                         std::size_t index_in_message,
                         std::size_t tick,
                         const ConversationRenderOptions& options,
                         int terminal_width,
                         Color border_color,
                         bool is_first,
                         bool /*is_last*/) {
    // Parsed once and threaded through the header and the body: the header needs
    // a count and the body needs the rows, and both used to parse independently.
    const ToolResultView view = build_tool_result_view(tool);

    const bool expandable = tool_has_disclosure_body(tool);
    const auto disclosure_key = tool_disclosure_key(tool, index_in_message);
    // The default is a pure function of the tool so that the renderer and the
    // mouse handler agree without the renderer having to publish state.
    bool expanded = tool_disclosure_defaults_expanded(tool);
    if (options.system_disclosure_expanded != nullptr) {
        if (const auto it = options.system_disclosure_expanded->find(disclosure_key);
            it != options.system_disclosure_expanded->end()) {
            expanded = it->second;
        }
    }
    if (options.expand_tool_results) expanded = true;
    expanded = expanded && expandable;

    std::vector<Element> tool_elements;
    tool_elements.push_back(
        render_tool_header(tool, view, disclosure_key, tick, options, terminal_width,
                           border_color, is_first, expandable, expanded));

    if (!expanded) {
        return vbox(std::move(tool_elements));
    }

    std::vector<Element> body;
    const auto add_section = [&body](Element element) {
        if (!body.empty()) {
            body.push_back(separator() | ftxui::color(ColorTextMuted));
        }
        body.push_back(std::move(element));
    };

    if (tool.status == ToolActivity::Status::Executing && tool.progress.has_value()) {
        body.push_back(render_tool_progress(tool));
    }

    if (!tool.subagents.empty()) {
        add_section(render_subagent_group(tool, tick, options));
    }

    const bool raw_edit_result = edit_result_is_raw_json(tool, view);

    // File-modification tools report a bare acknowledgement; the diff already
    // says everything the acknowledgement would, so skip the redundant line.
    const bool diff_supersedes_summary =
        !tool.diff_preview.empty()
        && tool.status == ToolActivity::Status::Succeeded
        && (tool.result.summary == kDoneSummary || tool.result.summary.empty());

    // A failed/cancelled edit describes a proposed change, not one that landed.
    // Lead with the failure so the diff cannot be mistaken for applied work.
    const bool result_precedes_diff =
        !tool.result.empty()
        && !diff_supersedes_summary
        && !raw_edit_result
        && tool.status != ToolActivity::Status::Succeeded;
    if (result_precedes_diff) {
        add_section(render_tool_result(tool, view, options, terminal_width));
    }

    if (raw_edit_result) {
        add_section(render_raw_tool_result_disclosure(
            tool,
            view,
            tool_raw_result_disclosure_key(tool, index_in_message),
            options,
            terminal_width));
    }

    // The change is the primary result of an edit. Draw it before any ancillary
    // human-facing response text. Raw machine metadata has its own compact,
    // collapsed row immediately above the diff.
    if (!tool.diff_preview.empty()) {
        // Expanding is an explicit request to read the change, so the diff is
        // drawn in full; the budget only bounds how tall one card can get.
        // Ctrl+O ("show me everything") lifts even that.
        add_section(render_tool_diff_preview(
            tool.diff_preview,
            options.expand_tool_results ? 0 : options.tool_diff_expanded_max_lines));
    }

    if (!tool.result.empty()
        && !diff_supersedes_summary
        && !raw_edit_result
        && !result_precedes_diff) {
        add_section(render_tool_result(tool, view, options, terminal_width));
    }

    if (!body.empty()) {
        tool_elements.push_back(
            hbox({
                ftxui::text("   │ ") | ftxui::color(ColorYellowDark) | dim,
                vbox(std::move(body)) | xflex,
            }) | xflex);
    }

    return vbox(std::move(tool_elements));
}

Element render_tool_group_container(const UiMessage& msg,
                                    std::size_t tick,
                                    const ConversationRenderOptions& options,
                                    int terminal_width) {
    if (msg.tools.empty()) {
        return emptyElement();
    }
    
    const int content_width = terminal_width - 4;
    const Color border_color = ColorTextMuted;
    
    std::vector<Element> content_elements;
    
    for (std::size_t i = 0; i < msg.tools.size(); ++i) {
        const auto& tool = msg.tools[i];
        const bool is_first = (i == 0);
        const bool is_last = (i == msg.tools.size() - 1);

        content_elements.push_back(
            render_tool_item(tool, i, tick, options, content_width,
                             border_color, is_first, is_last));

        if (!is_last) {
            content_elements.push_back(separator() | ftxui::color(ColorTextMuted) | dim);
        }
    }
    
    Element content = vbox(std::move(content_elements));
    return content | UiBorder(border_color);
}

} // anonymous namespace

// ============================================================================
// Public API Implementation
// ============================================================================

auto local_time_str(std::chrono::system_clock::time_point time) -> std::string {
    const auto tt = std::chrono::system_clock::to_time_t(time);
    std::tm tm{};
#if defined(_WIN32)
    localtime_s(&tm, &tt);
#else
    localtime_r(&tt, &tm);
#endif
    return std::format("{:02d}:{:02d}:{:02d}", tm.tm_hour, tm.tm_min, tm.tm_sec);
}

auto current_time_str() -> std::string {
    return local_time_str(std::chrono::system_clock::now());
}

// ============================================================================
// Message Factory Functions
// ============================================================================

UiMessage make_user_message(std::string text, std::string timestamp) {
    UiMessage msg;
    msg.type = MessageType::User;
    msg.id = generate_message_id();
    msg.text = std::move(text);
    msg.timestamp = std::move(timestamp);
    return msg;
}

void stamp_user_turn_elapsed(std::vector<UiMessage>& messages,
                             std::string_view message_id,
                             std::string elapsed) {
    if (message_id.empty() || elapsed.empty()) {
        return;
    }
    for (auto& msg : messages) {
        if (msg.type == MessageType::User && msg.id == message_id) {
            msg.activity_elapsed = std::move(elapsed);
            return;
        }
    }
}

std::string assistant_section_key(std::string_view message_id, std::size_t index) {
    return std::format("{}:section:{}", message_id, index);
}

std::string turn_file_change_key(std::string_view message_id, std::string_view path) {
    return std::format("file-change:{}:{}", message_id, path);
}

std::string turn_file_change_group_key(std::string_view message_id) {
    return std::format("file-change-group:{}", message_id);
}

namespace {

constexpr std::string_view kFileChangeOpenPrefix = "file-change-open:";
constexpr std::string_view kFileChangeViewPrefix = "file-change-view:";

[[nodiscard]] constexpr std::string_view file_change_action_prefix(FileChangeAction action) {
    return action == FileChangeAction::view ? kFileChangeViewPrefix : kFileChangeOpenPrefix;
}

// Defined with the change box that renders it; a comparison repeats it.
[[nodiscard]] std::vector<std::string> turn_change_caveats(
    const core::changes::TurnChanges& changes);

/// Whether a change lies outside the project the session opened in.
[[nodiscard]] bool file_change_is_outside_project(const core::changes::FileChange& change) {
    // A path anchored at a filesystem root is one the tracker could not make
    // relative to the project, whether or not it names a drive.
    return std::filesystem::path(change.path).has_root_directory();
}

/// The disclosures that must stand open for a change to be on screen: its own
/// row, and the group box when the box keeps that row inside it.
[[nodiscard]] std::vector<std::string> turn_change_disclosure_keys(
    const UiMessage& message, const core::changes::FileChange& change) {
    std::vector<std::string> keys{turn_file_change_key(message.id, change.path)};
    if (file_change_is_outside_project(change)) {
        keys.push_back(turn_file_change_group_key(message.id));
    }
    return keys;
}

/// The disclosures that must stand open for a turn's changes to be on screen:
/// the row of every change that has a diff, plus the group box once when any
/// of those rows is kept inside it.
[[nodiscard]] std::vector<std::string> turn_change_disclosure_keys(const UiMessage& message) {
    std::vector<std::string> keys;
    keys.reserve(message.turn_changes.files.size() + 1);
    bool grouped = false;
    for (const auto& change : message.turn_changes.files) {
        if (change.diff.empty()) {
            continue;
        }
        keys.push_back(turn_file_change_key(message.id, change.path));
        grouped = grouped || file_change_is_outside_project(change);
    }
    if (grouped) {
        keys.push_back(turn_file_change_group_key(message.id));
    }
    return keys;
}

} // namespace

TurnChangeGroups group_turn_changes_by_project(const core::changes::TurnChanges& changes) {
    TurnChangeGroups groups;
    for (const auto& change : changes.files) {
        (file_change_is_outside_project(change) ? groups.outside : groups.project)
            .push_back(&change);
    }
    return groups;
}

std::string turn_file_change_open_key(std::string_view message_id,
                                      std::string_view path,
                                      FileChangeAction action) {
    return std::format("{}{}:{}", file_change_action_prefix(action), message_id, path);
}

bool is_turn_file_change_open_key(std::string_view key) {
    return key.starts_with(kFileChangeOpenPrefix) || key.starts_with(kFileChangeViewPrefix);
}

namespace {
constexpr std::string_view kUserMessageKeyPrefix = "user:";
} // namespace

std::string user_message_hitbox_key(std::string_view message_id) {
    return std::format("{}{}", kUserMessageKeyPrefix, message_id);
}

bool is_user_message_key(std::string_view key) {
    return key.starts_with(kUserMessageKeyPrefix);
}

std::string_view user_message_id_from_key(std::string_view key) {
    if (!is_user_message_key(key)) return {};
    key.remove_prefix(kUserMessageKeyPrefix.size());
    return key;
}

std::optional<TurnFileChangeRef> parse_turn_file_change_open_key(std::string_view key) {
    FileChangeAction action = FileChangeAction::compare;
    if (key.starts_with(kFileChangeViewPrefix)) {
        action = FileChangeAction::view;
    } else if (!key.starts_with(kFileChangeOpenPrefix)) {
        return std::nullopt;
    }
    key.remove_prefix(file_change_action_prefix(action).size());
    // A message id is hexadecimal, so the first separator ends it and whatever
    // follows is the path — colons and all.
    const auto separator = key.find(':');
    if (separator == std::string_view::npos || separator == 0 || separator + 1 >= key.size()) {
        return std::nullopt;
    }
    return TurnFileChangeRef{
        .message_id = std::string(key.substr(0, separator)),
        .path = std::string(key.substr(separator + 1)),
        .action = action,
    };
}

TurnWithChanges latest_turn_with_changes(const std::vector<UiMessage>& messages) {
    // A turn's changes sit on its last assistant message, after any steering
    // the user sent while it ran, so a user message after them opens a later
    // turn.
    bool superseded = false;
    for (std::size_t index = messages.size(); index-- > 0;) {
        const UiMessage& message = messages[index];
        if (!message.turn_changes.empty()) {
            return TurnWithChanges{.message = &message, .index = index, .superseded = superseded};
        }
        superseded = superseded || message.type == MessageType::User;
    }
    return {};
}

std::string comparison_omissions(const TurnComparison& comparison) {
    std::vector<std::string> gaps;
    if (comparison.undiffed > 0) {
        gaps.push_back(std::format(
            "{} changed file{} {} no diff (binary, too large or over the diff budget)",
            comparison.undiffed,
            comparison.undiffed == 1 ? "" : "s",
            comparison.undiffed == 1 ? "has" : "have"));
    }
    gaps.insert(gaps.end(), comparison.caveats.begin(), comparison.caveats.end());
    if (gaps.empty()) {
        return {};
    }

    std::string sentence = std::format(
        "The comparison is not the whole {}: ",
        comparison.whole_conversation ? "conversation" : "turn");
    sentence += join_with(gaps, "; ");
    sentence += ".";
    return sentence;
}

std::optional<TurnComparison> turn_comparison(const UiMessage& message) {
    const auto& changes = message.turn_changes;
    auto exported = core::changes::export_patch(changes);
    if (exported.empty()) {
        return std::nullopt;
    }

    TurnComparison comparison;
    comparison.patch = std::move(exported.patch);
    comparison.undiffed = exported.undiffed;
    comparison.caveats = turn_change_caveats(changes);
    comparison.turn_id = changes.id;
    comparison.annotations = changes.annotations;
    comparison.disclosure_keys = turn_change_disclosure_keys(message);
    return comparison;
}

std::optional<TurnComparison> turn_comparison(const UiMessage& message, std::string_view path) {
    for (const auto& change : message.turn_changes.files) {
        if (change.path != path) {
            continue;
        }
        auto exported = core::changes::export_patch(change);
        if (exported.empty()) {
            return std::nullopt;
        }
        TurnComparison comparison{
            .patch = std::move(exported.patch),
            .disclosure_keys = turn_change_disclosure_keys(message, change),
            .undiffed = exported.undiffed,
            .caveats = {},
            .turn_id = message.turn_changes.id,
        };
        std::ranges::copy_if(message.turn_changes.annotations, std::back_inserter(comparison.annotations),
            [&](const auto& annotation) {
                return annotation.path == change.path
                    || (!change.previous_path.empty() && annotation.path == change.previous_path);
            });
        return comparison;
    }
    return std::nullopt;
}

ConversationTurns conversation_turns(const std::vector<UiMessage>& messages) {
    ConversationTurns source;
    for (std::size_t index = 0; index < messages.size(); ++index) {
        const UiMessage& message = messages[index];
        if (message.turn_changes.empty() || message.turn_changes.reverted) {
            continue;
        }
        if (!source.first_index) {
            source.first_index = index;
        }
        source.turns.push_back(message.turn_changes);
        const auto keys = turn_change_disclosure_keys(message);
        source.disclosure_keys.insert(source.disclosure_keys.end(), keys.begin(), keys.end());
    }
    return source;
}

std::expected<TurnComparison, std::string> conversation_comparison(
    const ConversationTurns& source,
    const std::filesystem::path& workspace_root) {
    if (source.turns.empty()) {
        return std::unexpected(std::string(
            "No turn in this conversation has changed files yet."));
    }
    const auto net = core::changes::conversation_changes(source.turns, workspace_root);
    auto exported = core::changes::export_patch(net.changes);

    TurnComparison comparison{
        .patch = std::move(exported.patch),
        .disclosure_keys = source.disclosure_keys,
        .undiffed = exported.undiffed,
        .caveats = turn_change_caveats(net.changes),
        .whole_conversation = true,
        .turn_id = source.turns.back().id,
    };
    // Naming a couple of files says what kind of gap it is; naming every one
    // of a long conversation would bury the sentence.
    constexpr std::size_t kNamedGaps = 2;
    for (std::size_t i = 0; i < std::min(net.gaps.size(), kNamedGaps); ++i) {
        comparison.caveats.push_back(std::format("{} {}", net.gaps[i].path, net.gaps[i].reason));
    }
    if (net.gaps.size() > kNamedGaps) {
        const auto more = net.gaps.size() - kNamedGaps;
        comparison.caveats.push_back(std::format(
            "{} more file{} could not be compared", more, more == 1 ? "" : "s"));
    }

    if (comparison.patch.empty()) {
        if (!net.gaps.empty()) {
            return std::unexpected(std::format(
                "Nothing the conversation changed can be compared: {}.",
                join_with(comparison.caveats, "; ")));
        }
        return std::unexpected(std::string(net.changes.empty()
            ? "The conversation's changes cancel out: every file is back as it was."
            : "The conversation changed files, but none of them has a diff to show "
              "(binary, too large or over the diff budget)."));
    }
    return comparison;
}

std::string describe_revert(const core::changes::RevertResult& result) {
    // A revert is all or nothing, so the line says which: either the turn went
    // back, or the workspace was left exactly as it was and the reader is told
    // what stopped it. Naming a few files beats naming a count; naming every
    // file of a large turn beats reading.
    constexpr std::size_t kNamedFiles = 3;

    if (!result.refused.empty()) {
        constexpr std::size_t kNamedRefusals = 2;
        std::vector<std::string> reasons;
        for (std::size_t i = 0; i < std::min(result.refused.size(), kNamedRefusals); ++i) {
            reasons.push_back(std::format(
                "{} {}", result.refused[i].path, result.refused[i].reason));
        }
        std::string text = std::format(
            "Nothing was reverted: {}.", join_with(reasons, "; "));
        if (result.refused.size() > reasons.size()) {
            const auto more = result.refused.size() - reasons.size();
            text += std::format(" {} more file{} refused it.", more, more == 1 ? "" : "s");
        }
        return text;
    }

    const std::string restored = result.restored.size() <= kNamedFiles
        ? join_with(result.restored, ", ", " and ")
        : std::format("{} files", result.restored.size());
    if (result.error) {
        // Some files are back and the rest are not: the reader has to know
        // which, because the tree now matches neither state.
        return std::format("Reverted {}, then stopped: {}", restored, *result.error);
    }
    return std::format("Reverted {}.", restored);
}

std::string revert_omissions(const core::changes::TurnChanges& changes) {
    const auto caveats = turn_change_caveats(changes);
    if (caveats.empty()) {
        return {};
    }
    return std::format(
        "That turn's summary was incomplete, so this revert is too: {}.",
        join_with(caveats, "; "));
}

UiMessage make_shell_command_message(std::string command,
                                     std::string timestamp,
                                     bool pending) {
    UiMessage msg;
    msg.type = MessageType::ShellCommand;
    msg.id = generate_message_id();
    msg.text = std::move(command);
    msg.timestamp = std::move(timestamp);
    msg.pending = pending;
    msg.finalized = !pending;
    return msg;
}

UiMessage make_assistant_message(std::string text, std::string timestamp, bool pending) {
    UiMessage msg;
    msg.type = MessageType::Assistant;
    msg.id = generate_message_id();
    msg.text = std::move(text);
    msg.assistant_source_text = msg.text;
    msg.timestamp = std::move(timestamp);
    msg.pending = pending;
    // A message created in a non-pending state is already complete and must
    // never be reverted to pending by a late/out-of-band callback.
    msg.finalized = !pending;
    msg.thinking = pending;
    return msg;
}

UiMessage make_info_message(std::string text, std::optional<std::string> secondary_text) {
    UiMessage msg;
    msg.type = MessageType::Info;
    msg.id = generate_message_id();
    msg.text = std::move(text);
    if (secondary_text) {
        msg.secondary_text = std::move(*secondary_text);
    }
    msg.margin_top = 1;
    return msg;
}

UiMessage make_warning_message(std::string text) {
    UiMessage msg;
    msg.type = MessageType::Warning;
    msg.id = generate_message_id();
    msg.text = std::move(text);
    msg.margin_top = 1;
    return msg;
}

UiMessage make_error_message(std::string text) {
    UiMessage msg;
    msg.type = MessageType::Error;
    msg.id = generate_message_id();
    msg.text = std::move(text);
    msg.margin_top = 1;
    return msg;
}

UiMessage make_tool_group_message(std::vector<ToolActivity> tools,
                                   bool border_top,
                                   bool border_bottom) {
    UiMessage msg;
    msg.type = MessageType::ToolGroup;
    msg.id = generate_message_id();
    msg.tools = std::move(tools);
    msg.tool_group_border_top = border_top;
    msg.tool_group_border_bottom = border_bottom;
    return msg;
}

UiMessage make_review_message(ReviewProgressView review) {
    UiMessage msg;
    msg.type = MessageType::Review;
    msg.id = generate_message_id();
    msg.review = std::move(review);
    msg.margin_top = 1;
    return msg;
}

UiMessage make_system_message(std::string text) {
    UiMessage msg;
    msg.type = MessageType::System;
    msg.id = generate_message_id();
    msg.text = std::move(text);
    return msg;
}

UiMessage make_system_disclosure_message(std::string summary,
                                         std::string details) {
    UiMessage msg = make_system_message(std::move(summary));
    msg.disclosure_text = std::move(details);
    return msg;
}

void append_ui_message(std::vector<UiMessage>& messages, UiMessage message) {
    if (!messages.empty()) {
        auto& previous = messages.back();
        const bool same_system_summary =
            previous.type == MessageType::System
            && message.type == MessageType::System
            && previous.text == message.text;
        if (same_system_summary) {
            const std::size_t previous_count = std::max<std::size_t>(previous.repeat_count, 1);
            const std::size_t incoming_count = std::max<std::size_t>(message.repeat_count, 1);
            previous.repeat_count = previous_count + incoming_count;
            if (!message.secondary_text.empty()) {
                previous.secondary_text = std::move(message.secondary_text);
            }
            if (!message.disclosure_text.empty()) {
                // Keep the latest details for repeated events.
                previous.disclosure_text = std::move(message.disclosure_text);
            }
            return;
        }
    }

    message.repeat_count = std::max<std::size_t>(message.repeat_count, 1);
    messages.push_back(std::move(message));
}

ToolActivity make_tool_activity(std::string id,
                                 std::string name,
                                 std::string args,
                                 std::string description,
                                 bool build_diff_preview) {
    ToolActivity tool;
    tool.id = std::move(id);
    tool.name = std::move(name);
    tool.args = std::move(args);
    tool.description = std::move(description);
    if (build_diff_preview) {
        tool.diff_preview = build_tool_diff_preview(tool.name, tool.args);
    }
    tool.status = ToolActivity::Status::Pending;
    return tool;
}

namespace {

/// Replaces the speculative all-additions preview with the diff against the
/// bytes actually overwritten. When those bytes were capped or unreadable the
/// argument preview stays: a diff against a partial file would be wrong.
void refresh_write_file_diff(ToolActivity& tool, const simdjson::dom::object& result) {
    const std::string previous = core::utils::json::string_field(result, "previous_content");
    if (core::utils::json::bool_field(result, "previous_content_truncated", false)
        || previous.size() >= core::tools::detail::kMaxToolDiffInputBytes) {
        return;
    }

    std::string path = core::utils::json::string_field(result, "file_path");
    std::string content;
    simdjson::dom::parser parser;
    simdjson::dom::element document;
    if (parser.parse(tool.args).get(document) == simdjson::SUCCESS) {
        simdjson::dom::object args;
        if (document.get(args) == simdjson::SUCCESS) {
            if (path.empty()) {
                path = core::utils::json::string_field(args, "file_path");
            }
            if (const auto body = core::utils::json::first_string_field(args, {"content"})) {
                content = *body;
            }
        }
    }
    if (path.empty()) {
        return;
    }
    if (previous == content) {
        tool.diff_preview = {};
        return;
    }
    if (const auto diff = core::tools::detail::build_unified_diff(path, previous, content)) {
        if (auto preview = build_tool_diff_preview_from_unified_diff(*diff); !preview.empty()) {
            tool.diff_preview = std::move(preview);
        }
    }
}

/// Derives `tool.status` and `tool.result.summary` from a raw tool payload.
/// Deliberately collapses structured results down to the single string the
/// generic renderer shows; `apply_tool_result` preserves the original JSON for
/// the tools that need more than that.
void apply_tool_result_summary(ToolActivity& tool, std::string_view result_payload) {
    auto set_result_summary = [&](std::string summary) {
        tool.result.summary = std::move(summary);
        tool.result.truncated = has_output_truncation_marker(tool.result.summary);
    };

    simdjson::dom::parser parser;
    simdjson::dom::element document;
    if (parser.parse(result_payload).get(document) != simdjson::SUCCESS) {
        tool.status = ToolActivity::Status::Succeeded;
        set_result_summary(std::string(result_payload));
        return;
    }

    simdjson::dom::object object;
    if (document.get(object) != simdjson::SUCCESS) {
        tool.status = ToolActivity::Status::Succeeded;
        set_result_summary(std::string(result_payload));
        return;
    }

    if (const auto error = core::utils::json::first_string_field(object, {"error"})) {
        tool.status = ToolActivity::Status::Failed;
        set_result_summary(*error);
        return;
    }

    if (tool.name == "task" || tool.name == core::tools::names::kDelegateTask) {
        const auto status = core::utils::json::first_string_field(object, {"status"}).value_or("completed");
        tool.status = status == "partial" ? ToolActivity::Status::Partial
            : status == "failed" ? ToolActivity::Status::Failed
            : (status == "cancelled" || status == "paused") ? ToolActivity::Status::Cancelled
            : ToolActivity::Status::Succeeded;
        set_result_summary(core::utils::json::first_string_field(object, {"result", "output", "summary"})
            .value_or(std::string(result_payload)));
        return;
    }

    if (core::tools::names::is_terminal_tool(tool.name)) {
        if (const auto exit_code = core::utils::json::optional_int_field_clamped(object, "exit_code")) {
            tool.result.exit_code = *exit_code;
            tool.status = (*exit_code == 0)
                ? ToolActivity::Status::Succeeded
                : ToolActivity::Status::Failed;
        } else {
            tool.status = ToolActivity::Status::Succeeded;
        }

        if (const auto output = core::utils::json::first_string_field(object, {"output"})) {
            set_result_summary(*output);
            if (output->find("[INTERRUPTED:") != std::string::npos) {
                tool.status = ToolActivity::Status::Cancelled;
            }
        } else if (tool.result.exit_code.has_value()) {
            set_result_summary((*tool.result.exit_code == 0)
                ? "Command completed with no output."
                : std::format("Command exited with status {}.", *tool.result.exit_code));
        } else {
            set_result_summary("Done");
        }
        return;
    }

    // MCP servers answer with `result`.
    if (const auto output = core::utils::json::first_string_field(object, {"output", "result"})) {
        tool.status = ToolActivity::Status::Succeeded;
        set_result_summary(output->empty() ? std::string("Done") : *output);
        return;
    }

    // `extract` is what history kept of a page it cut down to the relevant parts.
    if (const auto content = core::utils::json::first_string_field(object, {"content", "extract"})) {
        tool.status = ToolActivity::Status::Succeeded;
        set_result_summary(content->empty() ? std::string("Done") : *content);
        return;
    }

    if (const auto matches = core::utils::json::first_string_field(object, {"matches"})) {
        tool.status = ToolActivity::Status::Succeeded;
        set_result_summary(matches->empty() ? "no matches" : *matches);
        return;
    }

    bool success = false;
    if (object["success"].get(success) == simdjson::SUCCESS) {
        tool.status = success ? ToolActivity::Status::Succeeded : ToolActivity::Status::Failed;
        // An excerpt's diff or previous content has a hole in it; the preview
        // built from the call's arguments stays instead.
        const bool whole = tool.result.omitted_chars == 0;
        if (success && whole
            && (core::tools::names::is_replace_tool(tool.name)
                || tool.name == core::tools::names::kSearchReplace)) {
            if (const auto diff = core::utils::json::first_string_field(object, {"diff"})) {
                auto preview = build_tool_diff_preview_from_unified_diff(*diff);
                if (!preview.empty()) {
                    tool.diff_preview = std::move(preview);
                }
            }
        }
        if (success && whole
            && core::tools::names::canonical_alias(tool.name) == core::tools::names::kWriteFile) {
            refresh_write_file_diff(tool, object);
        }
        set_result_summary(success ? "Done" : "Tool reported failure.");
        return;
    }

    tool.status = ToolActivity::Status::Succeeded;
    set_result_summary(std::string(result_payload));
}

} // namespace

void apply_tool_result(ToolActivity& tool, std::string_view result_payload) {
    tool.result.clear();
    // An oversized result reaches the transcript as the history's
    // head-and-tail envelope. Rebuilding the tool's own shape lets every
    // renderer below draw it as usual, with the gap marked.
    const auto excerpt =
        core::agent::tool_output_history::reassemble_truncated_output(result_payload);
    if (excerpt) {
        result_payload = excerpt->payload;
        tool.result.omitted_chars = excerpt->omitted_chars;
    }
    apply_tool_result_summary(tool, result_payload);

    // Structured renderers (grep, file/dir listings, web, plan, fetch) need
    // fields the summary drops. Retaining the payload only when the summary no
    // longer contains it keeps exactly one copy in transcript memory, and frees
    // those renderers from depending on which branch above happened to match.
    // Oversized payloads are skipped: the renderer degrades to plain text rather
    // than doubling the memory held by a long-lived transcript.
    if (tool_result_needs_raw_payload(tool.name)
        && tool.result.summary != result_payload
        && result_payload.size() <= kMaxRetainedRawPayloadBytes) {
        tool.result.raw_payload = std::string(result_payload);
    }
}

// ============================================================================
// Tool Disclosure
// ============================================================================

bool tool_has_disclosure_body(const ToolActivity& tool) {
    return !tool.result.empty()
        || !tool.diff_preview.empty()
        || !tool.subagents.empty()
        || tool.progress.has_value();
}

bool tool_disclosure_defaults_expanded(const ToolActivity& tool) {
    switch (tool.status) {
        case ToolActivity::Status::Failed:
        case ToolActivity::Status::Denied:
        case ToolActivity::Status::Cancelled:
        case ToolActivity::Status::Partial:
            // Anything that went wrong is worth reading without a click.
            return true;
        case ToolActivity::Status::Executing:
            // Live progress is only useful while it is still moving.
            return !tool.subagents.empty() || tool.progress.has_value();
        case ToolActivity::Status::Pending:
        case ToolActivity::Status::Succeeded:
            break;
    }
    // A pending or successful edit still shows its diff: it is the change the
    // user is being asked to trust, not incidental output. Long diffs are the
    // exception — auto-opening a 300-line rewrite buries every neighbouring
    // card, so those start collapsed and advertise their size in the header.
    return !tool.diff_preview.empty()
        && tool.diff_preview.total_line_count <= kToolDiffAutoExpandMaxLines;
}

std::string tool_disclosure_key(const ToolActivity& tool, std::size_t index_in_message) {
    if (!tool.id.empty()) {
        return "tool:" + tool.id;
    }
    return std::format("tool:{}:{}:{}", index_in_message, tool.name, tool.description);
}

std::string tool_raw_result_disclosure_key(const ToolActivity& tool,
                                           std::size_t index_in_message) {
    return tool_disclosure_key(tool, index_in_message) + ":raw-result";
}

// ============================================================================
// Rendering Functions
// ============================================================================

Element render_user_message(const UiMessage& msg, const ConversationRenderOptions& options) {
    const std::string_view timestamp = options.show_timestamps
        ? std::string_view{msg.timestamp}
        : std::string_view{};
    const bool editing = !options.editing_user_message_id.empty()
        && msg.id == options.editing_user_message_id;
    Element bubble = user_message_bubble(
        display_text(msg.text), timestamp, msg.activity_elapsed, editing);
    if (options.system_disclosure_hitboxes != nullptr) {
        bubble = std::move(bubble)
            | reflect((*options.system_disclosure_hitboxes)[user_message_hitbox_key(msg.id)]);
    }
    return vbox({
        std::move(bubble),
        ftxui::text("")
    });
}

Element render_shell_command_message(const UiMessage& msg,
                                     std::size_t tick,
                                     const ConversationRenderOptions& options) {
    std::vector<Element> rows;
    if (options.show_timestamps && !msg.timestamp.empty()) {
        rows.push_back(
            hbox({ filler(), ftxui::text(msg.timestamp) | ftxui::color(ColorTextMuted) }));
    }

    rows.push_back(
        hbox({
            ftxui::text("$ ") | ftxui::color(ColorYellowBright) | ftxui::bold,
            paragraph(display_text(msg.text)) | ftxui::color(ColorText) | xflex,
        }));

    const ftxui::Color output_color = msg.stopped
        ? static_cast<ftxui::Color>(ColorToolFail)
        : ColorTextSecondary;
    const ftxui::Color border_color = msg.stopped
        ? graphic(ColorToolFail)
        : graphic(ColorYellowDark);

    if (msg.pending) {
        Element label = options.show_spinner
            ? pulse_text("Running", tick, options)
            : ftxui::text("Running...");
        rows.push_back(
            hbox({
                ftxui::text("  "),
                std::move(label) | ftxui::color(ColorYellowDark) | dim,
            }));
    } else if (!msg.secondary_text.empty()) {
        rows.push_back(
            hbox({
                ftxui::text("  "),
                render_text_lines_preserving_newlines(
                    msg.secondary_text,
                    output_color)
                    | xflex,
            }));
    } else {
        rows.push_back(
            hbox({
                ftxui::text("  "),
                ftxui::text("Command completed with no output.")
                    | ftxui::color(ColorTextMuted)
                    | dim,
            }));
    }

    return vbox(std::move(rows)) | UiBorder(border_color);
}

namespace {

// Sub-key under which an assistant message's activity-box expand state and
// hitbox are tracked. Distinct from the message id so a card can carry both an
// activity box and other disclosures without collisions.
[[nodiscard]] std::string reasoning_disclosure_key(std::string_view message_id) {
    return std::string(message_id) + ":reasoning";
}

// Present-continuous verb for the live phase ("Thinking" / "Analyzing").
[[nodiscard]] std::string_view activity_present_label(UiMessage::ActivityKind kind) {
    return kind == UiMessage::ActivityKind::Analyzing ? "Analyzing" : "Thinking";
}

// Past-tense verb for the finished trace ("Thought" / "Analyzed").
[[nodiscard]] std::string_view activity_past_label(UiMessage::ActivityKind kind) {
    return kind == UiMessage::ActivityKind::Analyzing ? "Analyzed" : "Thought";
}

// A reasoning disclosure only exists when there is actual provider-supplied
// reasoning content to reveal.
[[nodiscard]] bool activity_is_expandable(const UiMessage& msg) {
    return !msg.reasoning_text.empty();
}

// Generic activity is represented by the neutral working indicator. The
// lightbulb disclosure is reserved exclusively for real reasoning content.
[[nodiscard]] bool has_activity_disclosure(const UiMessage& msg,
                                           const ConversationRenderOptions& options) {
    if (!options.show_reasoning) {
        return false;
    }
    return !msg.reasoning_text.empty();
}

// The collapsed details that follow a section, e.g. a review comment's
// "Why this was flagged". The header is the click target.
[[nodiscard]] Element render_section_details(const core::llm::DisplaySection& section,
                                             const std::string& key,
                                             const ConversationRenderOptions& options) {
    bool expanded = options.expand_system_details;
    if (options.system_disclosure_expanded != nullptr) {
        if (const auto it = options.system_disclosure_expanded->find(key);
            it != options.system_disclosure_expanded->end()) {
            expanded = expanded || it->second;
        }
    }

    Element header = hbox({
        ftxui::text("  "),
        ftxui::text(expanded ? "▼ " : "▶ ")
            | ftxui::color(ColorYellowDark),
        ftxui::text(section.details_summary)
            | ftxui::color(ColorYellowDark)
            | dim,
    });
    if (options.system_disclosure_hitboxes != nullptr) {
        auto& box = (*options.system_disclosure_hitboxes)[key];
        header = std::move(header) | reflect(box);
    }

    std::vector<Element> rows;
    rows.push_back(std::move(header));
    if (expanded) {
        // A separator in an hbox spans the row's full height, so the rule
        // runs down the whole of the details rather than their first line.
        rows.push_back(hbox({
            ftxui::text("  "),
            ftxui::separatorLight() | ftxui::color(ColorTextMuted) | dim,
            ftxui::text(" "),
            render_linked_markdown(section.details_markdown, ColorTextSecondary, options, key) | xflex,
        }) | xflex);
    }
    return vbox(std::move(rows)) | xflex;
}

// An assistant message laid out in sections: each one's markdown, then its
// details directly beneath it so the toggle reads as part of that section.
[[nodiscard]] Element render_assistant_sections(const UiMessage& msg,
                                                const ConversationRenderOptions& options) {
    std::vector<Element> rows;
    for (std::size_t index = 0; index < msg.sections.size(); ++index) {
        const auto& section = msg.sections[index];
        if (section.markdown.empty() && !section.has_details()) continue;
        if (!rows.empty()) rows.push_back(ftxui::text(""));
        if (!section.markdown.empty()) {
            rows.push_back(render_linked_markdown(section.markdown, ColorText, options,
                                                  assistant_section_key(msg.id, index)));
        }
        if (section.has_details()) {
            rows.push_back(render_section_details(
                section, assistant_section_key(msg.id, index), options));
        }
    }
    return vbox(std::move(rows)) | xflex;
}

// Renders the provider-supplied reasoning disclosure for an assistant turn.
//
// States, one code path:
//   * Live: a collapsed disclosure with a pulsing "Thinking…" header + timer.
//   * Finished with text: collapsed "▶ Thought for Ns", expandable via click or
//     Ctrl+O to reveal the chain of thought.
//
// Reuses the existing system-disclosure state map + hitbox machinery (keyed by
// reasoning_disclosure_key) so toggle persistence, cache invalidation and mouse
// handling all come for free.
[[nodiscard]] Element render_reasoning_disclosure(
    const UiMessage& msg,
    std::size_t tick,
    const ConversationRenderOptions& options) {
    const std::string key = reasoning_disclosure_key(msg.id);
    const bool expandable = activity_is_expandable(msg);
    // The disclosure is live while the turn is still running; its header
    // animates and shows the present-tense label.
    const bool is_live = msg.pending && !msg.finalized;
    bool expanded = options.expand_system_details;
    if (options.system_disclosure_expanded != nullptr) {
        if (const auto it = options.system_disclosure_expanded->find(key);
            it != options.system_disclosure_expanded->end()) {
            expanded = expanded || it->second;
        }
    }
    expanded = expanded && expandable;

    std::vector<Element> lines;

    // --- Summary / header line -------------------------------------------------
    Elements header;
    // The lightbulb is reserved for genuine provider reasoning. While the
    // disclosure is live it gently breathes; once finished it is static.
    header.push_back(is_live
        ? render_live_lightbulb_prefix(options, tick)
        : render_lightbulb_prefix(true));
    // A disclosure always has content, so it always gets an interactive chevron.
    if (expandable) {
        header.push_back(
            ftxui::text(expanded ? "▼ " : "▶ ") | ftxui::color(ColorYellowDark));
    }

    if (is_live) {
        const std::string present(activity_present_label(msg.reasoning_kind));
        header.push_back(
            (options.show_spinner ? pulse_text(present, tick, options)
                                  : ftxui::text(present + "..."))
            | ftxui::color(ColorYellowDark) | dim);
        if (options.activity_elapsed) {
            const auto elapsed = options.activity_elapsed;
            const auto message_id = msg.id;
            header.push_back(
                live_text([elapsed, message_id]() {
                    const auto value = elapsed(message_id);
                    return value.empty() ? std::string{} : std::format(" ({})", value);
                })
                | ftxui::color(ColorTextMuted) | dim);
        } else if (!msg.activity_elapsed.empty()) {
            header.push_back(
                ftxui::text(std::format(" ({})", msg.activity_elapsed))
                | ftxui::color(ColorTextMuted) | dim);
        }
    } else {
        const std::string past(activity_past_label(msg.reasoning_kind));
        std::string summary = msg.reasoning_elapsed.empty() ? past : std::format("{} for {}", past, msg.reasoning_elapsed);
        header.push_back(ftxui::text(std::move(summary)) | ftxui::color(ColorYellowDark) | dim);
    }

    Element header_el = hbox(std::move(header));
    // Register a click hitbox for the disclosure header.
    if (expandable && options.system_disclosure_hitboxes != nullptr) {
        auto& box = (*options.system_disclosure_hitboxes)[key];
        header_el = std::move(header_el) | reflect(box);
    }
    lines.push_back(std::move(header_el));

    // --- Body ------------------------------------------------------------------
    if (expanded) {
        // While streaming, clamp to the tail so the box does not grow without
        // bound; when finished/expanded, show the full text.
        std::string body = display_text(msg.reasoning_text);
        if (msg.reasoning_active
            && options.reasoning_stream_preview_max_lines > 0) {
            const auto all = split_lines(body);
            if (all.size() > options.reasoning_stream_preview_max_lines) {
                const std::size_t start =
                    all.size() - options.reasoning_stream_preview_max_lines;
                std::string clamped;
                for (std::size_t i = start; i < all.size(); ++i) {
                    if (!clamped.empty()) {
                        clamped.push_back('\n');
                    }
                    clamped += all[i];
                }
                body = std::move(clamped);
            }
        }
        for (const auto& line : split_lines(body)) {
            if (line.empty()) {
                lines.push_back(ftxui::text(""));
                continue;
            }
            lines.push_back(
                hbox({
                    ftxui::text("  "),
                    paragraph(line) | ftxui::color(ColorTextMuted) | dim | xflex,
                }) | xflex);
        }
    }

    return vbox(std::move(lines));
}

/// Names what made a summary incomplete: at most three tools, joined as
/// "a, b or c". Naming them is what makes the warning weighable — a
/// verification build leaves artifacts, a shell command may have edited
/// source — and a line long enough to scan is a line a reader skips.
[[nodiscard]] std::string unscoped_sources(const std::vector<std::string>& tools) {
    if (tools.empty()) {
        // A summary recorded before tools were named still knows it falls short.
        return "shell, scripts or MCP tools";
    }
    constexpr std::size_t kNamed = 3;
    const std::size_t shown = std::min(tools.size(), kNamed);
    std::string text;
    for (std::size_t i = 0; i < shown; ++i) {
        if (i > 0) {
            text += i + 1 == shown ? " or " : ", ";
        }
        text += tools[i];
    }
    if (tools.size() > shown) {
        text += std::format(" and {} more", tools.size() - shown);
    }
    return text;
}

/// What a summary must say about itself when it fell short of the whole truth.
/// Each line names one specific gap; a summary that knows its limits states
/// them instead of letting a short list read as a complete one.
[[nodiscard]] std::vector<std::string> turn_change_caveats(
    const core::changes::TurnChanges& changes) {
    std::vector<std::string> caveats;
    if (changes.ambiguous_ownership)
        caveats.emplace_back("concurrent work may be included; automatic revert is unavailable");
    if (changes.partial_enumeration) {
        caveats.emplace_back("some changes may not be listed (more files than a turn tracks)");
    }
    if (changes.unscoped_mutations) {
        if (changes.workspace_observed) {
            caveats.emplace_back("writes outside the observed workspace or to excluded paths are not listed");
            return caveats;
        }
        // Files the turn already knew about were reconciled after such a tool
        // ran, so their diffs are sound; only new paths are undiscoverable.
        caveats.emplace_back(std::format(
            "files created by {} are not listed", unscoped_sources(changes.unscoped_tools)));
    }
    return caveats;
}

/// The columns at the end of a file-change row.
///
/// Every row of the box draws the same columns, so the kind letter, the
/// counts and the comparer affordance line up down the list instead of
/// drifting sideways with each row's own numbers. A row without a count in a
/// column leaves that column blank rather than showing a zero.
struct FileChangeColumns {
    std::size_t added = 0;    ///< Width of the "+N" column.
    std::size_t deleted = 0;  ///< Width of the "-N" column.
    bool view = false;        ///< Whether the document affordance column is drawn.
    bool arrow = false;       ///< Whether the comparer affordance column is drawn.

    /// Whether the box has a count to draw, so the columns exist at all.
    [[nodiscard]] bool has_counts() const { return added > 0 || deleted > 0; }
};

/// The width of a signed count, e.g. "+20" is three cells wide.
[[nodiscard]] std::size_t count_token_width(std::size_t count) {
    return std::format("+{}", count).size();
}

/// The width of the kind letter and the spaces around it: "  M  ".
constexpr std::size_t kFileChangeKindColumn = 5;

/// The width of an affordance column: two spaces and the glyph.
constexpr std::size_t kFileChangeArrowColumn = 3;

/// What a set of changes adds up to.
struct ChangeTotals {
    std::size_t added = 0;
    std::size_t deleted = 0;

    /// Whether the set has a count to show at all.
    [[nodiscard]] bool has_counts() const { return added > 0 || deleted > 0; }
};

/// The counts of a set of changes, the rows the box draws and the ones it
/// leaves out alike: a list too long to draw still has a size to state.
[[nodiscard]] ChangeTotals sum_changes(std::span<const core::changes::FileChange* const> files) {
    ChangeTotals totals;
    for (const auto* change : files) {
        totals.added += change->added;
        totals.deleted += change->deleted;
    }
    return totals;
}

[[nodiscard]] constexpr ChangeTotals operator+(ChangeTotals lhs, const ChangeTotals& rhs) {
    return {.added = lhs.added + rhs.added, .deleted = lhs.deleted + rhs.deleted};
}

/// A list of changes and the rows the box draws from it: capped so a long
/// list does not bury the answer under it, the rest counted as unlisted.
struct ChangeList {
    std::span<const core::changes::FileChange* const> files;
    std::size_t shown = 0;

    [[nodiscard]] std::span<const core::changes::FileChange* const> rows() const {
        return files.first(shown);
    }
    [[nodiscard]] std::size_t unlisted() const { return files.size() - shown; }
};

[[nodiscard]] ChangeList list_changes(std::span<const core::changes::FileChange* const> files) {
    return {.files = files, .shown = std::min(files.size(), kMaxRenderedFileChanges)};
}

/// Whether a row offers to compare its change: only a change with a diff has
/// anything to compare.
[[nodiscard]] bool offers_comparison(const core::changes::FileChange& change,
                                     const ConversationRenderOptions& options) {
    return options.show_diff_comparer_affordance
        && options.system_disclosure_hitboxes != nullptr
        && !change.diff.empty();
}

/// Whether a row offers to show its file: a deleted file is gone.
[[nodiscard]] bool offers_document(const core::changes::FileChange& change,
                                   const ConversationRenderOptions& options) {
    return options.show_document_affordance
        && options.system_disclosure_hitboxes != nullptr
        && change.kind != core::changes::FileChangeKind::Deleted;
}

/// The columns shared by the rows the box draws.
///
/// The summary's totals belong to the same table, so they widen the count
/// columns and the numbers of the rows below line up under them.
[[nodiscard]] FileChangeColumns file_change_columns(
    std::span<const core::changes::FileChange* const> rows,
    const ChangeTotals& totals,
    const ConversationRenderOptions& options) {
    FileChangeColumns columns;
    // The totals are the sum of the rows, so no row has a wider count.
    if (totals.added > 0) {
        columns.added = count_token_width(totals.added);
    }
    if (totals.deleted > 0) {
        columns.deleted = count_token_width(totals.deleted);
    }
    for (const auto* change : rows) {
        columns.view = columns.view || offers_document(*change, options);
        columns.arrow = columns.arrow || offers_comparison(*change, options);
    }
    return columns;
}

/// The room the affordance columns of the rows take, so a line that carries
/// none of them still ends where the rows do.
[[nodiscard]] std::size_t affordance_columns_width(const FileChangeColumns& columns) {
    return ((columns.view ? 1 : 0) + (columns.arrow ? 1 : 0)) * kFileChangeArrowColumn;
}

[[nodiscard]] Element render_affordance_columns(const FileChangeColumns& columns) {
    return ftxui::text(std::string(affordance_columns_width(columns), ' '));
}

/// A count in a fixed-width column.
///
/// The sign is the first cell of the column, so the "+" of every added count
/// and the "-" of every deleted one stand in the same column, in the rows and
/// in the summary above them. The number follows its sign and the rest of
/// the column stays empty.
[[nodiscard]] Element render_count_field(std::size_t count,
                                        std::size_t width,
                                        char sign,
                                        Color color) {
    if (width == 0) {
        return ftxui::text("");
    }
    if (count == 0) {
        return ftxui::text(std::string(width, ' '));
    }
    const auto token = std::format("{}{}", sign, count);
    Elements field;
    field.push_back(ftxui::text(token) | ftxui::color(color));
    if (token.size() < width) {
        field.push_back(ftxui::text(std::string(width - token.size(), ' ')));
    }
    return hbox(std::move(field));
}

/// The counts of a row, in the columns the whole box shares.
///
/// A row without a count in a column leaves that column blank, so the rows
/// that have one keep their numbers in the same place.
[[nodiscard]] Element render_change_counts(std::size_t added,
                                           std::size_t deleted,
                                           const FileChangeColumns& columns) {
    Elements counts;
    if (columns.added > 0) {
        counts.push_back(render_count_field(added, columns.added, '+', ColorDiffAdd));
    }
    if (columns.deleted > 0) {
        if (columns.added > 0) counts.push_back(ftxui::text(" "));
        counts.push_back(render_count_field(deleted, columns.deleted, '-', ColorDiffDelete));
    }
    return hbox(std::move(counts));
}

[[nodiscard]] Element render_file_change_kind(core::changes::FileChangeKind kind) {
    using core::changes::FileChangeKind;
    switch (kind) {
        case FileChangeKind::Added:
            return ftxui::text("A") | ftxui::color(ColorDiffAdd) | ftxui::bold;
        case FileChangeKind::Modified:
            return ftxui::text("M") | ftxui::color(ColorYellowDark) | ftxui::bold;
        case FileChangeKind::Deleted:
            return ftxui::text("D") | ftxui::color(ColorDiffDelete) | ftxui::bold;
        case FileChangeKind::Renamed:
            return ftxui::text("R") | ftxui::color(ColorDiffHunk) | ftxui::bold;
    }
    return ftxui::text("M") | ftxui::color(ColorYellowDark) | ftxui::bold;
}

[[nodiscard]] std::string file_change_note(const core::changes::FileChange& change) {
    using core::changes::FileChangeContent;
    using core::changes::FileChangeKind;
    std::string note;
    if (change.kind == FileChangeKind::Renamed) {
        note = "from " + change.previous_path;
    }
    const std::string_view detail =
        change.content == FileChangeContent::Binary      ? "binary"
        : change.content == FileChangeContent::TooLarge  ? "too large to diff"
        : change.content == FileChangeContent::BudgetSpent ? "diff omitted"
                                                        : "";
    if (!detail.empty()) {
        note += note.empty() ? "" : ", ";
        note += detail;
    }
    return note;
}

[[nodiscard]] std::string file_change_kind_summary(
    const std::vector<core::changes::FileChange>& files) {
    using core::changes::FileChangeKind;
    std::size_t added = 0;
    std::size_t modified = 0;
    std::size_t deleted = 0;
    std::size_t renamed = 0;
    for (const auto& change : files) {
        switch (change.kind) {
            case FileChangeKind::Added:    ++added; break;
            case FileChangeKind::Modified: ++modified; break;
            case FileChangeKind::Deleted:  ++deleted; break;
            case FileChangeKind::Renamed:  ++renamed; break;
        }
    }
    std::vector<std::string> parts;
    if (added > 0) parts.push_back(std::format("{} added", added));
    if (modified > 0) parts.push_back(std::format("{} modified", modified));
    if (deleted > 0) parts.push_back(std::format("{} deleted", deleted));
    if (renamed > 0) parts.push_back(std::format("{} renamed", renamed));
    std::string summary;
    for (std::size_t i = 0; i < parts.size(); ++i) {
        if (i > 0) summary += " · ";
        summary += parts[i];
    }
    return summary;
}

/// Whether the disclosure @p key stands open: the reader opened it, or the
/// whole transcript is expanded.
[[nodiscard]] bool disclosure_is_open(const ConversationRenderOptions& options,
                                      const std::string& key) {
    if (options.expand_system_details) {
        return true;
    }
    if (options.system_disclosure_expanded == nullptr) {
        return false;
    }
    const auto it = options.system_disclosure_expanded->find(key);
    return it != options.system_disclosure_expanded->end() && it->second;
}

// One disclosure per changed file: the header names the file and its line
// counts; opening it shows the turn's net diff for that file.
[[nodiscard]] Element render_file_change(const UiMessage& msg,
                                         const core::changes::FileChange& change,
                                         const ConversationRenderOptions& options,
                                         const FileChangeColumns& columns) {
    const std::string key = turn_file_change_key(msg.id, change.path);
    const bool expandable = !change.diff.empty();
    const bool expanded = expandable && disclosure_is_open(options, key);

    Elements header;
    header.push_back(ftxui::text(expandable ? (expanded ? "▼ " : "▶ ") : "• ")
                     | ftxui::color(ColorYellowDark));
    header.push_back(
        // A path that has to be shortened keeps its tail: the name of the
        // file is what tells two of them apart.
        elided_path_text(change.path) | ftxui::color(ColorTextSecondary) | ftxui::xflex_shrink);
    if (const auto note = file_change_note(change); !note.empty()) {
        header.push_back(elided_text("  " + note)
                         | ftxui::color(ColorTextMuted) | dim | ftxui::xflex_shrink);
    }
    header.push_back(ftxui::filler());
    header.push_back(ftxui::text("  "));
    header.push_back(render_file_change_kind(change.kind));
    // The counts sit in columns shared by every row of the box, so the kind
    // letter, the numbers and the affordance line up down the list. A row
    // without a count leaves its column blank instead of shifting the ones
    // below it.
    if (columns.has_counts()) {
        header.push_back(ftxui::text("  "));
        header.push_back(render_change_counts(change.added, change.deleted, columns));
    }
    // Each affordance carries its own hitbox, so it is reflected before it
    // joins the row: the row's own box covers the whole line, these cells
    // included. Only a glyph is a target; the gap before it still toggles the
    // row. A row without an affordance keeps its column blank, so the counts
    // beside it stay aligned.
    const auto push_affordance = [&](bool column, bool offered, std::string_view glyph,
                                     FileChangeAction action) {
        if (!column) return;
        header.push_back(ftxui::text("  "));
        if (!offered) {
            header.push_back(ftxui::text(" "));
            return;
        }
        header.push_back(
            (ftxui::text(std::string(glyph)) | ftxui::color(ColorTextSecondary))
            | reflect((*options.system_disclosure_hitboxes)[
                turn_file_change_open_key(msg.id, change.path, action)]));
    };
    push_affordance(columns.view, offers_document(change, options), "\u2261",
                    FileChangeAction::view);
    push_affordance(columns.arrow, offers_comparison(change, options), "\u2197",
                    FileChangeAction::compare);
    Element header_el = hbox(std::move(header));
    if (expandable && options.system_disclosure_hitboxes != nullptr) {
        header_el = std::move(header_el) | reflect((*options.system_disclosure_hitboxes)[key]);
    }
    if (!expanded) {
        return header_el;
    }
    auto preview = build_tool_diff_preview_from_unified_diff(change.diff);
    preview.title.clear();  // The row already names the file.
    return vbox({
        std::move(header_el),
        render_tool_diff_preview(preview, options.tool_diff_expanded_max_lines),
    });
}

/// The row that says how many changes of a list the box leaves out.
[[nodiscard]] Element render_unlisted_changes(std::size_t unlisted) {
    return ftxui::text(std::format("… {} more not listed", unlisted))
        | ftxui::color(ColorTextMuted) | dim;
}

/// The label set into the top edge of the group box: what it holds and how
/// much. Its counts end where the counts of the rows below end, so the label
/// reads as the header of the table it holds, and opening the box moves
/// nothing that was already read.
[[nodiscard]] Element render_outside_project_title(const ChangeList& changes,
                                                   bool expanded,
                                                   const FileChangeColumns& columns) {
    const std::size_t count = changes.files.size();
    Elements legend{
        ftxui::text(" "),
        ftxui::text(expanded ? "▼ " : "▶ ") | ftxui::color(ColorYellowDark),
        elided_text(std::format("{} {} outside this project", count, count == 1 ? "file" : "files"))
            | ftxui::color(ColorTextSecondary) | ftxui::xflex_shrink,
        ftxui::text(" "),
        // The frame is drawn under the label and nothing is drawn here, so
        // the edge of the box runs on between the label and the counts.
        ftxui::filler(),
    };
    const ChangeTotals totals = sum_changes(changes.files);
    if (totals.has_counts()) {
        // A group with no count in a direction leaves that column blank, as
        // its rows do, and the frame keeps running under the columns that
        // hold no glyph of the label.
        std::string edge;
        for (std::size_t i = 0; i < affordance_columns_width(columns); ++i) {
            edge += "\u2500";
        }
        legend.push_back(ftxui::text(" "));
        legend.push_back(render_change_counts(totals.added, totals.deleted, columns));
        legend.push_back(ftxui::text(" "));
        legend.push_back(ftxui::text(std::move(edge)));
    }
    return hbox(std::move(legend));
}

/// What the group box holds: its files, each behind a disclosure of its own,
/// and the count of the ones it leaves out. The rows keep a cell clear of
/// the frame on either side, and the label's counts end at that same cell:
/// the numbers of the group line up with the numbers of the files it holds.
[[nodiscard]] Element render_outside_project_rows(const UiMessage& msg,
                                                  const ChangeList& changes,
                                                  const ConversationRenderOptions& options,
                                                  const FileChangeColumns& columns) {
    Elements rows;
    for (const auto* change : changes.rows()) {
        rows.push_back(render_file_change(msg, *change, options, columns));
    }
    if (changes.unlisted() > 0) {
        rows.push_back(render_unlisted_changes(changes.unlisted()));
    }
    return hbox({
        ftxui::text(" "),
        vbox(std::move(rows)) | ftxui::xflex,
        ftxui::text(" "),
    });
}

// What the turn changed outside the project it ran in: another loaded
// project, or a path that belongs to none. It is a group box of its own —
// a frame with its label set into the top edge — because a row that named
// files would be read as one more changed file. It stays closed until the
// reader asks for it; its counts ride on the label, so a closed box still
// says how much it holds.
[[nodiscard]] Element render_outside_project_changes(
    const UiMessage& msg,
    const ChangeList& changes,
    const ConversationRenderOptions& options,
    const FileChangeColumns& columns) {
    const std::string key = turn_file_change_group_key(msg.id);
    const bool expanded = disclosure_is_open(options, key);

    Element title = render_outside_project_title(changes, expanded, columns);
    if (options.system_disclosure_hitboxes != nullptr) {
        // The whole top edge is the target, the label and the line around it
        // alike, so the box is as easy to open as the row it replaces.
        title = std::move(title) | reflect((*options.system_disclosure_hitboxes)[key]);
    }

    // Closed, the frame holds nothing: two edges and the label between them.
    Element content = vbox(Elements{});
    if (expanded) {
        content = render_outside_project_rows(msg, changes, options, columns);
    }
    // The frame takes the ink of the box it sits in; painting it under the
    // content leaves every row inside with its own colours.
    return UiWindow(std::move(title), std::move(content)) | ftxui::color(graphic(ColorTextMuted));
}

// The turn's file changes, pinned below its final answer. The box lists what
// the turn changed in the project it ran in; what it changed elsewhere waits
// in a closed group box of its own, so a turn that touched several trees
// does not bury the answer under rows of the other ones. A summary states
// what it could not establish rather than letting a short list read as a
// complete one.
[[nodiscard]] Element render_turn_file_changes(const UiMessage& msg,
                                               const ConversationRenderOptions& options) {
    const auto& changes = msg.turn_changes;
    const auto groups = group_turn_changes_by_project(changes);
    // The summary states the size of the whole turn, the files the group box
    // holds included.
    const ChangeTotals totals = sum_changes(groups.project) + sum_changes(groups.outside);
    const ChangeList project = list_changes(groups.project);
    const ChangeList outside = list_changes(groups.outside);
    // Every row the box can draw shares the columns, the ones behind the
    // closed group included: opening it must not move what is already read.
    const auto project_rows = project.rows();
    const auto outside_rows = outside.rows();
    std::vector<const core::changes::FileChange*> drawn(project_rows.begin(), project_rows.end());
    drawn.insert(drawn.end(), outside_rows.begin(), outside_rows.end());
    const auto columns = file_change_columns(drawn, totals, options);
    const std::size_t count = changes.files.size();
    Elements summary{
        ftxui::text(std::format("{} {} changed", count, count == 1 ? "file" : "files"))
            | ftxui::color(ColorTextSecondary) | ftxui::bold,
    };
    if (const auto breakdown = file_change_kind_summary(changes.files); !breakdown.empty()) {
        summary.push_back(elided_text("  " + breakdown)
                          | ftxui::color(ColorTextMuted) | dim | ftxui::xflex_shrink);
    }
    if (changes.reverted) {
        // The summary is still what the turn did; this says the workspace is
        // no longer what it left behind.
        summary.push_back(ftxui::text("  "));
        summary.push_back(ftxui::text("\u21b6 undone")
                          | ftxui::color(ColorTextMuted) | dim);
    }
    if (columns.has_counts()) {
        // The totals sit in the same columns as the numbers of the rows
        // below, so the box reads as one table: the totals line up over the
        // counts they are the sum of.
        summary.push_back(ftxui::filler());
        summary.push_back(ftxui::text(std::string(kFileChangeKindColumn, ' ')));
        summary.push_back(render_change_counts(totals.added, totals.deleted, columns));
        summary.push_back(render_affordance_columns(columns));
    }

    Elements rows{hbox(std::move(summary))};
    for (const auto* change : project_rows) {
        rows.push_back(render_file_change(msg, *change, options, columns));
    }
    if (project.unlisted() > 0) {
        rows.push_back(render_unlisted_changes(project.unlisted()));
    }
    if (!outside.files.empty()) {
        rows.push_back(render_outside_project_changes(msg, outside, options, columns));
    }
    for (const auto& caveat : turn_change_caveats(changes)) {
        rows.push_back(hbox({
            ftxui::text("⚠ ") | ftxui::color(ColorYellowDark),
            ftxui::text(caveat) | ftxui::color(ColorTextMuted) | dim,
        }));
    }
    return vbox(std::move(rows)) | UiBorder(ColorTextMuted);
}

} // namespace

Element render_assistant_message(const UiMessage& msg,
                                 std::size_t tick,
                                 const ConversationRenderOptions& options) {
    std::vector<Element> elements;
    const auto activity = compute_assistant_activity_state(msg);

    // Show waiting state when empty and not thinking
    if (msg.text.empty() && msg.tools.empty() && !msg.thinking) {
        const auto label = msg.pending ? "Waiting for the model..." : "No response.";
        const bool show = msg.pending || msg.show_activity_status;
        elements.push_back(
            hbox({
                render_working_prefix(show, options, tick),
                ftxui::text(label) | ftxui::color(ColorTextSecondary) | dim
            }));
    }

    // Render real provider reasoning before the visible response. Generic model
    // activity stays in the neutral working indicator below.
    const bool has_reasoning = has_activity_disclosure(msg, options);
    // A live reasoning disclosure owns the activity label, avoiding duplication.
    const bool disclosure_owns_live_indicator =
        has_reasoning && msg.pending && !msg.finalized;
    if (has_reasoning) {
        elements.push_back(render_reasoning_disclosure(msg, tick, options));
    }

    // Provider text introduces the work that follows, so keep it before this
    // step's tool cards. This ordering also makes live and resumed transcripts
    // identical at provider-step boundaries.
    if (!msg.text.empty() || !msg.sections.empty()) {
        if (has_reasoning) {
            elements.push_back(ftxui::text(""));
        }
        elements.push_back(msg.sections.empty()
            ? render_linked_markdown(msg.text, ColorText, options, msg.id)
            : render_assistant_sections(msg, options));
    }

    // Tool calls belong to this provider step and follow its narration.
    if (!msg.tools.empty()) {
        if (has_reasoning || !msg.text.empty()) {
            elements.push_back(ftxui::text(""));
        }
        UiMessage tool_group = msg;
        tool_group.type = MessageType::ToolGroup;
        elements.push_back(render_tool_group(tool_group, tick, options));
    }

    if (!msg.turn_changes.empty()) {
        if (has_reasoning || !msg.text.empty() || !msg.tools.empty()) {
            elements.push_back(ftxui::text(""));
        }
        elements.push_back(render_turn_file_changes(msg, options));
    }

    // Render thinking indicator at the BOTTOM (current activity)
    // This ensures users see what's happening NOW when looking at the bottom.
    // Suppressed while the disclosure above is already streaming a live label
    // (avoids a double indicator).
    if (activity.show_thinking && !disclosure_owns_live_indicator) {
        Element label;
        label = options.show_spinner
            ? pulse_text("Working", tick, options)
            : ftxui::text("Working...");
        Elements indicator_row = {
            render_working_prefix(true, options, tick),
            std::move(label) | ftxui::color(ColorTextSecondary) | dim
        };
        if (options.activity_elapsed) {
            const auto elapsed = options.activity_elapsed;
            const auto message_id = msg.id;
            indicator_row.push_back(
                live_text([elapsed, message_id]() {
                    const auto value = elapsed(message_id);
                    return value.empty() ? std::string{} : std::format(" ({})", value);
                })
                | ftxui::color(ColorTextMuted)
                | dim);
        } else if (!msg.activity_elapsed.empty()) {
            indicator_row.push_back(
                ftxui::text(std::format(" ({})", msg.activity_elapsed))
                | ftxui::color(ColorTextMuted)
                | dim);
        }
        elements.push_back(
            hbox(std::move(indicator_row)));
    }

    // Show stopped indicator if generation was interrupted
    if (msg.stopped) {
        elements.push_back(
            hbox({
                ftxui::text("⏹ ") | ftxui::color(Color::Red),
                ftxui::text("Stopped") | ftxui::color(Color::Red) | dim
            }));
    }

    // Bottom-left bookend for the completed turn: same gray clock/elapsed
    // language as the yellow question box, opposite corner so a long answer
    // still shows when the turn finished without scrolling back up.
    if (msg.finalized) {
        const std::string_view timestamp = options.show_timestamps
            ? std::string_view{msg.timestamp}
            : std::string_view{};
        auto time_label = format_message_time_label(timestamp, msg.activity_elapsed);
        if (!time_label.empty()) {
            elements.push_back(
                hbox({
                    ftxui::text(std::move(time_label)) | ftxui::color(ColorTextMuted),
                    filler(),
                }));
        }
    }

    return vbox(std::move(elements));
}

Element render_info_message(const UiMessage& msg) {
    const std::string_view icon = msg.icon.empty() ? "ℹ " : std::string_view(msg.icon);
    const Color msg_color = msg.custom_color.value_or(ColorYellowDark);
    
    std::vector<Element> lines;
    lines.push_back(
        hbox({
            render_info_badge(icon, msg_color),
            ftxui::text(" "),
            render_status_text(msg.text, msg_color)
        }));
    
    if (!msg.secondary_text.empty()) {
        lines.push_back(
            hbox({
                ftxui::text(std::string(icon.size(), ' ')),
                ftxui::text(" "),
                ftxui::text(msg.secondary_text) | ftxui::color(ColorTextMuted)
            }));
    }
    
    Element result = vbox(std::move(lines));
    
    if (msg.margin_top > 0) {
        result = vbox({
            ftxui::text(std::string(msg.margin_top, '\n')),
            result
        });
    }
    
    return result;
}

Element render_warning_message(const UiMessage& msg) {
    const std::string_view warn_icon = "⚠ ";
    const Color warn_color = ColorWarn;
    
    Element result = hbox({
        render_info_badge(warn_icon, warn_color),
        ftxui::text(" "),
        render_status_text(msg.text, warn_color)
    });
    
    if (msg.margin_top > 0) {
        result = vbox({
            ftxui::text(std::string(msg.margin_top, '\n')),
            result
        });
    }
    
    return result;
}

Element render_error_message(const UiMessage& msg) {
    const std::string_view err_icon = "✗ ";
    const Color err_color = ColorToolFail;
    
    Element result = hbox({
        render_info_badge(err_icon, err_color),
        ftxui::text(" "),
        render_status_text(msg.text, err_color)
    });
    
    if (msg.margin_top > 0) {
        result = vbox({
            ftxui::text(std::string(msg.margin_top, '\n')),
            result
        });
    }
    
    return result;
}

Element render_tool_group(const UiMessage& msg,
                          std::size_t tick,
                          const ConversationRenderOptions& options) {
    return render_tool_group_container(msg, tick, options, 100);
}

Element render_system_message(const UiMessage& msg,
                              const ConversationRenderOptions& options) {
    if (!msg.disclosure_text.empty()) {
        std::vector<Element> lines;
        bool expanded = options.expand_system_details;
        if (options.system_disclosure_expanded != nullptr) {
            if (const auto it = options.system_disclosure_expanded->find(msg.id);
                it != options.system_disclosure_expanded->end()) {
                expanded = expanded || it->second;
            }
        }

        std::string summary = std::string(expanded ? "▼ " : "▶ ") + msg.text;
        if (msg.repeat_count > 1) {
            summary += std::format("  (x{})", msg.repeat_count);
        }

        Element summary_el = ftxui::text(std::move(summary)) | ftxui::color(ColorYellowDark);
        if (options.system_disclosure_hitboxes != nullptr) {
            auto& box = (*options.system_disclosure_hitboxes)[msg.id];
            summary_el = std::move(summary_el) | reflect(box);
        }
        lines.push_back(std::move(summary_el));

        if (expanded) {
            if (msg.repeat_count > 1) {
                lines.push_back(
                    hbox({
                        ftxui::text("  "),
                        paragraph(std::format(
                            "Collapsed {} repeated events. Showing latest details.",
                            msg.repeat_count))
                        | ftxui::color(ColorTextMuted)
                        | dim
                        | xflex,
                    }) | xflex);
            }
            for (const auto& line : split_lines(msg.disclosure_text)) {
                if (line.empty()) {
                    lines.push_back(ftxui::text(""));
                    continue;
                }
                lines.push_back(
                    hbox({
                        ftxui::text("  "),
                        paragraph(line) | ftxui::color(ColorTextMuted) | xflex,
                    }) | xflex);
            }
        }
        return vbox(std::move(lines));
    }

    const std::string body = msg.repeat_count > 1
        ? std::format("{}  (x{})", msg.text, msg.repeat_count)
        : msg.text;

    std::vector<Element> lines;
    for (const auto& line : split_lines(body)) {
        lines.push_back(ftxui::text(line) | ftxui::color(ColorYellowDark));
    }
    return vbox(std::move(lines));
}

// ============================================================================
// Main Render Function
// ============================================================================

Decorator scroll_position_relative(float x,
                                   float y,
                                   std::shared_ptr<ConversationScrollAnchor> scroll_anchor = {}) {
    class Impl : public ftxui::Node {
    public:
        Impl(Element child,
             float x,
             float y,
             std::shared_ptr<ConversationScrollAnchor> scroll_anchor)
            : ftxui::Node(ftxui::unpack(std::move(child))),
              x_(x),
              y_(y),
              scroll_anchor_(scroll_anchor) {}

        void ComputeRequirement() override {
            children_[0]->ComputeRequirement();
            requirement_ = children_[0]->requirement();
            requirement_.focused.enabled = false;
            requirement_.focused.box.x_min = int(float(requirement_.min_x) * x_);
            if (scroll_anchor_ != nullptr) {
                const int content_height = std::max(requirement_.min_y, 1);
                scroll_anchor_->content_height = content_height;
                if (scroll_anchor_->follow_bottom) {
                    scroll_anchor_->focus_y = content_height;
                }
                // FTXUI's flexbox deliberately reports provisional heights
                // during its iterative layout pass. Never write a clamp based
                // on one of those transient heights back into a held persistent
                // anchor: a later iteration can restore the full height, but
                // the lost focus position cannot be recovered.
                requirement_.focused.box.y_min = std::clamp(
                    scroll_anchor_->focus_y,
                    0,
                    content_height);
            } else {
                requirement_.focused.box.y_min = int(float(requirement_.min_y) * y_);
            }
            requirement_.focused.box.x_max = int(float(requirement_.min_x) * x_);
            requirement_.focused.box.y_max = requirement_.focused.box.y_min;
        }

        void SetBox(ftxui::Box box) override {
            ftxui::Node::SetBox(box);
            children_[0]->SetBox(box);
        }

    private:
        const float x_;
        const float y_;
        const std::shared_ptr<ConversationScrollAnchor> scroll_anchor_;
    };

    return [x, y, scroll_anchor](Element child) {
        return std::make_shared<Impl>(std::move(child), x, y, scroll_anchor);
    };
}

Element apply_scroll_viewport(Element content,
                              float scroll_pos,
                              std::shared_ptr<ConversationScrollAnchor> scroll_anchor) {
    return std::move(content)
        | scroll_position_relative(0, scroll_pos, scroll_anchor)
        | vscroll_indicator
        | yframe
        | yflex;
}

Element render_history_content(const std::vector<UiMessage>& messages,
                               std::size_t tick,
                               ConversationRenderOptions options) {
    std::vector<Element> msg_elements;
    msg_elements.reserve(messages.size());

    for (const auto& msg : messages) {
        msg_elements.push_back(render_history_message(msg, tick, options));
    }

    return vbox(std::move(msg_elements));
}

Element render_history_message(const UiMessage& message,
                               std::size_t tick,
                               const ConversationRenderOptions& options) {
    // A streaming card is rebuilt on every delta; its finished markdown blocks
    // are replayed instead of rebuilt. A settled card is built rarely (the
    // transcript keeps its raster), so its blocks are not kept.
    std::optional<MarkdownReuseScope> reuse;
    if (message.pending) {
        reuse.emplace(message.id);
    } else {
        markdown_reuse::forget(message.id);
    }
    Element card;
    bool trailing_space = false;
    switch (message.type) {
        case MessageType::User:
            card = render_user_message(message, options);
            break;
        case MessageType::ShellCommand:
            card = render_shell_command_message(message, tick, options);
            trailing_space = true;
            break;
        case MessageType::Assistant:
            card = render_assistant_message(message, tick, options);
            trailing_space = true;
            break;
        case MessageType::Info:
            card = render_info_message(message);
            break;
        case MessageType::Warning:
            card = render_warning_message(message);
            break;
        case MessageType::Error:
            card = render_error_message(message);
            break;
        case MessageType::ToolGroup:
            card = render_tool_group(message, tick, options);
            trailing_space = true;
            break;
        case MessageType::System:
            card = render_system_message(message, options);
            break;
        case MessageType::Review:
            card = render_review_card(message.review, tick, options.show_spinner);
            trailing_space = true;
            break;
    }
    if (!trailing_space) {
        return card;
    }
    return vbox({std::move(card), ftxui::text("")});
}

Element render_history_panel(const std::vector<UiMessage>& messages,
                             std::size_t tick,
                             ConversationRenderOptions options) {
    return apply_scroll_viewport(
        render_history_content(messages, tick, options),
        options.scroll_pos,
        options.scroll_anchor);
}

// ============================================================================
// Tool Status Helpers
// ============================================================================

Color tool_status_color(ToolActivity::Status status) {
    switch (status) {
        case ToolActivity::Status::Pending:    return ColorToolPending;
        case ToolActivity::Status::Executing:  return ColorYellowBright;
        case ToolActivity::Status::Succeeded:  return ColorToolDone;
        case ToolActivity::Status::Partial:    return ColorYellowBright;
        case ToolActivity::Status::Failed:     return ColorToolFail;
        case ToolActivity::Status::Denied:     return ColorTextSecondary;
        case ToolActivity::Status::Cancelled:  return ColorTextSecondary;
    }
    return ColorText;
}

std::string_view tool_status_icon(ToolActivity::Status status) {
    switch (status) {
        case ToolActivity::Status::Pending:    return "○";
        case ToolActivity::Status::Executing:  return "◐";
        case ToolActivity::Status::Succeeded:  return "✓";
        case ToolActivity::Status::Partial:    return "~";
        case ToolActivity::Status::Failed:     return "✗";
        case ToolActivity::Status::Denied:     return "⊘";
        case ToolActivity::Status::Cancelled:  return "⊘";
    }
    return "○";
}

std::string_view tool_status_spinner(std::size_t tick) {
    static constexpr std::array<std::string_view, 4> frames = {
        "○", "◔", "◑", "◕"
    };
    return frames[tick % frames.size()];
}

std::string_view running_signal_glyph(bool delegated, bool animate, std::size_t tick) {
    if (delegated) return kDelegatedWaitGlyph;
    return animate ? tool_status_spinner(tick)
                   : tool_status_icon(ToolActivity::Status::Executing);
}

std::string_view tool_status_label(ToolActivity::Status status) {
    switch (status) {
        case ToolActivity::Status::Pending:    return "Pending";
        case ToolActivity::Status::Executing:  return "Running";
        case ToolActivity::Status::Succeeded:  return "Done";
        case ToolActivity::Status::Partial:    return "Partial";
        case ToolActivity::Status::Failed:     return "Failed";
        case ToolActivity::Status::Denied:     return "Denied";
        case ToolActivity::Status::Cancelled:  return "Cancelled";
    }
    return "";
}

// ============================================================================
// Animation Frames
// ============================================================================

std::string_view thinking_pulse_frame(std::size_t tick) {
    static constexpr std::array<std::string_view, 6> frames = {
        "   ", ".  ", ".. ", "...", " ..", "  ."
    };
    return frames[tick % frames.size()];
}

std::string_view spinner_frame(std::size_t tick) {
    static constexpr std::array<std::string_view, 4> frames = {
        "·", "•", "●", "•"
    };
    return frames[tick % frames.size()];
}

bool message_uses_animation(const UiMessage& message, bool show_spinner) {
    if (!show_spinner) {
        return false;
    }

    for (const auto& tool : message.tools) {
        if (tool.status == ToolActivity::Status::Executing) {
            return true;
        }
        for (const auto& subagent : tool.subagents) {
            if (subagent.status == ToolActivity::Status::Executing) {
                return true;
            }
        }
    }

    if (message.type == MessageType::Assistant) {
        return compute_assistant_activity_state(message).show_thinking;
    }

    if (message.type == MessageType::ShellCommand) {
        return message.pending;
    }

    if (message.type == MessageType::Review) {
        // Review progress arrives as explicit state changes and wakes the UI.
        // The footer owns the single live activity spinner; the transcript
        // card is intentionally static and must not schedule a redraw every
        // animation tick while a model request is pending.
        return false;
    }

    return false;
}

bool conversation_uses_animation(const std::vector<UiMessage>& messages, bool show_spinner) {
    return std::any_of(messages.begin(), messages.end(), [show_spinner](const UiMessage& message) {
        return message_uses_animation(message, show_spinner);
    });
}

// ============================================================================
// Tool Summary Functions
// ============================================================================

namespace {
std::string summarize_read_arguments(const core::tools::read::Options& options) {
    std::string paths;
    for (std::size_t i = 0; i < options.paths.size(); ++i) {
        if (i) paths += ", ";
        paths += options.paths[i];
    }
    std::string range;
    if (options.sliced) {
        range = std::format(":{}", options.offset_line);
        if (options.limit_lines) range += std::format("+{}", options.limit_lines);
    }
    std::string rest;
    if (!options.cell.empty()) rest += " cell=" + options.cell;
    if (options.view != "exact" && options.question.empty()) rest += " view=" + options.view;
    if (!options.question.empty()) rest += " ? " + options.question;
    // Past the byte bound, the path gives way before the range: the range is
    // what tells two reads of one file apart. Cut on a codepoint boundary; a
    // path is bytes, not glyphs.
    if (paths.size() + range.size() > kToolDescriptionMaxBytes) {
        const auto keep = kToolDescriptionMaxBytes > range.size() + 3
            ? kToolDescriptionMaxBytes - range.size() - 3 : 1;
        return core::tools::read::bounded_prefix(paths, keep) + "..." + range;
    }
    return tool_description_line(paths + range + rest);
}
} // namespace

std::string summarize_tool_arguments(std::string_view tool_name, std::string_view tool_args) {
    if (core::tools::names::is_read_tool(tool_name)) {
        if (auto options = core::tools::read::parse_options(tool_args)) {
            return summarize_read_arguments(*options);
        }
    }

    simdjson::dom::parser parser;
    simdjson::dom::element document;
    if (parser.parse(tool_args).get(document) != simdjson::SUCCESS) {
        return tool_description_line(tool_args);
    }

    simdjson::dom::object object;
    if (document.get(object) != simdjson::SUCCESS) {
        return tool_description_line(tool_args);
    }

    if (tool_name == "task") {
        const auto worker = core::utils::json::first_string_field(object, {"subagent_type", "worker", "agent"});
        const auto description = core::utils::json::first_string_field(object, {"description", "title", "task"});
        if (worker && description) {
            return tool_description_line("@" + *worker + " · " + *description);
        }
        if (description) {
            return tool_description_line(*description);
        }
        if (worker) {
            return tool_description_line("@" + *worker);
        }
    }

    if (tool_name == core::tools::names::kMoveFile) {
        const auto source = core::utils::json::first_string_field(object, {"source_path", "from_path"});
        const auto destination = core::utils::json::first_string_field(object, {"destination_path", "to_path"});
        if (source && destination) {
            return tool_description_line(*source + " -> " + *destination);
        }
    }

    if (tool_name == core::tools::names::kPython) {
        // A reset-only call carries no script to preview.
        if (core::utils::json::bool_field(object, "reset")
            && !core::utils::json::first_string_field(object, {"code"}).has_value()) {
            return tool_description_line("reset namespace");
        }
    }

    if (tool_name == core::tools::names::kGrepSearch) {
        const auto pattern = core::utils::json::first_string_field(object, {"pattern"});
        const auto dir = core::utils::json::first_string_field(object, {"path"});
        if (pattern && dir) {
            return tool_description_line(*pattern + " in " + *dir);
        }
    }

    if (tool_name == core::tools::names::kApplyPatch) {
        if (const auto patch = core::utils::json::first_string_field(object, {"patch"})) {
            return tool_description_line(patch_targets_summary(*patch));
        }
    }

    if (tool_name == core::tools::names::kSendMessageToUserAsync) {
        if (const auto message = core::utils::json::first_string_field(object, {"message"})) {
            return tool_description_line(*message);
        }
    }

    if (core::tools::names::is_terminal_tool(tool_name)) {
        const auto command = core::utils::json::first_string_field(object, {"command"});
        const auto working_dir = core::utils::json::first_string_field(object, {"working_dir"});
        // A script's write_stdin: input for a command session, or a poll.
        if (!command) {
            if (const auto process = core::utils::json::optional_int_field_clamped(object, "process_id")) {
                const auto input = core::utils::json::first_string_field(object, {"input"});
                return tool_description_line(input && !input->empty()
                    ? std::format("session {} <- {}", *process, *input)
                    : std::format("session {}: read output", *process));
            }
        }
        if (command && working_dir) {
            return tool_description_line(
                std::format("cwd: {} | cmd: {}", *working_dir, *command));
        }
        if (command) {
            return tool_description_line(*command);
        }
    }

    if (const auto preview = core::utils::json::first_string_field(object, {
            "command",
            "file_path",
            "path",
            "dir_path",
            "destination_path",
            "source_path",
            "pattern",
            "query",
            "url",
            "name"
        })) {
        return tool_description_line(*preview);
    }

    if (const auto preview = core::utils::json::first_string_field(object)) {
        return tool_description_line(*preview);
    }

    return {};
}

std::string format_tool_description(std::string_view tool_name, std::string_view tool_args) {
    return summarize_tool_arguments(tool_name, tool_args);
}

std::string patch_targets_summary(std::string_view patch) {
    constexpr std::size_t kMaxNamedFiles = 3;
    std::vector<std::string> paths;
    for (auto& path : core::tools::patch_target_paths(patch)) {
        if (std::ranges::find(paths, path) == paths.end()) paths.push_back(std::move(path));
    }
    if (paths.empty()) return "patch";
    std::string out;
    for (std::size_t i = 0; i < paths.size() && i < kMaxNamedFiles; ++i) {
        if (i > 0) out += ", ";
        out += paths[i];
    }
    if (paths.size() > kMaxNamedFiles) {
        out += std::format(" +{} more", paths.size() - kMaxNamedFiles);
    }
    return out;
}

// ============================================================================
// Tool Lookup
// ============================================================================

ToolActivity* find_tool_activity(UiMessage& message, std::string_view tool_id) {
    for (auto& tool : message.tools) {
        if (tool.id == tool_id) {
            return &tool;
        }
    }
    return nullptr;
}

const ToolActivity* find_tool_activity(const UiMessage& message, std::string_view tool_id) {
    for (const auto& tool : message.tools) {
        if (tool.id == tool_id) {
            return &tool;
        }
    }
    return nullptr;
}

ToolActivity::SubagentActivity* find_subagent_activity(ToolActivity& tool,
                                                       std::string_view subagent_id) {
    for (auto& subagent : tool.subagents) {
        if (subagent.id == subagent_id) {
            return &subagent;
        }
    }
    return nullptr;
}

const ToolActivity::SubagentActivity* find_subagent_activity(const ToolActivity& tool,
                                                             std::string_view subagent_id) {
    for (const auto& subagent : tool.subagents) {
        if (subagent.id == subagent_id) {
            return &subagent;
        }
    }
    return nullptr;
}

// ============================================================================
// Allow-list Helpers
// ============================================================================

std::string make_allow_key(std::string_view tool_name, std::string_view tool_args) {
    return core::permissions::make_allow_key(tool_name, tool_args);
}

std::string make_allow_label(std::string_view tool_name, std::string_view tool_args) {
    return core::permissions::make_allow_label(tool_name, tool_args);
}

// ============================================================================
// summarize_tool_result (for test compatibility)
// ============================================================================

ToolResultSummary summarize_tool_result(std::string_view result) {
    ToolResultSummary summary;

    simdjson::dom::parser parser;
    simdjson::dom::element document;
    if (parser.parse(result).get(document) != simdjson::SUCCESS) {
        if (result.find("\"error\"") != std::string_view::npos) {
            summary.state = ToolResultSummary::State::Failed;
            summary.preview = truncate_preview(result);
        }
        return summary;
    }

    simdjson::dom::object object;
    if (document.get(object) != simdjson::SUCCESS) {
        return summary;
    }

    if (const auto error = core::utils::json::first_string_field(object, {"error"})) {
        summary.state = error->find("denied") != std::string_view::npos
            ? ToolResultSummary::State::Denied
            : ToolResultSummary::State::Failed;
        summary.preview = truncate_preview(*error);
        return summary;
    }

    if (const auto matches = core::utils::json::first_string_field(object, {"matches"})) {
        summary.preview = matches->empty() ? "no matches" : truncate_preview(*matches);
        return summary;
    }

    if (const auto output = core::utils::json::first_string_field(object, {"output"})) {
        summary.preview = std::string(*output);
        return summary;
    }

    if (core::utils::json::first_string_field(object, {"content"})) {
        summary.preview = "content loaded";
        return summary;
    }

    if (const auto value = core::utils::json::first_string_field(object, {"time", "message", "result"})) {
        summary.preview = truncate_preview(*value);
        return summary;
    }

    bool success = false;
    if (object["success"].get(success) == simdjson::SUCCESS && success) {
        summary.preview = "done";
    }

    return summary;
}

} // namespace tui
