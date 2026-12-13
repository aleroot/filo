#include "PromptComponents.hpp"
#include "SessionPicker.hpp"
#include "Constants.hpp"
#include "Conversation.hpp"
#include "StringUtils.hpp"
#include "TextLayout.hpp"
#include "TuiTheme.hpp"
#include "core/budget/TokenUsageFormatters.hpp"
#include "core/llm/MiniMaxEndpoints.hpp"
#include "core/session/SessionReference.hpp"
#include "core/session/SessionStore.hpp"
#include "core/session/ThreadCatalog.hpp"
#include "core/tools/ToolNames.hpp"
#include "core/tools/ToolManager.hpp"
#include "core/review/ReviewTargets.hpp"
#include "core/utils/JsonUtils.hpp"
#include "core/utils/PathUtils.hpp"
#include "core/utils/StringUtils.hpp"

#include <ftxui/component/screen_interactive.hpp>
#include <ftxui/dom/elements.hpp>
#include <ftxui/screen/string.hpp>
#include <simdjson.h>
#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace ftxui;

namespace tui {

namespace {

int estimated_prompt_lines(std::string_view input_text) {
    const auto explicit_lines =
        static_cast<int>(std::count(input_text.begin(), input_text.end(), '\n')) + 1;
    const auto wrapped_lines =
        std::max(1, static_cast<int>((input_text.size() + kEstimatedLineWidthChars - 1)
                                      / kEstimatedLineWidthChars));
    return std::max(explicit_lines, wrapped_lines);
}

int prompt_body_height(std::string_view input_text, int base_height) {
    const auto lines = estimated_prompt_lines(input_text);
    return std::clamp(std::max(base_height, lines + 1), base_height, base_height + 4);
}

std::string truncate_preview(std::string_view text, std::size_t max_len = 180) {
    std::string cleaned = core::utils::str::collapse_ascii_whitespace_copy(text);
    if (cleaned.size() <= max_len) {
        return cleaned;
    }
    if (max_len <= 1) {
        return cleaned.substr(0, max_len);
    }
    return cleaned.substr(0, max_len - 1) + "…";
}

std::string humanize_key(std::string_view key) {
    std::string out;
    out.reserve(key.size());

    bool capitalize = true;
    for (char ch : key) {
        if (ch == '_' || ch == '-') {
            out.push_back(' ');
            capitalize = true;
            continue;
        }

        if (capitalize) {
            out.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(ch))));
            capitalize = false;
        } else {
            out.push_back(ch);
        }
    }
    return out;
}

std::string extract_patch_target(std::string_view patch) {
    constexpr std::array prefixes{
        std::string_view{"*** Update File: "},
        std::string_view{"*** Add File: "},
        std::string_view{"*** Delete File: "},
        std::string_view{"*** Move to: "},
        std::string_view{"--- "},
        std::string_view{"+++ "}
    };

    std::size_t start = 0;
    while (start < patch.size()) {
        const std::size_t end = patch.find('\n', start);
        const std::string_view line = patch.substr(
            start,
            end == std::string_view::npos ? std::string_view::npos : end - start);

        const std::string trimmed = core::utils::str::trim_ascii_copy(line);
        if (!trimmed.empty()) {
            for (const auto prefix : prefixes) {
                if (line.starts_with(prefix)) {
                    return truncate_preview(line.substr(prefix.size()), 120);
                }
            }
            return truncate_preview(trimmed, 120);
        }

        if (end == std::string_view::npos) {
            break;
        }
        start = end + 1;
    }

    return "patch";
}

struct PermissionField {
    std::string label;
    std::string value;
};

void add_field(std::vector<PermissionField>& fields,
               std::string label,
               std::string value) {
    value = core::utils::str::trim_ascii_copy(value);
    if (value.empty()) {
        return;
    }
    fields.push_back(PermissionField{
        .label = std::move(label),
        .value = std::move(value),
    });
}

std::vector<PermissionField> describe_permission_arguments(std::string_view tool_name,
                                                           std::string_view args_json) {
    std::vector<PermissionField> fields;
    if (core::utils::str::trim_ascii_copy(args_json).empty()) {
        add_field(fields, "Arguments", "No arguments.");
        return fields;
    }

    simdjson::dom::parser parser;
    simdjson::dom::element document;
    if (parser.parse(args_json).get(document) != simdjson::SUCCESS) {
        add_field(fields, "Arguments", "Could not parse tool arguments.");
        add_field(fields, "Raw", truncate_preview(args_json, 120));
        return fields;
    }

    simdjson::dom::object object;
    if (document.get(object) != simdjson::SUCCESS) {
        add_field(fields, "Arguments", "Unsupported argument format.");
        return fields;
    }

    if (core::tools::names::is_terminal_tool(tool_name)) {
        if (const auto command = core::utils::json::first_string_field(object, {"command"})) {
            add_field(fields, "Command", *command);
        }
        if (const auto working_dir = core::utils::json::first_string_field(object, {"working_dir"})) {
            add_field(fields, "Working Dir", *working_dir);
        }
    } else if (tool_name == core::tools::names::kWriteFile) {
        if (const auto file_path = core::utils::json::first_string_field(object, {"file_path", "path"})) {
            add_field(fields, "File", *file_path);
        }
        if (const auto content = core::utils::json::first_string_field(object, {"content"})) {
            add_field(fields, "Content", std::format("{} chars", content->size()));
        }
    } else if (tool_name == core::tools::names::kDeleteFile) {
        if (const auto path = core::utils::json::first_string_field(object, {"path", "file_path"})) {
            add_field(fields, "Path", *path);
        }
    } else if (tool_name == core::tools::names::kMoveFile) {
        if (const auto source = core::utils::json::first_string_field(object, {"source", "source_path", "from_path"})) {
            add_field(fields, "From", *source);
        }
        if (const auto destination = core::utils::json::first_string_field(object, {"destination", "destination_path", "to_path"})) {
            add_field(fields, "To", *destination);
        }
    } else if (tool_name == core::tools::names::kApplyPatch) {
        if (const auto working_dir = core::utils::json::first_string_field(object, {"working_dir"})) {
            add_field(fields, "Working Dir", *working_dir);
        }
        if (const auto patch = core::utils::json::first_string_field(object, {"patch"})) {
            add_field(fields, "Patch", extract_patch_target(*patch));
            add_field(fields, "Patch Size", std::format("{} chars", patch->size()));
        }
    } else if (core::tools::names::is_replace_tool(tool_name)) {
        if (const auto file_path = core::utils::json::first_string_field(object, {"file_path", "path"})) {
            add_field(fields, "File", *file_path);
        }
        if (const auto old_string = core::utils::json::first_string_field(object, {"old_string"})) {
            add_field(fields, "Find", truncate_preview(*old_string, 80));
        }
        if (const auto new_string = core::utils::json::first_string_field(object, {"new_string"})) {
            add_field(fields, "Replace", truncate_preview(*new_string, 80));
        }
    }

    if (!fields.empty()) {
        return fields;
    }

    // Generic fallback: display scalar object fields in a readable way.
    std::size_t emitted = 0;
    for (const auto field : object) {
        if (emitted >= 6) {
            break;
        }

        std::string value;
        std::string_view string_value;
        bool bool_value = false;
        int64_t int_value = 0;
        uint64_t uint_value = 0;
        double double_value = 0.0;

        if (field.value.get(string_value) == simdjson::SUCCESS) {
            value = truncate_preview(string_value, 100);
        } else if (field.value.get(bool_value) == simdjson::SUCCESS) {
            value = bool_value ? "true" : "false";
        } else if (field.value.get(int_value) == simdjson::SUCCESS) {
            value = std::to_string(int_value);
        } else if (field.value.get(uint_value) == simdjson::SUCCESS) {
            value = std::to_string(uint_value);
        } else if (field.value.get(double_value) == simdjson::SUCCESS) {
            value = std::format("{:.3f}", double_value);
        } else {
            value = "<complex value>";
        }

        add_field(fields, humanize_key(field.key), value);
        ++emitted;
    }

    if (fields.empty()) {
        add_field(fields, "Arguments", "No displayable fields.");
    }
    return fields;
}

Element render_permission_fields(std::string_view tool_name,
                                 std::string_view args_json) {
    const auto fields = describe_permission_arguments(tool_name, args_json);

    std::vector<Element> rows;
    rows.reserve(fields.size() * 2);
    for (std::size_t i = 0; i < fields.size(); ++i) {
        rows.push_back(
            hbox({
                text(fields[i].label + ":") | dim | size(WIDTH, EQUAL, 12),
                paragraph(fields[i].value) | color(ColorText) | xflex
            }));
        if (i + 1 < fields.size()) {
            rows.push_back(separator());
        }
    }

    return vbox(std::move(rows));
}

std::string permission_intent_message(std::string_view tool_name) {
    if (core::tools::names::is_terminal_tool(tool_name)) {
        return "Filo wants to run a terminal command on your machine.";
    }
    if (tool_name == core::tools::names::kDeleteFile) {
        return "Filo wants to permanently delete a path from your workspace.";
    }
    if (tool_name == core::tools::names::kMoveFile) {
        return "Filo wants to move or rename files in your workspace.";
    }
    if (tool_name == core::tools::names::kWriteFile
            || tool_name == core::tools::names::kApplyPatch
            || core::tools::names::is_replace_tool(tool_name)) {
        return "Filo wants to modify files in your workspace.";
    }
    return "Filo wants your approval before running a potentially sensitive action.";
}

std::string format_diff_line_number(const std::optional<int>& line_number, std::size_t width) {
    if (!line_number) {
        return std::string(width, ' ');
    }
    return std::format("{:>{}}", *line_number, width);
}

Element render_permission_diff_line(const DiffLinePreview& line, std::size_t number_width) {
    const Color add_color = ColorDiffAdd;
    const Color del_color = ColorDiffDelete;
    const Color hunk_color = ColorDiffHunk;

    if (line.kind == DiffLineKind::Header) {
        return text(line.content) | color(ColorTextMuted) | dim;
    }

    if (line.kind == DiffLineKind::Hunk) {
        return text(line.content) | color(hunk_color);
    }

    std::string marker = " ";
    Color marker_color = ColorTextSecondary;
    Color line_color = ColorTextSecondary;
    switch (line.kind) {
        case DiffLineKind::Add:
            marker = "+";
            marker_color = add_color;
            line_color = add_color;
            break;
        case DiffLineKind::Delete:
            marker = "-";
            marker_color = del_color;
            line_color = del_color;
            break;
        case DiffLineKind::Context:
            marker = " ";
            marker_color = ColorTextMuted;
            line_color = ColorTextSecondary;
            break;
        case DiffLineKind::Other:
            marker = " ";
            marker_color = ColorTextMuted;
            line_color = ColorTextMuted;
            break;
        case DiffLineKind::Hunk:
        case DiffLineKind::Header:
            break;
    }

    const std::string old_col = format_diff_line_number(line.old_line, number_width);
    const std::string new_col = format_diff_line_number(line.new_line, number_width);

    return hbox({
        text(std::format("{} {} ", old_col, new_col)) | color(ColorTextMuted),
        text(marker + " ") | color(marker_color) | ftxui::bold,
        text(line.content.empty() ? " " : line.content) | color(line_color) | xflex
    });
}

Element render_permission_diff_preview(const ToolDiffPreview& preview) {
    if (preview.empty()) {
        return emptyElement();
    }

    const std::size_t number_width = diff_line_number_width(preview);

    std::vector<Element> rows;
    rows.reserve(preview.lines().size() + 1);
    for (const auto& line : preview.lines()) {
        rows.push_back(render_permission_diff_line(line, number_width));
    }

    if (preview.hidden_line_count > 0) {
        rows.push_back(
            text(std::format("… {} more diff lines", preview.hidden_line_count))
                | color(ColorTextMuted)
                | dim);
    }

    const int body_max_height = static_cast<int>(
        kPermissionDiffPreviewMaxLines + (preview.title.empty() ? 2 : 1));

    auto body = vbox(std::move(rows))
        | yframe
        | size(HEIGHT, LESS_THAN, body_max_height);

    Elements panel_rows = {
        hbox({ text("Diff Preview") | dim, text(" (changes to be applied)") | color(ColorTextMuted) }),
        separator(),
    };

    if (!preview.title.empty()) {
        panel_rows.push_back(
            paragraph(std::format("File: {}", preview.title))
                | color(ColorYellowBright)
                | ftxui::bold
                | xflex);
        panel_rows.push_back(separator());
    }

    panel_rows.push_back(std::move(body));

    return vbox(std::move(panel_rows)) | UiBorder(ColorYellowDark);
}

// `border` is drawn on the terminal background, `tag_fill` sits under
// `tag_text`; they differ on a light theme (see TuiTheme.hpp inks vs fills).
Element make_panel_shell(std::string_view tag,
                         std::string_view helper,
                         Element body,
                         int min_body_height,
                         Color border,
                         Color tag_fill,
                         Color tag_text = Color::Black) {
    return vbox({
        hbox({
            text(std::format(" {} ", tag)) | ftxui::bold | color(tag_text) | bgcolor(tag_fill),
            filler(),
            text(std::string(helper)) | color(ColorTextMuted)
        }),
        separator(),
        body | size(HEIGHT, GREATER_THAN, min_body_height)
    }) | UiBorder(border);
}

Element make_prompt_line(Element input_line) {
    return hbox({
        text(" > ") | ftxui::bold | color(ColorYellowBright),
        input_line | xflex
    }) | xflex;
}

Element make_prompt_box(Element input_line, Color border) {
    return make_prompt_line(std::move(input_line))
        | UiBorder(border)
        | xflex;
}

Element make_prompt_box(Element input_line,
                        const ThemedColor& accent = ColorYellowDark) {
    return make_prompt_box(std::move(input_line), graphic(accent));
}

// Block letters (█) in ColorLogo, outline glyphs in ColorYellowBright. Both are
// the same colour on a dark theme, so the split only shows on a light one.
Element render_banner_logo_line(std::string_view line) {
    static constexpr std::string_view kBlock = "\u2588";
    Elements runs;
    while (!line.empty()) {
        const bool block = line.starts_with(kBlock);
        std::size_t length = 0;
        while (length < line.size() && line.substr(length).starts_with(kBlock) == block) {
            length += block ? kBlock.size() : 1;
            // Step over UTF-8 continuation bytes so a run never splits a glyph.
            while (!block && length < line.size()
                   && (static_cast<unsigned char>(line[length]) & 0xC0) == 0x80) {
                ++length;
            }
        }
        runs.push_back(text(std::string(line.substr(0, length)))
                       | color(block ? Color{ColorLogo} : Color{ColorYellowBright}));
        line.remove_prefix(length);
    }
    return hbox(std::move(runs)) | ftxui::bold;
}

Element make_selection_row(std::string_view label,
                           std::string_view description,
                           bool selected,
                           Color selected_fill) {
    auto row = vbox({
        text(std::string(label)) | ftxui::bold,
        text(std::string(description)) | dim
    });

    if (selected) {
        return row | bgcolor(selected_fill) | color(Color::Black);
    }
    return row | color(ColorText);
}

// Shared chrome for both /settings navigation levels, so the category overview
// and the drilled-in view cannot drift apart: header badge, scope breadcrumb,
// settings file path and the status line all live here.
Element make_settings_frame(std::string_view scope_label,
                            std::string_view breadcrumb,
                            std::string_view scope_path,
                            std::string_view hints,
                            std::string_view idle_status,
                            std::string_view status_message,
                            Elements body,
                            int min_height) {
    const std::string scope_text = breadcrumb.empty()
        ? std::string(scope_label)
        : std::format("{} · {}", scope_label, breadcrumb);
    Element status = status_message.empty()
        ? text(std::string(idle_status)) | dim
        : text(std::string(status_message)) | color(ColorYellowBright);

    Elements content{
        hbox({
            text(" SETTINGS ") | ftxui::bold | color(Color::Black) | bgcolor(FillYellowBright),
            text("  " + scope_text) | ftxui::bold | color(ColorYellowBright),
            filler(),
            text(std::string(hints)) | color(ColorTextMuted)
        }),
        separator(),
        text(std::string(scope_path)) | color(ColorTextMuted),
        separator(),
    };
    content.reserve(content.size() + body.size() + 2);
    for (auto& row : body) {
        content.push_back(std::move(row));
    }
    content.push_back(filler());
    content.push_back(std::move(status));

    return vbox(std::move(content)) | UiBorder(ColorYellowBright)
        | size(HEIGHT, GREATER_THAN, min_height);
}

Element make_command_selection_row(const CommandSuggestion& suggestion,
                                   bool selected) {
    const Color meta_color = selected ? Color{Color::Black} : ColorTextMuted;
    const Color badge_color = selected ? Color{Color::Black} : static_cast<Color>(ColorYellowDark);
    const std::string description = suggestion.description.empty()
        ? "No description available."
        : suggestion.description;

    Elements title_chunks;
    title_chunks.push_back(text(suggestion.display_name) | ftxui::bold);
    if (!suggestion.aliases_label.empty()) {
        title_chunks.push_back(
            text("  aliases: " + suggestion.aliases_label)
                | color(meta_color)
                | dim);
    }

    auto row = vbox({
        hbox({
            hbox(std::move(title_chunks)) | xflex,
            suggestion.accepts_arguments
                ? (text("[args]") | color(badge_color) | ftxui::bold)
                : emptyElement()
        }),
        text(description) | color(meta_color) | dim
    });

    if (selected) {
        return row | bgcolor(FillYellowDark) | color(Color::Black);
    }
    return row | color(ColorText);
}

Element render_search_snippet(std::string_view snippet,
                              std::string_view query,
                              bool selected) {
    const Color base_color = selected ? ColorText : ColorTextSecondary;
    const Color match_fg = selected ? Color::Black : Color::Black;
    const Color match_bg = selected ? FillYellowBright : FillYellowDark;

    const auto match = core::utils::str::find_case_insensitive(snippet, query);
    if (!match.has_value() || query.empty()) {
        return paragraph(std::string(snippet)) | color(base_color) | xflex;
    }

    const std::size_t start = *match;
    const std::size_t length = std::min(query.size(), snippet.size() - start);
    const std::string before = std::string(snippet.substr(0, start));
    const std::string found = std::string(snippet.substr(start, length));
    const std::string after = std::string(snippet.substr(start + length));

    return hbox({
        paragraph(before) | color(base_color),
        text(found) | ftxui::bold | color(match_fg) | bgcolor(match_bg),
        paragraph(after) | color(base_color) | xflex,
    });
}

std::pair<int, int> picker_visible_range(int total, int selected, int maximum) {
    const int window = std::max(1, maximum);
    const int offset = std::clamp(window / 2, 0, 3);
    const int first = std::clamp(selected - offset, 0, std::max(0, total - window));
    return {first, std::min(total, first + window)};
}

// Shared picker panel: renders a scrollable suggestion list above the prompt box.
// Uses manual viewport slicing — FTXUI's yframe+focus+size(LESS_THAN) pattern
// does not scroll because size() caps requirement_.min_y before yframe can
// compute a virtual dimension larger than its box.
//
// Viewport policy: keep the selected item at kPickerScrollOffset rows from the
// top of the visible window once scrolling starts.  This causes the view to
// begin moving after kPickerScrollOffset downward key-presses, which is visually
// immediate enough that users notice the list is longer than one screen.
Element render_picker_panel(std::string_view tag,
                            std::vector<Element> rows,
                            Element input_line,
                            std::string_view input_text,
                            int selected_index,
                            int max_visible_items = kPickerMaxDisplayRows,
                            std::string_view helper_prefix = "↑↓ navigate  ↵/Tab complete",
                            const ThemedColor& accent = ColorYellowDark,
                            Color tag_fill = FillYellowDark) {
    const int total = static_cast<int>(rows.size());
    const auto [view_start, view_end] = picker_visible_range(total, selected_index, max_visible_items);
    const int above = view_start;
    const int below = total - view_end;

    std::vector<Element> visible;
    visible.reserve(static_cast<std::size_t>(view_end - view_start + 2));
    if (above > 0) {
        visible.push_back(hbox({
            text(" ↑ ") | color(accent),
            text(std::format("{} more above", above)) | color(ColorTextMuted) | dim | xflex
        }));
    }
    for (int i = view_start; i < view_end; ++i) {
        visible.push_back(std::move(rows[static_cast<std::size_t>(i)]));
    }
    if (below > 0) {
        visible.push_back(hbox({
            text(" ↓ ") | color(accent),
            text(std::format("{} more below", below)) | color(ColorTextMuted) | dim | xflex
        }));
    }

    const std::string helper = total > 0
        ? std::format("{}  {} of {}", helper_prefix, selected_index + 1, total)
        : std::string(helper_prefix);

    return make_panel_shell(
        tag,
        helper,
        vbox({
            vbox(std::move(visible)),
            separator(),
            make_prompt_box(std::move(input_line))
        }),
        prompt_body_height(input_text, 2),
        graphic(accent),
        tag_fill);
}

[[nodiscard]] bool turn_running(TurnActivityState state) noexcept {
    return state == TurnActivityState::Active || state == TurnActivityState::Delegated;
}

// The running signal of a turn (see running_signal_glyph).
std::string_view turn_signal_glyph(TurnActivityState state, bool animate, std::size_t tick) {
    return running_signal_glyph(state == TurnActivityState::Delegated, animate, tick);
}

// Outcome of a settled turn expressed as the tool status that styles it.
ToolActivity::Status settled_tool_status(TurnActivityState state) {
    return state == TurnActivityState::Completed
        ? ToolActivity::Status::Succeeded
        : ToolActivity::Status::Failed;
}

Element single_cell(std::string_view glyph) {
    return text(std::string(glyph)) | size(WIDTH, EQUAL, 1);
}

// One thread tab. Its leading marker, by priority: a question or permission
// the user must answer, live work (or a still circle while the turn only
// waits for work it handed off), then a finished turn nobody has looked at
// yet. The selected tab never asks for attention: its outcome is on screen.
Element render_thread_tab(const ThreadTab& tab, std::size_t number, bool animate, std::size_t tick) {
    Color label_color = tab.active ? Color::Black
                                   : static_cast<Color>(ColorYellowBright);
    Elements parts{text(std::format(" {} ", number)) | color(label_color)};
    const auto add_marker = [&parts](Element glyph) {
        parts.push_back(std::move(glyph));
        parts.push_back(text(" "));
    };
    if (!tab.active && tab.waiting) {
        label_color = ColorQuestionCyan;
        add_marker(single_cell("?") | color(label_color));
    } else if (turn_running(tab.activity)) {
        add_marker(single_cell(turn_signal_glyph(tab.activity, animate, tick))
                   | color(label_color));
    } else if (!tab.active && tab.activity != TurnActivityState::Idle) {
        // Finished work wears the tab's own colour; only a failure stands out.
        const Color dot_color = tab.activity == TurnActivityState::Failed
            ? tool_status_color(ToolActivity::Status::Failed)
            : label_color;
        add_marker(single_cell("●") | color(dot_color) | ftxui::bold);
    }
    parts.push_back(
        text(std::format("{} ", fit_column(tab.label, 16))) | color(label_color));
    auto rendered = hbox(std::move(parts));
    if (tab.active) {
        rendered = std::move(rendered) | ftxui::bold | bgcolor(FillYellowDark);
    }
    return rendered;
}

// The summary is rendered as two parts so the MCP count can be clicked.
std::string format_runtime_status_prefix(std::string_view provider_name,
                                         std::string_view model_name,
                                         bool has_more) {
    return std::format(
        "provider: {}  —  model: {}{}",
        provider_name,
        model_name.empty() ? "<provider default>" : model_name,
        has_more ? "  —  " : "");
}

std::string format_mcp_status_label(int mcp_server_count) {
    return std::format("MCP servers: {}", mcp_server_count);
}

Elements split_status_words(const std::string& prefix) {
    Elements words;
    std::size_t start = 0;
    while (start < prefix.size()) {
        const auto end = prefix.find(' ', start);
        const auto token_end = end == std::string::npos ? prefix.size() : end + 1;
        words.push_back(text(prefix.substr(start, token_end - start)));
        start = token_end;
    }
    return words;
}

/// Summary whose MCP label is the trigger of the MCP servers popover. `wrap`
/// breaks at word boundaries like a paragraph; otherwise it stays on one line.
Element render_runtime_status_summary(std::string_view provider_name,
                                      std::string_view model_name,
                                      int mcp_server_count,
                                      const PopoverTrigger& mcp_servers_trigger,
                                      bool wrap) {
    const bool has_mcp = mcp_server_count > 0;
    const std::string prefix = format_runtime_status_prefix(provider_name, model_name, has_mcp);
    if (!has_mcp) {
        if (!wrap) {
            return text(prefix) | color(ColorText);
        }
        return flexbox(split_status_words(prefix)) | color(ColorText) | xflex;
    }
    auto mcp_label = render_popover_trigger(format_mcp_status_label(mcp_server_count),
                                            mcp_servers_trigger);
    if (!wrap) {
        return hbox({text(prefix), std::move(mcp_label)}) | color(ColorText);
    }
    Elements words = split_status_words(prefix);
    words.push_back(std::move(mcp_label));
    return flexbox(std::move(words)) | color(ColorText) | xflex;
}

/// "🤖 AGENTS.md, FILO.md ▾": the trigger of the agent-instructions popover.
/// The padding stays outside the clickable area.
Element render_context_sources_trigger(std::string_view label, const PopoverTrigger& trigger) {
    return hbox({
        text(" "),
        render_popover_trigger(std::format("🤖 {}", label), trigger),
        text(" "),
    }) | color(ColorTextSecondary);
}

} // namespace

std::string format_workspace_status_label(std::string_view workspace_path) {
    if (workspace_path.empty()) {
        return {};
    }

    return " " + std::string(workspace_path) + " ";
}

std::string format_security_status_label(bool sandbox_active, bool network_policy_active) {
    return sandbox_active || network_policy_active ? " 🔒" : "";
}

std::string format_runtime_status_summary(std::string_view provider_name,
                                          std::string_view model_name,
                                          int mcp_server_count) {
    const std::string prefix =
        format_runtime_status_prefix(provider_name, model_name, mcp_server_count > 0);
    if (mcp_server_count <= 0) {
        return prefix;
    }
    return prefix + format_mcp_status_label(mcp_server_count);
}

std::string format_model_status_badge(std::string_view provider_name,
                                      std::string_view model_name,
                                      std::string_view effort_level) {
    std::string label(model_name.empty() ? "<provider default>" : model_name);
    if (!provider_name.empty()) {
        label = std::format("{} · {}", provider_name, label);
    }
    if (!effort_level.empty()) {
        // `/effort off` is stored as `none` for the wire layer; show the user-
        // facing command name so the footer matches what they typed.
        const std::string_view effort_display =
            (effort_level == "none") ? "off" : effort_level;
        label += std::format(" · {}", effort_display);
    }
    return " " + label + " ";
}

std::string format_provider_setup_hint(std::string_view provider_name,
                                       std::string_view api_key,
                                       std::string_view auth_type) {
    const std::string normalized_auth =
        core::utils::str::to_lower_ascii_copy(auth_type);
    const bool grok_oauth = normalized_auth == "oauth_xai"
        || normalized_auth == "oauth_grok";

    if (provider_name.starts_with("grok") && api_key.empty() && !grok_oauth) {
        return "Set XAI_API_KEY to start chatting with Grok.\n"
               "Get a key at: console.x.ai  (sign up → API Keys)\n"
               "Grok presets: grok (default), grok-4-5, grok-4, grok-4-fast, grok-reasoning, grok-fast, grok-mini\n";
    }
    if (provider_name.starts_with("minimax-m-plan") && api_key.empty()) {
        return "Run `filo --auth minimax` and paste your dedicated Subscription Key.\nUsage: "
            + std::string(core::llm::kMiniMaxPlanConsoleUrl) + "\n";
    }
    if (provider_name.starts_with("qwen-token-plan") && api_key.empty()) {
        return "Run `filo --auth qwen` and paste your dedicated Token Plan API key.\n"
               "Alternatively set QWEN_TOKEN_PLAN_API_KEY. Do not use a pay-as-you-go or Coding Plan key.\n"
               "Usage: https://home.qwencloud.com/token-plan\n";
    }
    if (provider_name.starts_with("qwen-coding") && api_key.empty()) {
        return "Run `filo --auth qwen-coding` and paste your Qwen Coding Plan API key.\n"
               "Alternatively set QWEN_CODING_PLAN_API_KEY. Endpoint: coding.dashscope.aliyuncs.com.\n"
               "This is not the Token Plan or public DashScope key.\n";
    }
    if (provider_name.starts_with("qwen-subscription")) {
        // Account sign-in, never an API key.
        return normalized_auth == "oauth_qwen_subscription"
            ? std::string{}
            : "Run `filo --auth qwen-subscription` to sign in with your Qwen account "
              "(Plus or Pro plan).\n";
    }
    if ((provider_name == "qwen" || provider_name.starts_with("qwen-"))
        && api_key.empty()) {
        return "Run `filo --auth dashscope` and paste a Qwen API key, or set QWEN_API_KEY.\n"
               "For Coding Plan use `filo --auth qwen-coding` instead.\n";
    }
    return {};
}

std::string format_subscription_token_usage(
    const core::llm::TokenUsage& usage,
    bool has_usage_windows,
    double plan_credits) {
    if (!usage.has_data()) return {};

    const core::budget::formatters::CompactTokenCountFormatter formatter;
    std::string label = std::format(
        "↑{} ↓{}",
        formatter.format(usage.prompt_tokens),
        formatter.format(usage.completion_tokens));
    if (!has_usage_windows && usage.cached_prompt_tokens > 0) {
        label += " C:" + formatter.format(usage.cached_prompt_tokens);
    }
    if (!has_usage_windows && usage.reasoning_tokens > 0) {
        label += " R:" + formatter.format(usage.reasoning_tokens);
    }
    if (plan_credits > 0.0) {
        label += " · " + formatter.format(std::llround(plan_credits)) + " cr";
    }
    return label;
}

Element render_turn_activity_indicator(TurnActivityState state,
                                       bool animate,
                                       std::size_t tick) {
    if (state == TurnActivityState::Idle) {
        return text("");
    }

    // Finished work settles on the same outcome glyph used by completed tool
    // calls and subagents: a tick on success, a cross when the turn was
    // cancelled or ended with an error.
    if (state == TurnActivityState::Completed || state == TurnActivityState::Failed) {
        const auto status = settled_tool_status(state);
        return hbox({
            text(" "),
            text(std::string(tool_status_icon(status)))
                | color(tool_status_color(status))
                | ftxui::bold
                | size(WIDTH, EQUAL, 1),
        });
    }

    // While the turn runs, spin the same quadrant-filling circle as the tool
    // call rows so every activity glyph in the UI moves in lockstep; a turn
    // that only waits for forks or a subagent holds still, as its cards do.
    return hbox({
        text(" "),
        single_cell(turn_signal_glyph(state, animate, tick))
            | color(ColorYellowBright)
            | ftxui::bold,
    });
}

Element render_startup_banner_panel(std::string_view provider_name,
                                    std::string_view model_name,
                                    int mcp_server_count,
                                    std::string_view context_sources_label,
                                    std::string_view provider_setup_hint,
                                    std::string_view clock_label,
                                    const std::vector<ThreadTab>& thread_tabs,
                                    std::vector<Box>* thread_tab_hitboxes,
                                    const PopoverTrigger& context_sources_trigger,
                                    bool animate,
                                    std::size_t tick,
                                    const PopoverTrigger& mcp_servers_trigger) {
    if (context_sources_trigger.hitbox) {
        *context_sources_trigger.hitbox = kEmptyBox;
    }
    if (mcp_servers_trigger.hitbox) {
        *mcp_servers_trigger.hitbox = kEmptyBox;
    }
    static constexpr std::array<std::string_view, 6> kBannerLogoLines = {
        "  ███████╗██╗██╗      ██████╗",
        "  ██╔════╝██║██║     ██╔═══██╗",
        "  █████╗  ██║██║     ██║   ██║",
        "  ██╔══╝  ██║██║     ██║   ██║",
        "  ██║     ██║███████╗╚██████╔╝",
        "  ╚═╝     ╚═╝╚══════╝ ╚═════╝",
    };

    Elements rows;
    rows.reserve(kBannerLogoLines.size() + 6);

    // The logo anchors the top-left of the banner. A live clock is pinned to
    // the opposite top-right corner: the logo block sets the row height and the
    // single-line clock is top-aligned within that hbox, so it lands on the
    // first row. In multi-thread mode the context-source label moves into the
    // same right-hand column, directly below the clock, leaving the summary
    // row exclusively for runtime metadata and thread tabs. With one thread,
    // the original bottom-row placement is preserved.
    Elements logo_rows;
    logo_rows.reserve(kBannerLogoLines.size());
    for (const auto line : kBannerLogoLines) {
        logo_rows.push_back(render_banner_logo_line(line));
    }
    Element clock = clock_label.empty()
        ? emptyElement()
        : text(std::string(clock_label) + " ") | color(ColorTextSecondary)
            | ftxui::align_right;

    const bool show_thread_tabs = thread_tabs.size() > 1;
    if (thread_tab_hitboxes) {
        thread_tab_hitboxes->clear();
        if (show_thread_tabs) {
            thread_tab_hitboxes->resize(thread_tabs.size());
        }
    }
    Element rendered_thread_tabs = emptyElement();
    if (show_thread_tabs) {
        Elements tabs;
        for (std::size_t i = 0; i < thread_tabs.size(); ++i) {
            auto rendered = render_thread_tab(thread_tabs[i], i + 1, animate, tick);
            if (thread_tab_hitboxes) {
                rendered = std::move(rendered) | reflect((*thread_tab_hitboxes)[i]);
            }
            tabs.push_back(std::move(rendered));
        }
        rendered_thread_tabs = hbox(std::move(tabs)) | ftxui::align_right;
    }
    Elements banner_right_column{std::move(clock)};
    if (show_thread_tabs && !context_sources_label.empty()) {
        banner_right_column.push_back(
            render_context_sources_trigger(context_sources_label, context_sources_trigger)
            | ftxui::align_right);
    }
    rows.push_back(hbox({
        vbox(std::move(logo_rows)),
        filler(),
        vbox(std::move(banner_right_column)),
    }));

    rows.push_back(text(""));
    if (!context_sources_label.empty() || show_thread_tabs) {
        Elements summary_row{
            render_runtime_status_summary(provider_name, model_name, mcp_server_count,
                                          mcp_servers_trigger, /*wrap=*/false),
            filler(),
        };
        if (!show_thread_tabs && !context_sources_label.empty()) {
            summary_row.push_back(
                render_context_sources_trigger(context_sources_label, context_sources_trigger));
        }
        if (show_thread_tabs) {
            summary_row.push_back(std::move(rendered_thread_tabs));
        }
        rows.push_back(hbox(std::move(summary_row)));
    } else {
        rows.push_back(render_runtime_status_summary(
            provider_name, model_name, mcp_server_count, mcp_servers_trigger, /*wrap=*/true));
    }

    const auto hint_lines = split_lines(std::string(provider_setup_hint));
    for (const auto& line : hint_lines) {
        if (line.empty()) {
            continue;
        }
        rows.push_back(paragraph(line) | color(ColorTextSecondary) | xflex);
    }

    return vbox(std::move(rows)) | UiBorder(ColorYellowDark);
}

Element render_default_prompt_panel(Element input_line,
                                    std::string_view) {
    return vbox({
        separator() | color(graphic(ColorYellowBright)),
        make_prompt_box(std::move(input_line), ColorYellowBright) | xflex
    });
}

Element render_prompt_box(Element input_line,
                          Color accent) {
    return make_prompt_box(std::move(input_line), accent);
}

Element render_command_prompt_panel(const std::vector<CommandSuggestion>& suggestions,
                                    int selected_index,
                                    Element input_line,
                                    std::string_view input_text) {
    std::vector<Element> rows;
    rows.reserve(suggestions.size());
    for (std::size_t i = 0; i < suggestions.size(); ++i) {
        rows.push_back(make_command_selection_row(
            suggestions[i],
            static_cast<int>(i) == selected_index));
    }

    return render_picker_panel("COMMANDS",
                               std::move(rows),
                               std::move(input_line),
                               input_text,
                               selected_index,
                               kCommandPickerMaxDisplayRows,
                               "↑↓ navigate  ↵ run  Tab complete");
}

Element render_mention_prompt_panel(const std::vector<MentionSuggestion>& suggestions,
                                    int selected_index,
                                    Element input_line,
                                    std::string_view input_text) {
    std::vector<Element> rows;
    rows.reserve(suggestions.size());
    // Compact single-line format: "[d] path/"  or  "    path/file.cpp"
    for (std::size_t i = 0; i < suggestions.size(); ++i) {
        const auto& s = suggestions[i];
        const bool sel = static_cast<int>(i) == selected_index;

        // Type badge: "d" for directory, space for file — keeps paths aligned.
        const std::string badge = s.is_directory ? " d " : "   ";

        auto row = hbox({
            text(badge)
                | color(s.is_directory
                    ? (sel ? Color{Color::Black} : static_cast<Color>(ColorYellowBright))
                    : Color{ColorTextMuted}),
            text(s.display_path)
                | color(sel ? Color{Color::Black} : ColorText)
                | xflex,
        });

        rows.push_back(sel ? (row | bgcolor(FillYellowDark))
                           : row);
    }

    return render_picker_panel("FILES", std::move(rows), std::move(input_line),
                               input_text, selected_index);
}

Element render_inline_command_prompt_panel(
    const std::vector<core::commands::InlineCommandSuggestion>& suggestions,
    int selected_index,
    std::string_view title,
    Element input_line,
    std::string_view input_text) {
    std::vector<Element> rows;
    rows.reserve(suggestions.size());
    for (std::size_t i = 0; i < suggestions.size(); ++i) {
        const auto& suggestion = suggestions[i];
        auto row = hbox({
            text(suggestion.current ? " ● " : "   ") | color(ColorPromptCommand),
            text(suggestion.insertion) | ftxui::bold | size(WIDTH, GREATER_THAN, 12),
            text("  "),
            text(suggestion.description) | color(ColorTextMuted) | xflex,
        });
        rows.push_back(static_cast<int>(i) == selected_index
                           ? std::move(row) | color(ColorPromptCommand) | bgcolor(TintPromptCommand)
                           : std::move(row) | color(ColorText));
    }

    return render_picker_panel(title,
                               std::move(rows),
                               std::move(input_line),
                               input_text,
                               selected_index,
                               kPickerMaxDisplayRows,
                               "↑↓ navigate  ↵/Tab insert · applied on send",
                               ColorPromptCommand,
                               FillPromptCommand);
}

namespace {

// Title spans with every query term emphasised. Matching is byte-wise on the
// ASCII-lowercased title, so spans always split on UTF-8 boundaries.
Elements highlighted_title(std::string_view title,
                           const std::vector<std::string>& terms,
                           bool selected) {
    const std::string lowered = core::utils::str::to_lower_ascii_copy(title);
    std::vector<bool> marked(title.size(), false);
    for (const std::string& needle : terms) {
        for (std::size_t at = lowered.find(needle); at != std::string::npos;
             at = lowered.find(needle, at + needle.size())) {
            std::fill_n(marked.begin() + static_cast<std::ptrdiff_t>(at), needle.size(), true);
        }
    }

    const Color base = selected ? Color{Color::Black} : ColorText;
    const Color accent = selected ? Color::Black : static_cast<Color>(ColorYellowBright);
    Elements spans;
    std::size_t start = 0;
    while (start < title.size()) {
        std::size_t end = start;
        while (end < title.size() && marked[end] == marked[start]) ++end;
        auto span = text(std::string(title.substr(start, end - start))) | ftxui::bold;
        spans.push_back(marked[start] ? (std::move(span) | color(accent) | underlined)
                                      : (std::move(span) | color(base)));
        start = end;
    }
    return spans;
}

} // namespace

Element render_session_reference_prompt_panel(
    const std::vector<core::session::SessionReferenceSuggestion>& suggestions,
    int selected_index,
    std::string_view query,
    bool enter_accepts,
    Element input_line,
    std::string_view input_text) {
    // Two lines per conversation: what it was about and how much happened,
    // then where it lives and exactly when.
    constexpr int kTitleWidth = 72;
    constexpr int kVisibleConversations = 5;
    const auto now = std::chrono::system_clock::now();
    const auto terms = core::session::session_reference_terms(query);

    std::vector<Element> rows;
    rows.reserve(suggestions.size());
    for (std::size_t i = 0; i < suggestions.size(); ++i) {
        const auto& s = suggestions[i];
        const bool sel = static_cast<int>(i) == selected_index;
        const Color muted = sel ? Color{Color::Black} : ColorTextMuted;
        const Color soft = sel ? Color{Color::Black} : ColorTextSecondary;

        const std::string title = core::utils::str::trim_trailing(fit_column(s.title, kTitleWidth), ' ');
        const std::string turns = s.turn_count == 1
            ? std::string("1 turn")
            : std::format("{} turns", s.turn_count);

        Elements details;
        details.push_back(text("   "));
        details.push_back(text(s.session_id)
                          | color(sel ? Color{Color::Black} : static_cast<Color>(ColorYellowDark)));
        // The positional shortcut, so `#2` is discoverable from the list.
        if (s.ordinal > 0) {
            details.push_back(text(std::format("  #{}", s.ordinal)) | color(soft));
        }
        for (const std::string& part : {s.project, s.model}) {
            if (part.empty()) continue;
            details.push_back(text("  ·  ") | color(muted));
            details.push_back(text(part) | color(muted));
        }
        details.push_back(filler());
        details.push_back(text(core::session::format_session_moment(s.last_active_at, now))
                          | color(soft));
        details.push_back(text(" "));

        auto row = vbox({
            hbox({
                text(sel ? " ▸ " : "   ")
                    | color(sel ? Color{Color::Black} : static_cast<Color>(ColorYellowBright)),
                hbox(highlighted_title(title, terms, sel)) | xflex,
                text(turns) | color(muted),
                text("  "),
                text(fit_column_right(core::session::format_session_age(s.last_active_at, now), 9))
                    | color(soft),
                text(" "),
            }),
            hbox(std::move(details)),
        });
        rows.push_back(sel ? (std::move(row) | bgcolor(FillYellowDark)) : std::move(row));
    }

    return render_picker_panel("CONVERSATIONS",
                               std::move(rows),
                               std::move(input_line),
                               input_text,
                               selected_index,
                               kVisibleConversations,
                               enter_accepts ? "↑↓ navigate  ↵/Tab reference  Esc dismiss"
                                             : "↑↓ navigate  Tab reference  ↵ send  Esc dismiss");
}

Element render_permission_prompt_panel(std::string_view tool_name,
                                       std::string_view args_preview,
                                       const ToolDiffPreview& diff_preview,
                                       std::string_view allow_label,
                                       int selected_index,
                                       std::string_view origin_label) {
    const auto option_once = make_selection_row(
        "[1] Yes",
        "Run this tool call now.",
        selected_index == 0,
        FillWarn);
    const auto option_always = make_selection_row(
        std::format("[2] Yes, don't ask again for {}", allow_label),
        "Auto-approve matching calls for the rest of this session.",
        selected_index == 1,
        FillWarn);
    const auto option_yolo = make_selection_row(
        "[3] Yes, enable YOLO mode",
        "Auto-approve ALL sensitive tools for this session.",
        selected_index == 2,
        FillWarn);
    const auto option_reject = make_selection_row(
        "[4] No, suggest something",
        "Reject this call and tell Filo what to do instead.",
        selected_index == 3,
        FillWarn);

    auto preview_box = vbox({
        hbox({ text("Tool") | dim, filler(), text(core::tools::ToolManager::get_instance()
            .get_tool_title(std::string(tool_name)).value_or(std::string(tool_name)))
            | ftxui::bold | color(ColorYellowBright) }),
        separator(),
        render_permission_fields(tool_name, args_preview)
    }) | UiBorder(ColorYellowDark);

    std::vector<Element> children = {
        hbox({
            text("\xe2\x9a\xa0 WARNING ") | ftxui::bold | color(ColorWarn),
            // Optional origin label. Isolation is owned by ThreadModalHost;
            // the overlay only paints on the thread that asked.
            !origin_label.empty()
                ? text(std::format("thread: {}", origin_label))
                      | ftxui::bold | color(ColorYellowBright)
                : text(""),
            filler(),
            text("Up/Down: select  Enter: confirm  1/Y  2/A  3  4/N")
                | color(ColorTextMuted)
        }),
        separator(),
        text(permission_intent_message(tool_name))
            | color(ColorText),
        filler(),
        preview_box,
    };

    if (!diff_preview.empty()) {
        children.push_back(filler());
        children.push_back(render_permission_diff_preview(diff_preview));
    }

    children.push_back(filler());
    children.push_back(option_once);
    children.push_back(option_always);
    children.push_back(option_yolo);
    children.push_back(option_reject);
    children.push_back(filler());
    children.push_back(text("Esc / 4 / N rejects.  Ctrl+Y toggles YOLO globally.") | dim);

    return vbox(std::move(children))
        | UiBorder(ColorWarn)
        | size(HEIGHT, GREATER_THAN, 14);
}

Element render_model_selection_panel(int selected_index,
                                     std::string_view manual_description,
                                     std::string_view router_description,
                                     std::string_view auto_description,
                                     std::string_view router_policy,
                                     bool router_available,
                                     bool local_model_available) {
    const auto manual_option = make_selection_row(
        "[1] Manual",
        manual_description,
        selected_index == 0,
        FillYellowDark);

    const std::string router_label = router_available
        ? std::format("[2] Router ({})", router_policy.empty() ? "policy not set" : router_policy)
        : "[2] Router (unavailable)";

    const auto router_option = make_selection_row(
        router_label,
        router_description,
        selected_index == 1,
        router_available ? Color{FillYellowDark} : Color{FillSelection});

    const std::string auto_label = router_available
        ? "[3] Auto"
        : "[3] Auto (unavailable — needs router)";

    const auto auto_option = make_selection_row(
        auto_label,
        auto_description,
        selected_index == 2,
        router_available ? Color{FillYellowDark} : Color{FillSelection});

    return vbox({
        hbox({
            text(" SELECT MODEL ") | ftxui::bold | color(Color::Black) | bgcolor(FillYellowBright),
            filler(),
            text("Up/Down: select  Enter: confirm  1/2/3: quick choose")
                | color(ColorTextMuted)
        }),
        separator(),
        text("Choose how Filo routes model calls for this session.") | color(ColorText),
        filler(),
        manual_option,
        router_option,
        auto_option,
        filler(),
        text("Tip: /model manual, /model router, /model auto, or /model <provider>.") | dim,
        local_model_available
            ? (text("L: browse local GGUF files   Esc: close") | dim)
            : (text("Esc closes this panel.") | dim),
    }) | UiBorder(ColorYellowBright) | size(HEIGHT, GREATER_THAN, 14);
}

Element render_model_provider_picker_panel(
    const std::vector<ModelProviderPickerRow>& providers,
    int selected_index,
    bool local_model_available,
    bool previous_model_available,
    std::string_view purpose) {
    std::vector<Element> rows;
    const auto [first, last] = picker_visible_range(
        static_cast<int>(providers.size()), selected_index, kCommandPickerMaxDisplayRows);
    if (first > 0) rows.push_back(text(std::format("↑ {} more above", first)) | dim);
    for (int index = first; index < last; ++index) {
        const auto i = static_cast<std::size_t>(index);
        const auto& provider = providers[i];
        std::string label = std::format("[{}] {}", i + 1, provider.name);
        if (provider.active) {
            label += " (active)";
        }
        rows.push_back(make_selection_row(
            label,
            provider.description,
            selected_index == static_cast<int>(i),
            provider.credentials_missing
                ? Color{FillSelection}
                : Color{FillYellowDark}));
    }
    if (last < static_cast<int>(providers.size())) {
        rows.push_back(text(std::format("↓ {} more below", providers.size() - last)) | dim);
    }

    return vbox({
        hbox({
            text(" MODEL PROVIDER ") | ftxui::bold | color(Color::Black) | bgcolor(FillYellowBright),
            filler(),
            text("Up/Down: select  Enter: models  1-9: quick choose")
                | color(ColorTextMuted)
        }),
        separator(),
        text(purpose.empty() ? std::string("Select a provider to choose a model.")
                             : std::string(purpose)) | color(ColorText),
        filler(),
        vbox(std::move(rows)),
        filler(),
        text(std::string(previous_model_available ? "Ctrl+P: previous model   " : "")
             + (local_model_available ? "L: browse local GGUF files   " : "")
             + "Esc: close") | dim,
    }) | UiBorder(ColorYellowBright)
      | size(HEIGHT, GREATER_THAN, std::max(12, (last - first) * 2 + 6));
}

namespace {

std::string provider_model_picker_key_hints(const ProviderModelPickerKeys& keys) {
    std::string hints;
    if (keys.older_model) {
        hints += "Ctrl+P: previous model   ";
    }
    if (keys.newer_model) {
        hints += "Ctrl+N: newer model   ";
    }
    if (keys.compact_then_switch) {
        hints += "c: compact, then switch   ";
    }
    hints += keys.older_model ? "←: all providers   Esc: " : "←/Ctrl+P: all providers   Esc: ";
    hints += keys.escape_returns_to_providers ? "providers" : "close";
    return hints;
}

} // namespace

Element render_provider_model_picker_panel(
    std::string_view provider_name,
    const std::vector<ModelPickerRow>& models,
    int selected_index,
    const ProviderModelPickerKeys& keys,
    std::string_view purpose) {
    std::vector<Element> rows;
    // Rendering the entire catalog lets vbox shrink descriptions to zero
    // height when the models outgrow the terminal. Bound the viewport and
    // move it with selection, as in the command and option pickers.
    const auto [first, last] = picker_visible_range(
        static_cast<int>(models.size()), selected_index, kCommandPickerMaxDisplayRows);
    if (first > 0) rows.push_back(text(std::format("↑ {} more above", first)) | dim);
    for (int index = first; index < last; ++index) {
        const auto i = static_cast<std::size_t>(index);
        const auto& model = models[i];
        std::string label = std::format("[{}] {}", i + 1, model.id);
        if (model.active) {
            label += " (active)";
        } else if (model.previous) {
            label += " (previous)";
        } else if (model.provider_default) {
            label += " (default)";
        }
        if (!model.cache_hint.empty()) {
            label += "  · " + model.cache_hint;
        }
        rows.push_back(make_selection_row(
            label,
            model.description,
            selected_index == static_cast<int>(i),
            model.credentials_missing
                ? Color{FillSelection}
                : Color{FillYellowDark}));
    }
    if (last < static_cast<int>(models.size())) {
        rows.push_back(text(std::format("↓ {} more below", models.size() - last)) | dim);
    }

    return vbox({
        hbox({
            text(" MODEL ") | ftxui::bold | color(Color::Black) | bgcolor(FillYellowBright),
            text("  " + std::string(provider_name)) | ftxui::bold | color(ColorYellowBright),
            filler(),
            text(purpose.empty() ? "Up/Down: select  Enter: switch  1-9: quick choose"
                                 : "Up/Down: select  Enter: choose  1-9: quick choose")
                | color(ColorTextMuted)
        }),
        separator(),
        text(purpose.empty() ? std::format("Select a {} model.", provider_name)
                             : std::string(purpose)) | color(ColorText),
        filler(),
        vbox(std::move(rows)),
        filler(),
        text(provider_model_picker_key_hints(keys)) | dim,
    }) | UiBorder(ColorYellowBright)
      | size(HEIGHT, GREATER_THAN, std::max(12, (last - first) * 2 + 6));
}

Element render_option_selection_panel(std::string_view title,
                                      const std::vector<OptionPickerRow>& options,
                                      int selected_index,
                                      std::string_view current_value,
                                      std::string_view help_text) {
    std::vector<Element> rows;
    rows.reserve(options.size());
    const std::string current = current_value.empty()
        ? std::string("<unset>")
        : std::string(current_value);
    const auto [first, last] = picker_visible_range(
        static_cast<int>(options.size()), selected_index, kCommandPickerMaxDisplayRows);
    if (first > 0) rows.push_back(text(std::format("↑ {} more above", first)) | dim);
    for (int index = first; index < last; ++index) {
        const auto i = static_cast<std::size_t>(index);
        const auto& option = options[i];
        std::string label = std::format("[{}] {}", i + 1, option.label);
        if (option.active) {
            label += " (active)";
        }
        rows.push_back(make_selection_row(
            label,
            option.description,
            selected_index == static_cast<int>(i),
            FillYellowDark));
    }
    if (last < static_cast<int>(options.size())) {
        rows.push_back(text(std::format("↓ {} more below", options.size() - last)) | dim);
    }

    return vbox({
        hbox({
            text(" " + std::string(title) + " ") | ftxui::bold | color(Color::Black) | bgcolor(FillYellowBright),
            filler(),
            text(std::format(
                "Up/Down: select  Enter: confirm  1-{}: quick choose",
                std::min<std::size_t>(options.size(), 9)))
                | color(ColorTextMuted)
        }),
        separator(),
        text(std::format("Current: {}", current)) | color(ColorText),
        filler(),
        vbox(std::move(rows)),
        filler(),
        help_text.empty()
            ? (text("Esc closes this panel.") | dim)
            : (paragraph(std::string(help_text)) | dim),
    }) | UiBorder(ColorYellowBright) | size(HEIGHT, GREATER_THAN, 14);
}

Element render_provider_selection_panel(const std::vector<std::string>& providers,
                                        int selected_index) {
    std::vector<Element> rows;
    rows.reserve(providers.size());
    for (std::size_t i = 0; i < providers.size(); ++i) {
        const bool sel = (static_cast<int>(i) == selected_index);
        auto row = hbox({
            text(std::format(" [{}] ", i + 1)) | color(ColorYellowBright),
            text(providers[i]) | ftxui::bold
        });
        rows.push_back(sel ? (row | bgcolor(FillYellowDark) | color(Color::Black))
                           : (row | color(ColorText)));
    }

    return vbox({
        hbox({
            text(" AUTH PROVIDER ") | ftxui::bold | color(Color::Black) | bgcolor(FillYellowBright),
            filler(),
            text("Up/Down: select  Enter: confirm  Esc: cancel") | color(ColorTextMuted)
        }),
        separator(),
        text("Select an authentication provider:") | color(ColorText),
        separator(),
        vbox(std::move(rows)),
        filler(),
        text("Esc closes this panel.") | dim
    }) | UiBorder(ColorYellowBright)
      | size(HEIGHT, GREATER_THAN, std::max(8, static_cast<int>(providers.size()) + 6));
}

Element render_authentication_recovery_panel(
    std::string_view provider_name,
    std::string_view reason,
    bool retry_safe,
    int selected_index) {
    const std::array<std::pair<std::string, std::string>, 2> options{{
        {
            retry_safe ? "Sign in and retry" : "Sign in again",
            retry_safe
                ? "Reconnect the account, then safely replay the request."
                : "Reconnect the account. The interrupted request will not be replayed.",
        },
        {
            "Not now",
            "Keep using Filo; reconnect later with /auth.",
        },
    }};

    std::vector<Element> rows;
    rows.reserve(options.size());
    for (std::size_t i = 0; i < options.size(); ++i) {
        rows.push_back(make_selection_row(
            std::format("[{}] {}", i + 1, options[i].first),
            options[i].second,
            selected_index == static_cast<int>(i),
            FillYellowDark));
    }

    const std::string title = provider_name.empty()
        ? std::string("RECONNECT ACCOUNT")
        : "RECONNECT " + std::string(provider_name);
    const std::string explanation = reason.empty()
        ? std::string("The saved session can no longer be refreshed.")
        : std::string(reason);

    return vbox({
        hbox({
            text(" " + title + " ") | ftxui::bold | color(Color::Black)
                | bgcolor(FillYellowBright),
            filler(),
            text("Up/Down: select  Enter: confirm  Esc: not now")
                | color(ColorTextMuted),
        }),
        separator(),
        text("Sign-in required") | ftxui::bold | color(ColorText),
        paragraph(explanation) | color(ColorTextSecondary),
        filler(),
        vbox(std::move(rows)),
    }) | UiBorder(ColorYellowBright) | size(HEIGHT, GREATER_THAN, 13);
}

Element render_settings_panel(std::string_view scope_label,
                              std::string_view scope_path,
                              std::string_view category_label,
                              const std::vector<SettingsPanelRow>& rows,
                              int selected_index,
                              std::string_view status_message,
                              std::string_view note,
                              int max_visible_rows) {
    Elements rendered_rows;
    rendered_rows.reserve(rows.size() + 4);
    if (!note.empty()) {
        rendered_rows.push_back(paragraph(std::string(note)) | color(ColorTextSecondary));
        rendered_rows.push_back(separator());
    }

    // A page longer than the panel scrolls with the selection, keeping the
    // rows around it in view and saying how many lie beyond either edge.
    const std::size_t total = rows.size();
    const std::size_t window = max_visible_rows > 0
        ? std::min(total, static_cast<std::size_t>(max_visible_rows))
        : total;
    const std::size_t focus = static_cast<std::size_t>(
        std::clamp(selected_index, 0, std::max(0, static_cast<int>(total) - 1)));
    const std::size_t first = std::min(focus > window / 2 ? focus - window / 2 : 0,
                                       total - window);
    const auto more = [](std::size_t count, std::string_view arrow) {
        return text(std::format("   {} {} more", arrow, count)) | color(ColorTextMuted);
    };
    if (first > 0) {
        rendered_rows.push_back(more(first, "\u2191"));
    }

    for (std::size_t i = first; i < first + window; ++i) {
        const bool selected = static_cast<int>(i) == selected_index;
        const auto& row = rows[i];
        std::string label = std::format(" [{}] {}: {}", i + 1, row.label,
                                        row.typed ? *row.typed + "\u2581" : row.value);
        std::string description = row.typed
            ? std::format("Custom value, e.g. {}.", row.custom_hint)
            : row.description;
        if (row.inherited && !row.typed) {
            description += " Current scope inherits this value.";
        }

        rendered_rows.push_back(
            make_selection_row(label,
                               description,
                               selected,
                               FillYellowDark));
    }
    if (first + window < total) {
        rendered_rows.push_back(more(total - first - window, "\u2193"));
    }

    const auto* selected_row =
        selected_index >= 0 && selected_index < static_cast<int>(rows.size())
            ? &rows[static_cast<std::size_t>(selected_index)]
            : nullptr;
    const bool typing = selected_row && selected_row->typed;
    const bool typable = selected_row && !selected_row->custom_hint.empty();
    const std::string chooser = selected_row ? selected_row->chooser : std::string{};
    const std::string hints = typing ? "Type a value  Enter: save  Esc: cancel"
        : !chooser.empty()
            ? std::format("Tab: scope  Enter: choose {}  Backspace: reset  Esc: categories", chooser)
        : typable ? "Tab: scope  Left/Right: change  E: custom  Backspace: reset  Esc: categories"
                  : "Tab: scope  Left/Right: change  Backspace: reset  Esc: categories";
    const std::string help = typing ? "Enter saves the typed value. Esc keeps the current one."
        : !chooser.empty()
            ? std::format("Enter picks the {}. Backspace resets to inherit. Esc returns to categories.",
                          chooser)
        : typable ? "Left/Right changes values. E types a custom value. Backspace resets to inherit."
                  : "Left/Right changes values. Backspace resets to inherit. Esc returns to categories.";
    return make_settings_frame(
        scope_label,
        category_label,
        scope_path,
        hints,
        help,
        status_message,
        std::move(rendered_rows),
        std::max(10, static_cast<int>(window) * 2 + (note.empty() ? 6 : 8)));
}

Element render_settings_categories_panel(std::string_view scope_label,
                                         std::string_view scope_path,
                                         const std::vector<SettingsCategoryRow>& categories,
                                         int selected_index,
                                         std::string_view status_message) {
    Elements rendered_rows;
    rendered_rows.reserve(categories.size());

    for (std::size_t i = 0; i < categories.size(); ++i) {
        const auto& category = categories[i];
        std::string label = std::format(" [{}] {}", i + 1, category.name);
        if (!category.summary.empty()) {
            label += "  ·  " + category.summary;
        }
        rendered_rows.push_back(
            make_selection_row(label,
                               category.description,
                               selected_index == static_cast<int>(i),
                               FillYellowDark));
    }

    return make_settings_frame(
        scope_label,
        {},
        scope_path,
        "Tab: scope  Enter: open  Esc: close",
        "Enter opens a category. Tab switches scope. Esc closes.",
        status_message,
        std::move(rendered_rows),
        std::max(10, static_cast<int>(categories.size()) * 2 + 6));
}

Element render_local_model_picker_panel(std::string_view current_dir,
                                        const std::vector<LocalModelEntry>& entries,
                                        int selected_index) {
    constexpr int kMaxVisible = 12;
    const int total = static_cast<int>(entries.size());

    std::vector<Element> visible_rows;
    if (total == 0) {
        visible_rows.push_back(text("  No .gguf files or subdirectories found here.") | dim);
    } else {
        const int scroll_offset = std::clamp(kMaxVisible / 2, 0, 3);
        const int view_start = std::clamp(selected_index - scroll_offset, 0,
                                          std::max(0, total - kMaxVisible));
        const int view_end = std::min(total, view_start + kMaxVisible);
        const int above = view_start;
        const int below = total - view_end;

        if (above > 0) {
            visible_rows.push_back(hbox({
                text(" \xe2\x86\x91 ") | color(ColorYellowDark),
                text(std::format("{} more above", above)) | color(ColorTextMuted) | dim | xflex
            }));
        }
        for (int i = view_start; i < view_end; ++i) {
            const auto& e = entries[static_cast<std::size_t>(i)];
            const bool sel = (i == selected_index);
            const std::string badge = e.is_directory ? " d " : "   ";
            auto row = hbox({
                text(badge) | color(e.is_directory
                    ? (sel ? Color{Color::Black} : static_cast<Color>(ColorYellowBright))
                    : Color{ColorTextMuted}),
                text(e.name) | color(sel ? Color{Color::Black} : ColorText) | xflex,
            });
            visible_rows.push_back(sel ? (row | bgcolor(FillYellowDark)) : row);
        }
        if (below > 0) {
            visible_rows.push_back(hbox({
                text(" \xe2\x86\x93 ") | color(ColorYellowDark),
                text(std::format("{} more below", below)) | color(ColorTextMuted) | dim | xflex
            }));
        }
    }

    return vbox({
        hbox({
            text(" LOCAL MODEL ") | ftxui::bold | color(Color::Black) | bgcolor(FillYellowBright),
            filler(),
            text("\xe2\x86\x91\xe2\x86\x93  Enter: open/select  Esc: go up / close") | color(ColorTextMuted)
        }),
        separator(),
        text(std::format("  {}", current_dir)) | color(ColorTextSecondary) | dim,
        separator(),
        vbox(std::move(visible_rows)),
        filler(),
        text("d = directory   Select a .gguf file to use as the local model.") | dim,
    }) | UiBorder(ColorYellowBright)
      | size(HEIGHT, GREATER_THAN, 12);
}

Element render_session_picker_panel(
    const std::vector<core::session::SessionInfo>& filtered,
    int selected_index,
    SessionPickerResource resource,
    std::string_view current_session_id,
    std::string_view query,
    bool filter_active,
    bool rename_active,
    std::string_view rename_buffer,
    std::string_view status_message,
    const std::unordered_set<std::string>& running_session_ids) {
    // Fixed display-width columns keep every row lined up regardless of how
    // long individual ids, titles, provider or model strings are.
    constexpr int kMarkerWidth = 3;
    constexpr int kIdWidth     = 8;
    constexpr int kTitleWidth  = 36;
    constexpr int kTimeWidth   = 12;
    constexpr int kDirWidth    = 18;
    constexpr int kModelWidth  = 22;
    constexpr int kTurnsWidth  = 5;
    constexpr std::string_view kGap = "  ";

    const auto header_cell = [](std::string_view label, int width, bool right = false) {
        return text(right ? fit_column_right(label, width) : fit_column(label, width))
               | color(ColorTextMuted);
    };

    const bool browsing_threads =
        resource == SessionPickerResource::ActiveThreads;
    const std::string_view title = browsing_threads ? " THREADS " : " SESSIONS ";
    const std::string_view browse_help = browsing_threads
        ? "↑↓ · Enter switch · N new · R rename · C close · / filter · Esc"
        : "↑↓  ·  Enter resume  ·  Del delete  ·  / filter  ·  Esc";

    Elements chrome = {
        hbox({
            text(std::string{title}) | ftxui::bold | color(Color::Black)
                | bgcolor(FillYellowBright),
            text(filtered.empty()
                     ? "  empty"
                     : std::format("  {} of {}",
                                   std::clamp(selected_index, 0,
                                              std::max(0, static_cast<int>(filtered.size()) - 1)) + 1,
                                   filtered.size()))
                | color(ColorTextSecondary),
            filler(),
            text(rename_active
                     ? "Enter save  ·  Esc cancel"
                     : filter_active
                         ? "type to filter  ·  Enter/Esc done"
                         : std::string{browse_help})
                | color(ColorTextMuted),
        }),
        separator(),
    };

    if (filter_active || !query.empty()) {
        chrome.push_back(hbox({
            text(filter_active ? " Filter: " : " Filtered: ") | color(ColorYellowBright),
            text(std::string{query}) | color(ColorText),
            text(filter_active ? "█" : "") | color(ColorYellowBright),
            filler(),
        }));
    }
    if (rename_active) {
        chrome.push_back(hbox({
            text(" Rename: ") | color(ColorYellowBright),
            text(std::string{rename_buffer}) | color(ColorText),
            text("█") | color(ColorYellowBright),
            filler(),
        }));
    }
    if (!status_message.empty() && !rename_active && !filter_active) {
        chrome.push_back(text(std::format("  {}", status_message)) | color(ColorTextSecondary));
    }

    if (filtered.empty()) {
        const std::string empty_message = query.empty()
            ? (browsing_threads
                   ? "  No active threads. Press N (or Ctrl+N) to start one."
                   : "  No saved sessions yet.")
            : (browsing_threads
                   ? "  No active threads match this filter."
                   : "  No saved sessions match this filter.");
        chrome.push_back(text(empty_message)
                         | color(ColorText));
        chrome.push_back(text(browsing_threads
                                  ? "  /threads switches live work; N creates another active thread."
                                  : "  Sessions are stored automatically once a conversation starts.")
                         | dim);
        chrome.push_back(filler());
        return vbox(std::move(chrome)) | UiBorder(ColorYellowBright)
               | size(HEIGHT, EQUAL, 12);
    }

    const int total = static_cast<int>(filtered.size());
    const int selected = std::clamp(selected_index, 0, total - 1);
    const auto now = std::chrono::system_clock::now();
    const auto groups = core::session::group_threads_by_recency(filtered, now);

    // Build a flat render list interleaved with group headers, tracking which
    // flat row maps to which filtered index for viewport centering.
    struct RenderRow {
        bool is_header = false;
        std::string header_label;
        int filtered_index = -1;
    };
    std::vector<RenderRow> rows;
    rows.reserve(filtered.size() + groups.size());
    int selected_row = 0;
    for (const auto& group : groups) {
        rows.push_back(RenderRow{
            .is_header = true,
            .header_label = group.label,
        });
        for (const std::size_t idx : group.indices) {
            if (static_cast<int>(idx) == selected) {
                selected_row = static_cast<int>(rows.size());
            }
            rows.push_back(RenderRow{
                .is_header = false,
                .header_label = {},
                .filtered_index = static_cast<int>(idx),
            });
        }
    }

    const int max_visible = 10;
    const int row_total = static_cast<int>(rows.size());
    const int start_idx = std::max(0, std::min(selected_row - max_visible / 2,
                                               std::max(0, row_total - max_visible)));
    const int end_idx = std::min(start_idx + max_visible, row_total);

    Elements visible_rows;
    visible_rows.reserve(static_cast<std::size_t>(end_idx - start_idx) + 2);

    for (int ri = start_idx; ri < end_idx; ++ri) {
        const auto& row = rows[static_cast<std::size_t>(ri)];
        if (row.is_header) {
            visible_rows.push_back(hbox({
                text(std::format("  {} ", row.header_label)) | ftxui::bold | color(ColorTextSecondary),
                text(std::string(24, '-')) | color(ColorTextMuted) | dim,
                filler(),
            }));
            continue;
        }

        const auto& s = filtered[static_cast<std::size_t>(row.filtered_index)];
        const bool is_selected = (row.filtered_index == selected);
        const bool is_current = core::session::is_current_thread(s, current_session_id);
        const bool is_running = running_session_ids.contains(s.session_id);

        const std::string relative =
            core::session::format_relative_time(core::session::thread_activity_timestamp(s), now);
        const std::string title = core::session::thread_display_title(s);
        const std::string model_cell = core::session::thread_model_label(s.provider, s.model);

        const Color primary_color = is_selected ? Color{Color::Black} : ColorText;
        const Color muted_color   = is_selected ? Color{Color::Black} : ColorTextMuted;
        const Color id_color = is_selected
            ? Color{Color::Black}
            : static_cast<Color>(ColorYellowBright);

        Elements cells;
        cells.push_back(text(is_selected
                                 ? " ▸ "
                                 : (is_current ? " ● " : (is_running ? " ◌ " : "   ")))
                        | color(is_selected ? Color{Color::Black}
                                            : ((is_current || is_running)
                                                   ? static_cast<Color>(ColorYellowBright)
                                                          : Color{ColorTextMuted})));
        cells.push_back(text(fit_column(s.session_id, kIdWidth)) | ftxui::bold | color(id_color));
        cells.push_back(text(std::string{kGap}));
        cells.push_back(text(fit_column(title, kTitleWidth)) | color(primary_color));
        cells.push_back(text(std::string{kGap}));
        cells.push_back(text(fit_column(relative, kTimeWidth)) | color(muted_color));
        cells.push_back(text(std::string{kGap}));
        cells.push_back(text(fit_path_column(
                s.working_dir.empty()
                    ? std::string{"—"}
                    : core::utils::path::abbreviate_user_path(s.working_dir),
                kDirWidth))
                        | color(s.working_dir.empty() ? muted_color : primary_color));
        cells.push_back(text(std::string{kGap}));
        cells.push_back(text(fit_column(model_cell, kModelWidth))
                        | color(is_selected ? Color{Color::Black} : ColorTextSecondary));
        cells.push_back(text(std::string{kGap}));
        cells.push_back(text(fit_column_right(std::to_string(s.turn_count), kTurnsWidth))
                        | color(muted_color));
        if (is_current) {
            cells.push_back(text(std::string{kGap}));
            cells.push_back(text("current")
                            | color(is_selected
                                        ? Color{Color::Black}
                                        : static_cast<Color>(ColorYellowDark)));
        } else if (is_running) {
            cells.push_back(text(std::string{kGap}));
            cells.push_back(text("running")
                            | color(is_selected
                                        ? Color{Color::Black}
                                        : static_cast<Color>(ColorYellowBright)));
        }
        cells.push_back(filler());

        auto rendered = hbox(std::move(cells));
        if (is_selected) {
            rendered = rendered | bgcolor(FillYellowDark);
        }
        visible_rows.push_back(std::move(rendered));
    }

    if (start_idx > 0) {
        visible_rows.insert(visible_rows.begin(), hbox({
            text(" ↑ ") | color(ColorYellowDark),
            text(std::format("{} more above", start_idx)) | color(ColorTextMuted) | dim,
        }));
    }
    if (end_idx < row_total) {
        visible_rows.push_back(hbox({
            text(" ↓ ") | color(ColorYellowDark),
            text(std::format("{} more below", row_total - end_idx)) | color(ColorTextMuted) | dim,
        }));
    }

    Elements header_cells;
    header_cells.push_back(text(std::string(static_cast<std::size_t>(kMarkerWidth), ' ')));
    header_cells.push_back(header_cell("ID", kIdWidth));
    header_cells.push_back(text(std::string{kGap}));
    header_cells.push_back(header_cell("TITLE", kTitleWidth));
    header_cells.push_back(text(std::string{kGap}));
    header_cells.push_back(header_cell("ACTIVE", kTimeWidth));
    header_cells.push_back(text(std::string{kGap}));
    header_cells.push_back(header_cell("DIR", kDirWidth));
    header_cells.push_back(text(std::string{kGap}));
    header_cells.push_back(header_cell("PROVIDER/MODEL", kModelWidth));
    header_cells.push_back(text(std::string{kGap}));
    header_cells.push_back(header_cell("TURNS", kTurnsWidth, /*right=*/true));
    header_cells.push_back(filler());

    chrome.push_back(hbox(std::move(header_cells)) | dim);
    chrome.push_back(vbox(std::move(visible_rows)));
    chrome.push_back(filler());

    return vbox(std::move(chrome)) | UiBorder(ColorYellowBright)
           | size(HEIGHT, GREATER_THAN, 14);
}

// Build a single-line preview of a (potentially multi-line) prompt: collapse
// internal newlines and surrounding whitespace so the list column stays tidy.
static std::string single_line_preview(std::string_view text, int width) {
    std::string collapsed;
    collapsed.reserve(text.size());
    bool was_space = false;
    for (const char ch : text) {
        if (ch == '\n' || ch == '\r' || ch == '\t') {
            if (!was_space && !collapsed.empty()) {
                collapsed.push_back(' ');
                was_space = true;
            }
        } else if (ch == ' ') {
            if (!was_space && !collapsed.empty()) {
                collapsed.push_back(' ');
                was_space = true;
            }
        } else {
            collapsed.push_back(ch);
            was_space = false;
        }
    }
    return fit_column(collapsed, width);
}

Element render_prompts_picker_panel(const std::vector<std::string>& prompts,
                                    int selected_index,
                                    std::string_view status_message) {
    constexpr int kMarkerWidth = 3;
    constexpr int kIndexWidth  = 4;
    constexpr int kPreviewWidth = 78;
    constexpr int kMaxPreviewLines = 6;
    constexpr int kMaxListRows = 7;
    constexpr std::string_view kGap = "  ";

    if (prompts.empty()) {
        return vbox({
            hbox({
                text(" PROMPTS ") | ftxui::bold | color(Color::Black) | bgcolor(FillYellowBright),
                filler(),
                text("Esc: close") | color(ColorTextMuted),
            }),
            separator(),
            text("  No prompt history yet.") | color(ColorText),
            text("  Prompts are saved automatically once you send a message.") | dim,
            filler(),
        }) | UiBorder(ColorYellowBright)
           | size(HEIGHT, EQUAL, 10);
    }

    const int total = static_cast<int>(prompts.size());
    const int selected = std::clamp(selected_index, 0, total - 1);

    // ── Visible window (centered on selection) ────────────────────────────
    const int start_idx = std::max(0, std::min(selected - kMaxListRows / 2,
                                               total - kMaxListRows));
    const int end_idx = std::min(start_idx + kMaxListRows, total);

    Elements list_rows;
    list_rows.reserve(static_cast<std::size_t>(end_idx - start_idx) + 2);

    for (int i = start_idx; i < end_idx; ++i) {
        const bool is_selected = (i == selected);
        const Color primary_color = is_selected ? Color{Color::Black} : ColorText;
        const Color index_color   = is_selected
            ? Color{Color::Black}
            : static_cast<Color>(ColorYellowDark);

        Elements cells;
        cells.push_back(text(is_selected ? " \xe2\x96\xb6 " : "   ")
                        | color(is_selected ? Color{Color::Black} : Color{ColorTextMuted}));
        cells.push_back(text(fit_column_right(std::to_string(i + 1), kIndexWidth))
                        | ftxui::bold | color(index_color));
        cells.push_back(text(std::string{kGap}));
        cells.push_back(text(single_line_preview(prompts[static_cast<std::size_t>(i)],
                                                 kPreviewWidth))
                        | color(primary_color));
        cells.push_back(filler());

        auto row = hbox(std::move(cells));
        if (is_selected) {
            row = row | bgcolor(FillYellowDark);
        }
        list_rows.push_back(std::move(row));
    }

    if (start_idx > 0) {
        list_rows.insert(list_rows.begin(), hbox({
            text(" \xe2\x86\x91 ") | color(ColorYellowDark),
            text(std::format("{} more above", start_idx)) | color(ColorTextMuted) | dim,
        }));
    }
    if (end_idx < total) {
        list_rows.push_back(hbox({
            text(" \xe2\x86\x93 ") | color(ColorYellowDark),
            text(std::format("{} more below", total - end_idx)) | color(ColorTextMuted) | dim,
        }));
    }

    // ── Preview area: full text of the selected prompt ────────────────────
    const auto& selected_prompt = prompts[static_cast<std::size_t>(selected)];
    const auto preview_lines = split_lines_view(selected_prompt);

    Elements preview_body;
    int shown = 0;
    for (const auto line : preview_lines) {
        if (shown >= kMaxPreviewLines) {
            preview_body.push_back(
                text(std::format("  \xe2\x80\xa6 {} more line(s)",
                                 preview_lines.size() - kMaxPreviewLines))
                | color(ColorTextMuted) | dim);
            break;
        }
        preview_body.push_back(text(std::string{"  "} + std::string{line})
                               | color(ColorTextSecondary));
        ++shown;
    }
    if (preview_body.empty()) {
        preview_body.push_back(text("  (empty)") | color(ColorTextMuted));
    }

    // ── Assemble ──────────────────────────────────────────────────────────
    Elements header_cells;
    header_cells.push_back(text(std::string(static_cast<std::size_t>(kMarkerWidth), ' ')));
    header_cells.push_back(text(fit_column_right("#", kIndexWidth)) | color(ColorTextMuted));
    header_cells.push_back(text(std::string{kGap}));
    header_cells.push_back(text(fit_column("PROMPT", kPreviewWidth)) | color(ColorTextMuted));
    header_cells.push_back(filler());

    Elements children;
    children.push_back(hbox({
        text(" PROMPTS ") | ftxui::bold | color(Color::Black) | bgcolor(FillYellowBright),
        text(std::format("  {} of {}", selected + 1, total)) | color(ColorTextSecondary),
        filler(),
        text("\xe2\x86\x91\xe2\x86\x93 navigate  \xc2\xb7  Enter use  \xc2\xb7  Ctrl+\xe2\x86\xb5 copy  \xc2\xb7  Del delete  \xc2\xb7  Esc close")
            | color(ColorTextMuted),
    }));
    children.push_back(separator());
    children.push_back(hbox(std::move(header_cells)) | dim);
    children.push_back(vbox(std::move(list_rows)));
    children.push_back(separator());
    children.push_back(text(" PREVIEW") | color(ColorTextMuted) | ftxui::bold);
    children.push_back(vbox(std::move(preview_body)));
    if (!status_message.empty()) {
        children.push_back(separator());
        children.push_back(text(std::string{"  "} + std::string{status_message})
                           | color(ColorQuestionCyan));
    }
    children.push_back(filler());

    return vbox(std::move(children))
         | UiBorder(ColorYellowBright)
         | size(HEIGHT, GREATER_THAN, 20);
}

Element render_review_picker_panel(ReviewPickerMode mode,
                                   int selected_index,
                                   std::string_view input_text,
                                   const std::vector<ReviewBaseRef>& base_refs,
                                   int selected_base_ref) {
    const auto options = core::review::review_menu_options();
    Elements children;
    children.push_back(hbox({
        text(" REVIEW ") | ftxui::bold | color(Color::Black) | bgcolor(FillYellowBright),
        filler(),
        text(mode == ReviewPickerMode::SelectTarget
                 ? std::format(
                       "Up/Down: select  Enter: confirm  1-{}: quick choose  Esc: cancel",
                       options.size())
                 : std::string("Type to edit  Enter: start review  Esc: back"))
            | color(ColorTextMuted)
    }));
    children.push_back(separator());
    children.push_back(text("Choose how /review should run.") | color(ColorText));
    children.push_back(filler());
    for (std::size_t i = 0; i < options.size(); ++i) {
        children.push_back(make_selection_row(
            std::string(options[i].label),
            std::string(options[i].description),
            selected_index == static_cast<int>(i),
            FillYellowDark));
    }
    children.push_back(filler());

    if (mode == ReviewPickerMode::EnterBaseBranch) {
        const std::string display = input_text.empty() ? "<branch>" : std::string(input_text);
        children.push_back(separator());
        children.push_back(text("Base branch") | color(ColorYellowBright));
        children.push_back(text(std::format("  > {}█", display)) | color(ColorText));
        if (!base_refs.empty()) {
            children.push_back(text("Type to filter or enter a custom ref. Enter selects the highlighted ref.") | dim);

            constexpr int kMaxVisibleBaseRefs = 6;
            const int total = static_cast<int>(base_refs.size());
            const int clamped_selected = std::clamp(selected_base_ref, 0, total - 1);
            const int start_idx = std::max(0, std::min(
                clamped_selected - kMaxVisibleBaseRefs / 2,
                std::max(0, total - kMaxVisibleBaseRefs)));
            const int end_idx = std::min(start_idx + kMaxVisibleBaseRefs, total);

            Elements ref_rows;
            for (int i = start_idx; i < end_idx; ++i) {
                const auto& ref = base_refs[static_cast<std::size_t>(i)];
                const bool is_selected = (i == clamped_selected);
                auto row = hbox({
                    text(is_selected ? " \xe2\x96\xb6 " : "   ") | color(ColorYellowBright),
                    text(ref.name) | ftxui::bold | color(is_selected ? static_cast<Color>(ColorYellowBright) : Color{ColorText}),
                    ref.description.empty()
                        ? text("")
                        : (text(std::format("  {}", ref.description)) | color(ColorTextMuted)),
                    filler(),
                });
                if (is_selected) {
                    row = row | bgcolor(FillSelection);
                }
                ref_rows.push_back(std::move(row));
            }
            if (start_idx > 0) {
                ref_rows.insert(ref_rows.begin(),
                    hbox({text(" \xe2\x86\x91 ") | color(ColorYellowDark), text("more above") | dim}));
            }
            if (end_idx < total) {
                ref_rows.push_back(
                    hbox({text(" \xe2\x86\x93 ") | color(ColorYellowDark), text("more below") | dim}));
            }
            children.push_back(vbox(std::move(ref_rows)));
        } else {
            children.push_back(text("No branches found. Type a branch name or ref manually. Esc returns to the menu.") | dim);
        }
    } else if (mode == ReviewPickerMode::EnterCustomPrompt) {
        const std::string display =
            input_text.empty() ? "<custom review prompt>" : std::string(input_text);
        children.push_back(separator());
        children.push_back(text("Custom review prompt") | color(ColorYellowBright));
        children.push_back(text(std::format("  > {}█", display)) | color(ColorText));
        children.push_back(text("Write custom review instructions here. Esc returns to the menu.") | dim);
    }

    return vbox(std::move(children))
        | UiBorder(ColorYellowBright)
        | size(HEIGHT, GREATER_THAN, 16);
}

Element render_conversation_search_panel(std::string_view query,
                                         const std::vector<ConversationSearchHit>& hits,
                                         int selected_index) {
    constexpr int kMaxVisible = 8;
    const int total = static_cast<int>(hits.size());
    const int clamped_selected = total > 0
        ? std::clamp(selected_index, 0, total - 1)
        : 0;
    const int start_idx = std::max(0, std::min(clamped_selected - kMaxVisible / 2,
                                               std::max(0, total - kMaxVisible)));
    const int end_idx = std::min(start_idx + kMaxVisible, total);

    Elements rows;
    if (query.empty()) {
        rows.push_back(text("Type to search message text, tool output, and status lines.") | dim);
    } else if (hits.empty()) {
        rows.push_back(text(std::format("No matches for '{}'.", query)) | color(ColorTextSecondary));
    } else {
        for (int i = start_idx; i < end_idx; ++i) {
            const auto& hit = hits[static_cast<std::size_t>(i)];
            const bool selected = (i == clamped_selected);

            auto row = vbox({
                hbox({
                    text(selected ? " > " : "   ") | color(ColorYellowBright),
                    text(std::format("[{}] ", hit.message_index + 1)) | color(ColorYellowDark),
                    text(hit.role) | ftxui::bold | color(selected ? static_cast<Color>(ColorYellowBright) : Color{ColorText}),
                }),
                hbox({
                    text("   "),
                    render_search_snippet(hit.snippet, query, selected) | xflex
                }),
            });

            if (selected) {
                row = row | bgcolor(FillSelection);
            }
            rows.push_back(std::move(row));
        }

        if (start_idx > 0) {
            rows.insert(rows.begin(),
                hbox({text(" ↑ ") | color(ColorYellowDark), text("more above") | dim}));
        }
        if (end_idx < total) {
            rows.push_back(
                hbox({text(" ↓ ") | color(ColorYellowDark), text("more below") | dim}));
        }
    }

    return vbox({
        hbox({
            text(" SEARCH ") | ftxui::bold | color(Color::Black) | bgcolor(FillYellowBright),
            filler(),
            text("Ctrl+F/Esc: close  Enter: jump  Backspace: edit  ↑↓: navigate")
                | color(ColorTextMuted),
        }),
        separator(),
        hbox({
            text(" Query: ") | color(ColorYellowBright),
            text(std::string(query.empty() ? "<empty>" : query))
                | color(ColorText)
                | ftxui::bold
                | xflex
        }),
        separator(),
        vbox(std::move(rows)),
    }) | UiBorder(ColorYellowBright)
      | size(HEIGHT, GREATER_THAN, 12);
}

Element render_rewind_picker_panel(const std::vector<RewindPickerOption>& options,
                                   int selected_index) {
    constexpr std::size_t kMaxVisibleOptions = 7;
    Elements rows;
    rows.reserve(kMaxVisibleOptions + 4);
    rows.push_back(hbox({
        text(" REWIND ") | ftxui::bold | color(Color::Black) | bgcolor(FillYellowBright),
        filler(),
        text("Esc: close") | color(ColorTextMuted),
    }));
    rows.push_back(separator());

    const std::size_t selected = selected_index < 0
        ? 0
        : static_cast<std::size_t>(selected_index);
    const std::size_t first = options.size() <= kMaxVisibleOptions
        ? 0
        : std::min(
            selected > kMaxVisibleOptions / 2
                ? selected - kMaxVisibleOptions / 2
                : 0,
            options.size() - kMaxVisibleOptions);
    const std::size_t last = std::min(options.size(), first + kMaxVisibleOptions);
    for (std::size_t i = first; i < last; ++i) {
        const bool selected = static_cast<int>(i) == selected_index;
        const auto& option = options[i];
        Element row = hbox({
            text(selected ? " > " : "   ") | color(ColorYellowBright),
            text(std::format("[{}] ", i + 1)) | color(ColorYellowDark),
            text(option.label) | ftxui::bold | xflex,
            text(option.description) | dim,
        });
        rows.push_back(selected ? (row | bgcolor(FillYellowDark) | color(Color::Black))
                                : std::move(row));
    }

    rows.push_back(separator());
    rows.push_back(text("Up/Down: select  Enter: continue  1-9: quick choose")
                   | color(ColorTextMuted));

    return vbox(std::move(rows)) | UiBorder(ColorYellowBright)
      | size(HEIGHT, GREATER_THAN, 8);
}

Element render_code_block_runner_panel(const CodeBlockRunnerState& state) {
    Elements rows;
    rows.push_back(hbox({
        text(" RUN CODE ") | ftxui::bold | color(Color::Black) | bgcolor(FillYellowBright),
        filler(),
        text("Ctrl+R · Esc: close/back") | color(ColorTextMuted),
    }));
    rows.push_back(separator());

    const auto* selected_item = selected_code_block(state);
    if (state.mode == CodeBlockRunnerMode::Select) {
        constexpr std::size_t kMaxVisible = 7;
        const std::size_t selected = state.selected_block < 0
            ? 0 : static_cast<std::size_t>(state.selected_block);
        const std::size_t first = state.items.size() <= kMaxVisible ? 0 : std::min(
            selected > kMaxVisible / 2 ? selected - kMaxVisible / 2 : 0,
            state.items.size() - kMaxVisible);
        const std::size_t last = std::min(state.items.size(), first + kMaxVisible);
        for (std::size_t index = first; index < last; ++index) {
            const auto& item = state.items[index];
            const bool selected_row = static_cast<int>(index) == state.selected_block;
            const std::string language = item.block.language.empty()
                ? "shell (inferred)" : item.block.language;
            Element row = hbox({
                text(selected_row ? " > " : "   ") | color(ColorYellowBright),
                text(std::format("[{}] ", index + 1)) | color(ColorYellowDark),
                text(language) | ftxui::bold,
                text(std::format("  L{}-{}  ", item.block.first_line, item.block.last_line)) | dim,
                paragraph(core::code::code_block_preview(item.block.source)) | xflex,
                text(item.plan.has_value() ? " runnable" : " copy only")
                    | color(item.plan.has_value() ? Color{Color::Green} : ColorTextMuted),
            });
            rows.push_back(selected_row
                ? row | bgcolor(FillYellowDark) | color(Color::Black)
                : std::move(row));
        }
        rows.push_back(separator());
        rows.push_back(text("Up/Down: select  Enter: inspect  1-9: quick choose")
                       | color(ColorTextMuted));
    } else if (state.mode == CodeBlockRunnerMode::Confirm && selected_item != nullptr) {
        const std::string language = selected_item->block.language.empty()
            ? "shell (inferred)" : selected_item->block.language;
        rows.push_back(text(std::format(
            "Block {} · {} · assistant lines {}-{}",
            selected_item->block.ordinal,
            language,
            selected_item->block.first_line,
            selected_item->block.last_line)) | ftxui::bold);
        rows.push_back(paragraph(core::code::code_block_preview(
            selected_item->block.source, 180)) | color(ColorText));
        if (selected_item->plan.has_value()) {
            rows.push_back(text(std::format(
                "Runs with '{}' in {}. Filo's current workspace sandbox policy is preserved.",
                selected_item->plan->interpreter,
                state.working_directory.string())) | dim);
            static constexpr std::array<std::string_view, 3> actions{
                "Run interactively", "Copy source", "Back to blocks"};
            for (int index = 0; index < static_cast<int>(actions.size()); ++index) {
                rows.push_back(make_selection_row(
                    actions[static_cast<std::size_t>(index)],
                    index == 0 ? "Restore terminal I/O; Ctrl+C interrupts only the child."
                               : index == 1 ? "Copy the exact fenced source without executing it."
                                            : "Choose another fenced block.",
                    state.selected_action == index,
                    FillYellowDark));
            }
        } else {
            rows.push_back(paragraph(selected_item->unavailable_reason)
                           | color(Color::Yellow));
            static constexpr std::array<std::string_view, 2> actions{
                "Copy source", "Back to blocks"};
            for (int index = 0; index < static_cast<int>(actions.size()); ++index) {
                rows.push_back(make_selection_row(
                    actions[static_cast<std::size_t>(index)],
                    index == 0 ? "Copy without executing." : "Choose another fenced block.",
                    state.selected_action == index,
                    FillYellowDark));
            }
        }
        rows.push_back(separator());
        rows.push_back(text("Up/Down: select  Enter: confirm  Esc: back")
                       | color(ColorTextMuted));
    } else {
        if (state.result) {
            const auto& result = *state.result;
            const std::string outcome = result.terminating_signal != 0
                ? std::format("Interrupted by signal {}", result.terminating_signal)
                : std::format("Exited with status {}", result.exit_code);
            rows.push_back(text(std::format(
                "{} · {:.2f}s · {} bytes{}",
                outcome,
                static_cast<double>(result.duration.count()) / 1000.0,
                result.output_bytes,
                result.output_truncated ? " · bounded transcript" : ""))
                | ftxui::bold
                | color(result.succeeded() ? Color::Green : Color::Yellow));
            rows.push_back(paragraph(core::code::code_block_preview(result.output, 180)) | dim);
        } else {
            rows.push_back(paragraph("Runner error: " + state.error) | color(Color::Red));
        }
        const std::vector<std::string_view> actions = state.result
            ? std::vector<std::string_view>{
                "Attach output to prompt", "Copy output", "Run again", "Dismiss"}
            : std::vector<std::string_view>{"Try again", "Dismiss"};
        for (int index = 0; index < static_cast<int>(actions.size()); ++index) {
            rows.push_back(make_selection_row(
                actions[static_cast<std::size_t>(index)],
                !state.result
                    ? (index == 0 ? "Return to the execution confirmation."
                                  : "Return to the prompt.")
                    : index == 0 ? "Save a sanitized transcript and add it as @context."
                    : index == 1 ? "Copy the sanitized bounded transcript."
                    : index == 2 ? "Return to the execution confirmation."
                                 : "Return to the prompt.",
                state.selected_action == index,
                FillYellowDark));
        }
        rows.push_back(separator());
        rows.push_back(text("Up/Down: select  Enter: confirm  Esc: dismiss")
                       | color(ColorTextMuted));
    }

    return vbox(std::move(rows)) | UiBorder(ColorYellowBright)
      | size(HEIGHT, GREATER_THAN, 9);
}

Element render_stderr_panel(const std::vector<std::string>& lines) {
    constexpr std::size_t kMaxVisibleLines = 6;
    const std::size_t start = lines.size() > kMaxVisibleLines
        ? lines.size() - kMaxVisibleLines
        : 0;

    Elements rows;
    rows.reserve(lines.size() - start);
    for (std::size_t i = start; i < lines.size(); ++i) {
        rows.push_back(paragraph(lines[i]) | color(ColorText) | xflex);
    }
    if (rows.empty()) {
        rows.push_back(text("No stderr errors.") | dim);
    }

    return make_panel_shell(
        "STDERR",
        "Esc/c/x close",
        vbox(std::move(rows)),
        2,
        Color::Red,
        Color::Red,
        Color::White)
        | size(HEIGHT, LESS_THAN, 9);
}

} // namespace tui
