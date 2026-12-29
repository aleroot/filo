#include "PromptComponents.hpp"
#include "KeyInput.hpp"
#include "SessionPicker.hpp"
#include "Constants.hpp"
#include "Conversation.hpp"
#include "ForkTabCloser.hpp"
#include "StringUtils.hpp"
#include "TextLayout.hpp"
#include "TuiTheme.hpp"
#include "core/budget/TokenUsageFormatters.hpp"
#include "core/llm/MiniMaxEndpoints.hpp"
#include "core/llm/ProviderDefinition.hpp"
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
            add_field(fields, "Patch", truncate_preview(patch_targets_summary(*patch), 120));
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
// A tab being renamed is a text field: bright text on a dark amber tint,
// the selection and the cursor in the tab's yellow.
Element render_thread_tab(const ThreadTab& tab, bool animate, std::size_t tick) {
    if (tab.rename) {
        const InlineEditStyle style{
            .selection = bgcolor(FillYellowDark) | color(Color::Black),
            .cursor = bgcolor(FillYellowBright) | color(Color::Black),
        };
        return hbox({
                   text(" "),
                   render_inline_edit(*tab.rename, thread_tab_edit_width(*tab.rename), style),
                   text(" "),
               })
            | color(ColorText) | bgcolor(TintPromptNote) | ftxui::bold;
    }
    Color label_color = tab.active || tab.just_renamed
        ? Color::Black
        : static_cast<Color>(ColorYellowBright);
    Elements parts{text(" ")};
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
    } else if (!tab.active && tab.closing) {
        // A finished fork's tab on its way out fades, and its dot empties
        // as the wait runs out.
        label_color = *tab.closing > 0.25 ? static_cast<Color>(ColorTextSecondary)
                                          : static_cast<Color>(ColorTextMuted);
        add_marker(single_cell(fork_tab_closing_glyph(*tab.closing)) | color(label_color));
    } else if (!tab.active && tab.activity != TurnActivityState::Idle) {
        // Finished work wears the tab's own colour; only a failure stands out.
        const Color dot_color = tab.activity == TurnActivityState::Failed
            ? tool_status_color(ToolActivity::Status::Failed)
            : label_color;
        add_marker(single_cell("●") | color(dot_color) | ftxui::bold);
    }
    auto label = text(fit_column(tab.label, 16));
    if (tab.hovered && !tab.active && !tab.just_renamed) {
        label = std::move(label) | ftxui::underlined;
    }
    parts.push_back(std::move(label) | color(label_color));
    parts.push_back(text(" "));
    auto rendered = hbox(std::move(parts));
    if (tab.just_renamed) {
        rendered = std::move(rendered) | ftxui::bold | bgcolor(FillYellowBright);
    } else if (tab.active) {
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

namespace {

/// The badge's model cell: an unnamed model reads as the provider default.
std::string badge_model_label(std::string_view model_name) {
    return model_name.empty() ? std::string("<provider default>") : std::string(model_name);
}

/// `/effort off` is stored as `none` for the wire layer; the badge shows the
/// command name so the footer matches what the user typed.
std::string badge_effort_label(std::string_view effort_level) {
    return effort_level == "none" ? std::string("off") : std::string(effort_level);
}

} // namespace

std::string format_model_status_badge(std::string_view provider_name,
                                      std::string_view model_name,
                                      std::string_view effort_level) {
    std::string label = badge_model_label(model_name);
    if (!provider_name.empty()) {
        label = std::format("{} · {}", core::utils::str::to_lower_ascii_copy(provider_name), label);
    }
    if (!effort_level.empty()) {
        label += std::format(" · {}", badge_effort_label(effort_level));
    }
    return " " + label + " ";
}

// The chevron cell is always present, so a hover never changes the width and
// the footer's density choice cannot oscillate.
Element render_status_hotspot(Element label, const StatusHotspot& hotspot) {
    const std::string slot = hotspot.open ? "▴" : (hotspot.hovered ? "▾" : " ");
    auto element = hbox({std::move(label), text(slot)});
    if (hotspot.hitbox) element = element | reflect(*hotspot.hitbox);
    return element;
}

Element render_status_hotspot(std::string_view label, const StatusHotspot& hotspot) {
    if (label.ends_with(' ')) label.remove_suffix(1);
    return render_status_hotspot(text(std::string(label)), hotspot);
}

namespace {

Element model_badge_segment(std::string_view label, const StatusHotspot& segment) {
    auto element = render_status_hotspot(text(std::string(label)), segment);
    if (segment.open) {
        return element | bgcolor(Color::Black) | color(ColorYellowBright) | ftxui::bold;
    }
    if (segment.hovered) return element | bgcolor(FillYellowBright);
    return element;
}

} // namespace

Element render_model_status_badge(std::string_view provider_name,
                                  std::string_view model_name,
                                  std::string_view effort_level,
                                  bool show_provider,
                                  bool show_effort,
                                  const StatusHotspot& provider,
                                  const StatusHotspot& model,
                                  const StatusHotspot& effort) {
    Elements parts;
    parts.push_back(text(" "));
    if (show_provider && !provider_name.empty()) {
        parts.push_back(model_badge_segment(
            core::utils::str::to_lower_ascii_copy(provider_name), provider));
        parts.push_back(text("· "));
    }
    parts.push_back(model_badge_segment(badge_model_label(model_name), model));
    if (show_effort && !effort_level.empty()) {
        parts.push_back(text("· "));
        parts.push_back(model_badge_segment(badge_effort_label(effort_level), effort));
    }
    return hbox(std::move(parts)) | bgcolor(FillYellowDark) | color(Color::Black) | xflex_shrink;
}

FastModeBadge fast_mode_badge(std::optional<core::llm::Speed> requested,
                              const std::optional<core::llm::SpeedOutcome>& last,
                              bool model_can_run_fast) noexcept {
    using core::llm::Speed;
    // What ran wins: a provider that defaults to fast shows it too.
    if (last && last->served == Speed::Fast) return FastModeBadge::Fast;
    if (requested != Speed::Fast) return FastModeBadge::Hidden;
    if (last) return FastModeBadge::Standard;
    return model_can_run_fast ? FastModeBadge::Fast : FastModeBadge::Standard;
}

Element render_fast_mode_badge(FastModeBadge badge) {
    switch (badge) {
        case FastModeBadge::Fast:
            return text(" ↯ fast ") | ftxui::bold | color(Color::Black) | bgcolor(FillPromptCommand);
        case FastModeBadge::Standard:
            return text(" ↯ standard ") | color(ColorTextMuted);
        case FastModeBadge::Hidden:
            break;
    }
    return text("");
}

void StatusQuickPickState::focus(std::string_view value) {
    auto choice = rows.end();
    for (auto row = rows.begin(); row != rows.end(); ++row) {
        if (row->disabled) continue;
        if (!value.empty() && row->value == value) {
            choice = row;
            break;
        }
        if (choice == rows.end() || row->active) choice = row;
    }
    selected = choice == rows.end() ? 0 : static_cast<int>(choice - rows.begin());
}

namespace {

Element model_catalog_status_chip(const ModelCatalogStatus& status, bool animate, std::size_t tick);

Element status_quick_pick_row(const StatusQuickPickRow& row, int index, bool selected) {
    Elements chunks;
    chunks.push_back(text(index < 9 && !row.disabled
        ? std::format("[{}] ", index + 1) : std::string("    ")));
    if (row.active) {
        chunks.push_back(text("✓ ")
            | color(selected ? Color{Color::Black} : Color{ColorDiffAdd}));
    }
    chunks.push_back(text(row.label) | ftxui::bold);
    if (!row.hint.empty()) {
        chunks.push_back(text("  · ") | dim);
        // The hint takes the width left over and elides to it, so a long
        // cache cost never draws past the popover's border.
        chunks.push_back(elided_text(row.hint) | dim | xflex);
    }
    auto element = hbox(std::move(chunks)) | xflex;
    if (row.disabled) return element | color(ColorTextMuted) | dim;
    if (selected) return element | bgcolor(FillYellowDark) | color(Color::Black);
    return element | color(ColorText);
}

} // namespace

Element render_status_quick_pick(const StatusQuickPickState& state,
                                 int max_visible_rows,
                                 std::vector<Box>* row_boxes,
                                 bool animate,
                                 std::size_t tick,
                                 Element summary) {
    const int total = static_cast<int>(state.rows.size());
    const auto [first, last] = picker_visible_range(total, state.selected, max_visible_rows);
    if (row_boxes) {
        row_boxes->assign(static_cast<std::size_t>(std::max(0, total)), kEmptyBox);
    }
    Elements rows;
    if (first > 0) rows.push_back(text(std::format("↑ {} more above", first)) | dim);
    for (int i = first; i < last; ++i) {
        auto row = status_quick_pick_row(state.rows[static_cast<std::size_t>(i)],
                                         i, i == state.selected && !state.rows[static_cast<std::size_t>(i)].disabled);
        if (row_boxes) row = row | reflect((*row_boxes)[static_cast<std::size_t>(i)]);
        rows.push_back(std::move(row));
    }
    if (last < total) rows.push_back(text(std::format("↓ {} more below", total - last)) | dim);
    if (rows.empty()) rows.push_back(text(" Nothing to choose.") | color(ColorTextMuted));

    const std::string_view tag = state.kind == StatusPopoverKind::Mode ? " MODE "
        : state.kind == StatusPopoverKind::Provider ? " PROVIDER "
        : state.kind == StatusPopoverKind::Effort ? " EFFORT "
        : state.kind == StatusPopoverKind::Context ? " CONTEXT "
        : " MODEL ";
    Elements body{
        hbox({
            text(tag) | ftxui::bold | color(Color::Black) | bgcolor(FillYellowBright),
            text("  " + state.title) | ftxui::bold | color(ColorYellowBright),
            filler(),
            text("Enter: apply") | color(ColorTextMuted),
        }),
        separator(),
    };
    if (summary) {
        body.push_back(std::move(summary));
        body.push_back(separator());
    }
    body.push_back(vbox(std::move(rows)));
    body.push_back(separator());
    body.push_back(hbox({
        text("↑↓: move  ·  Esc: close") | dim,
        filler(),
        model_catalog_status_chip(state.catalog_status, animate, tick) | xflex_shrink,
    }));
    return vbox(std::move(body)) | UiBorder(ColorYellowBright);
}

Color context_left_color(int32_t remaining_pct) {
    if (remaining_pct >= 0 && remaining_pct < 25) return Color::Red;
    if (remaining_pct >= 0 && remaining_pct < 50) return ColorWarn;
    return Color::Green;
}

Element render_context_window_summary(const core::context::ContextWindowSnapshot& snapshot,
                                      bool detailed) {
    const core::budget::formatters::CompactTokenCountFormatter tokens;
    const auto count = [&](std::int64_t value) { return tokens.format(value); };
    const auto used = static_cast<std::int64_t>(snapshot.estimated_context_tokens);
    Elements lines;

    if (snapshot.usable_context_tokens > 0) {
        const float fill = std::clamp(
            static_cast<float>(used) / static_cast<float>(snapshot.usable_context_tokens),
            0.0f, 1.0f);
        const Color tone = context_left_color(snapshot.remaining_pct);
        lines.push_back(hbox({
            gauge(fill) | color(tone) | xflex,
            text(std::format("  {}% left", snapshot.remaining_pct)) | ftxui::bold | color(tone),
        }));
        std::string scale = std::format("{} of {} used", count(used),
                                        count(snapshot.usable_context_tokens));
        if (snapshot.max_context_tokens > snapshot.usable_context_tokens) {
            scale += std::format("  ·  {} window, {} kept for the reply",
                                 count(snapshot.max_context_tokens),
                                 count(snapshot.max_context_tokens
                                       - snapshot.usable_context_tokens));
        }
        lines.push_back(text(scale) | color(ColorTextSecondary));
    } else {
        lines.push_back(text(std::format("{} used  ·  this model's window size is unknown",
                                         count(used)))
                        | color(ColorTextSecondary));
    }

    // What fills it, each part against the whole.
    if (detailed) {
        const auto& parts = snapshot.composition;
        const std::array<std::pair<std::string_view, std::size_t>, 6> rows{{
            {"Instructions", parts.instructions},
            {"Tools", parts.tools},
            {"Your prompts", parts.prompts},
            {"Replies", parts.replies},
            {"Tool calls", parts.tool_calls},
            {"Tool results", parts.tool_results},
        }};
        lines.push_back(text(""));
        for (const auto& [label, part] : rows) {
            const float share =
                used > 0 ? static_cast<float>(part) / static_cast<float>(used) : 0.0f;
            const bool tiny = share > 0.0f && share < 0.01f;
            lines.push_back(hbox({
                text(std::format("{:<14}", label)) | color(ColorText),
                (tiny ? text("▏") : gauge(share)) | color(ColorYellowBright) | xflex,
                text(std::format(" {:>7} {:>4}", count(static_cast<std::int64_t>(part)),
                                 tiny ? "<1%" : std::format("{:.0f}%", share * 100.0f)))
                    | color(ColorTextSecondary),
            }));
        }
    }
    lines.push_back(text(""));

    if (snapshot.auto_compact_tokens <= 0) {
        lines.push_back(text("Auto-compact is off") | color(ColorTextMuted));
    } else if (used >= snapshot.auto_compact_tokens) {
        lines.push_back(text(std::format("Auto-compact at {}  ·  due before the next request",
                                         count(snapshot.auto_compact_tokens)))
                        | color(ColorWarn));
    } else {
        lines.push_back(text(std::format("Auto-compact at {}  ·  {} to go",
                                         count(snapshot.auto_compact_tokens),
                                         count(snapshot.auto_compact_tokens - used)))
                        | color(ColorTextSecondary));
    }
    return hbox({text(" "), vbox(std::move(lines)) | xflex, text(" ")});
}

bool handle_status_quick_pick_event(StatusQuickPickState& state,
                                    Event event,
                                    const Box& popover_box,
                                    std::span<const Box> row_boxes,
                                    std::optional<std::string>& apply_value) {
    if (!state.active) return false;
    const int total = static_cast<int>(state.rows.size());
    if (total > 0) state.selected = std::clamp(state.selected, 0, total - 1);
    const auto enabled = [&](int i) { return !state.rows[static_cast<std::size_t>(i)].disabled; };
    const auto step = [&](int dir) {
        for (int n = 0; n < total; ++n) {
            state.selected = (state.selected + dir + total) % total;
            if (enabled(state.selected)) break;
        }
    };
    const auto apply = [&](int i) {
        if (i >= 0 && i < total && enabled(i)) {
            state.selected = i;
            apply_value = state.rows[static_cast<std::size_t>(i)].value;
            state.active = false;
        }
    };

    if (event.is_mouse()) {
        auto& mouse = event.mouse();
        if (!popover_box.Contain(mouse.x, mouse.y)) {
            // A press elsewhere dismisses and still lands where it was aimed.
            if (mouse.button == Mouse::Left && mouse.motion == Mouse::Pressed) {
                state.active = false;
            }
            return false;
        }
        if (mouse.button == Mouse::WheelUp) step(-1);
        if (mouse.button == Mouse::WheelDown) step(1);
        if (mouse.button == Mouse::Left && mouse.motion == Mouse::Pressed) {
            for (std::size_t i = 0; i < row_boxes.size(); ++i) {
                if (row_boxes[i].Contain(mouse.x, mouse.y)) {
                    apply(static_cast<int>(i));
                    break;
                }
            }
        }
        return true;
    }

    if (is_panel_dismiss_event(event)) {
        state.active = false;
    } else if (total == 0) {
        return event != Event::Custom && !is_ctrl_c_event(event);
    } else if (event == Event::Home) {
        state.selected = 0;
        if (!enabled(0)) step(1);
    } else if (event == Event::End) {
        state.selected = total - 1;
        if (!enabled(state.selected)) step(-1);
    } else if (event == Event::ArrowUp || event == Event::Character('k')) {
        step(-1);
    } else if (event == Event::ArrowDown || event == Event::Character('j')) {
        step(1);
    } else if (event == Event::Return) {
        apply(state.selected);
    } else {
        for (int n = 1; n <= std::min(total, 9); ++n) {
            if (event == Event::Character(static_cast<char>('0' + n))) {
                apply(n - 1);
                break;
            }
        }
        // Keep Ctrl+C and app events, but keep other keystrokes out of the
        // prompt while the popover holds the keyboard.
        return event != Event::Custom && !is_ctrl_c_event(event);
    }
    return true;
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
    if (provider_name.starts_with("mistral") && api_key.empty()
        && normalized_auth != "oauth_mistral") {
        return "Run `filo --auth mistral` to sign in with your Mistral account (Vibe plan),\n"
               "or `filo --auth mistral-api` / set MISTRAL_API_KEY to use an API key.\n";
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

int thread_tab_edit_width(const InlineLineEdit& edit) {
    // The name plus the cursor cell after it.
    const int wanted = ftxui::string_width(edit.text) + 1;
    return std::clamp(wanted, kThreadTabEditMinWidth, kThreadTabEditWidth);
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
                                    const PopoverTrigger& mcp_servers_trigger,
                                    std::string_view thread_tab_hint) {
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
            auto rendered = render_thread_tab(thread_tabs[i], animate, tick);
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

    // The row above the tabs: the keys of the name being edited, each key
    // in the tab's yellow and what it does in readable grey.
    if (show_thread_tabs && !thread_tab_hint.empty()) {
        Elements hint{filler()};
        std::string_view rest = thread_tab_hint;
        constexpr std::string_view kSeparator = " \xc2\xb7 ";
        while (!rest.empty()) {
            const auto end = rest.find(kSeparator);
            const std::string_view segment = rest.substr(0, end);
            const auto space = segment.find(' ');
            if (hint.size() > 1) hint.push_back(text("  \xc2\xb7  ") | color(ColorTextMuted));
            hint.push_back(text(std::string(segment.substr(0, space)))
                           | color(ColorYellowBright) | ftxui::bold);
            if (space != std::string_view::npos) {
                hint.push_back(text(std::string(segment.substr(space)))
                               | color(ColorTextSecondary));
            }
            rest = end == std::string_view::npos ? std::string_view{}
                                                 : rest.substr(end + kSeparator.size());
        }
        hint.push_back(text(" "));
        rows.push_back(hbox(std::move(hint)));
    } else {
        rows.push_back(text(""));
    }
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
                           bool selected,
                           bool dimmed = false) {
    const std::string lowered = core::utils::str::to_lower_ascii_copy(title);
    std::vector<bool> marked(title.size(), false);
    for (const std::string& needle : terms) {
        for (std::size_t at = lowered.find(needle); at != std::string::npos;
             at = lowered.find(needle, at + needle.size())) {
            std::fill_n(marked.begin() + static_cast<std::ptrdiff_t>(at), needle.size(), true);
        }
    }

    const Color base = selected ? Color{Color::Black}
                       : dimmed ? static_cast<Color>(ColorTextSecondary)
                                : static_cast<Color>(ColorText);
    const Color accent = selected ? Color::Black : static_cast<Color>(ColorYellowBright);
    Elements spans;
    std::size_t start = 0;
    while (start < title.size()) {
        std::size_t end = start;
        while (end < title.size() && marked[end] == marked[start]) ++end;
        auto span = text(std::string(title.substr(start, end - start)));
        if (!dimmed) span = std::move(span) | ftxui::bold;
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
    // then where it lives and exactly when. The primary project's rows read at
    // full strength; another workspace directory's are greyed one step.
    constexpr int kTitleWidth = 72;
    constexpr int kVisibleConversations = 5;
    const auto now = std::chrono::system_clock::now();
    const auto terms = core::session::session_reference_terms(query);

    std::vector<Element> rows;
    rows.reserve(suggestions.size());
    for (std::size_t i = 0; i < suggestions.size(); ++i) {
        const auto& s = suggestions[i];
        const bool sel = static_cast<int>(i) == selected_index;
        const bool primary = s.scope == core::session::SessionReferenceScope::Primary;
        const Color muted = sel ? Color{Color::Black} : ColorTextMuted;
        const Color soft = sel ? Color{Color::Black} : primary ? ColorTextSecondary : ColorTextMuted;

        const std::string title = core::utils::str::trim_trailing(fit_column(s.title, kTitleWidth), ' ');
        const std::string turns = s.turn_count == 1
            ? std::string("1 turn")
            : std::format("{} turns", s.turn_count);

        Elements details;
        details.push_back(text("   "));
        details.push_back(text(s.session_id)
                          | color(sel       ? Color{Color::Black}
                                  : primary ? static_cast<Color>(ColorYellowDark)
                                            : static_cast<Color>(ColorTextMuted)));
        // The positional shortcut, so `#2` is discoverable from the list.
        if (s.ordinal > 0) {
            details.push_back(text(std::format("  #{}", s.ordinal)) | color(soft));
        }
        // The project name reads brighter on the primary project's rows.
        for (const auto& [part, tone] : {std::pair{&s.project, soft}, std::pair{&s.model, muted}}) {
            if (part->empty()) continue;
            details.push_back(text("  ·  ") | color(muted));
            details.push_back(text(*part) | color(tone));
        }
        details.push_back(filler());
        details.push_back(text(core::session::format_session_moment(s.last_active_at, now))
                          | color(soft));
        details.push_back(text(" "));

        auto row = vbox({
            hbox({
                text(sel ? " ▸ " : "   ")
                    | color(sel ? Color{Color::Black} : static_cast<Color>(ColorYellowBright)),
                s.bookmarked
                    ? text("★ ") | color(sel ? Color{Color::Black} : static_cast<Color>(ColorYellowBright))
                    : text(""),
                hbox(highlighted_title(title, terms, sel, !primary)) | xflex,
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

Element render_note_reference_prompt_panel(
    const std::vector<core::notes::NoteReferenceSuggestion>& suggestions,
    int selected_index,
    std::string_view query,
    bool enter_accepts,
    Element input_line,
    std::string_view input_text) {
    constexpr int kTitleWidth = 72;
    constexpr int kVisibleNotes = 5;
    const auto now = std::chrono::system_clock::now();
    const auto terms = core::context::prompt_reference_terms(query);

    std::vector<Element> rows;
    rows.reserve(suggestions.size());
    for (std::size_t i = 0; i < suggestions.size(); ++i) {
        const auto& s = suggestions[i];
        const bool sel = static_cast<int>(i) == selected_index;
        const Color muted = sel ? Color{Color::Black} : ColorTextMuted;
        const Color soft = sel ? Color{Color::Black} : ColorTextSecondary;

        const std::string title = core::utils::str::trim_trailing(fit_column(s.title, kTitleWidth), ' ');

        Elements details;
        details.push_back(text("   "));
        details.push_back(text(core::notes::note_reference_text(s.id))
                          | color(sel ? Color{Color::Black} : static_cast<Color>(ColorYellowDark)));
        for (const auto& tag : s.tags) {
            details.push_back(text("  ·  ") | color(muted));
            details.push_back(text(tag) | color(muted));
        }
        details.push_back(filler());
        details.push_back(text(core::session::format_session_moment(s.updated, now)) | color(soft));
        details.push_back(text(" "));

        Elements heading{
            text(sel ? " ▸ " : "   ")
                | color(sel ? Color{Color::Black} : static_cast<Color>(ColorYellowBright)),
            hbox(highlighted_title(title, terms, sel)) | xflex,
        };
        if (s.status != core::notes::NoteStatus::Open) {
            heading.push_back(text(std::string(core::notes::to_string(s.status))) | color(muted));
            heading.push_back(text("  "));
        }
        heading.push_back(text(fit_column_right(core::session::format_session_age(s.updated, now), 9))
                          | color(soft));
        heading.push_back(text(" "));

        auto row = vbox({hbox(std::move(heading)), hbox(std::move(details))});
        rows.push_back(sel ? (std::move(row) | bgcolor(FillYellowDark)) : std::move(row));
    }

    return render_picker_panel("NOTES",
                               std::move(rows),
                               std::move(input_line),
                               input_text,
                               selected_index,
                               kVisibleNotes,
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
        std::string label = std::format(
            "[{}] {}", i + 1, core::llm::provider_display_name(provider.name));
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

/// The freshness chip beside the page's purpose line: how the list on screen
/// relates to the endpoint's live catalog. The caller clamps the line to one
/// row, so the rows below never shift under the selection — even when a
/// refresh settles into a wider failure note.
Element model_catalog_status_chip(const ModelCatalogStatus& status,
                                  bool animate,
                                  std::size_t tick) {
    if (status.refreshing) {
        return hbox({
            text(animate ? std::string(tool_status_spinner(tick)) : std::string("○"))
                | color(ColorYellowBright),
            text(" updating list…") | color(ColorTextMuted),
        });
    }
    if (status.failed) {
        const std::string detail = status.note.empty()
            ? std::string("list update failed")
            : status.note;
        return hbox({
            text("✗ ") | ftxui::bold | color(ColorToolFail),
            text(detail + (status.stale ? " · last known list" : " · built-in list"))
                | color(ColorToolFail),
        });
    }
    if (status.warning) {
        return hbox({
            text("⚠ ") | color(ColorWarn),
            text(status.note) | color(ColorWarn),
        });
    }
    if (status.live) {
        return hbox({
            text("✓") | color(ColorDiffAdd),
            text(" live list") | color(ColorTextMuted),
        });
    }
    if (status.registry_only) {
        return text("built-in list") | color(ColorTextMuted);
    }
    return text("");
}

} // namespace

Element render_provider_model_picker_panel(
    std::string_view provider_name,
    const std::vector<ModelPickerRow>& models,
    int selected_index,
    const ProviderModelPickerKeys& keys,
    std::string_view purpose,
    const ModelCatalogStatus& catalog_status,
    bool animate,
    std::size_t tick) {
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

    const std::string_view display_name = core::llm::provider_display_name(provider_name);
    return vbox({
        hbox({
            text(" MODEL ") | ftxui::bold | color(Color::Black) | bgcolor(FillYellowBright),
            text("  " + std::string(display_name)) | ftxui::bold | color(ColorYellowBright),
            filler(),
            text(purpose.empty() ? "Up/Down: select  Enter: switch  1-9: quick choose"
                                 : "Up/Down: select  Enter: choose  1-9: quick choose")
                | color(ColorTextMuted)
        }),
        separator(),
        hbox({
            text(purpose.empty() ? std::format("Select a model from {}.", display_name)
                                 : std::string(purpose)) | color(ColorText),
            filler(),
            model_catalog_status_chip(catalog_status, animate, tick),
        }) | size(HEIGHT, EQUAL, 1),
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
        const auto& provider_name = providers[i];
        const std::string_view display_name = core::llm::provider_display_name(provider_name);
        const std::string label = display_name == provider_name
            ? provider_name
            : std::format("{} ({})", display_name, provider_name);
        auto row = hbox({
            text(std::format(" [{}] ", i + 1)) | color(ColorYellowBright),
            text(label) | ftxui::bold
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
            ? std::format("Tab: scope  Left/Right: {}  Enter: {}  Backspace: reset  Esc: categories",
                          selected_row->cycled, chooser)
        : typable ? "Tab: scope  Left/Right: change  E: custom  Backspace: reset  Esc: categories"
                  : "Tab: scope  Left/Right: change  Backspace: reset  Esc: categories";
    const std::string help = typing ? "Enter saves the typed value. Esc keeps the current one."
        : !chooser.empty()
            ? std::format("Left/Right changes the {}. Enter picks the {}. Backspace resets both to inherit.",
                          selected_row->cycled, chooser)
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
                                         std::string_view status_message,
                                         int max_visible_rows) {
    const auto total = static_cast<int>(categories.size());
    const auto [first, last] = picker_visible_range(
        total, selected_index, max_visible_rows > 0 ? max_visible_rows : total);
    Elements rendered_rows;
    if (first > 0) rendered_rows.push_back(text(std::format("↑ {} more above", first)) | dim);
    for (int index = first; index < last; ++index) {
        const auto& category = categories[static_cast<std::size_t>(index)];
        auto label = std::format(" [{}] {}", index + 1, category.name);
        if (!category.summary.empty()) label += "  ·  " + category.summary;
        rendered_rows.push_back(make_selection_row(
            label, category.description, selected_index == index, FillYellowDark));
    }
    if (last < total) rendered_rows.push_back(text(std::format("↓ {} more below", total - last)) | dim);

    return make_settings_frame(
        scope_label,
        {},
        scope_path,
        "Tab: scope  Enter: open  Esc: close",
        "Enter opens a category. Tab switches scope. Esc closes.",
        status_message,
        std::move(rendered_rows),
        std::max(10, (last - first) * 2 + 6));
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
    const InlineLineEdit* rename_editor,
    std::string_view status_message,
    const std::unordered_set<std::string>& running_session_ids,
    const std::unordered_set<std::string>& bookmarked_session_ids) {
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
        ? "↑↓ · Enter switch · N new · R rename · B bookmark · C close · / filter · Esc"
        : "↑↓  ·  Enter resume  ·  B bookmark  ·  Del delete  ·  / filter  ·  Esc";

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
                     ? "Enter save  ·  Esc cancel  ·  empty = automatic name"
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
    if (rename_active && rename_editor != nullptr) {
        chrome.push_back(hbox({
            text(" Rename: ") | color(ColorYellowBright),
            render_inline_edit(*rename_editor, 40) | color(ColorText),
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
    const auto groups = core::session::group_threads_by_recency(filtered, now, bookmarked_session_ids);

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
        const std::string title = bookmarked_session_ids.contains(s.session_id)
            ? std::format("★ {}", core::session::thread_display_title(s))
            : core::session::thread_display_title(s);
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
    rows.push_back(text("Tip: double-click a sent prompt to edit and resend it")
                   | color(ColorTextMuted) | dim);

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
