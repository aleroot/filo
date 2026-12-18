#include "PromptInput.hpp"
#include "Constants.hpp"
#include "MouseWheel.hpp"
#include "StringUtils.hpp"
#include "core/context/MentionPathUtils.hpp"
#include "core/utils/AsciiUtils.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ftxui/component/captured_mouse.hpp>
#include <ftxui/component/component_base.hpp>
#include <ftxui/component/event.hpp>
#include <ftxui/component/mouse.hpp>
#include <ftxui/dom/elements.hpp>
#include <ftxui/dom/node.hpp>
#include <ftxui/screen/box.hpp>
#include <ftxui/screen/screen.hpp>
#include <ftxui/screen/string.hpp>

using namespace ftxui;

namespace tui {

namespace {

// ── UTF-8 glyph navigation ────────────────────────────────────────────────────

size_t glyph_next(std::string_view input, size_t iter) {
    if (iter >= input.size()) {
        return input.size();
    }

    ++iter;
    while (iter < input.size()
           && (static_cast<unsigned char>(input[iter]) & 0b1100'0000) == 0b1000'0000) {
        ++iter;
    }
    return iter;
}

size_t glyph_previous(std::string_view input, size_t iter) {
    if (iter == 0) {
        return 0;
    }

    --iter;
    while (iter > 0
           && (static_cast<unsigned char>(input[iter]) & 0b1100'0000) == 0b1000'0000) {
        --iter;
    }
    return iter;
}

size_t glyph_width(std::string_view input, size_t iter) {
    const size_t next = glyph_next(input, iter);
    if (next <= iter) {
        return 0;
    }
    return static_cast<size_t>(string_width(input.substr(iter, next - iter)));
}

bool is_word_character(std::string_view input, size_t iter) {
    if (iter >= input.size()) {
        return false;
    }
    const auto ch = static_cast<unsigned char>(input[iter]);
    return core::utils::ascii::is_alnum(ch) || ch == '_';
}

Element place_cursor_at_origin(Element child, Screen::Cursor::Shape shape) {
    class CursorAtOrigin final : public Node {
    public:
        CursorAtOrigin(Element child, Screen::Cursor::Shape shape)
            : Node(unpack(std::move(child))), shape_(shape) {}

        void ComputeRequirement() override {
            Node::ComputeRequirement();
            requirement_ = children_[0]->requirement();
        }

        void SetBox(Box box) override {
            Node::SetBox(box);
            children_[0]->SetBox(box);
        }

        void Render(Screen& screen) override {
            children_[0]->Render(screen);
            screen.SetCursor(Screen::Cursor{
                box_.x_min,
                box_.y_min,
                shape_,
            });
        }

    private:
        Screen::Cursor::Shape shape_;
    };

    return std::make_shared<CursorAtOrigin>(std::move(child), shape);
}

// ── PromptInputBase component ─────────────────────────────────────────────────

class PromptInputBase : public ComponentBase, public InputOption {
public:
    PromptInputBase(InputOption option, PromptInputStyler styler, PromptInputMaxLines max_lines,
                    PromptInputOverscroll overscroll)
        : InputOption(std::move(option)),
          styler_(std::move(styler)),
          max_lines_(std::move(max_lines)),
          overscroll_(std::move(overscroll)) {}

private:
    static constexpr std::string_view kBracketedPasteStart = "\x1B[200~";
    static constexpr std::string_view kBracketedPasteEnd = "\x1B[201~";
    static constexpr std::string_view kAltLeft = "\x1B[1;3D";
    static constexpr std::string_view kAltRight = "\x1B[1;3C";
    static constexpr std::string_view kAltBackspace = "\x1B\x7f";
    static constexpr std::string_view kAltDelete = "\x1B[3;3~";
    static constexpr std::string_view kCtrlDelete = "\x1B[3;5~";
    static constexpr std::string_view kShiftEnter = "\x1B[27;2;13~";
    static constexpr std::string_view kCtrlEnter = "\x1B[27;5;13~";
    static constexpr std::string_view kAltEnterCsi = "\x1B[27;3;13~";
    static constexpr std::string_view kAltEnterEscLf = "\x1B\n";

    // ── Rendering ─────────────────────────────────────────────────────────────

    /// Returns a password-masked version of the text, counting visual glyphs
    /// rather than raw bytes so that multi-byte characters each produce one '*'.
    Element MaskedText(std::string_view input) {
        std::string out;
        out.reserve(input.size());
        for (size_t i = 0; i < input.size(); i = glyph_next(input, i)) {
            out += '*';
        }
        return text(out);
    }

    Element Text(std::string_view input) {
        return password() ? MaskedText(input) : text(input);
    }

    /// The styler's spans, sorted and without overlaps. A masked input shows
    /// no styles: they would reveal where the tokens are.
    std::vector<PromptInputSpan> Spans() {
        if (!styler_ || password()) return {};
        auto spans = styler_(*content, static_cast<std::size_t>(cursor_position()));
        std::ranges::stable_sort(spans, {}, &PromptInputSpan::begin);
        std::vector<PromptInputSpan> kept;
        kept.reserve(spans.size());
        for (auto& span : spans) {
            if (span.begin >= span.end || !span.style) continue;
            if (!kept.empty() && span.begin < kept.back().end) continue;
            kept.push_back(std::move(span));
        }
        return kept;
    }

    /// One line as runs of text cut at every span edge and around the cursor
    /// glyph. @p line_offset is the line's byte offset in the content.
    template <typename ApplyFocus>
    Element RenderLine(std::string_view line,
                       std::size_t line_offset,
                       const std::vector<PromptInputSpan>& spans,
                       std::optional<std::size_t> cursor,
                       const ApplyFocus& apply_focus) {
        const std::size_t line_end = line_offset + line.size();
        const auto first = std::ranges::upper_bound(spans, line_offset, {}, &PromptInputSpan::end);

        std::vector<std::size_t> cuts{0, line.size()};
        for (auto span = first; span != spans.end() && span->begin < line_end; ++span) {
            cuts.push_back(std::clamp(span->begin, line_offset, line_end) - line_offset);
            cuts.push_back(std::clamp(span->end, line_offset, line_end) - line_offset);
        }
        if (cursor.has_value() && *cursor < line.size()) {
            cuts.push_back(*cursor);
            cuts.push_back(glyph_next(line, *cursor));
        }
        std::ranges::sort(cuts);
        const auto duplicates = std::ranges::unique(cuts);
        cuts.erase(duplicates.begin(), duplicates.end());

        Elements pieces;
        auto span = first;
        for (std::size_t i = 0; i + 1 < cuts.size(); ++i) {
            const std::size_t from = cuts[i];
            const std::size_t absolute = line_offset + from;
            while (span != spans.end() && span->end <= absolute) ++span;

            Element piece = Text(line.substr(from, cuts[i + 1] - from));
            if (span != spans.end() && span->begin <= absolute) piece = piece | span->style;
            if (cursor == from) piece = apply_focus(std::move(piece)) | reflect(cursor_box_);
            pieces.push_back(std::move(piece));
        }
        if (!cursor.has_value()) {
            return pieces.size() == 1 ? std::move(pieces.front())
                 : pieces.empty()     ? Text("")
                                      : hbox(std::move(pieces));
        }
        if (*cursor >= line.size()) {
            pieces.push_back(apply_focus(text(" ")) | reflect(cursor_box_));
        }
        return hbox(std::move(pieces)) | xflex;
    }

    /// Current cursor position expressed as (line index, char-index within line).
    struct CursorCoord {
        int line = 0;
        int char_index = 0;
    };

    CursorCoord cursor_coord(const std::vector<std::string>& lines) const {
        CursorCoord coord;
        int remaining = cursor_position();
        for (const auto& line : lines) {
            if (remaining <= static_cast<int>(line.size())) {
                coord.char_index = remaining;
                break;
            }
            remaining -= static_cast<int>(line.size()) + 1;
            ++coord.line;
        }
        return coord;
    }

    int MaxLines() const {
        return max_lines_ ? std::max(1, max_lines_()) : kPromptInputMaxVisibleLines;
    }

    Element OnRender() override {
        const bool is_focused = Focused();
        const auto apply_focus = [&](Element child) {
            if (is_focused || hovered_) {
                return focusCursorBlock(std::move(child));
            }
            return nothing(std::move(child));
        };
        auto transform_func = transform ? transform : InputOption::Default().transform;

        if (content->empty()) {
            auto element = transform_func({
                text(placeholder()) | xflex | frame,
                hovered_,
                is_focused,
                true
            });

            if (is_focused) {
                element = place_cursor_at_origin(std::move(element), Screen::Cursor::Block);
            }

            return std::move(element) | reflect(box_);
        }

        const auto lines = split_lines(*content);
        cursor_position() = std::clamp(cursor_position(), 0, static_cast<int>(content->size()));
        const auto [cursor_line, cursor_char_index] = cursor_coord(lines);

        // ── Virtualized line window ──────────────────────────────────────────
        // FTXUI's `frame` clips the *output* to the viewport but does not skip
        // the *work*: every Element handed to it is laid out (ComputeRequirement
        // + SetBox + Render) on every frame. Feeding it an entire multi-
        // thousand-line paste therefore makes each keystroke O(document size)
        // — even though only a handful of rows are ever on screen — which is
        // why typing grows sluggish after pasting a large document.
        //
        // Build Element nodes only for the rows that can possibly be visible:
        // a window centred on the cursor line, wider on each side than the
        // most rows the input may show (`max_lines`, the height cap below),
        // so the box reaches its full height on the frame that needs it
        // instead of growing towards it one redraw at a time. `box_` holds
        // the geometry assigned on the *previous* frame (via reflect) and
        // only matters should the layout ever hand the input more rows than
        // the cap. The per-frame cost then stays O(viewport) instead of
        // O(document).
        const int max_lines = MaxLines();
        const int total_lines = static_cast<int>(lines.size());
        constexpr int kMinWindowHalf = 24;  // sane floor; covers any terminal
        const int viewport_height = std::max(
            {max_lines, kMinWindowHalf, box_.y_max > box_.y_min ? box_.y_max - box_.y_min + 1 : 0});
        const int half_window = viewport_height + 8;  // overshoot for smooth scroll
        const int first_line = std::max(0, cursor_line - half_window);
        const int last_line  = std::min(total_lines - 1, cursor_line + half_window);

        Elements elements;
        if (total_lines == 0) {
            elements.push_back(apply_focus(text("")));
        } else {
            elements.reserve(static_cast<size_t>(last_line - first_line + 1));
        }

        const auto spans = Spans();
        std::size_t line_offset = 0;
        for (int i = 0; i < first_line; ++i) {
            line_offset += lines[static_cast<size_t>(i)].size() + 1;
        }

        for (int i = first_line; i <= last_line; ++i) {
            const auto& line = lines[static_cast<size_t>(i)];
            const auto cursor = i == cursor_line
                ? std::optional<std::size_t>(static_cast<std::size_t>(cursor_char_index))
                : std::nullopt;
            elements.push_back(RenderLine(line, line_offset, spans, cursor, apply_focus));
            line_offset += line.size() + 1;
        }

        // Cap the reported height requirement.  The virtualized window above
        // can span dozens of lines after a large paste; without this cap the
        // vbox's min_y propagates up through the layout and enters a feedback
        // loop with the virtualization window (bigger box_ → bigger window →
        // bigger requirement → bigger box_), until the prompt panel demands
        // more rows than the terminal has and the top-level window — banner
        // and history included — is squeezed off screen.  With the cap in
        // place, `frame` scrolls the content to keep the focused cursor
        // element visible instead of growing the box.  The cap is asked for
        // on every frame so it follows a resized terminal.
        auto element = vbox(std::move(elements))
            | frame
            | size(HEIGHT, LESS_THAN, max_lines);
        return transform_func({
                   std::move(element),
                   hovered_,
                   is_focused,
                   false
               }) | xflex | reflect(box_);
    }

    // ── Text editing handlers ─────────────────────────────────────────────────

    bool HandleBackspace() {
        if (cursor_position() == 0) {
            return false;
        }
        const size_t start = glyph_previous(*content, static_cast<size_t>(cursor_position()));
        const size_t end = static_cast<size_t>(cursor_position());
        content->erase(start, end - start);
        cursor_position() = static_cast<int>(start);
        return true;
    }

    bool HandleDelete() {
        if (cursor_position() == static_cast<int>(content->size())) {
            return false;
        }
        const size_t start = static_cast<size_t>(cursor_position());
        const size_t end = glyph_next(*content, start);
        content->erase(start, end - start);
        return true;
    }

    // Delete from cursor to end of current line (Ctrl+K).
    bool HandleDeleteToEnd() {
        const int content_size = static_cast<int>(content->size());
        if (cursor_position() == content_size) {
            return false;
        }
        int end = cursor_position();
        while (end < content_size && (*content)[static_cast<size_t>(end)] != '\n') {
            end = static_cast<int>(glyph_next(*content, static_cast<size_t>(end)));
        }
        if (end == cursor_position()) {
            // Cursor is on a newline — delete it to join the lines.
            end = static_cast<int>(glyph_next(*content, static_cast<size_t>(end)));
        }
        content->erase(static_cast<size_t>(cursor_position()),
                       static_cast<size_t>(end - cursor_position()));
        on_change();
        return true;
    }

    // Delete from cursor to start of current line (Ctrl+U).
    bool HandleDeleteToStart() {
        if (cursor_position() == 0) {
            return false;
        }
        int start = cursor_position();
        while (start > 0) {
            const size_t prev = glyph_previous(*content, static_cast<size_t>(start));
            if ((*content)[prev] == '\n') {
                break;
            }
            start = static_cast<int>(prev);
        }
        content->erase(static_cast<size_t>(start),
                       static_cast<size_t>(cursor_position() - start));
        cursor_position() = start;
        on_change();
        return true;
    }

    // Delete the word immediately to the left of the cursor (Ctrl+W, Alt+Backspace).
    bool HandleDeleteWordLeft() {
        if (cursor_position() == 0) {
            return false;
        }
        const int end = cursor_position();
        // Skip non-word characters first, then the preceding word.
        while (cursor_position() > 0) {
            const size_t prev = glyph_previous(*content, static_cast<size_t>(cursor_position()));
            if (is_word_character(*content, prev)) {
                break;
            }
            cursor_position() = static_cast<int>(prev);
        }
        while (cursor_position() > 0) {
            const size_t prev = glyph_previous(*content, static_cast<size_t>(cursor_position()));
            if (!is_word_character(*content, prev)) {
                break;
            }
            cursor_position() = static_cast<int>(prev);
        }
        content->erase(static_cast<size_t>(cursor_position()),
                       static_cast<size_t>(end - cursor_position()));
        on_change();
        return true;
    }

    // Delete the word immediately to the right of the cursor (Alt+D, Alt+Delete, Ctrl+Delete).
    bool HandleDeleteWordRight() {
        const int content_size = static_cast<int>(content->size());
        if (cursor_position() == content_size) {
            return false;
        }
        const int start = cursor_position();
        int pos = start;
        // Skip non-word characters first, then the following word.
        while (pos < content_size && !is_word_character(*content, static_cast<size_t>(pos))) {
            pos = static_cast<int>(glyph_next(*content, static_cast<size_t>(pos)));
        }
        while (pos < content_size && is_word_character(*content, static_cast<size_t>(pos))) {
            pos = static_cast<int>(glyph_next(*content, static_cast<size_t>(pos)));
        }
        content->erase(static_cast<size_t>(start), static_cast<size_t>(pos - start));
        on_change();
        return true;
    }

    // ── Cursor movement handlers ──────────────────────────────────────────────

    bool HandleArrowLeft() {
        if (cursor_position() == 0) {
            return false;
        }
        cursor_position() = static_cast<int>(glyph_previous(*content, static_cast<size_t>(cursor_position())));
        return true;
    }

    bool HandleArrowRight() {
        if (cursor_position() == static_cast<int>(content->size())) {
            return false;
        }
        cursor_position() = static_cast<int>(glyph_next(*content, static_cast<size_t>(cursor_position())));
        return true;
    }

    int CursorColumn() const {
        size_t iter = static_cast<size_t>(cursor_position());
        int width = 0;
        while (true) {
            if (iter == 0) {
                break;
            }
            iter = glyph_previous(*content, iter);
            if ((*content)[iter] == '\n') {
                break;
            }
            width += static_cast<int>(glyph_width(*content, iter));
        }
        return width;
    }

    void MoveCursorColumn(int columns) {
        while (columns > 0) {
            if (cursor_position() == static_cast<int>(content().size())
                || content()[static_cast<size_t>(cursor_position())] == '\n') {
                return;
            }

            columns -= static_cast<int>(glyph_width(content(), static_cast<size_t>(cursor_position())));
            cursor_position() = static_cast<int>(glyph_next(content(), static_cast<size_t>(cursor_position())));
        }
    }

    bool HandleArrowUp() {
        if (cursor_position() == 0) {
            return false;
        }

        const int columns = CursorColumn();
        while (true) {
            if (cursor_position() == 0) {
                return true;
            }
            const size_t previous = glyph_previous(*content, static_cast<size_t>(cursor_position()));
            if ((*content)[previous] == '\n') {
                break;
            }
            cursor_position() = static_cast<int>(previous);
        }
        cursor_position() = static_cast<int>(glyph_previous(*content, static_cast<size_t>(cursor_position())));
        while (true) {
            if (cursor_position() == 0) {
                break;
            }
            const size_t previous = glyph_previous(*content, static_cast<size_t>(cursor_position()));
            if ((*content)[previous] == '\n') {
                break;
            }
            cursor_position() = static_cast<int>(previous);
        }

        MoveCursorColumn(columns);
        return true;
    }

    bool HandleArrowDown() {
        if (cursor_position() == static_cast<int>(content->size())) {
            return false;
        }

        const int columns = CursorColumn();
        while (true) {
            if ((*content)[static_cast<size_t>(cursor_position())] == '\n') {
                break;
            }
            cursor_position() = static_cast<int>(glyph_next(*content, static_cast<size_t>(cursor_position())));
            if (cursor_position() == static_cast<int>(content().size())) {
                return true;
            }
        }
        cursor_position() = static_cast<int>(glyph_next(*content, static_cast<size_t>(cursor_position())));

        MoveCursorColumn(columns);
        return true;
    }

    bool HandleHome() {
        cursor_position() = 0;
        return true;
    }

    bool HandleEnd() {
        cursor_position() = static_cast<int>(content->size());
        return true;
    }

    // Move one word to the left (Ctrl+Left, Alt+Left, Alt+B).
    bool HandleWordLeft() {
        if (cursor_position() == 0) {
            return false;
        }

        while (cursor_position()) {
            const size_t previous = glyph_previous(*content, static_cast<size_t>(cursor_position()));
            if (is_word_character(*content, previous)) {
                break;
            }
            cursor_position() = static_cast<int>(previous);
        }
        while (cursor_position()) {
            const size_t previous = glyph_previous(*content, static_cast<size_t>(cursor_position()));
            if (!is_word_character(*content, previous)) {
                break;
            }
            cursor_position() = static_cast<int>(previous);
        }
        return true;
    }

    // Move one word to the right (Ctrl+Right, Alt+Right, Alt+F).
    bool HandleWordRight() {
        if (cursor_position() == static_cast<int>(content().size())) {
            return false;
        }

        while (cursor_position() < static_cast<int>(content().size())) {
            cursor_position() = static_cast<int>(glyph_next(content(), static_cast<size_t>(cursor_position())));
            if (is_word_character(content(), static_cast<size_t>(cursor_position()))) {
                break;
            }
        }
        while (cursor_position() < static_cast<int>(content().size())) {
            const size_t next = glyph_next(content(), static_cast<size_t>(cursor_position()));
            if (!is_word_character(content(), static_cast<size_t>(cursor_position()))) {
                break;
            }
            cursor_position() = static_cast<int>(next);
        }
        return true;
    }

    // ── Submission and newline ────────────────────────────────────────────────

    bool ShouldTreatReturnAsPasteNewline() const {
        if (last_character_event_ == Clock::time_point::min()) {
            return false;
        }
        return (Clock::now() - last_character_event_) <= kFastReturnThreshold;
    }

    bool HandleReturn() {
        if (paste_mode_ || ShouldTreatReturnAsPasteNewline()) {
            return HandleCharacter("\n");
        }
        if (multiline()) {
            HandleCharacter("\n");
        }
        on_enter();
        return true;
    }

    // Insert a newline without submitting (Shift+Enter, Ctrl+Enter, Alt+Enter).
    bool HandleInsertNewline() {
        return HandleCharacter("\n");
    }

    bool HandleCharacter(const std::string& character) {
        content->insert(static_cast<size_t>(cursor_position()), character);
        cursor_position() += static_cast<int>(character.size());
        last_character_event_ = Clock::now();
        on_change();
        return true;
    }

    bool FinalizePaste() {
        paste_mode_ = false;
        if (!paste_start_position_.has_value()) {
            return true;
        }

        const int start = std::clamp(*paste_start_position_, 0,
                                     static_cast<int>(content->size()));
        const int end = std::clamp(cursor_position(), start,
                                   static_cast<int>(content->size()));
        paste_start_position_.reset();
        if (end <= start) {
            return true;
        }

        const std::string pasted = content->substr(
            static_cast<std::size_t>(start),
            static_cast<std::size_t>(end - start));
        const auto replacement = core::context::pasted_paths_to_mentions(pasted);
        if (!replacement.has_value()) {
            return true;
        }

        content->replace(static_cast<std::size_t>(start),
                         static_cast<std::size_t>(end - start),
                         *replacement);
        cursor_position() = start + static_cast<int>(replacement->size());
        on_change();
        return true;
    }

    // ── Mouse ─────────────────────────────────────────────────────────────────

    /// Moves the cursor one row toward @p direction in a draft taller than
    /// the input; `frame` keeps the cursor centred, so the rows scroll with it.
    bool ScrollDraft(int direction) {
        const auto lines = split_lines(*content);
        const int total_lines = static_cast<int>(lines.size());
        if (total_lines <= MaxLines()) {
            return false;
        }
        const int line = cursor_coord(lines).line;
        if (direction < 0 ? line == 0 : line + 1 >= total_lines) {
            return false;
        }
        return direction < 0 ? HandleArrowUp() : HandleArrowDown();
    }

    /// A gesture that scrolled the draft stops at its edge, as a scroll view
    /// does; only a fresh gesture reaches past it.
    bool HandleWheel(int direction) {
        const auto now = Clock::now();
        const bool same_gesture = last_draft_scroll_.has_value()
            && now - *last_draft_scroll_ <= WheelStepGate::kGestureGap;
        if (ScrollDraft(direction) || same_gesture) {
            last_draft_scroll_ = now;
            return true;
        }
        return overscroll_ && overscroll_(direction);
    }

    bool HandleMouse(Event event) {
        hovered_ = box_.Contain(event.mouse().x, event.mouse().y) && CaptureMouse(event);
        if (!hovered_) {
            return false;
        }

        if (const int direction = wheel_direction(event); direction != 0) {
            return HandleWheel(direction);
        }

        if (event.mouse().button != Mouse::Left || event.mouse().motion != Mouse::Pressed) {
            return false;
        }

        TakeFocus();

        if (content->empty()) {
            cursor_position() = 0;
            return true;
        }

        const auto lines = split_lines(*content);
        const auto [cur_line, cur_char_index] = cursor_coord(lines);
        const int cursor_column = string_width(
            lines[static_cast<size_t>(cur_line)].substr(0, static_cast<size_t>(cur_char_index)));

        int new_cursor_column = cursor_column + event.mouse().x - cursor_box_.x_min;
        int new_cursor_line   = cur_line + event.mouse().y - cursor_box_.y_min;
        new_cursor_line = std::max(std::min(new_cursor_line, static_cast<int>(lines.size())), 0);

        const std::string empty_string;
        const std::string& line =
            new_cursor_line < static_cast<int>(lines.size())
                ? lines[static_cast<size_t>(new_cursor_line)]
                : empty_string;
        new_cursor_column = std::clamp(new_cursor_column, 0, string_width(line));

        if (new_cursor_column == cursor_column && new_cursor_line == cur_line) {
            return false;
        }

        cursor_position() = 0;
        for (int i = 0; i < new_cursor_line; ++i) {
            cursor_position() += static_cast<int>(lines[static_cast<size_t>(i)].size()) + 1;
        }
        while (new_cursor_column > 0) {
            new_cursor_column -= static_cast<int>(glyph_width(*content, static_cast<size_t>(cursor_position())));
            cursor_position() = static_cast<int>(glyph_next(*content, static_cast<size_t>(cursor_position())));
        }

        on_change();
        return true;
    }

    // ── Event dispatch ────────────────────────────────────────────────────────

    bool OnEvent(Event event) override {
        cursor_position() = std::clamp(cursor_position(), 0, static_cast<int>(content->size()));

        // Bracketed paste sequences (ESC[200~ ... ESC[201~).
        if (event == Event::Special(kBracketedPasteStart)) {
            paste_mode_ = true;
            paste_start_position_ = cursor_position();
            return true;
        }
        if (event == Event::Special(kBracketedPasteEnd)) {
            return FinalizePaste();
        }
        if (paste_mode_) {
            if (event == Event::Return)      return HandleCharacter("\n");
            if (event == Event::Tab)         return HandleCharacter("\t");
            if (event.is_character())        return HandleCharacter(event.character());
            return true;
        }

        if (event == Event::Return)          return HandleReturn();
        if (event.is_character())            return HandleCharacter(event.character());
        if (event.is_mouse())                return HandleMouse(event);
        if (event == Event::CtrlD)            return HandleDelete();
        if (event == Event::Backspace)       return HandleBackspace();
        if (event == Event::Delete)          return HandleDelete();
        if (event == Event::ArrowLeft)       return HandleArrowLeft();
        if (event == Event::ArrowRight)      return HandleArrowRight();
        if (event == Event::ArrowUp)         return HandleArrowUp();
        if (event == Event::ArrowDown)       return HandleArrowDown();
        if (event == Event::Home)            return HandleHome();
        if (event == Event::End)             return HandleEnd();
        if (event == Event::ArrowLeftCtrl)   return HandleWordLeft();
        if (event == Event::ArrowRightCtrl)  return HandleWordRight();

        // ── Cursor movement (Gemini CLI compat) ──────────────────────────────
        // Ctrl+A → start of line
        if (event == Event::CtrlA)            return HandleHome();
        // Ctrl+E → end of line
        if (event == Event::CtrlE)            return HandleEnd();
        // Ctrl+F → move right one character
        if (event == Event::CtrlF)            return HandleArrowRight();
        // Alt+Left / Alt+B → word left
        if (event == Event::Special(kAltLeft) ||
            event == Event::AltB)             return HandleWordLeft();
        // Alt+Right / Alt+F → word right
        if (event == Event::Special(kAltRight) ||
            event == Event::AltF)             return HandleWordRight();

        // ── Editing (Gemini CLI compat) ──────────────────────────────────────
        // Ctrl+K → delete to end of line
        if (event == Event::CtrlK)            return HandleDeleteToEnd();
        // Ctrl+U → delete to start of line
        if (event == Event::CtrlU)            return HandleDeleteToStart();
        // Ctrl+W / Alt+Backspace → delete word left
        if (event == Event::CtrlW ||
            event == Event::Special(kAltBackspace)) return HandleDeleteWordLeft();
        // Alt+D / Alt+Delete / Ctrl+Delete → delete word right
        if (event == Event::AltD ||
            event == Event::Special(kAltDelete) ||
            event == Event::Special(kCtrlDelete)) return HandleDeleteWordRight();

        // ── Newline insertion without submission (Gemini CLI compat) ─────────
        // Shift+Enter / Ctrl+Enter / Alt+Enter
        if (event == Event::Special(kShiftEnter) ||
            event == Event::Special(kCtrlEnter) ||
            event == Event::Special(kAltEnterCsi) ||
            event == Event::Special(kAltEnterEscLf)) return HandleInsertNewline();

        return false;
    }

    bool Focusable() const final { return true; }

    PromptInputStyler styler_;
    PromptInputMaxLines max_lines_;
    PromptInputOverscroll overscroll_;
    bool hovered_ = false;
    Box  box_;
    Box  cursor_box_;
    bool paste_mode_ = false;
    std::optional<int> paste_start_position_;
    using Clock = std::chrono::steady_clock;
    static constexpr auto kFastReturnThreshold = std::chrono::milliseconds(30);
    Clock::time_point last_character_event_ = Clock::time_point::min();
    std::optional<Clock::time_point> last_draft_scroll_;
};

} // namespace

int prompt_input_max_visible_lines(int terminal_rows, int height_percent) {
    const int share = terminal_rows * height_percent / 100 - kPromptBoxChromeRows;
    const int ceiling = terminal_rows - kPromptBoxChromeRows - kPromptInputReservedRows;
    return std::max(1, std::min(std::max(share, kPromptInputMinVisibleLines), ceiling));
}

Component PromptInput(StringRef content,
                      StringRef placeholder,
                      InputOption option,
                      PromptInputStyler styler,
                      PromptInputMaxLines max_lines,
                      PromptInputOverscroll overscroll) {
    option.content = std::move(content);
    option.placeholder = std::move(placeholder);
    return Make<PromptInputBase>(std::move(option), std::move(styler), std::move(max_lines),
                                 std::move(overscroll));
}

} // namespace tui
