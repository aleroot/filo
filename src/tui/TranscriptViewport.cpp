#include "TranscriptViewport.hpp"

#include "CellRaster.hpp"
#include "ElementLayout.hpp"

#include <algorithm>
#include <atomic>
#include <functional>
#include <optional>
#include <ranges>
#include <string>
#include <string_view>
#include <utility>

#include <ftxui/dom/node.hpp>
#include <ftxui/dom/selection.hpp>
#include <ftxui/screen/screen.hpp>
#include <ftxui/util/autoreset.hpp>

namespace tui {
namespace {

constexpr int kScrollbarColumns = 1;

std::size_t combine_hash(std::size_t seed, std::size_t value) {
    constexpr std::size_t kMix = static_cast<std::size_t>(0x9e3779b97f4a7c15ULL);
    seed ^= value + kMix + (seed << 6) + (seed >> 2);
    return seed;
}

std::size_t message_fingerprint(const UiMessage& msg) {
    std::size_t seed = 0;
    const auto add_value = [&seed](std::size_t value) {
        seed = combine_hash(seed, value);
    };
    const auto add_text = [&add_value](std::string_view value) {
        add_value(std::hash<std::string_view>{}(value));
    };
    const auto add_optional_int = [&add_value](const std::optional<int>& value) {
        add_value(value.has_value() ? 1U : 0U);
        if (value.has_value()) {
            add_value(static_cast<std::size_t>(*value));
        }
    };

    add_text(msg.id);
    add_value(static_cast<std::size_t>(msg.type));
    add_text(msg.text);
    add_text(msg.secondary_text);
    add_text(msg.disclosure_text);
    add_value(msg.sections.size());
    for (const auto& section : msg.sections) {
        add_text(section.markdown);
        add_text(section.details_summary);
        add_text(section.details_markdown);
    }
    add_text(msg.icon);
    add_value(msg.repeat_count);
    add_value(msg.custom_color.has_value() ? 1U : 0U);
    if (msg.custom_color.has_value()) {
        add_text(msg.custom_color->Print(false));
    }
    add_value(static_cast<std::size_t>(msg.margin_top));
    add_value(static_cast<std::size_t>(msg.margin_bottom));
    add_value(static_cast<std::size_t>(msg.pending));
    add_value(static_cast<std::size_t>(msg.finalized));
    add_value(static_cast<std::size_t>(msg.thinking));
    add_value(static_cast<std::size_t>(msg.show_activity_status));
    add_value(static_cast<std::size_t>(msg.stopped));
    add_text(msg.activity_elapsed);
    // Activity disclosure state — streaming reasoning grows text, and the phase
    // kind/label/finished-trace all change the rendered box.
    add_value(static_cast<std::size_t>(msg.reasoning_kind));
    add_text(msg.reasoning_text);
    add_value(static_cast<std::size_t>(msg.reasoning_active));
    add_text(msg.reasoning_elapsed);
    add_value(static_cast<std::size_t>(msg.activity_recorded));
    add_text(msg.timestamp);
    // Review cards mutate in place while the review runs (unit rows, counters,
    // outcome). Without hashing them the raster cache would serve the first
    // frame of the review for the whole campaign.
    if (msg.type == MessageType::Review) {
        const auto& review = msg.review;
        add_text(review.hint);
        add_value(review.total_groups);
        add_value(static_cast<std::size_t>(review.files));
        add_value(static_cast<std::size_t>(review.changed_lines));
        add_value(static_cast<std::size_t>(review.skipped_files));
        add_value(static_cast<std::size_t>(review.risk_passes));
        add_value(static_cast<std::size_t>(review.planned));
        add_value(static_cast<std::size_t>(review.finished));
        add_value(static_cast<std::size_t>(review.interrupted));
        add_text(review.failure);
        add_text(review.elapsed);
        add_value(review.rows.size());
        for (const auto& row : review.rows) {
            add_text(row.label);
            add_value(static_cast<std::size_t>(row.state));
            add_value(static_cast<std::size_t>(row.findings));
            add_value(static_cast<std::size_t>(row.blocking));
            add_text(row.elapsed);
            add_text(row.note);
        }
    }
    add_value(static_cast<std::size_t>(msg.tool_group_border_top));
    add_value(static_cast<std::size_t>(msg.tool_group_border_bottom));
    add_value(msg.tools.size());

    for (const auto& tool : msg.tools) {
        add_text(tool.id);
        add_text(tool.name);
        add_text(tool.args);
        add_text(tool.description);
        add_text(tool.result.summary);
        add_text(tool.result.raw_payload);
        add_optional_int(tool.result.exit_code);
        add_value(static_cast<std::size_t>(tool.result.truncated));
        add_value(static_cast<std::size_t>(tool.auto_approved));
        add_value(static_cast<std::size_t>(tool.status));
        add_optional_int(tool.progress);
        add_optional_int(tool.progress_total);
        add_text(tool.progress_message);

        // The diff is a pure function of (name, args), both hashed above, so
        // its shape is enough here. Hashing every line would re-hash whole
        // patches on each sync for no additional discrimination.
        add_text(tool.diff_preview.title);
        add_value(tool.diff_preview.lines().size());
        add_value(tool.diff_preview.total_line_count);
        add_value(tool.diff_preview.added_count);
        add_value(tool.diff_preview.deleted_count);
        add_value(tool.diff_preview.hidden_line_count);
        add_value(static_cast<std::size_t>(tool.diff_preview.truncated_at_source));

        add_value(tool.subagents.size());
        for (const auto& subagent : tool.subagents) {
            add_text(subagent.id);
            add_text(subagent.worker_name);
            add_text(subagent.description);
            add_text(subagent.provider);
            add_text(subagent.model);
            add_text(subagent.latest_text);
            add_text(subagent.summary);
            add_value(static_cast<std::size_t>(subagent.steps));
            add_value(static_cast<std::size_t>(subagent.tool_calls));
            add_value(static_cast<std::size_t>(subagent.failed_tool_calls));
            add_value(static_cast<std::size_t>(subagent.status));

            add_value(subagent.recent_tools.size());
            for (const auto& child_tool : subagent.recent_tools) {
                add_text(child_tool.id);
                add_text(child_tool.name);
                add_text(child_tool.args);
                add_text(child_tool.description);
                add_value(static_cast<std::size_t>(child_tool.status));
            }
        }
    }

    add_value(msg.turn_changes.files.size());
    add_value(msg.turn_changes.partial_enumeration ? 1 : 0);
    add_value(msg.turn_changes.unscoped_mutations ? 1 : 0);
    add_value(msg.turn_changes.ambiguous_ownership ? 1 : 0);
    for (const auto& change : msg.turn_changes.files) {
        add_value(static_cast<std::size_t>(change.kind));
        add_value(static_cast<std::size_t>(change.content));
        add_text(change.path);
        add_text(change.previous_path);
        add_value(change.added);
        add_value(change.deleted);
        add_value(change.diff.size());
    }
    return seed;
}

/// Cheap height guess for a card that has not been laid out at this width.
/// It only positions off-screen cards (scrollbar, page jumps); every visible
/// card is measured exactly before it is drawn.
int estimate_height(const UiMessage& message, int width) {
    width = std::max(width, 1);
    int lines = 0;
    std::string_view text = message.text;
    while (true) {
        const auto newline = text.find('\n');
        const auto line = text.substr(0, newline);
        lines += 1 + static_cast<int>(line.size()) / width;
        if (newline == std::string_view::npos) break;
        text.remove_prefix(newline + 1);
    }
    lines += 2 * static_cast<int>(message.tools.size());
    if (!message.turn_changes.empty()) {
        // The file-change box: its header, one row per listed file of the
        // project, the "more not listed" row, the two edges of the closed
        // group box that holds what the turn changed elsewhere, one row per
        // caveat, and the border.
        const auto& changes = message.turn_changes;
        const auto groups = group_turn_changes_by_project(changes);
        const auto listed = std::min(groups.project.size(), kMaxRenderedFileChanges);
        lines += static_cast<int>(listed) + 3
            + (listed < groups.project.size() ? 1 : 0)
            + (groups.outside.empty() ? 0 : 2)
            + (changes.partial_enumeration ? 1 : 0)
            + (changes.unscoped_mutations ? 1 : 0)
            + (changes.ambiguous_ownership ? 1 : 0);
    }
    return std::max(lines + message.margin_top + message.margin_bottom + 1, 1);
}

/// Cards up to this many rows, and no taller than two viewports, keep their
/// own rendered raster between frames, so a frame redraws only the cards that
/// changed. Taller cards (a long answer, an expanded tool output) are drawn
/// straight into the viewport, which clips them; caching every row of those
/// would cost memory (20 bytes a cell) for rows nobody sees.
constexpr int kMaxCardRasterRows = 256;

} // namespace

struct TranscriptViewport::State {
    /// One card drawn once at its own top-left, reused until its content,
    /// the width, or (for an animated card) the animation tick changes.
    struct CardRaster {
        int width = 0;
        std::size_t animation_key = 0;
        CellRaster cells;
        /// Disclosure and link hitboxes in card coordinates.
        std::unordered_map<std::string, ftxui::Box> hitboxes;
    };

    /// A tall card that measure() already built and laid out at its own top.
    /// The frame drawn next reuses it instead of building the card again.
    struct MeasuredElement {
        int width = 0;
        std::size_t animation_key = 0;
        int height = 0;
        ftxui::Element element;
        /// Filled by the element's reflect() boxes on every SetBox.
        std::unique_ptr<std::unordered_map<std::string, ftxui::Box>> hitboxes;
    };

    struct Entry {
        std::string id;
        std::size_t fingerprint = 0;
        int height = 0;   // exact when measured, otherwise an estimate (0 = none yet)
        int offset = 0;
        bool measured = false;
        std::unique_ptr<CardRaster> raster;
        std::unique_ptr<MeasuredElement> pending;
    };

    struct Frame {
        int width = 0;
        int height = 0;
        int scroll_top = 0;
        std::size_t generation = 0;
        std::size_t animation_tick = 0;
        bool animated = false;
        std::optional<ftxui::Screen> raster;
        bool valid = false;  // raster holds this geometry's cards
        std::unordered_map<std::string, ftxui::Box> hitboxes;
        std::vector<std::size_t> visible_entries;
    };

    /// A cell of the transcript itself, wherever it is scrolled to.
    struct ContentPoint {
        std::string entry_id;
        int row = 0;  // from the card's top
        int x = 0;    // from the transcript's left edge
    };

    /// The last left-button drag: the cells FTXUI knows it by, and the text
    /// that was drawn there when the pointer passed.
    struct PointerSelection {
        int press_x = 0;
        int press_y = 0;
        int last_x = 0;
        int last_y = 0;
        bool button_down = true;
        bool over_transcript = false;
        int width = 0;  // rows and columns only mean something at this width
        std::optional<ContentPoint> start;
        std::optional<ContentPoint> end;
    };

    /// A PointerSelection where its text is drawn in the current frame.
    struct PlacedSelection {
        std::size_t first_entry = 0;
        std::size_t last_entry = 0;
        int start_x = 0;
        int start_y = 0;
        int end_x = 0;
        int end_y = 0;
    };

    MessageSnapshot snapshot = std::make_shared<const std::vector<UiMessage>>();
    std::vector<Entry> entries;
    std::size_t structural_key = 0;
    bool has_snapshot = false;
    int measured_width = 0;
    int total_height = 1;
    std::size_t generation = 0;
    std::size_t cache_build_count = 0;
    std::size_t viewport_build_count = 0;
    std::size_t message_measure_count = 0;
    std::size_t card_build_count = 0;
    int viewport_rows = 0;
    bool measurements_dirty = true;
    Frame frame;
    ftxui::Box screen_box;  // where the viewport is on the screen
    std::optional<PointerSelection> pointer_selection;

    /// The transcript cell drawn at a screen cell. Above the viewport is its
    /// first cell, below it (or below the last card) its last one.
    [[nodiscard]] std::optional<ContentPoint> content_point(int x, int y) const {
        if (entries.empty() || frame.width == 0) return std::nullopt;
        int column = std::clamp(x - screen_box.x_min, 0, frame.width - 1);
        int row = frame.scroll_top + std::clamp(y - screen_box.y_min, 0, frame.height - 1);
        if (y < screen_box.y_min) {
            column = 0;
        } else if (y > screen_box.y_max || row >= total_height) {
            column = frame.width - 1;
        }
        row = std::min(row, total_height - 1);
        const auto at_row = visible_entries(row, 1);
        if (at_row.empty()) return std::nullopt;
        const auto& entry = entries[at_row.front()];
        return ContentPoint{.entry_id = entry.id, .row = row - entry.offset, .x = column};
    }

    void track_selection(const ftxui::Mouse& mouse) {
        if (mouse.button != ftxui::Mouse::Left) return;
        if (mouse.motion == ftxui::Mouse::Pressed) {
            const auto point = content_point(mouse.x, mouse.y);
            pointer_selection = PointerSelection{
                .press_x = mouse.x,
                .press_y = mouse.y,
                .last_x = mouse.x,
                .last_y = mouse.y,
                .over_transcript = screen_box.Contain(mouse.x, mouse.y),
                .width = frame.width,
                .start = point,
                .end = point,
            };
            return;
        }
        if (!pointer_selection || !pointer_selection->button_down) return;
        auto& drag = *pointer_selection;
        drag.button_down = mouse.motion != ftxui::Mouse::Released;
        // A pointer that did not move selects nothing new, even if the text
        // under it did: FTXUI reports no change then, so what was copied is
        // still what the last move reached.
        if (mouse.x == drag.last_x && mouse.y == drag.last_y) return;
        drag.last_x = mouse.x;
        drag.last_y = mouse.y;
        drag.end = content_point(mouse.x, mouse.y);
        const ftxui::Box covered{
            std::min(drag.press_x, mouse.x), std::max(drag.press_x, mouse.x),
            std::min(drag.press_y, mouse.y), std::max(drag.press_y, mouse.y)};
        drag.over_transcript = !ftxui::Box::Intersection(covered, screen_box).IsEmpty();
    }

    /// Where the tracked selection's text is now; nothing when the text is
    /// gone or was laid out anew at another width.
    [[nodiscard]] std::optional<PlacedSelection> place_selection() const {
        const auto& drag = *pointer_selection;
        if (!drag.over_transcript || !drag.start || !drag.end || drag.width != frame.width) {
            return std::nullopt;
        }
        const auto start = std::ranges::find(entries, drag.start->entry_id, &Entry::id);
        const auto end = std::ranges::find(entries, drag.end->entry_id, &Entry::id);
        if (start == entries.end() || end == entries.end()) return std::nullopt;
        const auto screen_y = [&](const Entry& entry, int row) {
            return screen_box.y_min + entry.offset - frame.scroll_top
                + std::min(row, std::max(entry.height - 1, 0));
        };
        return PlacedSelection{
            .first_entry = static_cast<std::size_t>(std::min(start, end) - entries.begin()),
            .last_entry = static_cast<std::size_t>(std::max(start, end) - entries.begin()),
            .start_x = screen_box.x_min + drag.start->x,
            .start_y = screen_y(*start, drag.start->row),
            .end_x = screen_box.x_min + drag.end->x,
            .end_y = screen_y(*end, drag.end->row),
        };
    }

    void invalidate_frame() {
        // The raster's memory is kept for the next frame of the same size.
        frame.valid = false;
    }

    void drop_card_caches(Entry& entry) {
        entry.raster.reset();
        entry.pending.reset();
    }

    void invalidate_measurements() {
        for (auto& entry : entries) {
            entry.measured = false;
            drop_card_caches(entry);
        }
        measured_width = 0;
        measurements_dirty = true;
        invalidate_frame();
    }

    /// Offsets from exact heights where known and estimates elsewhere.
    void layout_offsets(int width) {
        int offset = 0;
        for (std::size_t i = 0; i < entries.size(); ++i) {
            auto& entry = entries[i];
            if (!entry.measured && entry.height == 0) {
                entry.height = estimate_height((*snapshot)[i], width);
            }
            entry.offset = offset;
            offset += entry.height;
        }
        total_height = std::max(offset, 1);
        measurements_dirty = false;
    }

    [[nodiscard]] std::size_t animation_key(std::size_t index,
                                            std::size_t tick,
                                            const ConversationRenderOptions& options) const {
        return message_uses_animation((*snapshot)[index], options.show_spinner) ? tick : 0;
    }

    /// Builds one card, lays it out at its own top and keeps it for drawing:
    /// as a raster when it is short enough, else as the laid-out element.
    /// Returns the card's height.
    int build_card(std::size_t index,
                   int width,
                   std::size_t tick,
                   ConversationRenderOptions options) {
        auto& entry = entries[index];
        const std::size_t key = animation_key(index, tick, options);
        auto hitboxes = std::make_unique<std::unordered_map<std::string, ftxui::Box>>();
        options.system_disclosure_hitboxes = hitboxes.get();
        auto element = render_history_message((*snapshot)[index], tick, options);
        const int height = layout_element(element, width, 0, 0);
        ++card_build_count;
        drop_card_caches(entry);
        // A card still streaming or animating is rebuilt next frame anyway;
        // keeping a raster of it would only allocate and free one per frame.
        const bool settled = !(*snapshot)[index].pending && key == 0;
        const int max_raster_rows =
            std::min(kMaxCardRasterRows, std::max(2 * viewport_rows, 1));
        if (settled && height <= max_raster_rows) {
            auto raster = std::make_unique<CardRaster>();
            raster->width = width;
            raster->animation_key = key;
            auto canvas = CellRaster::make_canvas(width, height);
            element->Render(canvas);
            raster->cells.capture(canvas);
            raster->hitboxes = std::move(*hitboxes);
            entry.raster = std::move(raster);
        } else {
            entry.pending = std::make_unique<MeasuredElement>(MeasuredElement{
                .width = width,
                .animation_key = key,
                .height = height,
                .element = std::move(element),
                .hitboxes = std::move(hitboxes),
            });
        }
        return height;
    }

    /// Exact layout of one card. Returns the height delta versus its estimate.
    int measure(std::size_t index,
                int width,
                std::size_t tick,
                const ConversationRenderOptions& options) {
        auto& entry = entries[index];
        const int previous = entry.height;
        entry.height = build_card(index, width, tick, options);
        entry.measured = true;
        ++message_measure_count;
        measurements_dirty = true;
        return entry.height - previous;
    }

    /// Measures only the cards that intersect the viewport — O(viewport), not
    /// O(transcript) — so resuming a long session or resizing the terminal
    /// costs the same as drawing one screen. Off-screen cards keep estimates
    /// until they scroll into view. When the user is reading history, height
    /// corrections above the focus line shift focus_y by the same amount so
    /// the content on screen does not move (scroll anchoring).
    void ensure_visible_measurements(int width,
                                     int viewport_height,
                                     std::size_t tick,
                                     ConversationRenderOptions options,
                                     ConversationScrollAnchor& anchor) {
        width = std::max(width, 1);
        if (measured_width != width) {
            // Previous heights remain as estimates for the new width.
            for (auto& entry : entries) {
                entry.measured = false;
                drop_card_caches(entry);
            }
            measured_width = width;
            measurements_dirty = true;
        }
        if (measurements_dirty) {
            layout_offsets(width);
        }

        options.system_disclosure_hitboxes = nullptr;
        if (anchor.follow_bottom) {
            // Measure upward from the last card until the screen is covered,
            // plus the neighbor above: estimates must never decide that a card
            // poking into the viewport stays hidden.
            for (std::size_t pass = 0; pass < entries.size(); ++pass) {
                int covered = 0;
                std::size_t top = entries.size();
                bool measured_any = false;
                for (std::size_t i = entries.size(); i-- > 0 && covered < viewport_height;) {
                    if (!entries[i].measured) {
                        static_cast<void>(measure(i, width, tick, options));
                        measured_any = true;
                    }
                    top = i;
                    covered += entries[i].height;
                }
                if (top > 0 && !entries[top - 1].measured) {
                    static_cast<void>(measure(top - 1, width, tick, options));
                    measured_any = true;
                }
                if (measurements_dirty) {
                    layout_offsets(width);
                }
                if (!measured_any) break;
            }
            return;
        }

        // Each pass measures at least one new card, so this terminates; the
        // bound only guards against pathological estimate oscillation.
        const auto placed = placement_target(anchor);
        for (std::size_t pass = 0; pass < entries.size(); ++pass) {
            // A card with a place on the screen is put there again on every
            // pass: measuring the cards around it moves it.
            if (placed) {
                anchor.focus_y = placement_focus(entries[*placed], *anchor.placement, viewport_height);
            }
            anchor.focus_y = std::clamp(anchor.focus_y, 0, total_height);
            const int scroll_top = std::clamp(
                anchor.focus_y - (viewport_height - 1) / 2,
                0,
                std::max(total_height - viewport_height, 0));

            auto targets = visible_entries(scroll_top, viewport_height);
            if (!targets.empty()) {
                if (targets.front() > 0) targets.push_back(targets.front() - 1);
                if (targets.back() + 1 < entries.size()) targets.push_back(targets.back() + 1);
            } else if (!entries.empty()) {
                targets.push_back(entries.size() - 1);
            }

            int focus_shift = 0;
            bool measured_any = false;
            for (const std::size_t index : targets) {
                if (entries[index].measured) continue;
                const bool above_focus =
                    entries[index].offset + entries[index].height <= anchor.focus_y;
                const int delta = measure(index, width, tick, options);
                if (above_focus) focus_shift += delta;
                measured_any = true;
            }
            if (!measured_any) break;
            layout_offsets(width);
            anchor.focus_y += focus_shift;
        }
        if (placed) {
            anchor.focus_y = std::clamp(
                placement_focus(entries[*placed], *anchor.placement, viewport_height),
                0, total_height);
            anchor.placement.reset();
        }
    }

    /// The focus line that puts @p entry where @p placement wants it.
    [[nodiscard]] static int placement_focus(const Entry& entry,
                                             const ConversationCardPlacement& placement,
                                             int viewport_height) {
        int top_row = placement.top_row;
        if (placement.opening) {
            const auto& [header_row, closed_height] = *placement.opening;
            const int last_opened_row = header_row + entry.height - closed_height;
            top_row = std::max(
                top_row, std::min(header_row, last_opened_row - viewport_height + 1));
        }
        return entry.offset + top_row + (viewport_height - 1) / 2;
    }

    /// The card the anchor has a place for, once it is in the transcript. A
    /// request for a card not there yet (the transcript is being replaced)
    /// waits for it.
    [[nodiscard]] std::optional<std::size_t> placement_target(
        const ConversationScrollAnchor& anchor) const {
        if (!anchor.placement) return std::nullopt;
        const auto it = std::ranges::find(entries, anchor.placement->message_id, &Entry::id);
        if (it == entries.end()) return std::nullopt;
        return static_cast<std::size_t>(it - entries.begin());
    }

    std::vector<std::size_t> visible_entries(int scroll_top, int viewport_height) const {
        std::vector<std::size_t> result;
        const int scroll_bottom = scroll_top + std::max(viewport_height, 1);
        const auto first = std::ranges::upper_bound(
            entries,
            scroll_top,
            {},
            [](const Entry& entry) { return entry.offset + entry.height; });
        result.reserve(static_cast<std::size_t>(std::max(viewport_height, 1)));
        for (auto it = first; it != entries.end() && it->offset < scroll_bottom; ++it) {
            const std::size_t i = static_cast<std::size_t>(it - entries.begin());
            result.push_back(i);
        }
        return result;
    }

    bool prepare(int width,
                 int viewport_height,
                 std::size_t tick,
                 ConversationRenderOptions options,
                 const std::shared_ptr<ConversationScrollAnchor>& anchor) {
        viewport_height = std::max(viewport_height, 1);
        viewport_rows = viewport_height;
        const int previous_total = total_height;
        const std::size_t previous_measures = message_measure_count;
        ensure_visible_measurements(width, viewport_height, tick, options, *anchor);
        if (message_measure_count != previous_measures) {
            invalidate_frame();  // offsets moved under the cached raster
        }
        const bool height_changed = total_height != previous_total;
        anchor->content_height = total_height;
        if (anchor->follow_bottom) {
            anchor->focus_y = total_height;
        } else {
            anchor->focus_y = std::clamp(anchor->focus_y, 0, total_height);
        }

        const int max_scroll = std::max(total_height - viewport_height, 0);
        const int scroll_top = std::clamp(
            anchor->focus_y - (viewport_height - 1) / 2,
            0,
            max_scroll);
        if (std::exchange(anchor->follow_if_at_bottom, false) && scroll_top == max_scroll) {
            anchor->follow_bottom = true;
            anchor->focus_y = total_height;
        }
        const bool geometry_reusable = frame.valid
            && frame.width == width
            && frame.height == viewport_height
            && frame.scroll_top == scroll_top
            && frame.generation == generation;
        if (geometry_reusable
            && (!frame.animated || frame.animation_tick == tick)) {
            return height_changed;
        }

        auto visible = visible_entries(scroll_top, viewport_height);
        const bool animated = std::ranges::any_of(visible, [&](std::size_t index) {
            return message_uses_animation((*snapshot)[index], options.show_spinner);
        });
        const std::size_t animation_key = animated ? tick : 0;

        frame.visible_entries = std::move(visible);
        frame.scroll_top = scroll_top;
        frame.width = width;
        frame.height = viewport_height;
        frame.generation = generation;
        frame.animation_tick = animation_key;
        frame.animated = animated;
        if (!frame.raster || frame.raster->dimx() != width
            || frame.raster->dimy() != viewport_height) {
            frame.raster.emplace(width, viewport_height);
        }
        frame.raster->Clear();
        frame.valid = true;
        frame.hitboxes.clear();

        const ftxui::Box viewport_box{0, width - 1, 0, viewport_height - 1};
        for (const std::size_t index : frame.visible_entries) {
            draw_card(index, width, tick, options, entries[index].offset - scroll_top,
                      viewport_box);
        }
        // Only the cards on screen keep a raster, so memory stays bounded by
        // the viewport however long the transcript grows.
        for (std::size_t i = 0; i < entries.size(); ++i) {
            if (!std::ranges::binary_search(frame.visible_entries, i)) {
                drop_card_caches(entries[i]);
            }
        }
        ++viewport_build_count;
        return height_changed;
    }

    /// Draws one visible card into the viewport raster with its top at
    /// @p local_y, building it only when no cached form is current.
    void draw_card(std::size_t index,
                   int width,
                   std::size_t tick,
                   const ConversationRenderOptions& options,
                   int local_y,
                   const ftxui::Box& viewport_box) {
        auto& entry = entries[index];
        const std::size_t key = animation_key(index, tick, options);
        const bool raster_current = entry.raster
            && entry.raster->width == width
            && entry.raster->animation_key == key;
        const bool pending_current = entry.pending
            && entry.pending->width == width
            && entry.pending->animation_key == key;
        if (!raster_current && !pending_current) {
            static_cast<void>(build_card(index, width, tick, options));
        }

        if (entry.raster) {
            entry.raster->cells.layer_onto(*frame.raster, 0, local_y, viewport_box);
            for (const auto& [id, local] : entry.raster->hitboxes) {
                auto box = local;
                box.Shift(0, local_y);
                frame.hitboxes[id] = ftxui::Box::Intersection(box, viewport_box);
            }
            return;
        }

        // A tall card: move the laid-out element to its place and let the
        // viewport clip it. Same width, so the requirement still holds and a
        // single SetBox repositions every child.
        auto pending = std::move(entry.pending);
        pending->element->SetBox(
            ftxui::Box{0, width - 1, local_y, local_y + pending->height - 1});
        pending->element->Render(*frame.raster);
        for (const auto& [id, box] : *pending->hitboxes) {
            frame.hitboxes[id] = box;
        }
    }
};

class TranscriptViewportNode final : public ftxui::Node {
public:
    TranscriptViewportNode(
        std::shared_ptr<TranscriptViewport::State> state,
        std::size_t tick,
        ConversationRenderOptions options,
        std::shared_ptr<ConversationScrollAnchor> anchor,
        std::unordered_map<std::string, ftxui::Box>* disclosure_hitboxes)
        : state_(std::move(state)),
          tick_(tick),
          options_(std::move(options)),
          anchor_(std::move(anchor)),
          disclosure_hitboxes_(disclosure_hitboxes) {}

    void ComputeRequirement() override {
        requirement_ = {};
        requirement_.min_x = kScrollbarColumns + 1;
        requirement_.min_y = std::max(state_->total_height, 1);
        requirement_.flex_grow_x = 1;
        requirement_.flex_shrink_x = 1;
        requirement_.flex_grow_y = 1;
        requirement_.flex_shrink_y = 1;
    }

    void SetBox(ftxui::Box box) override {
        Node::SetBox(box);
        const int viewport_width = std::max(box.x_max - box.x_min + 1, 1);
        content_width_ = std::max(viewport_width - kScrollbarColumns, 1);
        viewport_height_ = std::max(box.y_max - box.y_min + 1, 1);
        state_->screen_box = box;
        needs_layout_iteration_ |= state_->prepare(
            content_width_, viewport_height_, tick_, options_, anchor_);
        publish_hitboxes();
    }

    void Check(Status* status) override {
        if (status->iteration == 0) {
            status->need_iteration = true;
        }
        if (needs_layout_iteration_) {
            status->need_iteration = true;
            needs_layout_iteration_ = false;
        }
    }

    void Select(ftxui::Selection& selection) override {
        selection_elements_.clear();
        const auto& visible = state_->frame.visible_entries;
        if (visible.empty()) {
            return;
        }
        if (!state_->pointer_selection) {
            // Not made with the pointer: its cells are all there is to go by.
            if (!ftxui::Box::Intersection(selection.GetBox(), box_).IsEmpty()) {
                select_cards(selection, visible.front(), visible.back());
            }
            return;
        }

        const auto placed = state_->place_selection();
        if (!placed) {
            return;
        }
        ftxui::Selection on_text(
            placed->start_x, placed->start_y, placed->end_x, placed->end_y);
        select_cards(on_text, placed->first_entry, placed->last_entry);
        if (const auto text = on_text.GetParts(); !text.empty()) {
            selection.AddPart(text, box_.y_min, box_.x_min, box_.x_max);
        }
    }

    void Render(ftxui::Screen& screen) override {
        if (!selection_elements_.empty()) {
            // Selection needs the native message nodes so FTXUI can collect
            // their text and apply per-cell highlighting. Those nodes are laid
            // out in transcript coordinates, which means the first/last visible
            // card can extend beyond this viewport. Clip the direct render just
            // like FTXUI's frame decorator does; otherwise an active selection
            // can paint the offscreen portion over siblings such as the startup
            // banner, prompt, and status bar.
            const ftxui::AutoReset<ftxui::Box> stencil(
                &screen.stencil,
                ftxui::Box::Intersection(box_, screen.stencil));
            for (const auto& element : selection_elements_) {
                element->Render(screen);
            }
        } else if (state_->frame.raster.has_value()) {
            blit(screen, *state_->frame.raster);
        }
        render_scrollbar(screen);
    }

private:
    /// Selects the text of cards @p first to @p last, on screen or not.
    ///
    /// Selection is rare and semantic fidelity matters more than caching.
    /// Rebuild the cards, let their native Select() methods add exact text
    /// parts, and keep the visible ones for Render() to draw highlighted. A
    /// selection scrolled out of view leaves the cached frame to be drawn.
    void select_cards(ftxui::Selection& selection, std::size_t first, std::size_t last) {
        const auto& visible = state_->frame.visible_entries;
        const bool on_screen = first <= visible.back() && last >= visible.front();
        if (on_screen) {
            first = std::min(first, visible.front());
            last = std::max(last, visible.back());
        }
        for (std::size_t index = first; index <= last; ++index) {
            const bool shown = index >= visible.front() && index <= visible.back();
            auto selection_options = options_;
            selection_options.system_disclosure_hitboxes =
                shown ? disclosure_hitboxes_ : nullptr;
            auto element = render_history_message(
                (*state_->snapshot)[index], tick_, selection_options);
            const auto& entry = state_->entries[index];
            const int y = box_.y_min + entry.offset - state_->frame.scroll_top;
            layout_element(element, content_width_, box_.x_min, y);
            element->Select(selection);
            if (shown) selection_elements_.push_back(std::move(element));
        }
    }

    void publish_hitboxes() {
        if (disclosure_hitboxes_ == nullptr) {
            return;
        }
        disclosure_hitboxes_->clear();
        for (const auto& [id, local] : state_->frame.hitboxes) {
            auto translated = local;
            translated.Shift(box_.x_min, box_.y_min);
            (*disclosure_hitboxes_)[id] = translated;
        }
    }

    void blit(ftxui::Screen& target, const ftxui::Screen& source) const {
        const int rows = std::min(viewport_height_, source.dimy());
        const int columns = std::min(content_width_, source.dimx());
        for (int y = 0; y < rows; ++y) {
            for (int x = 0; x < columns; ++x) {
                const auto& source_cell = source.CellAt(x, y);
                auto& target_cell = target.CellAt(box_.x_min + x, box_.y_min + y);

                // A cached viewport is a transparent child surface. Preserve
                // styles already applied by outer FTXUI decorators, exactly as
                // direct child rendering would, and layer the cached card style
                // over them instead of replacing the whole Cell.
                target_cell.character = source_cell.character;
                target_cell.bold |= source_cell.bold;
                target_cell.dim |= source_cell.dim;
                target_cell.italic |= source_cell.italic;
                target_cell.inverted ^= source_cell.inverted;
                target_cell.underlined |= source_cell.underlined;
                target_cell.underlined_double |= source_cell.underlined_double;
                target_cell.strikethrough |= source_cell.strikethrough;
                target_cell.automerge |= source_cell.automerge;

                if (source_cell.foreground_color != ftxui::Color::Default) {
                    target_cell.foreground_color = source_cell.foreground_color.IsOpaque()
                        ? source_cell.foreground_color
                        : ftxui::Color::Blend(
                            target_cell.foreground_color,
                            source_cell.foreground_color);
                }
                if (source_cell.background_color != ftxui::Color::Default) {
                    target_cell.background_color = source_cell.background_color.IsOpaque()
                        ? source_cell.background_color
                        : ftxui::Color::Blend(
                            target_cell.background_color,
                            source_cell.background_color);
                }
                if (source_cell.hyperlink != 0) {
                    target_cell.hyperlink = target.RegisterHyperlink(
                        source.Hyperlink(source_cell.hyperlink));
                }
            }
        }
    }

    void render_scrollbar(ftxui::Screen& screen) const {
        const int total = state_->total_height;
        if (total <= viewport_height_ || box_.x_max < box_.x_min) {
            return;
        }

        const int x = box_.x_max;
        const int doubled_size = std::max(
            2 * viewport_height_ * viewport_height_ / std::max(total, 1),
            1);
        const int doubled_start =
            2 * state_->frame.scroll_top * viewport_height_ / std::max(total, 1);
        for (int row = 0; row < viewport_height_; ++row) {
            const int upper = 2 * row;
            const int lower = upper + 1;
            const bool up = doubled_start <= upper
                && upper <= doubled_start + doubled_size;
            const bool down = doubled_start <= lower
                && lower <= doubled_start + doubled_size;
            screen.CellAt(x, box_.y_min + row).character =
                up ? (down ? "┃" : "╹") : (down ? "╻" : " ");
        }
    }

    std::shared_ptr<TranscriptViewport::State> state_;
    std::size_t tick_;
    ConversationRenderOptions options_;
    std::shared_ptr<ConversationScrollAnchor> anchor_;
    std::unordered_map<std::string, ftxui::Box>* disclosure_hitboxes_;
    int content_width_ = 1;
    int viewport_height_ = 1;
    bool needs_layout_iteration_ = false;
    std::vector<ftxui::Element> selection_elements_;
};

TranscriptViewport::TranscriptViewport()
    : state_(std::make_shared<State>()) {}

TranscriptViewport::~TranscriptViewport() = default;
TranscriptViewport::TranscriptViewport(TranscriptViewport&&) noexcept = default;
TranscriptViewport& TranscriptViewport::operator=(TranscriptViewport&&) noexcept = default;

TranscriptViewport::SyncResult TranscriptViewport::Sync(
    MessageSnapshot snapshot,
    std::size_t structural_key) {
    static const auto empty = std::make_shared<const std::vector<UiMessage>>();
    if (!snapshot) {
        snapshot = empty;
    }

    const std::size_t previous_count = state_->entries.size();
    if (snapshot.get() == state_->snapshot.get()
        && structural_key == state_->structural_key
        && state_->has_snapshot) {
        return {previous_count, previous_count, false};
    }

    std::vector<std::size_t> fingerprints;
    fingerprints.reserve(snapshot->size());
    for (const auto& message : *snapshot) {
        const auto fingerprint = message_fingerprint(message);
        fingerprints.push_back(fingerprint);
    }

    bool exact_content_match = state_->has_snapshot
        && state_->entries.size() == snapshot->size();
    for (std::size_t i = 0; exact_content_match && i < snapshot->size(); ++i) {
        exact_content_match = state_->entries[i].id == (*snapshot)[i].id
            && state_->entries[i].fingerprint == fingerprints[i];
    }
    const bool content_changed = state_->has_snapshot && !exact_content_match;
    const bool structure_changed = !state_->has_snapshot
        || structural_key != state_->structural_key;
    const bool visual_changed = !state_->has_snapshot || content_changed || structure_changed;

    if (visual_changed) {
        // Also when the structure changed: the old heights are measured anew
        // before a card is drawn, but until then they are far better estimates
        // than the text alone gives, and keep the view from jumping.
        std::unordered_map<std::string, State::Entry> reusable;
        reusable.reserve(state_->entries.size());
        for (auto& entry : state_->entries) {
            reusable.emplace(entry.id, std::move(entry));
        }

        std::vector<State::Entry> next;
        next.reserve(snapshot->size());
        for (std::size_t i = 0; i < snapshot->size(); ++i) {
            const auto& message = (*snapshot)[i];
            auto found = reusable.find(message.id);
            if (found != reusable.end()
                && found->second.fingerprint == fingerprints[i]) {
                next.push_back(std::move(found->second));
            } else {
                next.push_back(State::Entry{
                    .id = message.id,
                    .fingerprint = fingerprints[i],
                });
            }
        }
        state_->entries = std::move(next);
        if (structure_changed) {
            state_->invalidate_measurements();
        } else {
            state_->measurements_dirty = true;
            state_->invalidate_frame();
        }
        ++state_->generation;
        ++state_->cache_build_count;
    }

    state_->snapshot = std::move(snapshot);
    state_->structural_key = structural_key;
    state_->has_snapshot = true;
    return {previous_count, state_->entries.size(), content_changed};
}

ftxui::Element TranscriptViewport::Render(
    std::size_t tick,
    ConversationRenderOptions options,
    std::shared_ptr<ConversationScrollAnchor> scroll_anchor,
    std::unordered_map<std::string, ftxui::Box>* disclosure_hitboxes) {
    return std::make_shared<TranscriptViewportNode>(
        state_, tick, std::move(options), std::move(scroll_anchor), disclosure_hitboxes);
}

void TranscriptViewport::TrackSelection(const ftxui::Mouse& mouse) {
    state_->track_selection(mouse);
}

std::optional<ConversationCardPlacement> TranscriptViewport::PlacementAt(
    int y, bool opening) const {
    const auto point = state_->content_point(state_->screen_box.x_min, y);
    if (!point) return std::nullopt;
    ConversationCardPlacement placement{
        .message_id = point->entry_id,
        .top_row = point->row - (y - state_->screen_box.y_min),
    };
    if (opening) {
        const auto entry = std::ranges::find(
            state_->entries, point->entry_id, &State::Entry::id);
        placement.opening = {.header_row = point->row, .closed_height = entry->height};
    }
    return placement;
}

std::size_t TranscriptViewport::CacheBuildCount() const noexcept {
    return state_->cache_build_count;
}

std::size_t TranscriptViewport::ViewportBuildCount() const noexcept {
    return state_->viewport_build_count;
}

std::size_t TranscriptViewport::MessageMeasureCount() const noexcept {
    return state_->message_measure_count;
}

std::size_t TranscriptViewport::CardBuildCount() const noexcept {
    return state_->card_build_count;
}

} // namespace tui
