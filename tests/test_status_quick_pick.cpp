#include "tui/AnchoredPopover.hpp"
#include "tui/PromptComponents.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <ftxui/screen/screen.hpp>
#include <optional>
#include <string>
#include <vector>

using Catch::Matchers::ContainsSubstring;
using tui::StatusPopoverKind;
using tui::StatusQuickPickRow;
using tui::StatusQuickPickState;

namespace {

std::string strip_sgr(const std::string& raw) {
    // Drop SGR sequences so assertions see the text a user reads.
    std::string plain;
    for (std::size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] == '\x1b' && i + 1 < raw.size() && raw[i + 1] == '[') {
            i += 2;
            while (i < raw.size() && raw[i] != 'm') ++i;
            continue;
        }
        plain.push_back(raw[i]);
    }
    return plain;
}

ftxui::Event mouse_event(ftxui::Mouse::Button button, int x, int y,
                         ftxui::Mouse::Motion motion = ftxui::Mouse::Pressed) {
    ftxui::Mouse mouse;
    mouse.button = button;
    mouse.motion = motion;
    mouse.x = x;
    mouse.y = y;
    return ftxui::Event::Mouse("", mouse);
}

StatusQuickPickState model_state() {
    StatusQuickPickState state;
    state.active = true;
    state.kind = StatusPopoverKind::Model;
    state.title = "Anthropic";
    state.rows = {
        {.label = "claude-opus-5", .hint = "cache warm, 4m left",
         .value = "anthropic claude-opus-5", .active = true},
        {.label = "claude-sonnet-5", .hint = "re-sends 160k",
         .value = "anthropic claude-sonnet-5"},
        {.label = "claude-haiku-4-5", .value = "anthropic claude-haiku-4-5",
         .disabled = true},
        {.label = "claude-fable-5", .value = "anthropic claude-fable-5"},
    };
    return state;
}

// The popover drawn at rows 5..20, columns 10..60; row i of the list sits on
// its own line starting at row 8, as the renderer lays them out.
constexpr ftxui::Box kPopover{10, 60, 5, 20};

std::vector<ftxui::Box> row_boxes(std::size_t count) {
    std::vector<ftxui::Box> boxes;
    for (std::size_t i = 0; i < count; ++i) {
        boxes.push_back({11, 59, 8 + static_cast<int>(i), 8 + static_cast<int>(i)});
    }
    return boxes;
}

} // namespace

TEST_CASE("Upward popover placement mirrors the downward one",
          "[tui][popover][status_quick_pick]") {
    const ftxui::Box screen{0, 119, 0, 39};

    SECTION("left edge lines up with the anchor, bottom one row above it") {
        const auto box = tui::place_popover_above(
            {10, 25, 30, 30}, screen, 12, {.preferred_width = 60});
        CHECK(box.x_min == 10);
        CHECK(box.x_max == 69);
        CHECK(box.y_min == 18);
        CHECK(box.y_max == 29);
    }
    SECTION("narrows to stay above the anchor") {
        const auto box = tui::place_popover_above(
            {50, 65, 30, 30}, screen, 12, {.preferred_width = 96, .min_width = 60});
        CHECK(box.x_min == 50);
        CHECK(box.x_max == 118);
        CHECK(box.y_max == 29);
    }
    SECTION("slides left once it cannot narrow further") {
        const auto box = tui::place_popover_above(
            {90, 105, 30, 30}, screen, 12, {.preferred_width = 60, .min_width = 40});
        CHECK(box.x_max == 118);
        CHECK(box.x_min == 79);
    }
    SECTION("cuts the height to the room above the anchor") {
        const auto box = tui::place_popover_above({4, 18, 15, 15}, {0, 49, 0, 19}, 30);
        CHECK(box.x_min == 1);
        CHECK(box.x_max == 48);
        CHECK(box.y_min == 1);
        CHECK(box.y_max == 14);
    }
    SECTION("without an anchor it is centred at the bottom") {
        const auto box = tui::place_popover_above(
            tui::kEmptyBox, screen, 5, {.preferred_width = 60});
        CHECK(box.x_min == 30);
        CHECK(box.y_max == 38);
        CHECK(box.y_min == 34);
    }
    SECTION("end alignment lines the right edges up") {
        const auto box = tui::place_popover_above(
            {90, 105, 30, 30}, screen, 12,
            {.preferred_width = 60, .align = tui::PopoverAlign::end});
        CHECK(box.x_max == 105);
        CHECK(box.x_min == 46);
        CHECK(box.y_max == 29);
    }
}

TEST_CASE("Upward popover overlay reads the anchor laid out in the same frame",
          "[tui][popover][status_quick_pick]") {
    ftxui::Box anchor = tui::kEmptyBox;
    ftxui::Box popover_box = tui::kEmptyBox;
    auto base = ftxui::vbox({
        ftxui::text("transcript line one"),
        ftxui::text("transcript line two"),
        ftxui::text("transcript line three"),
        ftxui::hbox({ftxui::text("  "), ftxui::text("BADGE") | ftxui::reflect(anchor)}),
    });
    auto element = tui::overlay_popover_above(
        std::move(base), ftxui::text("PICK"), &anchor,
        {.preferred_width = 6, .min_width = 6, .margin = 0}, &popover_box);
    auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(40),
                                        ftxui::Dimension::Fixed(4));
    ftxui::Render(screen, element);

    CHECK(popover_box.x_min == 2);
    CHECK(popover_box.y_min == 2);
    CHECK(popover_box.y_max == 2);
    const auto output = strip_sgr(screen.ToString());
    CHECK_THAT(output, ContainsSubstring("BADGE"));
    // Drawn above the badge, cleared underneath, and the base around it kept.
    CHECK_THAT(output, ContainsSubstring("trPICK"));
    CHECK_THAT(output, ContainsSubstring("transcript line two"));
}

TEST_CASE("Status badge at rest reads exactly like the plain badge",
          "[tui][status_quick_pick]") {
    ftxui::Box provider_box = tui::kEmptyBox;
    ftxui::Box model_box = tui::kEmptyBox;
    ftxui::Box effort_box = tui::kEmptyBox;
    auto element = tui::render_model_status_badge(
        "Anthropic", "claude-opus-5", "high", true, true,
        {&provider_box}, {&model_box}, {&effort_box});
    auto screen = ftxui::Screen::Create(ftxui::Dimension::Fit(element),
                                        ftxui::Dimension::Fit(element));
    ftxui::Render(screen, element);
    const auto output = strip_sgr(screen.ToString());

    CHECK_THAT(output, ContainsSubstring(
        tui::format_model_status_badge("Anthropic", "claude-opus-5", "high")));
    // No chevron anywhere at rest.
    CHECK(output.find("\u25be") == std::string::npos);
    CHECK(output.find("\u25b4") == std::string::npos);
    // Each segment owns its label plus the trailing padding cell.
    CHECK(provider_box.x_min == 1);
    CHECK(provider_box.x_max - provider_box.x_min + 1 == 10);
    CHECK(model_box.x_min == 13);
    CHECK(model_box.x_max - model_box.x_min + 1 == 14);
    CHECK(effort_box.x_min == 29);
    CHECK(effort_box.x_max - effort_box.x_min + 1 == 5);
    CHECK(screen.dimx() == 34);
}

TEST_CASE("Hover and open chevrons never change the badge's width",
          "[tui][status_quick_pick]") {
    const auto render_with = [](bool hovered, bool open) {
        ftxui::Box provider_box = tui::kEmptyBox;
        ftxui::Box model_box = tui::kEmptyBox;
        ftxui::Box effort_box = tui::kEmptyBox;
        auto element = tui::render_model_status_badge(
            "Anthropic", "claude-opus-5", "high", true, true,
            {&provider_box, hovered, open}, {&model_box}, {&effort_box});
        auto screen = ftxui::Screen::Create(ftxui::Dimension::Fit(element),
                                            ftxui::Dimension::Fit(element));
        ftxui::Render(screen, element);
        return std::pair{strip_sgr(screen.ToString()), screen.dimx()};
    };
    const auto [rest, rest_width] = render_with(false, false);
    const auto [hovered, hovered_width] = render_with(true, false);
    const auto [open, open_width] = render_with(false, true);

    CHECK(rest_width == 34);
    CHECK(hovered_width == rest_width);
    CHECK(open_width == rest_width);
    CHECK(rest.find("\u25be") == std::string::npos);
    CHECK_THAT(hovered, ContainsSubstring("anthropic\u25be"));
    CHECK_THAT(open, ContainsSubstring("anthropic\u25b4"));
    // The chevron occupies the padding cell the rest state already had.
    auto hover_as_rest = hovered;
    hover_as_rest.replace(hover_as_rest.find("\u25be"), std::string("\u25be").size(), " ");
    CHECK(hover_as_rest == rest);
}

TEST_CASE("Every footer hotspot shows the badge's chevron in its padding cell",
          "[tui][status_quick_pick]") {
    const auto render_with = [](auto label, bool hovered, bool open) {
        ftxui::Box box = tui::kEmptyBox;
        auto element = tui::render_status_hotspot(label, {&box, hovered, open});
        auto screen = ftxui::Screen::Create(ftxui::Dimension::Fit(element),
                                            ftxui::Dimension::Fit(element));
        ftxui::Render(screen, element);
        CHECK(box.x_max - box.x_min + 1 == screen.dimx());
        return strip_sgr(screen.ToString());
    };

    // A padded pill gives its trailing space to the chevron: same width.
    CHECK(render_with(" BUILD ", false, false) == " BUILD ");
    CHECK(render_with(" BUILD ", true, false) == " BUILD\u25be");
    CHECK(render_with(" BUILD ", false, true) == " BUILD\u25b4");
    // An unpadded element gains the cell, blank at rest.
    CHECK(render_with(ftxui::text(" 5h:21%"), false, false) == " 5h:21% ");
    CHECK(render_with(ftxui::text(" 5h:21%"), true, false) == " 5h:21%\u25be");
}

TEST_CASE("The mode quick-pick is titled MODE", "[tui][status_quick_pick]") {
    StatusQuickPickState state{.active = true, .kind = StatusPopoverKind::Mode,
                               .title = "Agent mode"};
    state.rows = {{.label = "BUILD", .value = "BUILD", .active = true},
                  {.label = "RESEARCH", .value = "RESEARCH"}};
    auto element = tui::render_status_quick_pick(state, 6);
    auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(60),
                                        ftxui::Dimension::Fit(element));
    ftxui::Render(screen, element);
    const auto output = strip_sgr(screen.ToString());
    CHECK_THAT(output, ContainsSubstring(" MODE "));
    CHECK_THAT(output, ContainsSubstring("Agent mode"));
    CHECK_THAT(output, ContainsSubstring("[2] RESEARCH"));
}

TEST_CASE("The context popover reports the window above its compact action",
          "[tui][status_quick_pick]") {
    core::context::ContextWindowSnapshot snapshot{
        .estimated_context_tokens = 80'000,
        .max_context_tokens = 210'000,
        .usable_context_tokens = 200'000,
        .remaining_pct = 60,
        .composition = {.instructions = 10'000, .prompts = 4'000, .replies = 16'000,
                        .tool_calls = 2'000, .tool_results = 48'000},
        .auto_compact_tokens = 150'000,
    };
    StatusQuickPickState state{.active = true, .kind = StatusPopoverKind::Context,
                               .title = "claude-opus-5"};
    state.rows = {{.label = "Compact now", .value = "compact"}};
    const auto render = [&] {
        auto element = tui::render_status_quick_pick(
            state, 6, nullptr, false, 0, tui::render_context_window_summary(snapshot));
        auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(76),
                                            ftxui::Dimension::Fit(element));
        ftxui::Render(screen, element);
        return strip_sgr(screen.ToString());
    };

    auto output = render();
    CHECK_THAT(output, ContainsSubstring(" CONTEXT "));
    CHECK_THAT(output, ContainsSubstring("60% left"));
    CHECK_THAT(output, ContainsSubstring("80k of 200k used"));
    CHECK_THAT(output, ContainsSubstring("210k window, 10k kept for the reply"));
    CHECK_THAT(output, ContainsSubstring("Tool results"));
    CHECK_THAT(output, ContainsSubstring("48k  60%"));
    CHECK_THAT(output, ContainsSubstring("Auto-compact at 150k  \u00b7  70k to go"));
    CHECK_THAT(output, ContainsSubstring("[1] Compact now"));
    // The report comes before the action.
    CHECK(output.find("Auto-compact") < output.find("Compact now"));

    // A short terminal keeps the reading and the action, not the breakdown.
    auto brief = tui::render_context_window_summary(snapshot, false);
    auto brief_screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(76),
                                              ftxui::Dimension::Fit(brief));
    ftxui::Render(brief_screen, brief);
    const auto brief_output = strip_sgr(brief_screen.ToString());
    CHECK_THAT(brief_output, ContainsSubstring("60% left"));
    CHECK_THAT(brief_output, !ContainsSubstring("Tool results"));
    CHECK_THAT(brief_output, ContainsSubstring("Auto-compact at 150k"));

    snapshot.composition.prompts = 95;
    snapshot.composition.instructions += 3'905;
    CHECK_THAT(render(), ContainsSubstring("95  <1%"));
    snapshot.composition.prompts = 0;
    snapshot.composition.instructions += 95;
    CHECK_THAT(render(), ContainsSubstring("0   0%"));

    snapshot.auto_compact_tokens = 0;
    CHECK_THAT(render(), ContainsSubstring("Auto-compact is off"));
    snapshot.usable_context_tokens = 0;
    snapshot.max_context_tokens = 0;
    CHECK_THAT(render(), ContainsSubstring("window size is unknown"));
}

TEST_CASE("Hidden badge segments claim no clicks and narrow bars stay plain",
          "[tui][status_quick_pick]") {
    ftxui::Box provider_box = tui::kEmptyBox;
    ftxui::Box model_box = tui::kEmptyBox;
    ftxui::Box effort_box = tui::kEmptyBox;
    auto element = tui::render_model_status_badge(
        "Anthropic", "claude-opus-5", "none", false, false,
        {&provider_box}, {&model_box}, {&effort_box});
    auto screen = ftxui::Screen::Create(ftxui::Dimension::Fit(element),
                                        ftxui::Dimension::Fit(element));
    ftxui::Render(screen, element);
    const auto output = strip_sgr(screen.ToString());

    CHECK_THAT(output, ContainsSubstring(
        tui::format_model_status_badge("", "claude-opus-5", "")));
    CHECK(provider_box.x_max < provider_box.x_min);
    CHECK(effort_box.x_max < effort_box.x_min);
    CHECK(model_box.x_max >= model_box.x_min);

    // The internal "none" reads as the command language's "off".
    auto effort_element = tui::render_model_status_badge(
        "", "m", "none", false, true, {}, {}, {&effort_box});
    auto effort_screen = ftxui::Screen::Create(ftxui::Dimension::Fit(effort_element),
                                               ftxui::Dimension::Fit(effort_element));
    ftxui::Render(effort_screen, effort_element);
    CHECK_THAT(strip_sgr(effort_screen.ToString()), ContainsSubstring("off"));
}

TEST_CASE("Quick-pick popover lists its rows and reflects only the visible ones",
          "[tui][status_quick_pick]") {
    auto state = model_state();
    std::vector<ftxui::Box> boxes;
    auto element = tui::render_status_quick_pick(state, 6, &boxes);
    auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(76),
                                        ftxui::Dimension::Fit(element));
    ftxui::Render(screen, element);
    const auto output = strip_sgr(screen.ToString());

    CHECK_THAT(output, ContainsSubstring("MODEL"));
    CHECK_THAT(output, ContainsSubstring("Anthropic"));
    CHECK_THAT(output, ContainsSubstring("[1]"));
    CHECK_THAT(output, !ContainsSubstring("[3]"));
    CHECK_THAT(output, ContainsSubstring("claude-opus-5"));
    CHECK_THAT(output, ContainsSubstring("cache warm, 4m left"));
    CHECK_THAT(output, ContainsSubstring("Enter: apply"));
    CHECK_THAT(output, ContainsSubstring("Esc: close"));
    REQUIRE(boxes.size() == 4);
    for (const auto& box : boxes) {
        CHECK(box.x_max >= box.x_min);
    }

    // A windowed list reflects only the rows it drew; the rest stay empty.
    state.rows.clear();
    for (int i = 0; i < 12; ++i) {
        state.rows.push_back({.label = "model-" + std::to_string(i),
                              .value = "m" + std::to_string(i)});
    }
    state.selected = 11;
    auto windowed = tui::render_status_quick_pick(state, 6, &boxes);
    auto windowed_screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(76),
                                                 ftxui::Dimension::Fit(windowed));
    ftxui::Render(windowed_screen, windowed);
    const auto windowed_output = strip_sgr(windowed_screen.ToString());
    CHECK_THAT(windowed_output, ContainsSubstring("6 more above"));
    CHECK_THAT(windowed_output, ContainsSubstring("[9] model-8"));
    CHECK_THAT(windowed_output, !ContainsSubstring("[10]"));
    CHECK_THAT(windowed_output, ContainsSubstring("model-9"));
    CHECK(windowed_output.find("more below") == std::string::npos);
    REQUIRE(boxes.size() == 12);
    for (int i = 0; i < 6; ++i) {
        CHECK(boxes[static_cast<std::size_t>(i)].x_max
              < boxes[static_cast<std::size_t>(i)].x_min);
    }
    for (int i = 6; i < 12; ++i) {
        CHECK(boxes[static_cast<std::size_t>(i)].x_max
              >= boxes[static_cast<std::size_t>(i)].x_min);
    }
}

TEST_CASE("Quick-pick hints elide to the popover width instead of overflowing",
          "[tui][status_quick_pick]") {
    auto state = model_state();
    state.rows[0].hint = std::string(200, 'x');
    auto element = tui::render_status_quick_pick(state, 6);
    auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(40),
                                        ftxui::Dimension::Fit(element));
    ftxui::Render(screen, element);
    const auto output = strip_sgr(screen.ToString());
    CHECK(output.find(std::string(41, 'x')) == std::string::npos);
    CHECK_THAT(output, ContainsSubstring("\u2026"));
}

TEST_CASE("Quick-pick navigation moves, wraps and skips disabled rows",
          "[tui][status_quick_pick]") {
    auto state = model_state();
    const auto boxes = row_boxes(state.rows.size());
    std::optional<std::string> apply;
    const auto send = [&](ftxui::Event event) {
        return tui::handle_status_quick_pick_event(state, event, kPopover, boxes, apply);
    };

    CHECK(send(ftxui::Event::ArrowDown));
    CHECK(state.selected == 1);
    // Row 2 is disabled: the next stop skips it.
    CHECK(send(ftxui::Event::ArrowDown));
    CHECK(state.selected == 3);
    // Wraps to the top.
    CHECK(send(ftxui::Event::ArrowDown));
    CHECK(state.selected == 0);
    CHECK(send(ftxui::Event::ArrowUp));
    CHECK(state.selected == 3);
    CHECK(send(ftxui::Event::Character('k')));
    CHECK(state.selected == 1);
    CHECK(send(ftxui::Event::Character('j')));
    CHECK(state.selected == 3);
    CHECK(send(ftxui::Event::Home));
    CHECK(state.selected == 0);
    CHECK(send(ftxui::Event::End));
    CHECK(state.selected == 3);
    CHECK_FALSE(apply.has_value());

    // The wheel moves over the popover and keeps scrolling elsewhere.
    CHECK(send(mouse_event(ftxui::Mouse::WheelUp, 20, 10)));
    CHECK(state.selected == 1);
    CHECK_FALSE(send(mouse_event(ftxui::Mouse::WheelDown, 70, 10)));
    CHECK(state.selected == 1);
}

TEST_CASE("Quick-pick applies on Enter, a digit or a row click",
          "[tui][status_quick_pick]") {
    auto state = model_state();
    const auto boxes = row_boxes(state.rows.size());
    std::optional<std::string> apply;
    const auto send = [&](ftxui::Event event) {
        return tui::handle_status_quick_pick_event(state, event, kPopover, boxes, apply);
    };

    SECTION("Enter applies the selection and closes") {
        state.selected = 1;
        CHECK(send(ftxui::Event::Return));
        REQUIRE(apply.has_value());
        CHECK(*apply == "anthropic claude-sonnet-5");
        CHECK_FALSE(state.active);
    }
    SECTION("a digit applies its row") {
        CHECK(send(ftxui::Event::Character('4')));
        REQUIRE(apply.has_value());
        CHECK(*apply == "anthropic claude-fable-5");
        CHECK_FALSE(state.active);
    }
    SECTION("a digit on a disabled row claims the key but applies nothing") {
        CHECK(send(ftxui::Event::Character('3')));
        CHECK_FALSE(apply.has_value());
        CHECK(state.active);
    }
    SECTION("a row click applies that row") {
        CHECK(send(mouse_event(ftxui::Mouse::Left, 20, 9)));
        REQUIRE(apply.has_value());
        CHECK(*apply == "anthropic claude-sonnet-5");
        CHECK_FALSE(state.active);
    }
    SECTION("a click inside the popover but off the rows is consumed") {
        CHECK(send(mouse_event(ftxui::Mouse::Left, 20, 19)));
        CHECK_FALSE(apply.has_value());
        CHECK(state.active);
    }
}

TEST_CASE("Quick-pick dismissal keeps outside clicks landing where they aimed",
          "[tui][status_quick_pick]") {
    auto state = model_state();
    const auto boxes = row_boxes(state.rows.size());
    std::optional<std::string> apply;
    const auto send = [&](ftxui::Event event) {
        return tui::handle_status_quick_pick_event(state, event, kPopover, boxes, apply);
    };

    SECTION("Esc and q close it") {
        CHECK(send(ftxui::Event::Escape));
        CHECK_FALSE(state.active);
        state.active = true;
        CHECK(send(ftxui::Event::Character('q')));
        CHECK_FALSE(state.active);
    }
    SECTION("an outside left-press dismisses without claiming the click") {
        CHECK_FALSE(send(mouse_event(ftxui::Mouse::Left, 5, 30)));
        CHECK_FALSE(state.active);
        CHECK_FALSE(apply.has_value());
    }
    SECTION("Ctrl+C and redraw notifications pass through") {
        CHECK_FALSE(send(ftxui::Event::Character("\x03")));
        CHECK(state.active);
        CHECK_FALSE(send(ftxui::Event::Custom));
        CHECK(state.active);
    }
    SECTION("other keystrokes stay out of the prompt") {
        CHECK(send(ftxui::Event::Character('x')));
        CHECK(state.active);
        CHECK_FALSE(apply.has_value());
    }
    SECTION("an inactive popover claims nothing") {
        state.active = false;
        CHECK_FALSE(send(ftxui::Event::Return));
        CHECK_FALSE(send(ftxui::Event::Escape));
    }
}

TEST_CASE("Empty quick-picks can still be dismissed with an outside press",
          "[tui][status_quick_pick]") {
    StatusQuickPickState state{.active = true};
    std::optional<std::string> apply;
    CHECK(tui::handle_status_quick_pick_event(state, ftxui::Event::Home, kPopover, {}, apply));
    CHECK(tui::handle_status_quick_pick_event(
        state, mouse_event(ftxui::Mouse::WheelUp, 20, 10), kPopover, {}, apply));
    CHECK(state.active);
    CHECK_FALSE(tui::handle_status_quick_pick_event(
        state, mouse_event(ftxui::Mouse::Left, 5, 30), kPopover, {}, apply));
    CHECK_FALSE(state.active);
    CHECK_FALSE(apply.has_value());
}

TEST_CASE("Quick-pick focus follows the choice across a catalog refresh",
          "[tui][status_quick_pick]") {
    auto state = model_state();
    const auto value = state.rows[1].value;
    std::swap(state.rows[1], state.rows[3]);
    state.focus(value);
    CHECK(state.selected == 3);
    state.focus("removed");
    CHECK(state.selected == 0);
    state.rows.front().disabled = true;
    state.focus();
    CHECK(state.selected == 1);
    state.focus(state.rows[2].value);
    CHECK(state.selected == 1);
}
