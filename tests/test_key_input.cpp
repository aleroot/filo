#include <catch2/catch_test_macros.hpp>

#include "tui/KeyInput.hpp"

#include <ftxui/component/event.hpp>

TEST_CASE("KeyInput detects raw Ctrl byte events", "[tui][key_input]") {
    REQUIRE(tui::is_ctrl_x_event(ftxui::Event::Special({24}))); // Ctrl+X
    REQUIRE(tui::is_ctrl_d_event(ftxui::Event::Special({4})));  // Ctrl+D
    REQUIRE(tui::is_ctrl_c_event(ftxui::Event::Special({3})));  // Ctrl+C
    REQUIRE(tui::is_ctrl_l_event(ftxui::Event::Special({12}))); // Ctrl+L
    REQUIRE_FALSE(tui::is_ctrl_x_event(ftxui::Event::Character('x')));
}

TEST_CASE("KeyInput detects all supported Ctrl events", "[tui][key_input]") {
    // We'll use the raw byte representation for simplicity in this test.
    // 'a' is 1, 'b' is 2, ..., 'z' is 26.
    REQUIRE(tui::is_ctrl_o_event(ftxui::Event::Special({15})));
    REQUIRE(tui::is_ctrl_y_event(ftxui::Event::Special({25})));
    REQUIRE(tui::is_ctrl_f_event(ftxui::Event::Special({6})));
    REQUIRE(tui::is_ctrl_g_event(ftxui::Event::Special({7})));
    REQUIRE(tui::is_ctrl_v_event(ftxui::Event::Special({22})));
    REQUIRE(tui::is_ctrl_p_event(ftxui::Event::Special({16})));
    REQUIRE(tui::is_ctrl_r_event(ftxui::Event::Special({18})));
}

TEST_CASE("KeyInput keeps the prompt-editor and run-code bindings distinct",
          "[tui][key_input]") {
    // Ctrl+G opens the prompt editor (Claude Code parity), Ctrl+X is the
    // Gemini CLI-compatible alias, and Ctrl+R runs fenced code.
    const auto ctrl_r = ftxui::Event::Special({18});
    REQUIRE(tui::is_ctrl_r_event(ctrl_r));
    REQUIRE_FALSE(tui::is_ctrl_g_event(ctrl_r));
    REQUIRE_FALSE(tui::is_ctrl_x_event(ctrl_r));

    const auto ctrl_g = ftxui::Event::Special({7});
    REQUIRE_FALSE(tui::is_ctrl_r_event(ctrl_g));
    REQUIRE(tui::is_ctrl_r_event(ftxui::Event::Special("\x1B[114;5u")));
}

TEST_CASE("KeyInput detects kitty keyboard protocol events", "[tui][key_input]") {
    REQUIRE(tui::is_ctrl_letter_event(ftxui::Event::Special("\x1B[120;5u"), 'x'));
    REQUIRE(tui::is_ctrl_g_event(ftxui::Event::Special("\x1B[103;5u")));
    REQUIRE(tui::is_ctrl_letter_event(ftxui::Event::Special("\x1B[68;5u"), 'd'));
    REQUIRE(tui::is_ctrl_p_event(ftxui::Event::Special("\x1B[112;5u")));
    REQUIRE_FALSE(tui::is_ctrl_letter_event(ftxui::Event::Special("\x1B[120;1u"), 'x'));
}

TEST_CASE("KeyInput tells Ctrl+Shift+X from Ctrl+X where the terminal can",
          "[tui][key_input]") {
    // Kitty keyboard protocol: modifier 6 = Shift+Ctrl, 5 = Ctrl.
    REQUIRE(tui::is_ctrl_shift_x_event(ftxui::Event::Special("\x1B[120;6u")));
    REQUIRE_FALSE(tui::is_ctrl_x_event(ftxui::Event::Special("\x1B[120;6u")));
    REQUIRE(tui::is_ctrl_x_event(ftxui::Event::Special("\x1B[120;5u")));
    REQUIRE_FALSE(tui::is_ctrl_shift_x_event(ftxui::Event::Special("\x1B[120;5u")));
    // modifyOtherKeys reports the shifted letter.
    REQUIRE(tui::is_ctrl_shift_x_event(ftxui::Event::Special("\x1B[27;6;88~")));
    REQUIRE_FALSE(tui::is_ctrl_x_event(ftxui::Event::Special("\x1B[27;6;88~")));
    // Shift alone is not the binding.
    REQUIRE_FALSE(tui::is_ctrl_shift_x_event(ftxui::Event::Special("\x1B[120;2u")));
    // A legacy terminal sends one control byte for both: it can only be Ctrl+X.
    REQUIRE(tui::is_ctrl_x_event(ftxui::Event::Special({24})));
    REQUIRE_FALSE(tui::is_ctrl_shift_x_event(ftxui::Event::Special({24})));
    // Other Ctrl+Shift bindings keep matching their Ctrl binding.
    REQUIRE(tui::is_ctrl_t_event(ftxui::Event::Special("\x1B[116;6u")));
}

TEST_CASE("KeyInput detects modifyOtherKeys events", "[tui][key_input]") {
    REQUIRE(tui::is_ctrl_letter_event(ftxui::Event::Special("\x1B[27;5;121~"), 'y'));
    REQUIRE(tui::is_ctrl_y_event(ftxui::Event::Special("\x1B[27;5;121~")));
    REQUIRE_FALSE(tui::is_ctrl_y_event(ftxui::Event::Special("\x1B[27;3;121~")));
}

TEST_CASE("KeyInput detects Ctrl+T prompts-picker events", "[tui][key_input]") {
    REQUIRE(tui::is_ctrl_t_event(ftxui::Event::Special({20})));
    // Kitty keyboard protocol: codepoint 116 ('t'), modifier 5 (Ctrl).
    REQUIRE(tui::is_ctrl_t_event(ftxui::Event::Special("\x1B[116;5u")));
    // modifyOtherKeys: ESC[27;5;116~
    REQUIRE(tui::is_ctrl_t_event(ftxui::Event::Special("\x1B[27;5;116~")));

    REQUIRE_FALSE(tui::is_ctrl_t_event(ftxui::Event::Character('t')));
    REQUIRE_FALSE(tui::is_ctrl_t_event(ftxui::Event::Special({18})));  // Ctrl+R
    REQUIRE_FALSE(tui::is_ctrl_t_event(ftxui::Event::Special({16})));  // Ctrl+P
}

TEST_CASE("KeyInput detects thread-management shortcuts", "[tui][key_input][thread]") {
    // Ctrl+N (new thread) — raw byte 14, kitty, modifyOtherKeys.
    REQUIRE(tui::is_ctrl_n_event(ftxui::Event::Special({14})));
    REQUIRE(tui::is_ctrl_n_event(ftxui::Event::Special("\x1B[110;5u")));
    REQUIRE(tui::is_ctrl_n_event(ftxui::Event::Special("\x1B[27;5;110~")));
    REQUIRE_FALSE(tui::is_ctrl_n_event(ftxui::Event::Character('n')));

    // Ctrl+J (thread browser) must NOT match FTXUI Return (also raw byte 10).
    REQUIRE_FALSE(tui::is_ctrl_j_event(ftxui::Event::Return));
    REQUIRE_FALSE(tui::is_ctrl_j_event(ftxui::Event::Special({10})));
    REQUIRE(tui::is_ctrl_j_event(ftxui::Event::Special("\x1B[106;5u")));
    REQUIRE(tui::is_ctrl_j_event(ftxui::Event::Special("\x1B[27;5;106~")));
    REQUIRE_FALSE(tui::is_ctrl_j_event(ftxui::Event::Character('j')));

    // Ctrl+H is only distinguishable from Backspace with an enhanced protocol.
    REQUIRE_FALSE(tui::is_ctrl_h_event(ftxui::Event::Special({8})));
    REQUIRE(tui::is_ctrl_h_event(ftxui::Event::Special("\x1B[104;5u")));
    REQUIRE(tui::is_ctrl_h_event(ftxui::Event::Special("\x1B[27;5;104~")));
    REQUIRE_FALSE(tui::is_ctrl_h_event(ftxui::Event::Return));
}

TEST_CASE("KeyInput distinguishes Shift+Enter, Option+Enter, and Ctrl+Enter",
          "[tui][key_input]") {
    // Shift+Enter: modifyOtherKeys (modifier 2) and kitty protocol.
    REQUIRE(tui::is_shift_enter_event(ftxui::Event::Special("\x1B[27;2;13~")));
    REQUIRE(tui::is_shift_enter_event(ftxui::Event::Special("\x1B[13;2u")));
    REQUIRE(tui::is_shift_enter_event(ftxui::Event::Special("\x1B[13;2:1u")));
    REQUIRE_FALSE(tui::is_shift_enter_event(ftxui::Event::Special("\x1B[13;2:3u"))); // release
    REQUIRE_FALSE(tui::is_shift_enter_event(ftxui::Event::Special("\x1B[27;3;13~")));
    REQUIRE_FALSE(tui::is_shift_enter_event(ftxui::Event::Special("\x1B[27;5;13~")));
    REQUIRE_FALSE(tui::is_shift_enter_event(ftxui::Event::Return));

    // Option+Enter / Alt+Enter: Apple Terminal Option-as-Meta (ESC+CR),
    // ESC+LF, modifyOtherKeys (modifier 3), and kitty protocol.
    REQUIRE(tui::is_alt_enter_event(ftxui::Event::Special("\x1B\r")));
    REQUIRE(tui::is_alt_enter_event(ftxui::Event::Special("\x1B\n")));
    REQUIRE(tui::is_alt_enter_event(ftxui::Event::Special("\x1B[27;3;13~")));
    REQUIRE(tui::is_alt_enter_event(ftxui::Event::Special("\x1B[13;3u")));
    REQUIRE(tui::is_alt_enter_event(ftxui::Event::Special("\x1B[13;3:1u")));
    REQUIRE_FALSE(tui::is_alt_enter_event(ftxui::Event::Special("\x1B[13;3:3u"))); // release
    REQUIRE_FALSE(tui::is_alt_enter_event(ftxui::Event::Return));
    REQUIRE_FALSE(tui::is_alt_enter_event(ftxui::Event::Special("\x1B[27;2;13~")));
    REQUIRE_FALSE(tui::is_alt_enter_event(ftxui::Event::Special("\x1B[27;5;13~")));
    REQUIRE_FALSE(tui::is_alt_enter_event(ftxui::Event::Escape));

    // modifyOtherKeys CSI: ESC[27;5;13~  (modifier 5 = Ctrl, key 13 = Enter)
    // and kitty protocol ESC[13;5u.
    REQUIRE(tui::is_ctrl_enter_event(ftxui::Event::Special("\x1B[27;5;13~")));
    REQUIRE(tui::is_ctrl_enter_event(ftxui::Event::Special("\x1B[13;5u")));
    // Shift+Enter (modifier 2) must not match.
    REQUIRE_FALSE(tui::is_ctrl_enter_event(ftxui::Event::Special("\x1B[27;2;13~")));
    // Option+Enter (modifier 3 / ESC+CR) must not match.
    REQUIRE_FALSE(tui::is_ctrl_enter_event(ftxui::Event::Special("\x1B[27;3;13~")));
    REQUIRE_FALSE(tui::is_ctrl_enter_event(ftxui::Event::Special("\x1B\r")));
    // Plain Enter must not match.
    REQUIRE_FALSE(tui::is_ctrl_enter_event(ftxui::Event::Return));
    // Ctrl+Y (same modifier, different key) must not match.
    REQUIRE_FALSE(tui::is_ctrl_enter_event(ftxui::Event::Special("\x1B[27;5;121~")));
    // Garbage must not match.
    REQUIRE_FALSE(tui::is_ctrl_enter_event(ftxui::Event::Special("xyz")));
}

TEST_CASE("Thread shortcuts preserve editing keys and require explicit modifiers",
          "[tui][key_input][threads]") {
    using ftxui::Event;
    using Kind = tui::ThreadTabShortcut::Kind;
    const auto previous = tui::thread_tab_shortcut(Event::Special("\x1b[1;2D"));
    const auto next = tui::thread_tab_shortcut(Event::Special("\x1b[1;2C"));
    REQUIRE(previous);
    REQUIRE(next);
    CHECK(previous->kind == Kind::Previous);
    CHECK(next->kind == Kind::Next);

    for (int digit = 1; digit <= 9; ++digit) {
        const auto code = std::to_string('0' + digit);
        for (const auto& sequence : {"\x1b[" + code + ";5u", "\x1b[27;5;" + code + "~"}) {
            const auto shortcut = tui::thread_tab_shortcut(Event::Special(sequence));
            REQUIRE(shortcut);
            CHECK(shortcut->kind == Kind::Number);
            CHECK(shortcut->number == static_cast<std::size_t>(digit));
        }
    }

    for (const auto& key : {Event::ArrowLeft, Event::ArrowRight, Event::ArrowLeftCtrl,
                            Event::ArrowRightCtrl, Event::Escape, Event::Backspace,
                            Event::Character('1'), Event::Special("\x1b[48;5u"),
                            Event::Special("\x1b[49;6u"), Event::Special("\x1b[27;3;49~"),
                            Event::Special("\x1b[49;5:3u")}) {
        CHECK_FALSE(tui::thread_tab_shortcut(key));
    }
}
