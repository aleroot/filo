#include <catch2/catch_test_macros.hpp>

#include "tui/MidTurnSubmit.hpp"

TEST_CASE("MidTurnSubmit parses setting tokens with steer default",
          "[tui][mid_turn_submit]") {
    using tui::MidTurnSubmitMode;

    CHECK(tui::parse_mid_turn_submit_mode("") == MidTurnSubmitMode::Steer);
    CHECK(tui::parse_mid_turn_submit_mode("steer") == MidTurnSubmitMode::Steer);
    CHECK(tui::parse_mid_turn_submit_mode("STEER") == MidTurnSubmitMode::Steer);
    CHECK(tui::parse_mid_turn_submit_mode("  queue  ") == MidTurnSubmitMode::Queue);
    CHECK(tui::parse_mid_turn_submit_mode("Queue") == MidTurnSubmitMode::Queue);
    CHECK(tui::parse_mid_turn_submit_mode("unknown") == MidTurnSubmitMode::Steer);

    CHECK(tui::mid_turn_submit_token(MidTurnSubmitMode::Steer) == "steer");
    CHECK(tui::mid_turn_submit_token(MidTurnSubmitMode::Queue) == "queue");
}

TEST_CASE("MidTurnSubmit resolves Enter and Option+Enter symmetrically",
          "[tui][mid_turn_submit]") {
    using tui::MidTurnSubmitMode;
    using tui::SubmitGesture;

    CHECK(tui::resolve_mid_turn_submit(MidTurnSubmitMode::Steer, SubmitGesture::Default)
          == MidTurnSubmitMode::Steer);
    CHECK(tui::resolve_mid_turn_submit(MidTurnSubmitMode::Steer, SubmitGesture::Alternate)
          == MidTurnSubmitMode::Queue);

    CHECK(tui::resolve_mid_turn_submit(MidTurnSubmitMode::Queue, SubmitGesture::Default)
          == MidTurnSubmitMode::Queue);
    CHECK(tui::resolve_mid_turn_submit(MidTurnSubmitMode::Queue, SubmitGesture::Alternate)
          == MidTurnSubmitMode::Steer);
}

TEST_CASE("MidTurnSubmit settings choices round-trip through parser and formatter",
          "[tui][mid_turn_submit]") {
    const auto options = tui::mid_turn_submit_options();
    REQUIRE(options.size() == 2);
    for (const auto& option : options) {
        CHECK_FALSE(option.label.empty());
        CHECK(tui::mid_turn_submit_token(tui::parse_mid_turn_submit_mode(option.token))
              == option.token);
    }
}
