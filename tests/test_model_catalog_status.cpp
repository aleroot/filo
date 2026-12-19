/**
 * @file test_model_catalog_status.cpp
 * @brief Unit tests for the model picker's catalog freshness status.
 *
 * Verifies that:
 *  - summarize_model_catalogs aggregates per-source snapshots with the
 *    documented precedence (refreshing > failed > live > registry-only)
 *  - failure notes are shortened to one bounded line
 *  - render_provider_model_picker_panel draws the matching chip: spinner
 *    while updating, red cross on failure, amber warning, quiet live mark
 */

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "tui/ModelCatalogStatus.hpp"
#include "tui/PromptComponents.hpp"

#include <ftxui/screen/screen.hpp>

#include <algorithm>
#include <string>
#include <vector>

using namespace tui;
using core::llm::ModelCatalogDiscoveryState;
using core::llm::ProviderModelCatalogSnapshot;

namespace {

ProviderModelCatalogSnapshot snapshot(ModelCatalogDiscoveryState state,
                                      bool with_models = false,
                                      std::string error = {}) {
    ProviderModelCatalogSnapshot snap;
    snap.state = state;
    snap.refresh_in_progress = state == ModelCatalogDiscoveryState::Refreshing;
    snap.error = std::move(error);
    if (with_models) {
        snap.models.push_back({.canonical_id = "model-a"});
    }
    return snap;
}

std::string strip_ansi(std::string_view input) {
    std::string out;
    out.reserve(input.size());
    for (std::size_t i = 0; i < input.size();) {
        if (input[i] == '\x1b' && i + 1 < input.size() && input[i + 1] == '[') {
            i += 2;
            while (i < input.size()) {
                const char ch = input[i++];
                if (ch >= '@' && ch <= '~') {
                    break;
                }
            }
            continue;
        }
        out.push_back(input[i]);
        ++i;
    }
    return out;
}

std::string render_panel(const ModelCatalogStatus& status,
                         bool animate = false,
                         std::size_t tick = 0) {
    const std::vector<ModelPickerRow> rows = {
        {.id = "model-a", .selector = "model-a", .description = "Model A"},
    };
    auto panel = render_provider_model_picker_panel(
        "claude", rows, 0, {}, {}, status, animate, tick);
    auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(110),
                                        ftxui::Dimension::Fixed(16));
    ftxui::Render(screen, panel);
    return strip_ansi(screen.ToString());
}

} // namespace

TEST_CASE("summarize_model_catalogs — no sources says nothing",
          "[tui][model][catalog]") {
    const auto status = summarize_model_catalogs({});
    CHECK(status.empty());
    CHECK_FALSE(status.registry_only);
}

TEST_CASE("summarize_model_catalogs — sources that never fetch are registry-only",
          "[tui][model][catalog]") {
    const std::vector<ProviderModelCatalogSnapshot> snapshots = {
        snapshot(ModelCatalogDiscoveryState::NeverAttempted),
        snapshot(ModelCatalogDiscoveryState::PermanentSkip),
    };
    const auto status = summarize_model_catalogs(snapshots);
    CHECK(status.registry_only);
    CHECK_FALSE(status.live);
    CHECK_FALSE(status.failed);
    CHECK_FALSE(status.refreshing);
}

TEST_CASE("summarize_model_catalogs — a fetch in flight outranks a failure",
          "[tui][model][catalog]") {
    const std::vector<ProviderModelCatalogSnapshot> snapshots = {
        snapshot(ModelCatalogDiscoveryState::TransientFailure, false, "boom"),
        snapshot(ModelCatalogDiscoveryState::Refreshing),
    };
    const auto status = summarize_model_catalogs(snapshots);
    CHECK(status.refreshing);
    CHECK(status.failed);
    CHECK_FALSE(status.registry_only);
}

TEST_CASE("summarize_model_catalogs — failure keeps earlier models as stale",
          "[tui][model][catalog]") {
    const std::vector<ProviderModelCatalogSnapshot> with_models = {
        snapshot(ModelCatalogDiscoveryState::TransientFailure, true, "401 unauthorized"),
    };
    const auto stale = summarize_model_catalogs(with_models);
    CHECK(stale.failed);
    CHECK(stale.stale);
    CHECK(stale.note == "401 unauthorized");
    CHECK_FALSE(stale.live);

    const std::vector<ProviderModelCatalogSnapshot> without_models = {
        snapshot(ModelCatalogDiscoveryState::TransientFailure, false, "timeout"),
    };
    const auto fresh = summarize_model_catalogs(without_models);
    CHECK(fresh.failed);
    CHECK_FALSE(fresh.stale);
}

TEST_CASE("summarize_model_catalogs — success is live, mixed groups report both",
          "[tui][model][catalog]") {
    const std::vector<ProviderModelCatalogSnapshot> succeeded = {
        snapshot(ModelCatalogDiscoveryState::Succeeded, true),
    };
    const auto live = summarize_model_catalogs(succeeded);
    CHECK(live.live);
    CHECK_FALSE(live.failed);
    CHECK_FALSE(live.registry_only);

    const std::vector<ProviderModelCatalogSnapshot> mixed = {
        snapshot(ModelCatalogDiscoveryState::Succeeded, true),
        snapshot(ModelCatalogDiscoveryState::TransientFailure, false, "503 busy"),
    };
    const auto both = summarize_model_catalogs(mixed);
    CHECK(both.live);
    CHECK(both.failed);
    CHECK(both.note == "503 busy");
}

TEST_CASE("summarize_model_catalogs — a stale list refreshing stays live and refreshing",
          "[tui][model][catalog]") {
    auto snap = snapshot(ModelCatalogDiscoveryState::Succeeded, true);
    snap.refresh_in_progress = true;
    const std::vector<ProviderModelCatalogSnapshot> snapshots = {snap};
    const auto status = summarize_model_catalogs(snapshots);
    CHECK(status.refreshing);
    CHECK(status.live);
    CHECK_FALSE(status.failed);
}

TEST_CASE("summarize_model_catalogs — failure notes stay one short line",
          "[tui][model][catalog]") {
    const std::vector<ProviderModelCatalogSnapshot> multiline = {
        snapshot(ModelCatalogDiscoveryState::TransientFailure, false,
                 "  first line\nsecond line  "),
    };
    CHECK(summarize_model_catalogs(multiline).note == "first line");

    const std::string long_error(80, 'x');
    const std::vector<ProviderModelCatalogSnapshot> long_snapshots = {
        snapshot(ModelCatalogDiscoveryState::TransientFailure, false, long_error),
    };
    const auto note = summarize_model_catalogs(long_snapshots).note;
    CHECK(note.size() == 34); // 31 characters plus the 3-byte ellipsis
    CHECK_THAT(note, Catch::Matchers::EndsWith("…"));

    const std::vector<ProviderModelCatalogSnapshot> first_empty = {
        snapshot(ModelCatalogDiscoveryState::TransientFailure, false, ""),
        snapshot(ModelCatalogDiscoveryState::TransientFailure, false, "real error"),
    };
    CHECK(summarize_model_catalogs(first_empty).note == "real error");
}

TEST_CASE("summarize_model_catalogs — failure notes are safe to draw",
          "[tui][model][catalog]") {
    // Control bytes from a server error never reach the terminal.
    const std::vector<ProviderModelCatalogSnapshot> escapes = {
        snapshot(ModelCatalogDiscoveryState::TransientFailure, false,
                 "bad\x1b[31m red\x07"),
    };
    const auto cleaned = summarize_model_catalogs(escapes).note;
    CHECK(cleaned.find('\x1b') == std::string::npos);
    CHECK(cleaned.find('\x07') == std::string::npos);
    CHECK_THAT(cleaned, Catch::Matchers::ContainsSubstring("bad"));

    // The cut lands on a codepoint boundary: 20 two-byte characters truncate
    // to 15 whole ones plus the ellipsis, never half a character.
    std::string utf8_error;
    for (int i = 0; i < 20; ++i) utf8_error += "\u00e9";
    const std::vector<ProviderModelCatalogSnapshot> utf8 = {
        snapshot(ModelCatalogDiscoveryState::TransientFailure, false, utf8_error),
    };
    const auto utf8_note = summarize_model_catalogs(utf8).note;
    CHECK(utf8_note.size() == 33); // 15 x 2 bytes + 3-byte ellipsis
    CHECK_THAT(utf8_note, Catch::Matchers::EndsWith("\u00e9…"));
}

TEST_CASE("model picker — no status draws no chip", "[tui][model][catalog][picker]") {
    const auto output = render_panel({});
    CHECK_THAT(output, Catch::Matchers::ContainsSubstring("Select a model from Anthropic."));
    CHECK_THAT(output, !Catch::Matchers::ContainsSubstring("updating list"));
    CHECK_THAT(output, !Catch::Matchers::ContainsSubstring("live list"));
    CHECK_THAT(output, !Catch::Matchers::ContainsSubstring("built-in list"));
}

TEST_CASE("model picker — refreshing spins with the animation tick",
          "[tui][model][catalog][picker]") {
    ModelCatalogStatus status;
    status.refreshing = true;

    const auto frame_one = render_panel(status, true, 1);
    CHECK_THAT(frame_one, Catch::Matchers::ContainsSubstring("◔ updating list…"));
    // The chip shares the purpose line; it never adds a row of its own.
    const auto chip_pos = frame_one.find("updating list");
    const auto line_start = frame_one.rfind('\n', chip_pos) + 1;
    const auto line_end = frame_one.find('\n', chip_pos);
    const auto purpose_line = frame_one.substr(line_start, line_end - line_start);
    CHECK_THAT(purpose_line, Catch::Matchers::ContainsSubstring("Select a model from Anthropic."));
    const auto frame_two = render_panel(status, true, 2);
    CHECK_THAT(frame_two, Catch::Matchers::ContainsSubstring("◑ updating list…"));

    // Animation disabled: a static glyph, the same words.
    const auto static_output = render_panel(status, false, 1);
    CHECK_THAT(static_output, Catch::Matchers::ContainsSubstring("○ updating list…"));
}

TEST_CASE("model picker — failure draws the red cross and what is shown",
          "[tui][model][catalog][picker]") {
    ModelCatalogStatus stale;
    stale.failed = true;
    stale.stale = true;
    stale.note = "401 unauthorized";
    const auto stale_output = render_panel(stale);
    CHECK_THAT(stale_output,
               Catch::Matchers::ContainsSubstring("✗ 401 unauthorized · last known list"));

    ModelCatalogStatus bare;
    bare.failed = true;
    const auto bare_output = render_panel(bare);
    CHECK_THAT(bare_output,
               Catch::Matchers::ContainsSubstring("✗ list update failed · built-in list"));
}

TEST_CASE("model picker — warning, live and built-in marks",
          "[tui][model][catalog][picker]") {
    ModelCatalogStatus warning;
    warning.warning = true;
    warning.note = "endpoint listed no models";
    CHECK_THAT(render_panel(warning),
               Catch::Matchers::ContainsSubstring("⚠ endpoint listed no models"));

    ModelCatalogStatus live;
    live.live = true;
    CHECK_THAT(render_panel(live), Catch::Matchers::ContainsSubstring("✓ live list"));

    ModelCatalogStatus registry;
    registry.registry_only = true;
    CHECK_THAT(render_panel(registry), Catch::Matchers::ContainsSubstring("built-in list"));
}

TEST_CASE("model picker — the chip never grows the page on a narrow terminal",
          "[tui][model][catalog][picker]") {
    const std::vector<ModelPickerRow> rows = {
        {.id = "model-a", .selector = "model-a", .description = "Model A"},
    };
    ModelCatalogStatus failed;
    failed.failed = true;
    failed.stale = true;
    failed.note = "a very long server error message here";
    const std::string purpose =
        "Choose the model the advisor runs on for this conversation.";
    const auto render = [&](const ModelCatalogStatus& status) {
        auto panel = render_provider_model_picker_panel(
            "claude", rows, 0, {}, purpose, status);
        auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(60),
                                            ftxui::Dimension::Fixed(20));
        ftxui::Render(screen, panel);
        return strip_ansi(screen.ToString());
    };
    const auto row_line = [](const std::string& output) {
        const auto pos = output.find("[1] model-a");
        REQUIRE(pos != std::string::npos);
        return std::count(output.begin(), output.begin() + pos, '\n');
    };
    CHECK(row_line(render({})) == row_line(render(failed)));
}

