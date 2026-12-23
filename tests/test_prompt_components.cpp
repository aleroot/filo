/**
 * @file test_prompt_components.cpp
 * @brief Unit tests for the picker panel rendering in tui/PromptComponents.
 *
 * Verifies that:
 *  - render_mention_prompt_panel and render_command_prompt_panel do not crash
 *    for any selected_index, including those beyond kPickerMaxDisplayRows
 *  - The panels render correctly with 0, 1, and many suggestions
 *  - search_mention_index respects kMaxAutocompleteSuggestions
 */

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "tui/PromptComponents.hpp"
#include "tui/Autocomplete.hpp"
#include "tui/Constants.hpp"
#include "tui/PickerState.hpp"
#include "tui/SessionPicker.hpp"
#include "tui/MemoryMenu.hpp"

#include <ftxui/screen/screen.hpp>

#include <filesystem>
#include <algorithm>
#include <stop_token>
#include <string>
#include <vector>

using namespace tui;

TEST_CASE("Memory menu exposes current settings and project actions", "[memory][tui]") {
    core::memory::MemoryState state;
    state.entries = {{.id = "m1", .content = "Use project tools.", .scope = "project"},
                     {.id = "m2", .content = "Archived note.", .archived = true}};
    const auto overview = build_memory_menu(MemoryMenuPage::Overview, state, {}, "/work/project");
    CHECK(overview.current == "/work/project · 1 memory");
    state.scope_usage = {{.scope = "project", .active_entries = 120, .limit = 120}};
    CHECK_THAT(build_memory_menu(MemoryMenuPage::Overview, state, {}, "/work/project").current,
               Catch::Matchers::ContainsSubstring("project 120/120 retaining"));
    CHECK(std::ranges::any_of(overview.options,
        [](const auto& row) { return row.value == "page:settings"; }));
    const auto settings = build_memory_menu(MemoryMenuPage::Settings, state, {}, "/work/project");
    CHECK(settings.options[1].value == "/memory auto off");
    CHECK(std::ranges::any_of(settings.options, [](const auto& row) {
        return row.value == "/memory insights on" && row.label == "Insights: Off";
    }));
    state.settings.auto_capture = false;
    CHECK(build_memory_menu(MemoryMenuPage::Settings, state, {}, "/work/project")
              .options[1].value == "/memory auto on");

    const auto entries = build_memory_menu(MemoryMenuPage::Entries, state, {}, "/work/project");
    CHECK(entries.options.front().value == "entry:m1");
    const auto detail = build_memory_menu(MemoryMenuPage::Entry, state, {}, "/work/project", "m1");
    CHECK(detail.help == "Use project tools.");
    CHECK(detail.options.front().value == "/memory forget m1");
    CHECK(std::ranges::none_of(entries.options,
        [](const auto& row) { return row.label.find("Archived note") != std::string::npos; }));
    const auto session = build_memory_menu(MemoryMenuPage::Session, state,
        {.use_memories = false, .generate_memories = true}, "/work/project");
    CHECK(session.options[0].value == "/memory pause");
    CHECK(session.options[1].value == "/memory thread use on");
    CHECK(session.options[2].value == "/memory thread generate off");
    const auto paused = build_memory_menu(MemoryMenuPage::Session, state,
        {.use_memories = false, .generate_memories = false, .curate_skills = false},
        "/work/project");
    CHECK(paused.options[0].value == "/memory resume");
    for (const auto& menu : {overview, settings, entries, session, detail}) {
        auto panel = render_option_selection_panel(menu.title, menu.options, 0, menu.current, "Enter to select");
        auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(100), ftxui::Dimension::Fit(panel));
        ftxui::Render(screen, panel);
        CHECK_THAT(screen.ToString(), Catch::Matchers::ContainsSubstring(menu.title));
    }
}

TEST_CASE("Memory menus keep the selected entry visible in long lists", "[memory][tui][picker]") {
    core::memory::MemoryState state;
    for (int i = 0; i < 80; ++i) {
        state.entries.push_back({.id = "m" + std::to_string(i), .content = "Fixture note " + std::to_string(i)});
    }
    const auto menu = build_memory_menu(MemoryMenuPage::Entries, state, {}, "/work/project");
    auto panel = render_option_selection_panel(menu.title, menu.options, 70, menu.current, "Enter to inspect");
    auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(100), ftxui::Dimension::Fixed(24));
    ftxui::Render(screen, panel);
    CHECK_THAT(screen.ToString(), Catch::Matchers::ContainsSubstring("Fixture note 70"));
    CHECK_THAT(screen.ToString(), Catch::Matchers::ContainsSubstring("more above"));
    CHECK_THAT(screen.ToString(), Catch::Matchers::ContainsSubstring("more below"));
}

// ============================================================================
// Helpers
// ============================================================================

static std::vector<MentionSuggestion> make_mention_suggestions(int count) {
    std::vector<MentionSuggestion> out;
    out.reserve(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) {
        out.push_back(MentionSuggestion{
            .display_path   = std::string("src/file_") + std::to_string(i) + ".cpp",
            .insertion_text = std::string("src/file_") + std::to_string(i) + ".cpp",
            .is_directory   = false,
        });
    }
    return out;
}

static std::vector<CommandSuggestion> make_command_suggestions(int count) {
    std::vector<CommandSuggestion> out;
    out.reserve(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) {
        out.push_back(CommandSuggestion{
            .display_name      = std::string("/cmd") + std::to_string(i),
            .insertion_text    = std::string("/cmd") + std::to_string(i),
            .description       = "A test command",
            .aliases_label     = {},
            .accepts_arguments = false,
        });
    }
    return out;
}

static std::string strip_ansi(std::string_view input) {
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

TEST_CASE("render_startup_banner_panel — stays readable with provider metadata",
          "[tui][banner]") {
    auto panel = render_startup_banner_panel(
        "local-qwen",
        "qwen2.5-coder-7b-instruct-q4_k_m",
        0,
        "AGENTS.md, FILO.md",
        "Set XAI_API_KEY to start chatting with Grok.\nGet a key at: console.x.ai\n",
        "12:34:56");
    auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(140),
                                        ftxui::Dimension::Fit(panel));
    ftxui::Render(screen, panel);

    const auto output = strip_ansi(screen.ToString());
    REQUIRE_THAT(output, !Catch::Matchers::ContainsSubstring("Filo AI Agent"));
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring("provider: local-qwen"));
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring("model: qwen2.5-coder-7b-instruct-q4_k_m"));
    REQUIRE_THAT(output, !Catch::Matchers::ContainsSubstring("MCP servers"));
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring("AGENTS.md, FILO.md"));
    // The live clock sits in the top-right corner of the banner.
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring("12:34:56"));
    REQUIRE_THAT(output, !Catch::Matchers::ContainsSubstring("context:"));
    REQUIRE_THAT(output, !Catch::Matchers::ContainsSubstring("sandbox:"));

    const auto clock_end = output.find("12:34:56") + std::string_view("12:34:56").size();
    const auto clock_line_end = output.find('\n', clock_end);
    const auto context_start = output.find("AGENTS.md, FILO.md");
    const auto context_line_end = output.find('\n', context_start);
    // The label ends with its popover chevron, right-aligned with the clock.
    const auto context_end = output.find("▾", context_start) + std::string_view("▾").size();
    REQUIRE(clock_line_end != std::string::npos);
    REQUIRE(context_line_end != std::string::npos);
    REQUIRE(clock_line_end - clock_end == context_line_end - context_end);
}

TEST_CASE("render_startup_banner_panel shows tabs only for multiple threads",
          "[tui][banner][threads]") {
    auto single = render_startup_banner_panel(
        "provider", "model", 0, {}, {}, "12:34:56",
        {{.label = "filo", .active = true}});
    auto single_screen = ftxui::Screen::Create(
        ftxui::Dimension::Fixed(100), ftxui::Dimension::Fit(single));
    ftxui::Render(single_screen, single);
    REQUIRE_THAT(strip_ansi(single_screen.ToString()),
                 !Catch::Matchers::ContainsSubstring(" filo "));

    std::vector<ftxui::Box> tab_hitboxes;
    auto multiple = render_startup_banner_panel(
        "provider", "model", 0, "AGENTS.md", {}, "12:34:56",
        {
            {.label = "filo", .active = true},
            {.label = "filo 2", .activity = TurnActivityState::Active},
        },
        &tab_hitboxes);
    auto multiple_screen = ftxui::Screen::Create(
        ftxui::Dimension::Fixed(100), ftxui::Dimension::Fit(multiple));
    ftxui::Render(multiple_screen, multiple);
    const auto output = strip_ansi(multiple_screen.ToString());
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring(" filo "));
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring("filo 2"));
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring("AGENTS.md"));

    const auto clock_position = output.find("12:34:56");
    const auto context_position = output.find("AGENTS.md");
    const auto provider_position = output.find("provider: provider");
    const auto tabs_position = output.find(" filo ");
    REQUIRE(clock_position != std::string::npos);
    REQUIRE(context_position != std::string::npos);
    REQUIRE(provider_position != std::string::npos);
    REQUIRE(tabs_position != std::string::npos);
    // Multi-thread mode gives the upper-right column to the clock and context
    // source on consecutive rows. Tabs continue to share the banner's bottom
    // row with provider/model metadata.
    CHECK(output.rfind('\n', clock_position)
          < output.rfind('\n', context_position));
    CHECK(output.rfind('\n', context_position)
          < output.rfind('\n', tabs_position));
    CHECK(output.rfind('\n', provider_position)
          == output.rfind('\n', tabs_position));
    CHECK(output.rfind('\n', context_position)
          != output.rfind('\n', provider_position));

    REQUIRE(tab_hitboxes.size() == 2);
    CHECK(tab_hitboxes[0].x_min <= tab_hitboxes[0].x_max);
    CHECK(tab_hitboxes[0].y_min <= tab_hitboxes[0].y_max);
    CHECK(tab_hitboxes[0].x_max < tab_hitboxes[1].x_min);
    CHECK(tab_hitboxes[0].y_min == tab_hitboxes[1].y_min);
}

TEST_CASE("thread and session browsers expose distinct actions",
          "[tui][session_picker][render]") {
    auto threads = render_session_picker_panel(
        {}, 0, SessionPickerResource::ActiveThreads);
    auto thread_screen = ftxui::Screen::Create(
        ftxui::Dimension::Fixed(120), ftxui::Dimension::Fit(threads));
    ftxui::Render(thread_screen, threads);
    const auto thread_output = strip_ansi(thread_screen.ToString());
    REQUIRE_THAT(thread_output, Catch::Matchers::ContainsSubstring("THREADS"));
    REQUIRE_THAT(thread_output, Catch::Matchers::ContainsSubstring("N (or Ctrl+N)"));

    auto sessions = render_session_picker_panel(
        {}, 0, SessionPickerResource::SavedSessions);
    auto session_screen = ftxui::Screen::Create(
        ftxui::Dimension::Fixed(120), ftxui::Dimension::Fit(sessions));
    ftxui::Render(session_screen, sessions);
    const auto session_output = strip_ansi(session_screen.ToString());
    REQUIRE_THAT(session_output, Catch::Matchers::ContainsSubstring("SESSIONS"));
    REQUIRE_THAT(session_output,
                 Catch::Matchers::ContainsSubstring("No saved sessions yet"));
    REQUIRE_THAT(session_output,
                 !Catch::Matchers::ContainsSubstring("N (or Ctrl+N)"));
}

TEST_CASE("runtime status summary has one compact canonical format",
          "[tui][banner]") {
    CHECK(format_runtime_status_summary("openai", "gpt-5", 2)
          == "provider: openai  —  model: gpt-5  —  MCP servers: 2");
    CHECK(format_runtime_status_summary("openai", "", 0)
          == "provider: openai  —  model: <provider default>");
}

TEST_CASE("model status badge includes effort only when non-default",
          "[tui][status-bar][effort]") {
    // Auto/default effort stays hidden so the footer remains `provider · model`.
    CHECK(format_model_status_badge("openai", "gpt-5")
          == " openai · gpt-5 ");
    CHECK(format_model_status_badge("openai", "gpt-5", "")
          == " openai · gpt-5 ");
    CHECK(format_model_status_badge("openai", "", "")
          == " openai · <provider default> ");

    // Explicit effort is appended after another middle-dot separator.
    CHECK(format_model_status_badge("openai", "gpt-5", "high")
          == " openai · gpt-5 · high ");
    CHECK(format_model_status_badge("grok", "grok-4-1-fast", "max")
          == " grok · grok-4-1-fast · max ");
    // Wire value `none` is displayed as the user-facing `/effort off` name.
    CHECK(format_model_status_badge("openai", "gpt-5", "none")
          == " openai · gpt-5 · off ");
}

TEST_CASE("model status badge shows the provider's display name in lowercase",
          "[tui][status-bar]") {
    CHECK(format_model_status_badge("Anthropic", "claude-opus-5")
          == " anthropic · claude-opus-5 ");
    CHECK(format_model_status_badge("xAI", "grok-4") == " xai · grok-4 ");
    CHECK(format_model_status_badge("Z.ai", "glm-5") == " z.ai · glm-5 ");
}

TEST_CASE("Grok setup hint treats OAuth as a usable credential",
          "[tui][authentication][grok]") {
    CHECK(format_provider_setup_hint("grok", "", "oauth_xai").empty());
    CHECK(format_provider_setup_hint("grok", "", "OAUTH_GROK").empty());
    CHECK(format_provider_setup_hint("grok", "xai-test-key", "api_key").empty());

    const auto missing = format_provider_setup_hint("grok", "", "");
    CHECK_THAT(missing, Catch::Matchers::ContainsSubstring("Set XAI_API_KEY"));
}

TEST_CASE("Qwen Subscription setup hint asks for the account, never an API key",
          "[tui][authentication][qwen][subscription]") {
    CHECK(format_provider_setup_hint("qwen-subscription", "", "oauth_qwen_subscription").empty());
    const auto missing = format_provider_setup_hint("qwen-subscription", "", "");
    CHECK_THAT(missing, Catch::Matchers::ContainsSubstring("filo --auth qwen-subscription"));
    CHECK_THAT(missing, !Catch::Matchers::ContainsSubstring("API key"));
}

TEST_CASE("Qwen setup hints distinguish Coding Plan, DashScope, and Token Plan",
          "[tui][authentication][qwen]") {
    const auto token_plan = format_provider_setup_hint("qwen-token-plan", "", "");
    CHECK_THAT(token_plan, Catch::Matchers::ContainsSubstring("filo --auth qwen"));
    CHECK_THAT(token_plan, Catch::Matchers::ContainsSubstring("QWEN_TOKEN_PLAN_API_KEY"));

    const auto coding = format_provider_setup_hint("qwen-coding", "", "");
    CHECK_THAT(coding, Catch::Matchers::ContainsSubstring("filo --auth qwen-coding"));
    CHECK_THAT(coding, Catch::Matchers::ContainsSubstring("QWEN_CODING_PLAN_API_KEY"));

    const auto dashscope = format_provider_setup_hint("qwen", "", "");
    CHECK_THAT(dashscope, Catch::Matchers::ContainsSubstring("filo --auth dashscope"));
    CHECK_THAT(dashscope, Catch::Matchers::ContainsSubstring("QWEN_API_KEY"));

    CHECK(format_provider_setup_hint("qwen-coding", "sk-present", "").empty());
}

TEST_CASE("subscription token badge hides details beside quota windows",
          "[tui][status-bar][usage-windows]") {
    const core::llm::TokenUsage usage{
        .prompt_tokens = 92'100,
        .completion_tokens = 1'800,
        .cached_prompt_tokens = 56'600,
        .reasoning_tokens = 1'700,
    };

    CHECK(format_subscription_token_usage(usage, false)
          == "↑92.1k ↓1.8k C:56.6k R:1.7k");
    CHECK(format_subscription_token_usage(usage, true)
          == "↑92.1k ↓1.8k");
    CHECK(format_subscription_token_usage({}, true).empty());
    CHECK(format_subscription_token_usage(usage, false, 28'140'250.0)
          == "↑92.1k ↓1.8k C:56.6k R:1.7k · 28.1M cr");
}

TEST_CASE("authentication recovery panel explains safe retry",
          "[tui][authentication]") {
    auto panel = render_authentication_recovery_panel(
        "Claude",
        "Your saved session expired.",
        true,
        0);
    auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(90),
                                        ftxui::Dimension::Fit(panel));
    ftxui::Render(screen, panel);

    const auto output = strip_ansi(screen.ToString());
    CHECK_THAT(output, Catch::Matchers::ContainsSubstring("RECONNECT Claude"));
    CHECK_THAT(output, Catch::Matchers::ContainsSubstring("saved session expired"));
    CHECK_THAT(output, Catch::Matchers::ContainsSubstring("Sign in and retry"));
    CHECK_THAT(output, Catch::Matchers::ContainsSubstring("Not now"));
}

TEST_CASE("authentication recovery panel does not promise an unsafe retry",
          "[tui][authentication]") {
    auto panel = render_authentication_recovery_panel(
        "Claude",
        "Sign-in is required.",
        false,
        0);
    auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(90),
                                        ftxui::Dimension::Fit(panel));
    ftxui::Render(screen, panel);

    const auto output = strip_ansi(screen.ToString());
    CHECK_THAT(output, Catch::Matchers::ContainsSubstring("Sign in again"));
    CHECK_THAT(output, !Catch::Matchers::ContainsSubstring("Sign in and retry"));
}

TEST_CASE("security status shows whether sandbox or network policy is active",
          "[tui][status-bar][sandbox]") {
    CHECK(format_workspace_status_label("~/project") == " ~/project ");
    CHECK(format_workspace_status_label("").empty());
    CHECK(format_security_status_label(false, false).empty());
    CHECK(format_security_status_label(true, false) == " 🔒");
    CHECK(format_security_status_label(false, true) == " 🔒");
    CHECK(format_security_status_label(true, true) == " 🔒");
    CHECK(format_security_status_label(false, false)
          + format_workspace_status_label("~/project") == " ~/project ");
    CHECK(format_security_status_label(true, false)
          + format_workspace_status_label("~/project") == " 🔒 ~/project ");
}

TEST_CASE("thread tabs spin while working and flag unseen finished work",
          "[tui][banner][threads][attention]") {
    const auto render_tabs = [](std::vector<ThreadTab> tabs,
                                bool animate,
                                std::size_t tick) {
        auto panel = render_startup_banner_panel(
            "provider", "model", 0, {}, {}, "12:34:56", tabs,
            nullptr, {}, animate, tick);
        auto screen = ftxui::Screen::Create(
            ftxui::Dimension::Fixed(140), ftxui::Dimension::Fit(panel));
        ftxui::Render(screen, panel);
        return strip_ansi(screen.ToString());
    };
    const std::vector<ThreadTab> tabs{
        {.label = "main", .active = true, .activity = TurnActivityState::Active},
        {.label = "busy", .activity = TurnActivityState::Active},
        {.label = "done", .activity = TurnActivityState::Completed},
        {.label = "broke", .activity = TurnActivityState::Failed},
        {.label = "quiet"},
        {.label = "asks", .activity = TurnActivityState::Active, .waiting = true},
        {.label = "forks", .activity = TurnActivityState::Delegated},
    };

    // Every running tab, the visible one included, spins the tool-row circle
    // in lockstep.
    const auto frame_1 = render_tabs(tabs, true, 1);
    CHECK_THAT(frame_1, Catch::Matchers::ContainsSubstring("◔ main"));
    CHECK_THAT(frame_1, Catch::Matchers::ContainsSubstring("◔ busy"));
    CHECK_THAT(render_tabs(tabs, true, 2),
               Catch::Matchers::ContainsSubstring("◑ busy"));
    CHECK_THAT(render_tabs(tabs, false, 2),
               Catch::Matchers::ContainsSubstring("◐ busy"));
    // Finished work nobody has looked at settles on a filled dot.
    CHECK_THAT(frame_1, Catch::Matchers::ContainsSubstring("● done"));
    CHECK_THAT(frame_1, Catch::Matchers::ContainsSubstring("● broke"));
    CHECK_THAT(frame_1, Catch::Matchers::ContainsSubstring(" quiet "));
    // A pending question outranks the running signal.
    CHECK_THAT(frame_1, Catch::Matchers::ContainsSubstring("? asks"));
    // A turn that only waits for its forks holds a still circle.
    CHECK_THAT(frame_1, Catch::Matchers::ContainsSubstring("◌ forks"));
    CHECK_THAT(render_tabs(tabs, true, 2),
               Catch::Matchers::ContainsSubstring("◌ forks"));

    // The visible tab never asks for attention: its outcome is on screen.
    const auto visible_done = render_tabs(
        {
            {.label = "main", .active = true, .activity = TurnActivityState::Completed},
            {.label = "other"},
        },
        true, 0);
    CHECK_THAT(visible_done, Catch::Matchers::ContainsSubstring(" main "));
    CHECK_THAT(visible_done, !Catch::Matchers::ContainsSubstring("●"));

    // A finished fork's tab on its way out shows its dot emptying instead of
    // the finished dot.
    const auto closing = render_tabs(
        {
            {.label = "main", .active = true},
            {.label = "fresh", .activity = TurnActivityState::Completed, .closing = 1.0},
            {.label = "half", .activity = TurnActivityState::Completed, .closing = 0.5},
            {.label = "last", .closing = 0.1},
        },
        true, 0);
    CHECK_THAT(closing, Catch::Matchers::ContainsSubstring("● fresh"));
    CHECK_THAT(closing, Catch::Matchers::ContainsSubstring("◑ half"));
    CHECK_THAT(closing, Catch::Matchers::ContainsSubstring("◔ last"));
}

TEST_CASE("turn activity indicator mirrors the tool rows and settles on an outcome glyph",
          "[tui][status-bar][activity]") {
    const auto render_indicator = [](TurnActivityState state,
                                     bool animate,
                                     std::size_t tick) {
        auto indicator = render_turn_activity_indicator(state, animate, tick);
        auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(2),
                                            ftxui::Dimension::Fixed(1));
        ftxui::Render(screen, indicator);
        return strip_ansi(screen.ToString());
    };

    const auto idle = render_indicator(TurnActivityState::Idle, true, 0);
    const auto active_frame_0 = render_indicator(TurnActivityState::Active, true, 0);
    const auto active_frame_1 = render_indicator(TurnActivityState::Active, true, 1);
    const auto active_frame_2 = render_indicator(TurnActivityState::Active, true, 2);
    const auto active_frame_3 = render_indicator(TurnActivityState::Active, true, 3);
    const auto static_active = render_indicator(TurnActivityState::Active, false, 0);
    const auto completed = render_indicator(TurnActivityState::Completed, true, 0);
    const auto completed_unanimated = render_indicator(TurnActivityState::Completed, false, 0);
    const auto failed = render_indicator(TurnActivityState::Failed, true, 0);
    const auto failed_unanimated = render_indicator(TurnActivityState::Failed, false, 0);

    CHECK(idle.find_first_not_of(" \n") == std::string::npos);
    // While active it runs the same quadrant-filling circle as the tool rows.
    CHECK(active_frame_0.find("○") != std::string::npos);
    CHECK(active_frame_1.find("◔") != std::string::npos);
    CHECK(active_frame_2.find("◑") != std::string::npos);
    CHECK(active_frame_3.find("◕") != std::string::npos);
    CHECK(static_active.find("◐") != std::string::npos);
    // Successfully finished work settles on the same tick glyph as a
    // completed subagent.
    CHECK(completed.find("✓") != std::string::npos);
    CHECK(completed_unanimated.find("✓") != std::string::npos);
    // Cancelled or errored work settles on the same cross glyph as a failed
    // tool call.
    CHECK(failed.find("✗") != std::string::npos);
    CHECK(failed_unanimated.find("✗") != std::string::npos);
    // A turn waiting on delegated work holds still on every frame.
    for (const std::size_t tick : {0u, 1u, 2u, 3u}) {
        CHECK(render_indicator(TurnActivityState::Delegated, true, tick).find("◌")
              != std::string::npos);
    }
    CHECK(render_indicator(TurnActivityState::Delegated, false, 0).find("◌")
          != std::string::npos);
}

// ============================================================================
// render_mention_prompt_panel — smoke tests
// ============================================================================

TEST_CASE("render_mention_prompt_panel — empty suggestions list",
          "[tui][picker][mention]") {
    ftxui::Element input = ftxui::text("@foo");
    REQUIRE_NOTHROW(render_mention_prompt_panel({}, 0, std::move(input), "@foo"));
}

TEST_CASE("render_mention_prompt_panel — single suggestion, selected=0",
          "[tui][picker][mention]") {
    auto suggestions = make_mention_suggestions(1);
    ftxui::Element input = ftxui::text("@fi");
    REQUIRE_NOTHROW(render_mention_prompt_panel(suggestions, 0, std::move(input), "@fi"));
}

TEST_CASE("render_mention_prompt_panel — fewer than display rows",
          "[tui][picker][mention]") {
    auto suggestions = make_mention_suggestions(kPickerMaxDisplayRows / 2);
    for (int sel = 0; sel < static_cast<int>(suggestions.size()); ++sel) {
        ftxui::Element input = ftxui::text("@f");
        REQUIRE_NOTHROW(
            render_mention_prompt_panel(suggestions, sel, std::move(input), "@f"));
    }
}

TEST_CASE("render_mention_prompt_panel — exactly kPickerMaxDisplayRows suggestions",
          "[tui][picker][mention]") {
    auto suggestions = make_mention_suggestions(kPickerMaxDisplayRows);
    for (int sel = 0; sel < kPickerMaxDisplayRows; ++sel) {
        ftxui::Element input = ftxui::text("@src");
        REQUIRE_NOTHROW(
            render_mention_prompt_panel(suggestions, sel, std::move(input), "@src"));
    }
}

TEST_CASE("render_mention_prompt_panel — more than kPickerMaxDisplayRows (scroll region)",
          "[tui][picker][mention]") {
    // This is the key scenario: many results, selection at different scroll positions.
    const int count = kPickerMaxDisplayRows * 3;
    auto suggestions = make_mention_suggestions(count);

    // First visible window.
    for (int sel = 0; sel < kPickerMaxDisplayRows; ++sel) {
        ftxui::Element input = ftxui::text("@src");
        REQUIRE_NOTHROW(
            render_mention_prompt_panel(suggestions, sel, std::move(input), "@src"));
    }

    // Middle of the list (requires scrolling).
    for (int sel = count / 4; sel < count * 3 / 4; sel += count / 8) {
        ftxui::Element input = ftxui::text("@src");
        REQUIRE_NOTHROW(
            render_mention_prompt_panel(suggestions, sel, std::move(input), "@src"));
    }

    // Last item.
    {
        ftxui::Element input = ftxui::text("@src");
        REQUIRE_NOTHROW(
            render_mention_prompt_panel(suggestions, count - 1, std::move(input), "@src"));
    }
}

TEST_CASE("render_mention_prompt_panel — kMaxAutocompleteSuggestions items",
          "[tui][picker][mention]") {
    auto suggestions = make_mention_suggestions(static_cast<int>(kMaxAutocompleteSuggestions));
    // Selection at the bottom of the list should still render without crash.
    const int last = static_cast<int>(kMaxAutocompleteSuggestions) - 1;
    ftxui::Element input = ftxui::text("@");
    REQUIRE_NOTHROW(
        render_mention_prompt_panel(suggestions, last, std::move(input), "@"));
}

TEST_CASE("render_mention_prompt_panel — directory entry",
          "[tui][picker][mention]") {
    std::vector<MentionSuggestion> suggestions = {
        {.display_path = "src/", .insertion_text = "src/", .is_directory = true},
        {.display_path = "src/main.cpp", .insertion_text = "src/main.cpp", .is_directory = false},
    };
    ftxui::Element input = ftxui::text("@src");
    REQUIRE_NOTHROW(render_mention_prompt_panel(suggestions, 0, std::move(input), "@src"));
    ftxui::Element input2 = ftxui::text("@src");
    REQUIRE_NOTHROW(render_mention_prompt_panel(suggestions, 1, std::move(input2), "@src"));
}

// ============================================================================
// render_command_prompt_panel — smoke tests
// ============================================================================

TEST_CASE("render_command_prompt_panel — empty suggestions list",
          "[tui][picker][command]") {
    ftxui::Element input = ftxui::text("/");
    REQUIRE_NOTHROW(render_command_prompt_panel({}, 0, std::move(input), "/"));
}

TEST_CASE("render_command_prompt_panel — single suggestion",
          "[tui][picker][command]") {
    auto suggestions = make_command_suggestions(1);
    ftxui::Element input = ftxui::text("/c");
    REQUIRE_NOTHROW(render_command_prompt_panel(suggestions, 0, std::move(input), "/c"));
}

TEST_CASE("render_command_prompt_panel — many suggestions scroll coverage",
          "[tui][picker][command]") {
    const int count = kPickerMaxDisplayRows + 4;
    auto suggestions = make_command_suggestions(count);

    for (int sel = 0; sel < count; ++sel) {
        ftxui::Element input = ftxui::text("/cmd");
        REQUIRE_NOTHROW(
            render_command_prompt_panel(suggestions, sel, std::move(input), "/cmd"));
    }
}

TEST_CASE("render_command_prompt_panel — command with aliases label",
          "[tui][picker][command]") {
    std::vector<CommandSuggestion> suggestions = {{
        .display_name      = "/help",
        .insertion_text    = "/help",
        .description       = "Show help",
        .aliases_label     = "?, h",
        .accepts_arguments = false,
    }};
    ftxui::Element input = ftxui::text("/h");
    REQUIRE_NOTHROW(render_command_prompt_panel(suggestions, 0, std::move(input), "/h"));
}

TEST_CASE("render_command_prompt_panel — command that accepts arguments",
          "[tui][picker][command]") {
    std::vector<CommandSuggestion> suggestions = {{
        .display_name      = "/model",
        .insertion_text    = "/model",
        .description       = "Set the active model",
        .aliases_label     = {},
        .accepts_arguments = true,
    }};
    ftxui::Element input = ftxui::text("/model");
    REQUIRE_NOTHROW(render_command_prompt_panel(suggestions, 0, std::move(input), "/model"));
}

TEST_CASE("render_permission_prompt_panel — keeps file header visible with long diff",
          "[tui][picker][permission]") {
    ToolDiffPreview preview;
    preview.title = "src/tui/very/long/path/to/a_file_with_a_banner_that_should_stay_visible.cpp";
    std::vector<DiffLinePreview> lines;
    lines.push_back({.kind = DiffLineKind::Header, .content = "--- a/src/tui/file.cpp"});
    lines.push_back({.kind = DiffLineKind::Header, .content = "+++ b/src/tui/file.cpp"});
    lines.push_back({.kind = DiffLineKind::Hunk, .content = "@@ -1,3 +1,40 @@"});
    for (int i = 0; i < 40; ++i) {
        lines.push_back({
            .kind = DiffLineKind::Context,
            .old_line = i + 1,
            .new_line = i + 1,
            .content = "context line " + std::to_string(i),
        });
    }
    preview.total_line_count = lines.size();
    preview.set_lines(std::move(lines));

    auto panel = render_permission_prompt_panel(
        "apply_patch",
        R"({"patch":"*** Update File: src/tui/file.cpp"})",
        preview,
        "file modifications",
        0);
    auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(140),
                                        ftxui::Dimension::Fixed(20));
    ftxui::Render(screen, panel);

    const auto output = strip_ansi(screen.ToString());
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring("Diff Preview"));
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring(
        "File: src/tui/very/long/path/to/a_file_with_a_banner_that_should_stay_visible.cpp"));
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring("@@ -1,3 +1,40 @@"));
}

TEST_CASE("render_review_picker_panel — target menu includes staged changes",
          "[tui][picker][review]") {
    auto panel = render_review_picker_panel(
        ReviewPickerMode::SelectTarget, 1, "");
    auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(100),
                                        ftxui::Dimension::Fixed(18));
    ftxui::Render(screen, panel);

    const auto output = strip_ansi(screen.ToString());
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring("Uncommitted changes"));
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring("Staged changes"));
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring("Base branch"));
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring("Customised"));
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring("1-4: quick choose"));
}

TEST_CASE("render_review_picker_panel — base branch mode renders selectable refs",
          "[tui][picker][review]") {
    std::vector<ReviewBaseRef> refs = {
        {.name = "main", .description = "tracks origin/main"},
        {.name = "release", .description = ""},
    };

    auto panel = render_review_picker_panel(
        ReviewPickerMode::EnterBaseBranch,
        1,
        "",
        refs,
        0);
    auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(100),
                                        ftxui::Dimension::Fixed(24));
    ftxui::Render(screen, panel);

    const auto output = strip_ansi(screen.ToString());
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring("Base branch"));
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring("main"));
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring("tracks origin/main"));
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring("release"));
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring("Enter selects the highlighted ref"));
}

TEST_CASE("render_settings_panel — inherited and scoped rows render without crashing",
          "[tui][picker][settings]") {
    std::vector<SettingsPanelRow> rows = {
        {
            .label = "Start Mode",
            .value = "DEBUG",
            .description = "The agent mode Filo should start in.",
            .inherited = false,
        },
        {
            .label = "Manual Provider",
            .value = "grok (grok-code-fast-1)",
            .description = "Used when Model Selection is Manual.",
            .inherited = true,
        },
    };

    auto panel = render_settings_panel(
        "Workspace",
        "/tmp/project/.filo/settings.json",
        "General",
        rows,
        1,
        "Workspace setting saved.");
    auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(100),
                                        ftxui::Dimension::Fixed(16));
    ftxui::Render(screen, panel);

    const auto output = strip_ansi(screen.ToString());
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring("SETTINGS"));
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring("Workspace · General"));
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring("Start Mode: DEBUG"));
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring("Current scope inherits this value."));
}

TEST_CASE("render_settings_panel — a note renders above the settings",
          "[tui][picker][settings]") {
    std::vector<SettingsPanelRow> rows = {
        {.label = "Revert History", .value = "7 days (Default)", .description = "Checkpoints."},
    };
    auto panel = render_settings_panel(
        "User", "/tmp/settings.json", "Storage", rows, 0, "",
        "On disk: 3.0 GB — revert history 2.4 GB · journals 320 MB");
    auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(100),
                                        ftxui::Dimension::Fixed(16));
    ftxui::Render(screen, panel);

    const auto output = strip_ansi(screen.ToString());
    const auto note = output.find("On disk: 3.0 GB");
    REQUIRE(note != std::string::npos);
    REQUIRE(note < output.find("Revert History: 7 days"));
}

TEST_CASE("render_settings_panel — a typable setting offers E and shows the text being typed",
          "[tui][picker][settings]") {
    const auto render = [](const std::vector<SettingsPanelRow>& rows) {
        auto panel = render_settings_panel("User", "/tmp/settings.json", "Session", rows, 0, "");
        auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(140),
                                            ftxui::Dimension::Fixed(16));
        ftxui::Render(screen, panel);
        return strip_ansi(screen.ToString());
    };

    const auto picking = render({{.label = "Auto-Compaction",
                                  .value = "40% of window",
                                  .description = "Share of the window.",
                                  .custom_hint = "35%"}});
    REQUIRE_THAT(picking, Catch::Matchers::ContainsSubstring("E: custom"));
    REQUIRE_THAT(picking, Catch::Matchers::ContainsSubstring("Auto-Compaction: 40% of window"));

    const auto typing = render({{.label = "Auto-Compaction",
                                 .value = "40% of window",
                                 .description = "Share of the window.",
                                 .custom_hint = "35%",
                                 .typed = "400k"}});
    REQUIRE_THAT(typing, Catch::Matchers::ContainsSubstring("Enter: save"));
    REQUIRE_THAT(typing, Catch::Matchers::ContainsSubstring("Auto-Compaction: 400k"));
    REQUIRE_THAT(typing, Catch::Matchers::ContainsSubstring("Custom value, e.g. 35%."));

    const auto fixed = render({{.label = "Theme", .value = "Dark", .description = "Colours."}});
    REQUIRE_THAT(fixed, !Catch::Matchers::ContainsSubstring("E: custom"));
}

TEST_CASE("render_settings_categories_panel — overview lists categories with counts",
          "[tui][picker][settings]") {
    std::vector<SettingsCategoryRow> categories = {
        {
            .name = "General",
            .summary = "4 settings · 1 set in this scope",
            .description = "Startup behaviour, approvals and the external tools Filo opens.",
        },
        {
            .name = "UI",
            .summary = "7 settings",
            .description = "What the interface shows: banner, footer, badges and disclosures.",
        },
    };

    auto panel = render_settings_categories_panel(
        "User",
        "/Users/alessio/.config/filo/settings.json",
        categories,
        0,
        {});
    auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(110),
                                        ftxui::Dimension::Fixed(16));
    ftxui::Render(screen, panel);

    const auto output = strip_ansi(screen.ToString());
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring("SETTINGS"));
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring("[1] General"));
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring("4 settings · 1 set in this scope"));
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring("[2] UI"));
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring("Enter opens a category"));
}

TEST_CASE("Settings keeps Memory visible on a short terminal", "[tui][picker][settings][insights]") {
    std::vector<SettingsCategoryRow> categories(10, {.name = "Earlier category"});
    categories.push_back({.name = "Memory", .summary = "Shared across projects",
                          .description = "Insights and maintenance"});
    auto panel = render_settings_categories_panel("User", "/settings.json", categories, 10, {}, 3);
    auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(80), ftxui::Dimension::Fixed(15));
    ftxui::Render(screen, panel);
    const auto output = strip_ansi(screen.ToString());
    CHECK(output.contains("[11] Memory"));
    CHECK(output.contains("Insights and maintenance"));
    CHECK(output.contains("8 more above"));
}

TEST_CASE("render_model_provider_picker_panel — renders providers and active marker",
          "[tui][picker][model]") {
    std::vector<ModelProviderPickerRow> rows = {
        {.name = "claude", .description = "Default: claude-opus-4-8", .active = true},
        {.name = "gemini", .description = "Default: gemini-3-pro-preview", .active = false},
        {.name = "kimi", .description = "Default: kimi-k2.7-code", .active = false},
    };

    auto panel = render_model_provider_picker_panel(rows, 0, false);
    auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(100),
                                        ftxui::Dimension::Fixed(16));
    ftxui::Render(screen, panel);

    const auto output = strip_ansi(screen.ToString());
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring("MODEL PROVIDER"));
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring("Anthropic (active)"));
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring("Default: claude-opus-4-8"));
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring("Google"));
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring("kimi"));
}

TEST_CASE("render_provider_model_picker_panel — renders model choices",
          "[tui][picker][model]") {
    std::vector<ModelPickerRow> rows = {
        {
            .id = "claude-opus-4-8",
            .selector = "claude-opus-4-8",
            .description = "Claude Opus 4.8 · aliases: opus",
            .active = true,
            .provider_default = true,
        },
        {
            .id = "claude-sonnet-5",
            .selector = "claude-sonnet-5",
            .description = "Claude Sonnet 5",
        },
    };

    auto panel = render_provider_model_picker_panel("claude", rows, 0);
    auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(110),
                                        ftxui::Dimension::Fixed(16));
    ftxui::Render(screen, panel);

    const auto output = strip_ansi(screen.ToString());
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring("MODEL"));
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring("Anthropic"));
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring("Select a model from Anthropic."));
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring("claude-opus-4-8 (active)"));
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring("Claude Opus 4.8"));
}

TEST_CASE("Authentication providers show vendor names without hiding endpoint IDs",
          "[tui][picker][provider]") {
    const std::vector<std::string> providers{
        "gemini",
        "qwen-subscription",
        "custom-provider",
    };
    auto panel = render_provider_selection_panel(providers, 0);
    auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(100),
                                        ftxui::Dimension::Fixed(16));
    ftxui::Render(screen, panel);

    const auto output = strip_ansi(screen.ToString());
    CHECK_THAT(output, Catch::Matchers::ContainsSubstring("Google (gemini)"));
    CHECK_THAT(output, Catch::Matchers::ContainsSubstring(
                           "Alibaba Cloud (qwen-subscription)"));
    CHECK_THAT(output, Catch::Matchers::ContainsSubstring("custom-provider"));
}

TEST_CASE("Model pickers keep descriptions and the selected row visible in long catalogs",
          "[tui][picker][model][regression]") {
    std::vector<ModelPickerRow> models;
    std::vector<ModelProviderPickerRow> providers;
    for (int i = 0; i < 40; ++i) {
        const auto id = "catalog-model-" + std::to_string(i);
        const auto description = "Model details " + std::to_string(i) + " Token Plan endpoint.";
        models.push_back({.id = id, .description = description});
        providers.push_back({.name = id, .description = description});
    }

    for (const int selected : {0, 20, 39}) {
        CAPTURE(selected);
        for (const bool provider_picker : {false, true}) {
            CAPTURE(provider_picker);
            auto panel = provider_picker
                ? render_model_provider_picker_panel(providers, selected, false)
                : render_provider_model_picker_panel("qwen", models, selected);
            auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(180),
                                                ftxui::Dimension::Fixed(24));
            ftxui::Render(screen, panel);
            const auto output = strip_ansi(screen.ToString());
            CHECK_THAT(output, Catch::Matchers::ContainsSubstring(
                "[" + std::to_string(selected + 1) + "] catalog-model-" + std::to_string(selected)));
            CHECK_THAT(output, Catch::Matchers::ContainsSubstring(models[selected].description));
            CHECK_THAT(output, Catch::Matchers::ContainsSubstring("Esc"));
            if (selected > 0) {
                CHECK_THAT(output, Catch::Matchers::ContainsSubstring("more above"));
            }
            if (selected < 39) {
                CHECK_THAT(output, Catch::Matchers::ContainsSubstring("more below"));
            }
        }
    }
}

TEST_CASE("render_option_selection_panel — renders generic command choices",
          "[tui][picker][option]") {
    std::vector<OptionPickerRow> rows = {
        {
            .value = "auto",
            .label = "Auto",
            .description = "Use provider default.",
            .active = false,
        },
        {
            .value = "medium",
            .label = "Medium",
            .description = "Balanced effort.",
            .active = true,
        },
    };

    auto panel = render_option_selection_panel(
        "EFFORT",
        rows,
        1,
        "medium",
        "Esc closes this panel.");
    auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(90),
                                        ftxui::Dimension::Fixed(14));
    ftxui::Render(screen, panel);

    const auto output = strip_ansi(screen.ToString());
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring("EFFORT"));
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring("Current: medium"));
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring("Medium (active)"));
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring("Balanced effort."));
}

TEST_CASE("render_command_prompt_panel — preserves command metadata in tall rows",
          "[tui][picker][command]") {
    std::vector<CommandSuggestion> suggestions = {{
        .display_name      = "/help",
        .insertion_text    = "/help",
        .description       = "Show help",
        .aliases_label     = "?, h",
        .accepts_arguments = true,
    }};

    auto panel = render_command_prompt_panel(suggestions, 0, ftxui::text("/h"), "/h");
    auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(80),
                                        ftxui::Dimension::Fit(panel));
    ftxui::Render(screen, panel);

    const auto output = screen.ToString();
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring("/help"));
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring("aliases: ?, h"));
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring("Show help"));
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring("[args]"));
}

TEST_CASE("render_conversation_search_panel — renders query and matches",
          "[tui][picker][search]") {
    std::vector<ConversationSearchHit> hits = {
        {.message_index = 3, .role = "User", .snippet = "Refactor the auth middleware to avoid regressions."},
        {.message_index = 8, .role = "Assistant", .snippet = "I found a regression in token refresh handling."},
    };

    auto panel = render_conversation_search_panel("regression", hits, 1);
    auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(100),
                                        ftxui::Dimension::Fit(panel));
    ftxui::Render(screen, panel);

    const auto output = strip_ansi(screen.ToString());
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring("SEARCH"));
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring("Query: regression"));
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring("Assistant"));
}

TEST_CASE("render_conversation_search_panel — handles empty query and no matches",
          "[tui][picker][search]") {
    REQUIRE_NOTHROW(render_conversation_search_panel("", {}, 0));
}

TEST_CASE("render_stderr_panel — renders dismissible error lines",
          "[tui][picker][stderr]") {
    auto panel = render_stderr_panel({
        "[2026-06-25 10:00:00] [ERROR] provider failed",
        "[2026-06-25 10:00:01] [ERROR] retry failed",
    });
    auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(100),
                                        ftxui::Dimension::Fit(panel));
    ftxui::Render(screen, panel);

    const auto output = strip_ansi(screen.ToString());
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring("STDERR"));
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring("Esc/c/x close"));
    REQUIRE_THAT(output, Catch::Matchers::ContainsSubstring("provider failed"));
}

// ============================================================================
// Viewport scrolling — render_mention_prompt_panel with many items
// ============================================================================

TEST_CASE("render_mention_prompt_panel — viewport slides to last item without crash",
          "[tui][picker][viewport]") {
    // Regression: with yframe+size(LESS_THAN) the panel only showed ~3 items
    // and never scrolled. The manual viewport fix slices rows so selected_index
    // is always in view.
    const int count = kPickerMaxDisplayRows * 4;  // well beyond one window
    auto suggestions = make_mention_suggestions(count);

    // Navigating from 0 to count-1 should never crash.
    for (int sel = 0; sel < count; ++sel) {
        ftxui::Element input = ftxui::text("@src");
        REQUIRE_NOTHROW(
            render_mention_prompt_panel(suggestions, sel, std::move(input), "@src"));
    }
}

TEST_CASE("render_command_prompt_panel — viewport slides to last item without crash",
          "[tui][picker][viewport]") {
    const int count = kPickerMaxDisplayRows * 4;
    auto suggestions = make_command_suggestions(count);

    for (int sel = 0; sel < count; ++sel) {
        ftxui::Element input = ftxui::text("/cmd");
        REQUIRE_NOTHROW(
            render_command_prompt_panel(suggestions, sel, std::move(input), "/cmd"));
    }
}

// ============================================================================
// search_mention_index — respects kMaxAutocompleteSuggestions cap
// ============================================================================

TEST_CASE("search_mention_index — returns at most kMaxAutocompleteSuggestions",
          "[tui][picker][autocomplete]") {
    // Build a synthetic index larger than the cap.
    std::vector<MentionSuggestion> large_index;
    const std::size_t N = kMaxAutocompleteSuggestions * 2;
    for (std::size_t i = 0; i < N; ++i) {
        large_index.push_back(MentionSuggestion{
            .display_path   = "src/file_" + std::to_string(i) + ".cpp",
            .insertion_text = "src/file_" + std::to_string(i) + ".cpp",
            .is_directory   = false,
        });
    }

    const auto results = search_mention_index(large_index, "src", kMaxAutocompleteSuggestions);
    REQUIRE(results.size() <= kMaxAutocompleteSuggestions);
}

TEST_CASE("search_mention_index — empty query returns up to max",
          "[tui][picker][autocomplete]") {
    std::vector<MentionSuggestion> index;
    for (std::size_t i = 0; i < 10; ++i) {
        index.push_back(MentionSuggestion{
            .display_path   = "file_" + std::to_string(i) + ".txt",
            .insertion_text = "file_" + std::to_string(i) + ".txt",
        });
    }
    const auto results = search_mention_index(index, "", 5);
    REQUIRE(results.size() == 5);
}

TEST_CASE("search_mention_index — query filters by basename",
          "[tui][picker][autocomplete]") {
    std::vector<MentionSuggestion> index = {
        {.display_path = "src/main.cpp",    .insertion_text = "src/main.cpp"},
        {.display_path = "src/helper.cpp",  .insertion_text = "src/helper.cpp"},
        {.display_path = "tests/main.cpp",  .insertion_text = "tests/main.cpp"},
    };
    const auto results = search_mention_index(index, "main", 10);
    REQUIRE(results.size() == 2);
}

TEST_CASE("search_mention_index — case-insensitive matching",
          "[tui][picker][autocomplete]") {
    std::vector<MentionSuggestion> index = {
        {.display_path = "src/MainApp.cpp", .insertion_text = "src/MainApp.cpp"},
        {.display_path = "src/helper.cpp",  .insertion_text = "src/helper.cpp"},
    };
    const auto upper = search_mention_index(index, "MAIN", 10);
    const auto lower = search_mention_index(index, "main", 10);
    REQUIRE(upper.size() == lower.size());
    REQUIRE(upper.size() == 1);
}

TEST_CASE("search_mention_index — closest basename beats a shallower longer one",
          "[tui][picker][autocomplete]") {
    std::vector<MentionSuggestion> index = {
        {.display_path = "AppTests/AssistantLightTests.swift", .insertion_text = "AppTests/AssistantLightTests.swift"},
        {.display_path = "AppTests/AssistantSessionTests.swift", .insertion_text = "AppTests/AssistantSessionTests.swift"},
        {.display_path = "App/Assistant/AssistantSession.swift", .insertion_text = "App/Assistant/AssistantSession.swift"},
        {.display_path = "App/Assistant/Assistant.swift", .insertion_text = "App/Assistant/Assistant.swift"},
        {.display_path = "App/Comparer/DiffAssistant.swift", .insertion_text = "App/Comparer/DiffAssistant.swift"},
    };

    const auto by_name = search_mention_index(index, "Assistant", 10);
    REQUIRE(by_name.size() == 5);
    CHECK(by_name[0].display_path == "App/Assistant/Assistant.swift");
    CHECK(by_name[1].display_path == "App/Assistant/AssistantSession.swift");

    const auto with_extension = search_mention_index(index, "assistant.swift", 10);
    REQUIRE_FALSE(with_extension.empty());
    CHECK(with_extension[0].display_path == "App/Assistant/Assistant.swift");

    const auto session = search_mention_index(index, "AssistantSession", 10);
    REQUIRE(session.size() == 2);
    CHECK(session[0].display_path == "App/Assistant/AssistantSession.swift");
    CHECK(session[1].display_path == "AppTests/AssistantSessionTests.swift");
}

TEST_CASE("search_mention_index — path prefix keeps shallow entries first",
          "[tui][picker][autocomplete]") {
    std::vector<MentionSuggestion> index = {
        {.display_path = "src/a/b/x.h", .insertion_text = "src/a/b/x.h"},
        {.display_path = "src/main_application.cpp", .insertion_text = "src/main_application.cpp"},
    };
    const auto results = search_mention_index(index, "src/", 10);
    REQUIRE(results.size() == 2);
    CHECK(results[0].display_path == "src/main_application.cpp");
}

TEST_CASE("build_mention_index — cancellation returns without publishing partial results",
          "[tui][picker][autocomplete]") {
    std::stop_source stop_source;
    stop_source.request_stop();

    const auto results = build_mention_index(
        std::filesystem::current_path(),
        stop_source.get_token());

    REQUIRE(results.empty());
}

TEST_CASE("kMaxAutocompleteSuggestions — is large enough for big projects",
          "[tui][picker][constants]") {
    // Sanity-check that the constant was actually increased from the old value of 8.
    REQUIRE(kMaxAutocompleteSuggestions >= 32);
}

TEST_CASE("kPickerMaxDisplayRows — shows at least 8 items",
          "[tui][picker][constants]") {
    // Compact mention rows still need a generous viewport.
    REQUIRE(kPickerMaxDisplayRows >= 8);
}

TEST_CASE("kCommandPickerMaxDisplayRows — keeps tall command cards compact",
          "[tui][picker][constants]") {
    REQUIRE(kCommandPickerMaxDisplayRows >= 4);
    REQUIRE(kCommandPickerMaxDisplayRows < kPickerMaxDisplayRows);
}

// ============================================================================
// PickerState — suppress / ESC-dismiss behaviour
// ============================================================================

TEST_CASE("PickerState::suppress hides picker without clearing key",
          "[tui][picker][state]") {
    PickerState ps;
    ps.sync("/quit", 3);
    REQUIRE_FALSE(ps.suppressed);

    ps.suppress();
    CHECK(ps.suppressed == true);
    CHECK(ps.selected == 0);
    CHECK(ps.key == "/quit");  // Key preserved so sync with same text stays suppressed.
}

TEST_CASE("PickerState::suppress — same key keeps picker suppressed across syncs",
          "[tui][picker][state]") {
    PickerState ps;
    ps.sync("/quit", 3);
    ps.suppress();

    // Simulates repeated events while input text is still "/quit".
    ps.sync("/quit", 3);
    CHECK(ps.suppressed == true);
    ps.sync("/quit", 3);
    CHECK(ps.suppressed == true);
}

TEST_CASE("PickerState::suppress — different key un-suppresses picker",
          "[tui][picker][state]") {
    PickerState ps;
    ps.sync("/quit", 3);
    ps.suppress();
    CHECK(ps.suppressed == true);

    // History navigation loaded a different command.
    ps.sync("/provider", 2);
    CHECK(ps.suppressed == false);
    CHECK(ps.selected == 0);
}

TEST_CASE("PickerState::suppress — empty key (non-command entry) un-suppresses picker",
          "[tui][picker][state]") {
    PickerState ps;
    ps.sync("/quit", 3);
    ps.suppress();

    // History navigation loaded a plain message (no command).
    ps.sync("", 0);
    CHECK(ps.suppressed == false);
}

TEST_CASE("PickerState::clear resets suppression flag",
          "[tui][picker][state]") {
    PickerState ps;
    ps.sync("/quit", 3);
    ps.suppress();
    REQUIRE(ps.suppressed == true);

    ps.clear();
    CHECK(ps.suppressed == false);
    CHECK(ps.key.empty());
    CHECK(ps.selected == 0);
}

TEST_CASE("PickerState::sync resets selected on key change",
          "[tui][picker][state]") {
    PickerState ps;
    ps.sync("/quit", 3);
    ps.navigate_down(3);
    ps.navigate_down(3);
    REQUIRE(ps.selected == 2);

    ps.sync("/provider", 4);
    CHECK(ps.selected == 0);
}

TEST_CASE("PickerState navigation wraps around",
          "[tui][picker][state]") {
    PickerState ps;
    ps.sync("/q", 3);

    ps.navigate_up(3);   // 0 → 2
    CHECK(ps.selected == 2);
    ps.navigate_down(3); // 2 → 0
    CHECK(ps.selected == 0);
}
