#include <catch2/catch_test_macros.hpp>

#include "core/session/ThreadCatalog.hpp"
#include "tui/BookmarksPanel.hpp"
#include "tui/SessionPicker.hpp"

#include <ftxui/component/event.hpp>
#include <ftxui/screen/screen.hpp>

#include <string>
#include <vector>

namespace {

using core::session::Bookmark;
using core::session::BookmarkedReply;
using tui::BookmarkEntry;
using tui::BookmarksPanelAction;
using tui::BookmarksPanelState;

BookmarkEntry conversation(std::string id, std::string title, bool in_project) {
    return BookmarkEntry{
        .bookmark = Bookmark{.session_id = id, .title = title, .created_at = "2026-12-01T10:00:00Z"},
        .conversation_title = std::move(title),
        .in_project = in_project,
    };
}

BookmarkEntry reply(std::string id, std::size_t turn, std::string text, bool in_project) {
    return BookmarkEntry{
        .bookmark = Bookmark{
            .session_id = id,
            .created_at = "2026-12-01T10:00:00Z",
            .reply = BookmarkedReply{
                .turn = turn,
                .fingerprint = core::session::reply_fingerprint(text),
                .excerpt = text,
            },
        },
        .conversation_title = "Its conversation",
        .in_project = in_project,
    };
}

std::string render(const BookmarksPanelState& state) {
    auto element = tui::render_bookmarks_panel(state);
    auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(120), ftxui::Dimension::Fit(element));
    ftxui::Render(screen, element);
    return screen.ToString();
}

core::session::SessionInfo session(std::string id, std::string last_active) {
    core::session::SessionInfo info;
    info.session_id = std::move(id);
    info.last_active_at = std::move(last_active);
    info.preview = "prompt of " + info.session_id;
    return info;
}

} // namespace

TEST_CASE("The bookmarks list groups projects and skips headings", "[tui][bookmarks]") {
    BookmarksPanelState state;
    tui::open_bookmarks_panel(state,
                              {conversation("aaaa0001", "Here", true), reply("aaaa0001", 2, "nested", true),
                               conversation("bbbb0001", "There", false)},
                              "aaaa0001");

    REQUIRE(state.rows.size() == 5);  // Two headings and three bookmarks.
    CHECK(state.rows[0].heading == "This project");
    CHECK(state.rows[2].nested);
    CHECK(state.rows[3].heading == "Other projects");
    CHECK(state.selected == 1);  // The cursor never rests on a heading.

    static_cast<void>(tui::handle_bookmarks_panel_event(state, ftxui::Event::ArrowDown));
    static_cast<void>(tui::handle_bookmarks_panel_event(state, ftxui::Event::ArrowDown));
    CHECK(state.selected == 4);
    const auto opened = tui::handle_bookmarks_panel_event(state, ftxui::Event::Return);
    CHECK(opened.action == BookmarksPanelAction::Open);
    REQUIRE(opened.bookmark);
    CHECK(opened.bookmark->session_id == "bbbb0001");

    const auto screen = render(state);
    CHECK(screen.find("BOOKMARKS") != std::string::npos);
    CHECK(screen.find("nested") != std::string::npos);
}

TEST_CASE("A single project's bookmarks get no heading", "[tui][bookmarks]") {
    BookmarksPanelState state;
    tui::open_bookmarks_panel(state, {conversation("aaaa0001", "Here", true)}, "");
    REQUIRE(state.rows.size() == 1);
    CHECK(state.rows[0].entry == 0U);
}

TEST_CASE("Bookmarks are removed and relabelled from the list", "[tui][bookmarks]") {
    BookmarksPanelState state;
    tui::open_bookmarks_panel(state, {conversation("aaaa0001", "Here", true)}, "");

    const auto removed = tui::handle_bookmarks_panel_event(state, ftxui::Event::Delete);
    CHECK(removed.action == BookmarksPanelAction::Remove);

    static_cast<void>(tui::handle_bookmarks_panel_event(state, ftxui::Event::Character('r')));
    CHECK(state.mode == tui::BookmarksPanelMode::Label);
    for (const char ch : std::string("auth")) {
        static_cast<void>(tui::handle_bookmarks_panel_event(state, ftxui::Event::Character(ch)));
    }
    static_cast<void>(tui::handle_bookmarks_panel_event(state, ftxui::Event::Backspace));
    const auto relabelled = tui::handle_bookmarks_panel_event(state, ftxui::Event::Return);
    CHECK(relabelled.action == BookmarksPanelAction::Relabel);
    CHECK(relabelled.label == "aut");
    CHECK(state.mode == tui::BookmarksPanelMode::Bookmarks);

    // Escape in the label leaves it; in the list it closes the panel.
    static_cast<void>(tui::handle_bookmarks_panel_event(state, ftxui::Event::Character('R')));
    CHECK(tui::handle_bookmarks_panel_event(state, ftxui::Event::Escape).action == BookmarksPanelAction::None);
    CHECK(tui::handle_bookmarks_panel_event(state, ftxui::Event::Escape).action == BookmarksPanelAction::Close);
}

TEST_CASE("The reply chooser toggles the reply under the cursor", "[tui][bookmarks]") {
    BookmarksPanelState state;
    std::vector<core::notes::ConversationAnswer> replies{
        {.prompt = "second?", .answer = "Second answer", .turn = 2},
        {.prompt = "first?", .answer = "First answer", .turn = 1},
    };
    tui::open_reply_chooser(state, replies, {core::session::reply_fingerprint("First answer")}, "aaaa0001");

    static_cast<void>(tui::handle_bookmarks_panel_event(state, ftxui::Event::ArrowDown));
    const auto toggled = tui::handle_bookmarks_panel_event(state, ftxui::Event::Return);
    CHECK(toggled.action == BookmarksPanelAction::ToggleReply);
    REQUIRE(toggled.reply);
    CHECK(toggled.reply->turn == 1);
    // Delete means nothing here: replies are toggled, never deleted.
    CHECK(tui::handle_bookmarks_panel_event(state, ftxui::Event::Delete).action == BookmarksPanelAction::None);

    const auto screen = render(state);
    CHECK(screen.find("BOOKMARK A REPLY") != std::string::npos);
    CHECK(screen.find("1 bookmarked") != std::string::npos);
}

TEST_CASE("A bookmarked reply is found by its text, in its own turn", "[tui][bookmarks]") {
    std::vector<tui::UiMessage> transcript;
    transcript.push_back(tui::make_system_message("Resumed session"));
    transcript.push_back(tui::make_user_message("q1", ""));
    transcript.push_back(tui::make_assistant_message("Same text", "", false));
    transcript.push_back(tui::make_user_message("q2", ""));
    transcript.push_back(tui::make_assistant_message("Other", "", false));
    transcript.push_back(tui::make_user_message("q3", ""));
    transcript.push_back(tui::make_assistant_message("Same text\n", "", false));

    const BookmarkedReply third{.turn = 3, .fingerprint = core::session::reply_fingerprint("Same text")};
    CHECK(tui::find_bookmarked_reply(transcript, third) == transcript[6].id);
    const BookmarkedReply first{.turn = 1, .fingerprint = third.fingerprint};
    CHECK(tui::find_bookmarked_reply(transcript, first) == transcript[2].id);
    const BookmarkedReply gone{.turn = 2, .fingerprint = core::session::reply_fingerprint("compacted")};
    CHECK_FALSE(tui::find_bookmarked_reply(transcript, gone));
}

TEST_CASE("Bookmarked sessions are listed first, under Bookmarked", "[tui][bookmarks][session_picker]") {
    tui::SessionPickerState state;
    tui::open_session_picker(state,
                             {session("newest", "2026-12-03T10:00:00Z"), session("middle", "2026-12-02T10:00:00Z"),
                              session("oldest", "2026-12-01T10:00:00Z")},
                             "", {"oldest"});
    REQUIRE(state.filtered.size() == 3);
    CHECK(state.filtered[0].session_id == "oldest");
    CHECK(state.filtered[1].session_id == "newest");

    const auto groups = core::session::group_threads_by_recency(state.filtered, std::chrono::system_clock::now(),
                                                                state.bookmarked);
    REQUIRE_FALSE(groups.empty());
    CHECK(groups.front().label == "Bookmarked");
    CHECK(groups.front().indices == std::vector<std::size_t>{0});

    // B on "middle" asks MainApp to bookmark it; once it did, the cursor follows it.
    state.selected = 2;
    const auto toggled = tui::handle_session_picker_event(state, ftxui::Event::Character('b'));
    CHECK(toggled.action == tui::SessionPickerAction::ToggleBookmark);
    CHECK(toggled.filtered_index == 2);
    tui::set_session_picker_bookmark(state, "middle", true);
    CHECK(state.filtered[0].session_id == "middle");  // Newest first among the bookmarked.
    CHECK(state.filtered[1].session_id == "oldest");
    CHECK(state.selected == 0);

    tui::set_session_picker_bookmark(state, "oldest", false);
    CHECK(state.filtered.back().session_id == "oldest");
}
