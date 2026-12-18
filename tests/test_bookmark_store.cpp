#include <catch2/catch_test_macros.hpp>

#include "core/session/BookmarkStore.hpp"
#include "core/utils/InterprocessFile.hpp"

#include <filesystem>
#include <fstream>
#include <iterator>
#include <unistd.h>

namespace {
namespace fs = std::filesystem;
using core::session::Bookmark;
using core::session::BookmarkedReply;
using core::session::BookmarkStore;

struct BookmarkFixture {
    fs::path root;
    BookmarkStore store;

    BookmarkFixture() : root(make_root()), store(BookmarkStore::in(root / "sessions")) {}
    ~BookmarkFixture() { std::error_code ec; fs::remove_all(root, ec); }

    static fs::path make_root() {
        auto pattern = (fs::temp_directory_path() / "filo-bookmarks-XXXXXX").string();
        REQUIRE(::mkdtemp(pattern.data()));
        return pattern;
    }

    [[nodiscard]] std::vector<Bookmark> list() const {
        auto bookmarks = store.list();
        REQUIRE(bookmarks);
        return *bookmarks;
    }
};

Bookmark reply_mark(std::string session, std::size_t turn, std::string text) {
    return Bookmark{
        .session_id = std::move(session),
        .reply = BookmarkedReply{
            .turn = turn,
            .fingerprint = core::session::reply_fingerprint(text),
            .excerpt = core::session::bookmark_excerpt(text),
        },
    };
}

} // namespace

TEST_CASE("A store nobody wrote to has no bookmarks", "[session][bookmarks]") {
    BookmarkFixture fixture;
    CHECK(fixture.list().empty());
    CHECK_FALSE(fs::exists(fixture.store.path()));
}

TEST_CASE("Bookmarks round-trip with their reply", "[session][bookmarks]") {
    BookmarkFixture fixture;
    Bookmark chat{.session_id = "aaaa0001", .label = "auth refactor", .title = "Fix login",
                  .working_dir = "/tmp/project", .created_at = "2026-12-01T10:00:00Z"};
    auto reply = reply_mark("aaaa0001", 3, "## Plan\nStep one");
    reply.reply->prompt = "what is the plan?";
    reply.created_at = "2026-12-01T11:00:00Z";
    REQUIRE(fixture.store.put(chat));
    REQUIRE(fixture.store.put(reply));

    const auto bookmarks = fixture.list();
    REQUIRE(bookmarks.size() == 2);
    CHECK(bookmarks[0] == chat);
    CHECK(bookmarks[1] == reply);
    CHECK(bookmarks[1].reply->excerpt == "## Plan Step one");
}

TEST_CASE("Marking the same thing again relabels it in place", "[session][bookmarks]") {
    BookmarkFixture fixture;
    REQUIRE(fixture.store.put({.session_id = "aaaa0001", .created_at = "2026-12-01T10:00:00Z"}));
    REQUIRE(fixture.store.put({.session_id = "aaaa0002", .created_at = "2026-12-02T10:00:00Z"}));
    REQUIRE(fixture.store.put({.session_id = "aaaa0001", .label = "renamed",
                               .created_at = "2026-12-03T10:00:00Z"}));

    const auto bookmarks = fixture.list();
    REQUIRE(bookmarks.size() == 2);
    CHECK(bookmarks[0].session_id == "aaaa0001");
    CHECK(bookmarks[0].label == "renamed");
    CHECK(bookmarks[0].created_at == "2026-12-01T10:00:00Z");

    // Marked again without a label, it keeps the one it has.
    const auto added = fixture.store.put({.session_id = "aaaa0001"});
    REQUIRE(added);
    CHECK_FALSE(*added);
    CHECK(fixture.list()[0].label == "renamed");
}

TEST_CASE("A conversation and its replies are marked separately", "[session][bookmarks]") {
    BookmarkFixture fixture;
    REQUIRE(fixture.store.put({.session_id = "aaaa0001"}));
    REQUIRE(fixture.store.put(reply_mark("aaaa0001", 1, "first")));
    REQUIRE(fixture.store.put(reply_mark("aaaa0001", 2, "second")));
    REQUIRE(fixture.list().size() == 3);

    const auto removed_chat = fixture.store.remove({.session_id = "aaaa0001"});
    REQUIRE(removed_chat);
    CHECK(*removed_chat);
    CHECK(fixture.list().size() == 2);

    const auto removed_reply = fixture.store.remove(reply_mark("aaaa0001", 1, "  first\n"));
    REQUIRE(removed_reply);
    CHECK(*removed_reply);
    const auto again = fixture.store.remove(reply_mark("aaaa0001", 1, "first"));
    REQUIRE(again);
    CHECK_FALSE(*again);

    const auto left = fixture.list();
    REQUIRE(left.size() == 1);
    CHECK(left.front().reply->turn == 2);

    const auto sessions = fixture.store.bookmarked_sessions();
    REQUIRE(sessions);
    CHECK(sessions->contains("aaaa0001"));

    const auto forgotten = fixture.store.forget_session("aaaa0001");
    REQUIRE(forgotten);
    CHECK(*forgotten == 1);
    CHECK(fixture.list().empty());
}

TEST_CASE("A malformed bookmarks file is an error, not an empty list", "[session][bookmarks]") {
    BookmarkFixture fixture;
    fs::create_directories(fixture.store.path().parent_path());
    std::ofstream(fixture.store.path()) << "[1, 2";
    CHECK_FALSE(fixture.store.list());
    CHECK_FALSE(fixture.store.bookmarked_sessions());
    // Nor is it overwritten by the next change.
    CHECK_FALSE(fixture.store.put({.session_id = "aaaa0001"}));
}

TEST_CASE("Entries this build cannot read are kept and still keep their conversation",
          "[session][bookmarks]") {
    BookmarkFixture fixture;
    fs::create_directories(fixture.store.path().parent_path());
    std::ofstream(fixture.store.path())
        << R"({"version":1,"bookmarks":[{"label":"no session"},{"session":"aaaa0001"},)"
        << R"({"session":"aaaa0002","reply":{"turn":1,"anchor":"newer"}}]})";
    const auto bookmarks = fixture.list();
    REQUIRE(bookmarks.size() == 1);
    CHECK(bookmarks.front().session_id == "aaaa0001");

    const auto sessions = fixture.store.bookmarked_sessions();
    REQUIRE(sessions);
    CHECK(sessions->contains("aaaa0002"));

    // A change by this build writes them back as they were.
    REQUIRE(fixture.store.put({.session_id = "aaaa0003"}));
    std::ifstream in(fixture.store.path());
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    CHECK(text.find("\"anchor\": \"newer\"") != std::string::npos);
    CHECK(text.find("\"no session\"") != std::string::npos);
}

TEST_CASE("The same words in two turns are two replies", "[session][bookmarks]") {
    BookmarkFixture fixture;
    REQUIRE(fixture.store.put(reply_mark("aaaa0001", 1, "Done.")));
    REQUIRE(fixture.store.put(reply_mark("aaaa0001", 4, "Done.")));
    CHECK(fixture.list().size() == 2);
    const auto removed = fixture.store.remove(reply_mark("aaaa0001", 4, "Done."));
    REQUIRE(removed);
    CHECK(*removed);
    const auto left = fixture.list();
    REQUIRE(left.size() == 1);
    CHECK(left.front().reply->turn == 1);
}

TEST_CASE("A conversation is erased only while it has no bookmark", "[session][bookmarks]") {
    BookmarkFixture fixture;
    REQUIRE(fixture.store.put(reply_mark("aaaa0001", 1, "kept")));
    int erased = 0;
    const auto erase = [&] {
        ++erased;
        // The lock every change takes is held meanwhile.
        auto held = core::utils::InterprocessFileLock::try_acquire(
            core::utils::lock_path_for(fixture.store.path()));
        return !held.has_value();
    };

    const auto kept = fixture.store.unless_bookmarked("aaaa0001", erase);
    REQUIRE(kept);
    CHECK_FALSE(*kept);
    CHECK(erased == 0);

    const auto gone = fixture.store.unless_bookmarked("aaaa0002", erase);
    REQUIRE(gone);
    CHECK(*gone);
    CHECK(erased == 1);
}

TEST_CASE("Bookmark titles prefer the label, then the reply, then the conversation", "[session][bookmarks]") {
    Bookmark bookmark{.session_id = "aaaa0001"};
    CHECK(core::session::bookmark_display_title(bookmark) == "aaaa0001");
    bookmark.title = "Fix login";
    CHECK(core::session::bookmark_display_title(bookmark) == "Fix login");
    bookmark.reply = BookmarkedReply{.turn = 1, .fingerprint = "f", .excerpt = "The plan"};
    CHECK(core::session::bookmark_display_title(bookmark) == "The plan");
    bookmark.label = "keep";
    CHECK(core::session::bookmark_display_title(bookmark) == "keep");
}

TEST_CASE("Bookmarks of this project come first, a conversation's together", "[session][bookmarks]") {
    BookmarkFixture fixture;
    const auto here = fixture.root / "here";
    const auto there = fixture.root / "there";
    fs::create_directories(here);
    fs::create_directories(there);

    std::vector<Bookmark> bookmarks{
        {.session_id = "old-here", .working_dir = here.string(), .created_at = "2026-01-01T00:00:00Z"},
        {.session_id = "new-there", .working_dir = there.string(), .created_at = "2026-12-01T00:00:00Z"},
        reply_mark("new-here", 5, "late reply"),
        {.session_id = "new-here", .working_dir = here.string(), .created_at = "2026-06-01T00:00:00Z"},
        reply_mark("new-here", 2, "early reply"),
    };
    bookmarks[2].created_at = "2026-07-01T00:00:00Z";
    bookmarks[4].created_at = "2026-05-01T00:00:00Z";

    core::session::order_bookmarks(bookmarks, here.string());

    REQUIRE(bookmarks.size() == 5);
    CHECK(bookmarks[0].session_id == "new-here");
    CHECK(bookmarks[0].marks_conversation());
    CHECK(bookmarks[1].reply->turn == 2);
    CHECK(bookmarks[2].reply->turn == 5);
    CHECK(bookmarks[3].session_id == "old-here");
    CHECK(bookmarks[4].session_id == "new-there");
}

TEST_CASE("Toggling adds a bookmark, then removes it", "[session][bookmarks]") {
    BookmarkFixture fixture;
    const auto added = fixture.store.toggle({.session_id = "aaaa0001"});
    REQUIRE(added);
    CHECK(*added);
    REQUIRE(fixture.store.put(reply_mark("aaaa0001", 1, "reply")));
    const auto removed = fixture.store.toggle({.session_id = "aaaa0001", .label = "ignored"});
    REQUIRE(removed);
    CHECK_FALSE(*removed);
    const auto left = fixture.list();
    REQUIRE(left.size() == 1);  // The reply's bookmark stays.
    CHECK(left.front().reply);
}

TEST_CASE("A label never brings back a removed bookmark", "[session][bookmarks]") {
    BookmarkFixture fixture;
    REQUIRE(fixture.store.put({.session_id = "aaaa0001"}));
    const auto labelled = fixture.store.relabel({.session_id = "aaaa0001"}, "auth");
    REQUIRE(labelled);
    CHECK(*labelled);
    CHECK(fixture.list().front().label == "auth");

    REQUIRE(fixture.store.remove({.session_id = "aaaa0001"}));
    const auto stale = fixture.store.relabel({.session_id = "aaaa0001"}, "again");
    REQUIRE(stale);
    CHECK_FALSE(*stale);
    CHECK(fixture.list().empty());
}

TEST_CASE("Forgetting a conversation forgets the entries this build cannot read", "[session][bookmarks]") {
    BookmarkFixture fixture;
    fs::create_directories(fixture.store.path().parent_path());
    std::ofstream(fixture.store.path())
        << R"({"version":1,"bookmarks":[{"session":"aaaa0001","reply":{"turn":1}},{"session":"aaaa0002"}]})";
    const auto forgotten = fixture.store.forget_session("aaaa0001");
    REQUIRE(forgotten);
    CHECK(*forgotten == 1);
    const auto sessions = fixture.store.bookmarked_sessions();
    REQUIRE(sessions);
    CHECK_FALSE(sessions->contains("aaaa0001"));
    CHECK(sessions->contains("aaaa0002"));
}
