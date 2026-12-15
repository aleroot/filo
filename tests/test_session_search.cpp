#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "core/context/SessionContext.hpp"
#include "core/session/ExecutionJournal.hpp"
#include "core/session/SessionHistory.hpp"
#include "core/session/SessionSearch.hpp"
#include "core/session/SessionStore.hpp"
#include "core/session/SessionTranscriptReader.hpp"
#include "core/tools/ConversationTool.hpp"
#include "core/utils/TextRelevance.hpp"
#include "core/workspace/Workspace.hpp"

#include <simdjson.h>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using Catch::Matchers::ContainsSubstring;
using Catch::Matchers::StartsWith;

namespace {

struct TempDir {
    static inline int counter = 0;
    fs::path path;
    explicit TempDir(const std::string& label)
        : path(fs::temp_directory_path()
               / std::format("{}_{}_{}", label, ::getpid(), counter++)) {
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

core::llm::Message message(std::string role, std::string content) {
    core::llm::Message m;
    m.role = std::move(role);
    m.content = std::move(content);
    return m;
}

/// A store, its journals, and helpers to record a conversation the way the
/// Agent does: every message journaled as it is made, the file saved after.
struct History {
    TempDir dir{"filo_session_search"};
    core::session::SessionStore store{dir.path / "sessions"};
    core::session::ExecutionJournal journal{
        core::session::ExecutionJournal::root_in(dir.path / "sessions")};

    void record(std::string_view id, const core::llm::Message& m, std::string_view actor = "agent") const {
        REQUIRE(journal.append(id, actor, "", "message",
                               core::session::ExecutionJournal::message_payload(m)));
    }
    void event(std::string_view id, std::string_view name, std::string_view data) const {
        REQUIRE(journal.append(id, "agent", "", name, data));
    }
    core::session::SessionData session(std::string id, const fs::path& project,
                                       std::string last_active) const {
        core::session::SessionData data;
        data.session_id = std::move(id);
        data.created_at = "2026-09-01T09:00:00Z";
        data.last_active_at = std::move(last_active);
        data.working_dir = project.string();
        data.provider = "grok";
        data.model = "grok-4";
        return data;
    }
    /// Journals and saves @p messages as one conversation.
    void conversation(core::session::SessionData data,
                      const std::vector<core::llm::Message>& messages) const {
        for (const auto& m : messages) record(data.session_id, m);
        data.messages = messages;
        REQUIRE(store.save(data));
    }
};

std::vector<std::string> contents(const std::vector<core::llm::Message>& messages) {
    std::vector<std::string> out;
    for (const auto& m : messages) out.push_back(m.content);
    return out;
}

} // namespace

TEST_CASE("Journal replay follows the main agent's conversation", "[session][search]") {
    History history;
    const std::string id = "aaaaaaaa";
    history.record(id, message("user", "first prompt"));
    history.record(id, message("assistant", "first reply"));
    history.record(id, message("assistant", "a delegated agent's reply"), "isolated_12345678");
    // A review unit runs aside from the conversation and is set back after.
    history.event(id, "detach", R"({"messages_before":2,"messages_after":0})");
    history.record(id, message("user", "review unit prompt"));
    history.record(id, message("assistant", "review unit reply"));
    history.event(id, "reattach", R"({"messages_before":2,"messages_after":2})");
    // A turn the user took back.
    history.record(id, message("user", "undone prompt"));
    history.record(id, message("assistant", "undone reply"));
    history.event(id, "rewind", R"({"messages_removed":2})");
    // A compaction does not remove anything from what happened.
    history.event(id, "compaction", R"({"summary":"S","messages_before":2,"messages_retained":0})");
    history.event(id, "attempt_reset", R"({"role":"assistant","content":"discarded partial"})");
    // A tool result recorded by reference.
    auto call = message("assistant", "");
    core::llm::ToolCall tool_call;
    tool_call.id = "t1";
    tool_call.function.name = "read";
    tool_call.function.arguments = R"({"path":"a.cpp"})";
    call.tool_calls.push_back(tool_call);
    history.record(id, call);
    history.event(id, "tool_result", R"({"role":"tool","content":"RESULT BYTES","tool_call_id":"t1"})");
    history.event(id, "message", R"({"role":"tool","content":"","name":"read","tool_call_id":"t1","content_in":"tool_result"})");

    const auto records = history.journal.records(id);
    const auto replayed = core::session::replay_journal(records);
    CHECK(contents(replayed) == std::vector<std::string>{"first prompt", "first reply", "", ""});
    CHECK(core::session::replay_journal(records, true).back().content == "RESULT BYTES");

    // Undo after a compaction counts only what the compacted history held
    // (here 1 message), yet the whole turn goes: prompt, call and result.
    history.record(id, message("user", "compacted then undone prompt"));
    history.record(id, call);
    history.event(id, "rewind", R"({"messages_removed":1})");
    CHECK(contents(core::session::replay_journal(history.journal.records(id)))
          == std::vector<std::string>{"first prompt", "first reply", "", ""});
}

TEST_CASE("Journal replay seeds from the first resume only", "[session][search]") {
    History history;
    const std::string id = "bbbbbbbb";
    history.event(id, "resume",
                  R"({"origin":"resume_snapshot","messages":[{"role":"user","content":"restored prompt"}]})");
    history.record(id, message("assistant", "reply after resume"));
    // A later resume of a journal that already holds the session names a count.
    history.event(id, "resume", R"({"origin":"resume_snapshot","message_count":2,"messages_in":"journal"})");
    history.event(id, "resume", R"({"origin":"resume_snapshot","messages":[{"role":"user","content":"never"}]})");
    CHECK(contents(core::session::replay_journal(history.journal.records(id)))
          == std::vector<std::string>{"restored prompt", "reply after resume"});
}

TEST_CASE("The reader shows turns a compaction removed from the session file",
          "[session][search][conversation]") {
    History history;
    const auto project = history.dir.path / "payments";
    auto data = history.session("deadbeef", project, "2026-09-10T10:00:00Z");
    const std::vector<core::llm::Message> turns{
        message("user", "Which retry policy?"), message("assistant", "Exponential backoff, 5 attempts."),
        message("user", "And jitter?"), message("assistant", "Full jitter.")};
    for (const auto& m : turns) history.record(data.session_id, m);
    // Saved compacted: only the last exchange and a summary are left in the file.
    data.context_summary = "Compacted: backoff chosen.";
    data.messages = {turns[2], turns[3]};
    REQUIRE(history.store.save(data));

    const auto restored = core::session::with_recorded_history(
        *history.store.read_by_id("deadbeef"), history.journal);
    CHECK(contents(restored.messages) == contents(turns));

    const core::session::SessionTranscriptReader reader(history.store);
    const auto page = reader.read("deadbeef");
    REQUIRE(page);
    CHECK_THAT(page->content, ContainsSubstring("[2] Assistant: Exponential backoff, 5 attempts."));
    CHECK_THAT(page->content, ContainsSubstring("[4] Assistant: Full jitter."));

    // A journal that began after the session had run holds less than the
    // file: the file is kept.
    auto older = history.session("0badcafe", project, "2026-09-10T10:00:00Z");
    older.messages = turns;
    REQUIRE(history.store.save(older));
    history.record("0badcafe", message("user", "only this one was journaled"));
    CHECK(contents(core::session::with_recorded_history(*history.store.read_by_id("0badcafe"),
                                                        history.journal).messages)
          == contents(turns));

    // As many prompts but a reply the journal failed to record: the file is kept.
    auto unrecorded = history.session("0ddba11a", project, "2026-09-10T10:00:00Z");
    unrecorded.messages = {turns[0], turns[1]};
    REQUIRE(history.store.save(unrecorded));
    history.record("0ddba11a", turns[0]);
    CHECK(contents(core::session::with_recorded_history(*history.store.read_by_id("0ddba11a"),
                                                        history.journal).messages)
          == contents(unrecorded.messages));
}

TEST_CASE("Session search ranks this project's conversations by what they said",
          "[session][search]") {
    History history;
    const auto project = history.dir.path / "payments";
    const auto other = history.dir.path / "billing";
    fs::create_directories(project);
    fs::create_directories(other);

    // The answer lives in the OLDER conversation, so recency cannot pick it.
    history.conversation(history.session("aaaaaaaa", project, "2026-09-01T10:00:00Z"), {
        message("user", "Design the retry policy for the payment client"),
        message("assistant", "Chose exponential backoff with full jitter, capped at 5 attempts."),
        message("user", "Does jitter apply to the webhook retries too?"),
        message("assistant", "Yes: the webhook retries share the jitter helper."),
        message("user", "Write the jitter tests"),
        message("assistant", "Added jitter tests for the backoff helper."),
    });
    history.conversation(history.session("bbbbbbbb", project, "2026-09-05T10:00:00Z"), {
        message("user", "Change the logging format"),
        message("assistant", "Logs are JSON lines now."),
    });
    history.conversation(history.session("cccccccc", other, "2026-09-06T10:00:00Z"), {
        message("user", "Billing backoff jitter"),
        message("assistant", "Billing uses linear backoff, no jitter."),
    });

    const core::session::SessionSearch search(history.store);
    const auto hits = search.search({.query = "backoff jitter", .project_dir = project.string()});
    REQUIRE_FALSE(hits.empty());
    CHECK(hits.front().session_id == "aaaaaaaa");
    CHECK(hits.front().title == "Design the retry policy for the payment client");
    CHECK(std::ranges::none_of(hits, [](const auto& hit) { return hit.session_id == "cccccccc"; }));
    CHECK(std::ranges::none_of(hits, [](const auto& hit) { return hit.session_id == "bbbbbbbb"; }));
    // One conversation contributes at most two of its matching entries.
    CHECK(std::ranges::count_if(hits, [](const auto& hit) { return hit.session_id == "aaaaaaaa"; }) == 2);
    CHECK_THAT(hits.front().snippet, ContainsSubstring("jitter"));

    // A hit's number opens the conversation at that message.
    const core::session::SessionTranscriptReader reader(history.store);
    const auto page = reader.read(hits.front().session_id,
                                  {.from = static_cast<std::int64_t>(hits.front().message)});
    REQUIRE(page);
    CHECK_THAT(page->content, ContainsSubstring(std::format("[{}] ", hits.front().message)));
    CHECK_THAT(page->content, ContainsSubstring("jitter"));

    const auto everywhere = search.search({.query = "backoff jitter"});
    CHECK(std::ranges::any_of(everywhere, [](const auto& hit) { return hit.session_id == "cccccccc"; }));
    const auto one = search.search({.query = "backoff jitter", .project_dir = project.string(),
                                    .session_id = "CCCCCCCC", .current_session_id = "cccccccc"});
    REQUIRE_FALSE(one.empty());
    CHECK(std::ranges::all_of(one, [](const auto& hit) { return hit.session_id == "cccccccc" && hit.current; }));
    // Limited to one conversation, every matching entry is returned.
    CHECK(search.search({.query = "jitter", .session_id = "aaaaaaaa"}).size() == 5);
    CHECK(search.search({.query = "kubernetes", .project_dir = project.string()}).empty());
    CHECK(search.search({.query = "  ", .project_dir = project.string()}).empty());
    CHECK(search.search({.query = "jitter", .project_dir = project.string(), .limit = 1}).size() == 1);
}

TEST_CASE("Session search finds compacted turns and keeps its index current",
          "[session][search]") {
    History history;
    const auto project = history.dir.path / "payments";
    fs::create_directories(project);
    auto data = history.session("aaaaaaaa", project, "2026-09-01T10:00:00Z");
    const std::vector<core::llm::Message> turns{
        message("user", "Pick a queue"), message("assistant", "Chose the Kestrel queue for retries."),
        message("user", "Now the dashboard"), message("assistant", "Dashboard done.")};
    for (const auto& m : turns) history.record(data.session_id, m);
    data.context_summary = "Compacted.";
    data.messages = {turns[2], turns[3]};
    REQUIRE(history.store.save(data));

    const core::session::SessionSearch search(history.store);
    const auto hits = search.search({.query = "kestrel", .project_dir = project.string()});
    REQUIRE(hits.size() == 1);
    CHECK(hits.front().message == 2);
    const auto index = core::session::SessionStore::search_index_path(history.store.sessions_dir(), "aaaaaaaa");
    REQUIRE(fs::exists(index));

    // The conversation goes on: the index follows it.
    history.record("aaaaaaaa", message("user", "Add a Zephyr metric"));
    data.messages.push_back(message("user", "Add a Zephyr metric"));
    REQUIRE(history.store.save(data));
    const auto later = search.search({.query = "zephyr", .project_dir = project.string()});
    REQUIRE(later.size() == 1);
    CHECK(later.front().message == 5);

    // A damaged index is rebuilt, never trusted.
    {
        std::ofstream(index, std::ios::trunc) << "filo-session-search 1\ngarbage";
    }
    CHECK(search.search({.query = "kestrel", .project_dir = project.string()}).size() == 1);

    // Deleting the conversation deletes what was derived from it.
    REQUIRE(history.store.remove("aaaaaaaa"));
    CHECK_FALSE(fs::exists(index));
}

TEST_CASE("The conversation tool searches saved conversations", "[session][search][conversation]") {
    History history;
    const auto project = history.dir.path / "payments";
    fs::create_directories(project);
    history.conversation(history.session("aaaaaaaa", project, "2026-09-01T10:00:00Z"), {
        message("user", "Design the retry policy"),
        message("assistant", "Chose exponential backoff with full jitter."),
    });
    core::tools::ConversationTool tool(history.store);
    const auto context = core::context::make_session_context(
        core::workspace::WorkspaceSnapshot{.primary = project}, core::context::SessionTransport::cli,
        "11111111");

    const auto result = tool.execute(R"({"action":"search","query":"jitter"})", context);
    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    REQUIRE(parser.parse(result).get(doc) == simdjson::SUCCESS);
    simdjson::dom::array hits;
    REQUIRE(doc["hits"].get(hits) == simdjson::SUCCESS);
    REQUIRE(hits.size() == 1);
    CHECK(std::string_view(hits.at(0)["session_id"]) == "aaaaaaaa");
    CHECK(int64_t(hits.at(0)["message"]) == 2);
    CHECK_FALSE(bool(hits.at(0)["current"]));

    for (const auto* args : {R"({"action":"search"})", R"({"action":"search","query":" "})",
                             R"({"action":"search","query":"x","scope":"galaxy"})",
                             R"({"action":"search","query":"x","max_results":0})",
                             R"({"action":"search","query":"x","session_id":7})",
                             R"({"action":"read"})"}) {
        INFO(args);
        CHECK_THAT(tool.execute(args, context), ContainsSubstring("error"));
    }
    CHECK_THAT(tool.get_definition().description, ContainsSubstring("search"));
}

TEST_CASE("Conversations are listed by when they ran, with the prompts that say what they were",
          "[session][search][conversation]") {
    History history;
    const auto project = history.dir.path / "payments";
    const auto other = history.dir.path / "billing";
    fs::create_directories(project);
    fs::create_directories(other);
    auto dated = [&](std::string id, const fs::path& dir, std::string created, std::string active) {
        auto data = history.session(std::move(id), dir, std::move(active));
        data.created_at = std::move(created);
        return data;
    };
    // Saved oldest-active first, so the listing's order is its own.
    history.conversation(dated("aaaaaaaa", project, "2026-09-01T09:00:00Z", "2026-09-01T10:00:00Z"), {
        message("user", "Design the retry policy for the payment client"),
        message("assistant", "Exponential backoff."),
    });
    std::vector<core::llm::Message> long_one{message("user", "Migrate the ledger to the new schema")};
    for (int i = 1; i <= 9; ++i) {
        long_one.push_back(message("assistant", "Done."));
        long_one.push_back(message("user", i % 2 ? std::format("Now handle ledger step number {}", i)
                                                  : std::string("go ahead")));
    }
    history.conversation(dated("bbbbbbbb", project, "2026-09-02T09:00:00Z", "2026-09-04T18:00:00Z"),
                         long_one);
    history.conversation(dated("cccccccc", project, "2026-09-03T09:00:00Z", "2026-09-03T11:00:00Z"), {
        message("user", "Fix logging"),
    });
    history.conversation(dated("dddddddd", other, "2026-09-05T09:00:00Z", "2026-09-05T10:00:00Z"), {
        message("user", "Billing work in another project"),
    });
    history.conversation(dated("eeeeeeee", project, "2026-09-06T09:00:00Z", "2026-09-06T09:00:00Z"), {});

    const core::session::SessionSearch search(history.store);
    const auto listed = search.list({.project_dir = project.string(), .current_session_id = "cccccccc"});
    std::vector<std::string> ids;
    for (const auto& listing : listed) ids.push_back(listing.session_id);
    // Most recently active first; another project's and an empty one are left out.
    CHECK(ids == std::vector<std::string>{"bbbbbbbb", "cccccccc", "aaaaaaaa"});
    CHECK(listed[1].current);
    CHECK_FALSE(listed[0].current);
    // An opening prompt is shown however short.
    REQUIRE(listed[1].shown.size() == 1);
    CHECK(listed[1].shown.front().text == "Fix logging");

    // The opening prompt and the latest substantial ones, each opening the
    // conversation where it was asked.
    const auto& migration = listed[0];
    CHECK(migration.prompts == 10);
    CHECK(migration.messages == 19);
    std::vector<std::string> shown;
    for (const auto& prompt : migration.shown) shown.push_back(prompt.text);
    CHECK(shown == std::vector<std::string>{"Migrate the ledger to the new schema",
                                            "Now handle ledger step number 3",
                                            "Now handle ledger step number 5",
                                            "Now handle ledger step number 7",
                                            "Now handle ledger step number 9"});
    CHECK(migration.shown.front().message == 1);
    CHECK(migration.shown.back().message == 19);

    // A date window: active on or after `since`, started on or before `until`.
    const auto window = search.list({.project_dir = project.string(), .since = "2026-09-03",
                                     .until = "2026-09-03"});
    ids.clear();
    for (const auto& listing : window) ids.push_back(listing.session_id);
    CHECK(ids == std::vector<std::string>{"bbbbbbbb", "cccccccc"});
    CHECK(search.list({.project_dir = project.string(), .limit = 1}).size() == 1);
    CHECK(search.list({}).size() == 4);

    core::tools::ConversationTool tool(history.store);
    const auto context = core::context::make_session_context(
        core::workspace::WorkspaceSnapshot{.primary = project}, core::context::SessionTransport::cli,
        "11111111");
    const auto result = tool.execute(R"({"action":"list","since":"2026-09-02","max_results":5})", context);
    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    REQUIRE(parser.parse(result).get(doc) == simdjson::SUCCESS);
    simdjson::dom::array conversations;
    REQUIRE(doc["conversations"].get(conversations) == simdjson::SUCCESS);
    REQUIRE(conversations.size() == 2);
    CHECK(std::string_view(conversations.at(0)["session_id"]) == "bbbbbbbb");
    CHECK(int64_t(conversations.at(0)["prompts"]) == 10);
    CHECK(std::string_view(conversations.at(0)["shown_prompts"].at(0)["text"])
          == "Migrate the ledger to the new schema");
    for (const auto* args : {R"({"action":"list","since":"yesterday"})",
                             R"({"action":"list","until":"2026-9-3"})",
                             R"({"action":"list","max_results":0})",
                             R"({"action":"list","scope":"galaxy"})"}) {
        INFO(args);
        CHECK_THAT(tool.execute(args, context), ContainsSubstring("error"));
    }
    // "All of them" is answered with as many as a listing holds, not refused.
    CHECK_THAT(tool.execute(R"({"action":"list","max_results":100})", context),
               !ContainsSubstring("error"));
    CHECK_THAT(tool.execute(R"({"action":"search","query":""})", context),
               ContainsSubstring("action list"));
}

TEST_CASE("BM25 snippets show the matching part of a long text", "[session][search][relevance]") {
    std::string text;
    for (int i = 0; i < 60; ++i) text += "café filler words 😀 ";
    text += "the Kestrel queue handles retries";
    for (int i = 0; i < 60; ++i) text += " more filler è";
    const core::utils::Bm25Query query("kestrel RETRIES");
    const auto snippet = query.snippet(text, 120);
    CHECK_THAT(snippet, ContainsSubstring("Kestrel queue handles retries"));
    CHECK_THAT(snippet, StartsWith("…"));
    CHECK(snippet.ends_with("…"));
    CHECK(snippet.size() <= 120 + 2 * std::string_view("…").size());
    CHECK(simdjson::validate_utf8(snippet.data(), snippet.size()));

    CHECK(query.snippet("short text", 120) == "short text");
    CHECK(query.snippet("no match here", 5) == "no ma…");
    const std::vector<std::string_view> documents{"kestrel", "nothing", "retries retries kestrel"};
    const auto scores = query.score(documents);
    CHECK(scores[1] == 0.0);
    CHECK(scores[2] > scores[0]);
    CHECK(core::utils::Bm25Query(" ,. ").empty());
}

TEST_CASE("Replay crosses large plain and compressed records and drops torn tails",
          "[session][search][journal]") {
    History history;
    const std::string id = "bbbbbbbb";
    std::string large(240000, 'a');
    std::mt19937 rng(43);
    for (auto& ch : large) ch = static_cast<char>('a' + rng() % 26);
    history.record(id, message("assistant", large));
    history.record(id, message("assistant", "end"));
    REQUIRE(fs::file_size(history.journal.path_for(id)) > 131072);
    {
        std::ofstream legacy(history.journal.legacy_path_for(id));
        legacy << R"({"actor":"agent","event":"message","data":{"role":"user","content":")"
               << large << "\"}}\n"
               << R"({"actor":"agent","event":"message","data":{"role":"user","content":"torn"}})";
    }
    const auto restored = core::session::with_recorded_history(
        history.session(id, history.dir.path, "2026-09-01T10:00:00Z"), history.journal);
    REQUIRE(restored.messages.size() == 3);
    CHECK(restored.messages.front().role == "user");
    CHECK(restored.messages.front().content == large);
    CHECK(restored.messages[1].content == large);
    CHECK(restored.messages.back().content == "end");
}

TEST_CASE("Search can recover ranked snippets without a writable index", "[session][search]") {
    History history;
    history.conversation(history.session("aaaaaaaa", history.dir.path, "2026-09-01T10:00:00Z"),
                         {message("user", "quartz"), message("assistant", "quartz quartz")});
    history.conversation(history.session("bbbbbbbb", history.dir.path, "2026-09-02T10:00:00Z"),
                         {message("user", "a longer quartz discussion with more words")});
    const auto index = core::session::SessionStore::search_index_path(history.store.sessions_dir(), "aaaaaaaa");
    // A regular file in place of the directory works even when tested as root.
    std::ofstream(index.parent_path()) << "blocked";
    REQUIRE(fs::is_regular_file(index.parent_path()));
    const auto hits = core::session::SessionSearch(history.store).search({.query = "quartz"});
    REQUIRE(hits.size() == 3);
    CHECK(hits[0].session_id == "aaaaaaaa");
    CHECK(hits[0].message == 2);
    CHECK_THAT(hits[0].snippet, ContainsSubstring("quartz quartz"));
    CHECK(hits[2].session_id == "bbbbbbbb");
}
