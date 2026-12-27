#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "core/context/SessionContext.hpp"
#include "core/memory/MemorySystem.hpp"
#include "core/memory/UserInsights.hpp"
#include "core/session/ExecutionJournal.hpp"
#include "core/session/SessionHistory.hpp"
#include "core/session/SessionEmbeddings.hpp"
#include "core/session/SessionSearch.hpp"
#include "core/session/SessionStore.hpp"
#include "core/session/SessionTranscriptReader.hpp"
#include "core/tools/ConversationTool.hpp"
#include "core/tools/MemoryTool.hpp"
#include "core/utils/DetachedWorkTracker.hpp"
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
    REQUIRE(hits.front().exchange.size() == 2);
    CHECK(hits.front().exchange.front().message == 1);
    CHECK(hits.front().exchange.back().message == 3);
    CHECK(search.search({.query = "Compacted"}).at(0).exchange.empty());
    const auto exact = search.scan("aaaaaaaa", "Kestrel");
    REQUIRE(exact);
    REQUIRE(exact->matches.size() == 1);
    CHECK(exact->matches.front().message == 2);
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

TEST_CASE("Matching calls share an exchange without repeating hits or quoting hidden context",
          "[session][search][conversation]") {
    History history;
    auto call = message("assistant", "");
    call.tool_calls.push_back({.id = "a", .function = {.name = "read", .arguments = R"({"path":"nebula"})"}});
    auto hidden = message("user", "hidden");
    hidden.synthetic = true;
    history.conversation(history.session("aaaa1111", history.dir.path, "2026-09-10T10:00:00Z"), {
        message("user", "Choose a protocol"), call, message("tool", "hidden"), hidden,
        message("assistant", "Checking nebula"), message("assistant", "I suggest UDP."),
        message("user", "Use TCP instead."), message("assistant", "Done.")
    });
    const core::session::SessionSearch search(history.store);
    const auto hits = search.search({.query = "nebula"});
    REQUIRE(hits.size() == 2);
    const auto& exchange = hits.front().exchange;
    REQUIRE(exchange.size() == 3);
    CHECK(exchange[0].message == 1);
    CHECK(exchange[0].part == "prompt");
    CHECK(exchange[1].message == 4);
    CHECK(exchange[1].part == "last_reply");
    CHECK_THAT(exchange[1].snippet, ContainsSubstring("UDP"));
    CHECK(exchange[2].message == 5);
    CHECK(exchange[2].part == "next_prompt");
    CHECK_THAT(exchange[2].snippet, ContainsSubstring("TCP"));
    CHECK(hits.back().exchange.empty());
    CHECK(search.search({.query = "hidden"}).empty());
    // The correction is a hit in its own right.
    const auto overlap = search.search({.query = "nebula TCP", .session_id = "aaaa1111"});
    REQUIRE(overlap.size() == 3);
    for (const auto& hit : overlap) {
        for (const auto& part : hit.exchange) {
            CHECK(std::ranges::none_of(overlap, [&](const auto& h) { return h.message == part.message; }));
        }
    }
}

TEST_CASE("Exchange context spends only unused snippet space and tolerates unfinished turns",
          "[session][search]") {
    History history;
    const auto data = history.session("aaaa1111", history.dir.path, "2026-09-10T10:00:00Z");
    history.conversation(data, {message("user", "Inspect quartz")});
    const core::session::SessionSearch search(history.store);
    CHECK(search.search({.query = "quartz"}).at(0).exchange.empty());
    history.record(data.session_id, message("assistant", std::string(2000, 'x')));
    const auto hits = search.search({.query = "quartz", .limit = 1});
    REQUIRE(hits.size() == 1);
    REQUIRE(hits[0].exchange.size() == 1);
    CHECK(hits[0].snippet.size() + hits[0].exchange[0].snippet.size() <= 1200);
    CHECK(hits[0].exchange[0].snippet.ends_with("…"));
}

TEST_CASE("Long search hits keep their rank and the UTF-8 snippet budget",
          "[session][search]") {
    History history;
    std::string padding;
    for (int i = 0; i < 500; ++i) padding += "東京";
    std::vector<core::llm::Message> messages;
    for (int i = 0; i < 10; ++i) {
        messages.push_back(message("user", "Which database?"));
        messages.push_back(message("assistant", padding + " quartz " + padding));
    }
    history.conversation(history.session("aaaa1111", history.dir.path, "2026-09-10T10:00:00Z"), messages);
    const core::session::SessionSearch search(history.store);
    const auto hits = search.search({.query = "quartz", .session_id = "aaaa1111", .limit = 8});
    REQUIRE(hits.size() == 8);
    std::size_t bytes = 0;
    for (std::size_t i = 0; i < hits.size(); ++i) {
        CHECK(hits[i].message == (i + 1) * 2);
        CHECK_THAT(hits[i].snippet, ContainsSubstring("quartz"));
        CHECK(simdjson::validate_utf8(hits[i].snippet));
        bytes += hits[i].snippet.size();
        for (const auto& part : hits[i].exchange) bytes += part.snippet.size();
    }
    CHECK(bytes <= 5600);
}

TEST_CASE("Literal scans keep punctuation, case, message order and whitespace across pages",
          "[session][search][conversation]") {
    History history;
    const auto project = history.dir.path;
    auto data = history.session("aaaa1111", project, "2026-09-10T10:00:00Z");
    data.context_summary = "a::B";
    history.conversation(data, {message("user", "A::B a::b a B"), message("assistant", "a::B a::B"),
        message("tool", "a::B"), message("user", "a  B"),
        message("assistant", "é" + std::string(99, 'x') + "a::B\n")});
    const core::session::SessionSearch search(history.store);
    const auto scan = search.scan("AAAA1111", "a::B", 1, 1);
    REQUIRE(scan);
    REQUIRE(scan->matches.size() == 1);
    CHECK(scan->matches[0].message == 2);
    CHECK(scan->next_from == 4);
    CHECK(search.scan("aaaa1111", "a  B")->matches.at(0).message == 3);
    CHECK(search.scan("aaaa1111", "missing")->matches.empty());
    CHECK_FALSE(search.scan("11111111", "missing"));
    CHECK_FALSE(search.scan("aaaa1111", ""));
    CHECK_FALSE(search.scan("aaaa1111", "a::B", 5));
    CHECK_FALSE(search.scan("aaaa1111", std::string(401, 'a')));
    core::tools::ConversationTool tool(history.store);
    const auto context = core::context::make_session_context(
        core::workspace::WorkspaceSnapshot{.primary = project}, core::context::SessionTransport::cli, "11111111");
    const auto page = tool.execute(
        R"({"action":"scan","session_id":"aaaa1111","query":"a::B","from":4})", context);
    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    REQUIRE(parser.parse(page).get(doc) == simdjson::SUCCESS);
    REQUIRE(bool(doc["complete"]));
    CHECK(int64_t(doc["matches"].at(0)["message"]) == 4);
    CHECK(std::string_view(doc["matches"].at(0)["snippet"]).starts_with("é"));
    CHECK_THAT(tool.execute(R"({"action":"scan","session_id":"aaaa1111","query":"a","from":-1})",
                            context), ContainsSubstring("error"));
}

TEST_CASE("Memory citations resolve in the numbered transcript and follow revisions",
          "[memory][provenance][search]") {
    History history;
    const auto project = history.dir.path;
    history.conversation(history.session("aaaa1111", project, "2026-09-10T10:00:00Z"),
                         {message("user", "Keep five."), message("assistant", "Five."),
                          message("user", "Actually, use four.")});
    core::memory::MemoryStore store(project / "memory.json");
    core::tools::MemoryTool tool(store, history.store);
    const auto context = core::context::make_session_context(
        core::workspace::WorkspaceSnapshot{.primary = project}, core::context::SessionTransport::cli, "aaaa1111");
    for (const auto* invalid : {"0", "-1", "4", "1.5", "true"}) {
        const auto result = tool.execute(std::format(
            R"({{"action":"remember","content":"Bad","origin_message":{}}})", invalid), context);
        CHECK_THAT(result, ContainsSubstring("invalid_origin"));
    }
    REQUIRE(store.load().entries.empty());
    CHECK_THAT(tool.execute(R"({"action":"remember","content":"Five","origin_message":1})", context),
               ContainsSubstring(R"("ok":true)"));
    CHECK_THAT(tool.execute(
        R"({"action":"update","id":"m1","expected_content":"Five","content":"Four","origin_message":3})",
        context), ContainsSubstring(R"("ok":true)"));
    const auto saved = store.for_context(context).load();
    REQUIRE(saved.entries.size() == 2);
    CHECK(saved.entries.front().origin_message == 1);
    CHECK(saved.entries.back().origin_message == 3);
    CHECK_THAT(tool.execute(R"({"action":"list"})", context), ContainsSubstring(R"("origin_message":3)"));
    CHECK_THAT(core::memory::build_memory_prompt_block(saved, 24, false),
               ContainsSubstring("from #aaaa1111 message 3"));
}

TEST_CASE("Optional local embeddings find paraphrases without changing scope or literal search",
          "[session][search][semantic]") {
    History history;
    const auto project = history.dir.path / "app";
    fs::create_directories(project);
    history.conversation(history.session("aaaa1111", project, "2026-09-10T10:00:00Z"),
                         {message("user", "automobile"), message("assistant", "vehicles")});
    history.conversation(history.session("bbbb1111", history.dir.path, "2026-09-11T10:00:00Z"),
                         {message("user", "car")});
    const auto file = history.dir.path / "test.vec";
    std::ofstream(file) << "4 2\ncar 1 0\nautomobile 0.9 0.1\ncoffee -1 0\nvehicles 1 0.2\n";
    const auto model = core::session::SessionEmbeddings::load(file);
    REQUIRE(model);
    const core::session::SessionSearch search(history.store);
    const auto root = project.string();
    core::session::SessionSearchRequest request{.query = "CAR", .project_dir = root};
    CHECK(search.search(request).empty());
    request.embeddings = &*model;
    const auto hits = search.search(request);
    REQUIRE(hits.size() == 2);
    CHECK(hits.front().session_id == "aaaa1111");
    CHECK(hits.front().semantic);
    CHECK(hits.front().message == 1);
    CHECK(search.scan("aaaa1111", "car")->matches.empty());
    request.query = "coffee";
    CHECK(search.search(request).empty());
    request.query = "vehicles";
    const auto exact = search.search(request);
    REQUIRE(exact.size() == 1);  // the other message already appears in the exchange
    CHECK(exact.front().message == 2);
    CHECK_FALSE(exact.front().semantic);
    request.project_dir = {};
    request.query = "car";
    const auto mixed = search.search(request);
    REQUIRE(mixed.size() == 3);
    CHECK(mixed.front().session_id == "bbbb1111");
    CHECK_FALSE(mixed.front().semantic);
    CHECK(mixed.back().semantic);
    request.limit = 1;
    const auto full = search.search(request);
    REQUIRE(full.size() == 1);
    CHECK(full.front().session_id == "bbbb1111");
    CHECK_FALSE(full.front().semantic);
    request.project_dir = root;
    request.query = "unrecognized";
    CHECK(search.search(request).empty());
    request.query = "assistant";  // lexical only
    CHECK(search.search(request).at(0).message == 2);
}

TEST_CASE("Unreadable or malformed word vector models fail as a whole", "[session][search][semantic]") {
    TempDir dir("filo_vectors");
    const auto file = dir.path / "bad.vec";
    CHECK_FALSE(core::session::SessionEmbeddings::load(file));
    for (const auto* bytes : {"", "1 0\nx\n", "200000000 100\nx 1 0\n",
                              "2 2\nx 1 0\n", "1 2\nx nan 0\n", "1 2\nx inf 0\n",
                              "1 2\nx 0 0\n", "1 2\nx 1 1 2\n", "1 1\nx 1\ny 1\n"}) {
        CAPTURE(bytes);
        std::ofstream(file) << bytes;
        CHECK_FALSE(core::session::SessionEmbeddings::load(file));
    }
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
    CHECK(int64_t(hits.at(0)["exchange"].at(0)["message"]) == 1);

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

TEST_CASE("Insight discovery reads the newest distinct files without a catalogue", "[insights]") {
    History history;
    const auto dir = history.store.sessions_dir();
    const core::session::SessionSearch search(history.store);
    CHECK(search.recent_files(10).empty());
    fs::create_directories(dir);
    const auto now = fs::file_time_type::clock::now();
    for (int i = 0; i < 300; ++i) {
        const auto path = dir / std::format("session-20260901-090000-{:08x}.filo", i);
        std::ofstream(path) << "metadata only";
        fs::last_write_time(path, now - std::chrono::seconds(i));
    }
    const auto legacy = dir / "session-20260901-090000-00000000.json";
    std::ofstream(legacy) << "{}";
    fs::last_write_time(legacy, now - std::chrono::hours(1));
    std::ofstream(legacy.string() + ".log") << "later amendment";
    fs::last_write_time(legacy.string() + ".log", now + std::chrono::seconds(1));
    CHECK(search.recent_files(0).empty());
    const auto recent = search.recent_files(256);
    REQUIRE(recent.size() == 256);
    CHECK(recent.front() == legacy);
    CHECK(recent.back().filename() == "session-20260901-090000-000000ff.filo");
    CHECK_FALSE(fs::exists(dir / ".catalog-cache"));
}

TEST_CASE("A separate prohibition doesn't cancel positive evidence", "[insights]") {
    using namespace core::session;
    ConversationSignals conversation{"aaaaaaaa", {}};
    observe_preferences(conversation, "Do not add tests.", 1);
    observe_preferences(conversation, "Add tests and don't commit. Keep it simple, but do not push.", 2);
    REQUIRE(conversation.signals.size() == 2);
    for (const auto& signal : conversation.signals) {
        CHECK_FALSE(signal.opposed);
        CHECK(signal.message == 2);
    }
    observe_preferences(conversation, "Add tests but do not add tests.", 3);
    CHECK(conversation.signals.front().opposed);
}

TEST_CASE("A regression check and a later commit style are independent observations", "[insights]") {
    core::session::ConversationSignals conversation{"aaaaaaaa", {}};
    core::session::observe_preferences(conversation,
        "Verify we did not regress anything then single line commit message and push.", 1);
    REQUIRE(conversation.signals.size() == 2);
    CHECK(conversation.signals[0].id == "regressions");
    CHECK_FALSE(conversation.signals[0].opposed);
    CHECK(conversation.signals[1].id == "commit-style");
    CHECK_FALSE(conversation.signals[1].opposed);
    core::session::observe_preferences(conversation,
        "Do not add tests then use a single line commit message.", 2);
    REQUIRE(conversation.signals.size() == 3);
    CHECK(conversation.signals[2].opposed);
    CHECK_FALSE(conversation.signals[1].opposed);
}

TEST_CASE("Ambiguous double negatives do not retire an established preference", "[insights]") {
    using namespace core::session;
    ConversationSignals conversation{"aaaaaaaa", {}};
    observe_preferences(conversation, "Don’t forget to add tests and don’t commit.", 1);
    observe_preferences(conversation, "Do not skip tests. Never skip regression tests.", 2);
    observe_preferences(conversation, "Don't break backward compatibility.", 3);
    observe_preferences(conversation, "Do not use a multi-line commit message.", 4);
    REQUIRE(conversation.signals.size() == 1);
    CHECK(conversation.signals.front().id == "tests");
    CHECK(conversation.signals.front().message == 1);
    CHECK_FALSE(conversation.signals.front().opposed);
    observe_preferences(conversation, "Skip tests.", 5);
    CHECK(conversation.signals.front().opposed);
}

TEST_CASE("Insights learn ordered checks, not mere co-occurrence", "[insights]") {
    using namespace core::session;
    std::vector<ConversationSignals> history;
    for (auto text : {"Run the tests, then push.", "Before pushing, run unit tests.",
                      "Please run the test suite before you push."}) {
        auto& conversation = history.emplace_back(ConversationSignals{std::to_string(history.size()), {}});
        observe_preferences(conversation, text, 1);
        observe_preferences(conversation, text, 2);
    }
    const auto items = recurring_preferences(history);
    REQUIRE(items.size() == 1);
    CHECK(items.front().id == "before-push-test-run");
    CHECK(items.front().conversations == 3);
    CHECK(items.front().message == 2);
    CHECK(known_preference(items.front().id));
    CHECK_FALSE(known_preference("before-push-arbitrary"));
    CHECK(recurring_preferences(std::span(history).first(2)).empty());

    observe_preferences(history.front(), "Skip the tests before committing.", 3);
    REQUIRE(recurring_preferences(history).size() == 1);
    observe_preferences(history.front(), "Do not run tests before pushing.", 4);
    CHECK(recurring_preferences(history).empty());
    observe_preferences(history.front(), "Before pushing run tests.", 5);
    CHECK(recurring_preferences(history).size() == 1);

    for (auto text : {"Commit then run tests.", "Run tests. Then commit.", "Run tests then don't commit.",
                      "If I run tests then commit the code.", "Run tests then commit message.",
                      "Example: run tests then commit.", "Run tests then commit to private@example.org.",
                      "He wrote “run tests then commit”.", "Don't skip the tests before committing.",
                      "Run tests after committing.", "Run tests before deploying."}) {
        CAPTURE(text);
        ConversationSignals conversation{"aaaaaaaa", {}};
        observe_preferences(conversation, text, 1);
        CHECK(conversation.signals.empty());
    }
}

TEST_CASE("Workflow checks match the requested milestone and respect prohibitions", "[insights]") {
    using namespace core::session;
    std::vector<ConversationSignals> history;
    for (const auto* id : {"a", "b", "c"}) {
        auto& conversation = history.emplace_back(ConversationSignals{id, {}});
        observe_preferences(conversation, "Run benchmarks then push.", 1);
        observe_preferences(conversation, "Verify the build before opening a PR.", 2);
        observe_preferences(conversation, "Before finishing, check compatibility.", 3);
    }
    const auto items = recurring_preferences(history);
    REQUIRE(items.size() == 3);
    const auto hints = WorkflowHints::build(items, "", 640);
    CHECK_THAT(hints.for_turn("Push."), ContainsSubstring("performance"));
    CHECK_THAT(hints.for_turn("Open a pull request."), ContainsSubstring("build"));
    CHECK_THAT(hints.for_turn("Finish."), ContainsSubstring("compatibility"));
    CHECK(hints.for_turn("Don't commit or push.").empty());
    CHECK(hints.for_turn("Do not open a PR.").empty());
    CHECK(hints.for_turn("Don't finish yet.").empty());
    CHECK(hints.for_turn("Explain push notifications.").empty());
    CHECK(hints.for_turn("Push, open a PR and finish.").size() == hints.bytes());
}

TEST_CASE("Workflow checks share one bounded line but can be hidden individually", "[memory][insights]") {
    History history;
    const auto store = history.dir.path / "memory.json";
    for (const auto* id : {"aaaaaaaa", "bbbbbbbb", "cccccccc"}) {
        auto data = history.session(id, history.dir.path, "2026-09-01T10:00:00Z");
        data.memory.emplace().store = store.string();
        history.conversation(data, {message("user", "Review the diff and run tests then commit.")});
    }
    core::memory::UserInsights insights(history.store, store);
    insights.refresh();
    const auto projection = insights.card({}, 640);
    const auto card = projection.workflows.for_turn("Please commit.");
    CHECK_THAT(card, ContainsSubstring("Before a requested commit, favor checking the diff for defects, test results."));
    const std::vector<std::string> hidden{"before-commit-review"};
    CHECK(projection.general.empty());
    CHECK(projection.bytes == card.size());
    CHECK(projection.workflows.for_turn("Before committing, summarize the diff.") == card);
    CHECK(projection.workflows.for_turn("Explain the commit history.").empty());
    CHECK(projection.workflows.for_turn("Do not commit.").empty());
    CHECK(projection.workflows.for_turn("Push the branch.").empty());
    const auto shorter = insights.card(hidden, 640).workflows.for_turn("Commit.");
    CHECK_THAT(shorter, ContainsSubstring("Before a requested commit, favor checking test results."));
    CHECK_FALSE(shorter.contains("defects"));
    CHECK(insights.card({}, shorter.size()).workflows.for_turn("Commit.") == shorter);
    CHECK(insights.card({}, shorter.size() - 1).workflows.empty());
    CHECK_THAT(insights.audit(hidden), ContainsSubstring("before-commit-review · hidden"));
    CHECK_THAT(insights.audit(hidden), ContainsSubstring("before-commit-test-run · 3 conversations"));
}

TEST_CASE("Insights count independent evidence and never quote arbitrary input", "[insights]") {
    using namespace core::session;
    std::vector<ConversationSignals> history;
    for (const auto* id : {"a", "b", "c"}) {
        auto& conversation = history.emplace_back(ConversationSignals{id, {}});
        observe_preferences(conversation, "Keep in mind SOLID and DRY principles then commit and push.", 1);
        observe_preferences(conversation, "Use SOLID and DRY for private@example.org.", 2);
        observe_preferences(conversation, "Ok, commit and push.", 3);
        observe_preferences(conversation, "Imagine you are an expert.", 4);
        observe_preferences(conversation, "[Fork assignment]\nAdd tests.", 5);
        observe_preferences(conversation, "Make sure we do not regress anything!", 6);
        observe_preferences(conversation, "Do a single-line commit then push.", 7);
    }
    const auto items = recurring_preferences(history);
    REQUIRE(items.size() == 4);
    CHECK(items[3].id == "before-commit-design");
    CHECK(items[0].id == "design");
    CHECK(items[0].message == 1);
    CHECK(items[1].id == "regressions");
    CHECK(items[2].id == "commit-style");
    for (const auto& item : items) {
        CHECK(item.conversations == 3);
        CHECK_FALSE(item.text.contains("push"));
        CHECK_FALSE(item.text.contains("private"));
    }
    observe_preferences(history.front(), "Do not use SOLID and DRY here.", 8);
    CHECK(recurring_preferences(history).size() == 2);
    history.pop_back();
    CHECK(recurring_preferences(history).empty());
}

TEST_CASE("New evidence can replace a retired preference", "[insights]") {
    using namespace core::session;
    std::vector<ConversationSignals> history;
    for (const auto* prompt : {"Add tests please.", "Please write unit tests.", "Add a test.",
                               "No need to add tests.", "Add tests.", "Add tests.", "Add tests."}) {
        auto& conversation = history.emplace_back(ConversationSignals{std::to_string(history.size()), {}});
        observe_preferences(conversation, prompt, 1);
    }
    const auto requests = recurring_preferences(history);
    REQUIRE(requests.size() == 1);
    CHECK(requests.front().id == "tests");
    CHECK(requests.front().conversations == 3);
    CHECK(recurring_preferences(std::span(history).subspan(1)).empty());
}

TEST_CASE("Only eligible conversations in this store count, and deletion withdraws evidence",
          "[memory][insights]") {
    History history;
    const auto store = history.dir.path / "memory.json";
    const auto other = history.dir.path / "other.json";
    for (const auto* id : {"aaaaaaaa", "bbbbbbbb", "cccccccc", "dddddddd", "eeeeeeee",
                           "ffffffff", "11111111", "22222222", "33333333"}) {
        auto data = history.session(id, history.dir.path, "2026-09-01T10:00:00Z");
        data.memory.emplace().store = store.string();
        switch (id[0]) {
        case 'd': data.memory->store = other.string(); break;
        case 'e': data.memory->policy.generate_memories = false; break;
        case 'f': data.memory->store = "off"; break;
        case '1': data.memory.reset(); break;
        case '2': data.memory->policy.use_memories = false; break;
        case '3': data.forks.origin.emplace().parent_id = "aaaaaaaa"; break;
        }
        history.conversation(data, {message("user", "Please add unit tests.")});
    }
    core::memory::UserInsights insights(history.store, store);
    insights.refresh();
    auto requests = insights.requests();
    REQUIRE(requests.size() == 1);
    CHECK(requests.front().conversations == 3);
    CHECK_THAT(insights.audit({}), ContainsSubstring("3 conversations"));
    core::memory::UserInsights isolated(history.store, other);
    isolated.refresh();
    CHECK(isolated.requests().empty());
    for (const auto& session : history.store.list()) {
        if (session.session_id == "aaaaaaaa") REQUIRE(fs::remove(session.path));
    }
    CHECK(insights.requests().empty());
}

TEST_CASE("Every prompt opens with insights derived from the conversations",
          "[memory][insights]") {
    History history;
    const auto project = history.dir.path / "payments";
    fs::create_directories(project);
    std::vector<core::llm::Message> opening;
    for (const auto* id : {"aaaaaaaa", "bbbbbbbb", "cccccccc"}) {
        opening.push_back(message("assistant", "Hello."));  // said at another place each time
        auto messages = opening;
        messages.push_back(message("user", "Make sure this is production ready."));
        messages.push_back(message("assistant", "Checked."));
        auto data = history.session(id, project, "2026-09-01T10:00:00Z");
        data.memory.emplace().store = (history.dir.path / "memory.json").string();
        history.conversation(data, messages);
    }
    const core::memory::MemoryStore store{history.dir.path / "memory.json"};
    const auto context = core::context::make_session_context(
        core::workspace::WorkspaceSnapshot{.primary = history.dir.path / "billing"},
        core::context::SessionTransport::cli, "11111111");

    const auto insights = std::make_shared<const core::memory::UserInsights>(history.store, store.path());
    const core::memory::MemorySystem system{store, nullptr, insights};
    core::tools::MemoryTool tool{store, history.store};
    insights->refresh();
    // Off until the user turns them on, which the store remembers.
    CHECK(system.semantic_prompt_block(context).find("[Insights]") == std::string::npos);
    CHECK_THAT(tool.execute(R"({"action":"insights"})", context), ContainsSubstring("Insights are off"));
    core::memory::MemorySettings settings;
    settings.insights = true;
    REQUIRE(store.save_settings(settings));
    const auto block = system.semantic_prompt_block(context);
    CHECK(block.starts_with("\n\n[Insights]\n"));
    CHECK_THAT(block, ContainsSubstring("For production code"));
    CHECK_THAT(block, ContainsSubstring("authorize nothing"));

    auto scoped = store.for_context(context);
    REQUIRE(scoped.remember("For invoices use the existing PDF template.", "project",
                            {"user-preference"}, "agent").ok);
    REQUIRE(scoped.remember("Project detail about quartz.", "project", {}, "agent").ok);
    REQUIRE(scoped.remember("Quartz parser implementation details.", "project", {}, "agent").ok);
    const auto projection = system.semantic_prompt_projection(context,
        core::memory::PromptProjection{.max_entries = 2, .relevance_query = "quartz"});
    REQUIRE(projection.recalled_entry_ids.size() == 2);
    CHECK(projection.recalled_entry_ids.back() == "m1");
    CHECK_THAT(projection.block, ContainsSubstring("User preference {m1"));
    CHECK_THAT(projection.block, ContainsSubstring("For invoices use the existing PDF template."));
    CHECK_THAT(projection.block, ContainsSubstring("tag user-preference"));
    const auto elsewhere = core::context::make_session_context(
        core::workspace::WorkspaceSnapshot{.primary = project},
        core::context::SessionTransport::cli, "33333333");
    CHECK_FALSE(system.semantic_prompt_block(elsewhere).contains("PDF template"));
    const auto card = insights->card({}, 640).general;
    REQUIRE_FALSE(card.empty());
    const auto constrained = system.semantic_prompt_projection(context,
        core::memory::PromptProjection{.max_block_chars = card.size() + 40, .relevance_query = "quartz"});
    CHECK(constrained.block.starts_with(card));
    CHECK(constrained.recalled_entry_ids.size() == 1);

    auto private_thread = context;
    private_thread.memory_policy.use_memories = false;
    CHECK(system.semantic_prompt_block(private_thread).empty());
    CHECK(core::memory::MemorySystem(store, nullptr).semantic_prompt_block(context)
              .find("[Insights]") == std::string::npos);

    // The same requests can be looked up, with where each was last said.
    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    REQUIRE(parser.parse(tool.execute(R"({"action":"insights"})", context)).get(doc)
            == simdjson::SUCCESS);
    CHECK(int64_t(doc["recurring_requests"].at(0)["conversations"]) == 3);
    CHECK_THAT(tool.execute(R"({"action":"insights"})", private_thread), ContainsSubstring("disabled"));

    settings.hidden_insights = {"readiness"};
    REQUIRE(store.save_settings(settings));
    CHECK(system.semantic_prompt_block(context).find("[Insights]") == std::string::npos);
    CHECK_THAT(tool.execute(R"({"action":"insights"})", context), ContainsSubstring("[]"));
    settings.hidden_insights.clear();
    REQUIRE(store.save_settings(settings));
    CHECK(system.semantic_prompt_block(context, {.max_block_chars = 32}).find("[Insights]") == std::string::npos);
    CHECK(system.semantic_prompt_block(context, {.max_entries = 0}).find("[Insights]") == std::string::npos);
}

TEST_CASE("Insights refresh by themselves in the background", "[memory][insights]") {
    History history;
    const auto store = history.dir.path / "memory.json";
    fs::create_directories(history.store.sessions_dir());
    const core::memory::UserInsights insights{history.store, store};
    CHECK(insights.requests().empty());
    REQUIRE(core::utils::DetachedWorkTracker::instance().wait_for_idle(std::chrono::seconds(10)));
    fs::path cache;
    for (const auto& file : fs::directory_iterator(history.store.sessions_dir())) {
        if (file.path().extension() == ".idx") cache = file.path();
    }
    REQUIRE_FALSE(cache.empty());
    for (const auto* id : {"aaaaaaaa", "bbbbbbbb", "cccccccc"}) {
        auto data = history.session(id, history.dir.path, "2026-09-01T10:00:00Z");
        data.memory.emplace().store = store.string();
        history.conversation(data, {message("user", "Please add unit tests.")});
    }
    fs::last_write_time(cache, fs::file_time_type::clock::now() - std::chrono::hours(24));
    CHECK(insights.requests().empty());
    REQUIRE(core::utils::DetachedWorkTracker::instance().wait_for_idle(std::chrono::seconds(10)));
    CHECK(insights.requests().size() == 1);
}
