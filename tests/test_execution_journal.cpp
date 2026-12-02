#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include "TestSessionContext.hpp"
#include "core/agent/Agent.hpp"
#include "core/session/ActiveSessionLease.hpp"
#include "core/session/ExecutionJournal.hpp"
#include "core/changes/TurnRecovery.hpp"
#include "core/utils/Base64.hpp"
#include "core/utils/Crypto.hpp"
#include "core/utils/InterprocessFile.hpp"
#include <simdjson.h>
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <future>
#include <thread>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {
struct JournalFixture {
    std::filesystem::path root;
    JournalFixture() {
        auto pattern = (std::filesystem::temp_directory_path() / "filo-journal-XXXXXX").string();
        auto* directory = ::mkdtemp(pattern.data());
        REQUIRE(directory);
        root = directory;
    }
    ~JournalFixture() { std::error_code ec; std::filesystem::remove_all(root, ec); }
    auto journal() const { return std::make_shared<core::session::ExecutionJournal>(root / "journals"); }
    auto context() const {
        return test_support::make_session_context({.primary = root, .enforce = true},
            core::context::SessionTransport::cli, "journal-test");
    }
};
std::vector<std::string> lines(const std::filesystem::path& file) {
    std::ifstream stream(file);
    std::vector<std::string> result;
    std::string line;
    while (std::getline(stream, line)) result.push_back(line);
    return result;
}
class LargeResultTool final : public core::tools::Tool {
public:
    core::tools::ToolDefinition get_definition() const override {
        return {.name = "journal_large_result", .description = "Return a large result.",
            .input_schema = R"({"type":"object","properties":{},"additionalProperties":false})",
            .annotations = {.read_only_hint = true}};
    }
    std::string execute(const std::string&, const core::context::SessionContext&) override {
        return R"({"output":")" + std::string(200'000, 'x') + "END_OF_FULL_RESULT\"}";
    }
};
class JournalProvider final : public core::llm::LLMProvider {
public:
    int calls = 0;
    void stream_response(const core::llm::ChatRequest&,
        std::function<void(const core::llm::StreamChunk&)> callback) override {
        set_last_usage(100, 20);
        if (calls++ == 0) {
            core::llm::StreamChunk chunk;
            chunk.tools = {core::llm::ToolCall{.index = 0, .id = "raw-call",
                .function = {.name = "journal_large_result", .arguments = "{}"}}};
            callback(chunk);
        } else callback(core::llm::StreamChunk::make_content("Finished."));
        auto final = core::llm::StreamChunk::make_final();
        final.stop_reason = calls == 1 ? "tool_use" : "end_turn";
        callback(final);
    }
    bool should_estimate_cost() const override { return false; }
};
}

TEST_CASE("Execution journal appends private ordered records and recovers a torn tail", "[journal]") {
    JournalFixture fixture;
    auto journal = fixture.journal();
    REQUIRE(journal->append("abc123", "agent", "", "message", R"({"content":"first\nmessage"})"));
    const auto path = journal->path_for("abc123");
    const auto original = core::utils::read_file(path).value();
    std::ofstream(path, std::ios::app) << R"({"broken":)";
    REQUIRE(journal->append("abc123", "child", "call-1", "clear", "{}"));
    auto records = lines(path);
    REQUIRE(records.size() == 2);
    CHECK(core::utils::read_file(path)->starts_with(original));
    simdjson::dom::parser parser;
    auto doc = parser.parse(records.back());
    CHECK(int64_t(doc["offset"]) == static_cast<int64_t>(original.size()));
    CHECK(std::string_view(doc["actor"]) == "child");
    CHECK(std::string_view(doc["parent_tool_call_id"]) == "call-1");
    struct stat status{};
    REQUIRE(::stat(path.c_str(), &status) == 0);
    CHECK((status.st_mode & 0777) == 0600);
    CHECK_FALSE(journal->append("../escape", "agent", "", "clear", "{}"));
    std::ofstream(fixture.root / "untouched") << "original";
    std::filesystem::create_symlink(fixture.root / "untouched", journal->path_for("symlink"));
    CHECK_FALSE(journal->append("symlink", "agent", "", "clear", "{}"));
    CHECK(core::utils::read_file(fixture.root / "untouched") == "original");
    std::filesystem::create_hard_link(fixture.root / "untouched", journal->path_for("hardlink"));
    CHECK_FALSE(journal->append("hardlink", "agent", "", "clear", "{}"));
    CHECK(core::utils::read_file(fixture.root / "untouched") == "original");
}

TEST_CASE("An execution journal held open follows the file another writer removed or replaced",
          "[journal]") {
    JournalFixture fixture;
    auto journal = fixture.journal();
    const auto other = fixture.journal();
    REQUIRE(journal->append("abc123", "agent", "", "clear", "{}"));
    const auto path = journal->path_for("abc123");

    REQUIRE(other->remove("abc123"));
    REQUIRE(journal->append("abc123", "agent", "", "message", R"({"n":1})"));
    REQUIRE(lines(path).size() == 1);  // Into the new file, not the unlinked one.

    const auto replacement = fixture.root / "replacement";
    std::ofstream(replacement) << R"({"replaced":true})" << '\n';
    std::filesystem::rename(replacement, path);
    REQUIRE(journal->append("abc123", "agent", "", "message", R"({"n":2})"));
    const auto records = lines(path);
    REQUIRE(records.size() == 2);
    CHECK(records.front() == R"({"replaced":true})");
    CHECK_THAT(records.back(), Catch::Matchers::ContainsSubstring(R"("data":{"n":2})"));

    // A copy appends through the same descriptor.
    const auto copy = *journal;
    REQUIRE(copy.append("abc123", "agent", "", "message", R"({"n":3})"));
    CHECK(lines(path).size() == 3);
}

TEST_CASE("Execution journal serializes concurrent writers without interleaving", "[journal]") {
    JournalFixture fixture;
    std::atomic<int> failures = 0;
    std::vector<std::thread> threads;
    for (int worker = 0; worker < 4; ++worker) {
        threads.emplace_back([&fixture, &failures, worker] {
            auto journal = fixture.journal(); // independent instances, same file
            for (int i = 0; i < 12; ++i)
                if (!journal->append("shared", std::to_string(worker), "", "message", R"({"content":"payload"})"))
                    ++failures;
        });
    }
    for (auto& thread : threads) thread.join();
    REQUIRE(failures == 0);
    auto records = lines(fixture.journal()->path_for("shared"));
    REQUIRE(records.size() == 48);
    int64_t expected_offset = 0;
    for (const auto& line : records) {
        simdjson::dom::parser parser;
        auto doc = parser.parse(line);
        CHECK(int64_t(doc["offset"]) == expected_offset);
        expected_offset += static_cast<int64_t>(line.size() + 1);
    }
}

TEST_CASE("Agent compaction rewind clear and resume never replace execution history", "[journal][agent]") {
    JournalFixture fixture;
    auto& tools = core::tools::ToolManager::get_instance();
    auto agent = std::make_shared<core::agent::Agent>(nullptr, tools, fixture.context(), fixture.root / "results");
    auto journal = fixture.journal();
    agent->set_execution_journal(journal);
    agent->append_history_message({.role = "user", .content = "original request"});
    agent->append_history_message({.role = "assistant", .content = "details discarded by compaction"});
    agent->compact_history("compact summary");
    const auto compacted = agent->get_history();
    REQUIRE(std::ranges::none_of(compacted, [](const auto& m) {
        return m.content == "details discarded by compaction";
    }));
    agent->append_history_message({.role = "user", .content = "rewound request"});
    agent->append_history_message({.role = "assistant", .content = "rewound answer"});
    agent->undo_last();
    agent->clear_history();
    agent->load_history(compacted, "compact summary", "BUILD");
    const auto before = core::utils::read_file(journal->path_for("journal-test")).value();
    agent.reset();
    agent = std::make_shared<core::agent::Agent>(nullptr, tools, fixture.context(), fixture.root / "results");
    agent->set_execution_journal(journal);
    agent->load_history(compacted, "compact summary", "BUILD");
    agent->append_history_message({.role = "user", .content = "after restart"});
    const auto full = core::utils::read_file(journal->path_for("journal-test")).value();
    CHECK(full.starts_with(before));
    for (const auto& expected : {"original request", "details discarded by compaction", "rewound request",
                                  "rewound answer", "compaction", "rewind", "clear", "resume", "after restart"})
        CHECK_THAT(full, Catch::Matchers::ContainsSubstring(expected));
    // The journal already holds the conversation, so resumes do not copy it.
    std::size_t copies = 0;
    for (auto at = full.find("original request"); at != std::string::npos; at = full.find("original request", at + 1))
        ++copies;
    CHECK(copies == 1);
    CHECK_THAT(full, Catch::Matchers::ContainsSubstring(R"("messages_in":"journal")"));
}

TEST_CASE("Setting the conversation aside journals markers, not copies", "[journal][agent]") {
    // A review swaps the conversation out and back once per group. Each swap
    // used to append a full snapshot, so a long review multiplied the journal.
    JournalFixture fixture;
    auto& tools = core::tools::ToolManager::get_instance();
    auto agent = std::make_shared<core::agent::Agent>(nullptr, tools, fixture.context(), fixture.root / "results");
    auto journal = fixture.journal();
    agent->set_execution_journal(journal);
    const std::string large = "LARGE_TRANSCRIPT_" + std::string(50'000, 'x');
    agent->append_history_message({.role = "user", .content = large});
    agent->append_history_message({.role = "assistant", .content = "answer"});
    const auto history = agent->get_history();
    using Load = core::agent::Agent::HistoryLoad;
    constexpr int kGroups = 5;
    for (int group = 0; group < kGroups; ++group) {
        agent->load_history({}, "", "BUILD", Load::Detach);
        CHECK(agent->get_history().empty());
        agent->load_history(history, "", "BUILD", Load::Reattach);
    }
    const auto restored = agent->get_history();
    REQUIRE(restored.size() == history.size());
    CHECK(restored.front().content == large);

    const auto events = lines(journal->path_for("journal-test"));
    const auto count = [&](std::string_view needle) {
        return std::ranges::count_if(events, [&](const std::string& line) {
            return line.find(needle) != std::string::npos;
        });
    };
    CHECK(count("LARGE_TRANSCRIPT_") == 1);
    CHECK(count(R"("event":"detach")") == kGroups);
    CHECK(count(R"("event":"reattach")") == kGroups);
    CHECK(count(R"("messages_before":2,"messages_after":0)") == kGroups);
    CHECK(count(R"("messages_before":0,"messages_after":2)") == kGroups);
    CHECK(count("resume_snapshot") == 0);
}

TEST_CASE("Agent journal keeps full tool output and usage before context compression", "[journal][agent]") {
    JournalFixture fixture;
    auto& tools = core::tools::ToolManager::get_instance();
    tools.register_tool(std::make_shared<LargeResultTool>());
    struct Unregister {
        core::tools::ToolManager& tools;
        ~Unregister() { (void)tools.unregister_tool("journal_large_result"); }
    } unregister{tools};
    auto provider = std::make_shared<JournalProvider>();
    auto agent = std::make_shared<core::agent::Agent>(provider, tools, fixture.context(), fixture.root / "results");
    auto journal = fixture.journal();
    agent->set_execution_journal(journal);
    agent->set_mode("BUILD");
    agent->set_auto_compact_threshold(0);
    std::promise<void> done;
    auto completion = done.get_future();
    agent->send_message("Run the tool", [](const std::string&) {},
        [](const std::string&, const std::string&) {}, [&] { done.set_value(); },
        {.allow_background_memory_review = false});
    REQUIRE(completion.wait_for(std::chrono::seconds(10)) == std::future_status::ready);
    const auto records = lines(journal->path_for("journal-test"));
    int raw_results = 0;
    int usages = 0;
    for (const auto& record : records) {
        simdjson::dom::parser parser;
        auto doc = parser.parse(record);
        const std::string_view event = doc["event"];
        if (event == "tool_result") {
            ++raw_results;
            const std::string_view content = doc["data"]["content"];
            CHECK(content.size() > 200'000);
            CHECK(content.ends_with("END_OF_FULL_RESULT\"}"));
        }
        if (event == "usage") {
            ++usages;
            CHECK(std::string_view(doc["data"]["stop_reason"]) == (usages == 1 ? "tool_use" : "end_turn"));
            CHECK_FALSE(bool(doc["data"]["incomplete_tool_call"]));
        }
    }
    CHECK(raw_results == 1);
    CHECK(usages == 2);
    // Every request records what it kept of the one before: the tool step
    // only appended, so it should have read the whole earlier prompt.
    std::vector<std::string> prefixes;
    for (const auto& record : records) {
        simdjson::dom::parser parser;
        auto doc = parser.parse(record);
        if (std::string_view(doc["event"]) == "request_prefix") {
            prefixes.push_back(simdjson::minify(doc["data"]));
        }
    }
    REQUIRE(prefixes.size() == 2);
    CHECK_THAT(prefixes[0], Catch::Matchers::ContainsSubstring(R"("first":true)"));
    simdjson::dom::parser parser;
    const auto second = parser.parse(prefixes[1]);
    CHECK(int64_t(second["kept_messages"]) == int64_t(second["previous_messages"]));
    CHECK(int64_t(second["messages"]) > int64_t(second["previous_messages"]));
    CHECK(simdjson::dom::array(second["changed"]).size() == 0);
    const auto history = agent->get_history();
    auto tool = std::ranges::find_if(history, [](const auto& m) { return m.role == "tool"; });
    REQUIRE(tool != history.end());
    CHECK(tool->content.size() < 200'000);
}

TEST_CASE("A request prefix record names what changed since the last request",
          "[journal][prompt-cache]") {
    using core::agent::describe_prefix_change;
    using core::agent::fingerprint;
    core::llm::ChatRequest request;
    request.model = "claude-opus-5-5";
    request.prompt_plan.append(core::context::ContextLayer{
        .kind = core::context::ContextLayerKind::ConversationState,
        .stability = core::context::PromptStability::Dynamic,
        .name = "conversation_state", .content = "PLAN_V1"});
    request.messages = {{.role = "system", .content = "rendered"},
                        {.role = "user", .content = "first"},
                        {.role = "assistant", .content = "answer"},
                        {.role = "user", .content = "second"}};
    const auto before = fingerprint(request);
    CHECK(before.messages.size() == 3);

    SECTION("a pure append keeps every message and changes nothing") {
        auto next = request;
        next.messages.push_back({.role = "assistant", .content = "more"});
        CHECK(describe_prefix_change(&before, fingerprint(next))
              == R"({"messages":4,"previous_messages":3,"kept_messages":3,"changed":[]})");
    }
    SECTION("a rewritten earlier message is located") {
        auto next = request;
        next.messages[2].content = "answer, shortened";
        CHECK(describe_prefix_change(&before, fingerprint(next))
              == R"({"messages":3,"previous_messages":3,"kept_messages":1,"changed":[]})");
    }
    SECTION("a changed system layer and tools are named") {
        auto next = request;
        auto plan = core::context::PromptPlan{};
        plan.append(core::context::ContextLayer{
            .kind = core::context::ContextLayerKind::ConversationState,
            .stability = core::context::PromptStability::Dynamic,
            .name = "conversation_state", .content = "PLAN_V2"});
        next.prompt_plan = plan;
        next.tools.push_back(core::llm::Tool{.function = {.name = "added_tool"}});
        next.effort = "high";
        CHECK(describe_prefix_change(&before, fingerprint(next))
              == R"({"messages":3,"previous_messages":3,"kept_messages":3,)"
                 R"("changed":["settings","tools","system:conversation_state"]})");
    }
    CHECK(describe_prefix_change(nullptr, before) == R"({"messages":3,"first":true})");
}

TEST_CASE("Deleting a saved session also deletes its execution journal", "[journal][session]") {
    JournalFixture fixture;
    core::session::SessionStore store(fixture.root);
    core::session::SessionData data;
    data.session_id = "abcd1234";
    data.created_at = core::session::SessionStore::now_iso8601();
    data.last_active_at = data.created_at;
    REQUIRE(store.save(data));
    auto journal = fixture.journal();
    REQUIRE(journal->append(data.session_id, "agent", "", "clear", "{}"));
    REQUIRE(store.remove(data.session_id));
    CHECK_FALSE(std::filesystem::exists(journal->path_for(data.session_id)));
    CHECK_FALSE(store.load_by_id(data.session_id));
}

TEST_CASE("Deleting a saved session leaves none of its files behind", "[journal][session]") {
    JournalFixture fixture;
    const auto sessions = fixture.root / "sessions";
    core::session::SessionStore store(sessions);
    core::session::SessionData data;
    data.session_id = "abcd1234";
    data.created_at = core::session::SessionStore::now_iso8601();
    data.last_active_at = data.created_at;
    REQUIRE(store.save(data));
    const auto session_file = store.compute_path(data);
    {
        auto lease = core::session::ActiveSessionLease::acquire(store, data);
        REQUIRE(lease);
    }
    core::session::ExecutionJournal journal(sessions / "journals");
    REQUIRE(journal.append(data.session_id, "agent", "", "clear", "{}"));
    const core::agent::ToolResultStore results(
        core::session::SessionStore::tool_results_dir(sessions));
    REQUIRE(results.store(data.session_id, "call-1", "output"));
    REQUIRE(results.store("other123", "call-1", "output"));
    const auto results_dir = core::session::SessionStore::tool_results_dir(sessions);
    REQUIRE(std::filesystem::exists(results_dir / data.session_id));
    REQUIRE(std::filesystem::exists(core::utils::lock_path_for(session_file)));
    REQUIRE(std::filesystem::exists(core::session::active_session_lease_path(session_file)));
    REQUIRE(std::filesystem::exists(core::utils::lock_path_for(journal.path_for(data.session_id))));

    REQUIRE(store.remove(data.session_id));
    CHECK_FALSE(std::filesystem::exists(session_file));
    CHECK_FALSE(std::filesystem::exists(results_dir / data.session_id));
    CHECK(std::filesystem::exists(results_dir / "other123"));  // Another session's stay.
    CHECK_FALSE(std::filesystem::exists(core::utils::lock_path_for(session_file)));
    CHECK_FALSE(std::filesystem::exists(core::session::active_session_lease_path(session_file)));
    CHECK_FALSE(std::filesystem::exists(journal.path_for(data.session_id)));
    CHECK_FALSE(std::filesystem::exists(core::utils::lock_path_for(journal.path_for(data.session_id))));
}

TEST_CASE("An open session cannot be deleted", "[journal][session]") {
    JournalFixture fixture;
    const auto sessions = fixture.root / "sessions";
    core::session::SessionStore store(sessions);
    core::session::SessionData data;
    data.session_id = "abcd1234";
    data.created_at = core::session::SessionStore::now_iso8601();
    REQUIRE(store.save(data));
    const core::agent::ToolResultStore results(
        core::session::SessionStore::tool_results_dir(sessions));
    REQUIRE(results.store(data.session_id, "call-1", "output"));
    auto lease = core::session::ActiveSessionLease::acquire(store, data);
    REQUIRE(lease);
    std::string error;
    CHECK_FALSE(store.remove(data.session_id, &error));
    CHECK_FALSE(error.empty());
    CHECK(std::filesystem::exists(store.compute_path(data)));
    CHECK(std::filesystem::exists(
        core::session::SessionStore::tool_results_dir(sessions) / data.session_id));
}

TEST_CASE("A session whose ID cannot name a journal can still be deleted", "[journal][session]") {
    // Session files predating journals may carry IDs the journal rejects
    // (here "old.v1"). They have no journal, so deletion must not depend on one.
    JournalFixture fixture;
    const auto file = fixture.root / "20240101-old.v1.json";
    REQUIRE(core::utils::atomic_write_file(file, "{}"));
    REQUIRE(fixture.journal()->path_for("old.v1").empty());
    core::session::SessionStore store(fixture.root);
    std::string error;
    CHECK(store.remove("old.v1", &error));
    CHECK(error.empty());
    CHECK_FALSE(std::filesystem::exists(file));
}

TEST_CASE("Execution journal coordinates separate processes", "[journal]") {
    JournalFixture fixture;
    std::vector<pid_t> children;
    for (int worker = 0; worker < 2; ++worker) {
        const auto child = ::fork();
        REQUIRE(child >= 0);
        if (child == 0) {
            auto journal = fixture.journal();
            for (int i = 0; i < 8; ++i)
                if (!journal->append("processes", std::to_string(worker), "", "clear", "{}"))
                    ::_exit(1);
            ::_exit(0);
        }
        children.push_back(child);
    }
    for (const auto child : children) {
        int status = 0;
        REQUIRE(::waitpid(child, &status, 0) == child);
        REQUIRE(WIFEXITED(status));
        CHECK(WEXITSTATUS(status) == 0);
    }
    CHECK(lines(fixture.journal()->path_for("processes")).size() == 16);
}

TEST_CASE("Resume surfaces durable file recovery and saving the session acknowledges it",
          "[journal][agent][recovery][resume]") {
    JournalFixture fixture;
    constexpr std::string_view id = "abcdef12";
    auto journal = fixture.journal();
    const auto root = core::changes::RecoveryStore::session_root(journal->path_for(id), id);
    const auto checkpoint = core::changes::RecoveryStore::new_directory(root);
    const auto file = fixture.root / "source.cpp";
    std::ofstream(file) << "original dirty contents\n";
    core::changes::TurnRecovery recovery(checkpoint, fixture.root);
    const std::vector<std::filesystem::path> paths{file};
    recovery.before(paths);
    std::ofstream(file) << "partial task\n";
    SECTION("The process stopped before recording tool completion") {}
    SECTION("The turn finished before the session snapshot was saved") {
        recovery.after(paths);
        recovery.finish();
    }
    auto agent = std::make_shared<core::agent::Agent>(nullptr,
        core::tools::ToolManager::get_instance(), fixture.context(), fixture.root / "results");
    agent->set_session_id(std::string(id));
    agent->set_execution_journal(journal);
    agent->load_history({{.role = "user", .content = "Fix the source"}}, {}, "BUILD");
    auto history = agent->get_history();
    const auto recovered = std::ranges::find_if(history, [](const auto& message) {
        return !message.turn_changes.recovery_path.empty();
    });
    REQUIRE(recovered != history.end());
    REQUIRE(recovered->turn_changes.files.size() == 1);
    CHECK(recovered->turn_changes.files.front().path == "source.cpp");
    CHECK(core::utils::read_file(file) == "partial task\n"); // Resume never replays or reverts a tool.
    core::session::SessionData data;
    data.session_id = id;
    data.created_at = core::session::SessionStore::now_iso8601();
    data.working_dir = fixture.root.string();
    data.messages = history;
    core::session::SessionStore store(fixture.root);
    REQUIRE(store.save(data));
    CHECK(std::filesystem::exists(checkpoint / "attached"));
    agent->load_history(data.messages, {}, "BUILD");
    CHECK(std::ranges::count_if(agent->get_history(), [](const auto& message) {
        return !message.turn_changes.recovery_path.empty();
    }) == 1);
    agent.reset();
    CHECK(store.remove(id));
    CHECK_FALSE(std::filesystem::exists(root));
}

namespace {
class SmallResultTool final : public core::tools::Tool {
public:
    core::tools::ToolDefinition get_definition() const override {
        return {.name = "journal_small_result", .description = "Return a small result.",
            .input_schema = R"({"type":"object","properties":{"q":{"type":"string"}},"additionalProperties":false})",
            .annotations = {.read_only_hint = true}};
    }
    std::string execute(const std::string&, const core::context::SessionContext&) override {
        return R"({"output":"SMALL_RESULT_TEXT"})";
    }
};
/// Each turn: one call to journal_small_result, then a reply.
class SmallToolProvider final : public core::llm::LLMProvider {
public:
    int calls = 0;
    void stream_response(const core::llm::ChatRequest&,
        std::function<void(const core::llm::StreamChunk&)> callback) override {
        set_last_usage(100, 20);
        const bool tool_step = calls++ % 2 == 0;
        if (tool_step) {
            core::llm::StreamChunk chunk;
            chunk.tools = {core::llm::ToolCall{.index = 0, .id = "small-call-" + std::to_string(calls),
                .function = {.name = "journal_small_result", .arguments = R"({"q":"UNIQUE_ARGUMENT_TEXT"})"}}};
            callback(chunk);
        } else callback(core::llm::StreamChunk::make_content("Finished."));
        auto final = core::llm::StreamChunk::make_final();
        final.stop_reason = tool_step ? "tool_use" : "end_turn";
        callback(final);
    }
    bool should_estimate_cost() const override { return false; }
};
}

TEST_CASE("The journal writes a tool's output and arguments once", "[journal][agent]") {
    JournalFixture fixture;
    auto& tools = core::tools::ToolManager::get_instance();
    tools.register_tool(std::make_shared<SmallResultTool>());
    struct Unregister {
        core::tools::ToolManager& tools;
        ~Unregister() { (void)tools.unregister_tool("journal_small_result"); }
    } unregister{tools};
    auto agent = std::make_shared<core::agent::Agent>(std::make_shared<SmallToolProvider>(), tools,
                                                      fixture.context(), fixture.root / "results");
    auto journal = fixture.journal();
    agent->set_execution_journal(journal);
    agent->set_mode("BUILD");
    agent->set_auto_compact_threshold(0);
    for (int turn = 0; turn < 2; ++turn) {
        // A goal changes the system prompt but not the tools.
        if (turn == 1) agent->set_session_goal(core::session::SessionGoal{.objective = "SECOND_TURN_GOAL"});
        std::promise<void> done;
        auto completion = done.get_future();
        agent->send_message("Run the tool", [](const std::string&) {},
            [](const std::string&, const std::string&) {}, [&] { done.set_value(); },
            {.allow_background_memory_review = false});
        REQUIRE(completion.wait_for(std::chrono::seconds(10)) == std::future_status::ready);
    }
    const auto records = lines(journal->path_for("journal-test"));
    const auto count = [&](std::string_view needle) {
        return std::ranges::count_if(records, [&](const std::string& line) {
            return line.find(needle) != std::string::npos;
        });
    };
    // Once per call: in the raw result, and in the assistant message.
    CHECK(count("SMALL_RESULT_TEXT") == 2);
    CHECK(count("UNIQUE_ARGUMENT_TEXT") == 2);
    CHECK(count(R"("content_in":"tool_result")") == 2);
    CHECK(count(R"("arguments_in":"message")") == 2);
    // The tool list is recorded once while it stays the same.
    CHECK(count(R"("event":"request_context")") == 2);
    CHECK(count(R"("tools_unchanged":true)") == 1);
    CHECK(count(R"(journal_small_result","description)") == 1);
    // History itself keeps the output.
    const auto history = agent->get_history();
    CHECK(std::ranges::count_if(history, [](const auto& m) {
        return m.role == "tool" && m.content.find("SMALL_RESULT_TEXT") != std::string::npos;
    }) == 2);
}

TEST_CASE("The journal records an inline image by its hash, not its bytes", "[journal]") {
    const std::string bytes = "\x89PNG\r\n\x1a\n-fake-image-bytes";
    core::llm::Message message{.role = "user", .content = "look"};
    message.content_parts.push_back(core::llm::ContentPart::make_text("look"));
    message.content_parts.push_back(core::llm::ContentPart::make_pinned_image("/tmp/shot.png", "image/png", bytes));
    const auto payload = core::session::ExecutionJournal::message_payload(message);
    CHECK(payload.find(core::utils::Base64::encode(bytes)) == std::string::npos);
    CHECK_THAT(payload, Catch::Matchers::ContainsSubstring(
        "omitted:sha256=" + core::utils::crypto::sha256_hex(bytes) + ";bytes=" + std::to_string(bytes.size())));
    CHECK_THAT(payload, Catch::Matchers::ContainsSubstring("/tmp/shot.png"));
    CHECK_THAT(payload, Catch::Matchers::ContainsSubstring("image/png"));
    // The message itself is untouched, and one without inline media is
    // recorded exactly as the session records it.
    CHECK(message.content_parts[1].url.starts_with("data:image/png;base64,"));
    message.content_parts.pop_back();
    CHECK(core::session::ExecutionJournal::message_payload(message)
          == core::session::SessionStore::message_json(message));
}
