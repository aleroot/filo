#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "TestSessionContext.hpp"
#include "core/agent/PermissionGate.hpp"
#include "core/agent/ToolCallPlanner.hpp"
#include "core/changes/MutationScope.hpp"
#include "core/fork/ConversationFork.hpp"
#include "core/fork/ForkJson.hpp"
#include "core/fork/ForkLedger.hpp"
#include "core/fork/ForkMessages.hpp"
#include "core/fork/ForkWorkspace.hpp"
#include "core/power/WakeHold.hpp"
#include "core/scm/BranchWorktree.hpp"
#include "core/session/SessionStore.hpp"
#include "core/tools/ForkTool.hpp"
#include "core/tools/StrictToolSchema.hpp"
#include "core/tools/ToolNames.hpp"
#include "core/tools/ToolSchema.hpp"

#include <simdjson.h>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <unistd.h>

using Catch::Matchers::ContainsSubstring;
namespace forks = core::fork;
namespace fs = std::filesystem;

namespace {

/// A delivery lookup over a fixed table; absent ids are still working.
struct Deliveries {
    std::map<std::string, forks::Delivery, std::less<>> table;

    [[nodiscard]] forks::DeliveryLookup lookup() const {
        return [this](std::string_view id) -> std::optional<forks::Delivery> {
            const auto it = table.find(id);
            if (it == table.end()) return std::nullopt;
            return it->second;
        };
    }
    void deliver(const std::string& id, forks::Outcome outcome = forks::Outcome::done) {
        auto& delivery = table[id];
        delivery.outcome = outcome;
        delivery.summary = "summary of " + id;
        ++delivery.revision;
    }
};

[[nodiscard]] forks::Child child(std::string id, std::string group) {
    return forks::Child{.session_id = std::move(id), .title = "title", .group = std::move(group)};
}

struct TempDir {
    fs::path root = fs::temp_directory_path()
        / std::format("filo_fork_{}_{}", ::getpid(),
                      std::chrono::steady_clock::now().time_since_epoch().count());
    TempDir() { fs::create_directories(root); }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(root, ec);
    }
};

int sh(const std::string& command) { return std::system((command + " >/dev/null 2>&1").c_str()); }

/// A fake host that records what the tool asked for.
class RecordingHost final : public forks::ForkHost {
public:
    std::optional<forks::StartOrder> started;
    std::optional<forks::WaitOrder> waited;
    std::optional<forks::DeliverOrder> delivered;
    std::optional<forks::LandOrder> landed;
    std::optional<forks::ResumeOrder> resumed_order;
    std::optional<forks::TellOrder> told;
    /// What status reports; the liveness tests fill it.
    forks::StatusReport status_report;
    /// When set, wait returns this instead of a completed join.
    std::optional<forks::WaitResult> wait_result;
    std::string caller;
    /// The turn whose thread waits, and whether it read as waiting on delegates.
    std::shared_ptr<core::power::WakeHold> turn;
    bool turn_waited_on_delegates = false;

    std::expected<forks::Started, std::string> start(std::string_view who,
                                                    const forks::StartOrder& order) override {
        caller = who;
        started = order;
        return forks::Started{.fork_id = "f1", .thread = order.title, .group = "f1",
                             .cache_shared = true, .cache_note = "shared"};
    }
    std::expected<forks::StatusReport, std::string> status(std::string_view,
                                                          std::string_view) override {
        return status_report;
    }
    std::expected<forks::WaitResult, std::string> wait(std::string_view, const forks::WaitOrder& order,
                                                      const std::function<bool()>&) override {
        waited = order;
        turn_waited_on_delegates = turn && turn->waiting_on_delegates();
        if (wait_result) return *wait_result;
        return forks::WaitResult{
            .complete = true,
            .forks = {forks::ForkView{.member = forks::Member{
                .child = forks::Child{.session_id = "a", .title = "a", .group = "g"},
                .delivery = forks::Delivery{.outcome = forks::Outcome::done,
                                            .summary = "the delivered summary"},
            }}},
            .report = "[Fork report]",
        };
    }
    std::expected<forks::Delivered, std::string> deliver(std::string_view,
                                                        const forks::DeliverOrder& order) override {
        delivered = order;
        return forks::Delivered{.parent_id = "p1", .parent_present = true};
    }
    std::expected<forks::Resumed, std::string> resume(std::string_view,
                                                     const forks::ResumeOrder& order) override {
        resumed_order = order;
        return forks::Resumed{
            .forks = {forks::ResumedFork{.fork_id = "a", .title = "a", .resumed = true},
                      forks::ResumedFork{.fork_id = "b", .title = "b", .running = true},
                      forks::ResumedFork{.fork_id = "c", .title = "c", .delivered = true},
                      forks::ResumedFork{.fork_id = "d", .title = "d", .error = "its thread is not open"}},
        };
    }
    std::expected<forks::Told, std::string> tell(std::string_view,
                                                 const forks::TellOrder& order) override {
        told = order;
        return forks::Told{
            .forks = {forks::ToldFork{.fork_id = "a", .title = "a", .told = true, .running = true},
                      forks::ToldFork{.fork_id = "b", .title = "b", .told = true},
                      forks::ToldFork{.fork_id = "c", .title = "c", .error = "it already delivered"}},
        };
    }
    std::expected<forks::LandReport, std::string> land(std::string_view,
                                                      const forks::LandOrder& order) override {
        landed = order;
        return forks::LandReport{
            .how = order.how,
            .forks = {forks::LandedFork{.fork_id = "a", .title = "a", .branch = "filo/fork-a-a",
                                        .checkout = "/repo", .landed = true,
                                        .files = {"src/a.cpp"}},
                      forks::LandedFork{.fork_id = "b", .title = "b", .branch = "filo/fork-b-b",
                                        .checkout = "/repo",
                                        .error = "does not apply cleanly"}},
        };
    }
};

} // namespace

// ── ForkLedger ────────────────────────────────────────────────────────────────

TEST_CASE("A group joins once every fork in it delivered, and only once", "[fork][ledger]") {
    forks::Lineage lineage;
    forks::ForkLedger ledger(lineage);
    Deliveries deliveries;
    ledger.record(child("backend", "invites"), "run the e2e");
    ledger.record(child("frontend", "invites"), {});

    CHECK(ledger.due(deliveries.lookup()).empty());
    deliveries.deliver("backend");
    CHECK(ledger.due(deliveries.lookup()).empty());  // the group waits for frontend
    deliveries.deliver("frontend");

    const auto news = ledger.due(deliveries.lookup());
    REQUIRE(news.size() == 1);
    CHECK(news[0].kind == forks::Announcement::Kind::join);
    CHECK(news[0].group == "invites");
    CHECK(news[0].then == "run the e2e");  // the first fork's follow-up stays the group's
    CHECK(news[0].members.size() == 2);
    CHECK(news[0].all_done());
    CHECK(forks::starts_follow_up(news[0]));

    // Asking again without settling repeats it: a caller that could not
    // deliver the news gets it back next time.
    CHECK(ledger.due(deliveries.lookup()).size() == 1);
    ledger.settle(news[0]);
    CHECK(ledger.due(deliveries.lookup()).empty());
    CHECK(ledger.group("invites")->joined);
}

TEST_CASE("A fork that delivers again after its group joined is news on its own",
          "[fork][ledger]") {
    forks::Lineage lineage;
    forks::ForkLedger ledger(lineage);
    Deliveries deliveries;
    ledger.record(child("solo", "solo"), {});
    deliveries.deliver("solo");
    ledger.settle(ledger.due(deliveries.lookup()).at(0));

    deliveries.deliver("solo", forks::Outcome::blocked);
    const auto news = ledger.due(deliveries.lookup());
    REQUIRE(news.size() == 1);
    CHECK(news[0].kind == forks::Announcement::Kind::update);
    CHECK(news[0].then.empty());
    CHECK_FALSE(forks::starts_follow_up(news[0]));
    ledger.settle(news[0]);
    CHECK(ledger.due(deliveries.lookup()).empty());
}

TEST_CASE("Landing takes delivered worktree forks and refuses the rest up front",
          "[fork][ledger][land]") {
    forks::Lineage lineage;
    forks::ForkLedger ledger(lineage);
    Deliveries deliveries;
    auto in_worktree = [](std::string id, std::string group) {
        auto made = child(std::move(id), std::move(group));
        made.branch = "filo/fork-" + made.session_id;
        return made;
    };
    ledger.record(in_worktree("done", "g"), {});
    ledger.record(in_worktree("busy", "g"), {});
    ledger.record(child("shared", "s"), {});
    deliveries.deliver("done");
    deliveries.deliver("shared");
    const std::vector<std::string> none;

    // Every delivered fork with work in a worktree.
    const auto all = ledger.to_land({}, {}, none, deliveries.lookup());
    REQUIRE(all.has_value());
    REQUIRE(all->size() == 1);
    CHECK(all->front().child.session_id == "done");

    CHECK_THAT(ledger.to_land({}, "g", none, deliveries.lookup()).error(),
               ContainsSubstring("\"title\" (busy) has not delivered"));
    CHECK_THAT(ledger.to_land({}, {}, {"shared"}, deliveries.lookup()).error(),
               ContainsSubstring("already there"));
    CHECK_THAT(ledger.to_land({}, {}, {"nobody"}, deliveries.lookup()).error(),
               ContainsSubstring("not a fork of this conversation"));
    CHECK_THAT(ledger.to_land({}, "missing", none, deliveries.lookup()).error(),
               ContainsSubstring("no group"));
    // A fork landing itself needs no delivery, and is listed once.
    const auto self = ledger.to_land("busy", {}, none, deliveries.lookup());
    REQUIRE(self.has_value());
    CHECK(self->size() == 1);
    CHECK(ledger.to_land({}, {}, {"done", "done"}, deliveries.lookup())->size() == 1);

    ledger.mark_landed("done");
    CHECK_THAT(ledger.to_land({}, {}, {"done"}, deliveries.lookup()).error(),
               ContainsSubstring("already landed"));
    CHECK_THAT(ledger.to_land({}, {}, none, deliveries.lookup()).error(),
               ContainsSubstring("No delivered fork"));
}

TEST_CASE("A follow-up waits for every fork to finish its assignment", "[fork][ledger]") {
    forks::Lineage lineage;
    forks::ForkLedger ledger(lineage);
    Deliveries deliveries;
    ledger.record(child("a", "g"), "integrate");
    ledger.record(child("b", "g"), {});
    deliveries.deliver("a");
    deliveries.deliver("b", forks::Outcome::blocked);

    const auto news = ledger.due(deliveries.lookup()).at(0);
    CHECK_FALSE(news.all_done());
    CHECK_FALSE(forks::starts_follow_up(news));
    const auto report = forks::report_text(news, {});
    CHECK_THAT(report, ContainsSubstring("did not start"));
    CHECK_THAT(report, ContainsSubstring("(blocked)"));
    CHECK_THAT(report, !ContainsSubstring("integrate"));
}

TEST_CASE("The ledger refuses what it could not keep", "[fork][ledger]") {
    Deliveries deliveries;
    SECTION("a fork cannot fork") {
        forks::Lineage lineage{.origin = forks::Origin{.parent_id = "p", .title = "t", .group = "g"}};
        CHECK_THAT(forks::ForkLedger(lineage).admit("g2", {}, deliveries.lookup()).error(),
                   ContainsSubstring("cannot start forks"));
    }
    SECTION("a joined group takes no new fork") {
        forks::Lineage lineage;
        forks::ForkLedger ledger(lineage);
        ledger.record(child("a", "g"), {});
        deliveries.deliver("a");
        ledger.settle(ledger.due(deliveries.lookup()).at(0));
        CHECK_THAT(ledger.admit("g", {}, deliveries.lookup()).error(),
                   ContainsSubstring("already joined"));
    }
    SECTION("a group has one follow-up") {
        forks::Lineage lineage;
        forks::ForkLedger ledger(lineage);
        ledger.record(child("a", "g"), "first");
        CHECK(ledger.admit("g", "first", deliveries.lookup()).has_value());
        CHECK(ledger.admit("g", {}, deliveries.lookup()).has_value());
        CHECK_THAT(ledger.admit("g", "second", deliveries.lookup()).error(),
                   ContainsSubstring("different follow-up"));
    }
    SECTION("at most four forks work at once") {
        forks::Lineage lineage;
        forks::ForkLedger ledger(lineage);
        for (int i = 0; i < 4; ++i) ledger.record(child(std::to_string(i), std::to_string(i)), {});
        CHECK_THAT(ledger.admit("new", {}, deliveries.lookup()).error(),
                   ContainsSubstring("already working"));
        deliveries.deliver("2");
        CHECK(ledger.admit("new", {}, deliveries.lookup()).has_value());
    }
    SECTION("one fork without a delivery per key") {
        forks::Lineage lineage;
        forks::ForkLedger ledger(lineage);
        auto keyed = child("a", "a");
        keyed.key = "note:week";
        ledger.record(keyed, {});
        CHECK(ledger.admit("b", {}, deliveries.lookup(), "note:other").has_value());
        CHECK_THAT(ledger.admit("b", {}, deliveries.lookup(), "note:week").error(),
                   ContainsSubstring("already works on note:week"));
        deliveries.deliver("a", forks::Outcome::blocked);
        CHECK(ledger.admit("b", {}, deliveries.lookup(), "note:week").has_value());
    }
}

// ── Persistence ───────────────────────────────────────────────────────────────

TEST_CASE("A session keeps its lineage across save and load", "[fork][session]") {
    core::session::SessionData data;
    data.session_id = "abcd1234";
    data.forks.origin = forks::Origin{
        .parent_id = "parent01",
        .title = "backend",
        .group = "invites",
        .cache_key = "parent01",
        .replaced_checkout = "/w/backend",
        .delivery = forks::Delivery{.outcome = forks::Outcome::blocked, .summary = "needs a key",
                                   .artifacts = "branch x", .verification = "ctest",
                                   .delivered_at = "2026-12-10T10:00:00Z", .revision = 3},
    };
    data.forks.children.push_back(forks::Child{
        .session_id = "child001", .title = "frontend", .group = "invites",
        .working_dir = "/w/frontend", .branch = "filo/fork-x", .created_at = "t",
        .announced = true, .announced_revision = 2, .key = "note:week",
        .task = "Build the dialog."});
    data.forks.groups.push_back(forks::Group{.name = "invites", .then = "e2e", .joined = true});

    data.created_at = "2026-12-10T10:00:00Z";
    TempDir dir;
    const core::session::SessionStore store(dir.root);
    std::string error;
    REQUIRE(store.save(data, &error));
    const auto loaded = store.load_by_id("abcd1234");
    REQUIRE(loaded.has_value());
    const auto& forks = loaded->forks;
    REQUIRE(forks.origin.has_value());
    CHECK(forks.origin->parent_id == "parent01");
    CHECK(forks.origin->cache_key == "parent01");
    CHECK(forks.origin->replaced_checkout == "/w/backend");
    REQUIRE(forks.origin->delivery.has_value());
    CHECK(forks.origin->delivery->outcome == forks::Outcome::blocked);
    CHECK(forks.origin->delivery->verification == "ctest");
    CHECK(forks.origin->delivery->revision == 3);
    REQUIRE(forks.children.size() == 1);
    CHECK(forks.children[0].branch == "filo/fork-x");
    CHECK(forks.children[0].announced);
    CHECK(forks.children[0].announced_revision == 2);
    CHECK(forks.children[0].key == "note:week");
    CHECK(forks.children[0].task == "Build the dialog.");
    REQUIRE(forks.groups.size() == 1);
    CHECK(forks.groups[0].joined);
    CHECK(forks.groups[0].then == "e2e");

    // A session that never forked writes nothing about it.
    core::session::SessionData plain;
    plain.session_id = "plain001";
    CHECK_THAT(core::session::SessionStore::to_json(plain), !ContainsSubstring("\"forks\""));
    CHECK_THAT(core::session::SessionStore::to_json(data), ContainsSubstring("\"forks\""));
}

TEST_CASE("An outcome Filo cannot read holds the follow-up back", "[fork][session]") {
    simdjson::dom::parser parser;
    const auto object = parser.parse(std::string_view(
        R"({"origin":{"parent_id":"p","delivery":{"outcome":"exploded","revision":1}}})"))
        .get_object().value();
    const auto lineage = forks::parse_lineage_json(object);
    REQUIRE(lineage.origin.has_value());
    CHECK(lineage.origin->delivery->outcome == forks::Outcome::blocked);
}

// ── ConversationFork ──────────────────────────────────────────────────────────

TEST_CASE("A full fork keeps the parent's work but not its change summaries", "[fork][inherit]") {
    using core::llm::Message;
    Message call{.role = "assistant", .content = "Reading."};
    call.tool_calls.push_back(core::llm::ToolCall{
        .index = 0, .id = "c1", .function = {.name = "read", .arguments = R"({"path":"a"})"}});
    Message answer{.role = "assistant", .content = "Done."};
    answer.turn_changes.files.push_back(core::changes::FileChange{.path = "a.cpp"});
    const std::vector<Message> history{
        Message{.role = "system", .content = "system"},
        Message{.role = "user", .content = "Fix a."},
        call,
        Message{.role = "tool", .content = "body", .tool_call_id = "c1"},
        answer,
    };

    const auto full = forks::inherit(history, forks::Inheritance::full);
    REQUIRE(full.size() == 4);
    CHECK(full[1].tool_calls.size() == 1);
    CHECK(full[2].role == "tool");
    CHECK(full[3].turn_changes.files.empty());
    CHECK(forks::changed_files(full).paths.empty());

    const auto answers = forks::inherit(history, forks::Inheritance::answers);
    // The repository snapshot stays recognisable when only answers are kept.
    auto with_snapshot = history;
    with_snapshot.push_back(Message{.role = "user", .content = "snapshot",
                                    .name = "filo_repository_context", .synthetic = true});
    CHECK(forks::inherit(with_snapshot, forks::Inheritance::answers).back().name
          == "filo_repository_context");
    REQUIRE(answers.size() == 2);
    CHECK(answers[1].content == "Done.");
    CHECK(forks::inherit(history, forks::Inheritance::none).empty());
}

TEST_CASE("A fork's session points back at its parent and leaves the parent's plan behind",
          "[fork][inherit]") {
    core::session::SessionData parent;
    parent.session_id = "parent01";
    parent.working_dir = "/w/app";
    parent.provider = "claude";
    parent.model = "opus";
    parent.mode = "BUILD";
    parent.context_summary = "earlier";
    parent.goal = core::session::SessionGoal{.objective = "ship"};
    parent.todos.push_back({.id = "1", .text = "parent todo"});
    parent.forks.children.push_back(child("other", "other"));
    core::llm::Message repository{.role = "user", .content = "snapshot",
                                  .name = "filo_repository_context",
                                  .input_text = "filo.repository_context.v1:0:0:",
                                  .synthetic = true};
    parent.messages = {core::llm::Message{.role = "user", .content = "hi"}, repository};

    const auto same_dir = forks::fork_session(parent, forks::ForkPlan{
        .session_id = "fork0001", .created_at = "now", .title = "backend", .group = "g",
        .inheritance = forks::Inheritance::full, .working_dir = "/w/app", .cache_key = "parent01"});
    CHECK(same_dir.name == "backend");
    CHECK(same_dir.provider == "claude");
    CHECK(same_dir.context_summary == "earlier");
    CHECK_FALSE(same_dir.goal.has_value());
    CHECK(same_dir.todos.empty());
    CHECK(same_dir.forks.children.empty());
    REQUIRE(same_dir.forks.origin.has_value());
    CHECK(same_dir.forks.origin->parent_id == "parent01");
    CHECK(same_dir.forks.origin->cache_key == "parent01");
    CHECK(same_dir.messages.back().input_text == repository.input_text);

    // In another directory the fork takes its own repository snapshot.
    const auto elsewhere = forks::fork_session(parent, forks::ForkPlan{
        .session_id = "fork0002", .created_at = "now", .title = "frontend", .group = "g",
        .inheritance = forks::Inheritance::full, .working_dir = "/w/web"});
    CHECK(elsewhere.messages.back().input_text.empty());
    CHECK(elsewhere.forks.origin->replaced_checkout.empty());

    const auto isolated = forks::fork_session(parent, forks::ForkPlan{
        .session_id = "fork0004", .created_at = "now", .title = "t", .group = "g",
        .inheritance = forks::Inheritance::full, .working_dir = "/data/wt/app-4",
        .replaced_checkout = "/w/app"});
    CHECK(isolated.forks.origin->replaced_checkout == "/w/app");

    const auto bare = forks::fork_session(parent, forks::ForkPlan{
        .session_id = "fork0003", .created_at = "now", .title = "t", .group = "g",
        .inheritance = forks::Inheritance::none, .working_dir = "/w/app"});
    CHECK(bare.messages.empty());
    CHECK(bare.context_summary.empty());
}

TEST_CASE("A fork from an earlier turn keeps the turns up to that prompt and drops the rest",
          "[fork][inherit][at]") {
    using core::llm::Message;
    Message call{.role = "assistant"};
    call.tool_calls.push_back(
        core::llm::ToolCall{.index = 0, .id = "c1", .function = {.name = "read", .arguments = "{}"}});
    const std::vector<Message> history{
        Message{.role = "user", .content = "Plan the invites   feature.\n"},
        Message{.role = "assistant", .content = "Plan ready."},
        Message{.role = "user", .content = "snapshot", .name = "filo_repository_context",
                .synthetic = true},
        Message{.role = "user", .content = "Try the websocket approach."},
        call,
        Message{.role = "tool", .content = "body", .tool_call_id = "c1"},
        Message{.role = "user", .content = "[Task State Update]\nNo goal or task plan is active.",
                .synthetic = true},
        Message{.role = "assistant", .content = "Websockets do not fit."},
        Message{.role = "user", .content = "Then poll instead."},
    };

    const auto first = forks::cut_after_prompt(history, 1);
    REQUIRE(first.has_value());
    // The snapshot Filo added ahead of prompt 2 goes with prompt 2's turn.
    CHECK(first->messages == 2);
    CHECK(first->kept_prompts == 1);
    CHECK(first->prompts == 3);
    CHECK(first->last_kept == "Plan the invites feature.");
    CHECK(first->first_dropped == "Try the websocket approach.");
    // The update in prompt 2's turn goes with it.
    CHECK(first->drops_state_updates);
    CHECK_FALSE(forks::cut_after_prompt(history, 2)->drops_state_updates);
    // From the latest: -3 is the first prompt, -1 keeps everything.
    CHECK(forks::cut_after_prompt(history, -3)->messages == 2);
    const auto everything = forks::cut_after_prompt(history, -1);
    CHECK(everything->messages == history.size());
    CHECK(everything->first_dropped.empty());
    // A synthetic message inside a turn is not a prompt and stays with it.
    CHECK(forks::cut_after_prompt(history, 2)->messages == 8);

    for (const int bad : {0, 4, -4}) {
        CAPTURE(bad);
        CHECK_THAT(forks::cut_after_prompt(history, bad).error(),
                   ContainsSubstring("1 to 3"));
    }
    CHECK_FALSE(forks::cut_after_prompt(std::vector<Message>{call}, 1).has_value());
    // A long prompt's preview ends on a whole character.
    const std::vector<Message> accented{
        Message{.role = "user", .content = std::string(70, 'a') + "èèèè"},
        Message{.role = "user", .content = "next"}};
    CHECK(forks::cut_after_prompt(accented, 1)->last_kept == std::string(70, 'a') + "è…");

    // A compacted conversation starts with the prompts its summary covers:
    // a cut among them would still hand the fork the summary of what follows.
    const std::vector<Message> compacted{
        Message{.role = "user", .content = "Plan the invites feature."},
        Message{.role = "user", .content = "Try websockets."},
        Message{.role = "assistant", .content = "Summarized work continues."},
        Message{.role = "user", .content = "Then poll."},
        Message{.role = "assistant", .content = "Polling."},
        Message{.role = "user", .content = "Now test it."},
    };
    CHECK_THAT(forks::cut_after_prompt(compacted, 1, true).error(),
               ContainsSubstring("Fork at prompt 2 or later"));
    CHECK(forks::cut_after_prompt(compacted, 2, true)->messages == 3);
    CHECK(forks::cut_after_prompt(compacted, 1, false)->messages == 1);

    core::session::SessionData parent;
    parent.session_id = "parent01";
    parent.working_dir = "/w/app";
    parent.messages = history;
    const auto plan = [&](forks::Inheritance inheritance) {
        return forks::ForkPlan{.session_id = "fork0001", .created_at = "now", .title = "poll",
                               .group = "g", .inheritance = inheritance, .working_dir = "/w/app",
                               .keep_messages = forks::cut_after_prompt(history, -2)->messages};
    };
    const auto full = forks::fork_session(parent, plan(forks::Inheritance::full));
    REQUIRE(full.messages.size() == 8);
    CHECK(full.messages.back().content == "Websockets do not fit.");
    const auto answers = forks::fork_session(parent, plan(forks::Inheritance::answers));
    REQUIRE(answers.messages.size() == 6);
    CHECK(answers.messages.back().content == "Websockets do not fit.");
}

TEST_CASE("A fork inherits everything where it can re-read the parent's cache, answers elsewhere",
          "[fork][inherit][context]") {
    const auto here = forks::choose_context({.same_directory = true});
    CHECK(here.inheritance == forks::Inheritance::full);
    CHECK(here.chosen);
    CHECK(here.cache_shared);

    const auto elsewhere = forks::choose_context({.same_directory = false});
    CHECK(elsewhere.inheritance == forks::Inheritance::answers);
    CHECK_FALSE(elsewhere.cache_shared);
    CHECK_THAT(elsewhere.cache_note, ContainsSubstring("Pass context full"));

    // Asked for, the whole conversation elsewhere still starts a new cache.
    const auto asked = forks::choose_context(
        {.requested = forks::Inheritance::full, .same_directory = false});
    CHECK(asked.inheritance == forks::Inheritance::full);
    CHECK_FALSE(asked.chosen);
    CHECK_FALSE(asked.cache_shared);
    CHECK_THAT(asked.cache_note, ContainsSubstring("another directory"));

    // A cut that drops an update of the parent's state keeps the fork off its prompt.
    const auto cut = forks::choose_context({.same_directory = true, .drops_state_updates = true});
    CHECK(cut.inheritance == forks::Inheritance::full);
    CHECK_FALSE(cut.cache_shared);
    CHECK_THAT(cut.cache_note, ContainsSubstring("settings or task state"));
}

TEST_CASE("A fork's assignment says what it inherited and where the rest is",
          "[fork][messages][at]") {
    const forks::Assignment cut{.parent_id = "parent01", .parent_label = "app", .title = "poll",
                                .task = "Poll.", .inheritance = forks::Inheritance::full,
                                .kept_prompts = 2, .prompts = 5, .working_dir = "/w/app"};
    const auto text = forks::assignment_text(cut);
    CHECK_THAT(text, ContainsSubstring("up to its prompt 2 of 5"));
    CHECK_THAT(text, ContainsSubstring("do not take them up"));
    CHECK_THAT(text, !ContainsSubstring("`conversation` action read"));

    auto answers = cut;
    answers.inheritance = forks::Inheritance::answers;
    answers.kept_prompts = 0;
    answers.prompts = 0;
    const auto pointer = forks::assignment_text(answers);
    CHECK_THAT(pointer, ContainsSubstring("`conversation` action read, session_id parent01"));
    CHECK_THAT(pointer, !ContainsSubstring("of 5"));
}

TEST_CASE("Changed files list a fork's own turns, without reverted ones", "[fork][inherit]") {
    core::llm::Message first{.role = "assistant"};
    first.turn_changes.files = {{.path = "a"}, {.path = "b"}};
    core::llm::Message reverted{.role = "assistant"};
    reverted.turn_changes.files = {{.path = "c"}};
    reverted.turn_changes.reverted = true;
    core::llm::Message again{.role = "assistant"};
    again.turn_changes.files = {{.path = "b"}, {.path = "d"}};
    const auto changes = forks::changed_files(std::vector{first, reverted, again});
    CHECK(changes.paths == std::vector<std::string>{"a", "b", "d"});
    CHECK_FALSE(changes.may_include_others);
    // A turn that could not tell its writes from another writer's says so.
    again.turn_changes.ambiguous_ownership = true;
    CHECK(forks::changed_files(std::vector{first, again}).may_include_others);
}

TEST_CASE("A fork report says when its files may be other threads' work or not recorded yet",
          "[fork][report]") {
    const forks::Announcement join{
        .kind = forks::Announcement::Kind::join,
        .group = "g",
        .members = {
            forks::Member{.child = {.session_id = "s1", .title = "shared", .group = "g"},
                         .delivery = forks::Delivery{.summary = "done"}},
            forks::Member{.child = {.session_id = "s2", .title = "busy", .group = "g"},
                         .delivery = forks::Delivery{.summary = "done"}},
        },
    };
    const auto report = forks::report_text(join, [](std::string_view id) {
        return id == "s1" ? forks::RecordedChanges{.paths = {"a.cpp"}, .may_include_others = true}
                          : forks::RecordedChanges{.turn_running = true};
    });
    CHECK_THAT(report, ContainsSubstring("some may be their work): a.cpp"));
    CHECK_THAT(report, ContainsSubstring("its turn is still finishing, so none is recorded yet"));
}

// ── ForkWorkspace ─────────────────────────────────────────────────────────────

TEST_CASE("A fork sees every root of its parent from its own directory", "[fork][workspace]") {
    core::workspace::WorkspaceSnapshot parent{
        .primary = "/w/backend",
        .additional = {"/w/frontend", "/w/notes.md"},
        .attached_files = {"/w/notes.md"},
    };
    const auto scope = forks::fork_workspace(parent, "/w/frontend");
    CHECK(scope.snapshot.primary == "/w/frontend");
    CHECK(scope.snapshot.additional == std::vector<fs::path>{"/w/backend", "/w/notes.md"});
    CHECK(scope.snapshot.attached_files == std::vector<fs::path>{"/w/notes.md"});
    CHECK(scope.confined);
}

TEST_CASE("A worktree fork loses the checkout it stands in for", "[fork][workspace]") {
    core::workspace::WorkspaceSnapshot parent{
        .primary = "/w/app",
        .additional = {"/w/app/sub", "/w/lib", "/w/app/shot.png"},
        .attached_files = {"/w/app/shot.png"},
    };
    const auto scope = forks::fork_workspace(parent, "/data/worktrees/app-1", "/w/app");
    CHECK(scope.snapshot.primary == "/data/worktrees/app-1");
    CHECK(scope.snapshot.additional == std::vector<fs::path>{"/w/lib"});
    CHECK(scope.snapshot.attached_files.empty());
    CHECK(scope.confined);

    // A root that holds the checkout still reaches it: the scope says so.
    core::workspace::WorkspaceSnapshot wide{.primary = "/w/app", .additional = {"/w"}};
    CHECK_FALSE(forks::fork_workspace(wide, "/data/worktrees/app-2", "/w/app").confined);
}

TEST_CASE("A reopened fork works where it started, outside the checkout it stands in for",
          "[fork][workspace]") {
    TempDir dir;
    const auto checkout = core::workspace::SessionWorkspace::normalize_path(dir.root / "app");
    const auto worktree =
        core::workspace::SessionWorkspace::normalize_path(dir.root / "worktrees" / "app-1");
    const auto lib = core::workspace::SessionWorkspace::normalize_path(dir.root / "lib");
    fs::create_directories(checkout / "sub");
    fs::create_directories(worktree);
    fs::create_directories(lib);
    // The roots open now: the user is back in the parent's checkout.
    const core::workspace::WorkspaceSnapshot current{.primary = checkout,
                                                     .additional = {checkout / "sub", lib}};

    const auto reopened = forks::reopened_workspace(
        current, forks::Origin{.parent_id = "p", .replaced_checkout = checkout.string()},
        worktree);
    REQUIRE(reopened.has_value());
    CHECK(reopened->primary == worktree);
    CHECK(reopened->additional == std::vector<fs::path>{lib});

    // A fork in the shared checkout reopens in its own directory, other roots kept.
    const auto shared = forks::reopened_workspace(current, forks::Origin{.parent_id = "p"}, lib);
    REQUIRE(shared.has_value());
    CHECK(shared->primary == lib);
    CHECK(shared->additional == std::vector<fs::path>{checkout, checkout / "sub"});

    // Its worktree removed, the fork opens like any other session.
    fs::remove_all(worktree);
    CHECK_FALSE(forks::reopened_workspace(
        current, forks::Origin{.parent_id = "p", .replaced_checkout = checkout.string()},
        worktree).has_value());
}

TEST_CASE("Isolation follows the other writers of the repository", "[fork][workspace]") {
    using forks::Isolation;
    const auto choose = [](Isolation requested, std::string repository, bool shares, bool available) {
        return forks::choose_isolation({.requested = requested, .repository = repository,
                                       .shares_with_writer = shares,
                                       .worktrees_available = available});
    };
    CHECK(choose(Isolation::automatic, "/w/app", true, true)->isolation == Isolation::worktree);
    CHECK(choose(Isolation::automatic, "/w/web", false, true)->isolation == Isolation::shared);
    CHECK(choose(Isolation::automatic, "", true, true)->isolation == Isolation::shared);
    const auto sandboxed = choose(Isolation::automatic, "/w/app", true, false);
    CHECK(sandboxed->isolation == Isolation::shared);
    CHECK_THAT(sandboxed->reason, ContainsSubstring("sandbox"));
    CHECK(choose(Isolation::shared, "/w/app", true, true)->isolation == Isolation::shared);
    CHECK_THAT(choose(Isolation::worktree, "", false, true).error(),
               ContainsSubstring("not in a git repository"));
    CHECK_THAT(choose(Isolation::worktree, "/w/app", false, false).error(),
               ContainsSubstring("sandbox"));
}

TEST_CASE("A base always means a fresh branch in a worktree", "[fork][workspace]") {
    using forks::Isolation;
    const auto choose = [](Isolation requested, std::string repository, bool available) {
        return forks::choose_isolation({.requested = requested, .base = "upstream/main",
                                       .repository = repository, .shares_with_writer = false,
                                       .worktrees_available = available});
    };
    // Nobody else writes the repository, yet the base still asks for a worktree:
    // the checkout another root builds against must stay as it is.
    const auto automatic = choose(Isolation::automatic, "/w/mlx", true);
    REQUIRE(automatic.has_value());
    CHECK(automatic->isolation == Isolation::worktree);
    CHECK_THAT(automatic->reason, ContainsSubstring("from upstream/main"));
    CHECK(choose(Isolation::worktree, "/w/mlx", true)->isolation == Isolation::worktree);
    CHECK_THAT(choose(Isolation::shared, "/w/mlx", true).error(),
               ContainsSubstring("Leave out 'isolation'"));
    CHECK_THAT(choose(Isolation::automatic, "", true).error(),
               ContainsSubstring("not in a git repository"));
    CHECK_THAT(choose(Isolation::automatic, "/w/mlx", false).error(),
               ContainsSubstring("sandbox"));
    CHECK_THAT(choose(Isolation::automatic, "/w/mlx", false).error(),
               ContainsSubstring("Leave out 'base'"));
}

// ── Messages ──────────────────────────────────────────────────────────────────

TEST_CASE("A fork's assignment tells it where it works and how to report", "[fork][messages]") {
    const auto shared = forks::assignment_text(forks::Assignment{
        .parent_id = "parent01", .parent_label = "coreconnect", .title = "backend: invites",
        .task = "Add POST /invites.", .working_dir = "/w/backend", .group = "invites"});
    CHECK_THAT(shared, ContainsSubstring("fork of the thread \"coreconnect\" (parent01)"));
    CHECK_THAT(shared, ContainsSubstring("## backend: invites\nAdd POST /invites."));
    CHECK_THAT(shared, ContainsSubstring("Working directory: /w/backend"));
    CHECK_THAT(shared, ContainsSubstring("share this checkout"));
    CHECK_THAT(shared, ContainsSubstring("action \"deliver\""));
    CHECK_THAT(shared, ContainsSubstring("group \"invites\""));

    const auto isolated = forks::assignment_text(forks::Assignment{
        .parent_id = "p", .parent_label = "app", .title = "t", .task = "x",
        .inheritance = forks::Inheritance::none, .working_dir = "/data/wt/app-1",
        .branch = "filo/fork-t-1", .replaced_checkout = "/w/app", .worktree_root = "/data/wt/app-1"});
    CHECK_THAT(isolated, ContainsSubstring("branch `filo/fork-t-1`"));
    CHECK_THAT(isolated, ContainsSubstring("Paths under /w/app in the conversation above now live "
                                           "under /data/wt/app-1"));
    CHECK_THAT(isolated, ContainsSubstring("without the parent's conversation"));
    CHECK_THAT(isolated, ContainsSubstring("uncommitted tracked changes applied"));
    CHECK_THAT(isolated, !ContainsSubstring("group"));

    const auto based = forks::assignment_text(forks::Assignment{
        .parent_id = "p", .parent_label = "Lampo", .title = "t", .task = "x",
        .working_dir = "/data/wt/mlx-1", .branch = "filo/fork-t-1",
        .replaced_checkout = "/w/mlx", .worktree_root = "/data/wt/mlx-1",
        .base = "upstream/main"});
    CHECK_THAT(based, ContainsSubstring("It started from `upstream/main` alone"));
    CHECK_THAT(based, ContainsSubstring("neither the uncommitted changes of /w/mlx"));
    CHECK_THAT(based, ContainsSubstring("no upstream yet"));
    CHECK_THAT(based, !ContainsSubstring("uncommitted tracked changes applied"));
    CHECK_THAT(based, ContainsSubstring("Paths under /w/mlx in the conversation above now live "
                                        "under /data/wt/mlx-1"));
}

TEST_CASE("Forks read what works beside them and what their parent tells them", "[fork][messages]") {
    const forks::Child api{.session_id = "b1", .title = "api", .working_dir = "/w/api",
                           .branch = "filo/fork-api", .task = forks::task_opening("Add\n  POST /invites.")};
    const auto beside = forks::assignment_text(forks::Assignment{
        .parent_id = "p", .parent_label = "app", .title = "t", .task = "x", .working_dir = "/w",
        .siblings = {api}});
    const std::string line = "- \"api\", on branch `filo/fork-api`, in /w/api: Add POST /invites.\n";
    CHECK_THAT(beside, ContainsSubstring("have not delivered yet:\n" + line));
    CHECK_THAT(forks::sibling_text(api), ContainsSubstring(line));
    CHECK_THAT(forks::sibling_text(api), ContainsSubstring("not from the user"));

    const auto alone = forks::assignment_text(forks::Assignment{
        .parent_id = "p", .parent_label = "app", .title = "t", .task = "x", .working_dir = "/w"});
    CHECK_THAT(alone, !ContainsSubstring("Other forks"));

    CHECK(forks::task_opening(std::string(5000, 'x')).size() < 400);
    const std::string message(256, 'm');
    CHECK_THAT(forks::tell_text("app", message), ContainsSubstring("\n\n" + message + "\n"));
}

TEST_CASE("Fork messages preserve fields at libc++'s 256-byte buffer boundaries",
          "[fork][messages]") {
    for (const auto size : {255, 256, 257, 512, 768}) {
        CAPTURE(size);
        const std::string summary(size, 's');
        const std::string artifacts(size, 'a');
        const std::string verification(size, 'v');
        const forks::Announcement news{
            .group = "f1",
            .members = {forks::Member{
                .child = {.session_id = "f1", .title = "backend", .group = "f1"},
                .delivery = forks::Delivery{.summary = summary, .artifacts = artifacts,
                                            .verification = verification}}},
        };
        CHECK_THAT(forks::report_text(news, {}),
                   ContainsSubstring("\n   " + summary + "\n   Artifacts: " + artifacts
                                     + "\n   Verification: " + verification + "\n   Files changed: "));

        const auto assignment = forks::assignment_text({
            .parent_id = "p", .parent_label = "app", .title = "backend",
            .task = summary, .working_dir = "/w"});
        CHECK_THAT(assignment,
                   ContainsSubstring("## backend\n" + summary + "\n\nWorking directory: /w\n"));
    }
}

TEST_CASE("A join report names each fork, its work and what may have changed",
          "[fork][messages]") {
    forks::Announcement join{
        .kind = forks::Announcement::Kind::join,
        .group = "invites",
        .then = "Start both and run the e2e.",
        .members = {
            forks::Member{.child = {.session_id = "b1", .title = "backend", .group = "invites",
                                   .working_dir = "/w/backend"},
                         .delivery = forks::Delivery{.summary = "POST /invites added",
                                                    .artifacts = "PR #12",
                                                    .verification = "ctest 42/42"}},
            forks::Member{.child = {.session_id = "f1", .title = "frontend", .group = "invites",
                                   .branch = "filo/fork-f1"},
                         .delivery = forks::Delivery{.summary = "Invite dialog"}},
        },
    };
    const auto files = [](std::string_view id) {
        return id == "b1" ? forks::RecordedChanges{.paths = {"api/invites.ts"}}
                          : forks::RecordedChanges{};
    };
    const auto report = forks::report_text(join, files);
    CHECK_THAT(report, ContainsSubstring("Every fork of group \"invites\" has delivered."));
    CHECK_THAT(report, ContainsSubstring("not from the user"));
    CHECK_THAT(report, ContainsSubstring("1. \"backend\": done (thread b1, in /w/backend)"));
    CHECK_THAT(report, ContainsSubstring("Artifacts: PR #12"));
    CHECK_THAT(report, ContainsSubstring("Verification: ctest 42/42"));
    CHECK_THAT(report, ContainsSubstring("Files changed: api/invites.ts"));
    CHECK_THAT(report, ContainsSubstring("2. \"frontend\": done (thread f1, branch filo/fork-f1)"));
    CHECK_THAT(report, ContainsSubstring("Files changed: none recorded"));
    CHECK_THAT(report, ContainsSubstring("read them again"));
    CHECK_THAT(report, ContainsSubstring("The follow-up you set for this join:\nStart both"));
    CHECK_THAT(forks::report_notice(join), ContainsSubstring("Forks of \"invites\" joined"));
    CHECK_THAT(forks::report_notice(join), ContainsSubstring("Starting the follow-up"));

    forks::Announcement alone{
        .kind = forks::Announcement::Kind::join,
        .group = "s1",
        .members = {forks::Member{.child = {.session_id = "s1", .title = "mlx", .group = "s1"},
                                 .delivery = forks::Delivery{.outcome = forks::Outcome::abandoned}}},
    };
    const auto lonely = forks::report_text(alone, {});
    CHECK_THAT(lonely, ContainsSubstring("A fork you started has delivered."));
    CHECK_THAT(lonely, ContainsSubstring("no longer exists"));
    CHECK_THAT(forks::report_notice(alone), ContainsSubstring("Fork delivered: mlx (abandoned)"));
}

// ── The tool ──────────────────────────────────────────────────────────────────

TEST_CASE("fork is Filo's own and its schema survives every strict dialect", "[fork][tool]") {
    const auto definition = core::tools::ForkTool{}.get_definition();
    CHECK(definition.name == core::tools::names::kFork);
    CHECK(definition.agent_only);
    CHECK_FALSE(core::tools::tool_allows_transport(definition, core::context::SessionTransport::mcp_stdio));
    using core::tools::schema::StrictDialect;
    for (const auto dialect : {StrictDialect::OpenAI, StrictDialect::Anthropic}) {
        CAPTURE(core::tools::schema::strict_dialect_name(dialect));
        CHECK(core::tools::schema::strict_input_schema(definition, dialect).has_value());
    }
}

TEST_CASE("fork reads the model's arguments and refuses bad ones", "[fork][tool]") {
    auto host = std::make_shared<RecordingHost>();
    core::tools::ForkTool tool;
    const auto context = test_support::make_session_context(
        {.primary = fs::temp_directory_path()}, core::context::SessionTransport::cli, "parent01");

    CHECK_THAT(tool.execute(R"({"action":"status"})", context), ContainsSubstring("interactive threads"));
    tool.set_host(host);

    const auto started = tool.execute(
        R"({"action":"start","title":" backend ","task":"Add the endpoint.","context":"answers",
            "cwd":"../backend","isolation":"worktree","base":" upstream/main ","group":"invites",
            "then":"e2e","open":true})",
        context);
    REQUIRE(host->started.has_value());
    CHECK(host->caller == "parent01");
    CHECK(host->started->title == "backend");
    CHECK(host->started->inheritance == forks::Inheritance::answers);
    CHECK(host->started->working_dir == "../backend");
    CHECK(host->started->isolation == forks::Isolation::worktree);
    CHECK(host->started->base == "upstream/main");
    CHECK(host->started->group == "invites");
    CHECK(host->started->then == "e2e");
    CHECK(host->started->open);
    CHECK_THAT(started, ContainsSubstring(R"("prompt_cache":"shared")"));
    CHECK_THAT(started, ContainsSubstring("no need to wait"));

    // Strict decoding sends every optional field as null.
    host->started.reset();
    std::ignore = tool.execute(
        R"({"action":"start","title":"t","task":"x","context":null,"cwd":null,"isolation":null,
            "base":null,"group":null,"then":null,"open":null,"forks":null,"timeout_seconds":null,
            "outcome":null,"summary":null,"artifacts":null,"verification":null})",
        context);
    REQUIRE(host->started.has_value());
    // The host chooses what a fork inherits unless the model says.
    CHECK_FALSE(host->started->inheritance.has_value());
    CHECK_FALSE(host->started->at.has_value());
    CHECK(host->started->isolation == forks::Isolation::automatic);
    CHECK(host->started->base.empty());
    CHECK(host->started->group.empty());

    host->started.reset();
    std::ignore = tool.execute(R"({"action":"start","title":"t","task":"x","at":-2})", context);
    REQUIRE(host->started.has_value());
    CHECK(host->started->at == -2);
    for (const auto* bad : {R"("at":0)", R"("at":1.5)", R"("at":"-2")", R"("at":5000000000)"}) {
        CAPTURE(bad);
        CHECK_THAT(tool.execute(std::format(R"({{"action":"start","title":"t","task":"x",{}}})", bad),
                                context),
                   ContainsSubstring("1 the first, -1 the latest"));
    }
    CHECK_THAT(tool.execute(
                   R"({"action":"start","title":"t","task":"x","context":"none","at":1})", context),
               ContainsSubstring("context none inherits none"));

    CHECK_THAT(tool.execute(R"({"action":"start","task":"x"})", context),
               ContainsSubstring("'start' requires 'title'"));
    CHECK_THAT(tool.execute(R"({"action":"start","title":"t","task":"x","context":"most"})", context),
               ContainsSubstring("full, answers or none"));
    CHECK_THAT(tool.execute(R"({"action":"start","title":"t","task":"x","base":3})", context),
               ContainsSubstring("'base' must be a string"));
    CHECK_THAT(tool.execute(R"({"action":"wait","group":"g","forks":["a"]})", context),
               ContainsSubstring("not both"));
    CHECK_THAT(tool.execute(R"({"action":"wait","timeout_seconds":0})", context),
               ContainsSubstring("from 1 to 3600"));
    CHECK_THAT(tool.execute(R"({"action":"deliver","outcome":"abandoned","summary":"s"})", context),
               ContainsSubstring("done or blocked"));
    CHECK_THAT(tool.execute(R"({"action":"merge"})", context),
               ContainsSubstring("start, status, wait, tell, deliver, resume or land"));
    // Only the exact spelling the permission gate asks about starts a fork.
    host->started.reset();
    CHECK_THAT(tool.execute(R"({"action":"start ","title":"t","task":"x"})", context),
               ContainsSubstring("start, status, wait, tell, deliver, resume or land"));
    CHECK_FALSE(host->started.has_value());
    CHECK_THAT(tool.execute(R"({"action":"start","title":"t","task":"x","model":"m"})", context),
               ContainsSubstring("Unknown argument"));

    host->turn = std::make_shared<core::power::WakeHold>(nullptr, "turn");
    const auto waited = [&] {
        const core::power::WorkingFor working(host->turn);
        return tool.execute(R"({"action":"wait","forks":["a","b"],"timeout_seconds":5})", context);
    }();
    // The turn waits for the forks rather than working while they run.
    CHECK(host->turn_waited_on_delegates);
    CHECK_FALSE(host->turn->waiting_on_delegates());
    REQUIRE(host->waited.has_value());
    CHECK(host->waited->forks == std::vector<std::string>{"a", "b"});
    CHECK(host->waited->timeout == std::chrono::seconds(5));
    CHECK_THAT(waited, ContainsSubstring(R"("report":"[Fork report]")"));
    // The report holds each delivery: the fork's entry does not repeat it.
    CHECK_THAT(waited, ContainsSubstring(R"("state":"done")"));
    CHECK(waited.find("the delivered summary") == std::string::npos);

    const auto landed = tool.execute(
        R"({"action":"land","forks":["a","b"],"land_as":"merge"})", context);
    REQUIRE(host->landed.has_value());
    CHECK(host->landed->forks == std::vector<std::string>{"a", "b"});
    CHECK(host->landed->how == forks::Landing::merge);
    CHECK_THAT(landed, ContainsSubstring(R"("files":["src/a.cpp"])"));
    CHECK_THAT(landed, ContainsSubstring(R"("error":"does not apply cleanly")"));
    CHECK_THAT(landed, ContainsSubstring("Landing stopped"));
    host->landed.reset();
    std::ignore = tool.execute(R"({"action":"land"})", context);
    REQUIRE(host->landed.has_value());
    CHECK(host->landed->how == forks::Landing::changes);
    CHECK_THAT(tool.execute(R"({"action":"land","land_as":"rebase"})", context),
               ContainsSubstring("changes or merge"));
    CHECK_THAT(tool.execute(R"({"action":"land","group":"g","forks":["a"]})", context),
               ContainsSubstring("not both"));

    const auto delivered = tool.execute(
        R"({"action":"deliver","outcome":"blocked","summary":"needs a key","artifacts":"branch x"})",
        context);
    REQUIRE(host->delivered.has_value());
    CHECK(host->delivered->outcome == forks::Outcome::blocked);
    CHECK(host->delivered->artifacts == "branch x");
    CHECK_THAT(delivered, ContainsSubstring(R"("delivered":true)"));
}

TEST_CASE("A finished fork says how it checked its work", "[fork][tool]") {
    auto host = std::make_shared<RecordingHost>();
    core::tools::ForkTool tool;
    tool.set_host(host);
    const auto context = test_support::make_session_context(
        {.primary = fs::temp_directory_path()}, core::context::SessionTransport::cli, "f1");
    const auto deliver = [&](std::string_view verification) {
        return tool.execute(std::format(
            R"({{"action":"deliver","outcome":"done","summary":"s","verification":{}}})", verification),
            context);
    };
    for (const auto* missing : {"null", "\"\"", "\" TBD \"", "\"n/a\"", "\"Not verified.\""}) {
        CAPTURE(missing);
        CHECK_THAT(deliver(missing), ContainsSubstring("requires 'verification'"));
        CHECK_FALSE(host->delivered.has_value());
    }
    std::ignore = deliver("\"Not verified: no device here.\"");
    REQUIRE(host->delivered.has_value());
    CHECK(host->delivered->verification == "Not verified: no device here.");
}

TEST_CASE("fork tell hands forks a message and says who has it", "[fork][tool][tell]") {
    auto host = std::make_shared<RecordingHost>();
    core::tools::ForkTool tool;
    tool.set_host(host);
    const auto context = test_support::make_session_context(
        {.primary = fs::temp_directory_path()}, core::context::SessionTransport::cli, "parent01");

    const auto out = tool.execute(
        R"({"action":"tell","message":"The API is v2.","forks":["a","b","c"]})", context);
    REQUIRE(host->told.has_value());
    CHECK(host->told->message == "The API is v2.");
    CHECK(host->told->forks == std::vector<std::string>{"a", "b", "c"});
    CHECK_THAT(out, ContainsSubstring(R"("fork_id":"a","title":"a","told":true,"running":true)"));
    CHECK_THAT(out, ContainsSubstring(R"("told":false,"error":"it already delivered")"));
    CHECK_THAT(out, ContainsSubstring("resume it"));

    CHECK_THAT(tool.execute(R"({"action":"tell"})", context),
               ContainsSubstring("'tell' requires 'message'"));
    CHECK_THAT(tool.execute(R"({"action":"tell","message":"m","group":"g","forks":["a"]})", context),
               ContainsSubstring("not both"));
}

TEST_CASE("fork resume continues halted forks and reports each", "[fork][tool][resume]") {
    auto host = std::make_shared<RecordingHost>();
    core::tools::ForkTool tool;
    tool.set_host(host);
    const auto context = test_support::make_session_context(
        {.primary = fs::temp_directory_path()}, core::context::SessionTransport::cli, "parent01");

    const auto out = tool.execute(R"({"action":"resume","forks":["a","d"]})", context);
    REQUIRE(host->resumed_order.has_value());
    CHECK(host->resumed_order->forks == std::vector<std::string>{"a", "d"});
    CHECK_THAT(out, ContainsSubstring(R"("action":"resume")"));
    CHECK_THAT(out, ContainsSubstring(R"("fork_id":"a","title":"a","resumed":true)"));
    CHECK_THAT(out, ContainsSubstring(R"("fork_id":"b","title":"b","state":"running")"));
    CHECK_THAT(out, ContainsSubstring(R"("fork_id":"c","title":"c","state":"delivered")"));
    CHECK_THAT(out, ContainsSubstring("its thread is not open"));
    CHECK_THAT(out, ContainsSubstring("continue their assignment"));

    // A group selection reaches the host too; both empty resumes every halt.
    std::ignore = tool.execute(R"({"action":"resume","group":"g"})", context);
    CHECK(host->resumed_order->group == "g");
    std::ignore = tool.execute(R"({"action":"resume"})", context);
    CHECK(host->resumed_order->group.empty());
    CHECK(host->resumed_order->forks.empty());

    // group and forks together are refused, as for wait and land.
    CHECK_THAT(tool.execute(R"({"action":"resume","group":"g","forks":["a"]})", context),
               ContainsSubstring("not both"));
}

TEST_CASE("A halted fork's state says why it stopped", "[fork][tool][liveness]") {
    auto host = std::make_shared<RecordingHost>();
    core::tools::ForkTool tool;
    tool.set_host(host);
    const auto context = test_support::make_session_context(
        {.primary = fs::temp_directory_path()}, core::context::SessionTransport::cli, "parent01");

    const auto view = [](forks::Halt halt, std::string detail) {
        return forks::ForkView{
            .member = forks::Member{.child = forks::Child{.session_id = "a", .title = "a", .group = "g"}},
            .halt = halt,
            .halt_detail = std::move(detail),
        };
    };
    host->status_report.forks = {view(forks::Halt::quota, "back 15:30"),
                                 view(forks::Halt::asking, {}),
                                 view(forks::Halt::failed, {})};
    const auto status = tool.execute(R"({"action":"status"})", context);
    CHECK_THAT(status, ContainsSubstring(R"("state":"quota","halt_detail":"back 15:30")"));
    CHECK_THAT(status, ContainsSubstring(R"("state":"asking")"));
    CHECK_THAT(status, ContainsSubstring(R"("state":"failed")"));

    // A stopped wait names the reasons and points at resume.
    host->wait_result = forks::WaitResult{
        .stopped = true,
        .forks = {view(forks::Halt::failed, {})},
    };
    const auto waited = tool.execute(R"({"action":"wait"})", context);
    CHECK_THAT(waited, ContainsSubstring(R"("stopped":true)"));
    CHECK_THAT(waited, ContainsSubstring("resume"));
    CHECK_THAT(waited, ContainsSubstring("failed, quota, asking, idle or closed"));
}

TEST_CASE("Halt notices read as one line and a report the parent can act on", "[fork][messages][halt]") {
    const auto view = [](std::string title, forks::Halt halt, std::string detail) {
        return forks::ForkView{
            .member = forks::Member{.child = forks::Child{.session_id = "a", .title = std::move(title)}},
            .halt = halt,
            .halt_detail = std::move(detail),
        };
    };
    CHECK(forks::halt_phrase(view("x", forks::Halt::failed, {})) == "its turn ended on an error");
    CHECK_THAT(forks::halt_phrase(view("x", forks::Halt::quota, "back 15:30")),
               ContainsSubstring("back 15:30"));
    CHECK_THAT(forks::halt_phrase(view("x", forks::Halt::asking, {})), ContainsSubstring("waits for the user"));
    CHECK(forks::halt_phrase(forks::ForkView{}).empty());  // running or delivered

    const std::vector<forks::ForkView> halted = {view("video", forks::Halt::quota, "back 15:30"),
                                                 view("audio", forks::Halt::failed, {})};
    const auto report = forks::halt_report_text(halted);
    CHECK_THAT(report, ContainsSubstring("[Fork notice]"));
    CHECK_THAT(report, ContainsSubstring("not from the user"));
    CHECK_THAT(report, ContainsSubstring("\"video\""));
    CHECK_THAT(report, ContainsSubstring("\"audio\""));
    CHECK_THAT(report, ContainsSubstring("resume"));
    const auto notice = forks::halt_notice(halted);
    CHECK_THAT(notice, ContainsSubstring("Forks stopped:"));
    CHECK_THAT(notice, ContainsSubstring("video (quota)"));
    CHECK_THAT(notice, ContainsSubstring("audio (failed)"));
    CHECK_THAT(forks::resume_prompt(), ContainsSubstring("continue the assignment"));
}

TEST_CASE("Starting or landing a fork asks the user", "[fork][tool][permissions]") {
    using core::agent::PermissionProfile;
    using core::agent::needs_permission;
    const auto fork = core::tools::names::kFork;
    for (const auto profile : {PermissionProfile::Interactive, PermissionProfile::Standard,
                               PermissionProfile::Restricted}) {
        CHECK(needs_permission(fork, profile, R"({"action":"start","title":"t","task":"x"})"));
        CHECK(needs_permission(fork, profile, R"({"action":"land"})"));
        CHECK_FALSE(needs_permission(fork, profile, R"({"action":"status"})"));
        CHECK_FALSE(needs_permission(fork, profile, R"({"action":"wait"})"));
        CHECK_FALSE(needs_permission(fork, profile, R"({"action":"tell","message":"m"})"));
        CHECK_FALSE(needs_permission(fork, profile, R"({"action":"deliver","outcome":"done"})"));
    }
    CHECK_FALSE(needs_permission(fork, PermissionProfile::Autonomous, R"({"action":"start"})"));
    CHECK_FALSE(needs_permission(fork, PermissionProfile::Autonomous, R"({"action":"land"})"));
}

TEST_CASE("fork calls run beside the rest of a batch", "[fork][tool]") {
    const auto context = test_support::make_session_context(
        {.primary = fs::temp_directory_path()}, core::context::SessionTransport::cli, "s");
    core::llm::ToolCall call{.id = "c", .function = {.name = "fork", .arguments = R"({"action":"wait"})"}};
    CHECK(core::agent::plan_tool_call(call, context).accesses.empty());
    // Landing writes into a checkout, so it runs alone.
    call.function.arguments = R"({"action":"land"})";
    const auto landing = core::agent::plan_tool_call(call, context).accesses;
    REQUIRE(landing.size() == 1);
    CHECK(landing[0].kind == core::agent::ToolAccess::Kind::All);
    CHECK(core::changes::mutation_scope("fork", R"({"action":"land"})", context, {}).unbounded);
    CHECK(core::changes::mutation_scope("fork", R"({"action":"wait"})", context, {}).empty());
}

// ── Worktrees ─────────────────────────────────────────────────────────────────

TEST_CASE("A fork's worktree starts from the user's uncommitted work on its own branch",
          "[fork][worktree]") {
    TempDir dir;
    const auto repo = dir.root / "repo";
    fs::create_directories(repo / ".filo");
    REQUIRE(sh(std::format("git -C '{}' init -q", repo.string())) == 0);
    { std::ofstream(repo / "a.txt") << "committed\n"; }
    { std::ofstream(repo / ".gitignore") << ".filo/\n"; }
    { std::ofstream(repo / ".filo" / "recipes.json") << "{}"; }
    REQUIRE(sh(std::format("git -C '{}' add -A && git -C '{}' -c user.email=t@t -c user.name=t "
                           "-c commit.gpgsign=false commit -qm init",
                           repo.string(), repo.string())) == 0);
    { std::ofstream(repo / "a.txt") << "uncommitted\n"; }

    CHECK(core::scm::checkout_root(repo / ".filo") == core::workspace::SessionWorkspace::normalize_path(repo));
    CHECK(core::scm::checkout_root(dir.root).empty());

    const auto root = dir.root / "worktrees" / "repo-1";
    REQUIRE(core::scm::add_branch_worktree(repo, root, "filo/fork-test-1", "").has_value());
    std::ifstream seeded(root / "a.txt");
    std::string line;
    std::getline(seeded, line);
    CHECK(line == "uncommitted");
    CHECK(fs::exists(root / ".filo" / "recipes.json"));
    CHECK(sh(std::format("git -C '{}' rev-parse --verify -q filo/fork-test-1", repo.string())) == 0);
    // The seeded change stays uncommitted, for the fork's branch to decide.
    CHECK(sh(std::format("git -C '{}' diff --quiet", root.string())) != 0);

    CHECK_THAT(core::scm::add_branch_worktree(repo, root, "filo/other", "").error(),
               ContainsSubstring("already exists"));

    // An existing branch is refused before git runs, and stays as it was.
    const auto taken = dir.root / "worktrees" / "repo-2";
    REQUIRE(sh(std::format("git -C '{}' branch filo/taken", repo.string())) == 0);
    CHECK_THAT(core::scm::add_branch_worktree(repo, taken, "filo/taken", "").error(),
               ContainsSubstring("Branch filo/taken already exists"));
    CHECK_FALSE(fs::exists(taken));
    CHECK(sh(std::format("git -C '{}' rev-parse --verify -q refs/heads/filo/taken",
                         repo.string())) == 0);

    // A checkout that fails after `-b` made the branch leaves no branch behind.
    const auto failed = dir.root / "worktrees" / "repo-3";
    REQUIRE(sh(std::format("git -C '{}' config filter.broken.smudge false && "
                           "git -C '{}' config filter.broken.required true",
                           repo.string(), repo.string())) == 0);
    { std::ofstream(repo / ".git" / "info" / "attributes") << "*.txt filter=broken\n"; }
    CHECK_THAT(core::scm::add_branch_worktree(repo, failed, "filo/fork-failed-3", "").error(),
               ContainsSubstring("could not add the worktree"));
    CHECK_FALSE(fs::exists(failed));
    CHECK(sh(std::format("git -C '{}' rev-parse --verify -q refs/heads/filo/fork-failed-3",
                         repo.string())) != 0);
    fs::remove(repo / ".git" / "info" / "attributes");

    core::scm::remove_branch_worktree(repo, root, "filo/fork-test-1");
    CHECK_FALSE(fs::exists(root));
    CHECK(sh(std::format("git -C '{}' rev-parse --verify -q filo/fork-test-1", repo.string())) != 0);
}

TEST_CASE("A fork's worktree from a base is a clean branch with no upstream", "[fork][worktree]") {
    TempDir dir;
    const auto upstream = dir.root / "upstream.git";
    const auto repo = dir.root / "repo";
    const auto git = [](const fs::path& at, std::string_view args) {
        return sh(std::format("git -C '{}' -c user.email=t@t -c user.name=t "
                              "-c commit.gpgsign=false -c tag.gpgsign=false {}",
                              at.string(), args));
    };
    const auto first_line = [](const fs::path& file) {
        std::ifstream in(file);
        std::string line;
        std::getline(in, line);
        return line;
    };
    REQUIRE(sh(std::format("git init -q --bare '{}'", upstream.string())) == 0);
    REQUIRE(sh(std::format("git init -q '{}'", repo.string())) == 0);
    { std::ofstream(repo / "a.txt") << "upstream\n"; }
    REQUIRE(git(repo, "add -A") == 0);
    REQUIRE(git(repo, "commit -qm first") == 0);
    REQUIRE(git(repo, "tag no-ignore") == 0);
    { std::ofstream(repo / ".gitignore") << ".filo/\n"; }
    REQUIRE(git(repo, "add -A") == 0);
    REQUIRE(git(repo, "commit -qm ignore") == 0);
    REQUIRE(git(repo, std::format("remote add upstream '{}'", upstream.string())) == 0);
    REQUIRE(git(repo, "push -q upstream HEAD:refs/heads/main") == 0);
    REQUIRE(git(repo, "fetch -q upstream") == 0);
    // The user's own work, which a branch for a pull request must not carry:
    // a local commit, an uncommitted change and Filo's configuration.
    { std::ofstream(repo / "a.txt") << "local commit\n"; }
    REQUIRE(git(repo, "commit -qam local") == 0);
    { std::ofstream(repo / "a.txt") << "uncommitted\n"; }
    fs::create_directories(repo / ".filo");
    { std::ofstream(repo / ".filo" / "recipes.json") << "{}"; }

    const auto root = dir.root / "worktrees" / "repo-1";
    REQUIRE(core::scm::add_branch_worktree(repo, root, "filo/fork-pr-1", "upstream/main").has_value());
    CHECK(first_line(root / "a.txt") == "upstream");
    CHECK(sh(std::format("test \"$(git -C '{}' rev-parse HEAD)\" = \"$(git -C '{}' rev-parse upstream/main)\"",
                         root.string(), repo.string())) == 0);
    CHECK(sh(std::format("test -z \"$(git -C '{}' status --porcelain)\"", root.string())) == 0);
    // A plain `git push` cannot aim at the base the branch came from.
    CHECK(git(root, "rev-parse --verify -q '@{upstream}'") != 0);
    // The base ignores `.filo/`, so the configuration comes along and stays out of commits.
    CHECK(fs::exists(root / ".filo" / "recipes.json"));
    // The user's checkout is as it was.
    CHECK(first_line(repo / "a.txt") == "uncommitted");

    // Where the base does not ignore `.filo/`, the configuration stays behind.
    const auto bare = dir.root / "worktrees" / "repo-2";
    REQUIRE(core::scm::add_branch_worktree(repo, bare, "filo/fork-pr-2", "no-ignore").has_value());
    CHECK_FALSE(fs::exists(bare / ".filo"));
    CHECK(sh(std::format("test -z \"$(git -C '{}' status --porcelain)\"", bare.string())) == 0);

    // A base the repository does not have, or one that reads like an option,
    // is refused before anything is created.
    const auto refused = dir.root / "worktrees" / "repo-3";
    for (const auto* base : {"upstream/nope", "--orphan"}) {
        CAPTURE(base);
        CHECK_THAT(core::scm::add_branch_worktree(repo, refused, "filo/fork-x-3", base).error(),
                   ContainsSubstring("is not a commit"));
    }
    CHECK_FALSE(fs::exists(refused));
    CHECK(git(repo, "rev-parse --verify -q filo/fork-x-3") != 0);

    core::scm::remove_branch_worktree(repo, root, "filo/fork-pr-1");
    core::scm::remove_branch_worktree(repo, bare, "filo/fork-pr-2");
}

TEST_CASE("A landing reads as one line, however many forks landed", "[fork][messages][land]") {
    forks::LandReport one{.forks = {{.fork_id = "a", .title = "Export", .checkout = "/w", .landed = true,
                                     .files = {"x.cpp"}}}};
    CHECK(forks::landing_summary(one) == "Landed “Export” (1 file) in /w.");
    forks::LandReport stopped{.forks = {
        {.fork_id = "a", .title = "One", .checkout = "/w", .landed = true, .files = {"a", "b"}},
        {.fork_id = "b", .title = "Two", .checkout = "/w", .landed = true, .files = {"c"}},
        {.fork_id = "c", .title = "Three", .checkout = "/w", .landed = false, .error = "it conflicts"},
    }};
    CHECK(forks::landing_summary(stopped) == "Landed 2 forks (3 files) in /w. “Three” did not land: it conflicts");
}
