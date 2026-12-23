#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "core/fork/ConversationFork.hpp"
#include "core/scm/BranchWorktree.hpp"
#include "core/scm/MainCheckout.hpp"
#include "core/workspace/SessionWorkspace.hpp"
#include "tui/ThreadForker.hpp"
#include "tui/WorkActivity.hpp"

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <future>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <unistd.h>

using Catch::Matchers::ContainsSubstring;
namespace forks = core::fork;
namespace fs = std::filesystem;
using core::workspace::SessionWorkspace;
using tui::ThreadForker;
using tui::ThreadRuntime;

namespace {

[[nodiscard]] fs::path canonical_path(const fs::path& path) { return SessionWorkspace::normalize_path(path); }

/// Threads and sessions as a test sees them: every port call lands here.
struct World {
    fs::path root = fs::temp_directory_path()
        / std::format("filo_forker_{}_{}", ::getpid(),
                      std::chrono::steady_clock::now().time_since_epoch().count());
    tui::ThreadRuntimeRegistry threads;
    std::mutex mutex;
    std::map<std::string, core::workspace::WorkspaceSnapshot> workspaces;
    std::map<std::string, std::vector<core::llm::Message>> histories;
    std::map<std::string, core::session::SessionData> saved;
    /// The session each fork's thread opened with.
    std::map<std::string, core::session::SessionData> opened;
    std::map<std::string, std::vector<std::string>> prompts;
    std::map<std::string, std::vector<core::llm::Message>> told;
    std::map<std::string, std::vector<std::string>> lines;
    std::vector<std::string> shown;
    /// (parent, fork) of each share_prompt call.
    std::vector<std::pair<std::string, std::string>> shared_prompts;
    /// Liveness the host reports per fork (failed, waiting, quota).
    std::map<std::string, forks::TurnSignals> signal_table;
    /// Fork ids resume reopened from a saved session.
    std::vector<std::string> reopened;
    /// (parent, fork) of each adopt_model call.
    std::vector<std::pair<std::string, std::string>> adopted;
    bool accepts_mid_turn = false;
    bool open_fails = false;
    int ids = 0;
    int clock = 0;
    std::unique_ptr<ThreadForker> forker;

    World() {
        fs::create_directories(root / "backend");
        fs::create_directories(root / "frontend");
        forker = std::make_unique<ThreadForker>(threads, port());
    }
    ~World() {
        forker->close();
        std::error_code ec;
        fs::remove_all(root, ec);
    }

    ThreadRuntime::Ptr add_thread(const std::string& id, core::workspace::WorkspaceSnapshot workspace,
                                  forks::Lineage forks = {}) {
        auto runtime = std::make_shared<ThreadRuntime>(
            tui::ThreadRuntimeMetadata{.session_id = id, .thread_name = id, .forks = std::move(forks)},
            nullptr, std::make_shared<ThreadRuntime::Messages>(), nullptr);
        {
            std::lock_guard lock(mutex);
            workspaces[id] = std::move(workspace);
            histories[id] = {core::llm::Message{.role = "user", .content = "Plan the invites feature."}};
        }
        REQUIRE(threads.insert(runtime));
        return runtime;
    }

    ThreadRuntime::Ptr parent() {
        return add_thread("parent01", {.primary = root / "backend", .additional = {root / "frontend"}});
    }

    ThreadForker::Port port() {
        return ThreadForker::Port{
            .snapshot = [this](const ThreadRuntime::Ptr& runtime) -> std::optional<core::session::SessionData> {
                std::lock_guard lock(mutex);
                const auto metadata = runtime->metadata();
                core::session::SessionData data;
                data.session_id = metadata.session_id;
                data.working_dir = workspaces[metadata.session_id].primary.string();
                data.messages = histories[metadata.session_id];
                data.forks = metadata.forks;
                return data;
            },
            .workspace = [this](const ThreadRuntime::Ptr& runtime) {
                std::lock_guard lock(mutex);
                return SessionWorkspace(workspaces[runtime->session_id()]);
            },
            .load = [this](std::string_view id) -> std::optional<core::session::SessionData> {
                std::lock_guard lock(mutex);
                const auto it = saved.find(std::string(id));
                if (it == saved.end()) return std::nullopt;
                return it->second;
            },
            .open = [this](const core::session::SessionData& data,
                           const core::workspace::WorkspaceSnapshot& workspace,
                           const ThreadRuntime::Ptr&) -> std::expected<ThreadRuntime::Ptr, std::string> {
                if (open_fails) return std::unexpected("no provider");
                auto runtime = std::make_shared<ThreadRuntime>(
                    tui::ThreadRuntimeMetadata{.session_id = data.session_id,
                                               .thread_name = data.name,
                                               .forks = data.forks},
                    nullptr, std::make_shared<ThreadRuntime::Messages>(), nullptr);
                {
                    std::lock_guard lock(mutex);
                    workspaces[data.session_id] = workspace;
                    histories[data.session_id] = data.messages;
                    opened[data.session_id] = data;
                }
                if (!threads.insert(runtime)) return std::unexpected("duplicate");
                return runtime;
            },
            .submit = [this](const ThreadRuntime::Ptr& runtime, std::string prompt) {
                std::lock_guard lock(mutex);
                prompts[runtime->session_id()].push_back(std::move(prompt));
                // As Filo does: a prompt starts a turn, or queues behind one.
                static_cast<void>(runtime->begin_turn());
            },
            .tell = [this](const ThreadRuntime::Ptr& runtime, core::llm::Message message) {
                std::lock_guard lock(mutex);
                if (runtime->turn_active() && !accepts_mid_turn) return false;
                told[runtime->session_id()].push_back(std::move(message));
                return true;
            },
            .save = [](const ThreadRuntime::Ptr&) {},
            .notify = [this](const ThreadRuntime::Ptr& runtime, std::string line) {
                std::lock_guard lock(mutex);
                lines[runtime->session_id()].push_back(std::move(line));
            },
            .show = [this](const ThreadRuntime::Ptr& runtime) {
                std::lock_guard lock(mutex);
                shown.push_back(runtime->session_id());
            },
            .share_prompt = [this](const ThreadRuntime::Ptr& parent, const ThreadRuntime::Ptr& fork) {
                std::lock_guard lock(mutex);
                shared_prompts.emplace_back(parent->session_id(), fork->session_id());
            },
            .signals = [this](std::string_view id) {
                std::lock_guard lock(mutex);
                const auto it = signal_table.find(std::string(id));
                return it == signal_table.end() ? forks::TurnSignals{} : it->second;
            },
            .reopen = [this](std::string_view id, const ThreadRuntime::Ptr&)
                -> std::expected<ThreadRuntime::Ptr, std::string> {
                std::lock_guard lock(mutex);
                reopened.push_back(std::string(id));
                const auto it = saved.find(std::string(id));
                if (it == saved.end()) return std::unexpected("gone");
                const auto& data = it->second;
                auto runtime = std::make_shared<ThreadRuntime>(
                    tui::ThreadRuntimeMetadata{.session_id = data.session_id,
                                               .thread_name = data.name,
                                               .forks = data.forks},
                    nullptr, std::make_shared<ThreadRuntime::Messages>(), nullptr);
                histories[data.session_id] = data.messages;
                opened[data.session_id] = data;
                if (!threads.insert(runtime)) return std::unexpected("duplicate");
                return runtime;
            },
            .adopt_model = [this](const ThreadRuntime::Ptr& parent, const ThreadRuntime::Ptr& fork) {
                std::lock_guard lock(mutex);
                adopted.emplace_back(parent->session_id(), fork->session_id());
            },
            .worktrees_dir = root / "worktrees",
            .now = [this] { return std::format("t{}", ++clock); },
            .new_id = [this] { return std::format("fork{:04}", ++ids); },
            .stopped_grace = std::chrono::milliseconds(200),
        };
    }

    std::vector<std::string> prompts_of(const std::string& id) {
        std::lock_guard lock(mutex);
        return prompts[id];
    }
    std::vector<core::llm::Message> told_to(const std::string& id) {
        std::lock_guard lock(mutex);
        return told[id];
    }
};

forks::StartOrder order(std::string title, std::string cwd = {}, std::string group = {},
                       std::string then = {}) {
    return forks::StartOrder{.title = std::move(title), .task = "Do the work.",
                            .working_dir = std::move(cwd), .group = std::move(group),
                            .then = std::move(then)};
}

forks::DeliverOrder done(std::string summary) {
    return forks::DeliverOrder{.outcome = forks::Outcome::done, .summary = std::move(summary)};
}

int sh(const std::string& command) { return std::system((command + " >/dev/null 2>&1").c_str()); }

} // namespace

TEST_CASE("A fork opens as its own thread, inherits the conversation and starts on its assignment",
          "[fork][forker]") {
    World world;
    const auto parent = world.parent();

    const auto started = world.forker->start("parent01", order("frontend: invites", "../frontend"));
    REQUIRE(started.has_value());
    CHECK(started->fork_id == "fork0001");
    CHECK(started->thread == "frontend: invites");
    CHECK(started->working_dir == canonical_path(world.root / "frontend").string());
    CHECK(started->isolation == forks::Isolation::shared);
    CHECK(started->inherited_messages == 1);
    // Another directory means another system prompt: nothing to share.
    CHECK_FALSE(started->cache_shared);
    CHECK_THAT(started->cache_note, ContainsSubstring("another directory"));
    // So it inherits requests and answers, unless the model asks for more.
    CHECK(started->inheritance == forks::Inheritance::answers);
    CHECK(started->inheritance_chosen);
    CHECK_THAT(world.prompts_of("fork0001").at(0),
               ContainsSubstring("`conversation` action read, session_id parent01"));
    CHECK(world.shared_prompts.empty());

    const auto fork_thread = world.threads.find("fork0001");
    REQUIRE(fork_thread);
    const auto origin = fork_thread->metadata().forks.origin;
    REQUIRE(origin.has_value());
    CHECK(origin->parent_id == "parent01");
    CHECK(origin->cache_key.empty());
    {
        std::lock_guard lock(world.mutex);
        const auto& workspace = world.workspaces["fork0001"];
        CHECK(workspace.primary == canonical_path(world.root / "frontend"));
        CHECK(std::ranges::contains(workspace.additional, canonical_path(world.root / "backend")));
    }
    const auto prompts = world.prompts_of("fork0001");
    REQUIRE(prompts.size() == 1);
    CHECK_THAT(prompts[0], ContainsSubstring("[Fork assignment]"));
    CHECK_THAT(prompts[0], ContainsSubstring("## frontend: invites\nDo the work."));

    const auto children = parent->metadata().forks.children;
    REQUIRE(children.size() == 1);
    CHECK(children[0].session_id == "fork0001");
    CHECK(children[0].group == "fork0001");  // reports on its own

    // In the parent's own directory the whole conversation is the same prompt.
    const auto same = world.forker->start("parent01", order("refactor"));
    REQUIRE(same.has_value());
    CHECK(same->cache_shared);
    CHECK(same->inheritance == forks::Inheritance::full);
    CHECK(world.threads.find(same->fork_id)->metadata().forks.origin->cache_key == "parent01");
    // Built from the parent's prompt, so the provider finds it in its cache.
    CHECK(world.shared_prompts
          == std::vector<std::pair<std::string, std::string>>{{"parent01", same->fork_id}});
    CHECK(world.shown.empty());

    // Asked for less, it starts a cache of its own and takes nothing of the parent's prompt.
    auto partial = order("partial");
    partial.inheritance = forks::Inheritance::answers;
    const auto answers = world.forker->start("parent01", partial);
    REQUIRE(answers.has_value());
    CHECK_FALSE(answers->cache_shared);
    CHECK_FALSE(answers->inheritance_chosen);
    CHECK(world.shared_prompts.size() == 1);
}

TEST_CASE("A fork from an earlier turn leaves the later turns out", "[fork][forker][at]") {
    World world;
    world.parent();
    {
        std::lock_guard lock(world.mutex);
        world.histories["parent01"] = {
            core::llm::Message{.role = "user", .content = "Plan the invites feature."},
            core::llm::Message{.role = "assistant", .content = "Plan ready."},
            core::llm::Message{.role = "user", .content = "Try websockets."},
            core::llm::Message{.role = "assistant", .content = "A dead end."},
            core::llm::Message{.role = "user", .content = "Fork from the plan."},
        };
    }

    auto from_plan = order("polling");
    from_plan.at = -3;
    const auto started = world.forker->start("parent01", from_plan);
    REQUIRE(started.has_value());
    CHECK(started->inherited_messages == 2);
    CHECK(started->kept_prompts == 1);
    CHECK(started->prompts == 3);
    CHECK(started->last_kept_prompt == "Plan the invites feature.");
    CHECK(started->first_dropped_prompt == "Try websockets.");
    // The kept prefix is the start of what the parent sent, so the cache still serves it.
    CHECK(started->cache_shared);
    {
        std::lock_guard lock(world.mutex);
        CHECK(world.opened[started->fork_id].messages.back().content == "Plan ready.");
    }
    CHECK_THAT(world.prompts_of(started->fork_id).at(0), ContainsSubstring("up to its prompt 1 of 3"));

    auto too_far = order("nowhere");
    too_far.at = 4;
    CHECK_THAT(world.forker->start("parent01", too_far).error(), ContainsSubstring("1 to 3"));
    CHECK(world.threads.find("fork0002") == nullptr);
    CHECK(world.threads.find("parent01")->metadata().forks.children.size() == 1);

    // A dropped turn that changed the task state: the parent's prompt would
    // tell the fork the newer state, so it writes its own.
    {
        std::lock_guard lock(world.mutex);
        world.histories["parent01"].insert(
            world.histories["parent01"].begin() + 3,
            core::llm::Message{.role = "user",
                               .content = "[Task State Update]\nNo goal or task plan is active.",
                               .synthetic = true});
    }
    const auto before_update = world.forker->start("parent01", from_plan);
    REQUIRE(before_update.has_value());
    CHECK_FALSE(before_update->cache_shared);
    CHECK_THAT(before_update->cache_note, ContainsSubstring("settings or task state"));
    CHECK(world.shared_prompts.size() == 1);
}

TEST_CASE("A fork refuses directories outside the workspace and does not fork again",
          "[fork][forker]") {
    World world;
    world.parent();
    CHECK_THAT(world.forker->start("parent01", order("x", "/")).error(),
               ContainsSubstring("outside the workspace"));
    CHECK_THAT(world.forker->start("parent01", order("x", "missing")).error(),
               ContainsSubstring("not an existing directory"));
    CHECK_THAT(world.forker->start("nobody01", order("x")).error(),
               ContainsSubstring("open as a thread"));

    const auto started = world.forker->start("parent01", order("child"));
    REQUIRE(started.has_value());
    CHECK_THAT(world.forker->start(started->fork_id, order("grandchild")).error(),
               ContainsSubstring("cannot start forks"));
    CHECK_THAT(world.forker->deliver("parent01", done("x")).error(),
               ContainsSubstring("Only a fork delivers"));
}

TEST_CASE("Forks of a group join their parent once, with its follow-up", "[fork][forker]") {
    World world;
    const auto parent = world.parent();
    REQUIRE(world.forker->start("parent01", order("backend", {}, "invites", "Run the e2e.")));
    REQUIRE(world.forker->start("parent01", order("frontend", "../frontend", "invites")));

    const auto first = world.forker->deliver("fork0001", done("API added"));
    REQUIRE(first.has_value());
    CHECK(first->parent_present);
    CHECK(world.prompts_of("parent01").empty());  // frontend is still working
    CHECK_THAT(world.lines["fork0001"].back(), ContainsSubstring("Delivered to \"parent01\" (done)"));

    REQUIRE(world.forker->deliver("fork0002", done("Dialog added")));
    const auto prompts = world.prompts_of("parent01");
    REQUIRE(prompts.size() == 1);
    CHECK_THAT(prompts[0], ContainsSubstring("Every fork of group \"invites\" has delivered."));
    CHECK_THAT(prompts[0], ContainsSubstring("API added"));
    CHECK_THAT(prompts[0], ContainsSubstring("The follow-up you set for this join:\nRun the e2e."));
    CHECK_THAT(world.lines["parent01"].back(), ContainsSubstring("Starting the follow-up"));
    CHECK(parent->metadata().forks.groups.at(0).joined);

    // Nothing more to hear: reconciling again changes nothing.
    world.forker->reconcile(parent);
    CHECK(world.prompts_of("parent01").size() == 1);
    CHECK(world.told_to("parent01").empty());
}

TEST_CASE("A follow-up starts only once the parent is idle", "[fork][forker]") {
    World world;
    const auto parent = world.parent();
    REQUIRE(world.forker->start("parent01", order("only", {}, "g", "Merge it.")));
    REQUIRE(parent->begin_turn());
    REQUIRE(world.forker->deliver("fork0001", done("ready")));
    CHECK(world.prompts_of("parent01").empty());
    CHECK_FALSE(parent->metadata().forks.groups.at(0).joined);

    static_cast<void>(parent->finish_turn(true));
    world.forker->reconcile(parent);
    REQUIRE(world.prompts_of("parent01").size() == 1);
    CHECK_THAT(world.prompts_of("parent01")[0], ContainsSubstring("Merge it."));
}

TEST_CASE("News that finds the parent busy waits for its turn to end", "[fork][forker]") {
    World world;
    const auto parent = world.parent();
    REQUIRE(world.forker->start("parent01", order("side job")));
    REQUIRE(parent->begin_turn());

    REQUIRE(world.forker->deliver("fork0001", done("done on the side")));
    CHECK(world.told_to("parent01").empty());
    CHECK(parent->metadata().forks.children.at(0).announced == false);

    static_cast<void>(parent->finish_turn(true));
    world.forker->reconcile(parent);
    const auto told = world.told_to("parent01");
    REQUIRE(told.size() == 1);
    CHECK(told[0].synthetic);
    CHECK_THAT(told[0].content, ContainsSubstring("A fork you started has delivered."));
    CHECK(world.prompts_of("parent01").empty());  // no follow-up was asked for
    CHECK(parent->metadata().forks.children.at(0).announced);

    // A second delivery is news of its own.
    REQUIRE(world.forker->deliver("fork0001", forks::DeliverOrder{
        .outcome = forks::Outcome::blocked, .summary = "the user asked for more"}));
    REQUIRE(world.told_to("parent01").size() == 2);
    CHECK_THAT(world.told_to("parent01")[1].content, ContainsSubstring("delivered again"));
}

TEST_CASE("A delivery read through status is not reported again", "[fork][forker]") {
    World world;
    const auto parent = world.parent();
    REQUIRE(world.forker->start("parent01", order("alone")));
    REQUIRE(world.forker->start("parent01", order("one", {}, "pair")));
    REQUIRE(world.forker->start("parent01", order("two", "../frontend", "pair")));
    REQUIRE(parent->begin_turn());  // a turn that takes no message mid-way

    REQUIRE(world.forker->deliver("fork0001", done("alone finished")));
    REQUIRE(world.forker->deliver("fork0002", done("one finished")));
    const auto status = world.forker->status("parent01", {});
    REQUIRE(status.has_value());
    REQUIRE(status->forks.size() == 3);
    CHECK(status->forks[0].member.delivery->summary == "alone finished");

    static_cast<void>(parent->finish_turn(true));
    world.forker->reconcile(parent);
    CHECK(world.told_to("parent01").empty());

    // The pair joins once its other fork delivers, without repeating what
    // the status already showed.
    REQUIRE(world.forker->deliver("fork0003", done("two finished")));
    const auto told = world.told_to("parent01");
    REQUIRE(told.size() == 1);
    CHECK_THAT(told[0].content, ContainsSubstring("Every fork of group \"pair\" has delivered."));
    CHECK_THAT(told[0].content, ContainsSubstring("two finished"));
    CHECK_THAT(told[0].content, ContainsSubstring("You already read this delivery"));
    CHECK(told[0].content.find("one finished") == std::string::npos);
}

TEST_CASE("A status leaves a group's follow-up to start on its own", "[fork][forker]") {
    World busy;
    const auto waiting_parent = busy.parent();
    REQUIRE(busy.forker->start("parent01", order("only", {}, "g", "Merge it.")));
    REQUIRE(waiting_parent->begin_turn());
    REQUIRE(busy.forker->deliver("fork0001", done("ready")));
    REQUIRE(busy.forker->status("parent01", {}).has_value());
    CHECK_FALSE(waiting_parent->metadata().forks.groups.at(0).joined);
    static_cast<void>(waiting_parent->finish_turn(true));
    busy.forker->reconcile(waiting_parent);
    const auto prompts = busy.prompts_of("parent01");
    REQUIRE(prompts.size() == 1);
    CHECK_THAT(prompts[0], ContainsSubstring("Merge it."));
}

TEST_CASE("A parent can wait for its group and handle the join itself", "[fork][forker]") {
    World world;
    const auto parent = world.parent();
    REQUIRE(world.forker->start("parent01", order("a", {}, "g", "Integrate.")));
    REQUIRE(world.forker->start("parent01", order("b", "../frontend", "g")));
    REQUIRE(parent->begin_turn());  // a wait runs inside the parent's turn

    auto waiting = std::async(std::launch::async, [&] {
        return world.forker->wait("parent01", forks::WaitOrder{.group = "g",
                                                              .timeout = std::chrono::seconds(20)},
                                  [] { return false; });
    });
    REQUIRE(world.forker->deliver("fork0001", done("a done")));
    REQUIRE(world.forker->deliver("fork0002", done("b done")));
    const auto result = waiting.get();
    REQUIRE(result.has_value());
    CHECK(result->complete);
    CHECK(result->forks.size() == 2);
    CHECK_THAT(result->report, ContainsSubstring("a done"));
    CHECK_THAT(result->report, ContainsSubstring("The follow-up you set for this join:\nIntegrate."));

    // The wait heard the join: the conversation does not hear it twice, and
    // the follow-up does not start again once the turn ends.
    CHECK(parent->metadata().forks.groups.at(0).joined);
    static_cast<void>(parent->finish_turn(true));
    world.forker->reconcile(parent);
    CHECK(world.prompts_of("parent01").empty());
    CHECK(world.told_to("parent01").empty());
}

TEST_CASE("What a wait hears does not also reach the conversation mid-turn", "[fork][forker]") {
    World world;
    const auto parent = world.parent();
    world.accepts_mid_turn = true;
    REQUIRE(world.forker->start("parent01", order("quiet", {}, "q")));
    REQUIRE(parent->begin_turn());

    std::promise<void> entered;
    auto waiting = std::async(std::launch::async, [&] {
        return world.forker->wait("parent01", forks::WaitOrder{.group = "q",
                                                               .timeout = std::chrono::seconds(20)},
                                  [&entered, first = true]() mutable {
                                      if (std::exchange(first, false)) entered.set_value();
                                      return false;
                                  });
    });
    entered.get_future().wait();  // the wait has registered and polled once
    REQUIRE(world.forker->deliver("fork0001", done("heard once")));
    const auto result = waiting.get();
    REQUIRE(result.has_value());
    CHECK(result->complete);
    CHECK_THAT(result->report, ContainsSubstring("heard once"));
    CHECK(world.told_to("parent01").empty());
}

TEST_CASE("A wait ends on its timeout or when the turn stops", "[fork][forker]") {
    World world;
    world.parent();
    REQUIRE(world.forker->start("parent01", order("slow")));

    const auto timed_out = world.forker->wait(
        "parent01", forks::WaitOrder{.timeout = std::chrono::seconds(1)}, [] { return false; });
    REQUIRE(timed_out.has_value());
    CHECK_FALSE(timed_out->complete);
    CHECK_FALSE(timed_out->cancelled);
    REQUIRE(timed_out->forks.size() == 1);
    CHECK_FALSE(timed_out->forks[0].member.delivery.has_value());

    const auto stopped = world.forker->wait("parent01", forks::WaitOrder{}, [] { return true; });
    REQUIRE(stopped.has_value());
    CHECK(stopped->cancelled);

    CHECK_THAT(world.forker->wait("parent01", forks::WaitOrder{.forks = {"stranger"}}, {}).error(),
               ContainsSubstring("not a fork of this conversation"));
}

TEST_CASE("A wait does not outlast forks that stopped without delivering",
          "[fork][forker][regression]") {
    // A spent quota ended every fork's turn with an error, and the parent sat
    // in `fork wait` for its whole 30-minute timeout on forks that could no
    // longer deliver.
    World world;
    world.parent();
    REQUIRE(world.forker->start("parent01", order("delivers", {}, "g")));
    REQUIRE(world.forker->start("parent01", order("fails", {}, "g")));
    REQUIRE(world.forker->deliver("fork0001", done("ok")));
    const auto failing = world.threads.find("fork0002");
    REQUIRE(failing->turn_active());
    static_cast<void>(failing->finish_turn(false));

    const auto started = std::chrono::steady_clock::now();
    const auto result = world.forker->wait(
        "parent01", forks::WaitOrder{.group = "g", .timeout = std::chrono::seconds(60)},
        [] { return false; });
    REQUIRE(result.has_value());
    CHECK(std::chrono::steady_clock::now() - started < std::chrono::seconds(30));
    CHECK(result->stopped);
    CHECK_FALSE(result->complete);
    CHECK_FALSE(result->cancelled);
    REQUIRE(result->forks.size() == 2);
    CHECK_FALSE(result->forks[1].running);

    // A fork that resumes keeps the wait going until it delivers.
    REQUIRE(failing->begin_turn());
    auto waiting = std::async(std::launch::async, [&] {
        return world.forker->wait(
            "parent01", forks::WaitOrder{.group = "g", .timeout = std::chrono::seconds(60)},
            [] { return false; });
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(800));
    REQUIRE(world.forker->deliver("fork0002", done("resumed")));
    const auto joined = waiting.get();
    REQUIRE(joined.has_value());
    CHECK(joined->complete);
    CHECK_FALSE(joined->stopped);
}

TEST_CASE("A stopped fork says why it stopped", "[fork][forker][liveness]") {
    World world;
    world.parent();
    REQUIRE(world.forker->start("parent01", order("worker")));
    const auto fork = world.threads.find("fork0001");
    REQUIRE(fork->turn_active());

    // Running: no halt.
    auto report = world.forker->status("parent01", {});
    REQUIRE(report.has_value());
    REQUIRE(report->forks.size() == 1);
    CHECK(report->forks[0].running);
    CHECK_FALSE(report->forks[0].halt.has_value());

    // Turn ends without a delivery: idle by default.
    static_cast<void>(fork->finish_turn(false));
    report = world.forker->status("parent01", {});
    REQUIRE(report->forks[0].halt.has_value());
    CHECK(*report->forks[0].halt == forks::Halt::idle);

    // A failed turn reads as failed; a quota names when it lifts.
    {
        std::lock_guard lock(world.mutex);
        world.signal_table["fork0001"].failed = true;
    }
    report = world.forker->status("parent01", {});
    CHECK(*report->forks[0].halt == forks::Halt::failed);
    {
        std::lock_guard lock(world.mutex);
        world.signal_table["fork0001"].quota_back = std::chrono::system_clock::now();
    }
    report = world.forker->status("parent01", {});
    CHECK(*report->forks[0].halt == forks::Halt::quota);
    CHECK_FALSE(report->forks[0].halt_detail.empty());

    // Waiting for the user outranks the failure.
    {
        std::lock_guard lock(world.mutex);
        world.signal_table["fork0001"].waiting_for_user = true;
    }
    report = world.forker->status("parent01", {});
    CHECK(*report->forks[0].halt == forks::Halt::asking);

    // A delivered fork has no halt whatever its signals.
    REQUIRE(world.forker->deliver("fork0001", done("ok")));
    report = world.forker->status("parent01", {});
    CHECK_FALSE(report->forks[0].halt.has_value());

    // A closed fork whose session survives reads as closed.
    REQUIRE(world.threads.erase("fork0001"));
    {
        std::lock_guard lock(world.mutex);
        core::session::SessionData saved;
        saved.session_id = "fork0001";
        saved.forks.origin = forks::Origin{.parent_id = "parent01", .title = "worker"};
        world.saved["fork0001"] = saved;
    }
    report = world.forker->status("parent01", {});
    REQUIRE(report->forks[0].halt.has_value());
    CHECK(*report->forks[0].halt == forks::Halt::closed);
}

TEST_CASE("A parent can resume a fork that stopped without delivering", "[fork][forker][resume]") {
    World world;
    world.parent();
    REQUIRE(world.forker->start("parent01", order("worker")));
    const auto fork = world.threads.find("fork0001");
    static_cast<void>(fork->finish_turn(false));  // halted, undelivered

    const auto resumed = world.forker->resume("parent01", {});
    REQUIRE(resumed.has_value());
    REQUIRE(resumed->forks.size() == 1);
    CHECK(resumed->forks[0].resumed);
    CHECK(fork->turn_active());
    CHECK_THAT(world.prompts_of("fork0001").back(), ContainsSubstring("continue the assignment"));
    // Resume continues the fork on the parent's current provider.
    REQUIRE(world.adopted.size() == 1);
    CHECK(world.adopted[0].first == "parent01");
    CHECK(world.adopted[0].second == "fork0001");

    // Already running: left as it is.
    const auto again = world.forker->resume("parent01", {});
    REQUIRE(again.has_value());
    CHECK(again->forks[0].running);
    CHECK_FALSE(again->forks[0].resumed);

    // Delivered: nothing to resume.
    static_cast<void>(fork->finish_turn(true));
    REQUIRE(world.forker->deliver("fork0001", done("ok")));
    const auto after = world.forker->resume("parent01", forks::ResumeOrder{.forks = {"fork0001"}});
    REQUIRE(after.has_value());
    CHECK(after->forks[0].delivered);
    CHECK_THAT(world.forker->resume("parent01", {}).error(), ContainsSubstring("nothing to resume"));

    // A stranger is not a fork of this conversation.
    CHECK_THAT(world.forker->resume("parent01", forks::ResumeOrder{.forks = {"stranger"}}).error(),
               ContainsSubstring("not a fork"));
}

TEST_CASE("Forks working side by side know of each other", "[fork][forker][siblings]") {
    World world;
    world.accepts_mid_turn = true;
    world.parent();
    REQUIRE(world.forker->start("parent01", order("api")));
    CHECK_THAT(world.prompts_of("fork0001").at(0), !ContainsSubstring("Other forks"));
    REQUIRE(world.forker->start("parent01", order("dialog")));
    CHECK_THAT(world.prompts_of("fork0002").at(0), ContainsSubstring("- \"api\""));
    CHECK_THAT(world.prompts_of("fork0002").at(0), !ContainsSubstring("- \"dialog\""));
    REQUIRE(world.told_to("fork0001").size() == 1);
    CHECK_THAT(world.told_to("fork0001")[0].content, ContainsSubstring("- \"dialog\""));
    CHECK(world.told_to("fork0001")[0].synthetic);
    CHECK(world.told_to("fork0002").empty());

    // One that delivered works no more: neither side hears of the other.
    REQUIRE(world.forker->deliver("fork0001", done("ok")));
    REQUIRE(world.forker->start("parent01", order("docs")));
    CHECK_THAT(world.prompts_of("fork0003").at(0), !ContainsSubstring("- \"api\""));
    CHECK(world.told_to("fork0001").size() == 1);
    CHECK(world.told_to("fork0002").size() == 1);
}

TEST_CASE("A parent tells its forks what changes their work", "[fork][forker][tell]") {
    World world;
    const auto parent = world.parent();
    CHECK_THAT(world.forker->tell("parent01", {.message = "m"}).error(),
               ContainsSubstring("No fork"));
    REQUIRE(world.forker->start("parent01", order("one", {}, "g")));
    REQUIRE(world.forker->start("parent01", order("two", {}, "g")));
    world.accepts_mid_turn = true;

    // A running fork reads it in its turn.
    const auto named = world.forker->tell(
        "parent01", {.message = "The API is v2.", .forks = {"fork0001"}});
    REQUIRE(named.has_value());
    REQUIRE(named->forks.size() == 1);
    CHECK(named->forks[0].told);
    CHECK(named->forks[0].running);
    REQUIRE(world.told_to("fork0001").size() == 1);
    CHECK_THAT(world.told_to("fork0001")[0].content, ContainsSubstring("The API is v2."));
    CHECK(world.told_to("fork0002").empty());

    // A turn that takes no message now runs it next.
    world.accepts_mid_turn = false;
    REQUIRE(world.forker->tell("parent01", {.message = "Later.", .forks = {"fork0001"}}));
    CHECK_THAT(world.prompts_of("fork0001").back(), ContainsSubstring("Later."));

    // A halted one keeps it without starting a turn.
    const auto two = world.threads.find("fork0002");
    static_cast<void>(two->finish_turn(false));
    const auto halted = world.forker->tell("parent01", {.message = "Kept.", .forks = {"fork0002"}});
    REQUIRE(halted.has_value());
    CHECK(halted->forks[0].told);
    CHECK_FALSE(halted->forks[0].running);
    CHECK_FALSE(two->turn_active());
    CHECK_THAT(world.told_to("fork0002").back().content, ContainsSubstring("Kept."));

    // A delivered one is refused in its group, and left out of a broadcast.
    world.accepts_mid_turn = true;
    REQUIRE(world.forker->deliver("fork0001", done("ok")));
    const auto group = world.forker->tell("parent01", {.message = "All.", .group = "g"});
    REQUIRE(group.has_value());
    REQUIRE(group->forks.size() == 2);
    CHECK_FALSE(group->forks[0].told);
    CHECK_THAT(group->forks[0].error, ContainsSubstring("already delivered"));
    CHECK(group->forks[1].told);
    const auto working = world.forker->tell("parent01", {.message = "All."});
    REQUIRE(working.has_value());
    REQUIRE(working->forks.size() == 1);
    CHECK(working->forks[0].fork_id == "fork0002");

    CHECK_THAT(world.forker->tell("parent01", {.message = "m", .forks = {"stranger"}}).error(),
               ContainsSubstring("not a fork"));
    CHECK_THAT(world.forker->tell("parent01", {.message = "m", .group = "nope"}).error(),
               ContainsSubstring("no group"));
}

TEST_CASE("A resume reopens a closed fork from its saved session", "[fork][forker][resume]") {
    World world;
    world.parent();
    REQUIRE(world.forker->start("parent01", order("worker")));
    static_cast<void>(world.threads.find("fork0001")->finish_turn(false));
    REQUIRE(world.threads.erase("fork0001"));
    {
        std::lock_guard lock(world.mutex);
        core::session::SessionData saved;
        saved.session_id = "fork0001";
        saved.forks.origin = forks::Origin{.parent_id = "parent01", .title = "worker"};
        world.saved["fork0001"] = saved;
    }
    const auto resumed = world.forker->resume("parent01", forks::ResumeOrder{.forks = {"fork0001"}});
    REQUIRE(resumed.has_value());
    REQUIRE(resumed->forks.size() == 1);
    CHECK(resumed->forks[0].resumed);
    REQUIRE(world.reopened.size() == 1);
    CHECK(world.reopened[0] == "fork0001");
    CHECK(world.threads.find("fork0001") != nullptr);
    CHECK_THAT(world.prompts_of("fork0001").back(), ContainsSubstring("continue the assignment"));
}

TEST_CASE("A fork that stops without delivering tells its parent why", "[fork][forker][halt]") {
    World world;
    const auto parent = world.parent();
    REQUIRE(world.forker->start("parent01", order("worker")));
    const auto fork = world.threads.find("fork0001");
    {
        std::lock_guard lock(world.mutex);
        world.signal_table["fork0001"].failed = true;
    }
    static_cast<void>(fork->finish_turn(false));

    // A reconcile surfaces a failure (not a mere idle between turns).
    world.forker->reconcile(parent);
    const auto told = world.told_to("parent01");
    REQUIRE(told.size() == 1);
    CHECK_THAT(told[0].content, ContainsSubstring("stopped without delivering"));
    CHECK_THAT(told[0].content, ContainsSubstring("its turn ended on an error"));
    CHECK_THAT(told[0].content, ContainsSubstring("resume"));
    CHECK_THAT(world.lines["parent01"].back(), ContainsSubstring("Fork stopped"));

    // Heard once: neither a second reconcile nor turn_ended repeats it.
    world.forker->reconcile(parent);
    world.forker->turn_ended(fork);
    CHECK(world.told_to("parent01").size() == 1);

    // Continued by anyone (here: the user wrote to it) and stopped again: that
    // is a new halt, and the parent hears it.
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    REQUIRE(fork->begin_turn());
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    static_cast<void>(fork->finish_turn(false));
    world.forker->turn_ended(fork);
    CHECK(world.told_to("parent01").size() == 2);
    world.forker->reconcile(parent);
    CHECK(world.told_to("parent01").size() == 2);
}

TEST_CASE("A fork blocked on a question has halted, asking, though its turn holds on",
          "[fork][forker][halt][regression]") {
    // A permission prompt or a question keeps the fork's turn open, so it read
    // as running: the parent's wait sat out its whole timeout on a fork that
    // would not move until someone answered in a tab nobody was looking at.
    World world;
    const auto parent = world.parent();
    REQUIRE(world.forker->start("parent01", order("worker")));
    const auto fork = world.threads.find("fork0001");
    REQUIRE(fork->turn_active());
    {
        std::lock_guard lock(world.mutex);
        world.signal_table["fork0001"].waiting_for_user = true;
        world.signal_table["fork0001"].asked = 1;
    }

    const auto report = world.forker->status("parent01", {});
    REQUIRE(report.has_value());
    REQUIRE(report->forks.size() == 1);
    CHECK_FALSE(report->forks[0].running);
    REQUIRE(report->forks[0].halt.has_value());
    CHECK(*report->forks[0].halt == forks::Halt::asking);

    const auto started = std::chrono::steady_clock::now();
    const auto result = world.forker->wait(
        "parent01", forks::WaitOrder{.timeout = std::chrono::seconds(60)}, [] { return false; });
    REQUIRE(result.has_value());
    CHECK(std::chrono::steady_clock::now() - started < std::chrono::seconds(30));
    CHECK(result->stopped);

    // The parent hears it asks, without waiting for the turn to end.
    world.forker->reconcile(parent);
    const auto told = world.told_to("parent01");
    REQUIRE(told.size() == 1);

    // A resume cannot answer for the user: the fork is left asking.
    const auto resumed = world.forker->resume("parent01", {});
    REQUIRE(resumed.has_value());
    REQUIRE(resumed->forks.size() == 1);
    CHECK(resumed->forks[0].asking);
    CHECK_FALSE(resumed->forks[0].resumed);
    CHECK_FALSE(resumed->forks[0].running);

    // Heard once while it waits on that question...
    world.forker->reconcile(parent);
    CHECK(world.told_to("parent01").size() == 1);
    // ...but answered, and asking something new in the same turn, it has
    // halted again.
    {
        std::lock_guard lock(world.mutex);
        world.signal_table["fork0001"].asked = 2;
    }
    world.forker->reconcile(parent);
    CHECK(world.told_to("parent01").size() == 2);
}

TEST_CASE("An idle fork is surfaced when its turn ends, not between turns", "[fork][forker][halt]") {
    World world;
    const auto parent = world.parent();
    REQUIRE(world.forker->start("parent01", order("worker")));
    const auto fork = world.threads.find("fork0001");
    static_cast<void>(fork->finish_turn(true));  // idle, no failure

    world.forker->reconcile(parent);
    CHECK(world.told_to("parent01").empty());  // idle is not cried wolf

    world.forker->turn_ended(fork);
    const auto told = world.told_to("parent01");
    REQUIRE(told.size() == 1);
    CHECK_THAT(told[0].content, ContainsSubstring("its turn ended without a delivery"));
}

TEST_CASE("A parent that was closed hears from its forks when it opens again", "[fork][forker]") {
    World world;
    const auto parent = world.parent();
    REQUIRE(world.forker->start("parent01", order("mlx: PR", {}, "pr")));
    REQUIRE(world.forker->start("parent01", order("gone", {}, "pr")));
    const auto lineage = parent->metadata().forks;
    REQUIRE(world.threads.erase("parent01"));

    const auto delivered = world.forker->deliver("fork0001", done("PR opened"));
    REQUIRE(delivered.has_value());
    CHECK_FALSE(delivered->parent_present);
    CHECK_THAT(world.lines["fork0001"].back(), ContainsSubstring("when it is opened again"));

    // The second fork's conversation was deleted meanwhile: it is abandoned,
    // and the group joins without it.
    // A thread closes only between turns.
    for (const auto* id : {"fork0001", "fork0002"}) {
        static_cast<void>(world.threads.find(id)->finish_turn(true));
    }
    REQUIRE(world.threads.erase("fork0002"));
    REQUIRE(world.threads.erase("fork0001"));
    {
        std::lock_guard lock(world.mutex);
        core::session::SessionData saved;
        saved.session_id = "fork0001";
        saved.forks.origin = forks::Origin{.parent_id = "parent01", .title = "mlx: PR", .group = "pr",
                                          .delivery = forks::Delivery{.summary = "PR opened", .revision = 1}};
        world.saved["fork0001"] = saved;
    }
    const auto reopened = world.add_thread(
        "parent01", {.primary = world.root / "backend"}, lineage);
    world.forker->reconcile(reopened);
    const auto told = world.told_to("parent01");
    REQUIRE(told.size() == 1);
    CHECK_THAT(told[0].content, ContainsSubstring("PR opened"));
    CHECK_THAT(told[0].content, ContainsSubstring("no longer exists"));
}

TEST_CASE("Forks are found whichever thread started them, open or saved", "[fork][forker]") {
    World world;
    const auto parent = world.parent();
    REQUIRE(world.forker->start("parent01", order("one")));
    REQUIRE(world.forker->deliver("fork0001", done("did one")));

    // Open parent and fork: live.
    auto found = world.forker->find_forks({"fork0001", "nobody"});
    REQUIRE(found.size() == 1);
    CHECK(found[0].parent_id == "parent01");
    REQUIRE(found[0].view.member.delivery.has_value());
    CHECK(found[0].view.member.delivery->summary == "did one");
    CHECK_FALSE(found[0].view.member.child.landed);

    // Both closed (a restart): read from their saved sessions, the landed
    // flag from the parent's record.
    auto lineage = parent->metadata().forks;
    lineage.children[0].landed = true;
    static_cast<void>(world.threads.find("fork0001")->finish_turn(true));
    REQUIRE(world.threads.erase("fork0001"));
    REQUIRE(world.threads.erase("parent01"));
    {
        std::lock_guard lock(world.mutex);
        core::session::SessionData fork;
        fork.session_id = "fork0001";
        fork.forks.origin = forks::Origin{.parent_id = "parent01", .title = "one", .group = "fork0001",
                                         .delivery = forks::Delivery{.summary = "did one", .revision = 1}};
        world.saved["fork0001"] = fork;
        core::session::SessionData saved_parent;
        saved_parent.session_id = "parent01";
        saved_parent.forks = lineage;
        world.saved["parent01"] = saved_parent;
    }
    found = world.forker->find_forks({"fork0001"});
    REQUIRE(found.size() == 1);
    CHECK(found[0].parent_id == "parent01");
    CHECK(found[0].view.member.child.landed);
    CHECK_FALSE(found[0].view.running);
    REQUIRE(found[0].view.member.delivery.has_value());
    CHECK(found[0].view.member.delivery->outcome == forks::Outcome::done);
}

TEST_CASE("The Work view gathers what waits, what runs and the model's forks", "[fork][forker][work]") {
    World world;
    const auto parent = world.parent();
    REQUIRE(world.forker->start("parent01", order("model fork")));
    auto keyed = order("from a note");
    keyed.key = "note:x";
    REQUIRE(world.forker->start("parent01", keyed));
    const auto other = world.add_thread("other01", {.primary = world.root / "backend"});
    static_cast<void>(other->begin_turn());

    const auto activity = tui::gather_work_activity(world.threads.ordered_snapshot(), {"fork0001"}, "parent01",
                                                    *world.forker);
    // The model's fork waits for an answer: it is listed once, as waiting.
    // The keyed fork is a note's; the visible parent and the forks are not
    // "running" rows.
    REQUIRE(activity.size() == 2);
    CHECK(activity[0].kind == tui::WorkActivity::Kind::Waiting);
    CHECK(activity[0].thread_id == "fork0001");
    CHECK(activity[1].kind == tui::WorkActivity::Kind::Running);
    CHECK(activity[1].thread_id == "other01");

    // Not waiting any more: it is the model's fork, at work.
    const auto later = tui::gather_work_activity(world.threads.ordered_snapshot(), {}, "parent01", *world.forker);
    const auto fork = std::ranges::find(later, std::string("fork0001"), &tui::WorkActivity::thread_id);
    REQUIRE(fork != later.end());
    CHECK(fork->kind == tui::WorkActivity::Kind::Fork);
    CHECK(fork->state == core::work::WorkForkState::Working);
    CHECK_THAT(fork->detail, ContainsSubstring("A fork of parent01"));
    CHECK(std::ranges::find(later, std::string("fork0002"), &tui::WorkActivity::thread_id) == later.end());
}

TEST_CASE("A parent follows a fork that continues under a new id", "[fork][forker]") {
    World world;
    const auto parent = world.parent();
    REQUIRE(world.forker->start("parent01", order("rotating")));
    const auto rotated = world.threads.find("fork0001");
    rotated->mutate_metadata([](tui::ThreadRuntimeMetadata& metadata) {
        metadata.session_id = "fork9999";
    });
    REQUIRE(world.threads.rekey("fork0001", "fork9999"));
    world.forker->rekeyed("fork0001", "fork9999");
    CHECK(parent->metadata().forks.children.at(0).session_id == "fork9999");
    REQUIRE(world.forker->deliver("fork9999", done("still reported")));
    CHECK_THAT(world.told_to("parent01").at(0).content, ContainsSubstring("still reported"));
}

TEST_CASE("A fork in a repository the parent writes gets its own worktree", "[fork][forker][worktree]") {
    World world;
    const auto repo = world.root / "backend";
    REQUIRE(sh(std::format("git -C '{}' init -q", repo.string())) == 0);
    { std::ofstream(repo / "a.txt") << "one\n"; }
    REQUIRE(sh(std::format("git -C '{}' add -A && git -C '{}' -c user.email=t@t -c user.name=t "
                           "-c commit.gpgsign=false commit -qm init",
                           repo.string(), repo.string())) == 0);
    world.parent();

    const auto started = world.forker->start("parent01", order("Isolated work"));
    REQUIRE(started.has_value());
    CHECK(started->isolation == forks::Isolation::worktree);
    CHECK(started->branch == "filo/fork-isolated-work-fork0001");
    CHECK(started->writes_confined);
    const auto worktree = canonical_path(world.root / "worktrees" / "backend-fork0001");
    CHECK(started->working_dir == worktree.string());
    CHECK(fs::exists(worktree / "a.txt"));
    {
        std::lock_guard lock(world.mutex);
        const auto& workspace = world.workspaces["fork0001"];
        CHECK(workspace.primary == worktree);
        CHECK_FALSE(std::ranges::contains(workspace.additional, canonical_path(repo)));
    }
    CHECK_THAT(world.prompts_of("fork0001").at(0), ContainsSubstring("own git worktree"));
    // What Filo remembers and the conversations held there stay the repository's.
    fs::create_directories(worktree / "src");
    CHECK(canonical_path(core::scm::in_main_checkout(worktree)) == canonical_path(repo));
    CHECK(canonical_path(core::scm::in_main_checkout(worktree / "src"))
          == canonical_path(repo) / "src");
    CHECK(core::scm::in_main_checkout(repo) == repo);
    CHECK(world.threads.find("parent01")->metadata().forks.children.at(0).branch == started->branch);
    {
        std::lock_guard lock(world.mutex);
        // A reopened fork rebuilds its scope from this.
        CHECK(world.opened["fork0001"].forks.origin->replaced_checkout
              == canonical_path(repo).string());
    }

    // A thread that cannot open leaves no worktree behind.
    world.open_fails = true;
    CHECK_THAT(world.forker->start("parent01", order("Broken")).error(),
               ContainsSubstring("could not open"));
    CHECK_FALSE(fs::exists(world.root / "worktrees" / "backend-fork0002"));
    CHECK(sh(std::format("git -C '{}' rev-parse --verify -q filo/fork-broken-fork0002",
                         repo.string())) != 0);
}

TEST_CASE("A fork from a base leaves the checkout another root builds against alone",
          "[fork][forker][worktree]") {
    // Lampo (backend) builds against the local mlx-swift-lm checkout
    // (frontend); the library change must go on a clean branch for its PR.
    World world;
    const auto library = world.root / "frontend";
    const auto git = [&](std::string_view args) {
        return sh(std::format("git -C '{}' -c user.email=t@t -c user.name=t "
                              "-c commit.gpgsign=false {}",
                              library.string(), args));
    };
    REQUIRE(git("init -q") == 0);
    { std::ofstream(library / "Load.swift") << "upstream\n"; }
    REQUIRE(git("add -A") == 0);
    REQUIRE(git("commit -qm upstream") == 0);
    REQUIRE(git("branch upstream-main") == 0);
    fs::create_directories(library / "Local");
    { std::ofstream(library / "Local" / "Feature.swift") << "local\n"; }
    { std::ofstream(library / "Load.swift") << "local commit\n"; }
    REQUIRE(git("add -A") == 0);
    REQUIRE(git("commit -qm local") == 0);
    { std::ofstream(library / "Load.swift") << "uncommitted\n"; }
    const auto parent = world.parent();

    auto pr = order("Requantize", library.string());
    pr.base = "upstream-main";
    const auto started = world.forker->start("parent01", pr);
    REQUIRE(started.has_value());
    // Nobody else writes the library, so without a base the fork would share it.
    CHECK(started->isolation == forks::Isolation::worktree);
    CHECK(started->base == "upstream-main");
    CHECK_THAT(started->isolation_reason, ContainsSubstring("from upstream-main"));
    const auto worktree = canonical_path(world.root / "worktrees" / "frontend-fork0001");
    CHECK(started->working_dir == worktree.string());
    const auto first_line = [](const fs::path& file) {
        std::ifstream in(file);
        std::string line;
        std::getline(in, line);
        return line;
    };
    CHECK(first_line(worktree / "Load.swift") == "upstream");
    CHECK_FALSE(fs::exists(worktree / "Local"));
    CHECK(first_line(library / "Load.swift") == "uncommitted");
    CHECK_THAT(world.prompts_of("fork0001").at(0),
               ContainsSubstring("It started from `upstream-main` alone"));

    // A directory the base does not have cannot hold the fork, and nothing is left behind.
    auto missing = order("Missing", (library / "Local").string());
    missing.base = "upstream-main";
    CHECK_THAT(world.forker->start("parent01", missing).error(),
               ContainsSubstring("is not on the fork's new branch"));
    CHECK_FALSE(fs::exists(world.root / "worktrees" / "frontend-fork0002"));
    CHECK(git("rev-parse --verify -q filo/fork-missing-fork0002") != 0);
    CHECK(parent->metadata().forks.children.size() == 1);

    auto shared = order("Shared", library.string());
    shared.base = "upstream-main";
    shared.isolation = forks::Isolation::shared;
    CHECK_THAT(world.forker->start("parent01", shared).error(),
               ContainsSubstring("Leave out 'isolation'"));
}

namespace {

/// A World whose parent works in a git checkout (backend) with one commit and
/// an uncommitted edit, which every worktree fork starts with.
struct RepoWorld : World {
    fs::path repo = root / "backend";

    RepoWorld() {
        REQUIRE(git(repo, "init -q") == 0);
        // Landing by a merge commits from Filo's own git, which needs an
        // identity where none is configured globally (CI).
        REQUIRE(git(repo, "config user.email t@t") == 0);
        REQUIRE(git(repo, "config user.name t") == 0);
        REQUIRE(git(repo, "config commit.gpgsign false") == 0);
        write(repo / "a.txt", "one\ntwo\nthree\n");
        REQUIRE(git(repo, "add -A") == 0);
        REQUIRE(git(repo, "commit -qm init") == 0);
        write(repo / "a.txt", "one\ntwo\nthree, edited by the user\n");
        parent();
    }

    static int git(const fs::path& where, std::string_view args) {
        return sh(std::format("git -C '{}' -c user.email=t@t -c user.name=t "
                              "-c commit.gpgsign=false {}",
                              where.string(), args));
    }
    static void write(const fs::path& file, std::string_view text) {
        std::ofstream(file, std::ios::binary) << text;
    }
    static std::string read(const fs::path& file) {
        std::ifstream in(file, std::ios::binary);
        return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    }

    /// Starts a fork in its own worktree and ends its first turn, as a fork
    /// that delivered would.
    fs::path fork(const std::string& title) {
        const auto started = forker->start("parent01", order(title));
        REQUIRE(started.has_value());
        REQUIRE(started->isolation == forks::Isolation::worktree);
        static_cast<void>(threads.find(started->fork_id)->finish_turn(true));
        return started->working_dir;
    }
    bool branch_exists(std::string_view branch) const {
        return git(repo, std::format("rev-parse --verify -q refs/heads/{}", branch)) == 0;
    }
};

} // namespace

TEST_CASE("A fork's work lands as uncommitted changes and its worktree goes",
          "[fork][forker][worktree][land]") {
    RepoWorld world;
    const auto worktree = world.fork("Add notes");
    const auto branch = world.threads.find("parent01")->metadata().forks.children.at(0).branch;
    // The fork found the user's edit already there: it is not the fork's work.
    CHECK(RepoWorld::read(worktree / "a.txt") == "one\ntwo\nthree, edited by the user\n");
    RepoWorld::write(worktree / "committed.txt", "committed by the fork\n");
    REQUIRE(RepoWorld::git(worktree, "add committed.txt") == 0);
    REQUIRE(RepoWorld::git(worktree, "commit -qm fork") == 0);
    RepoWorld::write(worktree / "a.txt", "one, by the fork\ntwo\nthree, edited by the user\n");
    RepoWorld::write(worktree / "untracked.txt", "left uncommitted\n");
    REQUIRE(world.forker->deliver("fork0001", done("notes added")));
    // The starting point is kept from git's garbage collection until it lands.
    const auto start_ref = core::scm::start_tree_ref(branch);
    CHECK(RepoWorld::git(world.repo, "rev-parse -q --verify " + start_ref) == 0);

    const auto landed = world.forker->land("parent01", forks::LandOrder{});
    REQUIRE(landed.has_value());
    REQUIRE(landed->forks.size() == 1);
    const auto& entry = landed->forks[0];
    CHECK(entry.landed);
    CHECK(entry.error.empty());
    CHECK(entry.checkout == canonical_path(world.repo).string());
    CHECK(entry.files == std::vector<std::string>{"a.txt", "committed.txt", "untracked.txt"});

    // Everything is in the checkout, uncommitted, with the user's edit kept once.
    CHECK(RepoWorld::read(world.repo / "a.txt")
          == "one, by the fork\ntwo\nthree, edited by the user\n");
    CHECK(RepoWorld::read(world.repo / "committed.txt") == "committed by the fork\n");
    CHECK(RepoWorld::read(world.repo / "untracked.txt") == "left uncommitted\n");
    CHECK(RepoWorld::git(world.repo, "diff --quiet HEAD -- a.txt") != 0);
    CHECK(RepoWorld::git(world.repo, "rev-list --count HEAD | grep -qx 1") == 0);

    CHECK_FALSE(fs::exists(worktree));
    CHECK_FALSE(world.branch_exists(branch));
    CHECK(RepoWorld::git(world.repo, "rev-parse -q --verify " + start_ref) != 0);
    CHECK(world.threads.find("parent01")->metadata().forks.children.at(0).landed);
    CHECK_THAT(world.lines["fork0001"].back(), ContainsSubstring("Landed in"));
    CHECK_THAT(world.forker->land("parent01", forks::LandOrder{.forks = {"fork0001"}}).error(),
               ContainsSubstring("already landed"));
}

TEST_CASE("Landing refuses what would not apply cleanly and changes nothing",
          "[fork][forker][worktree][land]") {
    RepoWorld world;
    const auto worktree = world.fork("Rewrite");
    // Only a fork that delivered lands from its parent.
    CHECK_THAT(world.forker->land("parent01", forks::LandOrder{.forks = {"fork0001"}}).error(),
               ContainsSubstring("has not delivered"));
    RepoWorld::write(worktree / "a.txt", "one\ntwo\nthree, rewritten by the fork\n");
    // Meanwhile the user rewrites the same line.
    RepoWorld::write(world.repo / "a.txt", "one\ntwo\nthree, rewritten by the user\n");
    REQUIRE(world.forker->deliver("fork0001", done("rewritten")));

    // A fork whose turn runs does not land.
    REQUIRE(world.threads.find("fork0001")->begin_turn());
    CHECK_THAT(world.forker->land("parent01", forks::LandOrder{}).error(),
               ContainsSubstring("working right now"));
    static_cast<void>(world.threads.find("fork0001")->finish_turn(true));

    const auto landed = world.forker->land("parent01", forks::LandOrder{});
    REQUIRE(landed.has_value());
    REQUIRE(landed->forks.size() == 1);
    CHECK_FALSE(landed->forks[0].landed);
    CHECK_THAT(landed->forks[0].error, ContainsSubstring("do not apply cleanly"));
    CHECK(RepoWorld::read(world.repo / "a.txt") == "one\ntwo\nthree, rewritten by the user\n");
    CHECK(fs::exists(worktree));
    CHECK_FALSE(world.threads.find("parent01")->metadata().forks.children.at(0).landed);
}

TEST_CASE("A fork's committed work lands by a merge", "[fork][forker][worktree][land]") {
    RepoWorld world;
    REQUIRE(RepoWorld::git(world.repo, "checkout -q -- a.txt") == 0);  // a clean checkout
    const auto worktree = world.fork("Feature");
    RepoWorld::write(worktree / "feature.txt", "feature\n");
    REQUIRE(world.forker->deliver("fork0001", done("feature")));

    // Uncommitted work would stay behind in a merge.
    const auto refused = world.forker->land(
        "parent01", forks::LandOrder{.how = forks::Landing::merge});
    REQUIRE(refused.has_value());
    CHECK_THAT(refused->forks.at(0).error, ContainsSubstring("uncommitted changes"));
    CHECK(fs::exists(worktree));

    REQUIRE(RepoWorld::git(worktree, "add -A") == 0);
    REQUIRE(RepoWorld::git(worktree, "commit -qm feature") == 0);
    const auto merged = world.forker->land(
        "parent01", forks::LandOrder{.how = forks::Landing::merge});
    REQUIRE(merged.has_value());
    REQUIRE(merged->forks.at(0).landed);
    CHECK_FALSE(merged->forks[0].merge_commit.empty());
    CHECK(merged->forks[0].files == std::vector<std::string>{"feature.txt"});
    CHECK(RepoWorld::read(world.repo / "feature.txt") == "feature\n");
    CHECK(RepoWorld::git(world.repo, "diff --quiet HEAD") == 0);
    CHECK_FALSE(fs::exists(worktree));
}

TEST_CASE("A fork lands its own work when its user asks", "[fork][forker][worktree][land]") {
    RepoWorld world;
    const auto worktree = world.fork("Port it");
    RepoWorld::write(worktree / "ported.txt", "ported\n");
    // The fork's own turn runs while it lands itself, but not the parent's.
    REQUIRE(world.threads.find("fork0001")->begin_turn());
    REQUIRE(world.threads.find("parent01")->begin_turn());
    CHECK_THAT(world.forker->land("fork0001", forks::LandOrder{}).error(),
               ContainsSubstring("working in its checkout"));
    static_cast<void>(world.threads.find("parent01")->finish_turn(true));
    CHECK_THAT(world.forker->land("fork0001", forks::LandOrder{.group = "g"}).error(),
               ContainsSubstring("only its own work"));

    const auto landed = world.forker->land("fork0001", forks::LandOrder{});
    REQUIRE(landed.has_value());
    REQUIRE(landed->forks.at(0).landed);
    CHECK(landed->own_work);
    CHECK(RepoWorld::read(world.repo / "ported.txt") == "ported\n");
    CHECK_FALSE(fs::exists(worktree));
    CHECK(world.threads.find("parent01")->metadata().forks.children.at(0).landed);
    const auto told = world.told_to("parent01");
    REQUIRE(told.size() == 1);
    CHECK_THAT(told[0].content, ContainsSubstring("landed its own work"));
}

TEST_CASE("A fork lands in the checkout it forked from, even a linked worktree",
          "[fork][forker][worktree][land]") {
    RepoWorld world;
    const auto checkout = world.root / "linked";
    REQUIRE(RepoWorld::git(world.repo, std::format("worktree add -q -b side '{}'",
                                                   checkout.string())) == 0);
    world.add_thread("parent02", {.primary = checkout});
    const auto started = world.forker->start("parent02", order("Side work"));
    REQUIRE(started.has_value());
    REQUIRE(started->isolation == forks::Isolation::worktree);
    static_cast<void>(world.threads.find(started->fork_id)->finish_turn(true));
    RepoWorld::write(fs::path(started->working_dir) / "side.txt", "side\n");
    REQUIRE(world.forker->deliver(started->fork_id, done("side")));

    const auto landed = world.forker->land("parent02", forks::LandOrder{});
    REQUIRE(landed.has_value());
    REQUIRE(landed->forks.at(0).landed);
    CHECK(landed->forks[0].checkout == canonical_path(checkout).string());
    CHECK(RepoWorld::read(checkout / "side.txt") == "side\n");
    CHECK_FALSE(fs::exists(world.repo / "side.txt"));
}

TEST_CASE("Landing leaves alone a checkout found where the fork's worktree was",
          "[fork][forker][worktree][land]") {
    RepoWorld world;
    const auto worktree = world.fork("Gone");
    REQUIRE(world.forker->deliver("fork0001", done("gone")));
    const auto branch = world.threads.find("parent01")->metadata().forks.children.at(0).branch;
    REQUIRE(RepoWorld::git(world.repo, std::format("worktree remove --force '{}'",
                                                   worktree.string())) == 0);
    // Another repository now sits there, on a branch of the same name.
    fs::create_directories(worktree);
    REQUIRE(RepoWorld::git(worktree, "init -q") == 0);
    RepoWorld::write(worktree / "precious.txt", "unrelated\n");
    REQUIRE(RepoWorld::git(worktree, "add -A") == 0);
    REQUIRE(RepoWorld::git(worktree, "commit -qm unrelated") == 0);
    REQUIRE(RepoWorld::git(worktree, std::format("checkout -q -b '{}'", branch)) == 0);

    for (const auto how : {forks::Landing::changes, forks::Landing::merge}) {
        const auto landed = world.forker->land("parent01", forks::LandOrder{.how = how});
        REQUIRE(landed.has_value());
        CHECK_FALSE(landed->forks.at(0).landed);
        CHECK_THAT(landed->forks[0].error, ContainsSubstring("gone or no longer on"));
    }
    CHECK(RepoWorld::read(worktree / "precious.txt") == "unrelated\n");
}
