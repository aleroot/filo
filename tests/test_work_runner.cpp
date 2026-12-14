#include "core/notes/NoteStore.hpp"
#include "core/notes/OpenItems.hpp"
#include "core/notes/NotesSource.hpp"
#include "core/llm/routing/ProviderHealth.hpp"
#include "core/work/WorkSession.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <random>
#include <thread>
#include <unistd.h>

namespace fs = std::filesystem;
using namespace core::notes;
using namespace core::work;
using namespace std::chrono_literals;
using Catch::Matchers::ContainsSubstring;

namespace {

/// Starts forks on paper: records the orders and reports their state.
class FakeForks final : public core::fork::ForkHost {
public:
    std::vector<core::fork::StartOrder> orders;
    std::string refuse;
    std::vector<core::fork::ForkView> views;
    std::vector<std::pair<std::string, core::fork::DeliverOrder>> delivered_for;

    std::expected<core::fork::Started, std::string> start(std::string_view,
                                                          const core::fork::StartOrder& order) override {
        if (!refuse.empty()) return std::unexpected(refuse);
        orders.push_back(order);
        const auto id = std::format("f{}", orders.size());
        core::fork::ForkView view;
        view.member.child.session_id = id;
        view.member.child.title = order.title;
        view.member.child.key = order.key;
        view.member.child.branch = "filo/fork-" + id;
        view.member.child.working_dir = "/tmp/wt-" + id;
        view.thread = id;
        view.running = true;  // a started fork's first turn runs
        views.push_back(view);
        return core::fork::Started{.fork_id = id, .thread = id, .working_dir = "/tmp/wt-" + id,
                                   .branch = "filo/fork-" + id, .base = order.base};
    }
    std::string fail_status;

    std::expected<core::fork::StatusReport, std::string> status(std::string_view, std::string_view) override {
        if (!fail_status.empty()) return std::unexpected(fail_status);
        return core::fork::StatusReport{.forks = views};
    }
    std::expected<core::fork::WaitResult, std::string> wait(std::string_view, const core::fork::WaitOrder&,
                                                            const std::function<bool()>&) override {
        return std::unexpected("not used");
    }
    std::expected<core::fork::Delivered, std::string> deliver(std::string_view caller,
                                                              const core::fork::DeliverOrder& order) override {
        delivered_for.emplace_back(std::string(caller), order);
        finish(std::string(caller), order.outcome, order.summary);
        return core::fork::Delivered{};
    }
    std::expected<core::fork::LandReport, std::string> land(std::string_view, const core::fork::LandOrder&) override {
        return std::unexpected("not used");
    }

    core::fork::ForkView& view(const std::string& id) {
        return *std::ranges::find_if(views, [&](const auto& v) { return v.member.child.session_id == id; });
    }
    void finish(const std::string& id, core::fork::Outcome outcome = core::fork::Outcome::done,
                std::string summary = "did it") {
        auto& v = view(id);
        v.running = false;
        v.member.delivery = core::fork::Delivery{.outcome = outcome, .summary = std::move(summary)};
    }
    void stop(const std::string& id) { view(id).running = false; }
};

/// The app's side: fork turns as the test sets them.
class FakeHost final : public WorkHost {
public:
    std::map<std::string, Turn> turns;
    std::vector<std::pair<std::string, std::string>> sent;
    std::vector<std::string> stopped;
    std::vector<std::string> reports;
    std::vector<std::string> prompts;
    std::string answer = "[]";
    std::vector<fs::path> checkpoints;

    Turn turn(std::string_view id) override {
        const auto found = turns.find(std::string(id));
        return found == turns.end() ? Turn{.exists = true} : found->second;
    }
    void send(std::string_view id, std::string prompt) override { sent.emplace_back(id, std::move(prompt)); }
    void stop(std::string_view id) override { stopped.emplace_back(id); }
    std::vector<std::string> opened;
    void open(std::string_view id) override { opened.emplace_back(id); }
    void report(std::string text) override { reports.push_back(std::move(text)); }
    std::optional<std::string> ended;
    std::atomic<std::size_t> passes = 0;

    std::expected<std::string, std::string> complete(std::string prompt, std::function<bool()>) override {
        prompts.push_back(std::move(prompt));
        return answer;
    }
    std::expected<std::string, std::string> checkpoint(const fs::path& worktree, std::string) override {
        checkpoints.push_back(worktree);
        return std::string("abc1234");
    }
    std::optional<std::string> cannot_continue() override { return ended; }
    void after_pass() override { ++passes; }
    [[nodiscard]] std::string all_reports() const {
        std::string out;
        for (const auto& r : reports) out += r;
        return out;
    }
};

struct Notebook {
    fs::path root = fs::temp_directory_path()
        / std::format("filo-work-queue-{}-{}", ::getpid(), std::random_device{}());
    NoteStore store{root};
    ~Notebook() {
        std::error_code ec;
        fs::remove_all(root, ec);
    }
    std::string queue(std::string title, std::string body = "Do it properly.") {
        return store.create({.title = std::move(title), .body = std::move(body), .queued = true}).value().id;
    }
};

const auto t0 = WorkClock::from_time_t(1'800'000'000);

WorkSettings settings(std::size_t forks = 2) {
    return WorkSettings{.max_forks = forks, .pick = false};
}

std::unique_ptr<TaskSource> notes(const Notebook& book, ListMode mode = ListMode::InOrder) {
    return std::make_unique<NotesSource>(book.store, mode);
}

} // namespace

TEST_CASE("Work mode starts queued notes as forks, as many at once as set", "[notes][work]") {
    Notebook book;
    const auto first = book.queue("Grok adapter");
    book.queue("Quota research");
    book.queue("Third");
    REQUIRE(book.store.create({.title = "Not queued", .body = "x"}).has_value());
    FakeForks forks;
    FakeHost host;
    WorkRunner runner(notes(book), forks, host, "main", settings(2), t0);

    REQUIRE(runner.pass(t0));
    REQUIRE(forks.orders.size() == 2);
    const auto& order = forks.orders.front();
    CHECK(order.inheritance == core::fork::Inheritance::none);
    CHECK(order.isolation == core::fork::Isolation::worktree);
    CHECK_THAT(order.task, ContainsSubstring("Do it properly"));
    CHECK_THAT(order.task, ContainsSubstring("never push"));
    CHECK_THAT(order.task, ContainsSubstring("guess"));

    const auto started = book.store.read(first).value();
    CHECK_FALSE(started.queued);
    CHECK(started.fork == "f1");

    // Nothing is started twice, and the third waits for a place.
    REQUIRE(runner.pass(t0 + 10s));
    CHECK(forks.orders.size() == 2);
    forks.finish("f1");
    REQUIRE(runner.pass(t0 + 20s));
    CHECK(forks.orders.size() == 3);
    CHECK(book.store.read(first)->status == NoteStatus::Done);
    CHECK(runner.summary().delivered == 1);
}

TEST_CASE("Work mode keeps to the fork ledger's limit", "[notes][work]") {
    Notebook book;
    for (int i = 0; i < 6; ++i) book.queue(std::format("Task {}", i));
    FakeForks forks;
    // Two forks the user started by hand hold ledger places.
    for (int i = 0; i < 3; ++i) {
        core::fork::ForkView manual;
        manual.member.child.session_id = std::format("manual{}", i);
        manual.running = true;
        forks.views.push_back(manual);
    }
    FakeHost host;
    WorkRunner runner(notes(book), forks, host, "main", settings(4), t0);
    REQUIRE(runner.pass(t0));
    CHECK(forks.orders.size() == 1);
}

TEST_CASE("A fork that cannot start keeps its note queued", "[notes][work]") {
    Notebook book;
    const auto id = book.queue("Grok adapter");
    FakeForks forks;
    forks.refuse = "Only a conversation open as a thread can fork.";
    FakeHost host;
    WorkRunner runner(notes(book), forks, host, "main", settings(), t0);
    CHECK(runner.pass(t0));
    CHECK(runner.pass(t0 + 10s));
    CHECK_FALSE(runner.pass(t0 + 20s));  // the third failure in a row ends it
    CHECK_THAT(host.all_reports(), ContainsSubstring("could not start"));
    CHECK(book.store.read(id)->queued);
    REQUIRE(book.store.update(id, {.status = NoteStatus::Done}).has_value());
    CHECK(queued_notes(book.store.list().value()).empty());
}

TEST_CASE("A list note is worked item by item, in order, each on the branch before", "[notes][work]") {
    Notebook book;
    const auto id = book.queue("Week", "# This week\n\n- [ ] Add the Grok adapter\n- [ ] Write its tests\n- [ ] Document it\n");
    FakeForks forks;
    FakeHost host;
    WorkRunner runner(notes(book, ListMode::InOrder), forks, host, "main", settings(4), t0);

    REQUIRE(runner.pass(t0));
    REQUIRE(forks.orders.size() == 1);
    CHECK_THAT(forks.orders[0].task, ContainsSubstring("The item: Add the Grok adapter"));
    CHECK(forks.orders[0].base.empty());
    auto items = list_items(book.store.read(id).value());
    REQUIRE(items.size() == 3);
    CHECK(items[0].fork == "f1");
    CHECK(items[0].text == "Add the Grok adapter");  // the marker is hidden from the text
    CHECK(items[1].fork.empty());

    // The next item waits for the one before.
    REQUIRE(runner.pass(t0 + 10s));
    CHECK(forks.orders.size() == 1);

    forks.finish("f1");
    REQUIRE(runner.pass(t0 + 20s));
    REQUIRE(forks.orders.size() == 2);
    CHECK(forks.orders[1].base == "filo/fork-f1");
    CHECK_THAT(forks.orders[1].task, ContainsSubstring("The item: Write its tests"));
    items = list_items(book.store.read(id).value());
    REQUIRE(items.size() == 2);  // the first is checked off
    CHECK(items[0].fork == "f2");
    CHECK_THAT(book.store.read(id)->body, ContainsSubstring("- [x] Add the Grok adapter"));

    // An item that reports blocked stops its list: later items may need it.
    forks.finish("f2", core::fork::Outcome::blocked, "the API is down");
    REQUIRE(runner.pass(t0 + 30s));
    CHECK(forks.orders.size() == 2);
    CHECK_THAT(host.all_reports(), ContainsSubstring("reported blocked"));
}

TEST_CASE("A list note in parallel starts every item at once; whole starts one fork", "[notes][work]") {
    const std::string body = "- [ ] One\n- [ ] Two\n- [ ] Three\n";
    SECTION("parallel") {
        Notebook book;
        const auto id = book.queue("Week", body);
        FakeForks forks;
        FakeHost host;
        WorkRunner runner(notes(book, ListMode::Parallel), forks, host, "main", settings(2), t0);
        REQUIRE(runner.pass(t0));
        CHECK(forks.orders.size() == 2);
        CHECK(forks.orders[1].base.empty());
        forks.finish("f1");
        forks.finish("f2");
        REQUIRE(runner.pass(t0 + 10s));
        CHECK(forks.orders.size() == 3);
        // Every item has its fork: the note leaves the queue.
        REQUIRE(runner.pass(t0 + 20s));
        CHECK_FALSE(book.store.read(id)->queued);
        forks.finish("f3");
        REQUIRE(runner.pass(t0 + 30s));
        CHECK(book.store.read(id)->status == NoteStatus::Done);
    }
    SECTION("whole") {
        Notebook book;
        book.queue("Week", body);
        FakeForks forks;
        FakeHost host;
        WorkRunner runner(notes(book, ListMode::Whole), forks, host, "main", settings(2), t0);
        REQUIRE(runner.pass(t0));
        REQUIRE(forks.orders.size() == 1);
        CHECK_THAT(forks.orders[0].task, ContainsSubstring("- [ ] Three"));
    }
}

TEST_CASE("A fork out of quota waits for it, and nothing new starts meanwhile", "[notes][work]") {
    Notebook book;
    book.queue("First");
    FakeForks forks;
    FakeHost host;
    WorkRunner runner(notes(book), forks, host, "main", settings(2), t0);
    REQUIRE(runner.pass(t0));
    forks.stop("f1");
    host.turns["f1"] = {.exists = true, .active = false, .failed = true, .quota_back = t0 + 2h};
    book.queue("Second");
    REQUIRE(runner.pass(t0 + 1min));
    CHECK(runner.summary().waiting == 1);
    CHECK(forks.orders.size() == 1);  // the account is spent: no new fork
    CHECK(host.checkpoints.size() == 1);  // what it did is committed
    CHECK(host.sent.empty());

    REQUIRE(runner.pass(t0 + 1h));
    CHECK(host.sent.empty());
    REQUIRE(runner.pass(t0 + 2h + 2min));
    REQUIRE(host.sent.size() == 1);
    CHECK(host.sent[0].second == resume_prompt());
    CHECK(forks.orders.size() == 2);
}

TEST_CASE("A fork that fails retries with waits, one that forgets to deliver is reminded once", "[notes][work]") {
    Notebook book;
    book.queue("First");
    FakeForks forks;
    FakeHost host;
    WorkRunner runner(notes(book), forks, host, "main", settings(1), t0);
    REQUIRE(runner.pass(t0));
    forks.stop("f1");

    SECTION("failures back off") {
        host.turns["f1"] = {.exists = true, .failed = true};
        REQUIRE(runner.pass(t0 + 1min));
        CHECK(runner.summary().waiting == 1);
        REQUIRE(runner.pass(t0 + 2min));
        CHECK(host.sent.empty());
        REQUIRE(runner.pass(t0 + 4min));
        REQUIRE(host.sent.size() == 1);
        CHECK(host.sent[0].second == resume_prompt());
    }
    SECTION("no delivery: a reminder, then it is left for the user") {
        REQUIRE(runner.pass(t0 + 1min));
        REQUIRE(host.sent.size() == 1);
        CHECK(host.sent[0].second == nudge_prompt());
        REQUIRE(runner.pass(t0 + 4min));
        CHECK(runner.summary().left == 1);
        REQUIRE(forks.delivered_for.size() == 1);
        CHECK(forks.delivered_for[0].first == "f1");
        CHECK(forks.delivered_for[0].second.outcome == core::fork::Outcome::blocked);
        CHECK_THAT(host.all_reports(), ContainsSubstring("left for you"));
    }
}

TEST_CASE("At the end time forks stop, are checkpointed, and a report is written", "[notes][work]") {
    Notebook book;
    book.queue("First");
    book.queue("Second");
    FakeForks forks;
    FakeHost host;
    auto timed = settings(1);
    timed.deadline = t0 + 8h;
    WorkRunner runner(notes(book), forks, host, "main", timed, t0);
    REQUIRE(runner.pass(t0));
    REQUIRE(forks.orders.size() == 1);
    forks.finish("f1");
    REQUIRE(runner.pass(t0 + 1h));
    REQUIRE(forks.orders.size() == 2);

    // Too close to the end time for a new start.
    book.queue("Late");
    REQUIRE(runner.pass(t0 + 7h + 50min));
    CHECK(forks.orders.size() == 2);

    // At the end time the running fork is asked to stop...
    CHECK(runner.pass(t0 + 8h));
    REQUIRE(host.stopped == std::vector<std::string>{"f2"});
    // ...and once its turn ended, its work is committed and the run is over.
    forks.stop("f2");
    CHECK_FALSE(runner.pass(t0 + 8h + 1min));
    // (f1 was checkpointed when it delivered, for what it left uncommitted.)
    CHECK(host.checkpoints == std::vector<fs::path>{"/tmp/wt-f1", "/tmp/wt-f2"});

    const auto message = runner.finish(t0 + 8h + 1min);
    CHECK_THAT(message, ContainsSubstring("1 delivered"));
    const auto notes = book.store.list().value();
    const auto report = std::ranges::find(notes, std::string("report"), &Note::source);
    REQUIRE(report != notes.end());
    CHECK_THAT(report->body, ContainsSubstring("## Done"));
    CHECK_THAT(report->body, ContainsSubstring("## Stopped, to continue"));
    CHECK_THAT(report->body, ContainsSubstring("checkpoint abc1234"));
    CHECK_THAT(report->body, ContainsSubstring("filo/fork-f2"));
}

TEST_CASE("With an end time an empty queue lets the model pick notes; without one it never does", "[notes][work]") {
    Notebook book;
    const auto idea = book.store.create({.title = "Grok adapter", .body = "We should add Grok."}).value().id;
    const auto chore = book.store.create({.title = "Buy milk", .body = "Milk."}).value().id;
    FakeForks forks;
    FakeHost host;
    host.answer = std::format(R"(Sure: [{{"id": "{}", "reason": "Small and clear"}}, {{"id": "nope"}}])", idea);

    SECTION("without an end time") {
        auto open_ended = settings(2);
        open_ended.pick = true;
        WorkRunner runner(notes(book), forks, host, "main", open_ended, t0);
        REQUIRE(runner.pass(t0));
        CHECK(host.prompts.empty());
    }
    SECTION("with an end time") {
        auto timed = settings(2);
        timed.pick = true;
        timed.deadline = t0 + 8h;
        WorkRunner runner(notes(book), forks, host, "main", timed, t0);
        REQUIRE(runner.pass(t0));
        REQUIRE(host.prompts.size() == 1);
        CHECK_THAT(host.prompts[0], ContainsSubstring("Buy milk"));
        const auto picked = book.store.read(idea).value();
        CHECK(picked.queued);
        CHECK(picked.picked == "Small and clear");
        CHECK_FALSE(book.store.read(chore)->queued);

        REQUIRE(runner.pass(t0 + 10s));
        REQUIRE(forks.orders.size() == 1);
        CHECK_THAT(forks.orders[0].task, ContainsSubstring("Filo picked it"));
        CHECK_THAT(forks.orders[0].task, ContainsSubstring("Small and clear"));

        // A picked note that never started goes back to how it was.
        const auto other = book.store.create({.title = "Other", .body = "y"}).value().id;
        REQUIRE(book.store.update(other, {.queued = true, .picked = std::string("why not")}).has_value());
        (void)runner.finish(t0 + 8h);
        CHECK_FALSE(book.store.read(other)->queued);
        CHECK(book.store.read(other)->picked.empty());
    }
}

TEST_CASE("Work mode takes over the forks an earlier spell started", "[notes][work]") {
    Notebook book;
    const auto id = book.queue("First");
    FakeForks forks;
    FakeHost host;
    {
        WorkRunner first(notes(book), forks, host, "main", settings(), t0);
        REQUIRE(first.pass(t0));
        (void)first.finish(t0 + 1min);
    }
    forks.stop("f1");
    WorkRunner second(notes(book), forks, host, "main", settings(), t0 + 1h);
    REQUIRE(second.pass(t0 + 1h));
    REQUIRE(second.tasks().size() == 1);
    CHECK(second.tasks()[0].fork_id == "f1");
    CHECK(second.tasks()[0].worktree == "/tmp/wt-f1");
    REQUIRE(host.sent.size() == 1);  // its stopped turn is taken up again
    forks.finish("f1");
    REQUIRE(second.pass(t0 + 2h));
    CHECK(book.store.read(id)->status == NoteStatus::Done);
}

TEST_CASE("Work settings and deadlines read as typed", "[notes][work]") {
    const auto defaults = work_settings_from("", "");
    CHECK(defaults.max_forks == 2);
    CHECK(defaults.pick);
    const auto set = work_settings_from("9", "off");
    CHECK(set.max_forks == core::fork::ForkLedger::kMaxWorkingForks);
    CHECK_FALSE(set.pick);
    CHECK(parse_list_mode("parallel") == ListMode::Parallel);
    CHECK(parse_list_mode(" whole ") == ListMode::Whole);
    CHECK_FALSE(parse_list_mode("x").has_value());

    CHECK_FALSE(with_end_time(settings(2), "", t0)->deadline.has_value());
    CHECK(with_end_time(settings(2), "6h", t0)->deadline == t0 + 6h);
    CHECK_THAT(with_end_time(settings(2), "10m", t0).error(), ContainsSubstring("Too little time"));
    CHECK_FALSE(with_end_time(settings(2), "soon", t0).has_value());
    CHECK(parse_work_deadline("6h", t0).value() == t0 + 6h);
    CHECK(parse_work_deadline("1h30m", t0).value() == t0 + 90min);
    CHECK(parse_work_deadline("45m", t0).value() == t0 + 45min);
    CHECK_FALSE(parse_work_deadline("30h", t0).has_value());
    CHECK_FALSE(parse_work_deadline("soon", t0).has_value());
    CHECK_FALSE(parse_work_deadline("25:00", t0).has_value());
    const auto at = parse_work_deadline("07:30", t0).value();
    CHECK(at > t0);
    CHECK(at <= t0 + 24h);
    const auto seconds = WorkClock::to_time_t(at);
    std::tm local{};
    localtime_r(&seconds, &local);
    CHECK(local.tm_hour == 7);
    CHECK(local.tm_min == 30);
}

TEST_CASE("Item fork markers ride on the item's line and survive edits", "[notes][work]") {
    CHECK(item_fork_marker("- [ ] Add Grok <!-- filo:fork=a1b2 -->") == std::optional<std::string>("a1b2"));
    CHECK_FALSE(item_fork_marker("- [ ] Add Grok").has_value());
    CHECK(with_item_fork_marker("- [ ] Add Grok", "a1") == "- [ ] Add Grok <!-- filo:fork=a1 -->");
    CHECK(with_item_fork_marker("- [ ] Add Grok <!-- filo:fork=a1 -->", "b2") == "- [ ] Add Grok <!-- filo:fork=b2 -->");
    CHECK(with_item_fork_marker("- [ ] Add Grok <!-- filo:fork=a1 -->", "") == "- [ ] Add Grok");

    Notebook book;
    const auto id = book.store.create({.title = "Week", .body = "- [ ] One\n- [ ] Two"}).value().id;
    auto note = book.store.read(id).value();
    auto items = list_items(note);
    REQUIRE(items.size() == 2);
    REQUIRE(book.store.mark_item(id, items[1].line, "Two", "f9").has_value());
    // The item text no longer matches: the note changed.
    CHECK_FALSE(book.store.mark_item(id, items[0].line, "Uno", "f8").has_value());

    // Lines move when the user edits above the item; the marker moves with it.
    const auto path = book.store.read(id)->path;
    std::string text;
    {
        std::ifstream in(path);
        text.assign(std::istreambuf_iterator<char>(in), {});
    }
    const auto at = text.find("- [ ] One");
    text.insert(at, "Intro line\n\n");
    std::ofstream(path) << text;
    REQUIRE(book.store.complete_marked_item(id, "f9").has_value());
    note = book.store.read(id).value();
    CHECK_THAT(note.body, ContainsSubstring("- [x] Two <!-- filo:fork=f9 -->"));
    CHECK(list_items(note).size() == 1);
    CHECK(open_items(note.body, {.min_task_chars = 1}).size() == 1);
}

TEST_CASE("A checkpoint commits what a worktree holds", "[notes][work]") {
    const fs::path repo = fs::temp_directory_path()
        / std::format("filo-checkpoint-{}-{}", ::getpid(), std::random_device{}());
    fs::create_directories(repo);
    const auto git = [&](std::string args) {
        return std::system(std::format("git -C '{}' {} >/dev/null 2>&1", repo.string(), args).c_str());
    };
    REQUIRE(git("init -q") == 0);
    REQUIRE(git("-c user.name=t -c user.email=t@t commit -q --allow-empty -m init") == 0);
    CHECK(checkpoint_worktree(repo, "nothing").value().empty());
    std::ofstream(repo / "work.txt") << "half done\n";
    const auto commit = checkpoint_worktree(repo, "Work mode checkpoint: First");
    REQUIRE(commit.has_value());
    CHECK_FALSE(commit->empty());
    CHECK(checkpoint_worktree(repo, "again").value().empty());
    std::error_code ec;
    fs::remove_all(repo, ec);
}

TEST_CASE("A fork that delivered while work mode was off still checks off its item", "[notes][work]") {
    Notebook book;
    const auto id = book.queue("Week", "- [ ] One thing\n- [ ] Another thing\n");
    FakeForks forks;
    FakeHost host;
    {
        WorkRunner first(notes(book, ListMode::InOrder), forks, host, "main", settings(1), t0);
        REQUIRE(first.pass(t0));
        (void)first.finish(t0 + 1min);
    }
    forks.finish("f1");  // delivered while nobody watched
    WorkRunner second(notes(book, ListMode::InOrder), forks, host, "main", settings(1), t0 + 1h);
    REQUIRE(second.pass(t0 + 1h));
    CHECK_THAT(book.store.read(id)->body, ContainsSubstring("- [x] One thing"));
    CHECK_THAT(host.all_reports(), ContainsSubstring("was delivered by fork f1"));
    // The list goes on with the next item, on the first one's branch.
    REQUIRE(forks.orders.size() == 2);
    CHECK(forks.orders[1].base == "filo/fork-f1");
}

TEST_CASE("An item taken by a fork cannot be taken again", "[notes][work]") {
    Notebook book;
    const auto id = book.store.create({.title = "Week", .body = "- [ ] One thing\n- [ ] Two things"}).value().id;
    const auto items = list_items(book.store.read(id).value());
    REQUIRE(book.store.mark_item(id, items[0].line, items[0].text, "f1").has_value());
    const auto again = book.store.mark_item(id, items[0].line, items[0].text, "f2");
    REQUIRE_FALSE(again.has_value());
    CHECK_THAT(again.error(), ContainsSubstring("already taken"));
}

TEST_CASE("A fork whose thread was closed is left for the user and frees its place", "[notes][work]") {
    Notebook book;
    book.queue("First");
    FakeForks forks;
    FakeHost host;
    WorkRunner runner(notes(book), forks, host, "main", settings(1), t0);
    REQUIRE(runner.pass(t0));
    forks.stop("f1");
    host.turns["f1"] = {.exists = false};
    // Opened once first: after a restart its thread is saved, not open.
    REQUIRE(runner.pass(t0 + 1min));
    CHECK(host.opened == std::vector<std::string>{"f1"});
    CHECK(forks.delivered_for.empty());
    REQUIRE(runner.pass(t0 + 1min + 30s));  // the UI may still be opening it
    CHECK(forks.delivered_for.empty());
    REQUIRE(runner.pass(t0 + 4min));
    REQUIRE(forks.delivered_for.size() == 1);
    CHECK(forks.delivered_for[0].second.outcome == core::fork::Outcome::blocked);
    CHECK(runner.summary().left == 1);
}

TEST_CASE("A picked list that started keeps its place in the queue when the run ends", "[notes][work]") {
    Notebook book;
    const auto id = book.store.create({.title = "Week", .body = "- [ ] One thing\n- [ ] Two things"}).value().id;
    REQUIRE(book.store.update(id, {.queued = true, .picked = std::string("A clear list")}).has_value());
    FakeForks forks;
    FakeHost host;
    auto timed = settings(1);
    timed.deadline = t0 + 8h;
    WorkRunner runner(notes(book, ListMode::InOrder), forks, host, "main", timed, t0);
    REQUIRE(runner.pass(t0));
    REQUIRE(forks.orders.size() == 1);
    (void)runner.finish(t0 + 8h);
    const auto note = book.store.read(id).value();
    CHECK(note.queued);
    CHECK(note.picked == "A clear list");
}

TEST_CASE("A fork started just before Filo closed is found by its key", "[notes][work]") {
    Notebook book;
    const auto id = book.queue("Week", "- [ ] One thing\n- [ ] Two things\n");
    const auto note = book.store.read(id).value();
    const auto items = list_items(note);
    // Its fork started, but Filo closed before the item's line recorded it.
    FakeForks forks;
    core::fork::ForkView orphan;
    orphan.member.child.session_id = "orphan";
    orphan.member.child.title = "One thing";
    orphan.member.child.key = item_task(note, items[0], {}).key;
    orphan.member.child.working_dir = "/tmp/wt-orphan";
    orphan.running = true;
    forks.views.push_back(orphan);
    FakeHost host;
    WorkRunner runner(notes(book, ListMode::Parallel), forks, host, "main", settings(2), t0);
    REQUIRE(runner.pass(t0));
    CHECK(list_items(book.store.read(id).value())[0].fork == "orphan");
    REQUIRE(runner.tasks().size() == 2);
    CHECK(runner.tasks()[0].fork_id == "orphan");
    CHECK(runner.tasks()[0].worktree == "/tmp/wt-orphan");
    // Only the second item started: the first already has its fork.
    REQUIRE(forks.orders.size() == 1);
    CHECK_THAT(forks.orders[0].task, ContainsSubstring("The item: Two things"));
    CHECK(forks.orders[0].key == item_task(note, items[1], {}).key);
}

TEST_CASE("A task's key survives edits above its item", "[notes][work]") {
    Notebook book;
    const auto id = book.queue("Week", "- [ ] One thing\n- [ ] Two things\n");
    const auto before = book.store.read(id).value();
    const auto key = item_task(before, list_items(before)[1], {}).key;
    const auto path = before.path;
    std::string text;
    {
        std::ifstream in(path);
        text.assign(std::istreambuf_iterator<char>(in), {});
    }
    text.insert(text.find("- [ ] One"), "Intro\n\n");
    std::ofstream(path) << text;
    const auto after = book.store.read(id).value();
    CHECK(item_task(after, list_items(after)[1], {}).key == key);
    CHECK(note_task(after).key == "note:" + id);

    NotesSource source(book.store, ListMode::InOrder);
    REQUIRE(source.refresh().has_value());
    CHECK(source.owns(key));
    CHECK_FALSE(source.owns("issue:12"));
    REQUIRE(source.started(key, "f7").has_value());
    CHECK(list_items(book.store.read(id).value())[1].fork == "f7");
    REQUIRE(source.started(key, "f7").has_value());  // recorded already: nothing changes
    CHECK(source.done(key, "f7").value());
    CHECK_FALSE(source.done(key, "f7").value());     // done already
}

TEST_CASE("A reopened note does not close again on its old fork's delivery", "[notes][work]") {
    Notebook book;
    const auto id = book.queue("First");
    FakeForks forks;
    FakeHost host;
    {
        WorkRunner first(notes(book), forks, host, "main", settings(), t0);
        REQUIRE(first.pass(t0));
        forks.finish("f1");
        REQUIRE(first.pass(t0 + 10s));
        (void)first.finish(t0 + 1min);
    }
    REQUIRE(book.store.read(id)->status == NoteStatus::Done);
    // The user reopens it to have it done again, and queues it.
    REQUIRE(book.store.update(id, {.status = NoteStatus::Open, .queued = true, .fork = std::string{}}).has_value());
    WorkRunner second(notes(book), forks, host, "main", settings(), t0 + 1h);
    REQUIRE(second.pass(t0 + 1h));
    CHECK(book.store.read(id)->status == NoteStatus::Open);
    REQUIRE(forks.orders.size() == 2);
    CHECK(book.store.read(id)->fork == "f2");
}

TEST_CASE("A work session claims its notebook, runs passes and reports when stopped", "[notes][work]") {
    Notebook book;
    book.queue("First");
    FakeForks forks;
    FakeHost host;
    FakeHost other_host;
    auto timed = settings(1);
    timed.deadline = WorkClock::now() + 8h;
    auto session = WorkSession::start(notes(book), forks, host, "main", timed,
                                      {.period = std::chrono::milliseconds(5)});
    REQUIRE(session.has_value());
    CHECK_THAT((*session)->start_text(), ContainsSubstring("1 queued note"));
    CHECK(core::llm::routing::quota_spend_deadline() == timed.deadline);

    // A second run on the same notebook is refused while the first runs.
    const auto second = WorkSession::start(notes(book), forks, other_host, "other", settings(1), {});
    REQUIRE_FALSE(second.has_value());
    CHECK_THAT(second.error(), ContainsSubstring("already runs on this notebook"));

    for (int i = 0; i < 400 && host.passes < 2; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    (*session)->stop();
    CHECK_FALSE((*session)->running());
    CHECK(forks.orders.size() == 1);
    CHECK_FALSE(core::llm::routing::quota_spend_deadline().has_value());
    CHECK_THAT(host.all_reports(), ContainsSubstring("Work mode off"));

    // Once it ended, the notebook can be worked again.
    auto again = WorkSession::start(notes(book), forks, other_host, "main", settings(1), {});
    REQUIRE(again.has_value());
    (*again)->stop();
}

TEST_CASE("A work session ends when its host says it cannot go on", "[notes][work]") {
    Notebook book;
    FakeForks forks;
    FakeHost host;
    host.ended = "the thread that turned it on is closed";
    auto session = WorkSession::start(notes(book), forks, host, "main", settings(1),
                                      {.period = std::chrono::milliseconds(5)});
    REQUIRE(session.has_value());
    for (int i = 0; i < 400 && (*session)->running(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    CHECK_FALSE((*session)->running());
    (*session)->stop();  // its last report is written as it ends
    CHECK_THAT(host.all_reports(), ContainsSubstring("Work mode ends: the thread that turned it on is closed"));
}

TEST_CASE("The end time stops the forks even when nothing can be read", "[notes][work]") {
    Notebook book;
    book.queue("First");
    FakeForks forks;
    FakeHost host;
    auto timed = settings(1);
    timed.deadline = t0 + 8h;
    WorkRunner runner(notes(book), forks, host, "main", timed, t0);
    REQUIRE(runner.pass(t0));
    forks.fail_status = "the session store is locked";
    host.turns["f1"] = {.exists = true, .active = true};
    CHECK(runner.pass(t0 + 8h));
    CHECK(host.stopped == std::vector<std::string>{"f1"});
    // It keeps going while the fork runs, past the usual three failures...
    CHECK(runner.pass(t0 + 8h + 1min));
    CHECK(runner.pass(t0 + 8h + 2min));
    CHECK(runner.pass(t0 + 8h + 3min));
    // ...and once the fork's turn ended, its work is committed, reads or not.
    host.turns["f1"] = {.exists = true, .active = false};
    CHECK_FALSE(runner.pass(t0 + 8h + 4min));
    CHECK(host.checkpoints == std::vector<fs::path>{"/tmp/wt-f1"});
    CHECK(runner.summary().left == 1);
    // ...but not forever.
    forks.fail_status = "still locked";
    WorkRunner stuck(notes(book), forks, host, "main", timed, t0);
    CHECK(stuck.pass(t0 + 1h));  // before the end time a timed run keeps trying
    CHECK(stuck.pass(t0 + 2h));
    CHECK(stuck.pass(t0 + 3h));
    CHECK(stuck.pass(t0 + 4h));
    CHECK_FALSE(stuck.pass(t0 + 8h + 11min));
}

TEST_CASE("Two items that read the same run one after the other", "[notes][work]") {
    Notebook book;
    const auto id = book.queue("Week", "- [ ] Deploy\n- [ ] Deploy\n- [ ] Other\n");
    FakeForks forks;
    FakeHost host;
    WorkRunner runner(notes(book, ListMode::Parallel), forks, host, "main", settings(3), t0);
    REQUIRE(runner.pass(t0));
    REQUIRE(forks.orders.size() == 2);
    CHECK_THAT(host.all_reports(), !ContainsSubstring("could not start"));
    forks.finish("f1");
    REQUIRE(runner.pass(t0 + 10s));
    REQUIRE(forks.orders.size() == 3);
    const auto items = list_items(book.store.read(id).value());
    REQUIRE(items.size() == 2);
    CHECK(items[0].text == "Deploy");
    CHECK(items[0].fork == "f3");
}

TEST_CASE("A list note keeps its started items when the list mode changes to whole", "[notes][work]") {
    Notebook book;
    const auto id = book.queue("Week", "- [ ] One\n- [ ] Two\n");
    FakeForks forks;
    FakeHost host;
    {
        WorkRunner first(notes(book, ListMode::InOrder), forks, host, "main", settings(2), t0);
        REQUIRE(first.pass(t0));
        (void)first.finish(t0 + 1min);
    }
    REQUIRE(list_items(book.store.read(id).value())[0].fork == "f1");
    WorkRunner second(notes(book, ListMode::Whole), forks, host, "main", settings(2), t0 + 1h);
    REQUIRE(second.pass(t0 + 1h));
    CHECK(forks.orders.size() == 1);  // no fork for the whole note while its first item works
}

TEST_CASE("A feature spec is worked whole; a list of work items item by item", "[notes][work]") {
    const auto note_with = [](std::string body, std::string work = {}) {
        Note note;
        note.body = std::move(body);
        note.work = std::move(work);
        return note;
    };
    const auto spec = note_with(
        "# Export to CSV\n\nUsers want their reports as CSV. Add an Export button to the report page.\n"
        "Use the existing serializer; keep column order.\n\nLarge reports must stream.\n\n"
        "## Acceptance\n\n- [ ] the button downloads a .csv\n- [ ] headers match the table\n");
    CHECK_FALSE(worked_by_item(spec, ListMode::InOrder));
    CHECK(worked_by_item(note_with(spec.body, "items"), ListMode::InOrder));

    // Short specs too: a line of prose and two criteria are one task.
    CHECK_FALSE(worked_by_item(note_with("# Export\n\nAdd an Export button.\n\n- [ ] downloads a csv\n"
                                         "- [ ] headers match\n"), ListMode::InOrder));
    CHECK_FALSE(worked_by_item(note_with("## Acceptance criteria\n- [ ] a\n- [ ] b\n- [ ] c\n"), ListMode::InOrder));
    CHECK(worked_by_item(note_with("- TODO First task\n- TODO Second task\n- DONE Old task\n"), ListMode::InOrder));
    CHECK(worked_by_item(note_with("1. [ ] one\n2. [ ] two\n3. [x] three\n"), ListMode::InOrder));
    const auto week = note_with("# This week\n\n- [ ] Grok adapter\n- [ ] Its tests\n- [x] Quota bug\nNotes: ask Bob.\n");
    CHECK(worked_by_item(week, ListMode::InOrder));
    CHECK_FALSE(worked_by_item(note_with(week.body, "whole"), ListMode::InOrder));
    CHECK_FALSE(worked_by_item(week, ListMode::Whole));
}

TEST_CASE("A fork waiting for the user is told once and counted", "[notes][work]") {
    Notebook book;
    book.queue("First");
    FakeForks forks;
    FakeHost host;
    WorkRunner runner(notes(book), forks, host, "main", settings(1), t0);
    REQUIRE(runner.pass(t0));
    host.turns["f1"] = {.exists = true, .active = true, .waiting_for_user = true};
    REQUIRE(runner.pass(t0 + 10s));
    REQUIRE(runner.pass(t0 + 20s));
    CHECK(runner.summary().asking == 1);
    CHECK_THAT(status_line(runner.summary(), t0), ContainsSubstring("1 waiting for you"));
    const auto reports = host.all_reports();
    const auto first = reports.find("waits for you");
    REQUIRE(first != std::string::npos);
    CHECK(reports.find("waits for you", first + 1) == std::string::npos);
    host.turns["f1"] = {.exists = true, .active = true};
    REQUIRE(runner.pass(t0 + 30s));
    CHECK(runner.summary().asking == 0);
}

TEST_CASE("A delivery counts once the delivering turn has ended", "[notes][work]") {
    Notebook book;
    const auto id = book.queue("First");
    FakeForks forks;
    FakeHost host;
    WorkRunner runner(notes(book), forks, host, "main", settings(1), t0);
    REQUIRE(runner.pass(t0));
    forks.finish("f1");
    host.turns["f1"] = {.exists = true, .active = true};  // still writing after deliver
    REQUIRE(runner.pass(t0 + 10s));
    CHECK(runner.summary().delivered == 0);
    CHECK(host.checkpoints.empty());
    host.turns["f1"] = {.exists = true};
    REQUIRE(runner.pass(t0 + 20s));
    CHECK(runner.summary().delivered == 1);
    CHECK(host.checkpoints.size() == 1);
    CHECK(book.store.read(id)->status == NoteStatus::Done);
}

TEST_CASE("Repeated start failures stop new starts, not the care of running forks", "[notes][work]") {
    Notebook book;
    book.queue("First");
    for (int i = 0; i < 3; ++i) book.queue(std::format("Later {}", i));
    FakeForks forks;
    FakeHost host;
    WorkRunner runner(notes(book), forks, host, "main", settings(4), t0);
    forks.refuse.clear();
    REQUIRE(runner.pass(t0));  // starts all four
    REQUIRE(forks.orders.size() == 4);
    forks.finish("f2");
    forks.finish("f3");
    forks.finish("f4");
    book.queue("Never");
    forks.refuse = "the worktree cannot be created";
    for (int i = 1; i <= 4; ++i) CHECK(runner.pass(t0 + i * 10s));  // f1 still works
    CHECK_THAT(host.all_reports(), ContainsSubstring("starts nothing more"));
    forks.stop("f1");
    forks.finish("f1");
    CHECK_FALSE(runner.pass(t0 + 1min));
    CHECK(runner.summary().delivered == 4);
}

TEST_CASE("An unreadable notebook does not stop the care of running forks", "[notes][work]") {
    /// The notebook, until it cannot be read.
    class Unreadable final : public TaskSource {
    public:
        explicit Unreadable(std::unique_ptr<TaskSource> inner, const bool& broken) : inner_(std::move(inner)), broken_(broken) {}
        std::expected<void, std::string> open() override { return inner_->open(); }
        void close() override { inner_->close(); }
        std::string location() const override { return inner_->location(); }
        std::string backlog() override { return inner_->backlog(); }
        std::expected<void, std::string> refresh() override {
            if (broken_) return std::unexpected("permission denied");
            return inner_->refresh();
        }
        bool owns(std::string_view key) const override { return inner_->owns(key); }
        std::vector<Task> ready(const std::map<std::string, core::fork::ForkView>& forks) override {
            return inner_->ready(forks);
        }
        std::expected<void, std::string> started(std::string_view key, std::string_view fork) override {
            return inner_->started(key, fork);
        }
        std::expected<bool, std::string> done(std::string_view key, std::string_view fork) override {
            return inner_->done(key, fork);
        }
        std::expected<std::string, std::string> wrap_up(std::string_view title, std::string_view report) override {
            return inner_->wrap_up(title, report);
        }

    private:
        std::unique_ptr<TaskSource> inner_;
        const bool& broken_;
    };

    Notebook book;
    book.queue("First");
    FakeForks forks;
    FakeHost host;
    bool broken = false;
    WorkRunner runner(std::make_unique<Unreadable>(notes(book), broken), forks, host, "main", settings(1), t0);
    REQUIRE(runner.pass(t0));
    broken = true;
    forks.stop("f1");
    CHECK(runner.pass(t0 + 1min));
    CHECK_THAT(host.all_reports(), ContainsSubstring("cannot read"));
    REQUIRE(host.sent.size() == 1);  // the reminder still went out
    CHECK(host.sent[0].second == nudge_prompt());
    book.queue("Second");
    CHECK(runner.pass(t0 + 3min));   // nothing new starts while it cannot be read
    CHECK(forks.orders.size() == 1);
}
