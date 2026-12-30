#include "ForkTool.hpp"

#include "ToolObjectArguments.hpp"
#include "ToolNames.hpp"
#include "../power/WakeHold.hpp"
#include "../utils/JsonUtils.hpp"
#include "../utils/JsonWriter.hpp"
#include "../utils/StringUtils.hpp"

#include <simdjson.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <expected>
#include <format>
#include <string_view>
#include <utility>

namespace core::tools {

namespace {

namespace fork = core::fork;

constexpr std::size_t kMaxTitleLength = 80;
constexpr std::size_t kMaxGroupLength = 64;
constexpr std::int64_t kMaxWaitSeconds = 3600;
/// Keeps `at` within int; no conversation holds this many prompts.
constexpr std::int64_t kMaxPromptIndex = 1'000'000;

[[nodiscard]] std::string error_json(std::string_view message) {
    return std::format(R"({{"error":"{}"}})", core::utils::escape_json_string(message));
}

/// A string argument, trimmed; empty when absent. A present value of another
/// type is an error, so a model that sends `"group": 3` hears about it.
[[nodiscard]] std::expected<std::string, std::string> text_argument(
    simdjson::dom::object args, std::string_view key) {
    auto field = args[key];
    if (field.error() != simdjson::SUCCESS || field.is_null()) return std::string{};
    std::string_view value;
    if (field.get(value) != simdjson::SUCCESS) {
        return std::unexpected(std::format("'{}' must be a string.", key));
    }
    return core::utils::str::trim_ascii_copy(value);
}

[[nodiscard]] std::expected<std::string, std::string> required_text(
    simdjson::dom::object args, std::string_view key, std::string_view action) {
    auto value = text_argument(args, key);
    if (value && value->empty()) {
        return std::unexpected(std::format("'{}' requires '{}'.", action, key));
    }
    return value;
}

/// Whether @p verification only holds the place of an answer.
[[nodiscard]] bool is_placeholder(std::string_view verification) {
    constexpr std::array<std::string_view, 9> kPlaceholders{
        "tbd", "todo", "pending", "n/a", "na", "none", "-", "unverified", "not verified"};
    auto text = core::utils::str::to_lower_ascii_copy(verification);
    while (text.ends_with('.')) text.pop_back();
    return std::ranges::contains(kPlaceholders, text);
}

[[nodiscard]] std::expected<bool, std::string> flag_argument(simdjson::dom::object args,
                                                             std::string_view key) {
    auto field = args[key];
    if (field.error() != simdjson::SUCCESS || field.is_null()) return false;
    bool value = false;
    if (field.get(value) != simdjson::SUCCESS) {
        return std::unexpected(std::format("'{}' must be true or false.", key));
    }
    return value;
}

[[nodiscard]] std::string_view state_of(const fork::ForkView& view) noexcept {
    if (view.member.delivery) return fork::to_string(view.member.delivery->outcome);
    if (view.running) return "running";
    if (view.halt) return fork::to_string(*view.halt);
    return "stopped";
}

/// Whether a fork's entry carries its delivery's texts, or leaves them to a
/// report beside it that already holds them.
enum class DeliveryTexts { inline_, in_report };

void write_fork(core::utils::JsonWriter& w, const fork::ForkView& view, DeliveryTexts texts) {
    const auto& child = view.member.child;
    auto _ = w.object();
    w.kv_str("fork_id", child.session_id)
        .comma().kv_str("title", child.title)
        .comma().kv_str("thread", view.thread)
        .comma().kv_str("group", child.group)
        .comma().kv_str("working_dir", child.working_dir)
        .comma().kv_str("state", state_of(view));
    if (!view.halt_detail.empty()) w.comma().kv_str("halt_detail", view.halt_detail);
    if (!child.branch.empty()) w.comma().kv_str("branch", child.branch);
    if (child.landed) w.comma().kv_bool("landed", true);
    if (const auto& delivery = view.member.delivery; delivery && texts == DeliveryTexts::inline_) {
        w.comma().kv_str("summary", delivery->summary);
        if (!delivery->artifacts.empty()) w.comma().kv_str("artifacts", delivery->artifacts);
        if (!delivery->verification.empty()) {
            w.comma().kv_str("verification", delivery->verification);
        }
        if (!delivery->delivered_at.empty()) {
            w.comma().kv_str("delivered_at", delivery->delivered_at);
        }
    }
}

void write_forks(core::utils::JsonWriter& w, const std::vector<fork::ForkView>& forks,
                 DeliveryTexts texts = DeliveryTexts::inline_) {
    w.key("forks");
    auto _ = w.array();
    for (std::size_t i = 0; i < forks.size(); ++i) {
        if (i > 0) w.comma();
        write_fork(w, forks[i], texts);
    }
}

[[nodiscard]] std::string render_started(const fork::Started& started) {
    core::utils::JsonWriter w(1024);
    {
        auto _ = w.object();
        w.kv_str("action", "start")
            .comma().kv_str("fork_id", started.fork_id)
            .comma().kv_str("thread", started.thread)
            .comma().kv_str("working_dir", started.working_dir)
            .comma().kv_str("group", started.group)
            .comma().kv_str("isolation", fork::to_string(started.isolation))
            .comma().kv_str("isolation_reason", started.isolation_reason);
        if (!started.branch.empty()) w.comma().kv_str("branch", started.branch);
        if (!started.base.empty()) w.comma().kv_str("base", started.base);
        w.comma().kv_num("inherited_messages", started.inherited_messages)
            .comma().kv_str("context", fork::to_string(started.inheritance));
        if (started.kept_prompts) {
            w.comma().kv_num("kept_prompts", *started.kept_prompts)
                .comma().kv_num("prompts", started.prompts)
                .comma().kv_str("last_kept_prompt", started.last_kept_prompt);
            if (!started.first_dropped_prompt.empty()) {
                w.comma().kv_str("first_dropped_prompt", started.first_dropped_prompt);
            }
        }
        w.comma().kv_str("prompt_cache", started.cache_shared ? "shared" : "new")
            .comma().kv_str("prompt_cache_note", started.cache_note)
            .comma().kv_bool("writes_confined", started.writes_confined)
            .comma().kv_str("scope_note", started.scope_note)
            .comma().kv_bool("opened", started.opened)
            .comma().kv_str("note",
                "The fork works in the background. It reports back here when it delivers, "
                "so there is no need to wait for it unless you cannot continue without it.");
    }
    return std::move(w).take();
}

[[nodiscard]] std::string render_status(const fork::StatusReport& report) {
    core::utils::JsonWriter w(1024);
    {
        auto _ = w.object();
        w.kv_str("action", "status");
        if (report.origin) {
            w.comma().key("origin");
            auto _origin = w.object();
            w.kv_str("parent_id", report.origin->parent_id)
                .comma().kv_str("title", report.origin->title)
                .comma().kv_str("group", report.origin->group)
                .comma().kv_str("delivered", report.origin->delivery
                    ? fork::to_string(report.origin->delivery->outcome)
                    : std::string_view("not yet"));
        }
        w.comma();
        write_forks(w, report.forks);
        w.comma().key("groups");
        auto _groups = w.array();
        for (std::size_t i = 0; i < report.groups.size(); ++i) {
            if (i > 0) w.comma();
            const auto& group = report.groups[i];
            auto _group = w.object();
            w.kv_str("name", group.name)
                .comma().kv_str("then", group.then)
                .comma().kv_bool("joined", group.joined);
        }
    }
    return std::move(w).take();
}

[[nodiscard]] std::string render_wait(const fork::WaitResult& result) {
    core::utils::JsonWriter w(1024 + result.report.size());
    {
        auto _ = w.object();
        w.kv_str("action", "wait")
            .comma().kv_bool("complete", result.complete);
        if (result.cancelled) w.comma().kv_bool("cancelled", true);
        if (result.stopped) w.comma().kv_bool("stopped", true);
        w.comma();
        // A complete wait's report already holds every delivery in full.
        write_forks(w, result.forks,
                    result.complete ? DeliveryTexts::in_report : DeliveryTexts::inline_);
        if (result.complete) {
            w.comma().kv_str("report", result.report);
        } else if (result.stopped) {
            w.comma().kv_str("note",
                "Every fork that has not delivered has stopped; each entry's state says why "
                "(failed, quota, asking, idle or closed). A stopped fork does not deliver on "
                "its own, so waiting longer is pointless. Once the cause is resolved, continue "
                "it with `fork` action \"resume\" (name the forks, or omit to resume every "
                "halted fork); a spent quota comes back on its own. A fork asking waits for an "
                "answer in its thread. Tell the user which forks stopped and why.");
        } else if (!result.cancelled) {
            w.comma().kv_str("note",
                "Not every fork has delivered yet. Continue with other work: a fork that "
                "delivers later reaches this conversation anyway.");
        }
    }
    return std::move(w).take();
}

[[nodiscard]] std::string land_note(const fork::LandReport& report) {
    const bool refused = std::ranges::any_of(
        report.forks, [](const fork::LandedFork& landed) { return !landed.landed; });
    const bool leftover = std::ranges::any_of(
        report.forks, [](const fork::LandedFork& landed) { return !landed.leftover.empty(); });
    std::string note;
    if (refused) {
        note = "Landing stopped at the fork with an error: nothing of that fork was applied, and "
               "the forks after it were not tried. Every fork listed as landed is in its "
               "checkout. Tell the user what stopped it; resolve it, or land the rest the other "
               "way.";
    } else if (report.own_work) {
        note = "Your work is in the checkout, and your worktree is removed, so your file tools "
               "and shell no longer have a directory here. Tell the user what landed and where, "
               "and end your turn.";
    } else if (report.how == fork::Landing::merge) {
        note = "The forks' branches are merged into the checkout. Files they changed may differ "
               "from what you read earlier; read them again before relying on them.";
    } else {
        note = "The forks' work is now uncommitted in the checkout, for the user to review. "
               "Files they changed may differ from what you read earlier; read them again "
               "before relying on them.";
    }
    note += leftover
        ? " Some worktrees or branches could not be removed (see `leftover`): tell the user."
        : " The landed forks' worktrees and branches are removed.";
    return note;
}

[[nodiscard]] std::string render_landed(const fork::LandReport& report) {
    constexpr std::size_t kListedFiles = 40;
    core::utils::JsonWriter w(1024);
    {
        auto _ = w.object();
        w.kv_str("action", "land").comma().kv_str("land_as", fork::to_string(report.how));
        w.comma().key("forks");
        {
            auto _forks = w.array();
            for (std::size_t i = 0; i < report.forks.size(); ++i) {
                if (i > 0) w.comma();
                const auto& landed = report.forks[i];
                auto _fork = w.object();
                w.kv_str("fork_id", landed.fork_id)
                    .comma().kv_str("title", landed.title)
                    .comma().kv_str("branch", landed.branch)
                    .comma().kv_str("checkout", landed.checkout)
                    .comma().kv_bool("landed", landed.landed);
                if (!landed.landed) {
                    w.comma().kv_str("error", landed.error);
                    continue;
                }
                if (!landed.merge_commit.empty()) {
                    w.comma().kv_str("merge_commit", landed.merge_commit);
                }
                if (!landed.leftover.empty()) w.comma().kv_str("leftover", landed.leftover);
                w.comma().kv_num("files_changed", landed.files.size()).comma().key("files");
                auto _files = w.array();
                for (std::size_t f = 0; f < std::min(landed.files.size(), kListedFiles); ++f) {
                    if (f > 0) w.comma();
                    w.str(landed.files[f]);
                }
            }
        }
        w.comma().kv_str("note", land_note(report));
    }
    return std::move(w).take();
}

[[nodiscard]] std::string render_delivered(const fork::Delivered& delivered) {
    core::utils::JsonWriter w(512);
    {
        auto _ = w.object();
        w.kv_str("action", "deliver")
            .comma().kv_bool("delivered", true)
            .comma().kv_str("parent_id", delivered.parent_id)
            .comma().kv_str("group", delivered.group)
            .comma().kv_bool("parent_present", delivered.parent_present)
            .comma().kv_str("note", delivered.parent_present
                ? "The parent thread has your delivery. If the user asks for more, deliver "
                  "again when the work changes."
                : "The parent thread is not open; it receives your delivery when it is "
                  "opened again.");
    }
    return std::move(w).take();
}

[[nodiscard]] std::string render_resumed(const fork::Resumed& resumed) {
    core::utils::JsonWriter w(1024);
    {
        auto _ = w.object();
        w.kv_str("action", "resume");
        w.comma().key("forks");
        auto _forks = w.array();
        std::size_t n_resumed = 0;
        for (std::size_t i = 0; i < resumed.forks.size(); ++i) {
            if (i > 0) w.comma();
            const auto& entry = resumed.forks[i];
            auto _fork = w.object();
            w.kv_str("fork_id", entry.fork_id).comma().kv_str("title", entry.title);
            if (entry.resumed) {
                w.comma().kv_bool("resumed", true);
                ++n_resumed;
            } else if (entry.asking) {
                w.comma().kv_str("state", "asking");
            } else if (entry.running) {
                w.comma().kv_str("state", "running");
            } else if (entry.delivered) {
                w.comma().kv_str("state", "delivered");
            } else {
                w.comma().kv_str("error", entry.error);
            }
        }
        w.comma().kv_str("note", n_resumed > 0
            ? "Resumed forks continue their assignment and deliver when done; their deliveries "
              "reach this conversation. A fork already running or delivered is left as it is; one "
              "asking waits for the user's answer in its thread."
            : "No fork was resumed: each was already running, asking the user (only their answer "
              "in its thread moves it on), already delivered, or could not be opened. A halted "
              "fork whose thread is closed must be opened to continue.");
    }
    return std::move(w).take();
}

[[nodiscard]] std::string render_told(const fork::Told& told) {
    core::utils::JsonWriter w(512);
    {
        auto _ = w.object();
        w.kv_str("action", "tell").comma().key("forks");
        bool halted = false;
        {
            auto _forks = w.array();
            for (std::size_t i = 0; i < told.forks.size(); ++i) {
                if (i > 0) w.comma();
                const auto& entry = told.forks[i];
                auto _fork = w.object();
                w.kv_str("fork_id", entry.fork_id)
                    .comma().kv_str("title", entry.title)
                    .comma().kv_bool("told", entry.told);
                if (entry.told) {
                    w.comma().kv_bool("running", entry.running);
                    halted = halted || !entry.running;
                } else {
                    w.comma().kv_str("error", entry.error);
                }
            }
        }
        if (halted) {
            w.comma().kv_str("note",
                "A fork that is not running has the message, but reads it only once it "
                "continues: resume it, or, if it asks the user something, once they answer.");
        }
    }
    return std::move(w).take();
}

[[nodiscard]] std::expected<fork::StartOrder, std::string> parse_start(simdjson::dom::object args) {
    fork::StartOrder order;
    auto title = required_text(args, "title", "start");
    if (!title) return std::unexpected(title.error());
    if (title->size() > kMaxTitleLength) {
        return std::unexpected(std::format("'title' is a label: keep it under {} characters.",
                                           kMaxTitleLength));
    }
    order.title = std::move(*title);
    auto task = required_text(args, "task", "start");
    if (!task) return std::unexpected(task.error());
    order.task = std::move(*task);

    auto context = text_argument(args, "context");
    if (!context) return std::unexpected(context.error());
    if (!context->empty()) {
        const auto inheritance = fork::parse_inheritance(*context);
        if (!inheritance) return std::unexpected("'context' must be full, answers or none.");
        order.inheritance = *inheritance;
    }
    if (auto field = args["at"]; field.error() == simdjson::SUCCESS && !field.is_null()) {
        std::int64_t at = 0;
        if (field.get(at) != simdjson::SUCCESS || at == 0 || at < -kMaxPromptIndex
            || at > kMaxPromptIndex) {
            return std::unexpected(
                "'at' is the number of one of the user's prompts: 1 the first, -1 the latest.");
        }
        if (order.inheritance == fork::Inheritance::none) {
            return std::unexpected(
                "'at' picks which turns the fork inherits, and context none inherits none.");
        }
        order.at = static_cast<int>(at);
    }
    auto isolation = text_argument(args, "isolation");
    if (!isolation) return std::unexpected(isolation.error());
    if (!isolation->empty()) {
        const auto parsed = fork::parse_isolation(*isolation);
        if (!parsed) return std::unexpected("'isolation' must be auto, shared or worktree.");
        order.isolation = *parsed;
    }
    auto base = text_argument(args, "base");
    if (!base) return std::unexpected(base.error());
    order.base = std::move(*base);
    auto cwd = text_argument(args, "cwd");
    if (!cwd) return std::unexpected(cwd.error());
    order.working_dir = std::move(*cwd);
    auto group = text_argument(args, "group");
    if (!group) return std::unexpected(group.error());
    if (group->size() > kMaxGroupLength) {
        return std::unexpected(std::format("'group' is a name: keep it under {} characters.",
                                           kMaxGroupLength));
    }
    order.group = std::move(*group);
    auto then = text_argument(args, "then");
    if (!then) return std::unexpected(then.error());
    order.then = std::move(*then);
    auto open = flag_argument(args, "open");
    if (!open) return std::unexpected(open.error());
    order.open = *open;
    return order;
}

/// Which forks a wait or a landing is about: a `group`, the listed `forks`
/// (ids), or neither.
struct Selection {
    std::string group;
    std::vector<std::string> forks;
};

/// The selection in @p args; @p naming says, for the refusal, what the
/// action does with it ("Wait for", "Land").
[[nodiscard]] std::expected<Selection, std::string> parse_selection(simdjson::dom::object args,
                                                                    std::string_view naming) {
    Selection selection;
    auto group = text_argument(args, "group");
    if (!group) return std::unexpected(group.error());
    selection.group = std::move(*group);
    if (auto field = args["forks"]; field.error() == simdjson::SUCCESS && !field.is_null()) {
        simdjson::dom::array listed;
        if (field.get(listed) != simdjson::SUCCESS) {
            return std::unexpected("'forks' must be an array of fork ids.");
        }
        for (simdjson::dom::element id : listed) {
            std::string_view value;
            if (id.get(value) != simdjson::SUCCESS || value.empty()) {
                return std::unexpected("'forks' must be an array of fork ids.");
            }
            selection.forks.emplace_back(value);
        }
    }
    if (!selection.group.empty() && !selection.forks.empty()) {
        return std::unexpected(std::format("{} a 'group' or 'forks', not both.", naming));
    }
    return selection;
}

[[nodiscard]] std::expected<fork::WaitOrder, std::string> parse_wait(simdjson::dom::object args) {
    auto selection = parse_selection(args, "Wait for");
    if (!selection) return std::unexpected(selection.error());
    fork::WaitOrder order{.group = std::move(selection->group),
                          .forks = std::move(selection->forks)};
    if (auto field = args["timeout_seconds"];
        field.error() == simdjson::SUCCESS && !field.is_null()) {
        std::int64_t seconds = 0;
        if (field.get(seconds) != simdjson::SUCCESS || seconds < 1 || seconds > kMaxWaitSeconds) {
            return std::unexpected(std::format(
                "'timeout_seconds' must be a whole number from 1 to {}.", kMaxWaitSeconds));
        }
        order.timeout = std::chrono::seconds(seconds);
    }
    return order;
}

[[nodiscard]] std::expected<fork::LandOrder, std::string> parse_land(simdjson::dom::object args) {
    auto selection = parse_selection(args, "Land");
    if (!selection) return std::unexpected(selection.error());
    fork::LandOrder order{.group = std::move(selection->group),
                          .forks = std::move(selection->forks)};
    auto how = text_argument(args, "land_as");
    if (!how) return std::unexpected(how.error());
    if (!how->empty()) {
        const auto parsed = fork::parse_landing(*how);
        if (!parsed) return std::unexpected("'land_as' must be changes or merge.");
        order.how = *parsed;
    }
    return order;
}

[[nodiscard]] std::expected<fork::DeliverOrder, std::string> parse_deliver(
    simdjson::dom::object args) {
    fork::DeliverOrder order;
    auto outcome = required_text(args, "outcome", "deliver");
    if (!outcome) return std::unexpected(outcome.error());
    const auto parsed = fork::parse_outcome(*outcome);
    if (!parsed || *parsed == fork::Outcome::abandoned) {
        return std::unexpected("'outcome' must be done or blocked.");
    }
    order.outcome = *parsed;
    auto summary = required_text(args, "summary", "deliver");
    if (!summary) return std::unexpected(summary.error());
    order.summary = std::move(*summary);
    auto artifacts = text_argument(args, "artifacts");
    if (!artifacts) return std::unexpected(artifacts.error());
    order.artifacts = std::move(*artifacts);
    auto verification = text_argument(args, "verification");
    if (!verification) return std::unexpected(verification.error());
    order.verification = std::move(*verification);
    if (order.outcome == fork::Outcome::done
        && (order.verification.empty() || is_placeholder(order.verification))) {
        return std::unexpected(
            "'deliver' with outcome done requires 'verification': what you ran or read to check "
            "the work, and the result. If you could not check it, say so and why.");
    }
    return order;
}

[[nodiscard]] std::expected<fork::TellOrder, std::string> parse_tell(simdjson::dom::object args) {
    auto message = required_text(args, "message", "tell");
    if (!message) return std::unexpected(message.error());
    auto selection = parse_selection(args, "Tell");
    if (!selection) return std::unexpected(selection.error());
    return fork::TellOrder{.message = std::move(*message),
                           .group = std::move(selection->group),
                           .forks = std::move(selection->forks)};
}

[[nodiscard]] std::expected<fork::ResumeOrder, std::string> parse_resume(simdjson::dom::object args) {
    auto selection = parse_selection(args, "Resume");
    if (!selection) return std::unexpected(selection.error());
    return fork::ResumeOrder{.group = std::move(selection->group),
                             .forks = std::move(selection->forks)};
}

} // namespace

ToolDefinition ForkTool::get_definition() const {
    return {
        .name = std::string(names::kFork),
        .title = "Fork",
        .description =
            "Fork this conversation into a new thread that works on its own and reports back. "
            "A fork starts as a copy of this conversation, runs in a thread the user can open "
            "and steer, and keeps going while you continue. Use it for work that can go on in "
            "parallel and deserves its own thread: another repository of the workspace, an "
            "independent part of the change, or something the user wants done on the side. "
            "For a quick lookup or a bounded subtask whose answer you need now, use task.\n"
            "Actions:\n"
            "- start: `title` (a short label) and `task` (what the fork must achieve and when "
            "it is done). Optional: `context` (what it inherits of this conversation. full: "
            "everything, the default when it works in this directory, where it re-reads this "
            "conversation's prompt cache; answers: requests and answers only, the default "
            "anywhere else, where every inherited message would be sent anew on each of its "
            "requests; none: the task alone), `at` (fork from an earlier turn: the last of "
            "the user's prompts whose turn the fork keeps, 1 the first, -1 the latest; -2 "
            "leaves out the current turn. Use it to leave a dead end behind), `cwd` (a "
            "directory of "
            "the workspace, e.g. another repository), `isolation` (auto, the default: its own "
            "git worktree when another thread already writes in that repository; shared; "
            "worktree), `base` (a branch, tag or commit such as upstream/main: the fork gets "
            "its own worktree on a new branch from it, without this checkout's uncommitted "
            "changes. Use it for work that becomes a pull request, or in a repository another "
            "workspace root builds against, whose checkout must stay as it is; fetch first "
            "when the remote branch must be current), `group` (forks of one group report "
            "together once all delivered), "
            "`then` (what you do when the group joins: this conversation then continues with "
            "it on its own, but only if every fork finished), `open` (show the fork to the "
            "user now).\n"
            "- status: the forks you started and what they delivered.\n"
            "- wait: blocks until a `group`, the listed `forks`, or every working fork has "
            "delivered or every one of them still without a delivery has stopped, for up to "
            "`timeout_seconds` (600 by default), and returns their "
            "report. Wait only when you cannot continue without the result: a fork that "
            "delivers later reaches this conversation anyway.\n"
            "- tell: hands `message` to a `group`, the listed `forks`, or every working fork, "
            "which read it before their next step. Use it when you learn something that "
            "changes their work. It does not reach a fork that already delivered.\n"
            "- deliver (inside a fork only): hand your assignment back with `outcome` (done "
            "or blocked), `summary`, `artifacts` (branch, commits, pull request) and "
            "`verification` (required for done: how you checked the work, or why you could "
            "not).\n"
            "- resume: continue forks that stopped without delivering (a `group`, the listed "
            "`forks`, or every halted fork). A fork whose provider failed or whose turn ended "
            "is restarted from where it stopped; a closed thread is reopened. Use it once the "
            "cause is resolved (a spent quota comes back on its own); a fork waiting for the "
            "user needs an answer in its thread instead.\n"
            "- land: brings the work of forks that ran in a worktree (a `group`, the listed "
            "`forks`, or every delivered one) into the checkout each stands in for, then "
            "removes the fork's worktree and branch. `land_as` changes (the default: what the "
            "fork changed, committed or not, becomes uncommitted changes for the user to "
            "review) or merge (merges the fork's branch; its work must be committed). All or "
            "nothing per fork: a fork whose work does not apply cleanly lands nothing and "
            "stops the landing. Land once a fork delivered and its work is wanted, rather "
            "than merging or removing a fork's worktree with git yourself. Inside a fork, "
            "`land` alone lands your own work, when your user asks for it in their "
            "checkout.\n"
            "At most 4 forks work at once, and a fork cannot fork.",
        .input_schema =
            R"({"type":"object","properties":{"action":{"type":"string","enum":["start","status","wait","tell","deliver","resume","land"]},"title":{"type":"string","description":"start: short label for the fork's thread."},"task":{"type":"string","description":"start: what the fork must achieve and when it is done."},"context":{"type":"string","enum":["full","answers","none"],"description":"start: how much of this conversation the fork inherits."},"at":{"type":"integer","description":"start: the last of the user's prompts whose turn the fork keeps: 1 the first, -1 the latest."},"cwd":{"type":"string","description":"start: the fork's working directory, inside the workspace."},"isolation":{"type":"string","enum":["auto","shared","worktree"],"description":"start: where the fork writes."},"base":{"type":"string","description":"start: the branch, tag or commit the fork's new branch starts from, in its own worktree."},"group":{"type":"string","description":"start: forks of one group report together. wait, tell, resume, land: the group to act on."},"then":{"type":"string","description":"start: what this conversation does once the group joins."},"open":{"type":"boolean","description":"start: show the fork to the user now."},"forks":{"type":"array","items":{"type":"string"},"description":"wait, tell, resume, land: fork ids to act on."},"land_as":{"type":"string","enum":["changes","merge"],"description":"land: uncommitted changes (default) or a merge of the fork's branch."},"timeout_seconds":{"type":"integer","minimum":1,"maximum":3600,"description":"wait: longest wait."},"message":{"type":"string","description":"tell: what the forks should know."},"outcome":{"type":"string","enum":["done","blocked"],"description":"deliver: how the assignment ended."},"summary":{"type":"string","description":"deliver: what you did and found."},"artifacts":{"type":"string","description":"deliver: branch, commits, pull request."},"verification":{"type":"string","description":"deliver: how you checked the work, or why you could not. Required for done."}},"required":["action"],"additionalProperties":false})",
        // No hint: only `start` and `land` ask the user (needs_permission),
        // and the fork's own tools ask for themselves in its thread.
        .annotations = {},
        .agent_only = true,
        .primary_argument = "title",
    };
}

void ForkTool::set_host(std::shared_ptr<core::fork::ForkHost> host) {
    std::lock_guard lock(mutex_);
    host_ = std::move(host);
}

std::string ForkTool::execute(const std::string& json_args,
                              const core::context::SessionContext& context) {
    return run(json_args, context.session_id, {});
}

std::string ForkTool::execute(const std::string& json_args,
                              const ToolInvocationContext& invocation) {
    return run(json_args, invocation.session_context.session_id,
               invocation.cancellation_requested);
}

std::string ForkTool::run(const std::string& json_args,
                          std::string_view session_id,
                          const std::function<bool()>& cancelled) {
    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    if (parser.parse(json_args).get(doc) != simdjson::SUCCESS) {
        return error_json("Invalid JSON arguments for fork.");
    }
    if (auto invalid = detail::validate_object_arguments(
            doc, names::kFork,
            {"action", "title", "task", "context", "at", "cwd", "isolation", "base", "group", "then",
             "open", "forks", "timeout_seconds", "message", "outcome", "summary", "artifacts",
             "verification", "land_as"})) {
        return *invalid;
    }
    simdjson::dom::object args;
    if (doc.get(args) != simdjson::SUCCESS) args = simdjson::dom::object{};
    // Read exactly as sent: the permission gate asks the user about
    // `"action":"start"` and `"action":"land"` alone, so no other spelling
    // may start or land a fork.
    std::string_view action;
    if (args["action"].get(action) != simdjson::SUCCESS) {
        return error_json("'action' must be start, status, wait, tell, deliver, resume or land.");
    }

    std::shared_ptr<core::fork::ForkHost> host;
    {
        std::lock_guard lock(mutex_);
        host = host_;
    }
    if (!host) return error_json("Forking needs Filo's interactive threads, which this session does not have.");

    if (action == "start") {
        auto order = parse_start(args);
        if (!order) return error_json(order.error());
        auto started = host->start(session_id, *order);
        return started ? render_started(*started) : error_json(started.error());
    }
    if (action == "status") {
        auto group = text_argument(args, "group");
        if (!group) return error_json(group.error());
        auto report = host->status(session_id, *group);
        return report ? render_status(*report) : error_json(report.error());
    }
    if (action == "wait") {
        auto order = parse_wait(args);
        if (!order) return error_json(order.error());
        // The forks run turns of their own: this one only waits for them.
        const core::power::Waiting waiting(core::power::WaitingOn::Delegates);
        auto result = host->wait(session_id, *order, cancelled);
        return result ? render_wait(*result) : error_json(result.error());
    }
    if (action == "tell") {
        auto order = parse_tell(args);
        if (!order) return error_json(order.error());
        auto told = host->tell(session_id, *order);
        return told ? render_told(*told) : error_json(told.error());
    }
    if (action == "deliver") {
        auto order = parse_deliver(args);
        if (!order) return error_json(order.error());
        auto delivered = host->deliver(session_id, *order);
        return delivered ? render_delivered(*delivered) : error_json(delivered.error());
    }
    if (action == "resume") {
        auto order = parse_resume(args);
        if (!order) return error_json(order.error());
        auto resumed = host->resume(session_id, *order);
        return resumed ? render_resumed(*resumed) : error_json(resumed.error());
    }
    if (action == "land") {
        auto order = parse_land(args);
        if (!order) return error_json(order.error());
        auto landed = host->land(session_id, *order);
        return landed ? render_landed(*landed) : error_json(landed.error());
    }
    return error_json("'action' must be start, status, wait, tell, deliver, resume or land.");
}

} // namespace core::tools
