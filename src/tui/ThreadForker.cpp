#include "ThreadForker.hpp"

#include "core/fork/ConversationFork.hpp"
#include "core/fork/ForkMessages.hpp"
#include "core/fork/ForkWorkspace.hpp"
#include "core/scm/BranchWorktree.hpp"
#include "core/scm/MainCheckout.hpp"
#include "core/scm/WorktreeSupport.hpp"

#include <algorithm>
#include <chrono>
#include <format>
#include <system_error>
#include <utility>

namespace tui {

namespace fork = core::fork;
using core::workspace::SessionWorkspace;

namespace {

constexpr auto kWaitPoll = std::chrono::milliseconds(250);
/// How long every fork without a delivery must stay idle before a wait
/// gives up on them, so a turn that ends and another that starts at once
/// (a queued prompt, a resubmission) do not end it.
constexpr auto kStoppedGrace = std::chrono::seconds(2);

[[nodiscard]] std::string label_of(const ThreadRuntime::Ptr& runtime) {
    const auto metadata = runtime->metadata();
    return metadata.thread_name.empty() ? metadata.session_id : metadata.thread_name;
}

[[nodiscard]] std::string transcript_line(std::string_view text) {
    return std::format("\n{}\n", text);
}

[[nodiscard]] bool lists_child(const ThreadRuntime::Ptr& runtime, std::string_view fork_id) {
    const auto metadata = runtime->metadata();
    return std::ranges::any_of(metadata.forks.children, [&](const fork::Child& child) {
        return child.session_id == fork_id;
    });
}

/// Where the fork works inside its worktree: the same place, relative to
/// the repository, as the directory it was asked to work in.
[[nodiscard]] std::filesystem::path inside_worktree(const std::filesystem::path& worktree_root,
                                                    const std::filesystem::path& repository,
                                                    const std::filesystem::path& directory) {
    const auto relative = directory.lexically_relative(repository);
    return relative.empty() || relative == "." ? worktree_root : worktree_root / relative;
}

[[nodiscard]] std::string cache_note(bool shared, fork::Inheritance inheritance) {
    if (shared) {
        return "The fork's prompt starts like this conversation's and carries its cache key, "
               "so a provider can serve the fork's first request from this conversation's "
               "prompt cache.";
    }
    if (inheritance != fork::Inheritance::full) {
        return "The fork inherits only part of this conversation, so its prompt starts a "
               "new prompt cache.";
    }
    return "The fork works in another directory, so its system prompt differs and its "
           "prompt starts a new prompt cache.";
}

[[nodiscard]] std::string scope_note(const fork::ForkScope& scope,
                                     const std::filesystem::path& working_dir,
                                     const std::filesystem::path& replaced) {
    if (replaced.empty()) {
        return std::format(
            "The fork writes in {}, which it shares with this conversation: leave the files "
            "it works on to it until it delivers.",
            working_dir.string());
    }
    if (scope.confined) {
        return std::format(
            "Filo's file tools cannot write {} from the fork; it works in its worktree. Its "
            "shell is confined only when the sandbox is on.",
            replaced.string());
    }
    return std::format(
        "A workspace root still contains {}, so the fork's file tools could write there: "
        "only its assignment keeps it in its worktree.",
        replaced.string());
}

} // namespace

ThreadForker::ThreadForker(ThreadRuntimeRegistry& threads, Port port)
    : threads_(threads), port_(std::move(port)) {}

std::expected<fork::Started, std::string> ThreadForker::start(std::string_view caller,
                                                             const fork::StartOrder& order) {
    std::lock_guard lock(mutex_);
    if (closed_) return std::unexpected("Filo is closing; no new fork can start.");
    const auto parent = threads_.find(caller);
    if (!parent) return std::unexpected("Only a conversation open as a thread can fork.");

    auto metadata = parent->metadata();
    const auto deliveries = lookup();
    const std::string fork_id = port_.new_id();
    const std::string group = order.group.empty() ? fork_id : order.group;
    if (auto admitted = fork::ForkLedger(metadata.forks).admit(group, order.then, deliveries);
        !admitted) {
        return std::unexpected(admitted.error());
    }
    const auto parent_data = port_.snapshot(parent);
    if (!parent_data) return std::unexpected("This conversation could not be read to fork it.");

    const auto workspace = port_.workspace(parent);
    const auto working_dir = SessionWorkspace::normalize_path(
        order.working_dir.empty() ? workspace.primary()
                                  : workspace.resolve_path(order.working_dir));
    std::error_code ec;
    if (!std::filesystem::is_directory(working_dir, ec)) {
        return std::unexpected(std::format("'{}' is not an existing directory.", working_dir.string()));
    }
    const auto roots = workspace.ordered_roots();
    if (std::ranges::none_of(roots, [&](const auto& root) {
            return SessionWorkspace::is_subpath(root, working_dir);
        })) {
        return std::unexpected(std::format(
            "'{}' is outside the workspace. A fork works in one of the workspace's "
            "directories.",
            working_dir.string()));
    }

    const auto repository = core::scm::checkout_root(working_dir);
    bool shares_with_writer = false;
    if (!repository.empty()) {
        shares_with_writer = core::scm::checkout_root(workspace.primary()) == repository
            || std::ranges::any_of(metadata.forks.children, [&](const fork::Child& child) {
                   return child.branch.empty() && !deliveries(child.session_id)
                       && core::scm::checkout_root(child.working_dir) == repository;
               });
    }
    const auto choice = fork::choose_isolation(fork::IsolationFacts{
        .requested = order.isolation,
        .base = order.base,
        .repository = repository,
        .shares_with_writer = shares_with_writer,
        .worktrees_available = core::scm::worktrees_available(),
    });
    if (!choice) return std::unexpected(choice.error());

    std::filesystem::path fork_dir = working_dir;
    std::filesystem::path replaced;
    std::filesystem::path worktree_root;
    std::string branch;
    std::string start_tree;
    if (choice->isolation == fork::Isolation::worktree) {
        branch = std::format("filo/fork-{}-{}", core::scm::worktree::sanitize(order.title), fork_id);
        worktree_root = port_.worktrees_dir
            / std::format("{}-{}", core::scm::worktree::sanitize(repository.filename().string()),
                          fork_id);
        if (auto added = core::scm::add_branch_worktree(repository, worktree_root, branch,
                                                        order.base);
            !added) {
            return std::unexpected(added.error());
        }
        worktree_root = SessionWorkspace::normalize_path(worktree_root);
        fork_dir = inside_worktree(worktree_root, repository, working_dir);
        replaced = repository;
        // A directory the checkout has but the branch's commit does not
        // (untracked, or newer than the base) is missing from the worktree.
        if (!std::filesystem::is_directory(fork_dir, ec)) {
            core::scm::remove_branch_worktree(repository, worktree_root, branch);
            return std::unexpected(std::format(
                "'{}' is not on the fork's new branch. Fork from the repository's top, {}, "
                "and name the directory in the task.",
                working_dir.string(), repository.string()));
        }
        // What the worktree holds before the fork works, so landing later
        // takes the fork's own work and not the changes it started with.
        auto tree = core::scm::pin_start_tree(repository, worktree_root, branch);
        if (!tree) {
            core::scm::remove_branch_worktree(repository, worktree_root, branch);
            return std::unexpected(tree.error());
        }
        start_tree = std::move(*tree);
    }

    const bool cache_shared = order.inheritance == fork::Inheritance::full
        && fork_dir == workspace.primary();
    auto child = fork::fork_session(*parent_data, fork::ForkPlan{
        .session_id = fork_id,
        .created_at = port_.now(),
        .title = order.title,
        .group = group,
        .inheritance = order.inheritance,
        .working_dir = fork_dir.string(),
        .cache_key = cache_shared ? parent_data->session_id : std::string{},
        .replaced_checkout = replaced.string(),
    });
    const auto scope = fork::fork_workspace(workspace.snapshot(), fork_dir, replaced);
    auto opened = port_.open(child, scope.snapshot, parent);
    if (!opened) {
        if (!branch.empty()) core::scm::remove_branch_worktree(repository, worktree_root, branch);
        return std::unexpected(std::format("The fork's thread could not open: {}", opened.error()));
    }
    const auto& runtime = *opened;
    saved_.erase(fork_id);

    parent->mutate_metadata([&](ThreadRuntimeMetadata& live) {
        fork::ForkLedger(live.forks).record(
            fork::Child{
                .session_id = fork_id,
                .title = order.title,
                .group = group,
                .working_dir = fork_dir.string(),
                .branch = branch,
                .created_at = child.created_at,
                .start_tree = start_tree,
                .checkout = replaced.string(),
            },
            order.then);
    });
    port_.save(parent);

    port_.submit(runtime, fork::assignment_text(fork::Assignment{
        .parent_id = parent_data->session_id,
        .parent_label = label_of(parent),
        .title = order.title,
        .task = order.task,
        .inheritance = order.inheritance,
        .working_dir = fork_dir.string(),
        .group = group == fork_id ? std::string{} : group,
        .branch = branch,
        .replaced_checkout = replaced.string(),
        .worktree_root = worktree_root.string(),
        .base = order.base,
    }));
    if (order.open) port_.show(runtime);

    return fork::Started{
        .fork_id = fork_id,
        .thread = label_of(runtime),
        .working_dir = fork_dir.string(),
        .group = group,
        .isolation = choice->isolation,
        .isolation_reason = choice->reason,
        .branch = branch,
        .base = order.base,
        .inherited_messages = child.messages.size(),
        .cache_shared = cache_shared,
        .cache_note = cache_note(cache_shared, order.inheritance),
        .writes_confined = replaced.empty() || scope.confined,
        .scope_note = scope_note(scope, fork_dir, replaced),
        .opened = order.open,
    };
}

std::expected<fork::StatusReport, std::string> ThreadForker::status(std::string_view caller,
                                                                   std::string_view group) {
    std::lock_guard lock(mutex_);
    const auto runtime = threads_.find(caller);
    if (!runtime) return std::unexpected("Only a conversation open as a thread has forks.");
    auto metadata = runtime->metadata();
    fork::ForkLedger ledger(metadata.forks);
    if (!group.empty() && ledger.group(group) == nullptr) {
        return std::unexpected(std::format("This conversation has no group '{}'.", group));
    }
    fork::StatusReport report{
        .origin = metadata.forks.origin,
        .forks = views(ledger.members(group, lookup())),
    };
    for (const auto& known : metadata.forks.groups) {
        if (group.empty() || known.name == group) report.groups.push_back(known);
    }
    // The conversation read these deliveries here: no report repeats them.
    // A group with a follow-up still joins on its own, to start it.
    std::vector<fork::Member> heard;
    for (const auto& view : report.forks) {
        if (view.member.delivery) heard.push_back(view.member);
    }
    if (!heard.empty()) {
        settle_heard(runtime, heard, /*join_follow_ups=*/false);
        port_.save(runtime);
    }
    return report;
}

std::expected<fork::WaitResult, std::string> ThreadForker::wait(
    std::string_view caller, const fork::WaitOrder& order,
    const std::function<bool()>& cancelled) {
    std::unique_lock lock(mutex_);
    const auto parent = threads_.find(caller);
    if (!parent) return std::unexpected("Only a conversation open as a thread has forks.");

    std::vector<std::string> targets;
    std::string then;
    {
        auto metadata = parent->metadata();
        fork::ForkLedger ledger(metadata.forks);
        const auto deliveries = lookup();
        if (!order.group.empty()) {
            const auto* group = ledger.group(order.group);
            if (group == nullptr) {
                return std::unexpected(std::format("This conversation has no group '{}'.", order.group));
            }
            then = group->then;
            for (const auto& member : ledger.members(order.group, deliveries)) {
                targets.push_back(member.child.session_id);
            }
        } else if (!order.forks.empty()) {
            for (const auto& id : order.forks) {
                if (!std::ranges::contains(metadata.forks.children, id, &fork::Child::session_id)) {
                    return std::unexpected(std::format("'{}' is not a fork of this conversation.", id));
                }
                targets.push_back(id);
            }
        } else {
            for (const auto& member : ledger.members({}, deliveries)) {
                if (!member.delivery) targets.push_back(member.child.session_id);
            }
            if (targets.empty()) return std::unexpected("No fork of this conversation is working.");
        }
    }

    const std::string waiter(caller);
    waiting_.insert(waiter);
    struct Leave {
        std::unordered_set<std::string>& waiting;
        const std::string& id;
        ~Leave() { waiting.erase(id); }
    } leave{waiting_, waiter};

    const auto deadline = std::chrono::steady_clock::now() + order.timeout;
    std::optional<std::chrono::steady_clock::time_point> idle_since;
    while (true) {
        auto metadata = parent->metadata();
        auto members = fork::ForkLedger(metadata.forks).members({}, lookup());
        std::erase_if(members, [&](const fork::Member& member) {
            return !std::ranges::contains(targets, member.child.session_id);
        });
        const bool complete = std::ranges::all_of(
            members, [](const fork::Member& member) { return member.delivery.has_value(); });
        if (complete) {
            // A group waited for is reported as that group, one fork as a
            // fork on its own, any other set as "the forks you waited for".
            std::string group = order.group;
            if (group.empty() && members.size() == 1) group = members.front().child.session_id;
            const fork::Announcement heard{
                .kind = fork::Announcement::Kind::join,
                .group = std::move(group),
                .then = then,
                .members = members,
            };
            auto report = fork::report_text(
                heard, [this](std::string_view id) { return changed_files_of(id); });
            // The wait heard these deliveries, and every group it saw whole has
            // joined: none of it reaches the conversation a second time.
            settle_heard(parent, members, /*join_follow_ups=*/true);
            port_.save(parent);
            return fork::WaitResult{
                .complete = true,
                .forks = views(members),
                .report = std::move(report),
            };
        }
        if (closed_ || (cancelled && cancelled())) {
            return fork::WaitResult{.cancelled = true, .forks = views(members)};
        }
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) return fork::WaitResult{.forks = views(members)};
        // A fork whose turn ended without delivering does not deliver on its
        // own: its provider failed, its turn was interrupted, or it asked the
        // user something. Waiting out the timeout for it only stalls this
        // conversation too.
        const bool all_stopped = std::ranges::none_of(members, [&](const fork::Member& member) {
            if (member.delivery) return false;
            const auto runtime = threads_.find(member.child.session_id);
            return runtime && runtime->turn_active();
        });
        if (!all_stopped) {
            idle_since.reset();
        } else if (!idle_since) {
            idle_since = now;
        } else if (now - *idle_since >= kStoppedGrace) {
            return fork::WaitResult{.stopped = true, .forks = views(members)};
        }
        delivered_.wait_until(lock, std::min(deadline, now + kWaitPoll));
    }
}

std::expected<fork::Delivered, std::string> ThreadForker::deliver(
    std::string_view caller, const fork::DeliverOrder& order) {
    std::lock_guard lock(mutex_);
    if (closed_) return std::unexpected("Filo is closing; deliver again when it is open.");
    const auto runtime = threads_.find(caller);
    if (!runtime) return std::unexpected("Only a conversation open as a thread can deliver.");
    const auto origin = runtime->metadata().forks.origin;
    if (!origin) {
        return std::unexpected(
            "Only a fork delivers, and this conversation was not started by `fork`. Report "
            "to the user instead.");
    }
    runtime->mutate_metadata([&](ThreadRuntimeMetadata& live) {
        if (!live.forks.origin) return;
        const auto revision = live.forks.origin->delivery ? live.forks.origin->delivery->revision : 0;
        live.forks.origin->delivery = fork::Delivery{
            .outcome = order.outcome,
            .summary = order.summary,
            .artifacts = order.artifacts,
            .verification = order.verification,
            .delivered_at = port_.now(),
            .revision = revision + 1,
        };
    });
    port_.save(runtime);

    const auto parent = parent_of(runtime, *origin);
    port_.notify(runtime, transcript_line(std::format(
        "\xe2\x91\x82  Delivered to \"{}\" ({}).{}",
        parent ? label_of(parent) : origin->parent_id,
        fork::to_string(order.outcome),
        parent ? "" : " It reaches that thread when it is opened again.")));
    delivered_.notify_all();
    if (parent) reconcile_locked(parent);
    return fork::Delivered{
        .parent_id = parent ? parent->session_id() : origin->parent_id,
        .group = origin->group,
        .parent_present = parent != nullptr,
    };
}

std::expected<fork::LandReport, std::string> ThreadForker::land(std::string_view caller,
                                                               const fork::LandOrder& order) {
    std::lock_guard lock(mutex_);
    if (closed_) return std::unexpected("Filo is closing; land the forks when it is open.");
    const auto runtime = threads_.find(caller);
    if (!runtime) return std::unexpected("Only a conversation open as a thread has forks.");
    // A fork lands itself, when its user asks it to, through the thread that
    // started it: that thread's record is what landing updates.
    const auto origin = runtime->metadata().forks.origin;
    const bool lands_itself = origin.has_value();
    if (lands_itself && (!order.group.empty() || !order.forks.empty())) {
        return std::unexpected("A fork lands only its own work: leave out 'group' and 'forks'.");
    }
    const auto parent = lands_itself ? parent_of(runtime, *origin) : runtime;
    if (!parent) {
        return std::unexpected(
            "The thread that started this fork is not open, so its work cannot land now. "
            "Deliver, and land it from that thread once it is open.");
    }
    // The parent's own turn may be reading or writing that checkout.
    if (lands_itself && parent->turn_active()) {
        return std::unexpected(
            "The thread that started this fork is working in its checkout right now; land once "
            "its turn ends.");
    }
    auto metadata = parent->metadata();
    fork::ForkLedger ledger(metadata.forks);
    const auto deliveries = lookup();

    std::vector<fork::Member> targets;
    if (lands_itself) {
        const auto it =
            std::ranges::find(metadata.forks.children, runtime->session_id(), &fork::Child::session_id);
        if (it == metadata.forks.children.end()) {
            return std::unexpected("The thread that started this fork no longer lists it.");
        }
        targets.push_back(fork::Member{.child = *it, .delivery = deliveries(it->session_id)});
    } else if (!order.group.empty()) {
        if (ledger.group(order.group) == nullptr) {
            return std::unexpected(std::format("This conversation has no group '{}'.", order.group));
        }
        targets = ledger.members(order.group, deliveries);
        std::erase_if(targets, [](const fork::Member& member) { return member.child.landed; });
        if (targets.empty()) {
            return std::unexpected(std::format("Every fork of group '{}' has landed.", order.group));
        }
    } else if (!order.forks.empty()) {
        for (const auto& id : order.forks) {
            const auto it = std::ranges::find(metadata.forks.children, id, &fork::Child::session_id);
            if (it == metadata.forks.children.end()) {
                return std::unexpected(std::format("'{}' is not a fork of this conversation.", id));
            }
            if (std::ranges::any_of(targets, [&](const fork::Member& known) {
                    return known.child.session_id == id;
                })) {
                continue;
            }
            targets.push_back(fork::Member{.child = *it, .delivery = deliveries(id)});
        }
    } else {
        // Every delivered fork whose work still waits in a worktree.
        for (auto& member : ledger.members({}, deliveries)) {
            if (!member.child.branch.empty() && !member.child.landed && member.delivery) {
                targets.push_back(std::move(member));
            }
        }
        if (targets.empty()) {
            return std::unexpected(
                "No delivered fork of this conversation has work in a worktree to land.");
        }
    }
    // Everything is checked before anything lands, so a refusal here changes
    // nothing.
    for (const auto& member : targets) {
        const auto& child = member.child;
        if (child.landed) {
            return std::unexpected(std::format("\"{}\" ({}) has already landed.", child.title,
                                               child.session_id));
        }
        if (child.branch.empty()) {
            return std::unexpected(std::format(
                "\"{}\" ({}) works in this checkout, so its changes are already there.",
                child.title, child.session_id));
        }
        if (!lands_itself && !member.delivery) {
            return std::unexpected(std::format(
                "\"{}\" ({}) has not delivered, so its work may be unfinished. Land it once it "
                "delivers, or ask it to land its own work.",
                child.title, child.session_id));
        }
        // A fork landing itself runs this from its own turn.
        if (const auto working = threads_.find(child.session_id);
            working && working != runtime && working->turn_active()) {
            return std::unexpected(std::format(
                "\"{}\" ({}) is working right now; land it once it delivers.", child.title,
                child.session_id));
        }
    }

    fork::LandReport report{.how = order.how, .own_work = lands_itself};
    for (const auto& member : targets) {
        const auto& child = member.child;
        auto& entry = report.forks.emplace_back(fork::LandedFork{
            .fork_id = child.session_id,
            .title = child.title,
            .branch = child.branch,
        });
        const auto located = core::scm::locate_branch_worktree(
            child.working_dir, child.branch, child.checkout);
        if (!located) {
            entry.error = located.error();
            break;
        }
        const auto& root = located->root;
        const auto& repository = located->repository;
        entry.checkout = repository.string();
        auto landed = core::scm::land_branch_worktree(
            repository, root, child.branch, child.start_tree,
            order.how == fork::Landing::merge ? core::scm::LandAs::merge
                                              : core::scm::LandAs::changes);
        if (!landed) {
            entry.error = std::move(landed.error());
            break;
        }
        entry.landed = true;
        entry.files = std::move(landed->files);
        entry.merge_commit = std::move(landed->merge_commit);
        core::scm::remove_branch_worktree(repository, root, child.branch);
        std::error_code ec;
        if (std::filesystem::exists(root, ec)
            || core::scm::worktree::run(core::scm::worktree::git(
                   repository, "rev-parse --verify --quiet "
                       + core::scm::worktree::quote("refs/heads/" + child.branch)))
                       .exit_code == 0) {
            entry.leftover = std::format(
                "The work landed, but {} or branch {} could not be removed; remove them with "
                "`git worktree remove` and `git branch -D`.",
                root.string(), child.branch);
        }
        parent->mutate_metadata([&](ThreadRuntimeMetadata& live) {
            for (auto& known : live.forks.children) {
                if (known.session_id == child.session_id) known.landed = true;
            }
        });
        port_.save(parent);
        const std::string how = order.how == fork::Landing::merge ? "by a merge"
                                                                  : "as uncommitted changes";
        const std::string cleanup = entry.leftover.empty()
            ? std::string("Its worktree and branch were removed.")
            : entry.leftover;
        if (lands_itself) {
            static_cast<void>(port_.tell(parent, core::llm::Message{
                .role = "user",
                .content = std::format(
                    "[Fork report]\nFork \"{}\" ({}) landed its own work in {} {}, at its "
                    "user's request. {} This report comes from the fork, not from the user.\n"
                    "Files a fork changed may differ from what you read earlier in this "
                    "conversation; read them again before relying on them.\n",
                    child.title, child.session_id, repository.string(), how, cleanup),
                .synthetic = true,
            }));
        }
        if (const auto landed_fork = threads_.find(child.session_id)) {
            port_.notify(landed_fork, transcript_line(std::format(
                "\xe2\x91\x82  Landed in {} {}. {}", repository.string(), how, cleanup)));
        }
    }

    return report;
}

void ThreadForker::reconcile(const ThreadRuntime::Ptr& parent) {
    std::lock_guard lock(mutex_);
    reconcile_locked(parent);
}

void ThreadForker::close() {
    std::lock_guard lock(mutex_);
    closed_ = true;
    delivered_.notify_all();
}

void ThreadForker::rekeyed(std::string_view old_id, std::string_view new_id) {
    std::lock_guard lock(mutex_);
    saved_.erase(std::string(old_id));
    for (const auto& runtime : threads_.snapshot()) {
        if (!lists_child(runtime, old_id)) continue;
        runtime->mutate_metadata([&](ThreadRuntimeMetadata& live) {
            for (auto& child : live.forks.children) {
                if (child.session_id == old_id) child.session_id = std::string(new_id);
            }
        });
        port_.save(runtime);
    }
}

void ThreadForker::reconcile_locked(const ThreadRuntime::Ptr& parent) {
    if (closed_ || !parent || waiting_.contains(parent->session_id())) return;
    const auto metadata = parent->metadata();
    if (metadata.forks.children.empty()) return;
    auto lineage = metadata.forks;
    const auto news = fork::ForkLedger(lineage).due(lookup());
    bool settled = false;
    for (const auto& announcement : news) {
        auto text = fork::report_text(
            announcement, [this](std::string_view id) { return changed_files_of(id); });
        if (fork::starts_follow_up(announcement)) {
            // A follow-up starts only on an idle parent: one still in its
            // turn may yet hear this join through `wait` and act on it there.
            if (parent->turn_active()) break;
            // The notice comes first, so the transcript reads in order.
            port_.notify(parent, transcript_line(fork::report_notice(announcement)));
            port_.submit(parent, std::move(text));
        } else if (port_.tell(parent, core::llm::Message{
                       .role = "user",
                       .content = std::move(text),
                       .synthetic = true,
                   })) {
            port_.notify(parent, transcript_line(fork::report_notice(announcement)));
        } else {
            break;  // The turn is ending; its end brings this back.
        }
        settle(parent, announcement);
        settled = true;
    }
    if (settled) port_.save(parent);
}

void ThreadForker::settle(const ThreadRuntime::Ptr& parent,
                          const fork::Announcement& announcement) {
    parent->mutate_metadata([&](ThreadRuntimeMetadata& live) {
        fork::ForkLedger(live.forks).settle(announcement);
    });
}

void ThreadForker::settle_heard(const ThreadRuntime::Ptr& parent,
                                const std::vector<fork::Member>& heard,
                                bool join_follow_ups) {
    for (const auto& member : heard) {
        settle(parent, fork::Announcement{
            .kind = fork::Announcement::Kind::update,
            .group = member.child.group,
            .members = {member},
        });
    }
    auto latest = parent->metadata();
    const auto deliveries = lookup();
    for (const auto& known : latest.forks.groups) {
        if (known.joined || (!join_follow_ups && !known.then.empty())) continue;
        const auto members = fork::ForkLedger(latest.forks).members(known.name, deliveries);
        const bool covered = std::ranges::all_of(members, [&](const fork::Member& member) {
            return member.delivery
                && std::ranges::any_of(heard, [&](const fork::Member& read) {
                       return read.child.session_id == member.child.session_id
                           && read.delivery
                           && read.delivery->revision == member.delivery->revision;
                   });
        });
        if (covered && !members.empty()) {
            settle(parent, fork::Announcement{
                .kind = fork::Announcement::Kind::join,
                .group = known.name,
                .members = members,
            });
        }
    }
}

std::optional<fork::Delivery> ThreadForker::delivery_of(std::string_view session_id) {
    if (const auto runtime = threads_.find(session_id)) {
        saved_.erase(std::string(session_id));
        const auto metadata = runtime->metadata();
        return metadata.forks.origin ? metadata.forks.origin->delivery : std::nullopt;
    }
    return saved_facts(session_id).delivery;
}

std::vector<std::string> ThreadForker::changed_files_of(std::string_view session_id) {
    if (const auto runtime = threads_.find(session_id)) {
        const auto data = port_.snapshot(runtime);
        return data ? fork::changed_files(data->messages) : std::vector<std::string>{};
    }
    return saved_facts(session_id).changed_files;
}

const ThreadForker::Facts& ThreadForker::saved_facts(std::string_view session_id) {
    const std::string id(session_id);
    if (const auto it = saved_.find(id); it != saved_.end()) return it->second;
    Facts facts;
    if (const auto data = port_.load(id)) {
        if (data->forks.origin) facts.delivery = data->forks.origin->delivery;
        facts.changed_files = fork::changed_files(data->messages);
    } else {
        facts.delivery = fork::Delivery{.outcome = fork::Outcome::abandoned};
    }
    return saved_.insert_or_assign(id, std::move(facts)).first->second;
}

fork::DeliveryLookup ThreadForker::lookup() {
    return [this](std::string_view session_id) { return delivery_of(session_id); };
}

std::vector<fork::ForkView> ThreadForker::views(const std::vector<fork::Member>& members) const {
    std::vector<fork::ForkView> found;
    found.reserve(members.size());
    for (const auto& member : members) {
        const auto runtime = threads_.find(member.child.session_id);
        found.push_back(fork::ForkView{
            .member = member,
            .thread = runtime ? label_of(runtime) : std::string{},
            .running = runtime && runtime->turn_active(),
        });
    }
    return found;
}

ThreadRuntime::Ptr ThreadForker::parent_of(const ThreadRuntime::Ptr& fork_runtime,
                                           const fork::Origin& origin) const {
    const auto fork_id = fork_runtime->session_id();
    if (const auto named = threads_.find(origin.parent_id); named && lists_child(named, fork_id)) {
        return named;
    }
    // A parent that rotated or was rewound lives on under a new id, with the
    // same forks.
    for (const auto& runtime : threads_.snapshot()) {
        if (lists_child(runtime, fork_id)) return runtime;
    }
    return nullptr;
}

} // namespace tui
