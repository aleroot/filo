#include "ThreadForker.hpp"

#include "core/fork/ConversationFork.hpp"
#include "core/fork/ForkMessages.hpp"
#include "core/fork/ForkWorkspace.hpp"
#include "core/scm/BranchWorktree.hpp"
#include "core/scm/MainCheckout.hpp"
#include "core/scm/WorktreeSupport.hpp"
#include "core/utils/TimeUtils.hpp"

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
    if (auto admitted = fork::ForkLedger(metadata.forks).admit(group, order.then, deliveries, order.key);
        !admitted) {
        return std::unexpected(admitted.error());
    }
    const auto parent_data = port_.snapshot(parent);
    if (!parent_data) return std::unexpected("This conversation could not be read to fork it.");
    std::optional<fork::TurnCut> cut;
    if (order.at) {
        auto found = fork::cut_after_prompt(parent_data->messages, *order.at,
                                            !parent_data->context_summary.empty());
        if (!found) return std::unexpected(found.error());
        cut = std::move(*found);
    }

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

    const auto context = fork::choose_context(fork::ContextFacts{
        .requested = order.inheritance,
        .same_directory = fork_dir == workspace.primary(),
        .drops_state_updates = cut && cut->drops_state_updates,
    });
    const auto inheritance = context.inheritance;
    const bool cache_shared = context.cache_shared;
    auto child = fork::fork_session(*parent_data, fork::ForkPlan{
        .session_id = fork_id,
        .created_at = port_.now(),
        .title = order.title,
        .group = group,
        .inheritance = inheritance,
        .working_dir = fork_dir.string(),
        .keep_messages = cut ? std::optional(cut->messages) : std::nullopt,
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
    // The fork's prompt is built from the parent's, so its first request can
    // re-read the parent's prompt cache.
    if (cache_shared && port_.share_prompt) port_.share_prompt(parent, runtime);
    saved_.erase(fork_id);

    std::vector<fork::Child> siblings;
    for (const auto& member : fork::ForkLedger(metadata.forks).members({}, deliveries)) {
        if (!member.delivery) siblings.push_back(member.child);
    }
    const fork::Child record{
        .session_id = fork_id,
        .title = order.title,
        .group = group,
        .working_dir = fork_dir.string(),
        .branch = branch,
        .created_at = child.created_at,
        .start_tree = start_tree,
        .checkout = replaced.string(),
        .key = order.key,
        .task = fork::task_opening(order.task),
    };
    parent->mutate_metadata([&](ThreadRuntimeMetadata& live) {
        fork::ForkLedger(live.forks).record(record, order.then);
    });
    port_.save(parent);

    port_.submit(runtime, fork::assignment_text(fork::Assignment{
        .parent_id = parent_data->session_id,
        .parent_label = label_of(parent),
        .title = order.title,
        .task = order.task,
        .inheritance = inheritance,
        .kept_prompts = cut ? cut->kept_prompts : 0,
        .prompts = cut ? cut->prompts : 0,
        .working_dir = fork_dir.string(),
        .group = group == fork_id ? std::string{} : group,
        .branch = branch,
        .replaced_checkout = replaced.string(),
        .worktree_root = worktree_root.string(),
        .base = order.base,
        .siblings = siblings,
    }));
    introduce(record, siblings);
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
        .inheritance = inheritance,
        .inheritance_chosen = context.chosen,
        .kept_prompts = cut ? std::optional(cut->kept_prompts) : std::nullopt,
        .prompts = cut ? cut->prompts : 0,
        .last_kept_prompt = cut ? cut->last_kept : std::string{},
        .first_dropped_prompt = cut ? cut->first_dropped : std::string{},
        .cache_shared = cache_shared,
        .cache_note = context.cache_note,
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
        // own: its provider failed, its turn was interrupted, or it asks the
        // user something (its turn holds on, but nothing moves until someone
        // answers). Waiting out the timeout for it only stalls this
        // conversation too.
        const bool all_stopped = std::ranges::none_of(members, [&](const fork::Member& member) {
            return !member.delivery && view_of(member).running;
        });
        if (!all_stopped) {
            idle_since.reset();
        } else if (!idle_since) {
            idle_since = now;
        } else if (now - *idle_since >= port_.stopped_grace) {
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
    halt_notified_.erase(std::string(caller));  // a delivery supersedes any halt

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

std::expected<fork::Resumed, std::string> ThreadForker::resume(std::string_view caller,
                                                               const fork::ResumeOrder& order) {
    std::lock_guard lock(mutex_);
    if (closed_) return std::unexpected("Filo is closing; resume the forks when it is open.");
    const auto parent = threads_.find(caller);
    if (!parent) return std::unexpected("Only a conversation open as a thread has forks.");
    auto metadata = parent->metadata();
    fork::ForkLedger ledger(metadata.forks);
    const auto deliveries = lookup();

    std::vector<fork::Member> targets;
    if (!order.group.empty()) {
        if (ledger.group(order.group) == nullptr) {
            return std::unexpected(std::format("This conversation has no group '{}'.", order.group));
        }
        targets = ledger.members(order.group, deliveries);
    } else if (!order.forks.empty()) {
        for (const auto& id : order.forks) {
            if (!std::ranges::contains(metadata.forks.children, id, &fork::Child::session_id)) {
                return std::unexpected(std::format("'{}' is not a fork of this conversation.", id));
            }
        }
        for (const auto& member : ledger.members({}, deliveries)) {
            if (std::ranges::contains(order.forks, member.child.session_id)) {
                targets.push_back(member);
            }
        }
    } else {
        // Every fork that halted without delivering; a running one is left.
        for (const auto& member : ledger.members({}, deliveries)) {
            if (!member.delivery) targets.push_back(member);
        }
    }

    fork::Resumed report;
    for (const auto& member : targets) {
        const auto& child = member.child;
        fork::ResumedFork entry{.fork_id = child.session_id, .title = child.title};
        const auto view = view_of(member);
        if (member.delivery) {
            entry.delivered = true;
        } else if (view.halt == fork::Halt::asking) {
            entry.asking = true;
        } else if (view.running) {
            entry.running = true;
        } else {
            auto runtime = threads_.find(child.session_id);
            // A closed fork is reopened from its saved session so it can go on.
            if (!runtime && port_.reopen) {
                if (auto reopened = port_.reopen(child.session_id, parent); reopened) {
                    runtime = *reopened;
                } else {
                    entry.error = std::format("its thread could not open: {}", reopened.error());
                }
            }
            if (!runtime) {
                if (entry.error.empty()) entry.error = "its thread is not open";
            } else {
                // Continue on this conversation's current provider: the one
                // known to work after a switch, not the one that failed.
                if (port_.adopt_model) port_.adopt_model(parent, runtime);
                halt_notified_.erase(child.session_id);
                port_.submit(runtime, fork::resume_prompt());
                entry.resumed = true;
            }
        }
        report.forks.push_back(std::move(entry));
    }
    if (report.forks.empty()) {
        return std::unexpected("No fork of this conversation is halted; nothing to resume.");
    }
    return report;
}

std::expected<fork::Told, std::string> ThreadForker::tell(std::string_view caller,
                                                         const fork::TellOrder& order) {
    std::lock_guard lock(mutex_);
    if (closed_) return std::unexpected("Filo is closing; tell the forks when it is open.");
    const auto parent = threads_.find(caller);
    if (!parent) return std::unexpected("Only a conversation open as a thread has forks.");
    auto metadata = parent->metadata();
    fork::ForkLedger ledger(metadata.forks);
    if (!order.group.empty() && ledger.group(order.group) == nullptr) {
        return std::unexpected(std::format("This conversation has no group '{}'.", order.group));
    }
    for (const auto& id : order.forks) {
        if (!std::ranges::contains(metadata.forks.children, id, &fork::Child::session_id)) {
            return std::unexpected(std::format("'{}' is not a fork of this conversation.", id));
        }
    }

    const auto text = fork::tell_text(label_of(parent), order.message);
    fork::Told report;
    for (const auto& member : ledger.members(order.group, lookup())) {
        const auto& child = member.child;
        const bool named = std::ranges::contains(order.forks, child.session_id);
        if (!order.forks.empty() && !named) continue;
        // Without a selection the message is for the forks still working.
        if (member.delivery && order.group.empty() && !named) continue;
        fork::ToldFork entry{.fork_id = child.session_id, .title = child.title};
        const auto runtime = threads_.find(child.session_id);
        if (member.delivery) {
            entry.error = "it already delivered";
        } else if (!runtime) {
            entry.error = "its thread is not open; resume it first";
        } else {
            if (port_.tell(runtime, core::llm::Message{
                    .role = "user",
                    .content = text,
                    .synthetic = true,
                })) {
                entry.running = view_of(member).running;
                port_.notify(runtime, transcript_line(
                    "\xe2\x91\x82  From \"" + label_of(parent) + "\": " + order.message));
            } else {
                // Its turn is starting or ending: the message runs after it.
                port_.submit(runtime, text);
                entry.running = true;
            }
            entry.told = true;
        }
        report.forks.push_back(std::move(entry));
    }
    if (report.forks.empty()) return std::unexpected("No fork of this conversation is working.");
    return report;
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
    auto targets = fork::ForkLedger(metadata.forks).to_land(
        lands_itself ? runtime->session_id() : std::string{}, order.group, order.forks, lookup());
    if (!targets) return std::unexpected(targets.error());
    for (const auto& member : *targets) {
        // A fork landing itself runs this from its own turn.
        if (const auto working = threads_.find(member.child.session_id);
            working && working != runtime && working->turn_active()) {
            return std::unexpected(std::format(
                "\"{}\" ({}) is working right now; land it once it delivers.",
                member.child.title, member.child.session_id));
        }
    }

    fork::LandReport report{.how = order.how, .own_work = lands_itself};
    for (const auto& member : *targets) {
        auto entry = land_one(parent, member.child, order.how, lands_itself);
        saved_records_.erase(member.child.session_id);  // its record changed
        const bool landed = entry.landed;
        report.forks.push_back(std::move(entry));
        if (!landed) break;  // nothing after a refusal is tried
    }
    return report;
}

fork::LandedFork ThreadForker::land_one(const ThreadRuntime::Ptr& parent, const fork::Child& child,
                                        fork::Landing how, bool lands_itself) {
    fork::LandedFork entry{
        .fork_id = child.session_id,
        .title = child.title,
        .branch = child.branch,
    };
    const auto located =
        core::scm::locate_branch_worktree(child.working_dir, child.branch, child.checkout);
    if (!located) {
        entry.error = located.error();
        return entry;
    }
    const auto& [root, repository] = *located;
    entry.checkout = repository.string();
    auto landed = core::scm::land_branch_worktree(
        repository, root, child.branch, child.start_tree,
        how == fork::Landing::merge ? core::scm::LandAs::merge : core::scm::LandAs::changes);
    if (!landed) {
        entry.error = std::move(landed.error());
        return entry;
    }
    entry.landed = true;
    entry.files = std::move(landed->files);
    entry.merge_commit = std::move(landed->merge_commit);
    const bool removed = core::scm::remove_branch_worktree(repository, root, child.branch);
    if (!removed) entry.leftover = fork::cleanup_text(false, root.string(), child.branch);

    parent->mutate_metadata([&](ThreadRuntimeMetadata& live) {
        fork::ForkLedger(live.forks).mark_landed(child.session_id);
    });
    port_.save(parent);
    const auto cleanup = fork::cleanup_text(removed, root.string(), child.branch);
    if (lands_itself) {
        static_cast<void>(port_.tell(parent, core::llm::Message{
            .role = "user",
            .content = fork::self_landing_report(child, entry.checkout, how, cleanup),
            .synthetic = true,
        }));
    }
    if (const auto landed_fork = threads_.find(child.session_id)) {
        port_.notify(landed_fork,
                     transcript_line(fork::landing_notice(entry.checkout, how, cleanup)));
    }
    return entry;
}

void ThreadForker::reconcile(const ThreadRuntime::Ptr& parent) {
    std::lock_guard lock(mutex_);
    reconcile_locked(parent);
}

void ThreadForker::turn_ended(const ThreadRuntime::Ptr& thread) {
    std::lock_guard lock(mutex_);
    if (closed_ || !thread) return;
    const auto origin = thread->metadata().forks.origin;
    if (!origin) return;  // not a fork
    if (delivery_of(thread->session_id())) return;  // it delivered; reconcile reports that
    const auto parent = parent_of(thread, *origin);
    if (!parent) return;
    // The turn genuinely ended without a delivery, so even an idle halt is
    // real here: the parent hears why this fork stopped.
    reconcile_locked(parent);
    announce_halts_locked(parent, /*include_idle=*/true);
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

void ThreadForker::introduce(const fork::Child& newcomer,
                             const std::vector<fork::Child>& siblings) {
    for (const auto& sibling : siblings) {
        const auto runtime = threads_.find(sibling.session_id);
        if (!runtime) continue;
        // A turn that is starting or ending takes no message. The notice is
        // not worth a turn of its own: the newcomer knows about this fork.
        if (port_.tell(runtime, core::llm::Message{
                .role = "user",
                .content = fork::sibling_text(newcomer),
                .synthetic = true,
            })) {
            port_.notify(runtime, transcript_line(
                std::format("\xe2\x91\x82  Another fork started: {}", newcomer.title)));
        }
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
    announce_halts_locked(parent);
}

void ThreadForker::announce_halts_locked(const ThreadRuntime::Ptr& parent, bool include_idle) {
    if (closed_ || !parent || waiting_.contains(parent->session_id())) return;
    const auto metadata = parent->metadata();
    std::vector<fork::ForkView> halted;
    for (const auto& child : metadata.forks.children) {
        if (halt_heard(child.session_id)) continue;
        const auto view = view_of(fork::Member{.child = child, .delivery = delivery_of(child.session_id)});
        if (view.running || view.member.delivery || !view.halt) continue;
        if (*view.halt == fork::Halt::idle && !include_idle) continue;
        halted.push_back(view);
    }
    if (halted.empty()) return;
    if (!port_.tell(parent, core::llm::Message{
            .role = "user",
            .content = fork::halt_report_text(halted),
            .synthetic = true,
        })) {
        return;  // The turn is ending; its end brings this back.
    }
    port_.notify(parent, transcript_line(fork::halt_notice(halted)));
    for (const auto& view : halted) {
        const auto& id = view.member.child.session_id;
        halt_notified_[id] = halt_mark(id);
    }
}

ThreadForker::HaltMark ThreadForker::halt_mark(const std::string& fork_id) const {
    const auto runtime = threads_.find(fork_id);
    if (!runtime) return {};
    return HaltMark{
        .last_activity = runtime->last_activity(),
        .asked = port_.signals ? port_.signals(fork_id).asked : 0,
    };
}

bool ThreadForker::halt_heard(const std::string& fork_id) const {
    const auto heard = halt_notified_.find(fork_id);
    if (heard == halt_notified_.end()) return false;
    return !threads_.find(fork_id) || halt_mark(fork_id) == heard->second;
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

fork::RecordedChanges ThreadForker::changed_files_of(std::string_view session_id) {
    if (const auto runtime = threads_.find(session_id)) {
        // Read before the snapshot: a turn that ends in between then still
        // counts as running, rather than its unrecorded changes as none.
        const bool running = runtime->turn_active();
        const auto data = port_.snapshot(runtime);
        auto changes = data ? fork::changed_files(data->messages) : fork::RecordedChanges{};
        changes.turn_running = running;
        return changes;
    }
    return saved_facts(session_id).changed_files;
}

const ThreadForker::Facts& ThreadForker::saved_facts(std::string_view session_id) {
    const std::string id(session_id);
    if (const auto it = saved_.find(id); it != saved_.end()) return it->second;
    Facts facts;
    if (const auto data = port_.load(id)) {
        if (data->forks.origin) {
            facts.delivery = data->forks.origin->delivery;
            facts.parent_id = data->forks.origin->parent_id;
        }
        facts.changed_files = fork::changed_files(data->messages);
    } else {
        facts.delivery = fork::Delivery{.outcome = fork::Outcome::abandoned};
    }
    return saved_.insert_or_assign(id, std::move(facts)).first->second;
}

std::vector<ThreadForker::FoundFork> ThreadForker::find_forks(const std::vector<std::string>& ids) {
    std::lock_guard lock(mutex_);
    std::vector<FoundFork> found;
    for (const auto& id : ids) {
        const auto runtime = threads_.find(id);
        std::string parent_id;
        if (runtime) {
            const auto origin = runtime->metadata().forks.origin;
            if (!origin) continue;
            parent_id = origin->parent_id;
        } else {
            parent_id = saved_facts(id).parent_id;
            if (parent_id.empty()) continue;  // not a fork, or gone
        }
        // Its record in the parent: live when the parent is open.
        std::optional<fork::Child> child;
        const auto record_in = [&](const std::vector<fork::Child>& children) -> std::optional<fork::Child> {
            const auto it = std::ranges::find(children, id, &fork::Child::session_id);
            return it == children.end() ? std::nullopt : std::optional(*it);
        };
        if (const auto parent = threads_.find(parent_id)) {
            saved_records_.erase(id);  // it may change while the parent is open
            child = record_in(parent->metadata().forks.children);
        } else {
            auto cached = saved_records_.find(id);
            if (cached == saved_records_.end()) {
                const auto parent_data = port_.load(parent_id);
                cached = saved_records_.emplace(id, parent_data ? record_in(parent_data->forks.children)
                                                                : std::nullopt).first;
            }
            child = cached->second;
        }
        if (!child) child = fork::Child{.session_id = id};
        found.push_back(FoundFork{
            .parent_id = parent_id,
            .view = view_of(fork::Member{.child = std::move(*child), .delivery = delivery_of(id)}),
        });
    }
    return found;
}

fork::DeliveryLookup ThreadForker::lookup() {
    return [this](std::string_view session_id) { return delivery_of(session_id); };
}

fork::ForkView ThreadForker::view_of(const fork::Member& member) const {
    const auto runtime = threads_.find(member.child.session_id);
    // A fork blocked on a question or an approval still holds its turn, but
    // it does not work again until someone answers: it has halted, asking.
    const auto signals = runtime && !member.delivery && port_.signals
        ? port_.signals(member.child.session_id)
        : fork::TurnSignals{};
    fork::ForkView view{
        .member = member,
        .thread = runtime ? label_of(runtime) : std::string{},
        .running = runtime && runtime->turn_active() && !signals.waiting_for_user,
    };
    // A fork that neither runs nor delivered has halted: name why, so the
    // parent can tell a failed fork from one waiting on a prompt.
    if (!view.running && !member.delivery) {
        if (!runtime) {
            view.halt = fork::Halt::closed;
        } else if (signals.waiting_for_user) {
            view.halt = fork::Halt::asking;
        } else if (signals.quota_back) {
            view.halt = fork::Halt::quota;
            view.halt_detail =
                "back " + core::utils::time::local_text(*signals.quota_back, "%H:%M");
        } else if (signals.failed) {
            view.halt = fork::Halt::failed;
        } else {
            view.halt = fork::Halt::idle;
        }
    }
    return view;
}

std::vector<fork::ForkView> ThreadForker::views(const std::vector<fork::Member>& members) const {
    std::vector<fork::ForkView> found;
    found.reserve(members.size());
    for (const auto& member : members) found.push_back(view_of(member));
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
