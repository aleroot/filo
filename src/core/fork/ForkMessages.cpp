#include "ForkMessages.hpp"

#include <algorithm>
#include <cstddef>
#include <format>
#include <iterator>

namespace core::fork {

namespace {

/// Files named in a report before the rest are counted.
constexpr std::size_t kListedFiles = 12;

/// Closes every report of work that reached the parent's files.
constexpr std::string_view kReadAgain =
    "Files a fork changed may differ from what you read earlier in this conversation; read "
    "them again before relying on them.\n";

[[nodiscard]] std::string_view inheritance_line(Inheritance inheritance) noexcept {
    switch (inheritance) {
        case Inheritance::full:
            return "The conversation above is the parent's, up to the moment it forked you: "
                   "background you share with it.";
        case Inheritance::answers:
            return "The conversation above holds the parent's requests and answers, without "
                   "its tool calls: background you share with it.";
        case Inheritance::none:
            return "You start without the parent's conversation.";
    }
    return {};
}

[[nodiscard]] bool reports_alone(const Announcement& announcement) noexcept {
    return announcement.members.size() == 1
        && announcement.group == announcement.members.front().child.session_id;
}

[[nodiscard]] std::string outcome_word(const Member& member) {
    return member.delivery ? std::string(to_string(member.delivery->outcome))
                           : std::string("working");
}

void append_files(std::string& out, const std::vector<std::string>& files) {
    if (files.empty()) {
        out += "   Files changed: none recorded by its turns.\n";
        return;
    }
    out += "   Files changed: ";
    const auto listed = std::min(files.size(), kListedFiles);
    for (std::size_t i = 0; i < listed; ++i) {
        if (i > 0) out += ", ";
        out += files[i];
    }
    if (files.size() > listed) out += std::format(" and {} more", files.size() - listed);
    out += '\n';
}

void append_member(std::string& out, std::size_t index, const Member& member,
                   const ChangedFiles& changed_files) {
    const auto& child = member.child;
    std::format_to(std::back_inserter(out), "{}. \"{}\": {} (thread {}", index, child.title,
                   outcome_word(member), child.session_id);
    if (!child.branch.empty()) std::format_to(std::back_inserter(out), ", branch {}", child.branch);
    if (!child.working_dir.empty()) {
        std::format_to(std::back_inserter(out), ", in {}", child.working_dir);
    }
    out += ")\n";
    if (!member.delivery) return;
    const auto& delivery = *member.delivery;
    if (delivery.outcome == Outcome::abandoned) {
        out += "   Its conversation no longer exists, so it will not deliver.\n";
        return;
    }
    if (child.announced && child.announced_revision == delivery.revision) {
        out += "   You already read this delivery, unchanged since.\n";
        return;
    }
    if (!delivery.summary.empty()) std::format_to(std::back_inserter(out), "   {}\n", delivery.summary);
    if (!delivery.artifacts.empty()) {
        std::format_to(std::back_inserter(out), "   Artifacts: {}\n", delivery.artifacts);
    }
    if (!delivery.verification.empty()) {
        std::format_to(std::back_inserter(out), "   Verification: {}\n", delivery.verification);
    }
    append_files(out, changed_files ? changed_files(child.session_id) : std::vector<std::string>{});
}

} // namespace

std::string assignment_text(const Assignment& a) {
    std::string out = "[Fork assignment]\n";
    std::format_to(std::back_inserter(out), "You are a fork of the thread \"{}\" ({}). {}\n",
                   a.parent_label, a.parent_id, inheritance_line(a.inheritance));
    if (a.inheritance != Inheritance::none && a.kept_prompts > 0 && a.kept_prompts < a.prompts) {
        std::format_to(std::back_inserter(out),
            "Only the parent's turns up to its prompt {} of {} are there: it left the later "
            "ones out on purpose, so do not take them up.\n",
            a.kept_prompts, a.prompts);
    }
    if (a.inheritance != Inheritance::full) {
        std::format_to(std::back_inserter(out),
            "The parent's whole conversation stays readable when you need something from it: "
            "`conversation` action read, session_id {}, include_tool_output true for its tool "
            "results.\n",
            a.parent_id);
    }
    out += "This message is your assignment.\n\n";
    std::format_to(std::back_inserter(out), "## {}\n{}\n\n", a.title, a.task);
    std::format_to(std::back_inserter(out), "Working directory: {}\n", a.working_dir);
    if (!a.branch.empty()) {
        const auto start = a.base.empty()
            ? std::format("{} with that checkout's uncommitted tracked changes applied and left "
                          "uncommitted", a.replaced_checkout)
            : std::format("`{}` alone: neither the uncommitted changes of {} nor its commits "
                          "that `{}` lacks are in it, so code the conversation above changed "
                          "there may be missing. The branch has no upstream yet",
                          a.base, a.replaced_checkout, a.base);
        std::format_to(std::back_inserter(out),
            "You work in your own git worktree, {}, on branch `{}`. It started from {}. Paths "
            "under {} in the conversation above now live under {}: the parent's checkout is "
            "not yours to change.\n",
            a.worktree_root, a.branch, start, a.replaced_checkout, a.worktree_root);
        out += "The thread that forked you brings your work into its checkout once you "
               "deliver (`fork land`), as uncommitted changes or by merging your branch, and "
               "removes this worktree then. Do not merge, copy or remove it yourself: when "
               "your user wants your work in their checkout, call `fork` with action "
               "\"land\".\n";
    } else {
        out += "You share this checkout with the thread that forked you; change only what "
               "your assignment needs.\n";
    }
    out += "\nWhen the assignment is done, or you cannot finish it, call `fork` with action "
           "\"deliver\": outcome \"done\" or \"blocked\", a summary of what you did and found, "
           "the artifacts the parent needs (branch, commits, pull request), and how you "
           "verified the work.";
    if (!a.group.empty()) {
        std::format_to(std::back_inserter(out),
            " The parent hears from the forks of group \"{}\" together, once all of them "
            "delivered.",
            a.group);
    }
    out += " The user can also talk to you in this thread; deliver again when the work "
           "changes after that.\n";
    return out;
}

std::string report_text(const Announcement& announcement, const ChangedFiles& changed_files) {
    std::string out = "[Fork report]\n";
    if (announcement.kind == Announcement::Kind::update) {
        std::format_to(std::back_inserter(out),
            "A fork delivered again after you heard from it{}.\n",
            reports_alone(announcement)
                ? std::string{}
                : std::format(" with group \"{}\"", announcement.group));
    } else if (reports_alone(announcement)) {
        out += "A fork you started has delivered.\n";
    } else if (announcement.group.empty()) {
        out += "Every fork you waited for has delivered.\n";
    } else {
        std::format_to(std::back_inserter(out),
            "Every fork of group \"{}\" has delivered.\n", announcement.group);
    }
    out += "This report comes from the forks, not from the user.\n\n";
    for (std::size_t i = 0; i < announcement.members.size(); ++i) {
        append_member(out, i + 1, announcement.members[i], changed_files);
    }
    out += '\n';
    out += kReadAgain;

    if (announcement.then.empty()) return out;
    if (announcement.all_done()) {
        std::format_to(std::back_inserter(out),
            "\nThe follow-up you set for this join:\n{}\n", announcement.then);
        return out;
    }
    std::string unfinished;
    for (const auto& member : announcement.members) {
        if (member.delivery && member.delivery->outcome == Outcome::done) continue;
        if (!unfinished.empty()) unfinished += ", ";
        std::format_to(std::back_inserter(unfinished), "\"{}\" ({})", member.child.title,
                       outcome_word(member));
    }
    std::format_to(std::back_inserter(out),
        "\nThe follow-up you set for this join did not start, because {} did not finish. "
        "Tell the user and decide together how to continue.\n",
        unfinished);
    return out;
}

std::string report_notice(const Announcement& announcement) {
    std::string out = "\xe2\x91\x82  ";  // ⑂
    if (announcement.kind == Announcement::Kind::update) {
        out += "Fork delivered again: ";
    } else if (reports_alone(announcement)) {
        out += "Fork delivered: ";
    } else {
        std::format_to(std::back_inserter(out), "Forks of \"{}\" joined: ", announcement.group);
    }
    for (std::size_t i = 0; i < announcement.members.size(); ++i) {
        if (i > 0) out += ", ";
        const auto& member = announcement.members[i];
        std::format_to(std::back_inserter(out), "{} ({})", member.child.title, outcome_word(member));
    }
    if (starts_follow_up(announcement)) out += ". Starting the follow-up.";
    return out;
}

std::string_view landing_phrase(Landing how) noexcept {
    return how == Landing::merge ? "by a merge" : "as uncommitted changes";
}

std::string cleanup_text(bool removed, std::string_view root, std::string_view branch) {
    if (removed) return "Its worktree and branch were removed.";
    return std::format("The work landed, but {} or branch {} could not be removed; remove them "
                       "with `git worktree remove` and `git branch -D`.",
                       root, branch);
}

std::string self_landing_report(const Child& child, std::string_view checkout, Landing how,
                                std::string_view cleanup) {
    return std::format(
        "[Fork report]\nFork \"{}\" ({}) landed its own work in {} {}, at its user's request. "
        "{} This report comes from the fork, not from the user.\n{}",
        child.title, child.session_id, checkout, landing_phrase(how), cleanup, kReadAgain);
}

std::string landing_notice(std::string_view checkout, Landing how, std::string_view cleanup) {
    return std::format("\xe2\x91\x82  Landed in {} {}. {}", checkout, landing_phrase(how),
                       cleanup);
}

bool starts_follow_up(const Announcement& announcement) noexcept {
    return announcement.kind == Announcement::Kind::join && !announcement.then.empty()
        && announcement.all_done();
}

std::string landing_summary(const LandReport& report) {
    std::size_t landed = 0;
    std::size_t files = 0;
    std::string refused;
    for (const auto& fork : report.forks) {
        if (!fork.landed) {
            refused = std::format("“{}” did not land: {}", fork.title, fork.error);
            break;  // landing stops at the first refusal
        }
        ++landed;
        files += fork.files.size();
    }
    std::string line;
    if (landed > 0) {
        const auto& first = report.forks.front();
        line = std::format("Landed {} ({} file{}) in {}.", landed == 1 ? std::format("“{}”", first.title)
                                                                         : std::format("{} forks", landed),
                           files, files == 1 ? "" : "s", first.checkout);
    }
    if (!refused.empty()) line += (line.empty() ? "" : " ") + refused;
    return line;
}

} // namespace core::fork
