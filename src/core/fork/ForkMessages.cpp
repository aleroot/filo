#include "ForkMessages.hpp"

#include "../utils/StringUtils.hpp"

#include <algorithm>
#include <cstddef>
#include <format>

namespace core::fork {

namespace {

/// Files named in a report before the rest are counted.
constexpr std::size_t kListedFiles = 12;

/// How much of a fork's task the forks beside it read.
constexpr std::size_t kTaskOpening = 300;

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

void append_files(std::string& out, const RecordedChanges& changes) {
    const auto& files = changes.paths;
    if (files.empty()) {
        out += changes.turn_running
            ? "   Files changed: its turn is still finishing, so none is recorded yet.\n"
            : "   Files changed: none recorded by its turns.\n";
        return;
    }
    out += changes.may_include_others
        ? "   Files changed in the checkout during its turns (shared with other threads, so "
          "some may be their work): "
        : "   Files changed: ";
    const auto listed = std::min(files.size(), kListedFiles);
    for (std::size_t i = 0; i < listed; ++i) {
        if (i > 0) out += ", ";
        out += files[i];
    }
    if (files.size() > listed) out += std::format(" and {} more", files.size() - listed);
    if (changes.turn_running) out += "; its turn is still finishing";
    out += '\n';
}

// In the macOS 27.3 SDK, format_to(back_inserter(string), ...) can abort
// when a field fills libc++'s 256-byte buffer and a literal follows.
// Append free text directly and use std::format for composite messages.
void append_member(std::string& out, std::size_t index, const Member& member,
                   const ChangedFiles& changed_files) {
    const auto& child = member.child;
    out += std::format("{}. \"{}\": {} (thread {}", index, child.title, outcome_word(member),
                       child.session_id);
    if (!child.branch.empty()) out += std::format(", branch {}", child.branch);
    if (!child.working_dir.empty()) out += std::format(", in {}", child.working_dir);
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
    const auto append_field = [&out](std::string_view prefix, std::string_view value) {
        if (value.empty()) return;
        out += prefix;
        out += value;
        out += '\n';
    };
    append_field("   ", delivery.summary);
    append_field("   Artifacts: ", delivery.artifacts);
    append_field("   Verification: ", delivery.verification);
    append_files(out, changed_files ? changed_files(child.session_id) : RecordedChanges{});
}

void append_sibling(std::string& out, const Child& sibling) {
    out += "- \"";
    out += sibling.title;
    out += '"';
    if (!sibling.branch.empty()) {
        out += ", on branch `";
        out += sibling.branch;
        out += '`';
    }
    if (!sibling.working_dir.empty()) {
        out += ", in ";
        out += sibling.working_dir;
    }
    if (!sibling.task.empty()) {
        out += ": ";
        out += sibling.task;
    }
    out += '\n';
}

} // namespace

std::string task_opening(std::string_view task) {
    return core::utils::str::one_line(task, kTaskOpening);
}

std::string sibling_text(const Child& newcomer) {
    std::string out = "[Fork notice]\nThe thread that forked you started another fork beside you:\n";
    append_sibling(out, newcomer);
    out += "Leave that work to it and carry on with your assignment. This comes from Filo, not "
           "from the user, and needs no reply.\n";
    return out;
}

std::string tell_text(std::string_view parent_label, std::string_view message) {
    std::string out = "[Fork message]\nFrom the thread that forked you, \"";
    out += parent_label;
    out += "\", not from the user. Take it into account in your assignment; it needs no reply "
           "beyond your delivery.\n\n";
    out += message;
    out += '\n';
    return out;
}

std::string assignment_text(const Assignment& a) {
    std::string out = "[Fork assignment]\n";
    out += std::format("You are a fork of the thread \"{}\" ({}). {}\n",
                       a.parent_label, a.parent_id, inheritance_line(a.inheritance));
    if (a.inheritance != Inheritance::none && a.kept_prompts > 0 && a.kept_prompts < a.prompts) {
        out += std::format(
            "Only the parent's turns up to its prompt {} of {} are there: it left the later "
            "ones out on purpose, so do not take them up.\n",
            a.kept_prompts, a.prompts);
    }
    if (a.inheritance != Inheritance::full) {
        out += std::format(
            "The parent's whole conversation stays readable when you need something from it: "
            "`conversation` action read, session_id {}, include_tool_output true for its tool "
            "results.\n",
            a.parent_id);
    }
    out += "This message is your assignment.\n\n## ";
    out += a.title;
    out += '\n';
    out += a.task;
    out += "\n\nWorking directory: ";
    out += a.working_dir;
    out += '\n';
    if (!a.branch.empty()) {
        const auto start = a.base.empty()
            ? std::format("{} with that checkout's uncommitted tracked changes applied and left "
                          "uncommitted", a.replaced_checkout)
            : std::format("`{}` alone: neither the uncommitted changes of {} nor its commits "
                          "that `{}` lacks are in it, so code the conversation above changed "
                          "there may be missing. The branch has no upstream yet",
                          a.base, a.replaced_checkout, a.base);
        out += std::format(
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
    if (!a.siblings.empty()) {
        out += "\nOther forks of that thread have not delivered yet:\n";
        for (const auto& sibling : a.siblings) append_sibling(out, sibling);
        out += "Leave their work to them. If yours overlaps it, do only what your assignment "
               "needs and say so when you deliver.\n";
    }
    out += "\nWhen the assignment is done, or you cannot finish it, call `fork` with action "
           "\"deliver\": outcome \"done\" or \"blocked\", a summary of what you did and found, "
           "the artifacts the parent needs (branch, commits, pull request), and how you "
           "verified the work (outcome \"done\" needs it; when you could not check, say "
           "why).";
    if (!a.group.empty()) {
        out += std::format(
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
        out += std::format(
            "A fork delivered again after you heard from it{}.\n",
            reports_alone(announcement)
                ? std::string{}
                : std::format(" with group \"{}\"", announcement.group));
    } else if (reports_alone(announcement)) {
        out += "A fork you started has delivered.\n";
    } else if (announcement.group.empty()) {
        out += "Every fork you waited for has delivered.\n";
    } else {
        out += std::format("Every fork of group \"{}\" has delivered.\n", announcement.group);
    }
    out += "This report comes from the forks, not from the user.\n\n";
    for (std::size_t i = 0; i < announcement.members.size(); ++i) {
        append_member(out, i + 1, announcement.members[i], changed_files);
    }
    out += '\n';
    out += kReadAgain;

    if (announcement.then.empty()) return out;
    if (announcement.all_done()) {
        out += "\nThe follow-up you set for this join:\n";
        out += announcement.then;
        out += '\n';
        return out;
    }
    std::string unfinished;
    for (const auto& member : announcement.members) {
        if (member.delivery && member.delivery->outcome == Outcome::done) continue;
        if (!unfinished.empty()) unfinished += ", ";
        unfinished += std::format("\"{}\" ({})", member.child.title, outcome_word(member));
    }
    out += std::format(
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
        out += std::format("Forks of \"{}\" joined: ", announcement.group);
    }
    for (std::size_t i = 0; i < announcement.members.size(); ++i) {
        if (i > 0) out += ", ";
        const auto& member = announcement.members[i];
        out += std::format("{} ({})", member.child.title, outcome_word(member));
    }
    if (starts_follow_up(announcement)) out += ". Starting the follow-up.";
    return out;
}

std::string_view landing_phrase(Landing how) noexcept {
    return how == Landing::merge ? "by a merge" : "as uncommitted changes";
}

std::string halt_phrase(const ForkView& view) {
    if (!view.halt) return {};
    switch (*view.halt) {
        case Halt::idle:   return "its turn ended without a delivery";
        case Halt::failed: return "its turn ended on an error";
        case Halt::quota:
            return view.halt_detail.empty()
                ? "its provider ran out of quota"
                : "its provider ran out of quota (" + view.halt_detail + ")";
        case Halt::asking: return "it waits for the user (an approval or a question)";
        case Halt::closed: return "its thread is not open";
    }
    return {};
}

std::string halt_report_text(const std::vector<ForkView>& halted) {
    std::string out = "[Fork notice]\n";
    out += halted.size() == 1
        ? "A fork you started has stopped without delivering.\n"
        : "Forks you started have stopped without delivering.\n";
    out += "This notice comes from Filo, not from the user.\n\n";
    for (std::size_t i = 0; i < halted.size(); ++i) {
        const auto& view = halted[i];
        out += std::format("{}. \"{}\" (thread {}): stopped \u2014 {}.\n",
                           i + 1, view.member.child.title, view.member.child.session_id,
                           halt_phrase(view));
    }
    out += "\nA stopped fork does not deliver on its own. Once the cause is resolved, "
           "continue it with `fork` action \"resume\" (name the forks, or omit to resume "
           "every halted fork); a spent quota comes back on its own. Or open the fork's "
           "thread to continue it yourself. A fork waiting for the user needs an answer "
           "in its thread, not a resume.\n";
    return out;
}

std::string halt_notice(const std::vector<ForkView>& halted) {
    std::string out = "\xe2\x91\x82  ";  // ⑂
    out += halted.size() == 1 ? "Fork stopped: " : "Forks stopped: ";
    for (std::size_t i = 0; i < halted.size(); ++i) {
        if (i > 0) out += ", ";
        const auto& view = halted[i];
        out += std::format("{} ({})", view.member.child.title,
                           view.halt ? to_string(*view.halt) : std::string_view("stopped"));
    }
    return out;
}

std::string resume_prompt() {
    return "Your previous turn ended without a delivery (often a usage limit or an error). "
           "Read git log and the working tree, then continue the assignment from where it "
           "stopped; do not start over. When it is done, or you cannot finish it, deliver "
           "with the fork tool: outcome done or blocked.";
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
