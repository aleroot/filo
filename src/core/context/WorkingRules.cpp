#include "WorkingRules.hpp"

#include "../tools/ToolNames.hpp"

#include <algorithm>
#include <array>
#include <string>

namespace core::context {

namespace {

// Kept deliberately compact: the doctrine rides in every request on every
// provider, so each sentence has to earn its tokens.
constexpr std::array kRules{
    WorkingRule::BiasToAction,
    WorkingRule::Assumptions,
    WorkingRule::ReportedProblems,
    WorkingRule::EvidenceBeforeClaims,
    WorkingRule::ToolEfficiency,
    WorkingRule::MinimalChanges,
    WorkingRule::ReplyShape,
    WorkingRule::RepositorySafety,
};

/// The dedicated tools the shared tool rule prefers over the shell.
constexpr std::array kDedicatedTools{
    core::tools::names::kRead, core::tools::names::kGrepSearch,
    core::tools::names::kApplyPatch, core::tools::names::kPython,
};

// The tool rule's shared opening and closing, used by both the full rule and
// the tailored one so the two cannot drift.
constexpr std::string_view kBatchCalls =
    "Batch independent tool calls in one block; sequence only real dependencies. ";
constexpr std::string_view kSearchFirst =
    "search before reading; read the smallest range that answers the question.";
constexpr std::string_view kPreferDedicated =
    "Prefer dedicated tools over shell (read, grep_search, apply_patch, python); ";

/// The full tool rule, composed once from the shared fragments.
const std::string kToolEfficiencyFull =
    std::string(kBatchCalls) + std::string(kPreferDedicated) + std::string(kSearchFirst);

/// The tool rule for a conversation that withholds some of kDedicatedTools or
/// the shell: the shared rule would name a capability the model does not have.
[[nodiscard]] std::string tool_efficiency_text(const core::tools::ToolSelection& tools) {
    namespace names = core::tools::names;
    std::string offered;
    for (const auto name : kDedicatedTools) {
        if (!tools.offers(name)) continue;
        if (!offered.empty()) offered += ", ";
        offered += name;
    }
    const bool shell = tools.offers(names::kRunTerminalCommand);
    std::string middle;
    if (!offered.empty()) {
        middle = std::string("Prefer dedicated tools") + (shell ? " over shell" : "")
            + " (" + offered + "); ";
    } else if (shell) {
        // A shell alone pays off when one command does the work of several
        // tool calls.
        middle = "Work through the shell, and combine related steps (a search and its "
                 "follow-up, several edits) into one command or script; ";
    }
    return std::string(kBatchCalls) + middle + std::string(kSearchFirst);
}

} // namespace

std::string_view working_rule_text(WorkingRule rule) noexcept {
    switch (rule) {
        case WorkingRule::BiasToAction:
            return "Bias to action. Before ending a turn, check your last message: if it is a "
                   "plan, a promise of future work, or a question one tool call could answer, "
                   "do the work instead.";
        case WorkingRule::Assumptions:
            return "Prefer one stated assumption over a blocking question; ask only when the "
                   "answer would change your approach. Persistence requests authorize effort, "
                   "never broader permissions.";
        case WorkingRule::ReportedProblems:
            return "If the user describes a problem without asking for a change, investigate "
                   "and report findings; do not edit unless asked.";
        case WorkingRule::EvidenceBeforeClaims:
            return "\"Done\", \"fixed\", or \"verified\" requires evidence observed this "
                   "session: tool output, the file as it now reads, a passing command. If you "
                   "did not check, say so. Failures and skipped steps go in the first "
                   "sentence; never present a workaround as a fix.";
        case WorkingRule::ToolEfficiency:
            return kToolEfficiencyFull;
        case WorkingRule::MinimalChanges:
            return "Make the smallest correct change, in the file's existing style. No "
                   "drive-by refactors, speculative comments, or defensive code for states "
                   "that cannot happen.";
        case WorkingRule::ReplyShape:
            return "Lead with the outcome; keep replies as short as the task allows; end real "
                   "work with a standalone recap. Correct yourself only if the error would "
                   "change the user's code or decisions. Link files as "
                   "[name](/abs/path:line).";
        case WorkingRule::RepositorySafety:
            return "Never stage, commit, push, or discard git state unless asked; never revert "
                   "changes you did not make. Never print, log, or commit secrets.";
    }
    return {};
}

std::string render_working_rules(std::span<const WorkingRuleOverride> overrides,
                                 const core::tools::ToolSelection& tools) {
    const bool full_rule_applies = tools.offers(core::tools::names::kRunTerminalCommand)
        && std::ranges::all_of(kDedicatedTools,
                               [&](std::string_view name) { return tools.offers(name); });
    std::string block = "\n\n[Working rules]";
    for (const auto rule : kRules) {
        const auto restated = std::ranges::find(overrides, rule, &WorkingRuleOverride::rule);
        block += "\n- ";
        if (restated != overrides.end()) {
            block += restated->text;
        } else if (rule == WorkingRule::ToolEfficiency && !full_rule_applies) {
            block += tool_efficiency_text(tools);
        } else {
            block += working_rule_text(rule);
        }
    }
    return block;
}

} // namespace core::context
