#include "WorkEvidence.hpp"

#include "../utils/JsonUtils.hpp"
#include "../utils/Utf8.hpp"

#include <algorithm>
#include <format>
#include <utility>

namespace core::goal {

namespace {

namespace utf8 = core::utils::utf8;

constexpr std::string_view kEditStep = "(files edited here)\n";
constexpr std::size_t kCommandBytes = 400;
constexpr std::size_t kOutputBytes = 1500;
constexpr std::size_t kStepsBytes = 7 * 1024;
constexpr std::size_t kListedFiles = 60;
constexpr std::size_t kFileDiffBytes = 4 * 1024;
constexpr std::size_t kDiffBytes = 12 * 1024;

[[nodiscard]] std::string_view missing_diff(core::changes::FileChangeContent content) noexcept {
    using enum core::changes::FileChangeContent;
    switch (content) {
        case Text:        return "";
        case BudgetSpent: return " (diff not kept)";
        case TooLarge:    return " (too large to diff)";
        case Binary:      return " (binary)";
    }
    return "";
}

} // namespace

void WorkEvidence::record_command(std::string_view command,
                                  std::optional<std::int64_t> exit_code,
                                  std::string_view output) {
    std::string step = "$ ";
    step += utf8::keep_start(command, kCommandBytes);
    step += '\n';
    if (exit_code) step += std::format("exit code {}\n", *exit_code);
    // Failures and totals stand at the end of a command's output.
    step += utf8::keep_end(output, kOutputBytes);
    if (!step.ends_with('\n')) step += '\n';
    std::lock_guard lock(mutex_);
    add_step(std::move(step));
}

void WorkEvidence::record_edit() {
    std::lock_guard lock(mutex_);
    if (steps_.empty() || steps_.back() != kEditStep) add_step(std::string(kEditStep));
}

void WorkEvidence::add_step(std::string step) {
    step_bytes_ += step.size();
    steps_.push_back(std::move(step));
    while (step_bytes_ > kStepsBytes) {
        step_bytes_ -= steps_.front().size();
        steps_.pop_front();
        ++dropped_steps_;
    }
}

void WorkEvidence::record_changes(const core::changes::TurnChanges& changes) {
    std::string out;
    const auto listed = std::min(changes.files.size(), kListedFiles);
    for (std::size_t i = 0; i < listed; ++i) {
        const auto& file = changes.files[i];
        out += "- ";
        out += core::changes::to_string(file.kind);
        out += ' ';
        out += file.path;
        if (!file.previous_path.empty()) {
            out += " from ";
            out += file.previous_path;
        }
        out += std::format(" +{} -{}", file.added, file.deleted);
        out += missing_diff(file.content);
        out += '\n';
    }
    if (changes.files.size() > listed) {
        out += std::format("- and {} more\n", changes.files.size() - listed);
    }
    if (changes.partial_enumeration) out += "This list may be missing files.\n";
    if (changes.ambiguous_ownership) {
        out += "Something else wrote in the workspace meanwhile; some changes may not be this "
               "worker's.\n";
    }

    std::size_t left = kDiffBytes;
    std::size_t omitted = 0;
    for (const auto& file : changes.files) {
        if (file.diff.empty()) continue;
        const auto diff = utf8::keep_start(file.diff, kFileDiffBytes);
        if (diff.size() > left) {
            ++omitted;
            continue;
        }
        left -= diff.size();
        out += '\n';
        out += diff;
        if (!out.ends_with('\n')) out += '\n';
    }
    if (omitted > 0) out += std::format("\n{} more diff(s) left out for length.\n", omitted);

    std::lock_guard lock(mutex_);
    changes_ = std::move(out);
}

std::string WorkEvidence::render() const {
    std::lock_guard lock(mutex_);
    std::string out = "Files changed:\n";
    out += changes_.empty() ? "(none recorded)\n" : changes_;
    out += "\nCommands run, oldest first:\n";
    if (steps_.empty()) out += "(none)\n";
    if (dropped_steps_ > 0) out += std::format("({} earlier step(s) left out)\n", dropped_steps_);
    for (const auto& step : steps_) out += step;
    return core::utils::repair_utf8(out);
}

} // namespace core::goal
