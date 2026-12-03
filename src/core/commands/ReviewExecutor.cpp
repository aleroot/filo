#include "ReviewExecutor.hpp"

#include "../review/Fallback.hpp"
#include "../review/Findings.hpp"
#include "../review/Git.hpp"
#include "../review/Prompt.hpp"
#include "../review/Reviewer.hpp"
#include "../review/ReviewSteering.hpp"
#include "../context/SteeringLoader.hpp"
#include "../utils/StringUtils.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace core::commands {
namespace {

using core::utils::str::to_lower_ascii_copy;
using core::utils::str::trim_ascii_copy;
using core::utils::str::trim_ascii_view;

[[nodiscard]] bool token_equals(std::string_view token, std::string_view expected) {
    return to_lower_ascii_copy(token) == expected;
}

enum class ReviewTargetKind {
    UncommittedChanges,
    BaseBranch,
    Commit,
    Custom,
    StagedChanges,
};

struct ReviewTargetSelection {
    ReviewTargetKind kind = ReviewTargetKind::UncommittedChanges;
    std::string branch;
    std::string sha;
    std::string title;
    std::string instructions;
};

struct ParsedReviewCommand {
    bool show_help = false;
    std::string error;
    ReviewTargetSelection target;
};

std::string join(std::string_view separator, const std::vector<std::string>& values) {
    std::string out;
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i > 0) out += separator;
        out += values[i];
    }
    return out;
}

std::string review_usage_text() {
    return
        "\nℹ  Usage: /review [uncommitted | staged | base <branch> | commit <sha> [title <title>] | <instructions>]\n"
        "   /review                      Open the review menu.\n"
        "   /review uncommitted          Review current changes (staged, unstaged, and untracked).\n"
        "   /review staged               Review staged changes only.\n"
        "   /review base main            Review changes against a base branch.\n"
        "   /review commit <sha>         Review a specific commit.\n"
        "   /review commit <sha> title \"Subject\"\n"
        "                               Review a commit and show a custom title.\n"
        "   /review <instructions>       Run a custom review prompt.\n"
        "   Legacy aliases: --uncommitted, --staged, --base, --commit.\n";
}

std::optional<std::vector<std::string>> split_command_arguments(
    std::string_view input,
    std::string& error)
{
    std::vector<std::string> tokens;
    std::string current;
    bool in_single = false;
    bool in_double = false;
    bool escaping = false;

    for (char ch : input) {
        if (escaping) {
            current.push_back(ch);
            escaping = false;
            continue;
        }

        if (ch == '\\' && !in_single) {
            escaping = true;
            continue;
        }
        if (in_single) {
            if (ch == '\'') in_single = false;
            else current.push_back(ch);
            continue;
        }
        if (in_double) {
            if (ch == '"') in_double = false;
            else current.push_back(ch);
            continue;
        }
        if (ch == '\'') {
            in_single = true;
            continue;
        }
        if (ch == '"') {
            in_double = true;
            continue;
        }
        if (std::isspace(static_cast<unsigned char>(ch))) {
            if (!current.empty()) {
                tokens.push_back(std::move(current));
                current.clear();
            }
            continue;
        }
        current.push_back(ch);
    }

    if (escaping) {
        current.push_back('\\');
    }
    if (in_single || in_double) {
        error = "Unterminated quote in /review arguments.";
        return std::nullopt;
    }
    if (!current.empty()) {
        tokens.push_back(std::move(current));
    }
    return tokens;
}

std::string take_short_sha(std::string_view sha) {
    constexpr std::size_t kShortShaLen = 7;
    if (sha.size() <= kShortShaLen) {
        return std::string(sha);
    }
    return std::string(sha.substr(0, kShortShaLen));
}

ParsedReviewCommand parse_review_command(std::string_view raw_args) {
    ParsedReviewCommand parsed;
    parsed.target.kind = ReviewTargetKind::UncommittedChanges;

    const std::string trimmed_args = trim_ascii_copy(raw_args);
    if (trimmed_args.empty()) {
        return parsed;
    }

    std::string token_error;
    const auto tokens_opt = split_command_arguments(trimmed_args, token_error);
    if (!tokens_opt.has_value()) {
        parsed.error = token_error;
        return parsed;
    }

    const auto& tokens = *tokens_opt;
    if (tokens.empty()) {
        return parsed;
    }

    if (tokens.size() == 1 && (tokens[0] == "-h" || tokens[0] == "--help")) {
        parsed.show_help = true;
        return parsed;
    }

    bool staged = false;
    bool uncommitted = false;
    std::optional<std::string> base_branch;
    std::optional<std::string> commit_sha;
    std::optional<std::string> commit_title;
    std::vector<std::string> positional;

    for (std::size_t i = 0; i < tokens.size(); ++i) {
        const auto& token = tokens[i];
        const auto take_option_value = [&](std::string_view option)
            -> std::optional<std::string> {
            if (token == option) {
                if (i + 1 >= tokens.size()) {
                    parsed.error = std::format("Missing value for {}.", option);
                    return std::nullopt;
                }
                return tokens[++i];
            }
            const std::string prefix = std::format("{}=", option);
            if (token.starts_with(prefix)) {
                const auto value = token.substr(prefix.size());
                if (value.empty()) {
                    parsed.error = std::format("Missing value for {}.", option);
                    return std::nullopt;
                }
                return std::string(value);
            }
            return std::string{};
        };

        if (token == "--uncommitted") {
            uncommitted = true;
        } else if (token == "--staged" || token == "--cached") {
            staged = true;
        } else if (token == "--base" || token.starts_with("--base=")) {
            const auto value = take_option_value("--base");
            if (!parsed.error.empty()) return parsed;
            base_branch = *value;
        } else if (token == "--commit" || token.starts_with("--commit=")) {
            const auto value = take_option_value("--commit");
            if (!parsed.error.empty()) return parsed;
            commit_sha = *value;
        } else if (token == "--title" || token.starts_with("--title=")) {
            const auto value = take_option_value("--title");
            if (!parsed.error.empty()) return parsed;
            commit_title = *value;
        } else if (token.starts_with('-')) {
            parsed.error = std::format(
                "Unknown /review option '{}'. Use: uncommitted, staged, base <branch>, commit <sha>.",
                token);
            return parsed;
        } else {
            positional.push_back(token);
        }
    }

    // First token is the target. `/review look at uncommitted changes` stays custom.
    if (!positional.empty()) {
        if (token_equals(positional.front(), "help")) {
            parsed.show_help = true;
            return parsed;
        }
        if (token_equals(positional.front(), "uncommitted")) {
            uncommitted = true;
            positional.erase(positional.begin());
        } else if (token_equals(positional.front(), "staged")) {
            staged = true;
            positional.erase(positional.begin());
        } else if (token_equals(positional.front(), "base")) {
            if (positional.size() < 2) {
                parsed.error = "Missing branch for base.";
                return parsed;
            }
            base_branch = positional[1];
            positional.erase(positional.begin(), positional.begin() + 2);
        } else if (token_equals(positional.front(), "commit")) {
            if (positional.size() < 2) {
                parsed.error = "Missing commit SHA.";
                return parsed;
            }
            commit_sha = positional[1];
            positional.erase(positional.begin(), positional.begin() + 2);
            if (!positional.empty() && token_equals(positional.front(), "title")) {
                if (positional.size() < 2) {
                    parsed.error = "Missing value for title.";
                    return parsed;
                }
                commit_title = join(
                    " ",
                    std::vector<std::string>(positional.begin() + 1, positional.end()));
                positional.clear();
            }
        }
    }

    if (commit_title.has_value() && !commit_sha.has_value()) {
        parsed.error = "title requires a commit target.";
        return parsed;
    }

    int mode_count = 0;
    mode_count += staged ? 1 : 0;
    mode_count += uncommitted ? 1 : 0;
    mode_count += base_branch.has_value() ? 1 : 0;
    mode_count += commit_sha.has_value() ? 1 : 0;

    if (mode_count > 1) {
        parsed.error = "Choose only one review target: uncommitted, staged, base, or commit.";
        return parsed;
    }
    if (mode_count > 0 && !positional.empty()) {
        parsed.error = "Cannot combine custom instructions with a review target.";
        return parsed;
    }

    if (mode_count == 0) {
        if (!positional.empty()) {
            parsed.target.kind = ReviewTargetKind::Custom;
            parsed.target.instructions = join(" ", positional);
        }
        return parsed;
    }

    if (staged) {
        parsed.target.kind = ReviewTargetKind::StagedChanges;
        return parsed;
    }
    if (uncommitted) {
        parsed.target.kind = ReviewTargetKind::UncommittedChanges;
        return parsed;
    }
    if (base_branch.has_value()) {
        parsed.target.kind = ReviewTargetKind::BaseBranch;
        parsed.target.branch = std::move(*base_branch);
        return parsed;
    }
    if (commit_sha.has_value()) {
        parsed.target.kind = ReviewTargetKind::Commit;
        parsed.target.sha = std::move(*commit_sha);
        parsed.target.title = commit_title.value_or("");
        return parsed;
    }

    parsed.error = "Unable to parse /review arguments.";
    return parsed;
}

std::string review_user_hint(const ReviewTargetSelection& target) {
    switch (target.kind) {
        case ReviewTargetKind::UncommittedChanges:
            return "current changes";
        case ReviewTargetKind::BaseBranch:
            return std::format("changes against '{}'", target.branch);
        case ReviewTargetKind::Commit:
            if (!trim_ascii_view(target.title).empty()) {
                return std::format("commit {}: {}", take_short_sha(target.sha), target.title);
            }
            return std::format("commit {}", take_short_sha(target.sha));
        case ReviewTargetKind::Custom:
            return trim_ascii_copy(target.instructions);
        case ReviewTargetKind::StagedChanges:
            return "staged changes";
    }
    return "current changes";
}

std::string build_custom_submission_prompt(std::string_view task) {
    std::string prompt;
    prompt += "You are running Filo's standalone /review task.\n";
    prompt += "Use available tools to inspect the relevant git changes and code.\n";
    prompt += "Minimize token usage while staying accurate:\n";
    prompt += "- Start with diff summaries (`git diff --stat`, changed files) before deep dives.\n";
    prompt += "- Read only targeted slices (`read` with offset_line/limit_lines) when possible.\n";
    prompt += "- Avoid redundant reads of the same large files unless needed to verify a finding.\n";
    prompt += "- Do not run broad repository scans or tests unless the diff makes them necessary.\n";
    prompt += "- Finish once you have inspected the relevant diff and any directly related code.\n";
    prompt += "Return only valid JSON that matches the schema below.\n";
    prompt += "Do not wrap JSON in markdown fences.\n\n";
    prompt += "[Review task]\n";
    prompt += task;
    if (!prompt.empty() && prompt.back() != '\n') {
        prompt.push_back('\n');
    }
    prompt += "\n";
    prompt += core::review::review_rubric();
    return prompt;
}

/// A finished report in both of its forms: `text` is what history keeps and
/// what a plain host prints; `sections` is how the transcript lays it out.
struct RenderedReport {
    std::string text;
    std::vector<core::llm::DisplaySection> sections;
};

[[nodiscard]] RenderedReport render_review(const core::review::Report& report,
                                           std::string_view trailer = {}) {
    return {
        .text = core::review::render_report(report) + std::string(trailer),
        .sections = core::review::render_report_sections(report, trailer),
    };
}

/// Where a report goes: the transcript's sectioned assistant message when the
/// host has one, plain history otherwise. Captured by value because the agent
/// review turn delivers its report from a callback after `ctx` is gone.
struct ReviewOutput {
    std::function<void(const std::string&)> history;
    std::function<void(const std::string&, std::vector<core::llm::DisplaySection>)> sections;

    explicit ReviewOutput(const CommandContext& ctx)
        : history(ctx.append_history_fn),
          sections(ctx.append_assistant_sections_fn) {}

    void publish(RenderedReport report) const {
        if (sections) {
            sections(report.text, std::move(report.sections));
        } else {
            history(std::format("\n{}\n", report.text));
        }
    }
};

void run_agent_review_turn(const CommandContext& ctx,
                           std::string prompt,
                           bool allow_tools) {
    const auto set_review_activity_fn = ctx.set_review_activity_fn;
    auto append_fn = ctx.append_history_fn;
    auto collected_output = std::make_shared<std::string>();
    auto interrupted = std::make_shared<bool>(false);
    auto tools_run = std::make_shared<std::atomic<int>>(0);
    auto reviewer = core::review::resolve_reviewer(*ctx.agent);
    if (!reviewer) {
        append_fn(std::format("\n✗  {}\n", reviewer.error()));
        if (set_review_activity_fn) {
            set_review_activity_fn(false, "");
        }
        return;
    }

    core::agent::Agent::TurnCallbacks review_callbacks{
        .min_context_utilization_for_rotation =
            core::review::kReviewRotationMinContextUtilization,
    };
    if (!reviewer->label.empty()) {
        review_callbacks.provider_override = reviewer->provider;
        review_callbacks.provider_name_override = reviewer->selection.provider;
        review_callbacks.model_override = reviewer->selection.model;
    }
    review_callbacks.effort_override = std::string(core::review::kReviewEffort);
    review_callbacks.max_tokens_override = core::review::kReviewMaxOutputTokens;
    review_callbacks.response_format_override = core::llm::ResponseFormat{
        .type = core::llm::ResponseFormat::Type::JsonObject,
    };
    if (!allow_tools) {
        review_callbacks.allowed_tools = {"__filo_no_tools__"};
    }
    review_callbacks.on_tool_finish = [tools_run](const core::llm::ToolCall&,
                                                  const core::llm::Message&) {
        tools_run->fetch_add(1, std::memory_order_relaxed);
    };

    ctx.agent->send_message(
        std::move(prompt),
        [collected_output, interrupted](const std::string& chunk) {
            *collected_output += chunk;
            if (chunk.find(core::review::kStopMarker) != std::string::npos) {
                *interrupted = true;
            }
        },
        [](const std::string&, const std::string&) {},
        [append_fn,
         collected_output,
         interrupted,
         tools_run,
         set_review_activity_fn,
         reviewer_label = reviewer->label,
         output = ReviewOutput(ctx)]() {
            const std::string raw = trim_ascii_copy(*collected_output);
            if (*interrupted || raw.find(core::review::kStopMarker) != std::string::npos) {
                append_fn(
                    "\nℹ  Review was interrupted. Re-run /review and wait for it to complete.\n");
                if (set_review_activity_fn) {
                    set_review_activity_fn(false, "");
                }
                return;
            }

            auto report = core::review::parse_review_output(raw);
            report.reviewer = reviewer_label;
            core::review::drop_unchecked_evidence(
                report, tools_run->load(std::memory_order_relaxed));
            output.publish(render_review(report));
            if (set_review_activity_fn) {
                set_review_activity_fn(false, "");
            }
        },
        std::move(review_callbacks));
}

void persist_review_summary(const CommandContext& ctx,
                            std::string_view hint,
                            const RenderedReport& report) {
    if (!ctx.agent) return;
    ctx.agent->append_history_message(core::llm::Message{
        .role = "user",
        .content = std::format("[/review] {}", hint),
        .synthetic = true,
    });
    ctx.agent->append_history_message(core::llm::Message{
        .role = "assistant",
        .content = report.text,
        .synthetic = true,
        .display_sections = report.sections,
    });
}

/// Renders engine lifecycle events into the two surfaces the user watches:
/// the footer activity pill (what is running now) and the transcript (what
/// each group concluded). Progress is reported from the review worker thread;
/// both callbacks are the thread-safe UI sinks the command layer already owns.
[[nodiscard]] std::function<void(const core::review::Progress&)>
make_progress_renderer(const CommandContext& ctx, std::string hint) {
    const auto set_review_activity_fn = ctx.set_review_activity_fn;
    const auto review_progress_fn = ctx.review_progress_fn;
    // Hosts that render the structured card must not also receive the plain
    // text lines, or every group would be reported twice.
    const auto append_history_fn =
        review_progress_fn ? std::function<void(const std::string&)>{} : ctx.append_history_fn;

    return [set_review_activity_fn, review_progress_fn, append_history_fn, hint = std::move(hint)](
               const core::review::Progress& progress) {
        using core::review::ProgressPhase;

        if (review_progress_fn) {
            review_progress_fn(progress);
        }

        // The footer pill shows review (N/M). File names and elapsed time stay
        // on the card and the pill's popover so they do not crowd the bar.
        const auto keep_pill_alive = [&] {
            if (!set_review_activity_fn) return;
            set_review_activity_fn(true, hint);
        };

        switch (progress.phase) {
            case ProgressPhase::Planned: {
                if (append_history_fn) {
                    std::string line = std::format(
                        "   Planned {} review pass(es) over {} file(s), {} changed line(s)",
                        progress.group_total,
                        progress.files,
                        progress.changed_lines);
                    if (progress.risk_passes > 0) {
                        line += std::format("; {} risk pass(es)", progress.risk_passes);
                    }
                    if (progress.skipped_files > 0) {
                        line += std::format("; {} file(s) too large to review",
                                            progress.skipped_files);
                    }
                    line += ".\n";
                    append_history_fn(line);
                }
                keep_pill_alive();
                return;
            }
            case ProgressPhase::GroupStarted:
            case ProgressPhase::RiskPass:
            case ProgressPhase::Summarizing:
                keep_pill_alive();
                return;
            case ProgressPhase::GroupFailed: {
                keep_pill_alive();
                if (!append_history_fn) return;
                append_history_fn(std::format(
                    "   [{}/{}] {} — not reviewed: {}\n",
                    progress.group_index,
                    progress.group_total,
                    progress.label,
                    progress.failure));
                return;
            }
            case ProgressPhase::Finished:
                // The campaign outcome is reported by the caller (rendered
                // report, interruption notice, or error line).
                return;
            case ProgressPhase::GroupFinished: {
                if (!append_history_fn) return;
                std::string outcome;
                if (progress.findings == 0) {
                    outcome = "no findings";
                } else if (progress.blocking_findings > 0) {
                    outcome = std::format("{} finding(s), {} blocking",
                                          progress.findings,
                                          progress.blocking_findings);
                } else {
                    outcome = std::format("{} finding(s)", progress.findings);
                }
                append_history_fn(std::format(
                    "   [{}/{}] {} — {}\n",
                    progress.group_index,
                    progress.group_total,
                    progress.label,
                    outcome));
                return;
            }
        }
    };
}

// "file" or "N files", read after "the".
[[nodiscard]] std::string files_phrase(std::size_t files) {
    return files == 1 ? std::string("file") : std::format("{} files", files);
}

// Who reviewed, for the report's "Reviewed by" line: the configured reviewer,
// and the conversation's model for whatever that reviewer could not take.
[[nodiscard]] std::string reviewed_by(const core::review::ReviewRuns& runs) {
    const int taken = runs.files_taken_over();
    if (!runs.fallback.has_value() && taken == 0) return runs.reviewer;
    if (!runs.primary.has_value()) {
        return std::format("{} (the configured reviewer could not run)", runs.fallback_reviewer);
    }
    return std::format("{}; {} for the {} it could not review",
                       runs.reviewer,
                       runs.fallback_reviewer,
                       files_phrase(static_cast<std::size_t>(taken)));
}

[[nodiscard]] std::string fallback_notice(const core::review::FallbackNotice& notice) {
    constexpr std::size_t kMaxReasonBytes = 300;
    const std::string reason = core::review::clamp_text(trim_ascii_copy(notice.reason), kMaxReasonBytes);
    const std::string what = notice.files == 0
        ? std::string("Reviewing")
        : std::format("Reviewing the {} it could not take", files_phrase(notice.files));
    return std::format("\nℹ  {}. {} with {} instead.\n",
                       reason.empty() ? std::string("The configured reviewer could not run") : reason,
                       what,
                       notice.fallback_reviewer);
}

void run_grouped_review(const CommandContext& ctx,
                        const core::review::CampaignInput& input,
                        const std::filesystem::path& root) {
    const auto set_review_activity_fn = ctx.set_review_activity_fn;
    const auto stop_activity = [&] {
        if (set_review_activity_fn) set_review_activity_fn(false, "");
    };
    const std::string hint = input.user_facing_hint;
    auto agent = ctx.agent;

    // The configured reviewer first; what it cannot review (signed out, out
    // of quota, unreachable) goes to the conversation's own model, as for
    // the review tool.
    const auto runs = core::review::run_with_fallback(agent, root, input, {
        .on_progress = make_progress_renderer(ctx, hint),
        .cancellation_requested = [agent] { return agent && agent->is_stop_requested(); },
        .summarize = true,
        .on_fallback = [&ctx](const core::review::FallbackNotice& notice) {
            ctx.append_history_fn(fallback_notice(notice));
        },
    });
    if (!runs.primary.has_value() && !runs.fallback.has_value()) {
        ctx.append_history_fn(std::format("\n✗  Review failed: {}\n", runs.error));
        stop_activity();
        return;
    }

    auto report = core::review::merged_report(runs);
    report.reviewer = reviewed_by(runs);
    // The campaign that ran last speaks for the units nobody reviewed.
    const std::string& last_error = runs.fallback.has_value() ? runs.fallback->error
                                                              : runs.primary->error;

    const auto publish_report = [&](std::string_view trailer) {
        auto rendered = render_review(report, trailer);
        persist_review_summary(ctx, hint, rendered);
        ReviewOutput(ctx).publish(std::move(rendered));
    };

    if (runs.interrupted()) {
        const bool has_partial = report.groups_reviewed > 0 || !report.findings.empty();
        if (has_partial) {
            publish_report(
                "\n\nReview was interrupted. Findings above cover the units that finished.");
        } else {
            ctx.append_history_fn(
                "\nℹ  Review was interrupted. Re-run /review and wait for it to complete.\n");
        }
        stop_activity();
        return;
    }
    if (report.groups_reviewed == 0 && !last_error.empty()) {
        // With two campaigns the units can have failed for different reasons;
        // each is worth seeing.
        std::string failure = std::format("\n✗  Review failed: {}\n", last_error);
        if (report.warnings.size() > 1) {
            for (const auto& warning : report.warnings) failure += std::format("   - {}\n", warning);
        }
        ctx.append_history_fn(failure);
        stop_activity();
        return;
    }

    publish_report({});
    stop_activity();
}

} // namespace

void ReviewExecutor::execute(const CommandContext& ctx, std::string_view raw_args) {
    const ParsedReviewCommand parsed = parse_review_command(raw_args);
    if (parsed.show_help) {
        ctx.append_history_fn(review_usage_text());
        return;
    }
    if (!parsed.error.empty()) {
        ctx.append_history_fn(std::format(
            "\n✗  {}\n{}",
            parsed.error,
            review_usage_text()));
        return;
    }

    if (!ctx.agent) {
        ctx.append_history_fn("\n✗  Review requires an active agent session.\n");
        return;
    }

    const auto set_review_activity_fn = ctx.set_review_activity_fn;
    const std::string initial_review_hint = review_user_hint(parsed.target);
    if (set_review_activity_fn) {
        set_review_activity_fn(
            true,
            initial_review_hint.empty() ? std::string("current changes") : initial_review_hint);
    }
    auto stop_review_activity = [&]() {
        if (set_review_activity_fn) {
            set_review_activity_fn(false, "");
        }
    };

    // Review this session's repository, not the process cwd: the cwd is
    // shared by every thread tab.
    const auto workspace = ctx.agent->workspace_snapshot();
    const core::review::GitClient git(workspace.primary());

    if (parsed.target.kind != ReviewTargetKind::Custom) {
        std::string git_error;
        if (!git.is_repository(&git_error)) {
            const std::string detail = trim_ascii_copy(git_error);
            stop_review_activity();
            ctx.append_history_fn(std::format(
                "\n✗  /review requires a git repository. {}\n",
                detail.empty() ? std::string() : std::format("({})", detail)));
            return;
        }
    }

    const std::string review_hint = initial_review_hint.empty()
        ? std::string("current changes")
        : initial_review_hint;
    ctx.append_history_fn(std::format("\n»  Code review started: {}…\n", review_hint));

    if (parsed.target.kind == ReviewTargetKind::Custom) {
        const std::string prompt = build_custom_submission_prompt(parsed.target.instructions);
        run_agent_review_turn(ctx, prompt, true);
        return;
    }

    core::review::CampaignInput input;
    input.user_facing_hint = review_hint;

    switch (parsed.target.kind) {
        case ReviewTargetKind::UncommittedChanges: {
            auto snapshot = git.collect_uncommitted();
            if (!snapshot.has_value()) {
                stop_review_activity();
                ctx.append_history_fn(std::format(
                    "\n✗  Could not start review: {}\n",
                    snapshot.error()));
                return;
            }
            input.task = core::review::uncommitted_task();
            input.snapshot = std::move(*snapshot);
            break;
        }
        case ReviewTargetKind::StagedChanges: {
            auto snapshot = git.collect_staged();
            if (!snapshot.has_value()) {
                stop_review_activity();
                ctx.append_history_fn(std::format(
                    "\n✗  Could not start review: {}\n",
                    snapshot.error()));
                return;
            }
            input.task = core::review::staged_task();
            input.worktree_is_reviewed = false;
            input.snapshot = std::move(*snapshot);
            break;
        }
        case ReviewTargetKind::BaseBranch: {
            if (trim_ascii_view(parsed.target.branch).empty()) {
                stop_review_activity();
                ctx.append_history_fn("\n✗  Could not start review: Base branch name cannot be empty.\n");
                return;
            }
            const auto merge_base = git.merge_base_with_head(parsed.target.branch);
            if (!merge_base.has_value()) {
                const std::string prompt = build_custom_submission_prompt(
                    core::review::base_branch_backup_task(parsed.target.branch));
                run_agent_review_turn(ctx, prompt, true);
                return;
            }
            auto snapshot = git.collect_against_ref(*merge_base);
            if (!snapshot.has_value()) {
                stop_review_activity();
                ctx.append_history_fn(std::format(
                    "\n✗  Could not start review: {}\n",
                    snapshot.error()));
                return;
            }
            input.task = core::review::base_branch_task(parsed.target.branch, *merge_base);
            input.snapshot = std::move(*snapshot);
            break;
        }
        case ReviewTargetKind::Commit: {
            if (trim_ascii_view(parsed.target.sha).empty()) {
                stop_review_activity();
                ctx.append_history_fn("\n✗  Could not start review: Commit SHA cannot be empty.\n");
                return;
            }
            if (!git.rev_parse(parsed.target.sha).has_value()) {
                stop_review_activity();
                ctx.append_history_fn(std::format(
                    "\n✗  Could not start review: Commit '{}' could not be resolved.\n",
                    parsed.target.sha));
                return;
            }
            auto snapshot = git.collect_commit(parsed.target.sha);
            if (!snapshot.has_value()) {
                stop_review_activity();
                ctx.append_history_fn(std::format(
                    "\n✗  Could not start review: {}\n",
                    snapshot.error()));
                return;
            }
            input.task = core::review::commit_task(parsed.target.sha, parsed.target.title);
            input.worktree_is_reviewed = false;
            input.snapshot = std::move(*snapshot);
            break;
        }
        case ReviewTargetKind::Custom:
            break;
    }

    const auto session = ctx.agent->session_context_snapshot();
    const auto steering_roots = core::context::collect_steering_roots(
        workspace.primary(), workspace.additional());
    input.steering = core::review::load_review_steering_guidance(
        input.snapshot, steering_roots, session.steering_policy);
    run_grouped_review(ctx, input, workspace.primary());
}

} // namespace core::commands
