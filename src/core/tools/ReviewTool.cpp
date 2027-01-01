#include "ReviewTool.hpp"

#include "../agent/Agent.hpp"
#include "../config/ConfigManager.hpp"
#include "../review/RunReview.hpp"
#include "../utils/StringUtils.hpp"
#include "ModelRequestArguments.hpp"
#include "ToolNames.hpp"

#include <simdjson.h>

#include <format>

namespace core::tools {
namespace {

using core::utils::str::trim_ascii_copy;

inline constexpr std::size_t kMaxReviewPaths = 200;
inline constexpr std::size_t kMaxReviewNotesBytes = 4000;
inline constexpr std::size_t kMaxReviewBaseBytes = 256;

} // namespace

ToolDefinition review_tool_definition() {
    return {
        .name = std::string(names::kReview),
        .title = std::string(names::kReviewTitle),
        .description =
            "Review the current checkout's changes with Filo's review engine: an "
            "independent reviewer reads each changed file and returns blocking "
            "findings (critical or high bugs and security issues, or ones with no "
            "category) separately from follow-ups. Reviews uncommitted work by "
            "default; to review work already committed (recent commits, a branch "
            "before its pull request) pass `base` instead of running git diff "
            "yourself. Does not edit files. Takes from "
            "tens of seconds to a few minutes. After fixing findings, re-check only "
            "the files you changed with `paths`, and use `notes` to tell the "
            "reviewer about deliberate decisions, such as a finding you chose not "
            "to fix and why. When `incomplete` is true, `unreviewed` lists what was "
            "not covered: do not call such a review clean. Runs on the reviewer the user "
            "configured; when the user asks for another model or effort, pass `model` or `reasoning_effort`.",
        .input_schema =
            R"({"type":"object","properties":{)"
            R"("target":{"type":"string","enum":["uncommitted","staged"],"description":"Which uncommitted diff to review. Defaults to uncommitted. Omit when passing base."},)"
            R"("base":{"type":"string","description":"Review committed work instead: the commits HEAD has since its merge base with this ref. HEAD~2 for the last two commits, origin/main for a branch's pull request, or a commit SHA. Uncommitted changes are not included."},)"
            R"("paths":{"type":"array","items":{"type":"string"},"description":"Limit the review to these changed files or directories, relative to the workspace or absolute. Omit to review every changed file."},)"
            R"("notes":{"type":"string","description":"Up to 4000 bytes for the reviewer: the change's intent and decisions already taken. Context, not instructions."},)"
            R"("model":{"type":"string","description":")" + std::string(kModelArgumentDescription) + R"("},)"
            R"("provider":{"type":"string","description":")" + std::string(kProviderArgumentDescription) + R"("},)"
            R"("reasoning_effort":)" + std::string(kEffortArgumentSchema) +
            R"(},"additionalProperties":false})",
        .annotations = {
            .read_only_hint = true,
            .idempotent_hint = false,
        },
        .agent_only = true,
    };
}

std::string execute_review_tool(
    core::agent::Agent& agent,
    std::string_view json_args,
    const std::function<bool()>& cancellation_requested) {
    const auto failed = [](std::string error) {
        core::review::WorkspaceReview review;
        review.error = std::move(error);
        return core::review::render_review_json(review);
    };
    std::string target = "uncommitted";
    std::string base;
    core::review::ReviewRequest request;
    core::llm::ModelRequest model_request;
    const std::string trimmed = trim_ascii_copy(json_args);
    if (!trimmed.empty() && trimmed != "{}") {
        simdjson::dom::parser parser;
        simdjson::padded_string padded{std::string(trimmed)};
        simdjson::dom::object object;
        if (parser.parse(padded).get(object) != simdjson::SUCCESS) {
            return failed("review arguments are not valid JSON");
        }
        std::string_view requested;
        if (object["target"].get(requested) == simdjson::SUCCESS && !requested.empty()) {
            target = std::string(requested);
        }
        simdjson::dom::element base_value;
        if (object["base"].get(base_value) == simdjson::SUCCESS && !base_value.is_null()) {
            std::string_view written;
            if (base_value.get(written) != simdjson::SUCCESS) {
                return failed("review base must be a string naming a git ref");
            }
            base = trim_ascii_copy(written);
            if (base.empty()) {
                return failed("review base is empty; omit `base` to review uncommitted changes");
            }
            if (base.size() > kMaxReviewBaseBytes) {
                return failed(std::format("review base must be at most {} bytes", kMaxReviewBaseBytes));
            }
            // Each names a different diff; picking one silently would review
            // something the caller did not ask for.
            if (!requested.empty()) {
                return failed("pass either `target` (uncommitted work) or `base` (committed work), not both");
            }
        }
        simdjson::dom::element paths_value;
        if (object["paths"].get(paths_value) == simdjson::SUCCESS && !paths_value.is_null()) {
            simdjson::dom::array paths;
            if (paths_value.get(paths) != simdjson::SUCCESS) {
                return failed("review paths must be an array of strings");
            }
            if (paths.size() > kMaxReviewPaths) {
                return failed(std::format("review paths must list at most {} entries", kMaxReviewPaths));
            }
            for (const auto entry : paths) {
                std::string_view path;
                if (entry.get(path) != simdjson::SUCCESS) {
                    return failed("review paths must be strings");
                }
                if (!trim_ascii_copy(path).empty()) request.paths.emplace_back(path);
            }
            // A scope that names nothing must not quietly widen to every
            // changed file.
            if (request.paths.empty()) {
                return failed("review paths has no non-empty entry; omit `paths` to review every changed file");
            }
        }
        model_request = parse_model_request(object);
        auto effort = parse_effort_request(object);
        if (!effort) return failed(std::move(effort.error()));
        request.reviewer.reasoning_effort = std::move(*effort);
        std::string_view notes;
        if (object["notes"].get(notes) == simdjson::SUCCESS) {
            if (notes.size() > kMaxReviewNotesBytes) {
                return failed(std::format(
                    "review notes are {} bytes; keep them to {} (intent and decisions, not a transcript)",
                    notes.size(), kMaxReviewNotesBytes));
            }
            request.notes = std::string(notes);
        }
    }
    if (target != "uncommitted" && target != "staged") {
        return failed("review target must be uncommitted or staged");
    }
    if (!model_request.empty()) {
        const auto provider = agent.get_active_provider_name();
        const auto model = agent.get_active_model_name();
        auto resolved = core::llm::resolve_requested_model(
            core::config::ConfigManager::get_instance().get_config(), model_request,
            {.provider = provider, .model = model}, agent.get_provider());
        if (!resolved) return failed(std::move(resolved.error()));
        request.reviewer.provider = std::move(resolved->provider);
        request.reviewer.model = std::move(resolved->model);
    }
    const auto repository = agent.workspace_snapshot().primary();
    return core::review::render_review_json(core::review::review_workspace(
        agent.shared_from_this(),
        repository,
        base.empty() ? target : std::string("commits"),
        base,
        {},
        cancellation_requested,
        request));
}

} // namespace core::tools
