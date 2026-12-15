#include "CodexInstructions.hpp"

#include "../utils/StringUtils.hpp"

#include <string>

namespace core::context {
namespace {

constexpr std::string_view kCollaborationOpen = "<collaboration_mode>";
constexpr std::string_view kCollaborationClose = "</collaboration_mode>";

#include "CodexInstructionsData.inc"

[[nodiscard]] bool plan_mode(std::string_view mode) noexcept {
    return mode == "PLAN" || mode == "RESEARCH";
}

// The template sends searches to `rg`, which Filo does not ship. Filo's own
// search tools take its place.
constexpr std::string_view kSearchLineStart = "- When you search for text or files";
constexpr std::string_view kFiloSearchLine =
    "- When you search for text or files, you reach first for the `grep_search` tool for text "
    "and the `file_search` tool for file names; they are faster than shell commands like "
    "`grep` or `find` and need no shell escaping.";

void use_filo_search_tools(std::string& instructions) {
    const auto start = instructions.find(kSearchLineStart);
    if (start == std::string::npos || (start > 0 && instructions[start - 1] != '\n')) return;
    const auto end = instructions.find('\n', start);
    const auto length = (end == std::string::npos ? instructions.size() : end) - start;
    if (instructions.substr(start, length).find("`rg`") == std::string::npos) return;
    instructions.replace(start, length, kFiloSearchLine);
}

// The live catalog's template (since 2026-12-15) sends the model to a
// ChatGPT `plugin_management` plugin and skill, which Filo does not have.
constexpr std::string_view kPluginManagementHeading = "## Plugin Management and Suggestions\n";

void drop_plugin_management(std::string& instructions) {
    const auto start = instructions.find(kPluginManagementHeading);
    if (start == std::string::npos || (start > 0 && instructions[start - 1] != '\n')) return;
    // The section runs to the next heading of level one or two.
    std::size_t end = instructions.size();
    for (std::size_t at = instructions.find('\n', start); at != std::string::npos;
         at = instructions.find('\n', at + 1)) {
        const std::string_view rest = std::string_view(instructions).substr(at + 1);
        if (rest.starts_with("# ") || rest.starts_with("## ")) {
            end = at + 1;
            break;
        }
    }
    std::size_t begin = start;
    while (begin > 0 && instructions[begin - 1] == '\n' && end == instructions.size()) --begin;
    instructions.erase(begin, end - begin);
}

[[nodiscard]] std::string collaboration_block(std::string_view body) {
    std::string block;
    block.reserve(kCollaborationOpen.size() + body.size() + kCollaborationClose.size());
    block.append(kCollaborationOpen);
    block.append(body);
    block.append(kCollaborationClose);
    return block;
}

} // namespace

CodexPrompt codex_prompt_for(std::string_view model_id,
                             std::string_view mode,
                             std::string_view catalog_instructions,
                             std::string_view catalog_collaboration_default,
                             std::string_view catalog_collaboration_plan,
                             bool code_mode_only) {
    std::string instructions(catalog_instructions);
    if (instructions.empty() && code_mode_only) {
        // GPT-6.3 has its own, shorter template; every other code-mode
        // model shares GPT-6.2's.
        const std::string id = core::utils::str::to_lower_ascii_copy(model_id);
        instructions.assign(id.find("gpt-6.3") != std::string::npos ? kBundledCodexInstructionsGpt63
                                                                     : kBundledCodexInstructions);
    }
    if (instructions.empty()) return {};
    use_filo_search_tools(instructions);
    drop_plugin_management(instructions);

    const std::string_view selected = plan_mode(mode)
        ? (catalog_collaboration_plan.empty()
               ? kBundledCollaborationPlan
               : catalog_collaboration_plan)
        : (catalog_collaboration_default.empty()
               ? kBundledCollaborationDefault
               : catalog_collaboration_default);
    return CodexPrompt{
        .instructions = std::move(instructions),
        .collaboration = collaboration_block(selected),
    };
}

} // namespace core::context
