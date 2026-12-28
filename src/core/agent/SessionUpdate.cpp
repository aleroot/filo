#include "SessionUpdate.hpp"

#include "../utils/StringUtils.hpp"

#include <algorithm>
#include <format>

namespace core::agent {

namespace {

[[nodiscard]] std::string_view mode_description(AgentMode mode) {
    const auto found = std::ranges::find(kAgentModes, mode, &AgentModeDescriptor::mode);
    return found == kAgentModes.end() ? std::string_view{} : found->description;
}

/// The new mode and its rules: the system prompt still states the old mode's.
[[nodiscard]] std::string render_mode_change(AgentMode told, AgentMode now,
                                             std::string_view rules) {
    std::string line = std::string("Mode is now ") + std::string(to_string(now)) + " (was "
        + std::string(to_string(told)) + "): " + std::string(mode_description(now));
    if (is_read_only_mode(now)) {
        line += " Do not modify files; calls to the tools that would are refused.";
    } else if (is_read_only_mode(told)) {
        line += " You may modify files again.";
    }
    line += '\n';
    if (!rules.empty()) {
        line += std::format("Its rules replace those of any earlier mode:\n{}\n", rules);
    }
    return line;
}

/// What replaced a section of the system prompt that the folders decide.
void append_section_change(std::string& changes, std::string_view section,
                           const std::string& told, const std::string& now) {
    if (told == now) return;
    const auto content = core::utils::str::trim_ascii_view(now);
    if (content.empty()) {
        changes += std::format("The {} in the system prompt and in earlier updates no longer apply.\n", section);
    } else {
        changes += std::format("The {} are now these, in place of those in the system prompt and in earlier updates:\n{}\n",
                               section, content);
    }
}

} // namespace

std::string render_session_update(const SessionSettings& told, const SessionSettings& now,
                                  std::string_view mode_rules) {
    std::string changes;
    if (told.mode != now.mode) {
        changes += render_mode_change(told.mode, now.mode, mode_rules);
    }
    changes += core::context::render_workspace_changes(told.workspace, now.workspace);
    append_section_change(changes, "project instructions", told.steering, now.steering);
    append_section_change(changes, "available skills", told.skills, now.skills);
    if (changes.empty()) {
        return {};
    }
    changes.pop_back();
    return std::string(kSessionUpdateHeader)
        + "The user changed this session's settings. This is information, not a new "
          "instruction: carry on with the current task under these settings. Where they "
          "differ, they supersede the system prompt.\n"
        + changes;
}

} // namespace core::agent
