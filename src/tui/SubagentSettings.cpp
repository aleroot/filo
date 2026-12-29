#include "SubagentSettings.hpp"

#include "core/agent/MemoryMaintenance.hpp"
#include "core/config/BuiltinSubagents.hpp"
#include "core/llm/ReasoningEffortResolution.hpp"
#include "core/review/Reviewer.hpp"
#include "core/tools/read/ReadTypes.hpp"
#include "core/tools/read/ReaderProfile.hpp"

#include <algorithm>
#include <format>

namespace tui {
namespace {

[[nodiscard]] std::string extra_note(std::string_view name) {
    if (name == core::review::kReviewerProfile) {
        return std::format("Its model also runs /review. Effort is {} unless set.",
                           core::review::kReviewEffort);
    }
    if (name == core::agent::kMemoryMaintainerProfile) {
        return "Rechecks memories against the code and history and corrects stale details; "
               "memories it judges obsolete are reported, never removed. Runs when /memory "
               "maintenance is on, or now with /memory maintain. A capable model corrects more "
               "reliably.";
    }
    if (name == core::tools::read::kReaderProfile) {
        return "Answers read questions with cited excerpts, so large files stay out of "
               "the conversation. Pick a cheap, fast model; the conversation's model is "
               "never used for it.";
    }
    return {};
}

/// The reader does not fall back to the conversation: unset, it takes a
/// routing candidate pinned "fast", or question answering is off and the
/// read tool stops offering it.
[[nodiscard]] std::string describe_reader(const core::config::AppConfig& config) {
    const auto it = config.subagents.find(std::string(core::tools::read::kReaderProfile));
    const bool configured = it != config.subagents.end()
        && !it->second.provider.empty() && !it->second.model.empty();
    const auto resolved = core::tools::read::resolve_reader_profile(config);
    if (!resolved) return "Off · Enter to choose a model";
    const std::string choice = describe_subagent_choice({resolved->provider, resolved->model});
    return configured ? choice : choice + " (pinned fast in routing)";
}

} // namespace

core::config::SubagentModelChoice
effective_subagent_choice(const core::config::AppConfig& config, std::string_view name) {
    const auto it = config.subagents.find(std::string(name));
    if (it == config.subagents.end()) return {};
    return {it->second.provider, it->second.model};
}

std::string describe_subagent_choice(const core::config::SubagentModelChoice& choice) {
    return core::config::describe(core::config::ModelChoice{.provider = choice.provider, .model = choice.model});
}

std::string describe_subagent_effort(std::string_view level) {
    if (level.empty()) return "auto";
    return core::llm::is_reasoning_off_effort(level) ? "off" : std::string(level);
}

ModelSelectionSnapshot
subagent_model_selection(const core::config::AppConfig& config,
                         const core::config::SubagentModelChoice& choice,
                         const ModelSelectionSnapshot& conversation) {
    if (choice.provider.empty() && choice.model.empty()) return conversation;
    ModelSelectionSnapshot selection{.mode = ModelSelectionMode::Manual};
    selection.manual_provider_name =
        choice.provider.empty() ? conversation.manual_provider_name : choice.provider;
    selection.manual_model_name = choice.model;
    if (selection.manual_model_name.empty()) {
        if (const auto it = config.providers.find(selection.manual_provider_name);
            it != config.providers.end()) {
            selection.manual_model_name = it->second.model;
        }
    }
    return selection;
}

std::vector<SubagentSettingsRow>
subagent_settings_rows(const core::config::AppConfig& config,
                       const core::config::SubagentModelChoices& scoped) {
    std::vector<std::string> names;
    for (const auto& builtin : core::config::builtin_subagents::kAll) {
        names.emplace_back(builtin.name);
    }
    names.emplace_back(core::tools::read::kReaderProfile);
    names.emplace_back(core::agent::kMemoryMaintainerProfile);
    std::vector<std::string> configured;
    for (const auto& [name, profile] : config.subagents) {
        if (std::ranges::find(names, name) == names.end()) configured.push_back(name);
    }
    std::ranges::sort(configured);
    names.insert(names.end(), configured.begin(), configured.end());

    std::vector<SubagentSettingsRow> rows;
    rows.reserve(names.size());
    for (auto& name : names) {
        std::string description;
        std::string details;  // effort, alternatives
        if (const auto it = config.subagents.find(name); it != config.subagents.end()) {
            description = it->second.description;
            if (const auto& level = it->second.reasoning_effort) {
                details = " · effort " + describe_subagent_effort(*level);
            }
            // The reader takes only its own model (ReaderProfile.cpp).
            if (name != core::tools::read::kReaderProfile) {
                if (const auto fallbacks = core::config::describe_fallbacks(
                        core::config::model_preference(it->second));
                    !fallbacks.empty()) {
                    details += " · " + fallbacks;
                }
            }
        }
        if (auto note = extra_note(name); !note.empty()) {
            description += description.empty() ? note : " " + note;
        }
        rows.push_back(SubagentSettingsRow{
            .name = name,
            .value = (name == core::tools::read::kReaderProfile
                ? describe_reader(config)
                : describe_subagent_choice(effective_subagent_choice(config, name))) + details,
            .description = std::move(description),
            .inherited = !scoped.contains(name),
        });
    }
    return rows;
}

} // namespace tui
