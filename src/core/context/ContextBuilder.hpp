#pragma once

#include "SessionContext.hpp"
#include "PromptPlan.hpp"
#include "../tools/ToolSelection.hpp"

#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace core::context {

struct ModelGuidance;
class PromptFraming;

// Mutable repository observations kept outside the cache-stable prompt plan.
struct ProjectFactsSnapshot {
    std::string status;
    std::string tree;

    [[nodiscard]] bool empty() const noexcept {
        return status.empty() && tree.empty();
    }

    bool operator==(const ProjectFactsSnapshot&) const = default;
};

[[nodiscard]] std::optional<ProjectFactsSnapshot> capture_project_facts(
    const SessionContext& session_context) noexcept;
[[nodiscard]] std::string render_project_facts(const ProjectFactsSnapshot& snapshot);
[[nodiscard]] std::string render_project_facts_update(
    const ProjectFactsSnapshot& previous,
    const ProjectFactsSnapshot& current);

[[nodiscard]] bool allows_memory_prompt(const SessionContext& context);

class ContextBuilder {
public:
    explicit ContextBuilder(const SessionContext& session_context);

    ContextBuilder& with_mode(std::string_view mode);
    // Filo's framing tailored to the profile of the model the prompt is
    // written for (find_model_guidance); nullptr keeps the shared doctrine.
    ContextBuilder& with_model_guidance(const ModelGuidance* guidance);
    /// How each layer is written for the model (PromptFraming). Filo's own
    /// framing by default; nullptr keeps the current one.
    ContextBuilder& with_framing(std::shared_ptr<const PromptFraming> framing);
    // Pre-rendered semantic memory block from MemorySystem. ContextBuilder
    // does not open a store: the composition root projects the prompt so the
    // assembler stays independent of persistence.
    ContextBuilder& with_memory_prompt(std::string prompt);
    /// The built-in tools the conversation offers, which the runtime
    /// instructions may name. Every tool by default.
    ContextBuilder& with_tool_selection(core::tools::ToolSelection tools);
    ContextBuilder& include_project_context(bool include = true) noexcept;
    ContextBuilder& include_skill_catalog(bool include = true) noexcept;
    // Agents disable this and deliver snapshots as append-only synthetic messages.
    ContextBuilder& include_project_facts(bool include = true) noexcept;

    [[nodiscard]] std::vector<ContextLayer> build_layers() const;
    [[nodiscard]] PromptPlan build_plan() const;
    [[nodiscard]] std::string build() const;

private:
    const SessionContext& session_context_;
    std::string memory_prompt_;
    core::tools::ToolSelection tools_;
    std::string mode_ = "BUILD";
    std::shared_ptr<const PromptFraming> framing_;
    bool include_project_context_ = true;
    bool include_skill_catalog_ = true;
    bool include_project_facts_ = true;
};

} // namespace core::context
