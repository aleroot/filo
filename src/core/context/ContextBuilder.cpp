#include "ContextBuilder.hpp"
#include "../landrun/LandrunSettings.hpp"

#include "PromptFraming.hpp"
#include "SteeringGuard.hpp"
#include "SteeringLoader.hpp"
#include "../scm/ScmFactory.hpp"
#include "../utils/FileSystemUtils.hpp"
#include "../workspace/SessionWorkspace.hpp"

#include <exception>
#include <filesystem>
#include <utility>
#include <string>
#include <vector>

namespace core::context {

namespace {

[[nodiscard]] std::filesystem::path resolve_project_root(
    const SessionContext& session_context)
{
    return session_context.workspace_view().primary();
}

void append_layer(std::vector<ContextLayer>& layers,
                  ContextLayerKind kind,
                  PromptStability stability,
                  std::string name,
                  std::string content) {
    if (content.empty()) {
        return;
    }

    layers.push_back(ContextLayer{
        .kind = kind,
        .stability = stability,
        .name = std::move(name),
        .content = std::move(content),
    });
}

/**
 * The steering layer: whatever the policy loaded, plus an explicit statement of
 * whatever it deliberately withheld, framed for the model.
 *
 * Naming the unreadable files is what keeps a model from spending turns
 * rediscovering the restriction through rejected tool calls — and, worse, from
 * concluding that the instructions merely went missing and fetching them back
 * through the shell. The list comes from the same guard that enforces the rule,
 * so the prompt can never promise access the tools would deny.
 */
[[nodiscard]] std::string build_steering_layer(
    const PromptFraming& framing,
    const std::vector<std::filesystem::path>& roots,
    const SteeringPolicy& policy) {
    return framing.steering(load_workspace_steering_context(roots, policy),
                            SteeringGuard::for_roots(roots, policy).prompt_notice());
}

} // namespace

std::optional<ProjectFactsSnapshot> capture_project_facts(
    const SessionContext& session_context) noexcept {
    try {
        const auto project_root = resolve_project_root(session_context);
        if (project_root.empty()) {
            return std::nullopt;
        }

        auto scm = core::scm::ScmFactory::create(project_root);
        return ProjectFactsSnapshot{
            .status = scm->get_status_summary(),
            .tree = core::utils::get_file_tree(project_root, *scm, 2),
        };
    } catch (const std::exception&) {
        // Repository discovery is opportunistic and must never block a turn.
        return std::nullopt;
    } catch (...) {
        return std::nullopt;
    }
}

std::string render_project_facts(const ProjectFactsSnapshot& snapshot) {
    if (snapshot.empty()) {
        return {};
    }

    std::string context_section = "\n\n[Project Context]\n";
    if (!snapshot.status.empty()) {
        context_section += "Status:\n" + snapshot.status + "\n";
    }
    if (!snapshot.tree.empty()) {
        context_section += "Structure:\n" + snapshot.tree + "\n";
    }
    return context_section;
}

std::string render_project_facts_update(
    const ProjectFactsSnapshot& previous,
    const ProjectFactsSnapshot& current) {
    if (previous == current) {
        return {};
    }

    std::string update =
        "[Project Context Update]\n"
        "Only the sections shown below changed; they supersede those sections in the prior "
        "repository snapshot.\n";
    if (previous.status != current.status) {
        update += "Status:\n";
        update += current.status.empty() ? "Working tree clean.\n" : current.status + "\n";
    }
    if (previous.tree != current.tree) {
        update += "Structure:\n";
        update += current.tree.empty() ? "(empty)\n" : current.tree + "\n";
    }
    return update;
}

ContextBuilder::ContextBuilder(const SessionContext& session_context)
    : session_context_(session_context),
      framing_(std::make_shared<const FiloPromptFraming>()) {}

ContextBuilder& ContextBuilder::with_mode(std::string_view mode) {
    mode_ = mode.empty() ? "BUILD" : std::string(mode);
    return *this;
}

ContextBuilder& ContextBuilder::with_model_guidance(const ModelGuidance* guidance) {
    framing_ = std::make_shared<const FiloPromptFraming>(guidance);
    return *this;
}

ContextBuilder& ContextBuilder::with_framing(std::shared_ptr<const PromptFraming> framing) {
    if (framing) framing_ = std::move(framing);
    return *this;
}

ContextBuilder& ContextBuilder::with_tool_selection(core::tools::ToolSelection tools) {
    tools_ = std::move(tools);
    return *this;
}

bool allows_memory_prompt(const SessionContext& context) {
    return context.memory_policy.use_memories && !core::landrun::LandrunSettings::instance().enabled();
}

ContextBuilder& ContextBuilder::with_memory_prompt(std::string prompt) {
    memory_prompt_ = std::move(prompt);
    return *this;
}

ContextBuilder& ContextBuilder::include_project_context(bool include) noexcept {
    include_project_context_ = include;
    return *this;
}

ContextBuilder& ContextBuilder::include_skill_catalog(bool include) noexcept {
    include_skill_catalog_ = include;
    return *this;
}

ContextBuilder& ContextBuilder::include_project_facts(bool include) noexcept {
    include_project_facts_ = include;
    return *this;
}

std::vector<ContextLayer> ContextBuilder::build_layers() const
{
    std::vector<ContextLayer> layers;
    append_layer(
        layers,
        ContextLayerKind::RuntimeInstructions,
        PromptStability::Stable,
        "runtime",
        session_context_.runtime_instructions.empty()
            ? framing_->runtime(mode_, tools_)
            : session_context_.runtime_instructions);

    append_layer(
        layers,
        ContextLayerKind::WorkspaceFacts,
        PromptStability::Workspace,
        "workspace",
        framing_->workspace(session_context_));

    if (!include_project_context_) {
        if (allows_memory_prompt(session_context_)) {
            append_layer(layers, ContextLayerKind::Memory, PromptStability::Session,
                         "memory", memory_prompt_);
        }
        return layers;
    }

    std::filesystem::path project_root;
    try {
        project_root = resolve_project_root(session_context_);
    } catch (const std::exception&) {
        // Context discovery must not prevent agent startup.
    }

    try {
        // Both steering and the skill catalog are workspace-scoped, not
        // primary-scoped, and they walk the *same* ordered root list so the two
        // subsystems can never disagree about what "the workspace" is. Steering
        // is the first-wins consumer (see SteeringMode::Fallback); skill
        // discovery is the last-wins consumer, which is what lets the primary
        // override a secondary root's skill of the same name.
        const auto workspace_roots = core::workspace::ordered_roots(
            project_root, session_context_.workspace_view().additional_directories());
        const auto steering_mode = session_context_.steering_policy.mode;
        if (!workspace_roots.empty()
            || steering_mode == SteeringMode::CustomFile
            || steering_mode == SteeringMode::CustomDir) {
            append_layer(
                layers,
                ContextLayerKind::ProjectSteering,
                PromptStability::Workspace,
                "project_steering",
                build_steering_layer(*framing_, workspace_roots, session_context_.steering_policy));
        }

        if (include_skill_catalog_ && !workspace_roots.empty()) {
            append_layer(
                layers,
                ContextLayerKind::SkillCatalog,
                PromptStability::Workspace,
                "skill_catalog",
                framing_->skills(workspace_roots));
        }

    } catch (const std::exception&) {
        // Context discovery must not prevent agent startup.
    }

    if (allows_memory_prompt(session_context_)) {
        append_layer(layers, ContextLayerKind::Memory, PromptStability::Session,
                     "memory", memory_prompt_);
    }

    if (include_project_facts_) {
        if (const auto snapshot = capture_project_facts(session_context_); snapshot.has_value()) {
            append_layer(layers, ContextLayerKind::ProjectFacts, PromptStability::Dynamic,
                         "project_facts", render_project_facts(*snapshot));
        }
    }

    return layers;
}

PromptPlan ContextBuilder::build_plan() const {
    PromptPlan plan;
    for (auto& layer : build_layers()) plan.append(std::move(layer));
    return plan;
}

std::string ContextBuilder::build() const {
    return build_plan().render();
}

} // namespace core::context
