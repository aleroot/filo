#pragma once

#include <string>
#include <string_view>
#include <vector>

namespace core::context {

enum class ContextLayerKind {
    RuntimeInstructions,
    WorkspaceFacts,
    Memory,
    ProjectSteering,
    SkillCatalog,
    ProjectFacts,
    /// The summary that replaced compacted conversation turns.
    ConversationSummary,
    ConversationState,
};

enum class PromptStability {
    Stable,    ///< Product/runtime instructions shared across requests.
    Workspace, ///< Project-scoped material that changes infrequently.
    Session,   ///< Session-scoped memory and user preferences.
    Dynamic,   ///< Mutable facts that must remain at the end of the prompt.
};

struct ContextLayer {
    ContextLayerKind kind;
    PromptStability stability = PromptStability::Dynamic;
    std::string name;
    std::string content;
};

class PromptPlan {
public:
    void append(ContextLayer layer);

    [[nodiscard]] const std::vector<ContextLayer>& layers() const noexcept {
        return layers_;
    }
    [[nodiscard]] bool empty() const noexcept { return layers_.empty(); }
    [[nodiscard]] std::string render() const;
    [[nodiscard]] std::string render_through(PromptStability stability) const;
    /// The layers at or after @p stability, inclusive. Pair with
    /// render_through() at the preceding stability to split the prompt.
    [[nodiscard]] std::string render_from(PromptStability stability) const;

private:
    std::vector<ContextLayer> layers_;
};

} // namespace core::context
