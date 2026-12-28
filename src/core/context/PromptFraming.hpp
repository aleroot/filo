#pragma once

#include "SessionContext.hpp"
#include "../tools/ToolSelection.hpp"

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace core::context {

struct ModelGuidance;
struct SteeringLoadResult;

/// How the prompt presents each kind of context to the model it is written
/// for. ContextBuilder decides which layers a prompt has and in what order;
/// a framing decides what each layer says. A model trained on another
/// harness's prompt gets its own framing instead of branches in the builder.
class PromptFraming {
public:
    virtual ~PromptFraming() = default;

    /// The instructions that open the prompt, for a turn in @p mode that
    /// offers the built-in tools of @p tools.
    [[nodiscard]] virtual std::string runtime(std::string_view mode,
                                              const core::tools::ToolSelection& tools) const = 0;
    /// What runtime() says about @p mode alone, for a message that tells a
    /// running conversation it changed.
    [[nodiscard]] virtual std::string mode_rules(std::string_view mode) const = 0;
    /// The workspace the session works in.
    [[nodiscard]] virtual std::string workspace(const SessionContext& session_context) const = 0;
    /// The project instructions @p loaded carries, and @p withheld_notice
    /// naming the instruction files the policy deliberately withheld.
    [[nodiscard]] virtual std::string steering(const SteeringLoadResult& loaded,
                                               std::string_view withheld_notice) const = 0;
    /// The skills available under @p workspace_roots.
    [[nodiscard]] virtual std::string skills(
        const std::vector<std::filesystem::path>& workspace_roots) const = 0;
    /// Whether the prompt tells the model how to treat a message the user
    /// sends while a turn runs. Only then may such a message join the turn
    /// instead of waiting for it to end.
    [[nodiscard]] virtual bool describes_mid_turn_messages() const noexcept { return false; }
    /// Tools beyond the standard set that the model this prompt is written
    /// for was trained to call, served by the Agent. A framing lists a tool
    /// whose effect reaches the model mid-turn (a reply to a question, a wait
    /// that new input ends) only when it describes mid-turn messages.
    [[nodiscard]] virtual std::vector<std::string> harness_tools() const { return {}; }
    /// Codex's standalone web search (`web.run`, CodexWebRun.hpp), when the
    /// model was trained on it and the endpoint serves it: it stands in for
    /// `web_search` wherever that is offered. nullopt keeps `web_search`.
    struct StandaloneWebSearch {
        /// The model may send `literature_search_query`.
        bool literature_search = false;
        friend bool operator==(const StandaloneWebSearch&, const StandaloneWebSearch&) = default;
    };
    [[nodiscard]] virtual std::optional<StandaloneWebSearch> standalone_web_search() const {
        return std::nullopt;
    }
    /// Whether @p other writes every layer the way this framing does, so a
    /// prompt built with either is the same.
    [[nodiscard]] virtual bool same_as(const PromptFraming& other) const noexcept = 0;
};

/// Filo's own prompt: its doctrine and working rules, tailored by @p guidance
/// when given (find_model_guidance), and Filo's section headings.
class FiloPromptFraming final : public PromptFraming {
public:
    explicit FiloPromptFraming(const ModelGuidance* guidance = nullptr) noexcept
        : guidance_(guidance) {}

    [[nodiscard]] std::string runtime(std::string_view mode,
                                      const core::tools::ToolSelection& tools) const override;
    [[nodiscard]] std::string mode_rules(std::string_view mode) const override;
    [[nodiscard]] std::string workspace(const SessionContext& session_context) const override;
    [[nodiscard]] std::string steering(const SteeringLoadResult& loaded,
                                       std::string_view withheld_notice) const override;
    [[nodiscard]] std::string skills(
        const std::vector<std::filesystem::path>& workspace_roots) const override;
    [[nodiscard]] bool same_as(const PromptFraming& other) const noexcept override;

private:
    const ModelGuidance* guidance_;
};

/// The `[Workspace]` section every framing shares: the primary and additional
/// directories and how paths resolve. Empty without a primary directory.
[[nodiscard]] std::string render_workspace_paths(const SessionContext& session_context);

/// What a prompt in AUTO mode tells the model about Filo's AUTO controller.
inline constexpr std::string_view kAutoContractInstructions =
    "Let Filo's AUTO controller choose a proportional execution contract for each turn. "
    "Follow the generated AUTO contract exactly: keep simple work direct, decompose complex "
    "work, fan out independent read-only investigations, preserve repository state, and "
    "finish mutations with fresh verification evidence.";

} // namespace core::context
