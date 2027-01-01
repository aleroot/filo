#pragma once

#include <cstddef>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace core::config {

struct AppConfig;
struct SubagentConfig;

/// One model a subagent may run on. An empty provider is the conversation's;
/// an empty model is the conversation's model on the conversation's provider,
/// else that provider's configured `model`.
struct ModelChoice {
    std::string provider = {};
    std::string model = {};
    /// Canonical as parse_effort_selection returns it; unset = the default of
    /// whoever runs the subagent.
    std::optional<std::string> reasoning_effort = {};
};

/// `subagents.<name>.avoid_conversation`: which of the conversation's own
/// models the subagent should run on only when nothing else can, so it
/// brings another model's view (a reviewer that did not write the code).
enum class AvoidConversation {
    None,     ///< No preference.
    Model,    ///< Not the conversation's provider and model.
    Provider, ///< Nothing on the conversation's provider.
};

[[nodiscard]] std::optional<AvoidConversation> parse_avoid_conversation(std::string_view value) noexcept;
[[nodiscard]] std::string_view to_string(AvoidConversation avoid) noexcept;

/// At most this many `alternatives` per subagent: each one the chain walks
/// costs at least one failed request first.
inline constexpr std::size_t kMaxModelAlternatives = 3;

/// What a subagent asks to run on: its own choice, then its alternatives in
/// order.
struct ModelPreference {
    ModelChoice primary = {};
    std::vector<ModelChoice> alternatives = {};
    AvoidConversation avoid = AvoidConversation::None;
};

/// The preference `subagents.<name>` configures; empty when it is absent.
[[nodiscard]] ModelPreference model_preference(const SubagentConfig& subagent);
[[nodiscard]] ModelPreference model_preference(const AppConfig& config, std::string_view name);

/// The conversation the subagent works for. Empty when there is none.
struct ConversationModel {
    std::string_view provider = {};
    std::string_view model = {};
};

struct ModelCandidate {
    std::string provider;
    std::string model;
    /// Why this configured choice names no model to run on; empty when it
    /// does. Kept in place so whoever walks the chain can say why it moved on.
    std::string problem = {};
    /// The choice's own effort, else the primary's; unset for the
    /// conversation's model appended as the last resort.
    std::optional<std::string> reasoning_effort = {};
    /// The conversation's own provider and model.
    bool conversation = false;
    /// Matches `avoid_conversation`: tried only after every other choice.
    bool avoided = false;

    [[nodiscard]] bool usable() const noexcept { return problem.empty(); }
    [[nodiscard]] std::string label() const;  // "provider · model"
};

/// The models to try, in order. The first usable one is the one to run on;
/// each later one takes over when the one before cannot serve the work. The
/// conversation's model always closes the chain when there is a
/// conversation, unless an earlier entry already is it.
struct ModelChain {
    std::vector<ModelCandidate> candidates;

    /// The first usable candidate; null when there is none.
    [[nodiscard]] const ModelCandidate* first_usable() const noexcept;
    /// Runs every candidate at @p effort, when it is set.
    void set_effort(const std::optional<std::string>& effort);
    /// Every problem, one sentence each, joined by spaces.
    [[nodiscard]] std::string problems() const;
};

/// Why a usable candidate cannot serve right now (its provider is cooling
/// down after a rate limit, say), or empty when it can. Supplied by the
/// caller, so the chain stays free of provider state.
using CandidateCheck = std::function<std::string(const ModelCandidate&)>;

/// Reads only `config.providers` for a provider's configured model, and
/// @p unavailable for every usable candidate but the conversation's own,
/// which is demonstrably working: what it names becomes that candidate's
/// problem. @p name only words the problems.
[[nodiscard]] ModelChain resolve_model_chain(const AppConfig& config,
                                             std::string_view name,
                                             const ModelPreference& preference,
                                             ConversationModel conversation,
                                             const CandidateCheck& unavailable = {});

/// "provider · model", with the parts a choice leaves to the conversation
/// spelled out; for settings and tool descriptions.
[[nodiscard]] std::string describe(const ModelChoice& choice);

/// What a preference adds to its own choice, e.g. "then minimax ·
/// MiniMax-M3.1-Flash; avoids the conversation's provider"; empty when it
/// adds nothing.
[[nodiscard]] std::string describe_fallbacks(const ModelPreference& preference);

} // namespace core::config
