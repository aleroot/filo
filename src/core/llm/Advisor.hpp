#pragma once

#include <optional>
#include <string>
#include <string_view>

namespace core::llm {

/**
 * @brief An advisor: a second, usually stronger, model the executor consults
 * at its decision points.
 *
 * Two hosts can run one (AdvisorHost). A provider whose wire has the
 * capability runs it inside the executor's own turn: the request carries this
 * provider-neutral specification and the provider's adapter renders it, so
 * the core never learns how any vendor declares an advisor. Every other
 * provider gets an advisor Filo runs itself.
 */
struct AdvisorSpec {
    /// The advisor model, in the provider's own namespace.
    std::string model = {};
    /// Advisor calls per turn. Zero asks for the provider's default.
    int max_uses = 0;
    /// The advisor's output cap per call. Zero asks for the provider's default.
    int max_output_tokens = 0;
};

/// Who runs a conversation's advisor.
enum class AdvisorHost {
    /// The executor's provider, inside the executor's own turn (a server
    /// tool). Shares the executor's prompt cache; the provider decides which
    /// advisor may pair with which executor.
    Provider,
    /// Filo, as a tool the executor calls: any provider, any model. The
    /// advisor reads a briefing of the conversation and its advice is
    /// readable.
    Filo,
};

/// The advisor a conversation runs, and who runs it.
struct AdvisorBinding {
    AdvisorHost host = AdvisorHost::Provider;
    /// The provider a Filo-hosted advisor runs on, by its configured name.
    /// Empty: the executor's own provider. Always empty when the provider
    /// hosts the advisor.
    std::string provider = {};
    /// The advisor model, in its provider's namespace.
    std::string model = {};

    bool operator==(const AdvisorBinding&) const = default;

    /// The selection that names this advisor again: what `/advisor` accepts
    /// and what a delegated worker inherits.
    [[nodiscard]] std::string selection() const {
        return provider.empty() ? model : provider + "/" + model;
    }

    /// The advisor, for people: "opus" or "openai · gpt-6.2-sol".
    [[nodiscard]] std::string label() const {
        return provider.empty() ? model : provider + " · " + model;
    }

    /// Whether two declarations give the executor the same tools. Every
    /// Filo-hosted advisor is the same tool, whichever model answers it, so
    /// switching between them never edits the request's tool list.
    [[nodiscard]] static bool same_tools(const std::optional<AdvisorBinding>& a,
                                         const std::optional<AdvisorBinding>& b) {
        if (!a || !b) return a.has_value() == b.has_value();
        if (a->host != b->host) return false;
        return a->host == AdvisorHost::Filo || a->model == b->model;
    }
};

/// What one advisor consultation produced.
enum class AdvisorCallState {
    Pending,     ///< The provider started the consultation.
    Reviewed,    ///< The advisor returned guidance.
    Unavailable, ///< The consultation failed; `AdvisorEvent::error_code` says why.
    Refused,     ///< The provider declined to run the advisor at all.
};

[[nodiscard]] constexpr std::string_view to_string(AdvisorCallState state) noexcept {
    switch (state) {
        case AdvisorCallState::Pending: return "pending";
        case AdvisorCallState::Reviewed: return "reviewed";
        case AdvisorCallState::Unavailable: return "unavailable";
        case AdvisorCallState::Refused: return "refused";
    }
    return "unknown";
}

/// One consultation, as the provider reported it.
struct AdvisorEvent {
    AdvisorCallState state = AdvisorCallState::Pending;
    /// The advisor that ran, when the provider named it.
    std::string advisor_model = {};
    /// The provider's error code, set when the consultation failed.
    std::string error_code = {};
    /// The provider's own words about what happened, when it gave any. It is
    /// the reason a refusal or a failure carries: an account that cannot run
    /// an advisor says so here.
    std::string detail = {};
    /// False when the provider keeps the advice for itself: the executor
    /// still receives the guidance, but the client cannot read it.
    bool guidance_readable = false;
};

/// What a turn will do about an advisor.
struct AdvisorPlan {
    /// The advisor the turn runs, when one runs.
    std::optional<AdvisorBinding> binding;
    /// Why no advisor runs; empty when one does.
    std::string refusal;

    [[nodiscard]] bool has_advisor() const noexcept { return binding.has_value(); }
};

/// Normalizes an advisor selection the user typed: "off" and "none" ask for
/// no advisor, anything else names one ("model" or "provider/model"). Spaces
/// are dropped; the case is kept, since some providers' model ids depend on
/// it. Empty when no advisor is asked for.
[[nodiscard]] inline std::optional<std::string> parse_advisor_selection(
    std::string_view value) {
    std::string trimmed;
    trimmed.reserve(value.size());
    for (const char ch : value) {
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') continue;
        trimmed.push_back(ch);
    }
    std::string lowered = trimmed;
    for (char& ch : lowered) {
        if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
    }
    if (lowered.empty() || lowered == "off" || lowered == "none") return std::nullopt;
    return trimmed;
}

} // namespace core::llm
