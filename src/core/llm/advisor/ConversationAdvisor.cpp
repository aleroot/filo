#include "ConversationAdvisor.hpp"

#include "../AdvisorSupport.hpp"

#include <format>

namespace core::llm::advisor {

AdvisorPlan ConversationAdvisor::plan_turn(const AdvisorTurn& turn,
                                           std::string_view selection,
                                           std::span<const Message> conversation) {
    AdvisorPlan plan;
    std::lock_guard lock(mutex_);

    if (refused_) {
        plan.refusal = "The provider refused to run the advisor for this "
                       "conversation. It stays off until the conversation is "
                       "cleared or compacted.";
        return plan;
    }

    const auto requested = chain_.resolve(turn, selection);
    std::string note = requested.has_advisor() ? std::string{} : requested.refusal;

    if (requested.binding != declared_) {
        const auto support = turn.provider.advisor_support();
        const bool absorbs = AdvisorBinding::same_tools(requested.binding, declared_)
            || !support
            || support->absorbs_advisor_changes(turn.model, conversation);
        if (absorbs) {
            declared_ = requested.binding;
        } else {
            note = declared_
                ? std::format("This conversation keeps {} as its advisor. "
                              "Start a new conversation to change it.",
                              declared_->label())
                : "This conversation cannot change its advisor yet.";
        }
    }

    if (!declared_) {
        plan.refusal = std::move(note);
        return plan;
    }
    // A conversation keeps its advisor across turns, and the model a turn
    // runs on can change under it: the host that took it decides whether it
    // still runs. If not, it is not declared this turn, and the session keeps
    // asking for it.
    if (auto unavailable = chain_.unavailable_on(turn, *declared_); !unavailable.empty()) {
        plan.refusal = std::move(unavailable);
        return plan;
    }
    plan.binding = declared_;
    plan.refusal = std::move(note);
    return plan;
}

void ConversationAdvisor::provider_refused() {
    std::lock_guard lock(mutex_);
    refused_ = true;
    declared_.reset();
}

void ConversationAdvisor::reset() {
    std::lock_guard lock(mutex_);
    declared_.reset();
    refused_ = false;
    reported_.clear();
}

std::optional<AdvisorBinding> ConversationAdvisor::in_use() const {
    std::lock_guard lock(mutex_);
    return declared_;
}

bool ConversationAdvisor::first_report_of(std::string_view refusal) {
    std::lock_guard lock(mutex_);
    if (reported_ == refusal) return false;
    reported_ = std::string(refusal);
    return true;
}

} // namespace core::llm::advisor
