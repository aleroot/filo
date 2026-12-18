#include "ResponseInterrupts.hpp"

namespace core::llm {

void ResponseInterrupts::begin_request() {
    std::lock_guard lock(mutex_);
    in_flight_.clear();
    interrupted_.clear();
    outcome_ = protocols::InterruptOutcome::None;
}

void ResponseInterrupts::observe_response(std::string_view response_id) {
    if (response_id.empty()) return;
    std::lock_guard lock(mutex_);
    in_flight_ = response_id;
}

void ResponseInterrupts::observe_answer(std::string_view response_id,
                                        protocols::InterruptOutcome outcome) {
    std::lock_guard lock(mutex_);
    if (response_id.empty() || response_id == interrupted_) outcome_ = outcome;
}

std::optional<std::string> ResponseInterrupts::claim() {
    std::lock_guard lock(mutex_);
    if (in_flight_.empty() || in_flight_ == interrupted_) return std::nullopt;
    interrupted_ = in_flight_;
    return interrupted_;
}

protocols::InterruptOutcome ResponseInterrupts::outcome() const {
    std::lock_guard lock(mutex_);
    return outcome_;
}

} // namespace core::llm
