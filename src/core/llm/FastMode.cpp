#include "FastMode.hpp"

#include "../utils/AsciiUtils.hpp"

#include <format>

namespace core::llm {

std::optional<Speed> parse_speed(std::string_view value) noexcept {
    using core::utils::ascii::iequals;
    for (const auto fast : {"on", "fast", "true", "1"}) {
        if (iequals(value, fast)) return Speed::Fast;
    }
    for (const auto standard : {"off", "standard", "false", "0"}) {
        if (iequals(value, standard)) return Speed::Standard;
    }
    return std::nullopt;
}

std::string_view speed_setting_value(Speed speed) noexcept {
    return speed == Speed::Fast ? "on" : "off";
}

std::optional<Speed> speed_of_service_tier(std::string_view tier) noexcept {
    if (tier.empty()) return std::nullopt;
    using core::utils::ascii::iequals;
    return iequals(tier, "priority") || iequals(tier, "fast") ? Speed::Fast : Speed::Standard;
}

bool body_mentions(std::string_view body, std::initializer_list<std::string_view> terms) noexcept {
    for (const auto term : terms) {
        if (core::utils::ascii::icontains(body, term)) return true;
    }
    return false;
}

FastModeGate& FastModeGate::instance() {
    static FastModeGate gate;
    return gate;
}

std::string FastModeGate::key(std::string_view base_url, std::string_view model) {
    return std::format("{}\n{}", base_url, model);
}

FastModeGate::State FastModeGate::state(const std::string& key, Clock::time_point now) const {
    std::lock_guard lock(mutex_);
    const auto it = states_.find(key);
    if (it == states_.end()) return {};
    if (it->second.kind == State::Kind::Cooling && it->second.until <= now) return {};
    return it->second;
}

void FastModeGate::record(const std::string& key, const FastModeRejection& rejection,
                          Clock::time_point now) {
    std::lock_guard lock(mutex_);
    auto& state = states_[key];
    if (rejection.kind == FastModeRejection::Kind::Unavailable) {
        state = {.kind = State::Kind::Closed, .until = {}, .reason = rejection.reason};
        return;
    }
    // A refusal never shortens a wait, nor reopens what is closed.
    if (state.kind == State::Kind::Closed) return;
    const auto until = now + rejection.cooldown;
    if (state.kind == State::Kind::Cooling && state.until >= until) return;
    state = {.kind = State::Kind::Cooling, .until = until, .reason = rejection.reason};
}

void FastModeGate::reopen() {
    std::lock_guard lock(mutex_);
    states_.clear();
}

std::string gate_note(const FastModeGate::State& state, FastModeGate::Clock::time_point now) {
    if (state.kind != FastModeGate::State::Kind::Cooling) return state.reason;
    const auto left = std::chrono::ceil<std::chrono::seconds>(state.until - now).count();
    const auto wait = left >= 120 ? std::format("{}m", (left + 59) / 60) : std::format("{}s", left);
    return state.reason.empty() ? std::format("fast mode cooling down for {}", wait)
                                : std::format("{}; fast again in {}", state.reason, wait);
}

std::optional<std::string> speed_change_notice(std::optional<Speed> requested,
                                               const std::optional<SpeedOutcome>& previous,
                                               const SpeedOutcome& current) {
    if (requested != Speed::Fast) return std::nullopt;
    if (current.served == Speed::Standard) {
        if (previous && previous->served == Speed::Standard && previous->cause == current.cause) {
            return std::nullopt;
        }
        return current.note.empty()
            ? std::string("\n[↯ Fast mode: this response ran at standard speed]\n")
            : std::format("\n[↯ Fast mode: running at standard speed — {}]\n", current.note);
    }
    if (previous && previous->served == Speed::Standard) {
        return std::string("\n[↯ Fast mode: back to fast]\n");
    }
    return std::nullopt;
}

} // namespace core::llm
