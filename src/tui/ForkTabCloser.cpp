#include "ForkTabCloser.hpp"

#include <algorithm>
#include <charconv>
#include <format>

namespace tui {

std::optional<std::chrono::seconds> fork_tab_close_delay(std::string_view setting) {
    if (setting == kForkTabAutoCloseOff) return std::nullopt;
    long long seconds = 0;
    const auto* end = setting.data() + setting.size();
    const auto [last, error] = std::from_chars(setting.data(), end, seconds);
    if (setting.empty() || error != std::errc{} || last != end || seconds < 0) {
        return kDefaultForkTabCloseDelay;
    }
    if (seconds == 0) return std::nullopt;
    // Far beyond any wait worth having, and small enough that adding it to a
    // clock reading cannot overflow.
    return std::chrono::seconds(std::min<long long>(seconds, kMaxForkTabCloseDelay.count()));
}

std::string fork_tab_close_token(std::optional<std::chrono::seconds> delay) {
    return delay ? std::to_string(delay->count()) : std::string(kForkTabAutoCloseOff);
}

std::optional<std::chrono::system_clock::time_point> fork_tab_closes_at(
    const ForkTabFacts& facts, std::optional<std::chrono::seconds> delay) {
    if (!delay || !facts.opened_by_model || !facts.delivered_done || facts.on_screen
        || facts.busy) {
        return std::nullopt;
    }
    return facts.quiet_since + *delay;
}

double fork_tab_time_left(std::chrono::system_clock::time_point closes_at,
                          std::chrono::seconds delay,
                          std::chrono::system_clock::time_point now) {
    if (delay.count() <= 0) return 0.0;
    const std::chrono::duration<double> ahead = closes_at - now;
    return std::clamp(ahead.count() / static_cast<double>(delay.count()), 0.0, 1.0);
}

std::string_view fork_tab_closing_glyph(double left) {
    if (left > 0.75) return "●";
    if (left > 0.5) return "◕";
    if (left > 0.25) return "◑";
    if (left > 0.0) return "◔";
    return "○";
}

std::string describe_fork_tab_delay(std::chrono::seconds delay) {
    const auto seconds = delay.count();
    if (seconds >= 3600 && seconds % 3600 == 0) return std::format("{} h", seconds / 3600);
    if (seconds >= 60 && seconds % 60 == 0) return std::format("{} min", seconds / 60);
    return std::format("{} s", seconds);
}

std::string fork_tabs_closed_notice(const std::vector<std::string>& titles,
                                    std::chrono::seconds delay) {
    std::string names;
    for (std::size_t i = 0; i < titles.size(); ++i) {
        if (i > 0) names += i + 1 == titles.size() ? " and " : ", ";
        names += std::format("“{}”", titles[i]);
    }
    const bool one = titles.size() == 1;
    return std::format(
        "\nℹ  Closed the {} of {} {}: {} delivered and sat untouched for {}. {} saved; "
        "/resume reopens {}.\n",
        one ? "tab" : "tabs", one ? "fork" : "forks", names, one ? "it" : "they",
        describe_fork_tab_delay(delay), one ? "Its conversation is" : "Their conversations are",
        one ? "it" : "them");
}

} // namespace tui
