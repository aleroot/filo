#pragma once

// When the tab of a fork the model started closes by itself.
//
// The model may start many forks, and each opens a tab. Once a fork has
// delivered and nobody has touched its tab for a while, the tab only crowds
// the bar: it closes, its conversation stays saved, and its parent is told
// where it went. A tab the user opened, looked at or wrote in is theirs and
// never closes on its own, and neither does a fork that still needs someone:
// one that is working, asking, halted without delivering, or reported itself
// blocked.
//
// Pure rules: MainApp gathers the facts of each tab and closes the threads.

#include <chrono>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace tui {

/// How long a finished fork's tab waits untouched when the setting is unset.
inline constexpr std::chrono::seconds kDefaultForkTabCloseDelay{180};
/// The longest wait the setting gives; a larger value means this.
inline constexpr std::chrono::seconds kMaxForkTabCloseDelay{std::chrono::days(30)};

/// The `fork_tab_auto_close` value that keeps every tab open.
inline constexpr std::string_view kForkTabAutoCloseOff = "off";

/// The delay the `fork_tab_auto_close` setting names: whole seconds, "off"
/// (or 0) for never, empty or unreadable for the default.
[[nodiscard]] std::optional<std::chrono::seconds> fork_tab_close_delay(std::string_view setting);

/// The setting's token for @p delay, as the settings panel shows it chosen.
[[nodiscard]] std::string fork_tab_close_token(std::optional<std::chrono::seconds> delay);

/// What decides whether a tab may close by itself.
struct ForkTabFacts {
    /// Filo opened the tab for a fork the model started, and the user has not
    /// taken it over since (switched to it, sent it a prompt).
    bool opened_by_model = false;
    /// The fork delivered its assignment as done.
    bool delivered_done = false;
    /// The tab is the one on screen.
    bool on_screen = false;
    /// It still holds something: a turn, queued prompts, a running shell, a
    /// question or approval, or a draft in its composer.
    bool busy = false;
    /// The later of its last activity and the last time it left the screen.
    std::chrono::system_clock::time_point quiet_since = {};
};

/// When the tab closes by itself after @p delay of quiet; nullopt while it
/// stays (not the model's, not done, on screen, busy, or no delay).
[[nodiscard]] std::optional<std::chrono::system_clock::time_point> fork_tab_closes_at(
    const ForkTabFacts& facts, std::optional<std::chrono::seconds> delay);

/// The share of the wait still ahead at @p now, from 1 (just finished) to 0
/// (closing), for the tab's draining marker.
[[nodiscard]] double fork_tab_time_left(std::chrono::system_clock::time_point closes_at,
                                        std::chrono::seconds delay,
                                        std::chrono::system_clock::time_point now);

/// The marker of a tab with @p left of its wait ahead: a dot that empties
/// as its time runs out.
[[nodiscard]] std::string_view fork_tab_closing_glyph(double left);

/// "3 min", "90 s", "1 h": a delay as the notice and the settings say it.
[[nodiscard]] std::string describe_fork_tab_delay(std::chrono::seconds delay);

/// The line a parent reads when the tabs of its forks @p titles closed
/// after @p delay untouched.
[[nodiscard]] std::string fork_tabs_closed_notice(const std::vector<std::string>& titles,
                                                  std::chrono::seconds delay);

} // namespace tui
