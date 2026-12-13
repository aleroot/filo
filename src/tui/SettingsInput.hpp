#pragma once

#include "core/config/ConfigManager.hpp"

#include <ftxui/component/event.hpp>

#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace tui {

/// "User" or "Workspace", as /settings names a scope.
[[nodiscard]] std::string settings_scope_label(core::config::SettingsScope scope);

/// Said when Backspace clears a row this scope does not set.
inline constexpr std::string_view kAlreadyInheritingNotice =
    "This scope is already inheriting the effective value.";

/// Said when E asks to type a value for a row that only takes its choices.
inline constexpr std::string_view kListedValuesOnlyNotice =
    "This setting only takes the listed values.";

/// "Could not save User setting: <error>".
[[nodiscard]] std::string settings_save_failed(core::config::SettingsScope scope,
                                               std::string_view error);

/// "User setting saved: <what> -> <value>", `inherit` when the scope's value
/// was cleared.
[[nodiscard]] std::string settings_saved(core::config::SettingsScope scope,
                                         std::string_view what,
                                         const std::optional<std::string>& value);

/// The selected row of a /settings page: Up/Down wrap around, 1-9 jump.
class SettingsRowCursor {
public:
    [[nodiscard]] int selected() const noexcept { return selected_; }
    void reset() noexcept { selected_ = 0; }
    /// Keeps the selection on a row after the page's rows changed.
    void clamp(std::size_t count) noexcept;
    /// Moves the selection for Up, Down or a digit; false for any other event.
    bool handle(const ftxui::Event& event, std::size_t count);

private:
    int selected_ = 0;
};

/// A /settings value that can also be typed, not only picked from the choices.
struct SettingsCustomInput {
    /// Example input, shown while typing and when the text is refused.
    std::string hint;
    /// The value to save for the typed text, or nullopt when it is not valid.
    std::function<std::optional<std::string>(std::string_view)> parse;
    /// Label for a stored value that is not one of the choices.
    std::function<std::string(std::string_view)> describe;
};

/// The line a /settings row is typed into. While active it owns every key
/// until Enter submits or Esc cancels.
class SettingsTextEntry {
public:
    enum class Outcome { Editing, Submitted, Cancelled };

    void begin();
    void cancel() noexcept { active_ = false; }
    [[nodiscard]] bool active() const noexcept { return active_; }
    /// The text typed so far; after Submitted, the submitted text.
    [[nodiscard]] const std::string& text() const noexcept { return text_; }

    Outcome handle(const ftxui::Event& event);

private:
    bool active_ = false;
    std::string text_;
};

/// The auto-compaction presets /settings cycles through, as stored values.
[[nodiscard]] const std::vector<std::string_view>& auto_compact_presets();

/// How /settings shows a stored auto-compaction value ("40% of window",
/// "400k tokens", ...). A value the setting does not accept is shown as is.
[[nodiscard]] std::string describe_auto_compact_setting(std::string_view value);

/// Typing a custom auto-compaction share or token count.
[[nodiscard]] SettingsCustomInput auto_compact_custom_input();

/// The prompt-height presets /settings cycles through, as stored values.
[[nodiscard]] const std::vector<std::string_view>& input_height_presets();

/// How /settings shows a stored `ui_input_height` value ("50% of terminal
/// (Default)"). A value the setting does not accept is shown as is.
[[nodiscard]] std::string describe_input_height_setting(std::string_view value);

/// Typing a custom prompt-height share.
[[nodiscard]] SettingsCustomInput input_height_custom_input();

} // namespace tui
