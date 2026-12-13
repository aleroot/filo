#include "SettingsInput.hpp"

#include "core/config/ConfigManager.hpp"
#include "core/context/ContextWindowTracker.hpp"

#include <algorithm>
#include <format>

namespace tui {

std::string settings_scope_label(core::config::SettingsScope scope) {
    return scope == core::config::SettingsScope::User ? "User" : "Workspace";
}

std::string settings_save_failed(core::config::SettingsScope scope, std::string_view error) {
    return std::format("Could not save {} setting: {}", settings_scope_label(scope), error);
}

std::string settings_saved(core::config::SettingsScope scope,
                           std::string_view what,
                           const std::optional<std::string>& value) {
    return std::format("{} setting saved: {} -> {}", settings_scope_label(scope), what,
                       value.value_or("inherit"));
}

void SettingsRowCursor::clamp(std::size_t count) noexcept {
    selected_ = std::clamp(selected_, 0, std::max(0, static_cast<int>(count) - 1));
}

bool SettingsRowCursor::handle(const ftxui::Event& event, std::size_t count) {
    using ftxui::Event;
    const int rows = static_cast<int>(count);
    if (rows == 0) return false;
    if (event == Event::ArrowUp || event == Event::ArrowDown) {
        selected_ = (selected_ + (event == Event::ArrowUp ? rows - 1 : 1)) % rows;
        return true;
    }
    for (int n = 1; n <= std::min(rows, 9); ++n) {
        if (event == Event::Character(static_cast<char>('0' + n))) {
            selected_ = n - 1;
            return true;
        }
    }
    return false;
}

void SettingsTextEntry::begin() {
    active_ = true;
    text_.clear();
}

SettingsTextEntry::Outcome SettingsTextEntry::handle(const ftxui::Event& event) {
    if (!active_) return Outcome::Cancelled;
    if (event == ftxui::Event::Escape) {
        active_ = false;
        return Outcome::Cancelled;
    }
    if (event == ftxui::Event::Return) {
        active_ = false;
        return Outcome::Submitted;
    }
    if (event == ftxui::Event::Backspace) {
        // Drop one UTF-8 character: its continuation bytes, then its lead.
        while (!text_.empty() && (static_cast<unsigned char>(text_.back()) & 0xC0) == 0x80) {
            text_.pop_back();
        }
        if (!text_.empty()) text_.pop_back();
    } else if (event.is_character()) {
        text_ += event.character();
    }
    return Outcome::Editing;
}

const std::vector<std::string_view>& auto_compact_presets() {
    static const std::vector<std::string_view> presets{
        "auto", "25%", "40%", "50%", "60%", "90%", "0"};
    return presets;
}

std::string describe_auto_compact_setting(std::string_view value) {
    const auto canonical = core::config::normalize_auto_compact_setting(value);
    if (!canonical) return std::string(value);
    if (*canonical == "auto") {
        return std::format(
            "Default ({:.0f}% of window, or the provider's limit)",
            core::context::CompactionTriggerPolicy::kDefaultContextUsageRatio * 100.0);
    }
    if (*canonical == "0") return "Disabled";
    if (canonical->ends_with('%')) return std::format("{} of window", *canonical);
    const auto tokens = std::stoll(*canonical);
    if (tokens % 1'000'000 == 0) return std::format("{}M tokens", tokens / 1'000'000);
    if (tokens % 1'000 == 0) return std::format("{}k tokens", tokens / 1'000);
    return std::format("{} tokens", tokens);
}

SettingsCustomInput auto_compact_custom_input() {
    return SettingsCustomInput{
        .hint = "35%, 400k, 400000, auto or off",
        .parse = [](std::string_view text) {
            return core::config::normalize_auto_compact_setting(text);
        },
        .describe = [](std::string_view value) { return describe_auto_compact_setting(value); },
    };
}

const std::vector<std::string_view>& input_height_presets() {
    static const std::vector<std::string_view> presets{"25%", "40%", "50%", "60%", "75%", "90%"};
    return presets;
}

std::string describe_input_height_setting(std::string_view value) {
    const auto canonical = core::config::normalize_input_height_setting(value);
    if (!canonical) return std::string(value);
    const bool is_default = *canonical
        == std::format("{}%", core::config::kDefaultInputHeightPercent);
    return std::format("{} of terminal{}", *canonical, is_default ? " (Default)" : "");
}

SettingsCustomInput input_height_custom_input() {
    return SettingsCustomInput{
        .hint = std::format("70%, 35 or default; {}% to {}%",
                            core::config::kMinInputHeightPercent,
                            core::config::kMaxInputHeightPercent),
        .parse = [](std::string_view text) {
            return core::config::normalize_input_height_setting(text);
        },
        .describe = [](std::string_view value) { return describe_input_height_setting(value); },
    };
}

} // namespace tui
