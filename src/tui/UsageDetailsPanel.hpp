#pragma once

#include "core/llm/Models.hpp"
#include "core/llm/protocols/RateLimitInfo.hpp"
#include "UsageResetView.hpp"
#include <ftxui/dom/elements.hpp>
#include <cstdint>
#include <string>
#include <string_view>

namespace tui {

/**
 * @brief Formats a unix timestamp into human-readable reset countdown and local time.
 * @param resets_at Unix epoch timestamp in seconds.
 * @param now_seconds Current unix epoch timestamp (0 = use system_clock::now()).
 * @return Formatted string like "18:30:00 (in 2h 15m)" or empty if resets_at == 0.
 */
[[nodiscard]] std::string format_quota_reset_display(int64_t resets_at, int64_t now_seconds = 0);

/**
 * @brief Maps a short window identifier (e.g. "5h", "7d") to a descriptive title.
 */
[[nodiscard]] std::string human_window_title(std::string_view label);

/**
 * @brief Severity colour for a quota utilization ratio (0.0–1.0+):
 *        green below 50%, yellow from 50%, warning from 75%, red from 90%.
 */
[[nodiscard]] ftxui::Color quota_utilization_color(float utilization);

/**
 * @brief Renders the status-bar usage windows (e.g. " 5h:22% 7d:76%"), each
 *        window coloured by its own utilization, plus a red
 *        " · Rate limited" suffix when the provider is blocking requests.
 */
[[nodiscard]] ftxui::Element render_usage_window_status(
    const core::llm::protocols::RateLimitInfo& rate_limit_info);

/**
 * @brief Renders a visual quota progress bar with color coding.
 */
[[nodiscard]] ftxui::Element render_quota_progress_bar(float utilization, int width = 20);

/// The user-facing sentence for a reset claim's answer.
[[nodiscard]] std::string describe_reset_outcome(const core::llm::UsageResetOutcome& outcome);

/**
 * @brief Rows of the popover's banked-resets section: a disclosure heading
 *        (how many, the next expiry), the list of resets each with its "Use"
 *        button, the confirmation dialog and the last claim's answer. Empty
 *        when there is nothing to show. @p limits feeds the dialog's reminder
 *        of how used the current limits are; @p boxes, when given, receives
 *        where the clickable parts were drawn.
 */
[[nodiscard]] ftxui::Elements render_usage_resets_section(
    const UsageResetView& view, const core::llm::protocols::RateLimitInfo& limits,
    UsageResetHitboxes* boxes = nullptr);

/**
 * @brief Renders the complete usage details popover panel for active provider quotas and rate limits.
 * @param plan_credits Subscription credits the session consumed, for plans
 *                     that meter in credits rather than requests; 0 hides it.
 * @param resets The account's banked usage-limit resets; null or Hidden
 *               shows no section.
 * @param reset_boxes Receives where that section's buttons were drawn.
 */
[[nodiscard]] ftxui::Element render_usage_details_panel(
    const core::llm::protocols::RateLimitInfo& rate_limit_info,
    std::string_view active_provider_name,
    std::string_view active_model_name,
    std::string_view session_effort_value,
    bool is_subscription,
    const core::llm::TokenUsage& session_tokens,
    double session_cost_usd,
    int context_pct,
    double plan_credits = 0.0,
    const UsageResetView* resets = nullptr,
    UsageResetHitboxes* reset_boxes = nullptr);

} // namespace tui
