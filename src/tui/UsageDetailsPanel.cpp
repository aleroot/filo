#include "UsageDetailsPanel.hpp"

#include "TuiTheme.hpp"
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <ctime>
#include <format>
#include <utility>
#include <vector>

namespace tui {

namespace {

using namespace ftxui;

[[nodiscard]] std::string format_compact_number(int64_t count) {
    if (count < 1'000) return std::to_string(count);
    if (count < 1'000'000) {
        return std::format("{:.1f}k", static_cast<double>(count) / 1'000.0);
    }
    if (count < 1'000'000'000) {
        return std::format("{:.2f}M", static_cast<double>(count) / 1'000'000.0);
    }
    return std::format("{:.2f}B", static_cast<double>(count) / 1'000'000'000.0);
}

} // namespace

ftxui::Color quota_utilization_color(float utilization) {
    if (utilization >= 0.90f) return ftxui::Color::Red;
    if (utilization >= 0.75f) return ftxui::Color(ColorWarn);
    if (utilization >= 0.50f) return ftxui::Color::Yellow;
    return ftxui::Color::Green;
}

ftxui::Element render_usage_window_status(
    const core::llm::protocols::RateLimitInfo& rate_limit_info) {
    Elements items;
    for (const auto& w : rate_limit_info.usage_windows) {
        const std::string pct_str = std::format("{:.0f}", w.utilization * 100.0f);
        if (w.label == "overage" && pct_str == "0") {
            continue;
        }
        items.push_back(text(" "));
        items.push_back(text(std::format("{}:{}%", w.label, pct_str))
                        | ftxui::color(quota_utilization_color(w.utilization)));
    }
    if (rate_limit_info.is_rate_limited
        || rate_limit_info.unified_status == "rate_limited") {
        items.push_back(text(" · Rate limited") | ftxui::color(ftxui::Color::Red));
    }
    if (items.empty()) {
        return text("");
    }
    return hbox(std::move(items));
}

std::string format_quota_reset_display(int64_t resets_at, int64_t now_seconds) {
    if (resets_at <= 0) return {};
    if (now_seconds == 0) {
        now_seconds = std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
    }

    const int64_t diff = resets_at - now_seconds;
    std::string rel_str;
    if (diff <= 0) {
        rel_str = "resets now";
    } else if (diff < 60) {
        rel_str = std::format("in {}s", diff);
    } else if (diff < 3600) {
        const auto m = diff / 60;
        const auto s = diff % 60;
        rel_str = s > 0 ? std::format("in {}m {}s", m, s) : std::format("in {}m", m);
    } else if (diff < 86400) {
        const auto h = diff / 3600;
        const auto m = (diff % 3600) / 60;
        rel_str = m > 0 ? std::format("in {}h {}m", h, m) : std::format("in {}h", h);
    } else {
        const auto d = diff / 86400;
        const auto h = (diff % 86400) / 3600;
        rel_str = h > 0 ? std::format("in {}d {}h", d, h) : std::format("in {}d", d);
    }

    const auto tt = static_cast<std::time_t>(resets_at);
    std::tm tm{};
#if defined(_WIN32)
    localtime_s(&tm, &tt);
#else
    localtime_r(&tt, &tm);
#endif

    std::string abs_str;
    if (diff < 86400 && diff >= -3600) {
        abs_str = std::format("{:02d}:{:02d}:{:02d}", tm.tm_hour, tm.tm_min, tm.tm_sec);
    } else {
        abs_str = std::format("{:02d}-{:02d} {:02d}:{:02d}",
                              tm.tm_mon + 1, tm.tm_mday, tm.tm_hour, tm.tm_min);
    }

    return std::format("{} ({})", abs_str, rel_str);
}

std::string human_window_title(std::string_view label) {
    if (label == "5h") return "5-Hour Rolling Window";
    if (label == "7d") return "7-Day Subscription Window";
    if (label == "30d") return "30-Day Monthly Allowance";
    if (label == "4h") return "4-Hour Rolling Window";
    if (label == "oauth-apps" || label == "seven_day_oauth_apps") return "OAuth Applications Allowance (7d)";
    if (label == "opus" || label == "seven_day_opus") return "Claude Opus Allocation (7d)";
    if (label == "sonnet" || label == "seven_day_sonnet") return "Claude Sonnet Allocation (7d)";
    if (label == "overage") return "Extra Usage / Overage Allowance";
    if (label == "web") return "Web Search / Realtime Quota";
    return std::format("{} Window", label);
}

Element render_quota_progress_bar(float utilization, int width) {
    const float clamped = std::clamp(utilization, 0.0f, 1.5f);
    const int filled = std::clamp(static_cast<int>(clamped * static_cast<float>(width)), 0, width);
    const int empty = std::max(0, width - filled);

    std::string bar_filled;
    for (int i = 0; i < filled; ++i) bar_filled += "█";
    std::string bar_empty;
    for (int i = 0; i < empty; ++i) bar_empty += "░";

    return hbox({
        text("[") | ftxui::color(ColorTextMuted),
        text(std::move(bar_filled)) | ftxui::color(quota_utilization_color(utilization)),
        text(std::move(bar_empty)) | ftxui::color(ColorTextMuted),
        text("]") | ftxui::color(ColorTextMuted),
    });
}

std::string describe_reset_outcome(const core::llm::UsageResetOutcome& outcome) {
    using core::llm::UsageResetResult;
    const auto because = [&](std::string_view text) {
        return outcome.detail.empty() ? std::format("{}.", text)
                                      : std::format("{} ({}).", text, outcome.detail);
    };
    switch (outcome.result) {
        case UsageResetResult::Reset:
            return "Usage limits reset. The bars update with your next request.";
        case UsageResetResult::NothingToReset:
            return because("Nothing needed resetting, so no reset was spent");
        case UsageResetResult::NoCredit: return because("No reset is left on this account");
        case UsageResetResult::Cooldown:
            return outcome.retry_at > 0
                ? std::format("Resets are cooling down; try again at {}.",
                              format_quota_reset_display(outcome.retry_at))
                : because("Resets are cooling down");
        case UsageResetResult::Ineligible: return because("This account cannot use a reset now");
        case UsageResetResult::Refused: return because("The provider refused the reset");
        case UsageResetResult::Failed: break;
    }
    return because("No answer from the provider; the reset may or may not have been used");
}

namespace {

std::string reset_title(const core::llm::UsageResetOffer& offer) {
    std::string title = offer.label.empty() ? std::string("Usage-limit reset") : offer.label;
    if (offer.count > 1) title += std::format(" ×{}", offer.count);
    return title;
}

/// "refills 5h · expires 02-01 08:00 (in 3d)", for a list row.
std::string reset_facts(const core::llm::UsageResetOffer& offer) {
    std::string facts;
    const auto add = [&](std::string fact) {
        facts += facts.empty() ? std::move(fact) : " · " + std::move(fact);
    };
    if (!offer.clears.empty()) add("refills " + offer.clears);
    if (offer.expires_at > 0) add("expires " + format_quota_reset_display(offer.expires_at));
    return facts;
}

/// @p element, recording where it is drawn into @p box when one is given.
Element tracked(Element element, ftxui::Box* box) {
    return box != nullptr ? element | ftxui::reflect(*box) : element;
}

Element reset_button(std::string_view label, bool focused, ftxui::Box* box) {
    auto button = text(std::format("[ {} ]", label)) | ftxui::bold;
    button = focused ? button | ftxui::inverted | ftxui::color(ColorYellowBright)
                     : button | ftxui::color(ColorYellowBright);
    return tracked(std::move(button), box);
}

Element reset_hint(std::string_view label) {
    return text(std::string(label)) | ftxui::color(ColorTextMuted) | ftxui::dim;
}

/// The dialog that asks before a reset is spent, and shows the claim while
/// it is in flight.
Element render_reset_dialog(const UsageResetView& view,
                            const core::llm::protocols::RateLimitInfo& limits,
                            UsageResetHitboxes* boxes) {
    const bool sending = view.phase == UsageResetView::Phase::Redeeming;
    const auto& offer = view.pending;
    Elements body;
    body.push_back(text(reset_title(offer)) | ftxui::bold | ftxui::color(ColorText));
    std::string facts = reset_facts(offer);
    if (!facts.empty()) {
        facts[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(facts[0])));
        body.push_back(text(facts) | ftxui::color(ColorTextSecondary));
    }
    // A reset spent on near-empty limits is mostly wasted.
    if (!limits.usage_windows.empty()) {
        const float used = limits.max_window_utilization();
        body.push_back(text(std::format("Your most-used limit is at {:.0f}% now.", used * 100.0f))
                       | ftxui::color(quota_utilization_color(used)));
    }
    if (offer.claimable && !offer.note.empty()) {
        body.push_back(paragraph(offer.note) | ftxui::color(ColorWarn));
    }
    body.push_back(view.retry_pending
        ? paragraph("The last claim got no answer. This sends the same claim again, "
                    "so it cannot spend a second reset.") | ftxui::color(ColorTextSecondary)
        : text("A used reset cannot be given back.") | ftxui::color(ColorTextSecondary));
    if (sending) {
        body.push_back(text("Using the reset…") | ftxui::bold | ftxui::color(ColorYellowBright));
    } else {
        body.push_back(hbox({
            reset_button(view.retry_pending ? "Retry" : "Use reset", view.confirm_focused,
                         boxes ? &boxes->confirm : nullptr),
            text("  "),
            reset_button("Cancel", !view.confirm_focused, boxes ? &boxes->cancel : nullptr),
            filler(),
            reset_hint("   y use · n cancel"),
        }));
    }
    const std::string title = view.retry_pending ? " Retry the unanswered claim? "
                                                 : " Use this reset? ";
    return hbox({
        text("    "),
        window(text(title) | ftxui::bold | ftxui::color(ColorWarn),
               hbox({text(" "), vbox(std::move(body)) | ftxui::flex, text(" ")}))
            | ftxui::size(ftxui::WIDTH, ftxui::LESS_THAN, 72),
    });
}

} // namespace

Elements render_usage_resets_section(const UsageResetView& view,
                                     const core::llm::protocols::RateLimitInfo& limits,
                                     UsageResetHitboxes* boxes) {
    using Phase = UsageResetView::Phase;
    if (boxes != nullptr) {
        *boxes = {};
        boxes->rows.assign(view.offers.size(), UsageResetHitboxes::kUndrawn);
        boxes->use.assign(view.offers.size(), UsageResetHitboxes::kUndrawn);
    }
    // A dialog stays on screen until answered, even if a re-read emptied the list.
    const bool dialog = view.phase == Phase::Confirming || view.phase == Phase::Redeeming;
    if (view.phase == Phase::Hidden || view.phase == Phase::Loading
        || (view.offers.empty() && !view.outcome && !view.retry_pending && !dialog)) {
        return {};
    }
    const bool listed = view.expanded && !dialog && !view.offers.empty();

    Elements rows;
    // ── The disclosure heading: how many, and the next to expire ──
    const auto totals = usage_reset_totals(view.offers);
    std::string summary = totals.held == 1 ? "1 available" : std::format("{} available", totals.held);
    if (totals.claimable < totals.held) summary += std::format(" · {} usable now", totals.claimable);
    if (totals.next_expiry > 0 && !listed) {
        summary += " · next expires " + format_quota_reset_display(totals.next_expiry);
    }
    const bool toggles = !view.offers.empty() && !dialog;
    Elements heading{
        text(view.offers.empty() ? "  " : (listed ? "  ▾ " : "  ▸ ")) | ftxui::color(ColorYellowBright),
        text("Usage-Limit Resets: ") | ftxui::bold | ftxui::color(ColorYellowDark),
        text(view.offers.empty() ? std::string("none left") : summary) | ftxui::color(ColorText),
    };
    if (view.refreshing) heading.push_back(reset_hint(" · refreshing…"));
    heading.push_back(filler());
    if (toggles) heading.push_back(reset_hint(listed ? "r hide  " : "r show  "));
    rows.push_back(tracked(hbox(std::move(heading)),
                           boxes != nullptr && toggles ? &boxes->heading : nullptr));

    // ── An unanswered claim: only its retry is offered ──
    if (view.retry_pending && view.phase == Phase::Ready) {
        const std::string claim = view.retry_label.empty()
            ? std::string("The last claim")
            : std::format("The last claim ({})", view.retry_label);
        rows.push_back(hbox({
            text("    ⚠ " + claim + " got no answer; it may have gone through. ")
                | ftxui::color(ColorWarn),
            filler(),
            reset_button("Retry", false, boxes ? &boxes->retry : nullptr),
            text("  "),
        }));
    }

    // ── The list: every reset, each with its own button ──
    if (listed) {
        const std::size_t count = view.offers.size();
        const std::size_t first = count <= kUsageResetVisibleRows
            ? 0
            : std::min(view.selected >= kUsageResetVisibleRows / 2
                           ? view.selected - kUsageResetVisibleRows / 2 : 0,
                       count - kUsageResetVisibleRows);
        const std::size_t last = std::min(count, first + kUsageResetVisibleRows);
        if (first > 0) rows.push_back(reset_hint(std::format("      ↑ {} more", first)));
        for (std::size_t i = first; i < last; ++i) {
            const auto& offer = view.offers[i];
            const bool selected = i == view.selected;
            auto title = text(reset_title(offer)) | ftxui::color(ColorText);
            Elements row{
                text(selected ? "    ❯ " : "      ") | ftxui::color(ColorYellowBright),
                selected ? title | ftxui::bold : title,
            };
            if (const auto facts = reset_facts(offer); !facts.empty()) {
                row.push_back(text(" · " + facts) | ftxui::color(ColorTextSecondary));
            }
            if (!offer.claimable) {
                row.push_back(text(" · not usable now"
                                   + (offer.note.empty() ? std::string{} : ": " + offer.note))
                              | ftxui::color(ColorTextSecondary) | ftxui::dim);
            }
            row.push_back(filler());
            if (offer.claimable && !view.retry_pending) {
                row.push_back(reset_button("Use", selected, boxes ? &boxes->use[i] : nullptr));
            }
            row.push_back(text("  "));
            auto line = hbox(std::move(row));
            rows.push_back(tracked(std::move(line), boxes ? &boxes->rows[i] : nullptr));
        }
        if (last < count) rows.push_back(reset_hint(std::format("      ↓ {} more", count - last)));
        if (!view.retry_pending) {
            rows.push_back(reset_hint("      ↑↓ choose · Enter or click Use to spend one"));
        }
    }

    if (dialog) rows.push_back(render_reset_dialog(view, limits, boxes));

    if (view.outcome && view.phase == Phase::Ready) {
        const bool ok = view.outcome->result == core::llm::UsageResetResult::Reset;
        rows.push_back(text("    " + describe_reset_outcome(*view.outcome))
                       | ftxui::color(ok ? ftxui::Color(ftxui::Color::Green)
                                         : ftxui::Color(ColorWarn)));
    }
    rows.push_back(text(""));
    return rows;
}

Element render_usage_details_panel(
    const core::llm::protocols::RateLimitInfo& rate_limit_info,
    std::string_view active_provider_name,
    std::string_view active_model_name,
    std::string_view session_effort_value,
    bool is_subscription,
    const core::llm::TokenUsage& session_tokens,
    double session_cost_usd,
    int context_pct,
    double plan_credits,
    const UsageResetView* resets,
    UsageResetHitboxes* reset_boxes) {
    Elements rows;

    // ── Header & Active Model Badge ──────────────────────────────────────────
    std::string tier_label = is_subscription ? "Subscription (OAuth / Plan)" : "API Key / Metered";
    if (!rate_limit_info.subscription.tier_label.empty()) {
        tier_label = rate_limit_info.subscription.tier_label;
    }
    if (!rate_limit_info.unified_status.empty()) {
        tier_label += " · " + rate_limit_info.unified_status;
    }

    std::string model_str = active_model_name.empty() ? "<default>" : std::string(active_model_name);
    if (!session_effort_value.empty() && session_effort_value != "auto") {
        model_str += std::format(" ({})", session_effort_value);
    }

    rows.push_back(hbox({
        text("  Provider: ") | ftxui::color(ColorTextSecondary),
        text(std::string(active_provider_name)) | ftxui::bold | ftxui::color(ColorYellowBright),
        text("   Model: ") | ftxui::color(ColorTextSecondary),
        text(std::move(model_str)) | ftxui::bold | ftxui::color(ColorText),
        text("   Tier: ") | ftxui::color(ColorTextSecondary),
        text(std::move(tier_label)) | ftxui::color(ColorTextSecondary) | ftxui::dim,
    }));
    rows.push_back(text(""));

    // ── Subscription Usage Windows ───────────────────────────────────────────
    if (!rate_limit_info.usage_windows.empty()) {
        rows.push_back(text("  Subscription Utilization & Limits:") | ftxui::bold | ftxui::color(ColorYellowDark));

        for (const auto& w : rate_limit_info.usage_windows) {
            const float pct = w.utilization * 100.0f;
            const float remaining_pct = std::max(0.0f, 100.0f - pct);
            const ftxui::Color col = quota_utilization_color(w.utilization);
            const std::string title = human_window_title(w.label);

            const bool is_governing = (!rate_limit_info.unified_representative_claim.empty()
                && (rate_limit_info.unified_representative_claim == w.label
                    || (w.label == "5h" && rate_limit_info.unified_representative_claim == "five_hour")
                    || (w.label == "7d" && rate_limit_info.unified_representative_claim == "seven_day")));

            std::string pct_label = std::format("{:.0f}% used", pct);
            if (pct <= 100.0f) {
                pct_label += std::format(" ({:.0f}% left)", remaining_pct);
            } else {
                pct_label += " (quota exceeded)";
            }

            Elements window_items;
            window_items.push_back(text("    • ") | ftxui::color(ColorTextMuted));
            window_items.push_back(text(title + ": ") | ftxui::bold | ftxui::color(ColorText));
            window_items.push_back(render_quota_progress_bar(w.utilization, 16));
            window_items.push_back(text(" " + pct_label + " ") | ftxui::bold | ftxui::color(col));

            if (is_governing) {
                window_items.push_back(text(" ★ Governing ") | ftxui::bgcolor(FillYellowDark) | ftxui::color(ftxui::Color::Black));
            }

            rows.push_back(hbox(std::move(window_items)));

            // Reset time display
            if (w.resets_at > 0) {
                const std::string reset_str = format_quota_reset_display(w.resets_at);
                if (!reset_str.empty()) {
                    rows.push_back(hbox({
                        text("      ⏳ Resets at: ") | ftxui::color(ColorTextSecondary) | ftxui::dim,
                        text(reset_str) | ftxui::color(ColorYellowBright),
                    }));
                }
            } else {
                rows.push_back(hbox({
                    text("      ⏳ Reset time: ") | ftxui::color(ColorTextSecondary) | ftxui::dim,
                    text("not reported by provider") | ftxui::color(ColorTextSecondary) | ftxui::dim,
                }));
            }
        }
        rows.push_back(text(""));
    }

    if (resets != nullptr) {
        for (auto& row : render_usage_resets_section(*resets, rate_limit_info, reset_boxes)) {
            rows.push_back(std::move(row));
        }
    }

    // ── Subscription End Date (only when the provider API reports it) ───────
    if (rate_limit_info.subscription_ends_at > 0) {
        const std::string sub_end_str =
            format_quota_reset_display(rate_limit_info.subscription_ends_at);
        if (!sub_end_str.empty()) {
            rows.push_back(hbox({
                text("  🗓 Subscription period ends: ")
                    | ftxui::color(ColorTextSecondary),
                text(sub_end_str) | ftxui::bold | ftxui::color(ColorYellowBright),
            }));
            rows.push_back(text(""));
        }
    }

    if (rate_limit_info.subscription.supplemental_credits.has_value()) {
        const auto& credits = *rate_limit_info.subscription.supplemental_credits;
        std::string credits_text = "  Extra Credits: ";
        if (credits.unlimited) {
            credits_text += "unlimited";
        } else if (!credits.balance.empty()) {
            credits_text += credits.balance;
        } else {
            credits_text += credits.available ? "available" : "none available";
        }
        rows.push_back(text(std::move(credits_text))
                       | ftxui::color(credits.available
                           || credits.unlimited
                               ? ftxui::Color::Green
                               : ftxui::Color(ColorWarn)));
    }
    if (!rate_limit_info.subscription.notice.empty()) {
        rows.push_back(text("  " + rate_limit_info.subscription.notice)
                       | ftxui::color(ColorYellowBright));
    }
    if (rate_limit_info.subscription.supplemental_credits.has_value()
        || !rate_limit_info.subscription.notice.empty()) {
        rows.push_back(text(""));
    }

    // ── Request & Token Limits (RPM / TPM) ───────────────────────────────────
    if (rate_limit_info.requests_limit > 0 || rate_limit_info.tokens_limit > 0
        || rate_limit_info.requests_remaining > 0 || rate_limit_info.tokens_remaining > 0
        || rate_limit_info.is_rate_limited) {
        rows.push_back(text("  API Rate Limits & Thresholds:") | ftxui::bold | ftxui::color(ColorYellowDark));

        if (rate_limit_info.requests_limit > 0 || rate_limit_info.requests_remaining > 0) {
            std::string req_text = std::format("    • Requests: {} / {} remaining",
                                               format_compact_number(rate_limit_info.requests_remaining),
                                               format_compact_number(rate_limit_info.requests_limit));
            if (rate_limit_info.requests_reset > 0) {
                req_text += "   ⏳ Resets: " + format_quota_reset_display(rate_limit_info.requests_reset);
            }
            rows.push_back(text(std::move(req_text)) | ftxui::color(ColorText));
        }

        if (rate_limit_info.tokens_limit > 0 || rate_limit_info.tokens_remaining > 0) {
            std::string tok_text = std::format("    • Tokens:   {} / {} remaining",
                                               format_compact_number(rate_limit_info.tokens_remaining),
                                               format_compact_number(rate_limit_info.tokens_limit));
            if (rate_limit_info.tokens_reset > 0) {
                tok_text += "   ⏳ Resets: " + format_quota_reset_display(rate_limit_info.tokens_reset);
            }
            rows.push_back(text(std::move(tok_text)) | ftxui::color(ColorText));
        }

        if (rate_limit_info.is_rate_limited) {
            std::string block_msg = "    ⛔ Provider Rate Limited (429)";
            if (!rate_limit_info.subscription.limit_reached_reason.empty()) {
                block_msg += " · " + rate_limit_info.subscription.limit_reached_reason;
            }
            if (rate_limit_info.retry_after > 0) {
                block_msg += std::format(" · Retry allowed in {}s", rate_limit_info.retry_after);
            }
            rows.push_back(text(std::move(block_msg)) | ftxui::bold | ftxui::color(ftxui::Color::Red));
        }

        rows.push_back(text(""));
    }

    // ── Session Metrics & Context Window ─────────────────────────────────────
    rows.push_back(text("  Session Consumption:") | ftxui::bold | ftxui::color(ColorYellowDark));
    {
        Elements session_items;
        session_items.push_back(text("    • Total Tokens: ") | ftxui::color(ColorTextSecondary));
        session_items.push_back(text(format_compact_number(session_tokens.total_tokens)) | ftxui::bold | ftxui::color(ColorText));
        session_items.push_back(text(std::format(" ({} prompt, {} completion)",
                                                 format_compact_number(session_tokens.prompt_tokens),
                                                 format_compact_number(session_tokens.completion_tokens)))
                                | ftxui::color(ColorTextSecondary) | ftxui::dim);

        if (session_tokens.cached_prompt_tokens > 0) {
            session_items.push_back(text(std::format(" · {} cached", format_compact_number(session_tokens.cached_prompt_tokens)))
                                    | ftxui::color(ftxui::Color::Green));
        }
        if (session_tokens.reasoning_tokens > 0) {
            session_items.push_back(text(std::format(" · {} reasoning", format_compact_number(session_tokens.reasoning_tokens)))
                                    | ftxui::color(ColorYellowDark));
        }
        rows.push_back(hbox(std::move(session_items)));
    }

    if (!is_subscription && session_cost_usd > 0.0) {
        rows.push_back(hbox({
            text("    • Estimated Cost: ") | ftxui::color(ColorTextSecondary),
            text(std::format("${:.4f} USD", session_cost_usd)) | ftxui::bold | ftxui::color(ftxui::Color::Green),
        }));
    }

    if (plan_credits > 0.0) {
        rows.push_back(hbox({
            text("    • Plan Credits Used (est.): ") | ftxui::color(ColorTextSecondary),
            text(format_compact_number(std::llround(plan_credits))) | ftxui::bold | ftxui::color(ftxui::Color::Green),
        }));
    }

    if (context_pct >= 0) {
        const ftxui::Color ctx_col = context_pct < 25
            ? ftxui::Color(ftxui::Color::Red)
            : (context_pct < 50 ? ftxui::Color(ColorWarn) : ftxui::Color(ftxui::Color::Green));
        rows.push_back(hbox({
            text("    • Context Window: ") | ftxui::color(ColorTextSecondary),
            text(std::format("{}% remaining", context_pct)) | ftxui::bold | ftxui::color(ctx_col),
        }));
    }

    // ── Overage Status if available ──────────────────────────────────────────
    if (!rate_limit_info.unified_overage_status.empty() && rate_limit_info.unified_overage_status != "allowed") {
        std::string overage_msg = std::format("  Overage State: {}", rate_limit_info.unified_overage_status);
        if (rate_limit_info.unified_overage_reset > 0) {
            overage_msg += " · Resets: " + format_quota_reset_display(rate_limit_info.unified_overage_reset);
        }
        rows.push_back(text(""));
        rows.push_back(text(std::move(overage_msg)) | ftxui::color(ftxui::Color(ColorWarn)));
    }

    // ── Footer Dismiss Hint ──────────────────────────────────────────────────
    rows.push_back(text(""));
    rows.push_back(
        text("  Esc, q, or click status bar to close")
        | ftxui::color(ColorTextMuted)
        | ftxui::dim);

    return UiWindow(
        text(" 📊 Provider Usage & Rate Limits ") | ftxui::color(ColorYellowBright) | ftxui::bold,
        vbox(std::move(rows)) | xflex);
}

} // namespace tui
