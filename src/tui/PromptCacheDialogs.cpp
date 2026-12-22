#include "PromptCacheDialogs.hpp"

#include "ActivityTimer.hpp"
#include "core/budget/TokenUsageFormatters.hpp"

#include <cmath>
#include <format>
#include <locale>

namespace tui::prompt_cache {

namespace {

[[nodiscard]] std::string tokens(std::int64_t count) {
    return core::budget::formatters::CompactTokenCountFormatter{}.format(count);
}

[[nodiscard]] std::string duration(std::chrono::seconds value) {
    return format_elapsed_compact(value, ElapsedFormat::humanized);
}

/// Only a documented lifetime is stated as fact; an estimated or observed
/// one is what the cache usually does, not what it promises.
[[nodiscard]] bool documented(const core::llm::PromptCacheProfile& profile) {
    return profile.basis == core::llm::PromptCacheBasis::Documented;
}

/// @p value as stated for @p profile: exact when documented, approximate
/// otherwise.
[[nodiscard]] std::string duration(const core::llm::PromptCacheProfile& profile,
                                   std::chrono::seconds value) {
    return documented(profile) ? duration(value) : std::format("about {}", duration(value));
}

[[nodiscard]] std::string lifetime(const core::llm::PromptCacheProfile& profile) {
    return duration(profile, profile.ttl);
}

[[nodiscard]] std::string has_expired(const core::llm::PromptCacheProfile& profile) {
    return documented(profile) ? "has expired" : "has likely expired";
}

[[nodiscard]] core::tools::QuestionOption option(std::string_view label,
                                                 std::string description) {
    return {.label = std::string(label), .description = std::move(description)};
}

[[nodiscard]] std::optional<std::string_view> chosen_label(
    const std::optional<QuestionDialogAnswers>& answers) {
    if (!answers.has_value() || answers->empty()) {
        return std::nullopt;
    }
    return answers->front().second;
}

[[nodiscard]] core::tools::QuestionOption send_anyway_option(
    const core::agent::PromptCacheAssessment& assessment) {
    return option(kSendAnywayLabel,
                  std::format("Re-send all {} tokens uncached; they stay cached for {} after each request",
                              tokens(assessment.context_tokens), lifetime(assessment.profile)));
}

[[nodiscard]] core::tools::QuestionOption cancel_option() {
    return option(kCancelLabel, "Send nothing and put the prompt back in the composer");
}

} // namespace

core::tools::QuestionItem send_question(
    const core::agent::PromptCacheAssessment& assessment) {
    const std::string size = tokens(assessment.context_tokens);
    return core::tools::QuestionItem{
        .question = std::format(
            "This {}-token session sat idle {}, so its prompt cache {}. Send this prompt?",
            size, duration(assessment.idle), has_expired(assessment.profile)),
        .header = "Cold cache",
        // First, so it is also what the countdown picks for a user who is
        // away: on Filo's recorded sessions compacting a cold heavy cache
        // paid for itself in 54 of 57 cases.
        .options = {
            option(kCompactThenSendLabel,
                   "Summarize the conversation first, so this and every later prompt re-read far less"),
            send_anyway_option(assessment),
            cancel_option(),
        },
    };
}

std::string_view to_string(SendChoice choice) {
    switch (choice) {
    case SendChoice::Send: return "send";
    case SendChoice::CompactThenSend: return "compact_then_send";
    case SendChoice::Cancel: break;
    }
    return "cancel";
}

core::tools::QuestionItem uncompacted_send_question(
    const core::agent::PromptCacheAssessment& assessment) {
    return core::tools::QuestionItem{
        .question = std::format(
            "The conversation could not be compacted. Send this prompt with all {} tokens?",
            tokens(assessment.context_tokens)),
        .header = "Not compacted",
        .options = {send_anyway_option(assessment), cancel_option()},
    };
}

SendChoice send_choice(const std::optional<QuestionDialogAnswers>& answers) {
    const auto label = chosen_label(answers);
    if (label == kCompactThenSendLabel) return SendChoice::CompactThenSend;
    if (label == kSendAnywayLabel) return SendChoice::Send;
    return SendChoice::Cancel;
}

core::tools::QuestionItem expiry_question(
    const core::agent::PromptCacheAssessment& assessment,
    bool can_keep_warm) {
    const std::string size = tokens(assessment.context_tokens);
    core::tools::QuestionItem item{
        .question = std::format(
            "The prompt cache of this {}-token session {} in {}. Keep it?",
            size,
            documented(assessment.profile) ? "expires" : "likely expires",
            duration(assessment.profile, assessment.remaining)),
        .header = "Cache expiring",
    };
    if (can_keep_warm) {
        item.options.push_back(option(
            kKeepWarmLabel,
            std::format("Re-read the context from the cache now, renewing it for another {}",
                        lifetime(assessment.profile))));
    }
    item.options.push_back(option(
        kCompactNowLabel, "Summarize the conversation now, so the next prompt starts small"));
    item.options.push_back(option(
        kLetExpireLabel,
        std::format("The next prompt will ask before re-sending all {} tokens", size)));
    return item;
}

ExpiryChoice expiry_choice(const std::optional<QuestionDialogAnswers>& answers) {
    const auto label = chosen_label(answers);
    if (label == kKeepWarmLabel) return ExpiryChoice::KeepWarm;
    if (label == kCompactNowLabel) return ExpiryChoice::CompactNow;
    return ExpiryChoice::LetExpire;
}

std::string expired_notice(const core::agent::PromptCacheAssessment& assessment) {
    return std::format(
        "\n\xe2\x84\xb9  The prompt cache of this {}-token session {}. "
        "The next prompt will ask before re-sending it.\n",
        tokens(assessment.context_tokens), has_expired(assessment.profile));
}

std::string keep_warm_notice(const core::agent::Agent::PromptCacheRefresh& refresh,
                             const core::llm::PromptCacheProfile& profile,
                             std::optional<AutoRenewal> renewal) {
    if (!refresh.refreshed) {
        return std::format(
            "\n\xe2\x9c\x97  Could not keep the prompt cache warm: {}{}\n",
            refresh.error.empty() ? std::string("the provider returned an error") : refresh.error,
            renewal ? "; Filo will ask before renewing it again." : "");
    }
    // An automatic renewal says which one it was, and the last one says that
    // the next decision is the user's again.
    const std::string automatic =
        !renewal ? std::string{}
                 : std::format(" (automatic, {} of {}{})", renewal->number, renewal->budget,
                               renewal->number >= renewal->budget ? "; next time Filo asks" : "");
    const auto& usage = refresh.usage;
    if (usage.prompt_tokens > 0 && usage.cached_prompt_tokens == 0) {
        // The provider answered without reading its cache: it was already
        // gone, and this request paid to write it again.
        return std::format(
            "\n\xe2\x84\xb9  The prompt cache had already expired; {} tokens were re-sent "
            "and stay cached for {}{}.\n",
            tokens(usage.prompt_tokens), lifetime(profile), automatic);
    }
    if (usage.cached_prompt_tokens > 0) {
        return std::format(
            "\n\xe2\x9c\x93  Prompt cache kept warm: {} tokens read from the cache, "
            "renewed for {}{}.\n",
            tokens(usage.cached_prompt_tokens), lifetime(profile), automatic);
    }
    return std::format("\n\xe2\x9c\x93  Prompt cache kept warm for {}{}.\n",
                       lifetime(profile), automatic);
}

std::string not_sent_notice() {
    return "\n\xe2\x84\xb9  Not sent: the prompt is back in the composer.\n";
}

std::string compaction_stopped_notice() {
    return "\n\xe2\x84\xb9  Stopped: not sent; the prompt is back in the composer.\n";
}

std::string idle_compaction_used_notice() {
    return "\n\xe2\x9c\x93  The prompt cache expired while you were away: compacted using the summary "
           "written before it did.\n";
}

std::string switch_hint(const core::agent::SwitchCacheEstimate& estimate,
                        const SwitchPrice& price) {
    using core::agent::SwitchCacheCost;
    switch (estimate.cost) {
    case SwitchCacheCost::Free:
        return {};
    case SwitchCacheCost::Warm:
        return std::format("cache warm, {} left", duration(estimate.remaining));
    case SwitchCacheCost::Rewrite:
        break;
    }
    std::string hint = std::format("re-sends {}", tokens(estimate.resend_tokens));
    if (price.target_credits.has_value()) {
        // Codex bills no cache write: the re-sent context is plain input.
        const double credits =
            static_cast<double>(estimate.resend_tokens) / 1e6 * price.target_credits->input;
        hint += credits < 10.0 ? std::format(" \xe2\x89\x88 {:.1f} credits", credits)
                               : std::format(" \xe2\x89\x88 {:.0f} credits", credits);
        if (price.current_credits.has_value() && price.current_credits->input > 0.0) {
            const double ratio = price.target_credits->input / price.current_credits->input;
            // One decimal, without a trailing ".0": 4x, 2.5x, 1.3x.
            const auto factor = [](double value) {
                return value == std::floor(value)
                    ? std::format(std::locale::classic(), "{:.0f}", value)
                    : std::format(std::locale::classic(), "{:.1f}", value);
            };
            if (ratio >= 1.05) {
                hint += std::format(" \xc2\xb7 {}\xc3\x97 the current model's rate", factor(ratio));
            } else if (ratio <= 0.95) {
                hint += std::format(" \xc2\xb7 {}\xc3\x97 cheaper than the current model", factor(1.0 / ratio));
            }
        }
    } else if (price.plan_quota) {
        hint += " of plan quota";
    } else if (price.usd_per_million.has_value()) {
        hint += std::format(" \xe2\x89\x88 ${:.2f}",
                            static_cast<double>(estimate.resend_tokens) / 1e6 * *price.usd_per_million);
    }
    return hint;
}

std::string effort_switch_note(const core::agent::PromptCacheAssessment& assessment) {
    // Below this a re-send costs less than reading about it.
    constexpr std::int64_t kWorthMentioning = 20'000;
    if (!assessment.profile.keyed_by_effort
        || assessment.warmth != core::agent::PromptCacheWarmth::Warm
        || assessment.context_tokens < kWorthMentioning) {
        return {};
    }
    return std::format(
        " This model caches the conversation separately for each effort: the next prompt re-sends "
        "about {} tokens uncached, unless you used this level here recently.",
        tokens(assessment.context_tokens));
}

std::string compact_before_switch_skipped_notice() {
    return "\n\xe2\x84\xb9  The conversation was not compacted; switched with the whole history.\n";
}

} // namespace tui::prompt_cache
