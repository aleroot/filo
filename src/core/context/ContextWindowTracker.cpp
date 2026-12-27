#include "ContextWindowTracker.hpp"

#include "../llm/ModelRegistry.hpp"
#include "../llm/ContextTokenEstimator.hpp"
#include "../tools/ToolSchema.hpp"
#include "../utils/StringUtils.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace core::context {
namespace {
enum Part { Instructions, Tools, Prompts, Replies, ToolCalls, ToolResults, kPartCount };

/// What an image takes until the provider reports the request that carried it:
/// the middle of what Claude, GPT and Gemini reported for screenshots (about
/// 340 to 2,300 tokens each).
constexpr std::size_t kImageTokens = 1'500;

/// Kinds of continuation state that carry a turn's reasoning as the model
/// wrote it. `Message::reasoning_content` is a display copy of that same
/// thinking (AnthropicProtocol mirrors it), so a request pays for it once:
/// from the item when this target replays the item, else from the copy when
/// this target sends that (LLMProvider::replays_reasoning_text).
[[nodiscard]] bool carries_reasoning(std::string_view kind) noexcept {
    return kind == "thinking" || kind == "redacted_thinking" || kind == "reasoning";
}

/// What each message weighs, shared out over the kinds of text it carries.
/// The same accounting the estimate does, so a snapshot's total and its
/// breakdown never disagree about what the request would carry. Images and
/// recordings cost tokens, not text: they weigh their token count as chars.
[[nodiscard]] std::array<std::size_t, kPartCount> message_weights(
    const std::vector<core::llm::Message>& history,
    const core::llm::LLMProvider* provider,
    std::string_view model) noexcept {
    std::array<std::size_t, kPartCount> chars{};
    const double token_chars = ContextWindowTracker::chars_per_token(model);
    const auto media_chars = [token_chars](std::size_t tokens) {
        return static_cast<std::size_t>(static_cast<double>(tokens) * token_chars);
    };
    // Where the latest user message starts the current turn: some models
    // drop opaque state from before it (LLMProvider::context_chars).
    std::size_t turn_start = 0;
    for (std::size_t index = history.size(); index > 0; --index) {
        if (history[index - 1].role == "user") {
            turn_start = index - 1;
            break;
        }
    }
    for (std::size_t index = 0; index < history.size(); ++index) {
        const auto& msg = history[index];
        const Part part = msg.role == "system" ? Instructions
            : msg.role == "tool" ? ToolResults
            : msg.role == "user" ? (msg.synthetic ? Instructions : Prompts)
            : Replies;
        std::size_t text = msg.content.size();
        bool replayed_reasoning = false;
        for (const auto& item : msg.continuation_items) {
            // Native block snapshots duplicate text, tools, and signed reasoning.
            if (item.kind == "assistant_content") continue;
            // Another provider's or model's opaque state is not sent.
            if (provider && !provider->replays(item, model)) continue;
            replayed_reasoning = replayed_reasoning || carries_reasoning(item.kind);
            text += provider
                ? provider->context_chars(item, model, index < turn_start)
                : item.payload.size();
        }
        // A replayed item already carries the reasoning it mirrors.
        if (!replayed_reasoning
            && (!provider || provider->replays_reasoning_text(msg, model))) text += msg.reasoning_content.size();
        // Serializers send a message's text parts in place of its content
        // once it has any, so a part weighs only text its content does not
        // already hold (as the providers' own budgets count it).
        for (const auto& content : msg.content_parts) {
            if (content.type == core::llm::ContentPartType::Audio) {
                chars[part] += media_chars(core::llm::estimated_audio_tokens(content));
            } else if (content.type == core::llm::ContentPartType::Image) {
                chars[part] += media_chars(kImageTokens);
            } else if (content.type == core::llm::ContentPartType::Text
                       && msg.content.find(content.text) == std::string::npos) {
                text += content.text.size();
            }
        }
        chars[part] += text;
        for (const auto& tc : msg.tool_calls) {
            chars[ToolCalls] += tc.function.name.size() + tc.function.arguments.size();
        }
    }
    return chars;
}

/// The estimate the weights add up to.
[[nodiscard]] std::size_t weights_estimate(
    const std::array<std::size_t, kPartCount>& chars, std::string_view model) noexcept {
    std::size_t total_chars = 0;
    for (const auto count : chars) total_chars += count;
    return static_cast<std::size_t>(
        static_cast<double>(total_chars) / ContextWindowTracker::chars_per_token(model)) + 1;
}
} // namespace

double ContextWindowTracker::chars_per_token(std::string_view model) noexcept {
    const std::string id = core::utils::str::to_lower_ascii_copy(model);
    const auto any = [&id](auto... names) { return (id.contains(names) || ...); };
    if (!any("claude", "opus", "sonnet", "haiku", "fable")) return 4.0;
    // Measured on whole agent requests (prompt, tools and code): Claude 5
    // packs about 2.7 characters into a token, Claude 4 about 3.5.
    return any("claude-3", "opus-4", "sonnet-4", "haiku-4") ? 3.5 : 2.7;
}

std::size_t ContextWindowTracker::tool_chars(std::span<const core::llm::Tool> tools) {
    std::size_t chars = 0;
    for (const auto& tool : tools) {
        chars += tool.function.name.size() + tool.function.description.size()
            + core::tools::schema::canonical_input_schema(tool.function).size();
    }
    return chars;
}

std::size_t ContextWindowTracker::estimate_tokens(
    const std::vector<core::llm::Message>& history) noexcept {
    return weights_estimate(message_weights(history, nullptr, {}), {});
}

std::size_t ContextWindowTracker::estimate_for(
    const std::vector<core::llm::Message>& history,
    const std::shared_ptr<core::llm::LLMProvider>& provider,
    std::string_view model) noexcept {
    if (const auto* estimator = dynamic_cast<const core::llm::ContextTokenEstimator*>(provider.get())) {
        return estimator->estimate_context_tokens(history, model);
    }
    return weights_estimate(message_weights(history, provider.get(), model), model);
}

std::size_t ContextWindowTracker::context_tokens(
    const std::vector<core::llm::Message>& history,
    const std::shared_ptr<core::llm::LLMProvider>& provider,
    std::string_view model,
    const ContextCalibration* calibration,
    std::size_t tool_tokens) noexcept {
    const std::size_t history_tokens = estimate_for(history, provider, model);
    const std::size_t estimate = history_tokens + tool_tokens;
    if (!calibration || calibration->empty() || !provider) return estimate;
    try {
        return calibration->calibrated(provider->context_key(model), history,
                                       history_tokens, tool_tokens)
            .value_or(estimate);
    } catch (...) {
        return estimate;
    }
}

int32_t ContextWindowTracker::resolve_max_context_tokens(
    const std::shared_ptr<core::llm::LLMProvider>& provider,
    std::string_view model) noexcept {
    int32_t max_context_tokens = 0;
    if (provider) {
        max_context_tokens = model.empty()
            ? provider->max_context_size()
            : provider->max_context_size_for(model);
    }
    if (max_context_tokens == 0 && !model.empty()) {
        max_context_tokens = core::llm::get_max_context_size(model);
    }
    if (max_context_tokens == 0 && provider) {
        const std::string last_model = provider->get_last_model();
        if (!last_model.empty() && last_model != model) {
            max_context_tokens = core::llm::get_max_context_size(last_model);
        }
    }
    return max_context_tokens;
}

ContextWindowSnapshot ContextWindowTracker::snapshot(
    const std::vector<core::llm::Message>& history,
    const std::shared_ptr<core::llm::LLMProvider>& provider,
    std::string_view model,
    const ContextCalibration* calibration,
    std::size_t tool_tokens) noexcept {
    const int32_t max_context_tokens =
        resolve_max_context_tokens(provider, model);
    // A prepared system prompt only occupies context once a conversation starts.
    // Compaction still budgets the entire prospective request independently.
    const bool fresh = std::ranges::all_of(history, [](const auto& message) {
        return message.role == "system";
    });
    const std::size_t estimated_context_tokens =
        fresh ? 0 : context_tokens(history, provider, model, calibration, tool_tokens);
    const int percent = provider ? std::clamp(provider->usable_context_percent(model), 1, 100) : 100;
    const auto usable_context_tokens = static_cast<int32_t>(
        static_cast<std::int64_t>(max_context_tokens) * percent / 100);

    int32_t remaining_pct = -1;
    if (usable_context_tokens > 0) {
        const double remaining = static_cast<double>(usable_context_tokens)
            - static_cast<double>(estimated_context_tokens);
        remaining_pct = remaining <= 0.0
            ? 0
            : static_cast<int32_t>(std::ceil(
                (remaining / static_cast<double>(usable_context_tokens)) * 100.0));
    }

    return ContextWindowSnapshot{
        .estimated_context_tokens = estimated_context_tokens,
        .max_context_tokens = max_context_tokens,
        .usable_context_tokens = usable_context_tokens,
        .remaining_pct = remaining_pct,
        .composition = composition(history, estimated_context_tokens,
                                   provider.get(), model, tool_tokens),
    };
}

int ContextWindowTracker::effective_compaction_threshold(
    const CompactionTriggerPolicy& policy,
    int32_t max_context_tokens) noexcept {
    if (policy.configured_token_threshold <= 0) {
        return policy.configured_token_threshold;
    }
    if (max_context_tokens <= 0) {
        return policy.configured_token_threshold;
    }

    const double ratio = std::clamp(policy.context_usage_ratio, 0.0, 1.0);
    const int ratio_threshold =
        static_cast<int>(std::floor(static_cast<double>(max_context_tokens) * ratio));
    if (policy.use_model_aware_default_threshold
        && policy.configured_token_threshold
            == CompactionTriggerPolicy::kDefaultFixedTokenThreshold) {
        return ratio_threshold;
    }
    return std::min(policy.configured_token_threshold, ratio_threshold);
}

int ContextWindowTracker::compaction_threshold(
    const CompactionTriggerPolicy& policy,
    const std::shared_ptr<core::llm::LLMProvider>& provider,
    std::string_view model,
    int32_t max_context_tokens) noexcept {
    int threshold = effective_compaction_threshold(policy, max_context_tokens);
    if (threshold > 0 && provider) {
        if (const auto limit = provider->auto_compaction_limit(model); limit && *limit > 0) {
            threshold = policy.is_default() ? *limit : std::min(threshold, *limit);
        }
    }
    return threshold;
}

ContextComposition ContextWindowTracker::composition(
    const std::vector<core::llm::Message>& history,
    std::size_t total_tokens,
    const core::llm::LLMProvider* provider,
    std::string_view model,
    std::size_t tool_tokens) noexcept {
    auto chars = message_weights(history, provider, model);
    chars[Tools] = static_cast<std::size_t>(
        static_cast<double>(tool_tokens) * chars_per_token(model));
    std::size_t all_chars = 0;
    for (const auto count : chars) all_chars += count;
    std::array<std::size_t, kPartCount> tokens{};
    if (all_chars > 0) {
        std::size_t shared = 0;
        for (std::size_t i = 0; i < chars.size(); ++i) {
            tokens[i] = static_cast<std::size_t>(
                static_cast<long double>(total_tokens) * chars[i] / all_chars);
            shared += tokens[i];
        }
        // Give sub-token shares a rounding token first, so even a one-character
        // prompt remains visible without inflating the provider's total.
        for (std::size_t i = 0; i < chars.size() && shared < total_tokens; ++i) {
            if (chars[i] > 0 && tokens[i] == 0) {
                tokens[i] = 1;
                ++shared;
            }
        }
        // Rounding remainder goes to the largest part, so the parts add up.
        *std::ranges::max_element(tokens) += total_tokens - shared;
    }
    return ContextComposition{
        .instructions = tokens[Instructions],
        .tools = tokens[Tools],
        .prompts = tokens[Prompts],
        .replies = tokens[Replies],
        .tool_calls = tokens[ToolCalls],
        .tool_results = tokens[ToolResults],
    };
}

CompactionDecision ContextWindowTracker::compaction_decision(
    const std::vector<core::llm::Message>& history,
    const std::shared_ptr<core::llm::LLMProvider>& provider,
    std::string_view model,
    const CompactionTriggerPolicy& policy,
    const ContextCalibration* calibration,
    std::size_t incoming_tokens,
    std::size_t tool_tokens) noexcept {
    const int32_t max_context_tokens =
        resolve_max_context_tokens(provider, model);
    const std::size_t estimated_context_tokens =
        context_tokens(history, provider, model, calibration, tool_tokens);
    const int effective_threshold =
        compaction_threshold(policy, provider, model, max_context_tokens);

    const auto threshold = static_cast<std::size_t>(std::max(effective_threshold, 0));
    const std::size_t counted = incoming_tokens < threshold
        ? estimated_context_tokens + incoming_tokens
        : estimated_context_tokens;
    return CompactionDecision{
        .should_compact = effective_threshold > 0 && counted >= threshold,
        .estimated_context_tokens = estimated_context_tokens,
        .effective_token_threshold = effective_threshold,
        .max_context_tokens = max_context_tokens,
    };
}

} // namespace core::context
