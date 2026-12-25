#include "MistralModelTraits.hpp"

#include "ReasoningEffortResolution.hpp"
#include "core/utils/AsciiUtils.hpp"

#include <algorithm>
#include <array>
#include <ranges>

namespace core::llm {
namespace {

using namespace std::string_view_literals;

constexpr std::array kHighOnly{"high"sv};
constexpr std::array kLowMediumHigh{"low"sv, "medium"sv, "high"sv};
constexpr std::array kLowHighMax{"low"sv, "high"sv, "max"sv};
constexpr std::array kLowHighXHighMax{"low"sv, "high"sv, "xhigh"sv, "max"sv};

// Image counts are Vibe's MISTRAL_API_MAX_IMAGES; every other model takes 8.
constexpr MistralModelTraits kMedium35{
    .efforts = kHighOnly, .can_turn_off = true};
constexpr MistralModelTraits kNoReasoning{};
constexpr MistralModelTraits kLarge4{
    .efforts = kLowMediumHigh, .picks_own_sampling = true, .max_images = 100};
constexpr MistralModelTraits kMistral5{
    .efforts = kLowHighMax, .picks_own_sampling = true, .max_images = 100};
constexpr MistralModelTraits kMinistral8b{.max_images = 85};
// Third-party models the Mistral API serves under its own ids.
constexpr MistralModelTraits kGlm5{.efforts = kLowHighMax};
constexpr MistralModelTraits kDeepSeekV41Flash{
    .efforts = kLowHighXHighMax, .can_turn_off = true, .max_images = 20};

// Ids are Vibe's KNOWN_MODELS rows; mistral-small-2603 is Filo's own row
// from the 2.25 audit (reasoning none/high, like Medium 3.5).
constexpr std::array kMedium35Ids{
    "mistral-medium-3.5"sv, "mistral-medium-3-5"sv, "mistral-medium-2604"sv,
    "mistral-medium-latest"sv, "magistral-medium-latest"sv,
    "mistral-vibe-cli-latest"sv, "mistral-vibe-cli-with-tools"sv,
    "mistral-small-2603"sv, "mistral-small-latest"sv};
constexpr std::array kLarge4Ids{"mistral-large-4"sv, "mistral-large-4-0"sv};
constexpr std::array kLarge2512Ids{"mistral-large-2512"sv};
constexpr std::array kMinistral8bIds{"ministral-8b-2512"sv};
constexpr std::array kMistral5Ids{
    "mistral-5-flash"sv, "mistral-5-0-flash"sv, "mistral-flash-5-0"sv,
    "mistral-flash-5-0-2"sv, "mistral-5-nano"sv, "mistral-5-0-nano"sv,
    "mistral-nano-5-0"sv, "mistral-nano-5-0-2"sv};
constexpr std::array kGlm5Ids{
    "zai-glm-5-3"sv, "zai-glm-5"sv, "zai-glm-latest"sv, "zai-glm-5-4"sv,
    "zai-glm-5-4-eu"sv, "glm-5-4"sv, "zai-glm-5-3-flash"sv,
    "zai-glm-5-3-flash-eu"sv, "zai-glm-5-3-flash-vibe-free"sv};
constexpr std::array kDeepSeekV41FlashIds{"deepseek-v4-1-flash-1017"sv};

struct Row {
    std::span<const std::string_view> ids;
    MistralModelTraits traits;
};

constexpr std::array kRows{
    Row{kMedium35Ids, kMedium35},
    Row{kLarge4Ids, kLarge4},
    Row{kLarge2512Ids, kNoReasoning},
    Row{kMinistral8bIds, kMinistral8b},
    Row{kMistral5Ids, kMistral5},
    Row{kGlm5Ids, kGlm5},
    Row{kDeepSeekV41FlashIds, kDeepSeekV41Flash},
};

/// A selection's strength: its place in Filo's levels, 0 for none of them.
[[nodiscard]] std::size_t effort_rank(std::string_view effort) noexcept {
    const auto it = std::ranges::find_if(kEffortLevels, [&](std::string_view level) {
        return core::utils::ascii::iequals(effort, level);
    });
    return it == kEffortLevels.end() ? 0 : static_cast<std::size_t>(it - kEffortLevels.begin()) + 1;
}

} // namespace

std::optional<MistralModelTraits> find_mistral_model_traits(
    std::string_view model) noexcept {
    if (const auto slash = model.rfind('/'); slash != std::string_view::npos) {
        model.remove_prefix(slash + 1);
    }
    const auto row = std::ranges::find_if(kRows, [&](const Row& candidate) {
        return std::ranges::any_of(candidate.ids, [&](std::string_view id) {
            return core::utils::ascii::iequals(model, id);
        });
    });
    return row == kRows.end() ? std::nullopt : std::optional(row->traits);
}

ReasoningCapabilities mistral_reasoning_capabilities(std::string_view model) noexcept {
    const auto traits = find_mistral_model_traits(model);
    if (!traits || !traits->reasons()) return {};
    const auto has = [&](std::string_view level) {
        return std::ranges::contains(traits->efforts, level);
    };
    auto capabilities = ReasoningCapability::Effort
        | (traits->can_turn_off ? ReasoningCapability::Disable : ReasoningCapability::Required);
    if (has("max")) capabilities = capabilities | ReasoningCapability::MaxEffort;
    if (has("xhigh")) capabilities = capabilities | ReasoningCapability::XHighEffort;
    if (traits->efforts.front() == "high") {
        capabilities = capabilities | ReasoningCapability::MapsMediumToHigh;
    }
    return capabilities;
}

std::string_view mistral_wire_effort(std::string_view model,
                                     std::string_view effort) {
    const auto traits = find_mistral_model_traits(model);
    if (!traits || !traits->reasons()) return {};
    const auto levels = traits->efforts;

    if (is_reasoning_off_effort(effort)) {
        return traits->can_turn_off ? "none"sv : levels.front();
    }
    const std::size_t wanted = effort_rank(effort.empty() ? "high"sv : effort);
    if (wanted == 0) return {};

    // The strongest level at or below the selection (levels are lowest first).
    const auto reversed = levels | std::views::reverse;
    if (const auto it = std::ranges::find_if(reversed, [&](std::string_view level) {
            return effort_rank(level) <= wanted;
        });
        it != reversed.end()) {
        return *it;
    }
    // Nothing at or below the selection: Medium 3.5 takes only none or high,
    // and its `low` has always meant none.
    if (wanted == effort_rank("low") && traits->can_turn_off) return "none"sv;
    return levels.front();
}

std::size_t mistral_max_request_images(std::string_view model) noexcept {
    const auto traits = find_mistral_model_traits(model);
    return traits ? traits->max_images : MistralModelTraits{}.max_images;
}

} // namespace core::llm
