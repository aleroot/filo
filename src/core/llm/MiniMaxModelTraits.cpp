#include "MiniMaxModelTraits.hpp"
#include "core/utils/StringUtils.hpp"

#include <algorithm>

namespace core::llm {
std::string canonical_minimax_model(std::string_view model) {
    const auto id = core::utils::str::to_lower_ascii_copy(core::utils::str::trim_ascii_copy(model));
    if (id == "minimax-m3.1-flash" || id == "minimax-m3.1-flash-preview") return std::string(kMiniMaxDefaultModel);
    if (id == "minimax-m3") return "MiniMax-M3";
    if (id == "minimax-m4") return std::string(kMiniMaxM4Model);
    if (id == "minimax-m4-highspeed") return std::string(kMiniMaxM4HighspeedModel);
    if (id == "deepseek-flash") return std::string(kMiniMaxDeepSeekFlashModel);
    return std::string(model);
}

/// The curated models are served on M Plan subscription keys. The retired
/// M2.x names are deliberately not offered: the service reroutes them to
/// M3.1-Flash server-side, so selecting one would misreport what actually runs.
bool is_minimax_plan_model(std::string_view model) {
    const auto id = canonical_minimax_model(model);
    return id == kMiniMaxM4Model || id == kMiniMaxDeepSeekFlashModel
        || id == kMiniMaxDefaultModel || id == "MiniMax-M3";
}

bool is_minimax_weekly_only_model(std::string_view model) {
    const auto id = canonical_minimax_model(model);
    return id == kMiniMaxM4Model || id == kMiniMaxDeepSeekFlashModel;
}

std::size_t minimax_attachments_per_message(std::string_view model) {
    return canonical_minimax_model(model) == "MiniMax-M3" ? 9 : 4;
}

bool is_minimax_context_window_choice(int configured) noexcept {
    return configured == kMiniMaxContextWindow || configured == kMiniMaxConservativeContextWindow
        || configured == kMiniMaxM4ContextWindow;
}

int minimax_working_context_window(std::string_view model, int configured) noexcept {
    if (is_minimax_context_window_choice(configured)) return std::min(configured, kMiniMaxContextWindow);
    const auto id = canonical_minimax_model(model);
    if (id == kMiniMaxM4Model || id == kMiniMaxM4HighspeedModel || id == kMiniMaxDeepSeekFlashModel) {
        return kMiniMaxM4ContextWindow;
    }
    return id == "MiniMax-M3" ? kMiniMaxConservativeContextWindow : kMiniMaxContextWindow;
}

std::string_view minimax_effort_ceiling(int max_tokens) noexcept {
    if (max_tokens <= 4096) return "low";
    if (max_tokens <= 16384) return "medium";
    if (max_tokens <= 32768) return "high";
    return {};
}

std::optional<ModelInfo> minimax_model_info(std::string_view model) {
    const auto id = canonical_minimax_model(model);
    const bool highspeed = id == kMiniMaxM4HighspeedModel;
    const bool m4 = id == kMiniMaxM4Model || highspeed;
    const bool flash = id == kMiniMaxDefaultModel;
    const bool deepseek_flash = id == kMiniMaxDeepSeekFlashModel;
    if (!m4 && !flash && !deepseek_flash && id != "MiniMax-M3") return std::nullopt;
    // M4, Flash and DeepSeek-Flash always think and take an effort; M3 only
    // toggles thinking.
    const bool tunable = m4 || flash || deepseek_flash;
    ModelInfo info;
    info.canonical_id = id;
    info.display_name = id;
    info.provider = "minimax";
    if (flash) info.aliases = {"MiniMax-M3.1-Flash-Preview"};
    info.max_context_window = kMiniMaxContextWindow;
    info.context_window = minimax_working_context_window(id);
    info.max_output_tokens = kMiniMaxOutputLimit;
    info.capabilities = static_cast<uint32_t>(ModelCapability::TextInput)
        | static_cast<uint32_t>(ModelCapability::TextOutput)
        | static_cast<uint32_t>(ModelCapability::SystemPrompts)
        | static_cast<uint32_t>(ModelCapability::Vision)
        | static_cast<uint32_t>(ModelCapability::FunctionCalling)
        // JSON-object output, as on every Messages endpoint: the caller asks
        // for JSON and validates it. MiniMaxProtocol refuses JSON schemas.
        | static_cast<uint32_t>(ModelCapability::JsonMode)
        | static_cast<uint32_t>(ModelCapability::Streaming)
        | static_cast<uint32_t>(ModelCapability::Reasoning)
        | static_cast<uint32_t>(ModelCapability::PromptCaching)
        | static_cast<uint32_t>(ModelCapability::TokenCounting);
    // The M-family models take inline video; DeepSeek-Flash's delivered
    // modalities are text and image only.
    if (!deepseek_flash) {
        info.capabilities |= static_cast<uint32_t>(ModelCapability::VideoInput);
    }
    info.capabilities_complete = true;
    info.reasoning.complete = true;
    info.reasoning.adaptive_thinking = true;
    info.reasoning.effort = tunable
        ? ReasoningCapability::Effort | ReasoningCapability::MaxEffort
            | ReasoningCapability::XHighEffort | ReasoningCapability::Required
        : ReasoningCapabilities(ReasoningCapability::ToggleOnly) | ReasoningCapability::Disable;
    if (tunable) info.reasoning.supported_efforts = {"low", "medium", "high", "xhigh", "max"};
    // MiniMax Code's delivered catalog: M4 `default_effort: max` (sent
    // explicitly), Flash and DeepSeek-Flash `default` (left to the server),
    // M3 starts with thinking on.
    if (m4) info.reasoning.catalog_default_effort = "max";
    else if (!flash && !deepseek_flash) info.reasoning.catalog_default_effort = "on";
    info.wire.thinking_always_on = tunable;
    info.wire.fixed_sampling = true;
    info.wire.forced_tool_choice_rejected = true;
    info.tier = (flash || deepseek_flash) ? ModelTier::Fast : ModelTier::Powerful;
    // Pay-as-you-go list prices (USD per 1M tokens: input, output, cache
    // read). Caching is automatic and has no write surcharge. M3 is legacy and
    // doubles above 512k input tokens. DeepSeek-Flash follows DeepSeek's
    // peak/off-peak schedule (off-peak is half price); the card has no clock,
    // so it carries the peak rate as an upper bound.
    if (highspeed) {
        info.pricing = {.input_per_mtok = 1.60, .output_per_mtok = 6.20, .cached_input_per_mtok = 0.10};
    } else if (m4) {
        info.pricing = {.input_per_mtok = 0.80, .output_per_mtok = 3.10, .cached_input_per_mtok = 0.05};
    } else if (flash) {
        info.pricing = {.input_per_mtok = 0.15, .output_per_mtok = 0.60, .cached_input_per_mtok = 0.015};
    } else if (deepseek_flash) {
        info.pricing = {.input_per_mtok = 0.30, .output_per_mtok = 1.20, .cached_input_per_mtok = 0.006};
    } else {
        info.pricing = {.input_per_mtok = 0.30, .output_per_mtok = 1.20, .cached_input_per_mtok = 0.06};
        info.pricing.long_context = ModelPricing::LongContext{
            .threshold = kMiniMaxConservativeContextWindow, .input = 0.60, .output = 2.40, .cache_read = 0.12};
    }
    return info;
}
} // namespace core::llm
