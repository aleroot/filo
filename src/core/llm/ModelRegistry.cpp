#include "ModelRegistry.hpp"
#include "MiniMaxModelTraits.hpp"
#include "ModelMetadata.hpp"
#include "Models.hpp"
#include "ClaudeModelTraits.hpp"
#include "QwenModelTraits.hpp"
#include "ReasoningEffortResolution.hpp"

#include "../utils/JsonWriter.hpp"
#include "../utils/StringUtils.hpp"

#include <simdjson.h>

#include <algorithm>
#include <iterator>
#include <unordered_map>
#include <fstream>
#include <limits>
#include <mutex>
#include <utility>

namespace core::llm {

struct ModelRegistry::RegistryState {
    std::unordered_map<std::string, ModelInfo> models;
    std::unordered_map<std::string, std::string> aliases;
};

// ============================================================================
// ModelInfo Implementation
// ============================================================================

bool ModelInfo::matches(std::string_view model_id) const noexcept {
    if (canonical_id == model_id) return true;
    for (const auto& alias : aliases) {
        if (alias == model_id) return true;
    }
    return false;
}

bool ModelInfo::validate_parameter(std::string_view param_name, double value) const noexcept {
    if (param_name == "temperature") {
        if (!constraints.temperature) return true;
        return constraints.temperature->contains(value);
    }
    if (param_name == "top_p" || param_name == "topP") {
        if (!constraints.top_p) return true;
        return constraints.top_p->contains(value);
    }
    if (param_name == "frequency_penalty" || param_name == "frequencyPenalty") {
        if (!constraints.frequency_penalty) return true;
        return constraints.frequency_penalty->contains(value);
    }
    if (param_name == "presence_penalty" || param_name == "presencePenalty") {
        if (!constraints.presence_penalty) return true;
        return constraints.presence_penalty->contains(value);
    }
    // Unknown parameters are allowed (provider-specific)
    return true;
}

double ModelInfo::estimate_cost(int input_tokens, int output_tokens, 
                                bool use_cached_input) const noexcept {
    if (context_window == 0) return 0.0;
    return estimate_cost(TokenUsage{
        .prompt_tokens = input_tokens,
        .completion_tokens = output_tokens,
        .cached_prompt_tokens = use_cached_input ? input_tokens : 0,
    });
}

double ModelInfo::estimate_cost(const TokenUsage& usage) const noexcept {
    double input_rate = pricing.input_per_mtok;
    double output_rate = pricing.output_per_mtok;
    double read_rate = pricing.cached_input_per_mtok;
    double write_rate = pricing.prompt_caching_write_per_mtok;
    const int64_t input = std::max(0, usage.prompt_tokens);
    const int64_t read = std::clamp<int64_t>(usage.cached_prompt_tokens, 0, input);
    const int64_t write = std::clamp<int64_t>(usage.cache_creation_prompt_tokens, 0, input - read);
    if (pricing.long_context && input > pricing.long_context->threshold) {
        const auto& rates = *pricing.long_context;
        input_rate = rates.input;
        output_rate = rates.output;
        read_rate = rates.cache_read;
        write_rate = rates.cache_write;
    }
    return ((input - read - write) * input_rate
        + read * (read_rate >= 0 ? read_rate : input_rate)
        + write * (write_rate >= 0 ? write_rate : input_rate)
        + std::max(0, usage.completion_tokens) * output_rate) / 1'000'000.0;
}

// ============================================================================
// Legacy Static Registry (for backward compatibility fallback)
// ============================================================================

namespace {

struct LegacyModelEntry {
    std::string_view pattern;
    int              max_context_tokens;
};

// This is the original static registry, preserved for fallback matching
constexpr LegacyModelEntry kLegacyRegistry[] = {
    // -----------------------------------------------------------------------
    // Qwen / DashScope Models (Alibaba Cloud)
    // -----------------------------------------------------------------------
    // Qwen Code sizes the whole qwen4 generation and the invite-only
    // latest-series aliases at 1M (tokenLimits.ts).
    { "qwen4",              1000000 },
    { "qwen-latest-series-", 1000000 },
    { "qwen3.8-",           1000000 },
    { "qwen3.7-",           1000000 },
    { "qwen3.6-",           1000000 },
    { "qwen3-coder-",      1000000 },
    { "qwen3-vl-",         1000000 },
    { "qwen3.5-",          1000000 },
    { "qwen3-turbo",       1000000 },
    { "qwen3-max",          256000 },
    { "qwen3-plus",         256000 },
    { "qwen3-",             256000 },
    { "qwen-",              128000 },

    // -----------------------------------------------------------------------
    // Kimi Models (Moonshot AI)
    // -----------------------------------------------------------------------
    { "kimi-k3.1-pro",     1048576 },
    { "kimi-k3",           1048576 },
    { "kimi-k2.7-code",    262144 },
    { "kimi-k2.6",         262144 },
    { "kimi-k2-6",         262144 },
    { "kimi-k2.5",         262144 },
    { "kimi-for-coding",   262144 },
    { "kimi-k2",           262144 },
    { "kimi-for-university", 262144 },
    { "kimi-k1.5",         262144 },
    { "kimi-",             128000 },

    // -----------------------------------------------------------------------
    // Z.ai GLM Models
    // -----------------------------------------------------------------------
    { "glm-5.3",          1000000 },
    { "glm-5.3-flash",    1000000 },
    { "glm-5.2",          1000000 },
    { "glm-5-turbo",     200000 },
    { "glm-5.1",         200000 },
    { "glm-5",           200000 },
    { "glm-4.7",         200000 },
    { "glm-4.5-air",     200000 },
    { "glm-",            200000 },

    // -----------------------------------------------------------------------
    // Anthropic Claude Models
    // -----------------------------------------------------------------------
    { "claude-fable-5",     1000000 },
    { "claude-opus-5",      1000000 },
    { "claude-sonnet-5",    1000000 },
    { "claude-haiku-5-5",   1000000 },
    { "claude-haiku-4-5",   200000 },
    { "claude-opus-4-8",    200000 },
    { "claude-sonnet-4-6", 1000000 },
    { "claude-",           200000 },

    // -----------------------------------------------------------------------
    // OpenAI GPT Models
    // -----------------------------------------------------------------------
    // Codex rust-v0.170.0 serves GPT-6.2-Sol and the GPT-6.1 generation at
    // 500k, and GPT-6.2-Astra at 272k; rust-v0.177.2 serves GPT-6.3-Astra at
    // 272k. The prefix table is first-substring-wins, so Astra precedes its
    // generation, and "gpt-6.2" / "gpt-6.1" precede "gpt-6".
    { "gpt-6.3-astra",     272000 },
    { "gpt-6.2-astra",     272000 },
    { "gpt-6.2",           500000 },
    { "gpt-6.1",           500000 },
    { "gpt-6",             272000 },
    { "gpt-5.6",          1050000 },
    { "gpt-5.4",           200000 },
    { "gpt-5",             400000 },
    { "gpt-4o",            128000 },
    { "gpt-4-turbo",       128000 },
    { "gpt-4-32k",         32000 },
    { "gpt-4",             8192 },
    { "gpt-3.5-turbo-16k", 16000 },
    { "gpt-3.5-turbo",     4096 },
    { "gpt-3.5",           4096 },

    // -----------------------------------------------------------------------
    // Mistral Models
    // -----------------------------------------------------------------------
    // -----------------------------------------------------------------------
    // Xiaomi MiMo Models
    // -----------------------------------------------------------------------
    { "mimo-v2.6",         1048576 },
    { "mimo-",             1048576 },

    { "mistral-large-4",    1048576 },
    { "mistral-vibe-cli-latest", 262144 },
    { "mistral-medium-3.5", 262144 },
    { "mistral-medium-3-5", 262144 },
    { "mistral-medium-2604", 262144 },
    { "mistral-small-2603", 256000 },
    { "mistral-large-2512", 256000 },
    { "ministral-8b-2512",  256000 },
    { "codestral-2508",     128000 },

    // -----------------------------------------------------------------------
    // Google Gemini Models
    // -----------------------------------------------------------------------
    { "gemini-1.5",        2097152 },
    { "gemini-2.0",        1048576 },
    { "gemini-2.5",        1048576 },
    { "gemini-3.1",        1048576 },
    { "gemini-3",          1048576 },
    { "gemini-",           1048576 },

    // -----------------------------------------------------------------------
    // xAI Grok Models
    // -----------------------------------------------------------------------
    { "grok-4.7",         500000 },
    { "grok-4.6",         500000 },
    { "grok-4.3",         1000000 },
    { "grok-4.20",        1000000 },
    { "grok-build-0.1",   256000 },
    { "grok-code-fast",   256000 },
    { "grok-build",       500000 },
    { "grok-4.5",         500000 },
    { "grok-",             128000 },

    // -----------------------------------------------------------------------
    // Local / Open Source Models
    // -----------------------------------------------------------------------
    { "llama3",            128000 },
    { "llama-3",           128000 },
    { "mixtral",           32000 },
    { "mistral",           32000 }
};

int legacy_get_max_context_size(std::string_view model_name) noexcept {
    if (model_name.empty()) return 0;
    
    for (const auto& entry : kLegacyRegistry) {
        if (model_name.find(entry.pattern) != std::string_view::npos) {
            return entry.max_context_tokens;
        }
    }
    return 0;
}

// ============================================================================
// Built-in Model Catalog
// ============================================================================

// Helper for building capabilities
constexpr ModelCapabilities CAP_ALL = 
    static_cast<uint32_t>(ModelCapability::TextInput) |
    static_cast<uint32_t>(ModelCapability::TextOutput) |
    static_cast<uint32_t>(ModelCapability::Streaming) |
    static_cast<uint32_t>(ModelCapability::SystemPrompts);

constexpr ModelCapabilities CAP_TOOLS = CAP_ALL |
    static_cast<uint32_t>(ModelCapability::FunctionCalling) |
    static_cast<uint32_t>(ModelCapability::ParallelToolCalls);

constexpr ModelCapabilities CAP_JSON = CAP_ALL |
    static_cast<uint32_t>(ModelCapability::JsonMode);

constexpr ModelCapabilities CAP_FULL = CAP_TOOLS | CAP_JSON |
    static_cast<uint32_t>(ModelCapability::Vision);

// Common parameter constraints
const ParameterConstraints kStandardConstraints = [] {
    ParameterConstraints c;
    c.temperature = {0.0, 2.0};
    c.top_p = {0.0, 1.0};
    c.frequency_penalty = {-2.0, 2.0};
    c.presence_penalty = {-2.0, 2.0};
    return c;
}();

const ParameterConstraints kClaudeConstraints = [] {
    ParameterConstraints c;
    c.temperature = {0.0, 1.0};
    c.top_p = {0.0, 1.0};
    return c;
}();

// Extended thinking with a manual budget and no effort parameter.
constexpr ModelReasoningProfile kClaudeBudgetOnlyReasoning = {
    .effort = {},
    .adaptive_thinking = false,
    .manual_thinking = true,
    .complete = true,
};

// Anthropic models
std::vector<ModelInfo> build_anthropic_catalog() {
    return {
        {
            .canonical_id = "claude-fable-5-2",
            .aliases = {"fable", "best", "claude-fable", "fable-5-2"},
            .display_name = "Claude Fable 5.2",
            .provider = "anthropic",
            .context_window = 1'000'000,
            .max_output_tokens = 128'000,
            .max_reasoning_tokens = 0,
            .capabilities = CAP_FULL |
                static_cast<uint32_t>(ModelCapability::PromptCaching) |
                static_cast<uint32_t>(ModelCapability::TokenCounting) |
                static_cast<uint32_t>(ModelCapability::Reasoning),
            .reasoning = claude::model_policy("fable-5-2")->reasoning(),
            .wire = claude::model_policy("fable-5-2")->wire,
            .tier = ModelTier::Powerful,
            .pricing = {8.0, 40.0, 0.2, 10.0},
            .knowledge_cutoff = "2026-06",
            .constraints = kClaudeConstraints,
            .max_tool_calls = 32
        },
        {
            .canonical_id = "claude-fable-5-1",
            .aliases = {"fable-5-1"},
            .display_name = "Claude Fable 5.1",
            .provider = "anthropic",
            .context_window = 1'000'000,
            .max_output_tokens = 128'000,
            .max_reasoning_tokens = 0,
            .capabilities = CAP_FULL |
                static_cast<uint32_t>(ModelCapability::PromptCaching) |
                static_cast<uint32_t>(ModelCapability::TokenCounting) |
                static_cast<uint32_t>(ModelCapability::Reasoning),
            .reasoning = claude::model_policy("fable-5-1")->reasoning(),
            .wire = claude::model_policy("fable-5-1")->wire,
            .tier = ModelTier::Powerful,
            .pricing = {10.0, 50.0, 0.25, 12.5},
            .knowledge_cutoff = "2026-06",
            .constraints = kClaudeConstraints,
            .max_tool_calls = 32
        },
        // Claude Fable 5
        {
            .canonical_id = "claude-fable-5",
            .aliases = {"fable-5"},
            .display_name = "Claude Fable 5",
            .provider = "anthropic",
            .context_window = 1'000'000,
            .max_output_tokens = 128'000,
            .max_reasoning_tokens = 0,
            .capabilities = CAP_FULL |
                static_cast<uint32_t>(ModelCapability::PromptCaching) |
                static_cast<uint32_t>(ModelCapability::TokenCounting) |
                static_cast<uint32_t>(ModelCapability::Reasoning),
            .reasoning = claude::model_policy("fable-5")->reasoning(),
            .wire = claude::model_policy("fable-5")->wire,
            .tier = ModelTier::Powerful,
            .pricing = {10.0, 50.0, 1.0, 12.5},
            .knowledge_cutoff = "2026-01",
            .constraints = kClaudeConstraints,
            .max_tool_calls = 32
        },
        // Claude Opus 5
        {
            .canonical_id = "claude-opus-5",
            .aliases = {"opus-5"},
            .display_name = "Claude Opus 5",
            .provider = "anthropic",
            .context_window = 1'000'000,
            .max_output_tokens = 128'000,
            .max_reasoning_tokens = 0,
            .capabilities = CAP_FULL |
                static_cast<uint32_t>(ModelCapability::PromptCaching) |
                static_cast<uint32_t>(ModelCapability::TokenCounting) |
                static_cast<uint32_t>(ModelCapability::Reasoning) |
                static_cast<uint32_t>(ModelCapability::PdfInput) |
                static_cast<uint32_t>(ModelCapability::Citations) |
                static_cast<uint32_t>(ModelCapability::CodeExecution) |
                static_cast<uint32_t>(ModelCapability::Batch) |
                static_cast<uint32_t>(ModelCapability::ContextManagement),
            .reasoning = claude::model_policy("opus-5")->reasoning(),
            .wire = claude::model_policy("opus-5")->wire,
            .tier = ModelTier::Powerful,
            .pricing = {5.0, 25.0, 0.50, 6.25},
            .knowledge_cutoff = "2026-05",
            .constraints = kClaudeConstraints,
            .max_tool_calls = 32
        },
        // Claude Opus 5.6
        {
            .canonical_id = "claude-opus-5-6",
            .aliases = {"opus", "claude-opus", "opus-5-6", "opus-5.6", "claude-opus-5.6"},
            .display_name = "Claude Opus 5.6",
            .provider = "anthropic",
            .context_window = 1'000'000,
            .max_output_tokens = 128'000,
            .max_reasoning_tokens = 0,
            .capabilities = CAP_FULL |
                static_cast<uint32_t>(ModelCapability::PromptCaching) |
                static_cast<uint32_t>(ModelCapability::TokenCounting) |
                static_cast<uint32_t>(ModelCapability::Reasoning) |
                static_cast<uint32_t>(ModelCapability::PdfInput) |
                static_cast<uint32_t>(ModelCapability::Citations) |
                static_cast<uint32_t>(ModelCapability::CodeExecution) |
                static_cast<uint32_t>(ModelCapability::Batch) |
                static_cast<uint32_t>(ModelCapability::ContextManagement),
            .reasoning = claude::model_policy("opus-5-6")->reasoning(),
            .wire = claude::model_policy("opus-5-6")->wire,
            .tier = ModelTier::Powerful,
            .pricing = {4.0, 20.0, 0.20, 5.0},
            .knowledge_cutoff = "2026-10",
            .constraints = kClaudeConstraints,
            .max_tool_calls = 32
        },
        // Claude Opus 5.5
        {
            .canonical_id = "claude-opus-5-5",
            .aliases = {"opus-5-5", "opus-5.5", "claude-opus-5.5"},
            .display_name = "Claude Opus 5.5",
            .provider = "anthropic",
            .context_window = 1'000'000,
            .max_output_tokens = 128'000,
            .max_reasoning_tokens = 0,
            .capabilities = CAP_FULL |
                static_cast<uint32_t>(ModelCapability::PromptCaching) |
                static_cast<uint32_t>(ModelCapability::TokenCounting) |
                static_cast<uint32_t>(ModelCapability::Reasoning) |
                static_cast<uint32_t>(ModelCapability::PdfInput) |
                static_cast<uint32_t>(ModelCapability::Citations) |
                static_cast<uint32_t>(ModelCapability::CodeExecution) |
                static_cast<uint32_t>(ModelCapability::Batch) |
                static_cast<uint32_t>(ModelCapability::ContextManagement),
            .reasoning = claude::model_policy("opus-5-5")->reasoning(),
            .wire = claude::model_policy("opus-5-5")->wire,
            .tier = ModelTier::Powerful,
            .pricing = {4.0, 20.0, 0.20, 5.0},
            .knowledge_cutoff = "2026-06",
            .constraints = kClaudeConstraints,
            .max_tool_calls = 32
        },
        // Claude Sonnet 5
        {
            .canonical_id = "claude-sonnet-5",
            .aliases = {"sonnet-5"},
            .display_name = "Claude Sonnet 5",
            .provider = "anthropic",
            .context_window = 1'000'000,
            .max_output_tokens = 128'000,
            .max_reasoning_tokens = 0,
            .capabilities = CAP_FULL |
                static_cast<uint32_t>(ModelCapability::PromptCaching) |
                static_cast<uint32_t>(ModelCapability::TokenCounting) |
                static_cast<uint32_t>(ModelCapability::Reasoning),
            .reasoning = claude::model_policy("sonnet-5")->reasoning(),
            .wire = claude::model_policy("sonnet-5")->wire,
            .tier = ModelTier::Balanced,
            // Introductory launch pricing is effective through 2026-08-31.
            .pricing = {2.0, 10.0, 0.20, 2.5},
            .knowledge_cutoff = "2026-01",
            .constraints = kClaudeConstraints,
            .max_tool_calls = 32
        },
        {
            .canonical_id = "claude-sonnet-5-6",
            .aliases = {"sonnet", "claude-sonnet", "sonnet-5-6", "sonnet-5.6", "claude-sonnet-5.6"},
            .display_name = "Claude Sonnet 5.6",
            .provider = "anthropic",
            .context_window = 1'000'000,
            .max_output_tokens = 128'000,
            .capabilities = CAP_FULL |
                static_cast<uint32_t>(ModelCapability::PromptCaching) |
                static_cast<uint32_t>(ModelCapability::TokenCounting) |
                static_cast<uint32_t>(ModelCapability::Reasoning),
            .reasoning = claude::model_policy("sonnet-5-6")->reasoning(),
            .wire = claude::model_policy("sonnet-5-6")->wire,
            .tier = ModelTier::Balanced,
            .pricing = {2.0, 10.0, 0.10, 2.5},
            .knowledge_cutoff = "2026-10",
            .constraints = kClaudeConstraints,
            .max_tool_calls = 32
        },
        {
            .canonical_id = "claude-sonnet-5-5",
            .aliases = {"sonnet-5-5", "sonnet-5.5", "claude-sonnet-5.5"},
            .display_name = "Claude Sonnet 5.5",
            .provider = "anthropic",
            .context_window = 1'000'000,
            .max_output_tokens = 128'000,
            .capabilities = CAP_FULL |
                static_cast<uint32_t>(ModelCapability::PromptCaching) |
                static_cast<uint32_t>(ModelCapability::TokenCounting) |
                static_cast<uint32_t>(ModelCapability::Reasoning),
            .reasoning = claude::model_policy("sonnet-5-5")->reasoning(),
            .wire = claude::model_policy("sonnet-5-5")->wire,
            .tier = ModelTier::Balanced,
            .pricing = {2.0, 10.0, 0.10, 2.5},
            .knowledge_cutoff = "2026-06",
            .constraints = kClaudeConstraints,
            .max_tool_calls = 32
        },
        {
            .canonical_id = "claude-haiku-5-5",
            .aliases = {"haiku", "claude-haiku", "haiku-5-5", "haiku-5.5", "claude-haiku-5.5"},
            .display_name = "Claude Haiku 5.5",
            .provider = "anthropic",
            .context_window = 1'000'000,
            .max_output_tokens = 128'000,
            .capabilities = CAP_FULL |
                static_cast<uint32_t>(ModelCapability::PromptCaching) |
                static_cast<uint32_t>(ModelCapability::TokenCounting) |
                static_cast<uint32_t>(ModelCapability::Reasoning),
            .reasoning = claude::model_policy("haiku-5-5")->reasoning(),
            .wire = claude::model_policy("haiku-5-5")->wire,
            .tier = ModelTier::Fast,
            .pricing = {0.10, 0.50, 0.01, 0.125, ModelPricing::LongContext{100000, 0.50, 2.50, 0.05, 0.625}},
            .knowledge_cutoff = "2026-06",
            .constraints = kClaudeConstraints,
            .max_tool_calls = 32
        },
        // Claude Haiku 4.5
        {
            .canonical_id = "claude-haiku-4-5",
            .aliases = {"haiku-4.5", "haiku-4-5"},
            .display_name = "Claude Haiku 4.5",
            .provider = "anthropic",
            .context_window = 200000,
            .max_output_tokens = 64000,
            .max_reasoning_tokens = 0,
            .capabilities = CAP_FULL |
                static_cast<uint32_t>(ModelCapability::PromptCaching) |
                static_cast<uint32_t>(ModelCapability::TokenCounting) |
                static_cast<uint32_t>(ModelCapability::Reasoning),
            .reasoning = kClaudeBudgetOnlyReasoning,
            .tier = ModelTier::Fast,
            .pricing = {1.0, 5.0, 0.10, 1.25},
            .knowledge_cutoff = "2025-02",
            .constraints = kClaudeConstraints,
            .max_tool_calls = 32
        },
        // Claude Opus 4.8
        {
            .canonical_id = "claude-opus-4-8",
            .aliases = {"opus-4.8", "opus-4-8"},
            .display_name = "Claude Opus 4.8",
            .provider = "anthropic",
            .context_window = 200000,
            .max_output_tokens = 32000,
            .max_reasoning_tokens = 0,
            .capabilities = CAP_FULL |
                static_cast<uint32_t>(ModelCapability::PromptCaching) |
                static_cast<uint32_t>(ModelCapability::TokenCounting) |
                static_cast<uint32_t>(ModelCapability::Reasoning),
            .reasoning = claude::model_policy("opus-4-8")->reasoning(),
            .wire = claude::model_policy("opus-4-8")->wire,
            .tier = ModelTier::Powerful,
            .pricing = {5.0, 25.0, 0.50, 6.25},
            .knowledge_cutoff = "2026-03",
            .constraints = kClaudeConstraints,
            .max_tool_calls = 32
        },
    };
}

// GPT-5.6 and later accept `prompt_cache_options` on the Responses API: a
// 30-minute default lifetime, or 12 hours on request.
// https://developers.openai.com/api/docs/guides/prompt-caching
constexpr ModelWireConstraints kSelectableCacheLifetime{.prompt_cache_ttl_selectable = true};

[[nodiscard]] ModelInfo make_gpt56_model(
    std::string canonical_id,
    std::vector<std::string> aliases,
    std::string display_name,
    ModelPricing pricing) {
    const ReasoningCapabilities efforts = ReasoningCapability::Effort
        | ReasoningCapability::XHighEffort
        | ReasoningCapability::MaxEffort
        | ReasoningCapability::Disable;
    return ModelInfo{
        .canonical_id = std::move(canonical_id),
        .aliases = std::move(aliases),
        .display_name = std::move(display_name),
        .provider = "openai",
        .context_window = 1'050'000,
        .max_output_tokens = 128'000,
        .max_reasoning_tokens = 128'000,
        .capabilities = CAP_FULL |
            static_cast<uint32_t>(ModelCapability::Reasoning) |
            static_cast<uint32_t>(ModelCapability::PromptCaching),
        .reasoning = ModelReasoningProfile{
            .effort = efforts,
            .complete = true,
        },
        .wire = kSelectableCacheLifetime,
        .tier = ModelTier::Reasoning,
        .tool_mode = CatalogToolMode::CodeModeOnly,
        .web_search_tool_type = WebSearchToolType::TextAndImage,
        .pricing = pricing,
        .knowledge_cutoff = "2026-02-16",
        .constraints = kStandardConstraints,
    };
}

// The GPT-6 generation, as the Codex CLI bundles it (codex-rs
// models-manager/models.json, revision ee344ca). Upstream publishes the
// window and the ceiling a configuration may ask for and the effort ladder;
// it publishes neither an output limit nor a price, so Filo leaves both
// unset rather than invent them.
//
// Only model facts live on a curated card. The deployment facts upstream
// bundles with them (Responses Lite, the default verbosity, the service
// tiers, `supports_reasoning_effort_updates`) belong to the serving
// endpoint, and the live catalog publishes them there.
constexpr int32_t kCodexGpt6ContextWindow = 272'000;
constexpr int32_t kCodexGpt6MaxContextWindow = 872'000;

[[nodiscard]] ModelInfo make_gpt6_model(
    std::string canonical_id,
    std::vector<std::string> aliases,
    std::string display_name,
    int32_t context_window,
    std::string default_effort,
    bool offers_ultra) {
    ReasoningCapabilities efforts = ReasoningCapability::Effort
        | ReasoningCapability::XHighEffort
        | ReasoningCapability::MaxEffort;
    std::vector<std::string> supported_efforts = {
        "low", "medium", "high", "xhigh", "max"};
    if (offers_ultra) {
        efforts = efforts | ReasoningCapability::UltraEffort;
        supported_efforts.emplace_back("ultra");
    }
    return ModelInfo{
        .canonical_id = std::move(canonical_id),
        .aliases = std::move(aliases),
        .display_name = std::move(display_name),
        .provider = "openai",
        .context_window = context_window,
        .max_context_window = kCodexGpt6MaxContextWindow,
        .capabilities = CAP_FULL |
            static_cast<uint32_t>(ModelCapability::Reasoning) |
            static_cast<uint32_t>(ModelCapability::PromptCaching),
        .reasoning = ModelReasoningProfile{
            .effort = efforts,
            .complete = true,
            .catalog_default_effort = std::move(default_effort),
            .supported_efforts = std::move(supported_efforts),
        },
        .wire = kSelectableCacheLifetime,
        .tier = ModelTier::Reasoning,
        .tool_mode = CatalogToolMode::CodeModeOnly,
        .web_search_tool_type = WebSearchToolType::TextAndImage,
        .constraints = kStandardConstraints,
    };
}

// GPT-6.2 as the Codex CLI bundles it (codex-rs models-manager/models.json,
// rust-v0.170.0, identical to main). Sol is the default model: 500k window,
// priority 1. Astra is 272k. Both may be configured up to 872k, and both
// offer `ultra`, which the client drives at `xhigh` with multi-agent v2
// delegation.
//
// The public model pages publish a 1,050,000 window, 128k output, and the
// prices below. The CLI does not use that window: the bundled catalog is
// what it serves for ChatGPT and for API-key sessions. Filo follows the
// client for the window and the effort ladder, and keeps the published
// prices, output cap, and knowledge cutoffs, which the catalog does not
// carry. The API rejects reasoning effort `none`. Above 272k input tokens
// the whole request is billed at double the input and cache rates and 1.5x
// output. Deployment facts (Responses Lite, verbosity low, reasoning summary
// none, the priority service tier, durable effort updates) stay off this
// card. CodexResponsesProtocol applies the bundled values when the live
// catalog has not published them, which is how the CLI behaves before a
// rich /models response replaces its seed.
// https://developers.openai.com/api/docs/models/gpt-6.2-sol
// https://developers.openai.com/api/docs/models/gpt-6.2-astra
constexpr int32_t kGpt62MaxOutputTokens = 128'000;
constexpr int32_t kGpt62LongContextThreshold = 272'000;

[[nodiscard]] ModelPricing gpt62_text_pricing(
    double input, double output, double cached_input, double cache_write) {
    return ModelPricing{
        input,
        output,
        cached_input,
        cache_write,
        ModelPricing::LongContext{
            kGpt62LongContextThreshold,
            input * 2,
            output * 1.5,
            cached_input * 2,
            cache_write * 2,
        },
    };
}

[[nodiscard]] ModelInfo make_gpt62_model(
    std::string canonical_id,
    std::vector<std::string> aliases,
    std::string display_name,
    int32_t context_window,
    ModelPricing pricing,
    std::string knowledge_cutoff) {
    ModelInfo info = make_gpt6_model(
        std::move(canonical_id),
        std::move(aliases),
        std::move(display_name),
        context_window,
        "low",
        /*offers_ultra=*/true);
    info.max_output_tokens = kGpt62MaxOutputTokens;
    info.max_reasoning_tokens = kGpt62MaxOutputTokens;
    info.pricing = std::move(pricing);
    info.knowledge_cutoff = std::move(knowledge_cutoff);
    // codex-rs ModelInfo::resolve_reasoning_effort: `ultra` is not a wire
    // value. These models drive it at multi_agent_reasoning_effort (`xhigh`)
    // and switch a v2 model to proactive delegation.
    info.reasoning.ultra = UltraEffortProfile{
        .effort = "xhigh",
        .proactive_delegation = true,
        .explicit_delegation = true,
    };
    // codex-rs models.json gpt-6.2-sol / gpt-6.2-astra: the async user
    // messaging tools their instructions name, and the clock.
    info.experimental_supported_tools = {"request_user_input_async", "send_message_to_user_async",
                                         "clock"};
    // GPT-6.2 bills a top-level `instructions` field at the full input rate on
    // every request, API key and ChatGPT sign-in alike, while the same text as
    // a leading developer message caches; GPT-6.1 caches both
    // (github.com/openai/codex/issues/62312).
    info.wire.instructions_uncached = true;
    return info;
}

// GPT-6.3 Astra as the Codex CLI bundles it (codex-rs models-manager/
// models.json, rust-v0.177.2): the GPT-6.2 card with the same window,
// ceiling, prices and cutoff, plus audio input and the `persistent` effort
// ("Keep working on long-running tasks"), which is not a reasoning level:
// the wire resolves it per endpoint (OpenAIResponsesProtocol).
// https://developers.openai.com/api/docs/models/gpt-6.3-astra
[[nodiscard]] ModelInfo make_gpt63_astra_model() {
    ModelInfo info = make_gpt62_model(
        "gpt-6.3-astra",
        {"gpt-6.3"},
        "GPT-6.3-Astra",
        272'000,
        gpt62_text_pricing(8.0, 40.0, 0.40, 10.0),
        "2026-05-18");
    info.capabilities |= static_cast<uint32_t>(ModelCapability::AudioInput);
    info.reasoning.effort = info.reasoning.effort | ReasoningCapability::PersistentEffort;
    info.reasoning.supported_efforts.emplace_back(kPersistentEffort);
    // The row's own list (codex-rs models.json). Filo does not act on
    // `literature_search_query` (CodexPromptFraming) or on
    // `multi_agent_v2_in_code_mode`, which codex-rs core reads nowhere; a
    // script already reaches `task`.
    info.experimental_supported_tools = {"request_user_input_async", "send_message_to_user_async",
                                         "clock", "literature_search_query",
                                         "multi_agent_v2_in_code_mode"};
    return info;
}

// OpenAI models (updated December 2026)
std::vector<ModelInfo> build_openai_catalog() {
    return {
        make_gpt63_astra_model(),
        make_gpt62_model(
            "gpt-6.2-sol",
            {"gpt-6.2"},
            "GPT-6.2-Sol",
            500'000,
            gpt62_text_pricing(2.0, 10.0, 0.10, 2.50),
            "2026-06-01"),
        make_gpt62_model(
            "gpt-6.2-astra",
            {},
            "GPT-6.2-Astra",
            272'000,
            gpt62_text_pricing(8.0, 40.0, 0.40, 10.0),
            "2026-05-18"),
        make_gpt6_model(
            "gpt-6.1-sol",
            {"gpt-6.1"},
            "GPT-6.1 Sol",
            500'000,
            "low",
            /*offers_ultra=*/true),
        make_gpt6_model(
            "gpt-6.1-terra",
            {},
            "GPT-6.1 Terra",
            500'000,
            "low",
            /*offers_ultra=*/true),
        make_gpt6_model(
            "gpt-6-astra",
            {},
            "GPT-6 Astra",
            kCodexGpt6ContextWindow,
            "low",
            /*offers_ultra=*/true),
        make_gpt6_model(
            "gpt-6-sol",
            {},
            "GPT-6 Sol",
            kCodexGpt6ContextWindow,
            "medium",
            /*offers_ultra=*/false),
        make_gpt6_model(
            "gpt-6-luna",
            {},
            "GPT-6 Luna",
            kCodexGpt6ContextWindow,
            "medium",
            /*offers_ultra=*/false),
        make_gpt56_model(
            "gpt-5.6-sol",
            {"gpt-5.6", "gpt5"},
            "GPT-5.6 Sol",
            {5.00, 30.00, 0.50, 6.25}),
        make_gpt56_model(
            "gpt-5.6-terra",
            {},
            "GPT-5.6 Terra",
            {2.50, 15.00, 0.25, 3.125}),
        make_gpt56_model(
            "gpt-5.6-luna",
            {},
            "GPT-5.6 Luna",
            {1.00, 6.00, 0.10, 1.25}),
        // Retained for existing configurations and explicit older-model use.
        {
            .canonical_id = "gpt-5.4",
            .aliases = {"gpt-5.4-latest"},
            .display_name = "GPT-5.4",
            .provider = "openai",
            .context_window = 200000,
            .max_output_tokens = 100000,
            .max_reasoning_tokens = 25000,
            .capabilities = CAP_FULL |
                static_cast<uint32_t>(ModelCapability::Reasoning) |
                static_cast<uint32_t>(ModelCapability::Logprobs),
            .tier = ModelTier::Reasoning,
            .pricing = {2.50, 10.0, 1.25, -1.0},
            .knowledge_cutoff = "2024-06",
            .constraints = kStandardConstraints,
        },
        // GPT-4o
        {
            .canonical_id = "gpt-4o-2024-08-06",
            .aliases = {"gpt-4o", "4o"},
            .display_name = "GPT-4o",
            .provider = "openai",
            .context_window = 128000,
            .max_output_tokens = 16384,
            .capabilities = CAP_FULL |
                static_cast<uint32_t>(ModelCapability::Logprobs),
            .tier = ModelTier::Powerful,
            .pricing = {2.50, 10.0, 1.25, -1.0},  // cached input at half price
            .knowledge_cutoff = "2023-10",
            .constraints = kStandardConstraints,
        },
        // GPT-4o Mini
        {
            .canonical_id = "gpt-4o-mini-2024-07-18",
            .aliases = {"gpt-4o-mini", "4o-mini", "mini"},
            .display_name = "GPT-4o Mini",
            .provider = "openai",
            .context_window = 128000,
            .max_output_tokens = 16384,
            .capabilities = CAP_FULL |
                static_cast<uint32_t>(ModelCapability::Logprobs),
            .tier = ModelTier::Fast,
            .pricing = {0.15, 0.60, 0.075, -1.0},
            .knowledge_cutoff = "2023-10",
            .constraints = kStandardConstraints,
        },
        // o3 Mini (reasoning model)
        {
            .canonical_id = "o3-mini-2025-01-31",
            .aliases = {"o3-mini", "o3mini"},
            .display_name = "o3 Mini",
            .provider = "openai",
            .context_window = 200000,
            .max_output_tokens = 100000,
            .max_reasoning_tokens = 25000,
            .capabilities = CAP_TOOLS | CAP_JSON |
                static_cast<uint32_t>(ModelCapability::Reasoning),
            .tier = ModelTier::Reasoning,
            .pricing = {1.10, 4.40, 0.55, -1.0},
            .knowledge_cutoff = "2023-10",
            .constraints = kStandardConstraints,
        },
        // o1 (reasoning model)
        {
            .canonical_id = "o1-2024-12-17",
            .aliases = {"o1"},
            .display_name = "o1",
            .provider = "openai",
            .context_window = 200000,
            .max_output_tokens = 100000,
            .max_reasoning_tokens = 25000,
            .capabilities = CAP_TOOLS | CAP_JSON |
                static_cast<uint32_t>(ModelCapability::Reasoning),
            .tier = ModelTier::Reasoning,
            .pricing = {15.0, 60.0, 7.50, -1.0},
            .knowledge_cutoff = "2023-10",
            .constraints = [] {
                ParameterConstraints c;
                c.temperature = {0.0, 2.0};
                return c;
            }(),
        },
        // GPT-4 Turbo
        {
            .canonical_id = "gpt-4-turbo-2024-04-09",
            .aliases = {"gpt-4-turbo", "gpt-4-turbo-preview"},
            .display_name = "GPT-4 Turbo",
            .provider = "openai",
            .context_window = 128000,
            .max_output_tokens = 4096,
            .capabilities = CAP_FULL,
            .tier = ModelTier::Powerful,
            .pricing = {10.0, 30.0, -1.0, -1.0},
            .knowledge_cutoff = "2023-12",
            .constraints = kStandardConstraints,
        },
        // GPT-3.5 Turbo
        {
            .canonical_id = "gpt-3.5-turbo-0125",
            .aliases = {"gpt-3.5-turbo", "gpt-3.5"},
            .display_name = "GPT-3.5 Turbo",
            .provider = "openai",
            .context_window = 16385,
            .max_output_tokens = 4096,
            .capabilities = CAP_TOOLS | CAP_JSON |
                static_cast<uint32_t>(ModelCapability::SystemPrompts),
            .tier = ModelTier::Fast,
            .pricing = {0.50, 1.50, -1.0, -1.0},
            .knowledge_cutoff = "2021-09",
            .constraints = kStandardConstraints,
        },
    };
}

// Mistral API models (updated December 2026, mistral-vibe 3.2.9).
std::vector<ModelInfo> build_mistral_catalog() {
    constexpr ModelCapabilities CAP_MISTRAL_REASONING =
        CAP_FULL
        | static_cast<uint32_t>(ModelCapability::Reasoning)
        | static_cast<uint32_t>(ModelCapability::PromptCaching);

    return {
        {
            // Vibe's default model (DEFAULT_ACTIVE_MODEL_CONFIG).
            .canonical_id = "mistral-large-4-0",
            .aliases = {"mistral-large-4"},
            .display_name = "Mistral Large 4",
            .provider = "mistral",
            .context_window = 1'048'576,
            .capabilities = CAP_MISTRAL_REASONING,
            .tier = ModelTier::Reasoning,
            .pricing = {0.70, 2.10, 0.07, -1.0},
            .constraints = kStandardConstraints,
        },
        {
            .canonical_id = "mistral-vibe-cli-latest",
            .aliases = {
                "mistral-medium-3.5",
                "mistral-medium-3-5",
                "mistral-medium-2604",
                "mistral-medium-latest",
            },
            .display_name = "Mistral Medium 3.5 (Vibe)",
            .provider = "mistral",
            .context_window = 262'144,
            .capabilities = CAP_MISTRAL_REASONING,
            .tier = ModelTier::Reasoning,
            .pricing = {1.50, 7.50, 0.15, -1.0},
            .constraints = kStandardConstraints,
        },
        {
            .canonical_id = "mistral-small-2603",
            .aliases = {"mistral-small-latest"},
            .display_name = "Mistral Small 4",
            .provider = "mistral",
            .context_window = 256'000,
            .capabilities = CAP_MISTRAL_REASONING,
            .tier = ModelTier::Reasoning,
            .pricing = {0.15, 0.60, -1.0, -1.0},
            .constraints = kStandardConstraints,
        },
        {
            .canonical_id = "mistral-large-2512",
            .aliases = {"mistral-large-latest", "mistral-large", "mistral"},
            .display_name = "Mistral Large 3",
            .provider = "mistral",
            .context_window = 256'000,
            .capabilities = CAP_FULL,
            .tier = ModelTier::Powerful,
            .pricing = {0.50, 1.50, -1.0, -1.0},
            .constraints = kStandardConstraints,
        },
        {
            .canonical_id = "ministral-8b-2512",
            .aliases = {"ministral-8b-latest"},
            .display_name = "Ministral 3 8B",
            .provider = "mistral",
            .context_window = 256'000,
            .capabilities = CAP_FULL,
            .tier = ModelTier::Fast,
            .pricing = {0.15, 0.15, -1.0, -1.0},
            .constraints = kStandardConstraints,
        },
        {
            .canonical_id = "codestral-2508",
            .aliases = {"codestral-latest"},
            .display_name = "Codestral",
            .provider = "mistral",
            .context_window = 128'000,
            .capabilities = CAP_TOOLS | CAP_JSON,
            .tier = ModelTier::Fast,
            .pricing = {0.30, 0.90, -1.0, -1.0},
            .constraints = kStandardConstraints,
        },
    };
}

// Xiaomi MiMo models (updated October 2026).
std::vector<ModelInfo> build_mimo_catalog() {
    // Every MiMo model reasons by default and streams `reasoning_content`.
    constexpr ModelCapabilities CAP_MIMO_TEXT =
        CAP_TOOLS | CAP_JSON
        | static_cast<uint32_t>(ModelCapability::Reasoning)
        | static_cast<uint32_t>(ModelCapability::PromptCaching);

    // Chat Completions documents image, audio and video parts, no PDF.
    constexpr ModelCapabilities CAP_MIMO_MULTIMODAL =
        CAP_MIMO_TEXT
        | static_cast<uint32_t>(ModelCapability::Vision)
        | static_cast<uint32_t>(ModelCapability::VideoInput)
        | static_cast<uint32_t>(ModelCapability::AudioInput);

    return {
        {
            .canonical_id = "mimo-v2.6-pro",
            .aliases = {"mimo-v2-6-pro", "mimo"},
            .display_name = "MiMo V2.6 Pro",
            .provider = "mimo",
            .context_window = 1'048'576,
            .max_output_tokens = 131'072,
            .max_reasoning_tokens = 131'072,
            .capabilities = CAP_MIMO_MULTIMODAL,
            .tier = ModelTier::Reasoning,
            .pricing = {0.435, 0.87, 0.0036, -1.0},
            .knowledge_cutoff = "2024-12",
            .constraints = kStandardConstraints,
        },
        {
            .canonical_id = "mimo-v2.6-flash",
            .aliases = {"mimo-v2-6-flash"},
            .display_name = "MiMo V2.6 Flash",
            .provider = "mimo",
            .context_window = 1'048'576,
            .max_output_tokens = 131'072,
            .max_reasoning_tokens = 131'072,
            .capabilities = CAP_MIMO_MULTIMODAL,
            .tier = ModelTier::Fast,
            .pricing = {0.14, 0.28, 0.0028, -1.0},
            .knowledge_cutoff = "2024-12",
            .constraints = kStandardConstraints,
        },
        {
            .canonical_id = "mimo-v2.6-pro-ultraspeed",
            .aliases = {"mimo-v2-6-pro-ultraspeed"},
            .display_name = "MiMo V2.6 Pro UltraSpeed",
            .provider = "mimo",
            .context_window = 1'048'576,
            .max_output_tokens = 131'072,
            .max_reasoning_tokens = 131'072,
            .capabilities = CAP_MIMO_MULTIMODAL,
            .tier = ModelTier::Reasoning,
            .pricing = {4.35, 8.70, 0.036, -1.0},
            .knowledge_cutoff = "2024-12",
            .constraints = kStandardConstraints,
        },
    };
}

// Kimi models (Moonshot AI)
std::vector<ModelInfo> build_kimi_catalog() {
    constexpr ModelCapabilities CAP_KIMI_MULTIMODAL =
        CAP_FULL | static_cast<uint32_t>(ModelCapability::VideoInput);
    // Moonshot documents no completion ceiling below the context window:
    // `max_completion_tokens` accepts up to the window and the API lowers it
    // on overflow. KimiProtocol::prepare_request clamps it to the room left
    // after the prompt, exactly like kimi-code's resolveMaxCompletionCap.
    constexpr int32_t K3_WINDOW = 1'048'576;
    constexpr int32_t K2_WINDOW = 262'144;
    return {
        {
            .canonical_id = "kimi-k3.1-pro",
            .aliases = {"k3.1-pro"},
            .display_name = "Kimi K3.1 Pro",
            .provider = "kimi",
            .context_window = K3_WINDOW,
            .max_output_tokens = K3_WINDOW,
            .max_reasoning_tokens = K3_WINDOW,
            .capabilities = CAP_KIMI_MULTIMODAL
                | static_cast<uint32_t>(ModelCapability::Reasoning),
            .tier = ModelTier::Reasoning,
            .constraints = kStandardConstraints,
        },
        {
            .canonical_id = "kimi-k3.1-pro-highspeed",
            .aliases = {"k3.1-pro-highspeed"},
            .display_name = "Kimi K3.1 Pro HighSpeed",
            .provider = "kimi",
            .context_window = K3_WINDOW,
            .max_output_tokens = K3_WINDOW,
            .max_reasoning_tokens = K3_WINDOW,
            .capabilities = CAP_KIMI_MULTIMODAL
                | static_cast<uint32_t>(ModelCapability::Reasoning),
            .tier = ModelTier::Fast,
            .constraints = kStandardConstraints,
        },
        {
            .canonical_id = "kimi-k3",
            .aliases = {},
            .display_name = "Kimi K3",
            .provider = "kimi",
            .context_window = K3_WINDOW,
            .max_output_tokens = K3_WINDOW,
            .max_reasoning_tokens = K3_WINDOW,
            .capabilities = CAP_KIMI_MULTIMODAL
                | static_cast<uint32_t>(ModelCapability::Reasoning),
            .tier = ModelTier::Reasoning,
            .constraints = kStandardConstraints,
        },
        {
            .canonical_id = "k3",
            .aliases = {},
            .display_name = "Kimi K3 (Kimi Code)",
            .provider = "kimi",
            .context_window = K3_WINDOW,
            .max_output_tokens = K3_WINDOW,
            .max_reasoning_tokens = K3_WINDOW,
            .capabilities = CAP_KIMI_MULTIMODAL
                | static_cast<uint32_t>(ModelCapability::Reasoning),
            .tier = ModelTier::Reasoning,
            .constraints = kStandardConstraints,
        },
        {
            .canonical_id = "k3-256k",
            .aliases = {},
            .display_name = "Kimi K3 256K (Kimi Code)",
            .provider = "kimi",
            .context_window = K2_WINDOW,
            .max_output_tokens = K2_WINDOW,
            .max_reasoning_tokens = K2_WINDOW,
            .capabilities = CAP_FULL
                | static_cast<uint32_t>(ModelCapability::Reasoning),
            .tier = ModelTier::Reasoning,
            .constraints = kStandardConstraints,
        },
        {
            .canonical_id = "k3.2-flash",
            .aliases = {},
            .display_name = "Kimi K3.2 Flash (Kimi Code)",
            .provider = "kimi",
            .context_window = K3_WINDOW,
            .max_output_tokens = K3_WINDOW,
            .max_reasoning_tokens = K3_WINDOW,
            .capabilities = CAP_KIMI_MULTIMODAL
                | static_cast<uint32_t>(ModelCapability::Reasoning),
            .tier = ModelTier::Fast,
            .constraints = kStandardConstraints,
        },
        {
            .canonical_id = "kimi-k2.7-code",
            .aliases = {"k2.7-code"},
            .display_name = "Kimi K2.7 Code",
            .provider = "kimi",
            .context_window = K2_WINDOW,
            .max_output_tokens = K2_WINDOW,
            .capabilities = CAP_KIMI_MULTIMODAL | static_cast<uint32_t>(ModelCapability::Reasoning),
            .tier = ModelTier::Balanced,
            .pricing = {0.95, 4.0, 0.19, -1.0},
            .knowledge_cutoff = "2026-06",
            .constraints = kStandardConstraints,
        },
        {
            .canonical_id = "kimi-k2.7-code-highspeed",
            .aliases = {},
            .display_name = "Kimi K2.7 Code HighSpeed",
            .provider = "kimi",
            .context_window = K2_WINDOW,
            .max_output_tokens = K2_WINDOW,
            .capabilities = CAP_KIMI_MULTIMODAL
                | static_cast<uint32_t>(ModelCapability::Reasoning),
            .tier = ModelTier::Fast,
            .knowledge_cutoff = "2026-06",
            .constraints = kStandardConstraints,
        },
        {
            .canonical_id = "kimi-k2.6",
            .aliases = {"kimi-k2-6", "k2.6"},
            .display_name = "Kimi K2.6",
            .provider = "kimi",
            .context_window = K2_WINDOW,
            .max_output_tokens = K2_WINDOW,
            .capabilities = CAP_KIMI_MULTIMODAL,
            .tier = ModelTier::Balanced,
            .pricing = {5.0, 20.0, -1.0, -1.0},
            .knowledge_cutoff = "2026-04",
            .constraints = kStandardConstraints,
        },
        {
            .canonical_id = "kimi-k2.5",
            .aliases = {"kimi-k2-5", "k2.5"},
            .display_name = "Kimi K2.5 (deprecated)",
            .provider = "kimi",
            .context_window = K2_WINDOW,
            .max_output_tokens = K2_WINDOW,
            .capabilities = CAP_KIMI_MULTIMODAL,
            .tier = ModelTier::Balanced,
            .pricing = {5.0, 20.0, -1.0, -1.0},
            .knowledge_cutoff = "2024-06",
            .constraints = kStandardConstraints,
        },
        {
            .canonical_id = "kimi-for-coding",
            .aliases = {},
            .display_name = "Kimi for Coding",
            .provider = "kimi",
            .context_window = K2_WINDOW,
            .max_output_tokens = K2_WINDOW,
            .capabilities = CAP_KIMI_MULTIMODAL,
            .tier = ModelTier::Balanced,
            .pricing = {5.0, 20.0, -1.0, -1.0},
            .knowledge_cutoff = "2024-06",
            .constraints = kStandardConstraints,
        },
        {
            .canonical_id = "kimi-for-coding-highspeed",
            .aliases = {},
            .display_name = "Kimi for Coding HighSpeed",
            .provider = "kimi",
            .context_window = K2_WINDOW,
            .max_output_tokens = K2_WINDOW,
            .capabilities = CAP_KIMI_MULTIMODAL
                | static_cast<uint32_t>(ModelCapability::Reasoning),
            .tier = ModelTier::Fast,
            .knowledge_cutoff = "2026-06",
            .constraints = kStandardConstraints,
        },
        {
            .canonical_id = "kimi-k2",
            .aliases = {},
            .display_name = "Kimi K2 (deprecated)",
            .provider = "kimi",
            .context_window = K2_WINDOW,
            .max_output_tokens = K2_WINDOW,
            .capabilities = CAP_KIMI_MULTIMODAL,
            .tier = ModelTier::Balanced,
            .pricing = {5.0, 20.0, -1.0, -1.0},
            .knowledge_cutoff = "2024-06",
            .constraints = kStandardConstraints,
        },
        // Generic fallback for other kimi models
        {
            .canonical_id = "kimi-default",
            .aliases = {"kimi-"},
            .display_name = "Kimi (Generic)",
            .provider = "kimi",
            .context_window = 128000,
            .max_output_tokens = 4096,
            .capabilities = CAP_KIMI_MULTIMODAL,
            .tier = ModelTier::Balanced,
            .pricing = {3.0, 12.0, -1.0, -1.0},
            .knowledge_cutoff = "2024-01",
            .constraints = kStandardConstraints,
        },
    };
}

// Z.ai GLM models.
std::vector<ModelInfo> build_zai_catalog() {
    constexpr ModelCapabilities CAP_GLM =
        CAP_TOOLS | CAP_JSON |
        static_cast<uint32_t>(ModelCapability::Reasoning);

    return {
        {
            .canonical_id = "glm-5.3",
            .aliases = {},
            .display_name = "GLM-5.3",
            .provider = "zai",
            .context_window = 1'000'000,
            .max_output_tokens = 128'000,
            .max_reasoning_tokens = 64'000,
            .capabilities = CAP_GLM,
            .tier = ModelTier::Reasoning,
            .pricing = {0.0, 0.0, -1.0, -1.0},
            .knowledge_cutoff = "2026-04",
            .constraints = kStandardConstraints,
        },
        {
            .canonical_id = "glm-5.3-flash",
            .aliases = {"glm-5.3-flash-latest"},
            .display_name = "GLM-5.3 Flash",
            .provider = "zai",
            .context_window = 1'000'000,
            .max_output_tokens = 128'000,
            .max_reasoning_tokens = 64'000,
            .capabilities = CAP_GLM |
                static_cast<uint32_t>(ModelCapability::Vision) |
                static_cast<uint32_t>(ModelCapability::VideoInput) |
                static_cast<uint32_t>(ModelCapability::PdfInput),
            .tier = ModelTier::Fast,
            .pricing = {0.0, 0.0, -1.0, -1.0},
            .knowledge_cutoff = "2026-04",
            .constraints = kStandardConstraints,
        },
        {
            .canonical_id = "glm-5.2",
            .aliases = {},
            .display_name = "GLM-5.2",
            .provider = "zai",
            .context_window = 1'000'000,
            .max_output_tokens = 128'000,
            .max_reasoning_tokens = 64'000,
            .capabilities = CAP_GLM,
            .tier = ModelTier::Reasoning,
            .pricing = {0.0, 0.0, -1.0, -1.0},
            .knowledge_cutoff = "2026-04",
            .constraints = kStandardConstraints,
        },
        {
            .canonical_id = "glm-5-turbo",
            .aliases = {"glm-5-turbo-latest"},
            .display_name = "GLM-5 Turbo",
            .provider = "zai",
            .context_window = 200'000,
            .max_output_tokens = 64'000,
            .max_reasoning_tokens = 64'000,
            .capabilities = CAP_GLM,
            .tier = ModelTier::Reasoning,
            .pricing = {0.0, 0.0, -1.0, -1.0},
            .knowledge_cutoff = "2026-04",
            .constraints = kStandardConstraints,
        },
        {
            .canonical_id = "glm-5.1",
            .aliases = {},
            .display_name = "GLM-5.1",
            .provider = "zai",
            .context_window = 200'000,
            .max_output_tokens = 64'000,
            .max_reasoning_tokens = 64'000,
            .capabilities = CAP_GLM,
            .tier = ModelTier::Reasoning,
            .pricing = {0.0, 0.0, -1.0, -1.0},
            .knowledge_cutoff = "2026-04",
            .constraints = kStandardConstraints,
        },
        {
            .canonical_id = "glm-4.7",
            .aliases = {},
            .display_name = "GLM-4.7",
            .provider = "zai",
            .context_window = 200'000,
            .max_output_tokens = 64'000,
            .capabilities = CAP_TOOLS | CAP_JSON,
            .tier = ModelTier::Balanced,
            .pricing = {0.0, 0.0, -1.0, -1.0},
            .knowledge_cutoff = "2025-12",
            .constraints = kStandardConstraints,
        },
        {
            .canonical_id = "glm-4.5-air",
            .aliases = {"glm-4.5-air-latest"},
            .display_name = "GLM-4.5 Air",
            .provider = "zai",
            .context_window = 200'000,
            .max_output_tokens = 64'000,
            .capabilities = CAP_TOOLS | CAP_JSON,
            .tier = ModelTier::Fast,
            .pricing = {0.0, 0.0, -1.0, -1.0},
            .knowledge_cutoff = "2025-07",
            .constraints = kStandardConstraints,
        },
    };
}

// Gemini models (Google)
std::vector<ModelInfo> build_gemini_catalog() {
    // Every Gemini model also hears audio (ai.google.dev audio understanding).
    constexpr ModelCapabilities CAP_GEMINI =
        CAP_FULL |
        static_cast<uint32_t>(ModelCapability::PromptCaching) |
        static_cast<uint32_t>(ModelCapability::TokenCounting) |
        static_cast<uint32_t>(ModelCapability::AudioInput);

    return {
        {
            .canonical_id = "gemini-3.1-pro-preview",
            .aliases = {"auto-gemini-3"},
            .display_name = "Gemini 3.1 Pro Preview",
            .provider = "gemini",
            .context_window = 1'048'576,
            .max_output_tokens = 65'536,
            .capabilities = CAP_GEMINI,
            .tier = ModelTier::Powerful,
            .pricing = {1.25, 10.0, -1.0, -1.0},
            .knowledge_cutoff = "2025-01",
            .constraints = [] {
                ParameterConstraints c;
                c.temperature = {0.0, 2.0};
                return c;
            }(),
        },
        {
            .canonical_id = "gemini-3.1-pro-preview-customtools",
            .aliases = {},
            .display_name = "Gemini 3.1 Pro Preview (Custom Tools)",
            .provider = "gemini",
            .context_window = 1'048'576,
            .max_output_tokens = 65'536,
            .capabilities = CAP_GEMINI,
            .tier = ModelTier::Powerful,
            .pricing = {1.25, 10.0, -1.0, -1.0},
            .knowledge_cutoff = "2025-01",
            .constraints = kStandardConstraints,
        },
        {
            .canonical_id = "gemini-3-pro-preview",
            .aliases = {},
            .display_name = "Gemini 3 Pro Preview",
            .provider = "gemini",
            .context_window = 1'048'576,
            .max_output_tokens = 65'536,
            .capabilities = CAP_GEMINI,
            .tier = ModelTier::Powerful,
            .pricing = {1.25, 10.0, -1.0, -1.0},
            .knowledge_cutoff = "2025-01",
            .constraints = kStandardConstraints,
        },
        {
            .canonical_id = "gemini-3-flash-preview",
            .aliases = {},
            .display_name = "Gemini 3 Flash Preview",
            .provider = "gemini",
            .context_window = 1'048'576,
            .max_output_tokens = 65'536,
            .capabilities = CAP_GEMINI,
            .tier = ModelTier::Fast,
            .pricing = {0.30, 2.50, -1.0, -1.0},
            .knowledge_cutoff = "2025-01",
            .constraints = kStandardConstraints,
        },
        {
            .canonical_id = "gemini-3.1-flash-lite-preview",
            .aliases = {},
            .display_name = "Gemini 3.1 Flash-Lite Preview",
            .provider = "gemini",
            .context_window = 1'048'576,
            .max_output_tokens = 65'536,
            .capabilities = CAP_GEMINI,
            .tier = ModelTier::Fast,
            .pricing = {0.10, 0.40, -1.0, -1.0},
            .knowledge_cutoff = "2025-01",
            .constraints = kStandardConstraints,
        },
        {
            .canonical_id = "gemini-2.5-pro",
            .aliases = {"gemini-2.5", "gemini-pro-2.5", "gemini-pro-latest", "auto-gemini-2.5"},
            .display_name = "Gemini 2.5 Pro",
            .provider = "gemini",
            .context_window = 1'048'576,
            .max_output_tokens = 65'536,
            .capabilities = CAP_GEMINI,
            .tier = ModelTier::Powerful,
            .pricing = {1.25, 10.0, -1.0, -1.0},
            .knowledge_cutoff = "2025-01",
            .constraints = [] {
                ParameterConstraints c;
                c.temperature = {0.0, 2.0};
                return c;
            }(),
        },
        {
            .canonical_id = "gemini-2.5-flash",
            .aliases = {"gemini-flash-latest"},
            .display_name = "Gemini 2.5 Flash",
            .provider = "gemini",
            .context_window = 1'048'576,
            .max_output_tokens = 65'536,
            .capabilities = CAP_GEMINI,
            .tier = ModelTier::Fast,
            .pricing = {0.30, 2.50, -1.0, -1.0},
            .knowledge_cutoff = "2025-01",
            .constraints = kStandardConstraints,
        },
        {
            .canonical_id = "gemini-2.5-flash-lite",
            .aliases = {"gemini-flash-lite-latest"},
            .display_name = "Gemini 2.5 Flash-Lite",
            .provider = "gemini",
            .context_window = 1'048'576,
            .max_output_tokens = 65'536,
            .capabilities = CAP_GEMINI,
            .tier = ModelTier::Fast,
            .pricing = {0.10, 0.40, -1.0, -1.0},
            .knowledge_cutoff = "2025-01",
            .constraints = kStandardConstraints,
        },
        {
            .canonical_id = "gemini-2.0-flash",
            .aliases = {"gemini-2.0-flash-001", "gemini-2.0"},
            .display_name = "Gemini 2.0 Flash",
            .provider = "gemini",
            .context_window = 1'048'576,
            .max_output_tokens = 8'192,
            .capabilities = CAP_GEMINI,
            .tier = ModelTier::Fast,
            .pricing = {0.10, 0.40, -1.0, -1.0},
            .knowledge_cutoff = "2024-06",
            .constraints = kStandardConstraints,
        },
        {
            .canonical_id = "gemini-2.0-flash-lite",
            .aliases = {"gemini-2.0-flash-lite-001"},
            .display_name = "Gemini 2.0 Flash-Lite",
            .provider = "gemini",
            .context_window = 1'048'576,
            .max_output_tokens = 8'192,
            .capabilities = CAP_GEMINI,
            .tier = ModelTier::Fast,
            .pricing = {0.075, 0.30, -1.0, -1.0},
            .knowledge_cutoff = "2024-06",
            .constraints = kStandardConstraints,
        },
        {
            .canonical_id = "gemini-1.5-pro-002",
            .aliases = {"gemini-1.5-pro", "gemini-1.5"},
            .display_name = "Gemini 1.5 Pro",
            .provider = "gemini",
            .context_window = 2'097'152,
            .max_output_tokens = 8'192,
            .capabilities = CAP_GEMINI,
            .tier = ModelTier::Balanced,
            .pricing = {1.25, 5.0, -1.0, -1.0},
            .knowledge_cutoff = "2024-05",
            .constraints = kStandardConstraints,
        },
    };
}

// Grok models (xAI)
std::vector<ModelInfo> build_grok_catalog() {
    return {
        {
            // Grok 4.7 (released 2026-09-21): 500k context, text+image input,
            // Responses-API effort menu low/medium/high/xhigh. Cached-input
            // pricing is not published yet, so it stays unknown here.
            .canonical_id = "grok-4.7",
            .aliases = {"grok-4-7", "grok-4.7-latest"},
            .display_name = "Grok 4.7",
            .provider = "grok",
            .context_window = 500000,
            .max_output_tokens = 0,
            .capabilities = CAP_FULL |
                static_cast<uint32_t>(ModelCapability::Reasoning) |
                static_cast<uint32_t>(ModelCapability::PromptCaching),
            .reasoning = {
                .effort = ReasoningCapability::Effort
                    | ReasoningCapability::XHighEffort,
            },
            .tier = ModelTier::Powerful,
            .pricing = {2.0, 6.0, -1.0, -1.0},
            .knowledge_cutoff = "",
            .constraints = kStandardConstraints,
        },
        {
            .canonical_id = "grok-4.6",
            .aliases = {"grok-4-6", "grok-4.6-latest"},
            .display_name = "Grok 4.6",
            .provider = "grok",
            .context_window = 500000,
            .max_output_tokens = 0,
            .capabilities = CAP_FULL |
                static_cast<uint32_t>(ModelCapability::Reasoning) |
                static_cast<uint32_t>(ModelCapability::PromptCaching),
            .reasoning = {
                .effort = ReasoningCapability::Effort
                    | ReasoningCapability::XHighEffort,
            },
            .tier = ModelTier::Powerful,
            .pricing = {2.0, 6.0, 0.50, -1.0},
            .knowledge_cutoff = "2026-02-01",
            .constraints = kStandardConstraints,
        },
        {
            .canonical_id = "grok-4.3",
            .aliases = {"grok-4-3", "grok-4.3-latest"},
            .display_name = "Grok 4.3",
            .provider = "grok",
            .context_window = 1000000,
            .max_output_tokens = 0,
            .capabilities = CAP_FULL |
                static_cast<uint32_t>(ModelCapability::Reasoning) |
                static_cast<uint32_t>(ModelCapability::PromptCaching),
            .reasoning = {
                .effort = ReasoningCapability::Effort
                    | ReasoningCapability::XHighEffort,
            },
            .tier = ModelTier::Powerful,
            .pricing = {1.25, 2.50, 0.20, -1.0},
            .knowledge_cutoff = "",
            .constraints = kStandardConstraints,
        },
        {
            .canonical_id = "grok-build-0.1",
            .aliases = {"grok-code-fast-1", "grok-code-fast", "grok-code-fast-1-0825"},
            .display_name = "Grok Build 0.1",
            .provider = "grok",
            .context_window = 256000,
            .max_output_tokens = 0,
            .capabilities = CAP_FULL |
                static_cast<uint32_t>(ModelCapability::Reasoning) |
                static_cast<uint32_t>(ModelCapability::PromptCaching),
            .tier = ModelTier::Balanced,
            .pricing = {1.0, 2.0, 0.20, -1.0},
            .knowledge_cutoff = "",
            .constraints = kStandardConstraints,
        },
        {
            .canonical_id = "grok-4.20-0309-reasoning",
            .aliases = {"grok-4.20", "grok-4.20-reasoning", "grok-4.20-reasoning-latest"},
            .display_name = "Grok 4.20",
            .provider = "grok",
            .context_window = 1000000,
            .max_output_tokens = 0,
            .capabilities = CAP_FULL |
                static_cast<uint32_t>(ModelCapability::Reasoning) |
                static_cast<uint32_t>(ModelCapability::PromptCaching),
            .tier = ModelTier::Powerful,
            .pricing = {1.25, 2.50, 0.20, -1.0},
            .knowledge_cutoff = "",
            .constraints = kStandardConstraints,
        },
        {
            .canonical_id = "grok-build",
            .aliases = {},
            .display_name = "Grok Build",
            .provider = "grok",
            .context_window = 500000,
            .max_output_tokens = 0,
            .capabilities = CAP_FULL |
                static_cast<uint32_t>(ModelCapability::Reasoning) |
                static_cast<uint32_t>(ModelCapability::PromptCaching),
            .reasoning = {
                .effort = ReasoningCapabilities{ReasoningCapability::Effort},
            },
            .tier = ModelTier::Powerful,
            .pricing = {-1.0, -1.0, -1.0, -1.0},
            .knowledge_cutoff = "",
            .constraints = kStandardConstraints,
        },
        {
            .canonical_id = "grok-4.5",
            .aliases = {"grok-4-5", "grok-reasoning", "grok-4.5-latest"},
            .display_name = "Grok 4.5",
            .provider = "grok",
            .context_window = 500000,
            .max_output_tokens = 0,
            .capabilities = CAP_FULL |
                static_cast<uint32_t>(ModelCapability::Reasoning) |
                static_cast<uint32_t>(ModelCapability::PromptCaching),
            .reasoning = {
                .effort = ReasoningCapabilities{ReasoningCapability::Effort},
            },
            .tier = ModelTier::Powerful,
            .pricing = {2.0, 6.0, 0.30, -1.0},
            .knowledge_cutoff = "",
            .constraints = kStandardConstraints,
        },
        {
            .canonical_id = "grok-2-1212",
            .aliases = {"grok-2", "grok2"},
            .display_name = "Grok 2",
            .provider = "grok",
            .context_window = 128000,
            .max_output_tokens = 8192,
            .capabilities = CAP_FULL,
            .tier = ModelTier::Balanced,
            .pricing = {2.0, 10.0, -1.0, -1.0},
            .knowledge_cutoff = "2024-07",
            .constraints = kStandardConstraints,
        },
        {
            .canonical_id = "grok-2-vision-1212",
            .aliases = {"grok-2-vision", "grok-vision"},
            .display_name = "Grok 2 Vision",
            .provider = "grok",
            .context_window = 128000,
            .max_output_tokens = 8192,
            .capabilities = CAP_FULL,
            .tier = ModelTier::Balanced,
            .pricing = {2.0, 10.0, -1.0, -1.0},
            .knowledge_cutoff = "2024-07",
            .constraints = kStandardConstraints,
        },
        // Generic fallback
        {
            .canonical_id = "grok-default",
            .aliases = {"grok-"},
            .display_name = "Grok (Generic)",
            .provider = "grok",
            .context_window = 128000,
            .max_output_tokens = 4096,
            .capabilities = CAP_FULL,
            .tier = ModelTier::Balanced,
            .pricing = {2.0, 10.0, -1.0, -1.0},
            .knowledge_cutoff = "2024-01",
            .constraints = kStandardConstraints,
        },
    };
}

// Qwen / DashScope models (Alibaba Cloud — verified 2026-03-27)
//
// Context windows and output limits follow the values documented by DashScope
// and cross-checked against the qwen-code project's token limit tables.
//
// Pricing is approximate (USD / 1M tokens) sourced from the DashScope pricing
// page; actual costs may vary by region and promotional tier.
//
// Thinking controls are model-specific; the Qwen3-Coder family is non-thinking.
// It is activated at the protocol level via DashScopeProtocol::thinking_budget_.
std::vector<ModelInfo> build_qwen_catalog() {
    // Capabilities shared by all Qwen text models that support tool calling.
    // Note: reasoning flag marks support for enable_thinking mode, not that
    // the model always thinks — it's opt-in via the provider's thinking_budget.
    constexpr ModelCapabilities CAP_QWEN_TEXT =
        CAP_TOOLS | CAP_JSON |
        static_cast<uint32_t>(ModelCapability::Reasoning) |
        static_cast<uint32_t>(ModelCapability::PromptCaching);

    // Image-capable models (qwen3-vl and legacy Plus variants).
    constexpr ModelCapabilities CAP_QWEN_VL =
        CAP_FULL |
        static_cast<uint32_t>(ModelCapability::Reasoning) |
        static_cast<uint32_t>(ModelCapability::PromptCaching);

    // Token Plan multimodal models accept both image and video input.
    constexpr ModelCapabilities CAP_QWEN_MULTIMODAL =
        CAP_QWEN_VL |
        static_cast<uint32_t>(ModelCapability::VideoInput);

    // Coding specialists expose tools without selectable thinking or vision.
    constexpr ModelCapabilities CAP_QWEN_CODER =
        CAP_TOOLS |
        static_cast<uint32_t>(ModelCapability::PromptCaching);

    return {
        // ── Current Qwen Cloud / Token Plan family ───────────────────────
        // Qwen4-Max: thinking and the answer share max_output_tokens.
        // max_reasoning_tokens is the default thinking budget, not a second cap.
        {
            .canonical_id      = "qwen4-max",
            .aliases           = {},
            .display_name      = "Qwen4 Max",
            .provider          = "qwen",
            .context_window    = 1'000'000,
            .max_output_tokens = 262'144,
            .max_reasoning_tokens = 131'072,
            .capabilities      = CAP_QWEN_MULTIMODAL,
            .tier              = ModelTier::Powerful,
            .pricing           = {-1.0, -1.0, -1.0, -1.0},
            .constraints       = kStandardConstraints,
        },
        {
            .canonical_id      = "qwen3.8-max",
            .aliases           = {},
            .display_name      = "Qwen3.8 Max (Token Plan)",
            .provider          = "qwen",
            .context_window    = 1'000'000,
            .max_output_tokens = 64'000,
            .max_reasoning_tokens = 256'000,
            .capabilities      = CAP_QWEN_MULTIMODAL,
            .tier              = ModelTier::Powerful,
            .pricing           = {0.0, 0.0, 0.0, 0.0},
            .knowledge_cutoff  = "2026-06",
            .constraints       = kStandardConstraints,
        },
        {
            .canonical_id      = "qwen3.8-flash",
            .aliases           = {},
            .display_name      = "Qwen3.8 Flash (Token Plan)",
            .provider          = "qwen",
            .context_window    = 1'000'000,
            .max_output_tokens = 131'072,
            .max_reasoning_tokens = 262'144,
            .capabilities      = CAP_QWEN_MULTIMODAL,
            .tier              = ModelTier::Fast,
            .pricing           = {-1.0, -1.0, -1.0, -1.0},
            .constraints       = kStandardConstraints,
        },
        {
            .canonical_id      = "qwen3.7-max",
            .aliases           = {},
            .display_name      = "Qwen3.7 Max",
            .provider          = "qwen",
            .context_window    = 1'000'000,
            .max_output_tokens = 64'000,
            .max_reasoning_tokens = 256'000,
            .capabilities      = CAP_QWEN_CODER | static_cast<uint32_t>(ModelCapability::Reasoning),
            .tier              = ModelTier::Powerful,
            .pricing           = {2.50, 7.50, 0.50, 0.25},
            .knowledge_cutoff  = "2026-06",
            .constraints       = kStandardConstraints,
        },
        {
            .canonical_id      = "qwen3.7-plus",
            .aliases           = {},
            .display_name      = "Qwen3.7 Plus",
            .provider          = "qwen",
            .context_window    = 1'000'000,
            .max_output_tokens = 64'000,
            .max_reasoning_tokens = 256'000,
            .capabilities      = CAP_QWEN_MULTIMODAL,
            .tier              = ModelTier::Balanced,
            .pricing           = {0.40, 1.60, -1.0, -1.0},
            .knowledge_cutoff  = "2026-05",
            .constraints       = kStandardConstraints,
        },
        {
            .canonical_id      = "qwen3.6-plus",
            .aliases           = {},
            .display_name      = "Qwen3.6 Plus",
            .provider          = "qwen",
            .context_window    = 1'000'000,
            .max_output_tokens = 64'000,
            .max_reasoning_tokens = 80'000,
            .capabilities      = CAP_QWEN_MULTIMODAL,
            .tier              = ModelTier::Balanced,
            .pricing           = {0.40, 1.60, -1.0, -1.0},
            .knowledge_cutoff  = "2026-04",
            .constraints       = kStandardConstraints,
        },
        {
            .canonical_id      = "qwen3.6-flash",
            .aliases           = {},
            .display_name      = "Qwen3.6 Flash",
            .provider          = "qwen",
            .context_window    = 1'000'000,
            .max_output_tokens = 64'000,
            .max_reasoning_tokens = 80'000,
            .capabilities      = CAP_QWEN_TEXT,
            .tier              = ModelTier::Fast,
            .pricing           = {0.25, 1.50, -1.0, -1.0},
            .knowledge_cutoff  = "2026-04",
            .constraints       = kStandardConstraints,
        },
        // ── Qwen3-Coder family ────────────────────────────────────────────
        // Specialist coding models; 1M-token context window.
        {
            .canonical_id      = "qwen3-coder-plus",
            .aliases           = {"qwen3-coder"},
            .display_name      = "Qwen3 Coder Plus",
            .provider          = "qwen",
            .context_window    = 1'000'000,
            .max_output_tokens = 64'000,
            .capabilities      = CAP_QWEN_CODER,
            .tier              = ModelTier::Balanced,
            .pricing           = {0.43, 1.77, -1.0, -1.0},
            .knowledge_cutoff  = "2024-12",
            .constraints       = kStandardConstraints,
        },
        {
            .canonical_id = "qwen3-coder-next",
            .display_name = "Qwen3 Coder Next",
            .provider = "qwen",
            .context_window = 262'144,
            .max_output_tokens = 32'000,
            .capabilities = CAP_QWEN_CODER,
            .tier = ModelTier::Balanced,
            .pricing = {-1.0, -1.0, -1.0, -1.0},
            .constraints = kStandardConstraints,
        },
        {
            .canonical_id      = "qwen3-coder-flash",
            .aliases           = {},
            .display_name      = "Qwen3 Coder Flash",
            .provider          = "qwen",
            .context_window    = 1'000'000,
            .max_output_tokens = 64'000,
            .capabilities      = CAP_QWEN_CODER,
            .tier              = ModelTier::Fast,
            .pricing           = {0.043, 0.18, -1.0, -1.0},
            .knowledge_cutoff  = "2024-12",
            .constraints       = kStandardConstraints,
        },
        // ── Qwen3 general-purpose family ─────────────────────────────────
        {
            .canonical_id      = "qwen3-max",
            .aliases           = {"qwen3-max-latest"},
            .display_name      = "Qwen3 Max",
            .provider          = "qwen",
            .context_window    = 256'000,
            .max_output_tokens = 64'000,
            .capabilities      = CAP_QWEN_TEXT,
            .tier              = ModelTier::Powerful,
            .pricing           = {1.07, 3.18, -1.0, -1.0},
            .knowledge_cutoff  = "2024-12",
            .constraints       = kStandardConstraints,
        },
        {
            .canonical_id      = "qwen3-plus",
            .aliases           = {"qwen3-plus-latest", "qwen-plus-latest"},
            .display_name      = "Qwen3 Plus",
            .provider          = "qwen",
            .context_window    = 256'000,
            .max_output_tokens = 32'000,
            .capabilities      = CAP_QWEN_TEXT,
            .tier              = ModelTier::Balanced,
            .pricing           = {0.32, 0.96, -1.0, -1.0},
            .knowledge_cutoff  = "2024-12",
            .constraints       = kStandardConstraints,
        },
        {
            .canonical_id      = "qwen3-turbo",
            .aliases           = {"qwen3-turbo-latest", "qwen-turbo-latest"},
            .display_name      = "Qwen3 Turbo",
            .provider          = "qwen",
            .context_window    = 1'000'000,
            .max_output_tokens = 8'000,
            .capabilities      = CAP_QWEN_TEXT,
            .tier              = ModelTier::Fast,
            .pricing           = {0.05, 0.20, -1.0, -1.0},
            .knowledge_cutoff  = "2024-12",
            .constraints       = kStandardConstraints,
        },
        // ── Qwen3.5 family ────────────────────────────────────────────────
        // Vision-capable; 1M-token context window.
        {
            .canonical_id      = "qwen3.5-plus",
            .aliases           = {"qwen3.5-plus-latest"},
            .display_name      = "Qwen3.5 Plus",
            .provider          = "qwen",
            .context_window    = 1'000'000,
            .max_output_tokens = 64'000,
            .capabilities      = CAP_QWEN_VL,
            .tier              = ModelTier::Balanced,
            .pricing           = {0.50, 2.00, -1.0, -1.0},
            .knowledge_cutoff  = "2025-03",
            .constraints       = kStandardConstraints,
        },
        // ── Qwen3 VL family ───────────────────────────────────────────────
        // Multimodal vision-language models.
        {
            .canonical_id      = "qwen3-vl-plus",
            .aliases           = {"qwen3-vl", "qwen3-vl-plus-latest"},
            .display_name      = "Qwen3 VL Plus",
            .provider          = "qwen",
            .context_window    = 1'000'000,
            .max_output_tokens = 64'000,
            .capabilities      = CAP_QWEN_VL,
            .tier              = ModelTier::Balanced,
            .pricing           = {0.50, 2.00, -1.0, -1.0},
            .knowledge_cutoff  = "2024-12",
            .constraints       = kStandardConstraints,
        },
        {
            .canonical_id      = "qwen3-vl-flash",
            .aliases           = {"qwen3-vl-flash-latest"},
            .display_name      = "Qwen3 VL Flash",
            .provider          = "qwen",
            .context_window    = 1'000'000,
            .max_output_tokens = 64'000,
            .capabilities      = CAP_QWEN_VL,
            .tier              = ModelTier::Fast,
            .pricing           = {0.05, 0.20, -1.0, -1.0},
            .knowledge_cutoff  = "2024-12",
            .constraints       = kStandardConstraints,
        },
    };
}

// Local/Open source models
std::vector<ModelInfo> build_local_catalog() {
    return {
        {
            .canonical_id = "llama-3.3-70b",
            .aliases = {"llama-3.3", "llama3.3", "llama-3-3-70b"},
            .display_name = "Llama 3.3 70B",
            .provider = "local",
            .context_window = 128000,
            .max_output_tokens = 4096,
            .capabilities = CAP_TOOLS | CAP_JSON,
            .tier = ModelTier::Balanced,
            .pricing = {0.0, 0.0, 0.0, 0.0},  // Local = free
            .knowledge_cutoff = "2023-12",
            .constraints = kStandardConstraints,
        },
        {
            .canonical_id = "llama-3.1-8b",
            .aliases = {"llama-3.1", "llama3.1", "llama3", "llama-3"},
            .display_name = "Llama 3.1 8B",
            .provider = "local",
            .context_window = 128000,
            .max_output_tokens = 4096,
            .capabilities = CAP_TOOLS | CAP_JSON,
            .tier = ModelTier::Fast,
            .pricing = {0.0, 0.0, 0.0, 0.0},
            .knowledge_cutoff = "2023-12",
            .constraints = kStandardConstraints,
        },
        {
            .canonical_id = "mixtral-8x7b",
            .aliases = {"mixtral", "mixtral-8x7b-instruct"},
            .display_name = "Mixtral 8x7B",
            .provider = "local",
            .context_window = 32000,
            .max_output_tokens = 4096,
            .capabilities = CAP_TOOLS | CAP_JSON,
            .tier = ModelTier::Balanced,
            .pricing = {0.0, 0.0, 0.0, 0.0},
            .knowledge_cutoff = "2023-06",
            .constraints = kStandardConstraints,
        },
    };
}

} // anonymous namespace

// ============================================================================
// ModelRegistry Implementation
// ============================================================================

ModelRegistry& ModelRegistry::instance() {
    // Use function-local static with proper initialization sequence
    static ModelRegistry* instance = []() {
        auto* reg = new ModelRegistry();
        reg->load_defaults();
        reg->defaults_loaded_ = true;
        return reg;
    }();
    return *instance;
}

ModelRegistry::ModelRegistry()
    : state_(std::make_shared<RegistryState>()) {}

ModelRegistry::~ModelRegistry() = default;

void ModelRegistry::load_defaults() {
    // Load all built-in catalogs
    auto register_all = [this](std::vector<ModelInfo> models) {
        for (auto& info : models) {
            // Built-in cards intentionally enumerate Filo's full capability
            // vocabulary. Live partial catalogs may enrich these cards without
            // turning an omitted field into a false negative.
            info.capabilities_complete = true;
            register_model(std::move(info));
        }
    };
    
    register_all(build_anthropic_catalog());
    register_all(build_openai_catalog());
    register_all(build_mistral_catalog());
    register_all(build_mimo_catalog());
    register_all(build_kimi_catalog());
    register_all(build_zai_catalog());
    register_all(build_gemini_catalog());
    register_all(build_grok_catalog());
    register_all(build_qwen_catalog());
    register_all(build_local_catalog());
    for (const auto id : {"MiniMax-M4", "MiniMax-M4-Highspeed", "DeepSeek-Flash", "MiniMax-M3.1-Flash", "MiniMax-M3"}) {
        if (auto model = minimax_model_info(id)) register_model(std::move(*model));
    }
}

void ModelRegistry::register_model(ModelInfo info) {
    std::lock_guard lock(write_mutex_);

    if (info.canonical_id.empty()) return;

    auto next = std::make_shared<RegistryState>(
        *core::utils::atomic_load_acquire(state_));
    const std::string canonical = info.canonical_id;
    if (auto existing = next->models.find(canonical); existing != next->models.end()) {
        for (const auto& alias : existing->second.aliases) {
            if (const auto alias_it = next->aliases.find(alias);
                alias_it != next->aliases.end() && alias_it->second == canonical) {
                next->aliases.erase(alias_it);
            }
        }
    }

    // Register the canonical entry
    next->models[canonical] = std::move(info);

    // Register aliases
    register_aliases(*next, next->models.at(canonical));
    std::shared_ptr<const RegistryState> published = std::move(next);
    core::utils::atomic_store_release(state_, std::move(published));
}

bool ModelRegistry::merge_model(ModelInfo info) {
    std::lock_guard lock(write_mutex_);

    if (info.canonical_id.empty()) return false;

    auto next = std::make_shared<RegistryState>(
        *core::utils::atomic_load_acquire(state_));
    const std::string discovered_id = info.canonical_id;
    auto existing = next->models.find(discovered_id);
    if (existing == next->models.end()) {
        if (const auto alias = next->aliases.find(discovered_id);
            alias != next->aliases.end()) {
            existing = next->models.find(alias->second);
        }
    }
    if (existing == next->models.end()) {
        next->models[discovered_id] = std::move(info);
        register_aliases(*next, next->models.at(discovered_id));
        std::shared_ptr<const RegistryState> published = std::move(next);
        core::utils::atomic_store_release(state_, std::move(published));
        return true;
    }

    const std::string canonical = existing->second.canonical_id;
    ModelInfo merged =
        merge_model_metadata(existing->second, std::move(info));

    for (const auto& alias : existing->second.aliases) {
        if (const auto alias_it = next->aliases.find(alias);
            alias_it != next->aliases.end() && alias_it->second == canonical) {
            next->aliases.erase(alias_it);
        }
    }
    existing->second = std::move(merged);
    register_aliases(*next, existing->second);
    std::shared_ptr<const RegistryState> published = std::move(next);
    core::utils::atomic_store_release(state_, std::move(published));
    return false;
}

void ModelRegistry::register_aliases(RegistryState& state, const ModelInfo& info) {
    for (const auto& alias : info.aliases) {
        state.aliases[alias] = info.canonical_id;
    }
}

void ModelRegistry::register_models(std::span<const ModelInfo> models) {
    for (const auto& info : models) {
        register_model(info);
    }
}

std::shared_ptr<const ModelInfo> ModelRegistry::lookup(std::string_view model_id) const {
    auto state = core::utils::atomic_load_acquire(state_);
    
    // Try canonical ID first
    auto it = state->models.find(std::string(model_id));
    if (it != state->models.end()) {
        return {std::move(state), &it->second};
    }
    
    // Try alias lookup
    auto alias_it = state->aliases.find(std::string(model_id));
    if (alias_it != state->aliases.end()) {
        auto canon_it = state->models.find(alias_it->second);
        if (canon_it != state->models.end()) {
            return {std::move(state), &canon_it->second};
        }
    }
    
    return nullptr;
}

std::shared_ptr<const ModelInfo> ModelRegistry::lookup_served_at(std::string_view model_id,
                                                                 std::string_view endpoint) const {
    auto info = lookup(model_id);
    if (!info) return info;
    const int window = served_context_window(model_id, endpoint, info->context_window);
    if (window == info->context_window) return info;
    auto served = std::make_shared<ModelInfo>(*info);
    served->context_window = window;
    return served;
}

bool ModelRegistry::has_model(std::string_view model_id) const {
    return lookup(model_id) != nullptr;
}

int ModelRegistry::get_max_context_size(std::string_view model_id) const {
    if (const auto info = lookup(model_id)) {
        return info->context_window;
    }
    return 0;
}

int ModelRegistry::get_max_context_size_legacy(std::string_view model_name) noexcept {
    return legacy_get_max_context_size(model_name);
}

ModelCapabilities ModelRegistry::get_capabilities(std::string_view model_id) const {
    if (const auto info = lookup(model_id)) {
        return info->capabilities;
    }
    return 0;
}

bool ModelRegistry::supports(std::string_view model_id, ModelCapability cap) const {
    return has_capability(get_capabilities(model_id), cap);
}

std::optional<ModelTier> ModelRegistry::get_tier(std::string_view model_id) const {
    if (const auto info = lookup(model_id)) {
        return info->tier;
    }
    return std::nullopt;
}

std::optional<ModelInfo> ModelRegistry::get_info(std::string_view model_id) const {
    if (const auto info = lookup(model_id)) {
        return *info;
    }
    return std::nullopt;
}

bool ModelRegistry::validate_parameter(std::string_view model_id,
                                       std::string_view param_name,
                                       double value) const {
    if (const auto info = lookup(model_id)) {
        return info->validate_parameter(param_name, value);
    }
    return false;  // Unknown model
}

bool ModelRegistry::validate_max_tokens(std::string_view model_id, int max_tokens) const {
    if (const auto info = lookup(model_id)) {
        int limit = info->effective_max_tokens();
        if (limit > 0 && max_tokens > limit) return false;
        if (max_tokens < info->constraints.max_tokens_min) return false;
        return true;
    }
    return false;
}

std::vector<ModelInfo> ModelRegistry::filter_by_tier(ModelTier tier) const {
    auto state = core::utils::atomic_load_acquire(state_);
    
    std::vector<ModelInfo> result;
    for (const auto& [_, info] : state->models) {
        if (info.tier == tier) {
            result.push_back(info);
        }
    }
    return result;
}

std::vector<ModelInfo> ModelRegistry::filter_by_capability(ModelCapability cap) const {
    auto state = core::utils::atomic_load_acquire(state_);
    
    std::vector<ModelInfo> result;
    for (const auto& [_, info] : state->models) {
        if (info.supports(cap)) {
            result.push_back(info);
        }
    }
    return result;
}

std::vector<std::string> ModelRegistry::list_models() const {
    auto state = core::utils::atomic_load_acquire(state_);
    
    std::vector<std::string> result;
    result.reserve(state->models.size());
    for (const auto& [id, _] : state->models) {
        result.push_back(id);
    }
    return result;
}

std::vector<ModelInfo> ModelRegistry::get_by_provider(std::string_view provider) const {
    auto state = core::utils::atomic_load_acquire(state_);
    
    std::vector<ModelInfo> result;
    for (const auto& [_, info] : state->models) {
        if (info.provider == provider) {
            result.push_back(info);
        }
    }
    return result;
}

double ModelRegistry::estimate_cost(std::string_view model_id,
                                    int input_tokens,
                                    int output_tokens,
                                    bool use_cached_input) const {
    if (const auto info = lookup(model_id)) {
        return info->estimate_cost(input_tokens, output_tokens, use_cached_input);
    }
    return -1.0;  // Unknown model
}

void ModelRegistry::clear() {
    std::lock_guard lock(write_mutex_);
    std::shared_ptr<const RegistryState> empty = std::make_shared<RegistryState>();
    core::utils::atomic_store_release(state_, std::move(empty));
    defaults_loaded_ = false;
}

size_t ModelRegistry::size() const {
    return core::utils::atomic_load_acquire(state_)->models.size();
}

// ============================================================================
// JSON Serialization
// ============================================================================

static bool get_json_string(simdjson::dom::object object,
                            const char* key,
                            std::string& out) {
    std::string_view value;
    if (object[key].get(value) != simdjson::SUCCESS) {
        return false;
    }
    out.assign(value.data(), value.size());
    return true;
}

[[nodiscard]] static int32_t clamp_json_i32(int64_t value) {
    if (value < 0) return 0;
    if (value > std::numeric_limits<int32_t>::max()) {
        return std::numeric_limits<int32_t>::max();
    }
    return static_cast<int32_t>(value);
}

static bool get_json_int(simdjson::dom::object object,
                         const char* key,
                         int32_t& out) {
    int64_t value = 0;
    if (object[key].get(value) != simdjson::SUCCESS) {
        return false;
    }
    out = clamp_json_i32(value);
    return true;
}

static bool get_json_double(simdjson::dom::object object,
                            const char* key,
                            double& out) {
    double value = 0.0;
    if (object[key].get(value) != simdjson::SUCCESS) {
        return false;
    }
    out = value;
    return true;
}

static bool get_json_bool(simdjson::dom::object object,
                          const char* key,
                          bool& out) {
    bool value = false;
    if (object[key].get(value) != simdjson::SUCCESS) {
        return false;
    }
    out = value;
    return true;
}

static void parse_constraints_range(simdjson::dom::object constraints_obj,
                                    const char* key,
                                    std::optional<ParameterConstraints::Range>& out) {
    simdjson::dom::array range;
    if (constraints_obj[key].get(range) != simdjson::SUCCESS || range.size() != 2) {
        return;
    }

    auto it = range.begin();
    double min = 0.0;
    double max = 0.0;
    if ((*it).get(min) != simdjson::SUCCESS) return;
    ++it;
    if ((*it).get(max) != simdjson::SUCCESS) return;
    out = ParameterConstraints::Range{min, max};
}

int ModelRegistry::load_from_json(std::string_view json_data) {
    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    if (parser.parse_unpadded(json_data).get(doc) != simdjson::SUCCESS) {
        return -1;
    }

    simdjson::dom::array models;
    if (doc["models"].get(models) != simdjson::SUCCESS) {
        if (doc.get(models) != simdjson::SUCCESS) {
            return -1;
        }
    }

    int loaded = 0;
    for (simdjson::dom::element element : models) {
        simdjson::dom::object model_obj;
        if (element.get(model_obj) != simdjson::SUCCESS) {
            continue;
        }

        std::string canonical_id;
        if (!get_json_string(model_obj, "canonical_id", canonical_id)) {
            get_json_string(model_obj, "id", canonical_id);
        }
        if (canonical_id.empty()) {
            continue;
        }

        ModelInfo info;
        if (const auto existing = lookup(canonical_id)) {
            info = *existing;
        }
        info.canonical_id = canonical_id;

        std::string display_name;
        if (get_json_string(model_obj, "display_name", display_name)) {
            info.display_name = display_name;
        }
        if (info.display_name.empty()) {
            info.display_name = info.canonical_id;
        }
        get_json_string(model_obj, "provider", info.provider);
        get_json_int(model_obj, "context_window", info.context_window);
        {
            int32_t ceiling = 0;
            if (get_json_int(model_obj, "max_context_window", ceiling)
                && ceiling > 0) {
                info.max_context_window = ceiling;
            }
        }
        get_json_int(model_obj, "max_output_tokens", info.max_output_tokens);
        get_json_int(model_obj, "max_reasoning_tokens", info.max_reasoning_tokens);
        get_json_string(model_obj, "knowledge_cutoff", info.knowledge_cutoff);
        get_json_string(model_obj, "deprecation_date", info.deprecation_date);
        get_json_string(model_obj, "expected_completion_date", info.expected_completion_date);
        get_json_int(model_obj, "max_tool_calls", info.max_tool_calls);

        simdjson::dom::array aliases;
        if (model_obj["aliases"].get(aliases) == simdjson::SUCCESS) {
            info.aliases.clear();
            for (simdjson::dom::element alias_el : aliases) {
                std::string_view alias;
                if (alias_el.get(alias) == simdjson::SUCCESS && !alias.empty()) {
                    info.aliases.emplace_back(alias.data(), alias.size());
                }
            }
        }

        std::string tier;
        if (get_json_string(model_obj, "tier", tier)) {
            if (auto parsed = tier_from_string(tier)) {
                info.tier = *parsed;
            }
        }

        simdjson::dom::array capabilities;
        if (model_obj["capabilities"].get(capabilities) == simdjson::SUCCESS) {
            info.capabilities = 0;
            for (simdjson::dom::element cap_el : capabilities) {
                std::string_view cap;
                if (cap_el.get(cap) == simdjson::SUCCESS) {
                    if (auto parsed = model_capability_from_string(cap)) {
                        info.capabilities |= static_cast<uint32_t>(*parsed);
                    }
                }
            }
        }
        get_json_bool(
            model_obj,
            "capabilities_complete",
            info.capabilities_complete);

        simdjson::dom::object reasoning;
        if (model_obj["reasoning"].get(reasoning) == simdjson::SUCCESS) {
            int32_t effort_bits = 0;
            if (get_json_int(reasoning, "effort_bits", effort_bits)) {
                info.reasoning.effort = ReasoningCapabilities::from_bits(
                    static_cast<ReasoningCapabilities::Storage>(effort_bits));
            }
            get_json_bool(
                reasoning,
                "adaptive_thinking",
                info.reasoning.adaptive_thinking);
            get_json_bool(
                reasoning,
                "manual_thinking",
                info.reasoning.manual_thinking);
            get_json_bool(reasoning, "complete", info.reasoning.complete);
            std::string default_effort;
            if (get_json_string(reasoning, "catalog_default_effort", default_effort)) {
                info.reasoning.catalog_default_effort = std::move(default_effort);
            }
            simdjson::dom::array efforts;
            if (reasoning["supported_efforts"].get(efforts) == simdjson::SUCCESS) {
                // The listed ladder replaces the card's: an overlay of the
                // same card must not repeat it.
                info.reasoning.supported_efforts.clear();
                for (const auto value : efforts) {
                    std::string_view effort;
                    if (value.get(effort) == simdjson::SUCCESS) {
                        info.reasoning.supported_efforts.emplace_back(effort);
                    }
                }
            }
            simdjson::dom::object ultra_obj;
            if (reasoning["ultra"].get(ultra_obj) == simdjson::SUCCESS) {
                UltraEffortProfile ultra;
                std::string ultra_effort;
                if (get_json_string(ultra_obj, "effort", ultra_effort)) {
                    ultra.effort = std::move(ultra_effort);
                }
                get_json_bool(ultra_obj, "proactive_delegation", ultra.proactive_delegation);
                get_json_bool(ultra_obj, "explicit_delegation", ultra.explicit_delegation);
                info.reasoning.ultra = std::move(ultra);
            }
        }

        simdjson::dom::object wire_obj;
        if (model_obj["wire"].get(wire_obj) == simdjson::SUCCESS) {
            get_json_bool(wire_obj, "thinking_always_on", info.wire.thinking_always_on);
            get_json_bool(wire_obj, "reasoning_text_hidden", info.wire.reasoning_text_hidden);
            get_json_bool(
                wire_obj,
                "reasoning_bound_to_prefix",
                info.wire.reasoning_bound_to_prefix);
            get_json_bool(wire_obj, "fixed_sampling", info.wire.fixed_sampling);
            get_json_bool(
                wire_obj,
                "forced_tool_choice_rejected",
                info.wire.forced_tool_choice_rejected);
            get_json_bool(wire_obj, "between_tools_thinking", info.wire.between_tools_thinking);
            get_json_bool(wire_obj, "disabled_thinking", info.wire.disabled_thinking);
            get_json_bool(wire_obj, "server_side_fallback", info.wire.server_side_fallback);
            get_json_bool(wire_obj, "instructions_uncached", info.wire.instructions_uncached);
            get_json_bool(wire_obj, "prompt_cache_ttl_selectable", info.wire.prompt_cache_ttl_selectable);
        }

        simdjson::dom::object pricing_obj;
        if (model_obj["pricing"].get(pricing_obj) == simdjson::SUCCESS) {
            get_json_double(pricing_obj, "input", info.pricing.input_per_mtok);
            get_json_double(pricing_obj, "input_per_mtok", info.pricing.input_per_mtok);
            get_json_double(pricing_obj, "output", info.pricing.output_per_mtok);
            get_json_double(pricing_obj, "output_per_mtok", info.pricing.output_per_mtok);
            get_json_double(pricing_obj, "cached_input", info.pricing.cached_input_per_mtok);
            get_json_double(pricing_obj, "cached_input_per_mtok", info.pricing.cached_input_per_mtok);
            get_json_double(pricing_obj, "prompt_caching_write", info.pricing.prompt_caching_write_per_mtok);
            get_json_double(pricing_obj, "prompt_caching_write_per_mtok", info.pricing.prompt_caching_write_per_mtok);
            simdjson::dom::object long_context;
            if (pricing_obj["long_context"].get(long_context) == simdjson::SUCCESS) {
                ModelPricing::LongContext rates;
                get_json_int(long_context, "threshold", rates.threshold);
                get_json_double(long_context, "input", rates.input);
                get_json_double(long_context, "output", rates.output);
                get_json_double(long_context, "cache_read", rates.cache_read);
                get_json_double(long_context, "cache_write", rates.cache_write);
                if (rates.threshold > 0) info.pricing.long_context = rates;
            }

        }

        simdjson::dom::object constraints_obj;
        if (model_obj["constraints"].get(constraints_obj) == simdjson::SUCCESS) {
            parse_constraints_range(constraints_obj, "temperature", info.constraints.temperature);
            parse_constraints_range(constraints_obj, "top_p", info.constraints.top_p);
            parse_constraints_range(constraints_obj, "frequency_penalty", info.constraints.frequency_penalty);
            parse_constraints_range(constraints_obj, "presence_penalty", info.constraints.presence_penalty);
            get_json_int(constraints_obj, "max_tokens_min", info.constraints.max_tokens_min);
            get_json_int(constraints_obj, "max_tokens_max", info.constraints.max_tokens_max);
        }

        register_model(std::move(info));
        ++loaded;
    }

    return loaded;
}

int ModelRegistry::load_from_json_file(const std::string& file_path) {
    // Read file contents
    std::ifstream file(file_path);
    if (!file.is_open()) {
        return -1;
    }
    
    std::string content((std::istreambuf_iterator<char>(file)),
                        std::istreambuf_iterator<char>());
    
    return load_from_json(content);
}

std::string ModelRegistry::export_to_json() const {
    auto state = core::utils::atomic_load_acquire(state_);

    core::utils::JsonWriter writer;
    {
        auto root = writer.object();
        writer.key("models");
        {
            auto models = writer.array();
            bool first_model = true;

            for (const auto& [id, info] : state->models) {
                if (!first_model) writer.comma();
                first_model = false;

                auto model = writer.object();
                writer.kv_str("canonical_id", id).comma();
                writer.kv_str("display_name", info.display_name).comma();
                writer.kv_str("provider", info.provider).comma();

                writer.key("aliases");
                {
                    auto aliases = writer.array();
                    for (size_t i = 0; i < info.aliases.size(); ++i) {
                        if (i > 0) writer.comma();
                        writer.str(info.aliases[i]);
                    }
                }
                writer.comma();

                writer.kv_num("context_window", info.context_window).comma();
                if (info.max_context_window.has_value()) {
                    writer.kv_num(
                        "max_context_window", *info.max_context_window).comma();
                }
                writer.kv_num("max_output_tokens", info.max_output_tokens).comma();
                if (info.max_reasoning_tokens > 0) {
                    writer.kv_num("max_reasoning_tokens", info.max_reasoning_tokens).comma();
                }

                writer.kv_str("tier", to_string(info.tier)).comma();

                writer.key("capabilities");
                {
                    auto capabilities = writer.array();
                    bool first_cap = true;
                    for (const auto& [cap, name] : kModelCapabilityNames) {
                        if (!has_capability(info.capabilities, cap)) continue;
                        if (!first_cap) writer.comma();
                        first_cap = false;
                        writer.str(name);
                    }
                }
                writer.comma();
                writer.kv_bool(
                    "capabilities_complete",
                    info.capabilities_complete).comma();

                writer.key("reasoning");
                {
                    auto reasoning = writer.object();
                    writer.kv_num(
                        "effort_bits",
                        info.reasoning.effort.bits()).comma();
                    writer.kv_bool(
                        "adaptive_thinking",
                        info.reasoning.adaptive_thinking).comma();
                    writer.kv_bool(
                        "manual_thinking",
                        info.reasoning.manual_thinking).comma();
                    writer.kv_bool("complete", info.reasoning.complete);
                    if (info.reasoning.catalog_default_effort) {
                        writer.comma().kv_str("catalog_default_effort", *info.reasoning.catalog_default_effort);
                    }
                    if (!info.reasoning.supported_efforts.empty()) {
                        writer.comma().key("supported_efforts");
                        auto efforts = writer.array();
                        for (std::size_t i = 0; i < info.reasoning.supported_efforts.size(); ++i) {
                            if (i > 0) writer.comma();
                            writer.str(info.reasoning.supported_efforts[i]);
                        }
                    }
                    if (info.reasoning.ultra) {
                        writer.comma().key("ultra");
                        auto ultra = writer.object();
                        if (info.reasoning.ultra->effort) {
                            writer.kv_str("effort", *info.reasoning.ultra->effort).comma();
                        }
                        writer.kv_bool(
                            "proactive_delegation",
                            info.reasoning.ultra->proactive_delegation);
                        writer.comma().kv_bool(
                            "explicit_delegation",
                            info.reasoning.ultra->explicit_delegation);
                    }
                }
                writer.comma();

                if (!info.wire.empty()) {
                    writer.key("wire");
                    {
                        auto wire = writer.object();
                        writer.kv_bool(
                            "thinking_always_on",
                            info.wire.thinking_always_on).comma();
                        writer.kv_bool(
                            "reasoning_text_hidden",
                            info.wire.reasoning_text_hidden).comma();
                        writer.kv_bool(
                            "reasoning_bound_to_prefix",
                            info.wire.reasoning_bound_to_prefix).comma();
                        writer.kv_bool(
                            "fixed_sampling",
                            info.wire.fixed_sampling).comma();
                        writer.kv_bool(
                            "forced_tool_choice_rejected",
                            info.wire.forced_tool_choice_rejected).comma();
                        writer.kv_bool("between_tools_thinking", info.wire.between_tools_thinking).comma();
                        writer.kv_bool("disabled_thinking", info.wire.disabled_thinking).comma();
                        writer.kv_bool("server_side_fallback", info.wire.server_side_fallback).comma();
                        writer.kv_bool("instructions_uncached", info.wire.instructions_uncached).comma();
                        writer.kv_bool("prompt_cache_ttl_selectable", info.wire.prompt_cache_ttl_selectable);
                    }
                    writer.comma();
                }

                writer.key("pricing");
                {
                    auto pricing = writer.object();
                    writer.kv_float("input", info.pricing.input_per_mtok, 3).comma();
                    writer.kv_float("output", info.pricing.output_per_mtok, 3);
                    if (info.pricing.has_cached_pricing()) {
                        writer.comma().kv_float("cached_input", info.pricing.cached_input_per_mtok, 3);
                    }
                    if (info.pricing.has_prompt_caching()) {
                        writer.comma().kv_float("prompt_caching_write", info.pricing.prompt_caching_write_per_mtok, 3);
                    }
                    if (info.pricing.long_context) {
                        writer.comma().key("long_context");
                        auto tier = writer.object();
                        const auto& rates = *info.pricing.long_context;
                        writer.kv_num("threshold", rates.threshold).comma()
                            .kv_float("input", rates.input, 3).comma()
                            .kv_float("output", rates.output, 3).comma()
                            .kv_float("cache_read", rates.cache_read, 3).comma()
                            .kv_float("cache_write", rates.cache_write, 3);
                    }
                }

                if (!info.knowledge_cutoff.empty()) {
                    writer.comma().kv_str("knowledge_cutoff", info.knowledge_cutoff);
                }
                if (!info.deprecation_date.empty()) {
                    writer.comma().kv_str("deprecation_date", info.deprecation_date);
                }
            }
        }
    }

    return std::move(writer).take();
}

// ============================================================================
// Free Functions (Backward Compatible API)
// ============================================================================

namespace {

bool has_1m_context_suffix(std::string_view model_id) {
    const std::string trimmed = core::utils::str::trim_ascii_copy(model_id);
    if (trimmed.size() < 4) return false;

    const std::size_t tail = trimmed.size() - 4;
    return trimmed[tail] == '['
        && trimmed[tail + 1] == '1'
        && (trimmed[tail + 2] == 'm' || trimmed[tail + 2] == 'M')
        && trimmed[tail + 3] == ']';
}

std::string normalize_context_lookup_model(std::string_view model_id) {
    std::string normalized = core::utils::str::trim_ascii_copy(model_id);
    if (normalized.empty()) return normalized;

    if (has_1m_context_suffix(normalized)) {
        normalized = core::utils::str::trim_ascii_copy(
            std::string_view(normalized).substr(0, normalized.size() - 4));
    }

    const std::string lowered = core::utils::str::to_lower_ascii_copy(normalized);
    // Same alias targets the Anthropic protocol resolves before a request, so
    // the context window is always measured for the model that gets called.
    if (lowered == "sonnet") {
        return std::string(claude::kDefaultSonnet);
    }
    if (claude::is_fable_alias(lowered)) {
        return std::string(claude::kDefaultFable);
    }
    if (lowered == "haiku") {
        return std::string(claude::kDefaultHaiku);
    }
    if (lowered == "opusplan") {
        return std::string(claude::kDefaultSonnet);
    }
    if (lowered == "opus") {
        return std::string(claude::kDefaultOpus);
    }
    if (claude::is_opus_55_alias(lowered)) {
        return std::string(claude::kDefaultOpus55);
    }
    return normalized;
}

} // namespace

int served_context_window(std::string_view model_id, std::string_view endpoint, int window) {
    if (window > kQwenOpenWeightsContextWindow && qwen_model_window_is_commercial(model_id)
        && !is_qwen_commercial_endpoint(endpoint)) {
        return kQwenOpenWeightsContextWindow;
    }
    return window;
}

int get_max_context_size(std::string_view model_id, std::string_view endpoint) {
    return served_context_window(model_id, endpoint, get_max_context_size(model_id));
}

int get_max_context_size(std::string_view model_id) {
    if (model_id.empty()) return 0;
    if (has_1m_context_suffix(model_id)) {
        return 1'000'000;
    }

    const std::string original = core::utils::str::trim_ascii_copy(model_id);
    const std::string normalized = normalize_context_lookup_model(model_id);

    // Try new registry first
    auto& registry = ModelRegistry::instance();
    int size = registry.get_max_context_size(normalized);
    if (size > 0) {
        return size;
    }

    // Fall back to legacy heuristic matching on the normalized model.
    size = ModelRegistry::get_max_context_size_legacy(normalized);
    if (size > 0) {
        return size;
    }

    // If normalization changed the model (aliases like "sonnet"/"opus"), stop here.
    // This prevents older alias registrations from overriding newer Claude mappings.
    if (normalized != original) {
        return 0;
    }

    // Try the original model string too (in case external code passed a
    // canonical model we do not normalize specially).
    size = registry.get_max_context_size(model_id);
    if (size > 0) {
        return size;
    }

    return ModelRegistry::get_max_context_size_legacy(model_id);
}

bool model_supports(std::string_view model_id, ModelCapability cap) {
    return ModelRegistry::instance().supports(model_id, cap);
}

std::optional<ModelTier> get_model_tier(std::string_view model_id) {
    return ModelRegistry::instance().get_tier(model_id);
}

} // namespace core::llm
