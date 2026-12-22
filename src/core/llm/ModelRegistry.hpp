#pragma once

#include "ReasoningCapabilities.hpp"
#include "CatalogSku.hpp"
#include "CatalogToolMode.hpp"
#include "../utils/AtomicSharedPtr.hpp"

#include <array>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace core::llm {
struct TokenUsage;

// ============================================================================
// Model Capabilities Bitmap (efficient feature testing)
// ============================================================================

/**
 * @brief Model capability flags for efficient feature detection.
 * 
 * These flags represent what a model can do. Use has_capability() to test.
 */
enum class ModelCapability : uint32_t {
    None                = 0,
    TextInput           = 1 << 0,   ///< Basic text input
    TextOutput          = 1 << 1,   ///< Basic text output
    Vision              = 1 << 2,   ///< Image understanding (multimodal)
    FunctionCalling     = 1 << 3,   ///< Tool/function calling
    JsonMode            = 1 << 4,   ///< Structured JSON output mode
    Streaming           = 1 << 5,   ///< SSE streaming support
    Reasoning           = 1 << 6,   ///< Extended thinking/reasoning (o1, Claude extended)
    SystemPrompts       = 1 << 7,   ///< Supports system/developer prompts
    ParallelToolCalls   = 1 << 8,   ///< Can call multiple tools at once
    TokenCounting       = 1 << 9,   ///< Native token counting endpoint
    PromptCaching       = 1 << 10,  ///< Supports prompt caching for cost reduction
    Logprobs            = 1 << 11,  ///< Can return log probabilities
    Embeddings          = 1 << 12,  ///< Has embedding variant
    VideoInput          = 1 << 13,  ///< Video understanding (multimodal)
    PdfInput            = 1 << 14,  ///< Native PDF document input
    Citations           = 1 << 15,  ///< Provider-native citation generation
    CodeExecution       = 1 << 16,  ///< Provider-hosted code execution
    Batch               = 1 << 17,  ///< Provider batch inference API
    ContextManagement   = 1 << 18,  ///< Provider-native context management
    AudioInput          = 1 << 19,  ///< Audio understanding (multimodal)
};

using ModelCapabilities = uint32_t;

/**
 * @brief Check if a capability set includes a specific capability.
 */
[[nodiscard]] constexpr bool has_capability(ModelCapabilities caps, ModelCapability cap) noexcept {
    return (caps & static_cast<uint32_t>(cap)) != 0;
}

[[nodiscard]] constexpr ModelCapabilities operator|(ModelCapability a, ModelCapability b) noexcept {
    return static_cast<uint32_t>(a) | static_cast<uint32_t>(b);
}

[[nodiscard]] constexpr ModelCapabilities operator|(ModelCapabilities a, ModelCapability b) noexcept {
    return a | static_cast<uint32_t>(b);
}

struct ModelCapabilityName {
    ModelCapability cap;
    std::string_view name;
};

inline constexpr std::array<ModelCapabilityName, 20> kModelCapabilityNames{{
    {ModelCapability::TextInput, "text_input"},
    {ModelCapability::TextOutput, "text_output"},
    {ModelCapability::Vision, "vision"},
    {ModelCapability::FunctionCalling, "function_calling"},
    {ModelCapability::JsonMode, "json_mode"},
    {ModelCapability::Streaming, "streaming"},
    {ModelCapability::Reasoning, "reasoning"},
    {ModelCapability::SystemPrompts, "system_prompts"},
    {ModelCapability::ParallelToolCalls, "parallel_tool_calls"},
    {ModelCapability::TokenCounting, "token_counting"},
    {ModelCapability::PromptCaching, "prompt_caching"},
    {ModelCapability::Logprobs, "logprobs"},
    {ModelCapability::Embeddings, "embeddings"},
    {ModelCapability::VideoInput, "video_input"},
    {ModelCapability::PdfInput, "pdf_input"},
    {ModelCapability::Citations, "citations"},
    {ModelCapability::CodeExecution, "code_execution"},
    {ModelCapability::Batch, "batch"},
    {ModelCapability::ContextManagement, "context_management"},
    {ModelCapability::AudioInput, "audio_input"},
}};

inline constexpr std::array<ModelCapabilityName, 5> kModelCapabilityAliases{{
    {ModelCapability::TextInput, "text"},
    {ModelCapability::FunctionCalling, "tools"},
    {ModelCapability::JsonMode, "json"},
    {ModelCapability::VideoInput, "video"},
    {ModelCapability::AudioInput, "audio"},
}};

[[nodiscard]] constexpr std::string_view to_string(ModelCapability cap) noexcept {
    for (const auto& entry : kModelCapabilityNames) {
        if (entry.cap == cap) return entry.name;
    }
    return "unknown";
}

[[nodiscard]] constexpr std::optional<ModelCapability>
model_capability_from_string(std::string_view value) noexcept {
    for (const auto& entry : kModelCapabilityNames) {
        if (entry.name == value) return entry.cap;
    }
    for (const auto& entry : kModelCapabilityAliases) {
        if (entry.name == value) return entry.cap;
    }
    return std::nullopt;
}

// ============================================================================
// Model Tier (for routing decisions)
// ============================================================================

/**
 * @brief Model quality/performance tier for intelligent routing.
 * 
 * The router uses this to match task complexity to model capability.
 * Replaces fragile string heuristics with explicit classification.
 */
enum class ModelTier {
    Fast,       ///< Low latency, cost-effective (Haiku, GPT-3.5, Flash, Mini, Nano)
    Balanced,   ///< Good balance of quality and speed (Sonnet, GPT-4o)
    Powerful,   ///< Maximum quality (Opus, GPT-4o-latest, o1)
    Reasoning,  ///< Extended thinking mode required (o1, o3, deep research)
};

[[nodiscard]] constexpr std::string_view to_string(ModelTier tier) noexcept {
    switch (tier) {
        case ModelTier::Fast: return "fast";
        case ModelTier::Balanced: return "balanced";
        case ModelTier::Powerful: return "powerful";
        case ModelTier::Reasoning: return "reasoning";
    }
    return "unknown";
}

[[nodiscard]] constexpr std::optional<ModelTier> tier_from_string(std::string_view s) noexcept {
    if (s == "fast") return ModelTier::Fast;
    if (s == "balanced") return ModelTier::Balanced;
    if (s == "powerful") return ModelTier::Powerful;
    if (s == "reasoning") return ModelTier::Reasoning;
    return std::nullopt;
}

// ============================================================================
// Pricing Information
// ============================================================================

/**
 * @brief Pricing data for cost-aware routing and estimation.
 * 
 * All prices are in USD per 1 million tokens.
 */
struct ModelPricing {
    double input_per_mtok = 0.0;              ///< Standard input tokens
    double output_per_mtok = 0.0;             ///< Standard output tokens
    double cached_input_per_mtok = -1.0;      ///< Cached input (-1 = not supported)
    double prompt_caching_write_per_mtok = -1.0; ///< Write to cache cost
    struct LongContext {
        int32_t threshold = 0;
        double input = 0;
        double output = 0;
        double cache_read = -1;
        double cache_write = -1;
    };
    std::optional<LongContext> long_context = {};
    
    [[nodiscard]] constexpr bool has_cached_pricing() const noexcept {
        return cached_input_per_mtok >= 0;
    }
    
    [[nodiscard]] constexpr bool has_prompt_caching() const noexcept {
        return prompt_caching_write_per_mtok >= 0;
    }
};

// ============================================================================
// Parameter Constraints
// ============================================================================

/**
 * @brief Valid ranges for model parameters.
 */
struct ParameterConstraints {
    struct Range {
        double min = 0.0;
        double max = 0.0;
        
        [[nodiscard]] constexpr bool contains(double value) const noexcept {
            return value >= min && value <= max;
        }
    };
    
    std::optional<Range> temperature;
    std::optional<Range> top_p;
    std::optional<Range> frequency_penalty;
    std::optional<Range> presence_penalty;
    
    // Token limits
    int32_t max_tokens_min = 1;
    int32_t max_tokens_max = 0;  ///< 0 = use max_output_tokens from model
};

/**
 * Provider wire constraints that a model catalog cannot advertise.
 *
 * Provider model catalogs describe features (vision, effort levels, thinking
 * modes) but not how a model rejects request fields. Those rejections are
 * documented per model generation, so they are curated here and merged
 * additively. Protocols read these flags instead of matching model names,
 * which keeps a newly released model working as soon as its card is filled in.
 */
struct ModelWireConstraints {
    /// Reasoning cannot be turned off; effort is the only depth control.
    bool thinking_always_on = false;
    /// The server returns reasoning blocks with empty text unless the request
    /// asks for a display mode.
    bool reasoning_text_hidden = false;
    /// Replayed reasoning is validated against the system prompt, tools, and
    /// earlier messages; the request must say what to do on a mismatch.
    bool reasoning_bound_to_prefix = false;
    /// Non-default sampling parameters are rejected.
    bool fixed_sampling = false;
    /// Forcing a specific tool is rejected.
    bool forced_tool_choice_rejected = false;
    /// Lowest thinking mode suppresses up-front reasoning, retaining tool reasoning.
    bool between_tools_thinking = false;
    bool disabled_thinking = false;
    /// The model accepts `fallbacks: "default"`: a refused turn is retried on
    /// Anthropic's recommended fallback model inside the same response.
    bool server_side_fallback = false;
    /// A top-level system field (Responses `instructions`) is never read from
    /// or written to the prompt cache, while the same text opening the input
    /// is. The system prompt must open the input instead.
    bool instructions_uncached = false;
    /// The request may choose the prompt-cache lifetime (OpenAI
    /// `prompt_cache_options.ttl`, GPT-5.6 and later).
    bool prompt_cache_ttl_selectable = false;

    [[nodiscard]] constexpr bool empty() const noexcept {
        return !thinking_always_on && !reasoning_text_hidden
            && !reasoning_bound_to_prefix && !fixed_sampling
            && !forced_tool_choice_rejected && !between_tools_thinking && !disabled_thinking
            && !server_side_fallback && !instructions_uncached && !prompt_cache_ttl_selectable;
    }
};

/// An automatic compaction threshold that applies only to accounts the
/// provider enrolls in @c variant (for example Antigravity's
/// `checkpoint-variant` experiment flag).
struct CompactionLimitVariant {
    std::string variant;
    int32_t token_limit = 0;
};

// ============================================================================
// Model Information Record (the "Model Card")
// ============================================================================

/**
 * @brief Comprehensive metadata for an LLM model.
 * 
 * This is the core data structure representing a model's capabilities,
 * limits, and characteristics. Think of it as a programmatic model card.
 */
struct ModelInfo {
    // ------------------------------------------------------------------------
    // Identity
    // ------------------------------------------------------------------------
    std::string canonical_id;                    ///< Full model ID, e.g., "gpt-4o-2024-08-06"
    std::vector<std::string> aliases = {};            ///< Alternative names, e.g., "gpt-4o"
    std::string display_name = {};                    ///< Human-readable name
    std::string provider = {};                        ///< Provider key: "openai", "anthropic", etc.
    
    // ------------------------------------------------------------------------
    // Token Limits
    // ------------------------------------------------------------------------
    int32_t context_window = 0;                  ///< Total context window (input + output)
    /// Ceiling a configuration may ask this model for (codex-rs
    /// `max_context_window`). A model can serve more than `context_window`
    /// when the user configures it, but never more than this. Unset: the
    /// model's own window is the only limit.
    std::optional<int32_t> max_context_window = {};
    int32_t max_output_tokens = 0;               ///< Max tokens to generate
    int32_t max_reasoning_tokens = 0;            ///< For reasoning models (0 = not reasoning)
    
    // ------------------------------------------------------------------------
    // Capabilities & Classification
    // ------------------------------------------------------------------------
    ModelCapabilities capabilities = 0;          ///< Bitmap of ModelCapability flags
    bool capabilities_complete = false;          ///< True when the provider supplied an exhaustive capability set
    ModelReasoningProfile reasoning = {};              ///< Advertised effort levels and thinking wire modes
    ModelWireConstraints wire = {};                    ///< Documented request-field rejections for this model
    ModelTier tier = ModelTier::Balanced;        ///< Quality tier for routing
    /// Wire the serving endpoint declares for this model, when its live catalog
    /// names one (Kimi Code publishes `protocol`: `anthropic` | `response`).
    /// Empty means the provider's default wire. Stays on the provider snapshot:
    /// merge_model_metadata does not copy it onto a curated card, and the JSON
    /// registry does not read or write it.
    std::string wire_protocol = {};
    /// The serving endpoint accepts tools declared in the conversation (Kimi
    /// `supports_dynamic_tools`). Provider-scoped like wire_protocol.
    bool declares_tools_in_messages = false;
    /// Rank in the serving endpoint's live catalog; the lowest is its default
    /// model, whose card an unknown model is served with (Codex `priority`;
    /// only the ChatGPT catalog ranks). Provider-scoped like wire_protocol.
    std::optional<int32_t> catalog_priority = {};
    /// `text.verbosity` the serving endpoint's live catalog asks clients to
    /// send (Codex: `default_verbosity` when `support_verbosity`). Empty means
    /// omit the field. Provider-scoped like wire_protocol.
    std::string default_verbosity = {};
    /// `service_tier` ids the serving endpoint's live catalog accepts for this
    /// model (Codex `service_tiers[].id`, e.g. `priority` = Fast). nullopt when
    /// the catalog does not say; an empty list means no optional tier.
    /// Provider-scoped like wire_protocol.
    std::optional<std::vector<std::string>> service_tiers = {};
    /// Tier the live catalog applies when the user configured none (Codex
    /// `default_service_tier`). Empty means omit. Provider-scoped.
    std::string default_service_tier = {};
    /// The live catalog says this model accepts durable reasoning-effort
    /// updates (Codex `supports_reasoning_effort_updates`). Provider-scoped
    /// like `service_tiers`: a refresh must not publish one deployment's
    /// answer as a fact about every later lookup of that id.
    bool supports_reasoning_effort_updates = false;
    /// How this model was trained to call tools (Codex `tool_mode`). A model
    /// fact, unlike the deployment fields above: the public API and the
    /// ChatGPT backend train the same slug the same way. Unspecified keeps
    /// direct function tools.
    CatalogToolMode tool_mode = CatalogToolMode::Unspecified;
    /// What this model's hosted `web_search` tool may return (Codex
    /// `web_search_tool_type`). A model fact like `tool_mode`.
    WebSearchToolType web_search_tool_type = WebSearchToolType::Unspecified;
    /// Codex `model_messages.instructions_template`, the base instructions the
    /// model was trained against. Provider-scoped like `wire_protocol`: a
    /// refresh must not publish one endpoint's prompt as a fact about every
    /// later lookup of the id. Empty when this card did not publish one.
    std::string instructions_template;
    /// Codex `model_messages.collaboration_modes.default` and `.plan`.
    /// Provider-scoped like `instructions_template`. Empty means the catalog
    /// published nothing; the bundled seed stands.
    std::string collaboration_default;
    std::string collaboration_plan;
    /// Codex `model_messages.content_filter_guidance`: what the model hears
    /// after a content filter blocked its answer. Provider-scoped like
    /// `instructions_template`. Empty: the wire's bundled text.
    std::string content_filter_guidance;
    /// Codex `experimental_supported_tools`: harness tools beyond the
    /// standard set this model was trained to call (for example
    /// `request_user_input_async`). A model fact like `tool_mode`.
    std::vector<std::string> experimental_supported_tools;
    /// The wire ids behind this model and what the live catalog fixes for
    /// each (see CatalogSku). Provider-scoped like `wire_protocol`. Empty when
    /// the catalog does not describe SKUs.
    std::vector<CatalogSku> catalog_skus = {};
    /// The model that carries out this one's plans, when the catalog pairs
    /// them (core/agent/PlanHandoff.hpp). Provider-scoped like `wire_protocol`.
    std::string execution_model = {};
    /// Provider-advertised automatic compaction threshold, when supplied.
    std::optional<int32_t> auto_compact_token_limit = {};
    /// Thresholds that replace `auto_compact_token_limit` for an account in
    /// the named variant; see auto_compact_token_limit_for().
    std::vector<CompactionLimitVariant> auto_compact_token_limit_variants = {};
    /// codex-rs `effective_context_window_percent`: the share of the window a
    /// prompt can fill, when the catalog publishes one.
    std::optional<int32_t> effective_context_window_percent = {};
    
    // ------------------------------------------------------------------------
    // Metadata
    // ------------------------------------------------------------------------
    ModelPricing pricing = {};                        ///< Cost information
    std::string knowledge_cutoff = {};                ///< Training data cutoff, e.g., "2024-06"
    std::string deprecation_date = "";           ///< Deprecation date (empty if active)
    std::string expected_completion_date = "";   ///< When deprecated model stops working
    
    // ------------------------------------------------------------------------
    // Constraints
    // ------------------------------------------------------------------------
    ParameterConstraints constraints = {};            ///< Parameter valid ranges
    int32_t max_tool_calls = 32;                 ///< Max parallel tool calls (0 = unlimited)
    
    // ------------------------------------------------------------------------
    // Query Methods
    // ------------------------------------------------------------------------
    
    /**
     * @brief Check if this model supports a specific capability.
     */
    [[nodiscard]] bool supports(ModelCapability cap) const noexcept {
        return has_capability(capabilities, cap);
    }

    /**
     * @brief The automatic compaction threshold for an account in @p variant.
     *
     * The variant's own limit when the card lists one, else
     * `auto_compact_token_limit`. An empty @p variant is the base limit.
     */
    [[nodiscard]] std::optional<int32_t> auto_compact_token_limit_for(
        std::string_view variant) const noexcept {
        if (!variant.empty()) {
            for (const auto& entry : auto_compact_token_limit_variants) {
                if (entry.variant == variant) return entry.token_limit;
            }
        }
        return auto_compact_token_limit;
    }
    
    /**
     * @brief Check if this model is deprecated.
     */
    [[nodiscard]] bool is_deprecated() const noexcept {
        return !deprecation_date.empty();
    }
    
    /**
     * @brief Check if a model ID matches this model (canonical or alias).
     */
    [[nodiscard]] bool matches(std::string_view model_id) const noexcept;
    
    /**
     * @brief Validate a parameter value for this model.
     */
    [[nodiscard]] bool validate_parameter(std::string_view param_name, double value) const noexcept;
    
    /**
     * @brief Estimate cost for a request.
     */
    [[nodiscard]] double estimate_cost(int input_tokens, int output_tokens, 
                                       bool use_cached_input = false) const noexcept;
    [[nodiscard]] double estimate_cost(const TokenUsage& usage) const noexcept;
    
    /**
     * @brief Get effective max tokens (min of max_output_tokens and context_window).
     */
    [[nodiscard]] int32_t effective_max_tokens() const noexcept {
        return max_output_tokens > 0 ? max_output_tokens : context_window;
    }

    /**
     * @brief The window the model actually serves.
     *
     * codex-rs `ModelInfo::resolved_context_window`: the model's own window,
     * or the ceiling when the model publishes only that.
     */
    [[nodiscard]] int32_t resolved_context_window() const noexcept {
        return context_window > 0 ? context_window : max_context_window.value_or(0);
    }
};

// ============================================================================
// Enhanced Model Registry
// ============================================================================

/**
 * @brief Central registry for LLM model metadata and capabilities.
 * 
 * This is a singleton registry that provides:
 * - Lookup of model information by ID or alias
 * - Capability queries for feature detection
 * - Cost estimation for routing decisions
 * - Parameter validation before API calls
 * 
 * Thread-safe: all public methods can be called concurrently.
 * 
 * @note This replaces the static-only API with an instance-based design
 * while maintaining backward compatibility through the static get_max_context_size().
 */
class ModelRegistry {
public:
    // ------------------------------------------------------------------------
    // Singleton Access
    // ------------------------------------------------------------------------
    
    /**
     * @brief Get the global registry instance.
     */
    [[nodiscard]] static ModelRegistry& instance();
    
    // ------------------------------------------------------------------------
    // Core Queries
    // ------------------------------------------------------------------------
    
    /**
     * @brief Look up a model by ID or alias.
     * @return Shared immutable model info, or nullptr if not found.
     */
    [[nodiscard]] std::shared_ptr<const ModelInfo> lookup(std::string_view model_id) const;
    /// lookup() for the model as served at @p endpoint: a window a vendor
    /// publishes for its own deployment does not carry over to another
    /// server of the same weights (see served_context_window).
    [[nodiscard]] std::shared_ptr<const ModelInfo> lookup_served_at(std::string_view model_id,
                                                                    std::string_view endpoint) const;
    
    /**
     * @brief Check if a model is registered.
     */
    [[nodiscard]] bool has_model(std::string_view model_id) const;
    
    /**
     * @brief Get the maximum context window size for a model.
     * @return Context window in tokens, or 0 if unknown.
     */
    [[nodiscard]] int get_max_context_size(std::string_view model_id) const;
    
    /**
     * @brief Static version for backward compatibility.
     * @deprecated Use instance().get_max_context_size() for new code.
     */
    [[nodiscard]] static int get_max_context_size_legacy(std::string_view model_name) noexcept;
    
    /**
     * @brief Get capabilities for a model.
     * @return Capability bitmap, or 0 if model not found.
     */
    [[nodiscard]] ModelCapabilities get_capabilities(std::string_view model_id) const;
    
    /**
     * @brief Check if a model supports a specific capability.
     */
    [[nodiscard]] bool supports(std::string_view model_id, ModelCapability cap) const;
    
    /**
     * @brief Get the tier classification for a model.
     */
    [[nodiscard]] std::optional<ModelTier> get_tier(std::string_view model_id) const;
    
    /**
     * @brief Get full model info.
     */
    [[nodiscard]] std::optional<ModelInfo> get_info(std::string_view model_id) const;
    
    // ------------------------------------------------------------------------
    // Validation
    // ------------------------------------------------------------------------
    
    /**
     * @brief Validate a parameter value for a specific model.
     * @return True if valid, false if invalid or model unknown.
     */
    [[nodiscard]] bool validate_parameter(std::string_view model_id,
                                          std::string_view param_name,
                                          double value) const;
    
    /**
     * @brief Check if max_tokens value is valid for a model.
     */
    [[nodiscard]] bool validate_max_tokens(std::string_view model_id, int max_tokens) const;
    
    // ------------------------------------------------------------------------
    // Batch Queries (for routing)
    // ------------------------------------------------------------------------
    
    /**
     * @brief Get all models in a specific tier.
     */
    [[nodiscard]] std::vector<ModelInfo> filter_by_tier(ModelTier tier) const;
    
    /**
     * @brief Get all models with a specific capability.
     */
    [[nodiscard]] std::vector<ModelInfo> filter_by_capability(ModelCapability cap) const;
    
    /**
     * @brief Get all registered model IDs (canonical).
     */
    [[nodiscard]] std::vector<std::string> list_models() const;
    
    /**
     * @brief Get all models for a provider.
     */
    [[nodiscard]] std::vector<ModelInfo> get_by_provider(std::string_view provider) const;
    
    // ------------------------------------------------------------------------
    // Cost Estimation
    // ------------------------------------------------------------------------
    
    /**
     * @brief Estimate cost for a request.
     * @return Cost in USD, or -1.0 if model not found.
     */
    [[nodiscard]] double estimate_cost(std::string_view model_id,
                                       int input_tokens,
                                       int output_tokens,
                                       bool use_cached_input = false) const;
    
    // ------------------------------------------------------------------------
    // Registration (for dynamic updates)
    // ------------------------------------------------------------------------
    
    /**
     * @brief Register a new model or update existing.
     */
    void register_model(ModelInfo info);

    /**
     * @brief Merge provider-discovered metadata into an existing model card.
     *
     * Discovery responses often prove availability but omit capability, pricing,
     * or token-limit details. Merge keeps existing catalog metadata and applies
     * only concrete fields from the discovered card.
     *
     * @return true if this inserted a new canonical model, false if it updated one.
     */
    bool merge_model(ModelInfo info);
    
    /**
     * @brief Register multiple models.
     */
    void register_models(std::span<const ModelInfo> models);
    
    /**
     * @brief Load built-in default models.
     * Called automatically on first instance() call.
     */
    void load_defaults();
    
    /**
     * @brief Load models from JSON configuration.
     * 
     * JSON format:
     * {
     *   "models": [
     *     {
     *       "canonical_id": "custom-model-v1",
     *       "aliases": ["custom-model"],
     *       "display_name": "Custom Model v1",
     *       "provider": "custom",
     *       "context_window": 32000,
     *       "max_output_tokens": 4096,
     *       "capabilities": ["text", "vision", "tools"],
     *       "tier": "balanced",
     *       "pricing": {"input": 1.0, "output": 3.0},
     *       "knowledge_cutoff": "2024-01"
     *     }
     *   ]
     * }
     * 
     * @param json_data JSON string containing model definitions
     * @return Number of models loaded, or -1 on parse error
     */
    int load_from_json(std::string_view json_data);
    
    /**
     * @brief Load models from JSON file.
     * @param file_path Path to JSON file
     * @return Number of models loaded, or -1 on error
     */
    int load_from_json_file(const std::string& file_path);
    
    /**
     * @brief Export current registry to JSON.
     * @return JSON string representation of all registered models
     */
    [[nodiscard]] std::string export_to_json() const;
    
    /**
     * @brief Clear all registered models.
     */
    void clear();
    
    /**
     * @brief Get count of registered models.
     */
    [[nodiscard]] size_t size() const;

private:
    struct RegistryState;

    ModelRegistry();
    ~ModelRegistry();
    
    // Non-copyable, non-movable
    ModelRegistry(const ModelRegistry&) = delete;
    ModelRegistry& operator=(const ModelRegistry&) = delete;
    
    static void register_aliases(RegistryState& state, const ModelInfo& info);
    
    // Copy-on-write snapshot: writers publish a fresh state under
    // write_mutex_, readers take it lock-free.
    core::utils::AtomicSharedPtr<const RegistryState> state_;
    mutable std::mutex write_mutex_;
    bool defaults_loaded_ = false;
};

// ============================================================================
// Convenience Free Functions
// ============================================================================

/**
 * @brief Get maximum context size (backward compatible API).
 * 
 * This is the legacy static API. It delegates to the singleton registry
 * but falls back to the original heuristic matching for unknown models.
 */
[[nodiscard]] int get_max_context_size(std::string_view model_id);
/// get_max_context_size() for the model as served at @p endpoint.
[[nodiscard]] int get_max_context_size(std::string_view model_id, std::string_view endpoint);

/**
 * @brief The part of @p window that holds at @p endpoint.
 *
 * Some vendors publish a window that belongs to their own deployment rather
 * than to the weights (Qwen's 1M windows are Alibaba's; the open weights run
 * at 256K elsewhere, Qwen Code #13415). An endpoint that is not that
 * deployment gets the weights' window. Windows the endpoint or the user
 * states are not registry knowledge and never pass through here.
 */
[[nodiscard]] int served_context_window(std::string_view model_id, std::string_view endpoint, int window);

/**
 * @brief Check if a model supports a capability.
 */
[[nodiscard]] bool model_supports(std::string_view model_id, ModelCapability cap);

/**
 * @brief Get model tier for routing.
 */
[[nodiscard]] std::optional<ModelTier> get_model_tier(std::string_view model_id);

} // namespace core::llm
