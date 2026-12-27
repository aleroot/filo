#include "QwenProvider.hpp"
#include "QwenRequestBudget.hpp"

#include "core/llm/QwenModelTraits.hpp"
#include "core/llm/MediaRejection.hpp"
#include "core/llm/ModelMetadata.hpp"
#include "core/llm/ModelRegistry.hpp"
#include "core/llm/ReasoningEffortResolution.hpp"
#include "core/llm/protocols/DashScopeProtocol.hpp"
#include "core/utils/StringUtils.hpp"

#include <algorithm>

namespace core::llm::providers {
namespace {
std::optional<ModelInfo> cached_model_info(std::string_view catalog, std::string_view model,
                                           std::optional<int32_t> limit) {
    const auto snapshot = ModelCatalogAvailability::instance().snapshot(catalog);
    auto fallback = ModelRegistry::instance().lookup(model);
    if (auto hosted = qwen_hosted_model_info(model)) {
        // Do not import native-vendor context, pricing or wire policy into
        // a model served by this gateway.
        // Retain an existing output allowance where no gateway cap is known;
        // enriching a sparse catalog must not shorten existing GLM responses.
        if (hosted->max_output_tokens == 0 && fallback) {
            hosted->max_output_tokens = fallback->max_output_tokens;
        }
        fallback = std::make_shared<ModelInfo>(std::move(*hosted));
    }
    const int endpoint_window = qwen_endpoint_context_window(model);
    if (endpoint_window > 0) {
        auto scoped = fallback ? std::make_shared<ModelInfo>(*fallback) : std::make_shared<ModelInfo>();
        scoped->canonical_id = std::string(model);
        scoped->context_window = endpoint_window;
        fallback = std::move(scoped);
    }
    auto info = resolve_model_metadata(model, snapshot.models, fallback).model;
    // The meter and the outbound budget must use the same working window.
    if (limit) {
        if (!info) info.emplace();
        if (info->context_window <= 0 || info->context_window > *limit) {
            info->context_window = *limit;
        }
    }
    return info;
}

// A 400 that says the endpoint refuses a request with thinking disabled.
//
// The legacy hybrid family names `enable_thinking` ("enable_thinking must be
// true"); the tiered family names `reasoning_effort` and rejects the "none"
// disable. Both mean the same thing to the caller: turn thinking back on at
// the lowest budget.
[[nodiscard]] bool rejects_disabled_thinking(std::string_view message) {
    const bool names_knob = message.find("enable_thinking") != std::string_view::npos
        || message.find("reasoning_effort") != std::string_view::npos;
    if (!names_knob) return false;
    if (message.find("must be true") != std::string_view::npos
        || message.find("restricted to true") != std::string_view::npos) {
        return true;
    }
    if (message.find("reasoning_effort") == std::string_view::npos) return false;
    return message.find("must be") != std::string_view::npos
        || message.find("not support") != std::string_view::npos
        || message.find("unsupported") != std::string_view::npos
        || message.find("invalid") != std::string_view::npos;
}
} // namespace

QwenProvider::QwenProvider(Options options)
    : QwenProvider(std::move(options), std::make_shared<State>()) {}

QwenProvider::QwenProvider(Options options, std::shared_ptr<State> state)
    : HttpLLMProvider(options.base_url, options.credentials, options.model,
                      make_protocol(options, state), config::ApiType::DashScope,
                      options.provider_name, {}, options.model_selector,
                      options.service_id, options.transport,
                      options.context_window_limit, options.default_effort)
    , options_(std::move(options)), state_(std::move(state)) {}

std::unique_ptr<protocols::ApiProtocolBase> QwenProvider::make_protocol(
    const Options& options, const std::shared_ptr<State>& state) {
    using namespace protocols;
    const std::string catalog = options.service_id.empty() ? options.provider_name : options.service_id;
    // Vendor plan default only. The provider-configured effort is applied to
    // request.effort by the transport (HttpLLMProvider) before the protocol runs.
    const std::string effort = (options.token_plan || options.responses) ? "high" : "";
    const DashScopeRequestLifecycle lifecycle{
        .prepare = [state, catalog, limit = options.context_window_limit, default_effort = effort](ChatRequest& request) {
            // The transport has already resolved the model, refreshed its
            // catalog, and normalized media. Reuse that snapshot; no second
            // discovery, transport hook, or generic request metadata is needed.
            const auto model = cached_model_info(catalog, request.model, limit);
            std::size_t prompt_estimate;
            {
                std::lock_guard lock(state->mutex);
                request.max_tokens = state->requested_max_tokens;
                if (state->required_thinking_models.contains(request.model)
                    && is_reasoning_off_effort(request.effort.empty() ? default_effort : request.effort)) {
                    request.effort = "low";
                }
                if (state->model != request.model) {
                    state->last_context_estimate = 0;
                    state->last_prompt_tokens = 0;
                }
                state->model = request.model;
                state->context_estimate = QwenRequestBudget::estimate_history(request.messages);
                state->anchor = conversation::Anchor::of(request.messages);
                prompt_estimate = calibrated_estimate(*state, request.messages, state->context_estimate);
            }
            QwenRequestBudget::prepare(request, model ? &*model : nullptr, prompt_estimate);
        },
        .failure = [state](int status, std::string_view message) {
            if (status != 400) return;
            std::lock_guard lock(state->mutex);
            state->status = status;
            state->error_message = message;
        },
        .prompt_usage = [state](int32_t tokens) {
            std::lock_guard lock(state->mutex);
            state->prompt_tokens = tokens;
        },
    };
    // Alibaba Model Studio (aliyuncs.com) serves qwen3.8 with all five effort
    // tiers; QwenCloud hosts only offer low/medium/xhigh (Qwen Code presets).
    const bool full_effort_ladder = !is_qwencloud_endpoint(options.base_url)
        && (is_qwen_standard_endpoint(options.base_url)
            || is_qwen_token_plan_endpoint(options.base_url));
    const bool tool_stream = is_dashscope_tool_stream_endpoint(options.base_url);
    if (options.responses) {
        return std::make_unique<DashScopeResponsesProtocol>(DashScopeResponsesProtocol::Options{
            .default_effort = effort,
            .enable_hosted_tools = options.token_plan,
            .deployment = options.token_plan ? DashScopeDeployment::TokenPlan : DashScopeDeployment::Standard,
            .lifecycle = lifecycle,
            .full_effort_ladder = full_effort_ladder,
        });
    }
    if (options.token_plan) {
        return std::make_unique<DashScopeTokenPlanProtocol>(DashScopeTokenPlanProtocol::Options{
            .thinking_budget = options.thinking_budget,
            .default_effort = effort,
            .lifecycle = lifecycle,
            .full_effort_ladder = full_effort_ladder,
            .tool_stream = tool_stream,
        });
    }
    return std::make_unique<DashScopeProtocol>(options.thinking_budget, effort,
                                             DashScopeDeployment::Standard, lifecycle,
                                             full_effort_ladder, tool_stream);
}

void QwenProvider::stream_response(const ChatRequest& request,
                                  std::function<void(const StreamChunk&)> callback) {
    cancelled_.store(false, std::memory_order_release);
    ChatRequest effective = request;
    // Clamp before the shared validator sees the endpoint's smaller model
    // card. The caller's request and native MiniMax provider remain intact.
    const auto model = effective.model.empty() ? options_.model : effective.model;
    if (effective.max_tokens) {
        if (const int cap = qwen_endpoint_output_limit(model); cap > 0) {
            effective.max_tokens = std::min(*effective.max_tokens, cap);
        }
        if (options_.context_window_limit) {
            effective.max_tokens = std::min(*effective.max_tokens, *options_.context_window_limit);
        }
    }

    // A thinking repair, then Qwen Code's 400-media ladder (only the parts
    // the error names, then every part): at most four sends.
    RequestRepair repair;
    for (int attempt = 0; attempt < 4; ++attempt) {
        if (cancelled_.load(std::memory_order_acquire)) {
            callback(StreamChunk::make_final());
            return;
        }
        {
            std::lock_guard lock(state_->mutex);
            state_->status = 0;
            state_->error_message.clear();
            state_->prompt_tokens = 0;
            state_->requested_max_tokens = effective.max_tokens;
        }
        std::optional<StreamChunk> error;
        bool emitted_output = false;
        HttpLLMProvider::stream_response(effective, [&](const StreamChunk& chunk) {
            if (chunk.reset_attempt) {
                {
                    std::lock_guard lock(state_->mutex);
                    state_->prompt_tokens = 0;
                    state_->status = 0;
                    state_->error_message.clear();
                }
                emitted_output = false;
                callback(chunk);
                return;
            }
            if (chunk.is_error && !emitted_output) {
                error = chunk;
                return;
            }
            if (error) return;
            if (chunk.is_final && !chunk.is_error) record_context_usage();
            emitted_output = emitted_output || !chunk.content.empty()
                || !chunk.reasoning_content.empty() || !chunk.tools.empty();
            callback(chunk);
        });
        if (!error) return;
        if (!cancelled_.load(std::memory_order_acquire) && repair_request(effective, repair)) continue;
        callback(*error);
        return;
    }
}

bool QwenProvider::repair_request(ChatRequest& request, RequestRepair& repair) {
    std::string raw_message;
    {
        std::lock_guard lock(state_->mutex);
        if (state_->status != 400) return false;
        raw_message = state_->error_message;
        request.model = state_->model;
    }
    const std::string message = core::utils::str::to_lower_ascii_copy(raw_message);
    if (!repair.thinking
        && is_reasoning_off_effort(request.effort.empty() ? configured_effort() : request.effort)
        && !HttpLLMProvider::reasoning_capabilities(request.model).supports(ReasoningCapability::Required)
        && rejects_disabled_thinking(message)) {
        std::lock_guard lock(state_->mutex);
        state_->required_thinking_models.insert(request.model);
        request.effort = "low";
        repair.thinking = true;
        return true;
    }
    // A 400 on a request with media: omit only the parts the provider's
    // message implicates, then, if it still fails, every part; each
    // placeholder carries the provider's reason (Qwen Code #20115, #20170).
    constexpr MediaDegradationOptions kinds{.images = true, .videos = true, .audio = false};
    if (repair.media == RequestRepair::Media::All
        || !(request_has_image_input(request) || request_has_video_input(request))) {
        return false;
    }
    std::vector<std::string> secrets;
    try {
        if (options_.credentials) {
            for (auto& [_, value] : options_.credentials->get_auth().headers) secrets.push_back(std::move(value));
        }
    } catch (...) {
        // The echoed-credential patterns still redact what they recognise.
    }
    const std::string reason = format_media_rejection_reason(raw_message, secrets);
    if (repair.media == RequestRepair::Media::None) {
        if (const auto parts = select_rejected_media_parts(request, raw_message, kinds)) {
            omit_rejected_media(request, *parts, reason, kinds);
            repair.media = RequestRepair::Media::Targeted;
            return true;
        }
    }
    omit_rejected_media(request, {}, reason, kinds);
    repair.media = RequestRepair::Media::All;
    return true;
}

void QwenProvider::record_context_usage() {
    std::lock_guard lock(state_->mutex);
    if (state_->prompt_tokens <= 0) return;
    state_->last_context_estimate = state_->context_estimate;
    state_->last_prompt_tokens = state_->prompt_tokens;
    state_->last_anchor = state_->anchor;
}

std::size_t QwenProvider::calibrated_estimate(
    const State& state, std::span<const Message> messages, std::size_t estimate) noexcept {
    // The measurement only applies to a conversation that still begins with
    // what it measured: another provider may have compacted or rewound it
    // since, and this provider would never have heard.
    return state.last_prompt_tokens > 0 && estimate >= state.last_context_estimate
            && state.last_anchor.extended_by(messages)
        ? std::max(estimate, static_cast<std::size_t>(state.last_prompt_tokens) + estimate - state.last_context_estimate)
        : estimate;
}

std::size_t QwenProvider::estimate_context_tokens(
    const std::vector<Message>& messages, std::string_view model) const noexcept {
    // Uncalibrated: the agent calibrates every provider's estimate against
    // the prompt sizes it reported, per model, and counts the tools itself.
    return QwenRequestBudget::estimate_history(messages, [&](const Message& message) {
        return replays_reasoning_text(message, model);
    }) - QwenRequestBudget::kEnvelopeTokens;
}

int QwenProvider::max_context_size() const noexcept {
    return max_context_size_for({});
}

int QwenProvider::max_context_size_for(std::string_view requested) const noexcept {
    const std::string model = !requested.empty() ? std::string(requested)
        : !options_.model.empty() ? options_.model : get_last_model();
    const auto catalog = options_.service_id.empty() ? options_.provider_name : options_.service_id;
    if (const auto info = cached_model_info(catalog, model, options_.context_window_limit);
        info && info->context_window > 0) {
        return info->context_window;
    }
    const int fallback = qwen_endpoint_context_window(model);
    return fallback > 0 ? fallback : HttpLLMProvider::max_context_size_for(model);
}

ReasoningCapabilities QwenProvider::reasoning_capabilities(std::string_view model) const noexcept {
    const auto capabilities = HttpLLMProvider::reasoning_capabilities(model);
    std::lock_guard lock(state_->mutex);
    if (!state_->required_thinking_models.contains(std::string(model))) return capabilities;
    auto bits = capabilities.bits();
    bits &= ~static_cast<ReasoningCapabilities::Storage>(ReasoningCapability::Disable);
    bits |= static_cast<ReasoningCapabilities::Storage>(ReasoningCapability::Required);
    return ReasoningCapabilities::from_bits(bits);
}

void QwenProvider::cancel() {
    cancelled_.store(true, std::memory_order_release);
    HttpLLMProvider::cancel();
}

void QwenProvider::reset_conversation_state() {
    HttpLLMProvider::reset_conversation_state();
    std::lock_guard lock(state_->mutex);
    state_->last_context_estimate = 0;
    state_->last_prompt_tokens = 0;
    state_->last_anchor = {};
}

std::shared_ptr<LLMProvider> QwenProvider::fork_for_parallel_request() const {
    auto fork = std::make_shared<QwenProvider>(options_);
    fork->share_configured_effort(*this);
    std::lock_guard lock(state_->mutex);
    fork->state_->required_thinking_models = state_->required_thinking_models;
    return fork;
}
} // namespace core::llm::providers
