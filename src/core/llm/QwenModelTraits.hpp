#pragma once

#include "ModelRegistry.hpp"

#include <optional>
#include <string_view>
#include <vector>

namespace core::llm {

[[nodiscard]] std::vector<int> qwen_model_generation(std::string_view model_id);
[[nodiscard]] bool is_qwen_text_model(std::string_view model_id);
/// The models Qwen Code stamps `vl_high_resolution_images` for: the VL/plus
/// families whose per-image token cap the flag raises. Vision-capable models
/// outside this list (qwen3.8, qwen4-max) ignore the flag, so it is not sent.
[[nodiscard]] bool qwen_model_supports_high_resolution_images(
    std::string_view model_id);
/// DashScope's OpenAI-compatible Qwen models require `content:""` when an
/// assistant tool-call turn has no visible text. Third-party models hosted on
/// DashScope retain their own OpenAI-compatible null-content contract.
[[nodiscard]] bool qwen_model_requires_nonnull_assistant_content(
    std::string_view model_id);
/// Qwen's own models take `tool_choice:"none"` and keep the cached prefix
/// (checked on Token Plan with 3.7, 3.8 and 4, thinking on and off). The
/// third-party models DashScope hosts may take only "auto" (MiMo does).
[[nodiscard]] bool qwen_model_supports_tool_choice_none(
    std::string_view model_id);
[[nodiscard]] bool qwen_model_supports_vision(std::string_view model_id);
[[nodiscard]] bool qwen_model_supports_token_plan_hosted_tools(
    std::string_view model_id);
[[nodiscard]] bool qwen_model_supports_tiered_effort(
    std::string_view model_id);
[[nodiscard]] std::vector<ModelInfo> qwen_coding_plan_fallback_models();
/// Endpoint-local cards; never publish these over the native vendor registry.
[[nodiscard]] std::optional<ModelInfo> qwen_hosted_model_info(std::string_view model);
[[nodiscard]] int qwen_endpoint_context_window(std::string_view model);
[[nodiscard]] int qwen_endpoint_output_limit(std::string_view model);
/// Output cap with thinking disabled, or 0 when it equals the endpoint cap.
[[nodiscard]] int qwen_non_thinking_output_limit(std::string_view model);
/// Qwen4-Max takes its own effort ladder (low/high/xhigh) and budget table.
[[nodiscard]] bool qwen_model_is_qwen4_max(std::string_view model);
/// Qwen Code isQwen4NativeEffortModel: qwen4-max and qwen4-35b declare only
/// low/high/xhigh, so `medium` is raised to `high` and `max` lowered to xhigh.
[[nodiscard]] bool qwen_model_has_qwen4_native_efforts(std::string_view model);

/// Match official URL hosts exactly, including regional and QwenCloud hosts.
[[nodiscard]] bool is_qwen_token_plan_endpoint(std::string_view base_url);
[[nodiscard]] bool is_qwen_coding_plan_endpoint(std::string_view base_url);
[[nodiscard]] bool is_qwencloud_endpoint(std::string_view base_url);
[[nodiscard]] bool is_qwen_standard_endpoint(std::string_view base_url);

/// The open-weights Qwen family window (Qwen Code tokenLimits.ts `/^qwen/`).
inline constexpr int kQwenOpenWeightsContextWindow = 262144;
/// Ids whose 1M window belongs to Alibaba's commercial deployment (Qwen Code
/// `commercialQwenOnly` rows: qwen3.x, qwen4*, qwen3-coder-plus/flash, the
/// latest aliases and coder-model). The same weights served elsewhere get
/// the open-weights window (Qwen Code #13415).
[[nodiscard]] bool qwen_model_window_is_commercial(std::string_view model);
/// Qwen Code isQwenCommercialBaseUrl: an empty URL, a value that is not a URL,
/// a DashScope / Model Studio / QwenCloud / Alibaba gateway host, or qwen.ai.
[[nodiscard]] bool is_qwen_commercial_endpoint(std::string_view base_url);

/// Model Studio's OpenAI-compatible endpoints that stream tool arguments as
/// they are generated when asked with `tool_stream:true`: an https regional
/// DashScope host or any *.maas.aliyuncs.com host (Token Plan, workspace,
/// trial), at /compatible-mode/v1. Qwen Code 0.29 sends it nowhere else.
[[nodiscard]] bool is_dashscope_tool_stream_endpoint(std::string_view base_url);
/// Models that switched from buffered to incremental tool arguments in Model
/// Studio's streaming tests: qwen4-max, qwen3.8-max, qwen3.8-flash and
/// qwen3.7-plus, plus their dated snapshots.
[[nodiscard]] bool qwen_model_streams_tool_arguments(std::string_view model);

} // namespace core::llm
