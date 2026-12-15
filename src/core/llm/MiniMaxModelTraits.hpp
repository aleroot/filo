#pragma once
#include "ModelRegistry.hpp"
#include "MiniMaxEndpoints.hpp"
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>

namespace core::llm {
/// Pay-as-you-go default (mmx-cli defaults own API keys to Flash).
inline constexpr std::string_view kMiniMaxDefaultModel = "MiniMax-M3.1-Flash";
/// The flagship. MiniMax Code's delivered `model_order` lists it first, so it
/// is the M Plan default; on Go, Explore and Build it draws on the weekly
/// quota only.
inline constexpr std::string_view kMiniMaxM4Model = "MiniMax-M4";
inline constexpr std::string_view kMiniMaxPlanDefaultModel = kMiniMaxM4Model;
/// M4 served faster at twice the list price: pay-as-you-go only (the M Plan
/// rejects it), otherwise the same parameters as M4.
inline constexpr std::string_view kMiniMaxM4HighspeedModel = "MiniMax-M4-Highspeed";
/// The delivered catalog's second model (`model_order` M4, DeepSeek-Flash,
/// Flash, M3), currently the DeepSeek-V4.1-Flash-1214 snapshot: a Flash-class
/// model that thinks at the server's default effort and takes text and images
/// only.
inline constexpr std::string_view kMiniMaxDeepSeekFlashModel = "DeepSeek-Flash";
// Documented context ceiling for every curated model. Discovery keeps the
// tighter of this and any API-reported `max_input_tokens`.
inline constexpr int kMiniMaxContextWindow = 1000000;
// Working window MiniMax Code uses for M3 and Flash unless the user opts into
// 1M (`higher_usage`). For pay-as-you-go M3 this is also the price boundary:
// input above 512k tokens is billed at twice the rate. Flash's list price is
// flat, so its working default stays at the ceiling.
inline constexpr int kMiniMaxConservativeContextWindow = 512000;
// The 400k working window MiniMax Code's delivered catalog gives M4 and
// DeepSeek-Flash (`limit.context`, with `context_window_options`
// [400000, 1000000]).
inline constexpr int kMiniMaxM4ContextWindow = 400000;
// MiniMax Code's `limit.output` for every curated model, near the documented
// recommendation of 131072. The Messages reference allows up to 262144 for M4
// and 524288 for M3.1-Flash and M3 (oh-my-pi sends M4's 262144); thinking
// counts toward it, so a larger value only lengthens a runaway reply.
inline constexpr int kMiniMaxOutputLimit = 128000;
// MiniMax Code's `max_request_body_bytes` for the Messages endpoint.
inline constexpr std::size_t kMiniMaxRequestBodyLimit = 64 * 1024 * 1024;

[[nodiscard]] std::string canonical_minimax_model(std::string_view model);
[[nodiscard]] std::optional<ModelInfo> minimax_model_info(std::string_view model);
[[nodiscard]] bool is_minimax_plan_model(std::string_view model);
/// On Go, Explore and Build, M4 and DeepSeek-Flash consume only the weekly M
/// Plan quota; the 5-hour window does not apply to them.
[[nodiscard]] bool is_minimax_weekly_only_model(std::string_view model);
/// Images one user message may inline: the delivered catalog's
/// `max_attachments_count`, 9 for M3 and 4 for every other model.
[[nodiscard]] std::size_t minimax_attachments_per_message(std::string_view model);
/// Explicit provider `context_window` values: the working windows MiniMax
/// Code offers (400000, 512000) and the 1M ceiling. 0 means model default.
[[nodiscard]] bool is_minimax_context_window_choice(int configured) noexcept;
/// Working context for admission and compaction. `configured` 0 keeps the
/// model default (M4, M4-Highspeed and DeepSeek-Flash at 400k, M3 at 512k,
/// Flash at 1M).
/// An explicit choice replaces that default and is still capped at the 1M
/// ceiling.
[[nodiscard]] int minimax_working_context_window(std::string_view model,
                                                 int configured = 0) noexcept;

/// MiniMax counts thinking toward `max_tokens`; a short output budget at a
/// deep effort ends with `stop_reason: max_tokens` and no text. Returns the
/// deepest effort that still leaves such a request room for its answer, or
/// empty when the budget imposes no ceiling.
[[nodiscard]] std::string_view minimax_effort_ceiling(int max_tokens) noexcept;
} // namespace core::llm
