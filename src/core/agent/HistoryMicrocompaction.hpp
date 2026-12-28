#pragma once

#include "../llm/Models.hpp"

#include <chrono>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace core::agent::history_microcompaction {

/// The placeholder a cleared tool result carries. Identical to Qwen Code's
/// MICROCOMPACT_CLEARED_MESSAGE so a transcript reads the same across clients.
inline constexpr std::string_view kClearedToolResult =
    "[Old tool result content cleared]";

/// Microcompaction knobs, mirroring Qwen Code's clearContextOnIdle defaults
/// (services/microcompaction/microcompact.ts): a size trigger on the cumulative
/// tool-result chars, an idle trigger on the gap since the last model exchange,
/// and a per-kind budget of most-recent results the clearing never touches.
struct Settings {
    /// Cumulative tool-result chars that arm the size trigger; 0 disables it.
    std::size_t tool_results_total_chars_threshold = 500'000;
    /// Most-recent clearable results (and media parts) each trigger protects.
    std::size_t keep_recent = 5;
    /// Idle gap that arms the time trigger; 0 disables it.
    std::chrono::minutes idle_threshold{60};
    /// A preview must stay when this step cannot call read_tool_result.
    bool can_read_saved_results = true;
};

struct Report {
    /// "" when nothing changed, else "size" or "idle".
    std::string trigger;
    std::size_t tools_cleared = 0;
    /// The cleared results that came from a read tool: the read cache's
    /// "unchanged" stub must stop pointing at them.
    std::size_t reads_cleared = 0;
    std::size_t media_cleared = 0;
    std::size_t tool_chars_before = 0;
    std::size_t tool_chars_after = 0;
    /// Rough estimate (chars/3 plus flat media budgets), for notices only.
    std::size_t tokens_saved = 0;

    [[nodiscard]] bool changed() const noexcept {
        return tools_cleared > 0 || media_cleared > 0;
    }
};

/// Clears stale tool results (and, on the idle trigger, stale inline media)
/// from @p history in place, keeping the conversation's recent working set.
///
/// Size trigger: when the tool results together exceed the threshold, the
/// oldest results lose their saved previews or become kClearedToolResult down to a QUARTER of
/// the threshold — not just below it. Stopping at the threshold would re-trigger
/// and rewrite one more result on every following turn, breaking the provider
/// prompt-cache prefix each time (Qwen Code's own rationale). Qwen Code stops
/// at half; replaying Filo's recorded sessions (December 2026) put a quarter
/// 4% cheaper on Claude and 9% on OpenAI: every clear re-sends what it leaves,
/// and cleared results are rarely read again.
///
/// Idle trigger: after @p settings.idle_threshold without a model exchange,
/// old results and media are cleared regardless of size. Media in a user
/// message becomes a text part; media in a tool result is removed and noted
/// in its content, as degrade_tool_result_media does.
///
/// Never cleared: error results, empty results, already-cleared placeholders,
/// offload references (only the preview can go), skill instructions,
/// unsaved script output, tools outside the compactable
/// set (subagent and fork deliveries, conversation reads, question answers,
/// skill activations, ...), and the pending
/// region — everything after the last assistant message, which the model has
/// not read yet (the tool-result batch about to be sent, new user attachments).
///
/// @p last_exchange_at is the last successful model exchange of this
/// conversation, when known; without it only the size trigger can fire.
[[nodiscard]] Report microcompact(
    std::vector<core::llm::Message>& history,
    std::optional<std::chrono::system_clock::time_point> last_exchange_at,
    std::chrono::system_clock::time_point now,
    const Settings& settings = {});

} // namespace core::agent::history_microcompaction