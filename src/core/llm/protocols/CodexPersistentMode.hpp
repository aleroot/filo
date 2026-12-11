#pragma once

#include "../ReasoningCapabilities.hpp"

#include <chrono>
#include <string>
#include <string_view>

/// The ChatGPT backend's persistent mode (codex-rs core/src/context/
/// world_state/persistent_mode.rs, rust-v0.177.2): the developer messages
/// that tell GPT-6.3 Astra it may work on one request against a time budget.
/// Each builder returns a complete Responses input item.
namespace core::llm::protocols::codex_persistent {

/// The GPT-6.3 Astra row of codex-rs models.json (rust-v0.177.2): what the
/// CLI uses until a `/models` response publishes its own.
[[nodiscard]] const PersistentEffortProfile& bundled_profile();

/// `<persistent_mode>` developer message with the catalog's instructions,
/// adapted to Filo's tools. Empty when the instructions are empty.
[[nodiscard]] std::string mode_item(std::string_view instructions);
/// The message that retires earlier persistent-mode instructions.
[[nodiscard]] std::string mode_removal_item();

/// The budget a turn opens with: the instructions, then the deadline.
[[nodiscard]] std::string turn_budget_item(const PersistentEffortProfile::TurnBudget& budget,
                                           std::chrono::system_clock::time_point deadline);
/// A renewed deadline inside the same turn.
[[nodiscard]] std::string turn_budget_renewal_item(const PersistentEffortProfile::TurnBudget& budget,
                                                   std::chrono::system_clock::time_point deadline);
/// The message that retires an earlier turn's budget.
[[nodiscard]] std::string turn_budget_removal_item();

/// codex-rs CurrentTimeReminder::formatted_time: `%Y-%m-%d %H:%M:%S UTC`.
[[nodiscard]] std::string format_deadline(std::chrono::system_clock::time_point deadline);

} // namespace core::llm::protocols::codex_persistent
