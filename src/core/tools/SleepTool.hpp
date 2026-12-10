#pragma once

#include "Tool.hpp"

#include <chrono>
#include <expected>
#include <functional>
#include <string>
#include <string_view>

namespace core::tools {

// A wait the model asks for while it watches something finish (a build, a
// deployment, a CI run). It ends early when the user sends a message or the
// turn is stopped, so waiting never keeps the user out. Codex offers it as
// `clock.sleep` (codex-rs core/src/tools/handlers/sleep.rs); the Agent
// serves it because only the Agent knows when input arrives.

/// Longest wait one call may ask for (codex-rs MAX_SLEEP_DURATION_MS).
inline constexpr std::chrono::milliseconds kMaxSleep = std::chrono::hours(12);

/// `sleep`: pause for `duration_ms`.
[[nodiscard]] ToolDefinition sleep_definition();

/// The wait @p arguments ask for, or the error the model reads.
[[nodiscard]] std::expected<std::chrono::milliseconds, std::string>
sleep_duration(std::string_view arguments);

/// How a wait ended.
enum class SleepEnd { Completed, Interrupted };

/// Waits up to @p duration, returning early once @p should_wake answers true.
[[nodiscard]] SleepEnd sleep_until_woken(std::chrono::milliseconds duration,
                                         const std::function<bool()>& should_wake);

/// The result the model reads: the wall time and how the wait ended.
[[nodiscard]] std::string sleep_result(std::chrono::duration<double> elapsed, SleepEnd end);

} // namespace core::tools
