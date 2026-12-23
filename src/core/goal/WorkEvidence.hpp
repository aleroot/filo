#pragma once

#include "../changes/FileChange.hpp"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>

namespace core::goal {

/// What the host observed of one work turn: the files it changed and the
/// commands it ran, with their results. The model judge weighs the worker's
/// own summary against it. Bounded, and says what it leaves out.
///
/// Knows nothing of tools: the host translates its tool calls into these
/// terms. Thread-safe, as tools of one turn may finish concurrently.
class WorkEvidence {
public:
    void record_command(std::string_view command,
                        std::optional<std::int64_t> exit_code,
                        std::string_view output);

    /// Marks between the commands that files were edited, so a check that ran
    /// before the last edit shows as such.
    void record_edit();

    /// The turn's net changes; the last call stands.
    void record_changes(const core::changes::TurnChanges& changes);

    [[nodiscard]] std::string render() const;

private:
    void add_step(std::string step);

    mutable std::mutex mutex_;
    /// The newest steps, which say most about the final state.
    std::deque<std::string> steps_;
    std::size_t step_bytes_ = 0;
    std::size_t dropped_steps_ = 0;
    std::string changes_;
};

} // namespace core::goal
