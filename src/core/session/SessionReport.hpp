#pragma once

#include "SessionStats.hpp"
#include "core/budget/BudgetTracker.hpp"
#include "core/landrun/SandboxReport.hpp"
#include <optional>
#include <string_view>

namespace core::session {

// ---------------------------------------------------------------------------
// SessionReport — renders the end-of-session summary to stdout.
// Must be called AFTER the FTXUI loop exits (terminal in normal mode).
// Suppressed when zero turns were recorded. The box spans the terminal it is
// printed to (64 columns at least, and when stdout is not a terminal).
// ---------------------------------------------------------------------------
class SessionReport {
public:
    static constexpr int kMinBoxWidth = 64;  ///< Inner columns between the borders.

    /// @p sandbox, when the session ran sandboxed, adds what it blocked.
    /// @p box_width is the inner width; 0 spans the terminal.
    static void print(const core::budget::BudgetTracker& budget,
                      const SessionStats::Snapshot& snap,
                      std::string_view session_id,
                      std::string_view session_file_path,
                      const std::optional<core::landrun::SandboxReport>& sandbox = std::nullopt,
                      int box_width = 0);
};

} // namespace core::session
