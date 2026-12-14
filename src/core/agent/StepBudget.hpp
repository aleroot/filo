#pragma once

#include <optional>
#include <string>
#include <string_view>

namespace core::agent::step_budget {

/// A request-local message pacing a run that reserves its last model step
/// for a handoff. It is never saved: a resume must be free to work again,
/// and the saved tool transcript must remain intact.
struct Notice {
    std::string text;
    /// This step is the handoff: the run may not call tools.
    bool final_handoff = false;
};

/// Tool steps before the handoff over which a run hears what remains.
inline constexpr int kNoticeSteps = 3;
/// Smaller budgets are too short to pace and hear only the handoff.
inline constexpr int kNoticeMinSteps = 10;

/// The handoff instruction a run gets when it brings none of its own.
[[nodiscard]] std::string_view default_handoff();

/// The notice for a step, counted from 1, of a run of `max_steps` (0 for
/// none). `final_instruction` replaces the default handoff text when set.
[[nodiscard]] std::optional<Notice> notice(int step, int max_steps,
                                           std::string_view final_instruction);

} // namespace core::agent::step_budget
