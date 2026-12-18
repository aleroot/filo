#pragma once

#include <cstdint>
#include <vector>

namespace core::utils::process {

// Whether a process group may still run code, and so still write. A group of
// zombies does not: an orphan waits as one until a reaper collects it, and a
// container's init may never do that. Permission errors, invalid identifiers
// and members that cannot be examined cannot establish quiescence.
[[nodiscard]] bool group_may_exist(int group) noexcept;

/// A live (non-zombie) member of a process group.
struct GroupMember {
    int pid = 0;
    int parent = 0;
    /// When the process started, on process_clock_now()'s clock.
    std::uint64_t started = 0;
};

/// The live members of @p group. Empty when it cannot be listed.
[[nodiscard]] std::vector<GroupMember> group_members(int group);

/// Now, on the clock GroupMember::started uses: microseconds since the epoch
/// on macOS, clock ticks since boot on Linux (the unit /proc reports).
[[nodiscard]] std::uint64_t process_clock_now() noexcept;

/// Whether process @p pid has a handler installed for @p signal (as opposed
/// to the default action or ignoring it). False when it cannot be told.
[[nodiscard]] bool catches_signal(int pid, int signal) noexcept;

} // namespace core::utils::process
