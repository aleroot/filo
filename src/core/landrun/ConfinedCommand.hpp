#pragma once

#include "LandrunPolicy.hpp"

#include <chrono>
#include <filesystem>
#include <functional>
#include <string>
#include <string_view>

namespace core::landrun {

inline constexpr std::chrono::milliseconds kDefaultConfinedCommandTimeout = std::chrono::seconds(30);

struct ConfinedCommandResult {
    int exit_code = -1;
    bool timed_out = false;
    std::string error;
};

// Streams raw stdout/stderr bytes without truncation. The callback must retain
// only the data it needs. A confined, network-denying policy is mandatory;
// setup failures never fall back to executing on the host.
// A non-empty @p working_directory is where the shell starts; otherwise it
// inherits the process working directory, and if that is gone the shell's
// startup complaint lands in the output.
[[nodiscard]] ConfinedCommandResult run_confined_command(
    const LandrunPolicy& policy,
    std::string_view command,
    const std::function<void(std::string_view)>& consume,
    std::chrono::milliseconds timeout = kDefaultConfinedCommandTimeout,
    const std::filesystem::path& working_directory = {});

} // namespace core::landrun
