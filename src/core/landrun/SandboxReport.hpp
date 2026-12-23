#pragma once

#include "LandrunMode.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace core::landrun {

/// The label this Filo's sandbox attaches to every denial it causes,
/// `filo[<pid>]`: the brackets keep one pid from matching another's prefix.
[[nodiscard]] std::string sandbox_report_label();

/// What the sandbox refused, by kind.
struct SandboxDenials {
    std::uint64_t writes = 0;   ///< Files written outside the granted roots.
    std::uint64_t reads = 0;    ///< Protected files (credentials, excluded paths).
    std::uint64_t network = 0;  ///< Connections.
    /// Services, sysctls and devices: what tools probe and do without.
    std::uint64_t system = 0;
    /// Where the blocked writes were aimed, most frequent first.
    std::vector<std::pair<std::string, std::uint64_t>> write_targets = {};

    [[nodiscard]] std::uint64_t total() const noexcept {
        return writes + reads + network + system;
    }
};

/// Counts the kernel's violation reports, one line of
/// `log show --style compact` at a time. Lines that are not a report (the
/// header, the label line that follows each report) are ignored.
class SandboxDenialTally {
public:
    /// @p home is abbreviated to `~` in write targets; empty keeps paths whole.
    explicit SandboxDenialTally(std::filesystem::path home = {});

    void add_line(std::string_view line);

    /// The counts, with at most @p max_targets write targets.
    [[nodiscard]] SandboxDenials result(std::size_t max_targets) const;

private:
    [[nodiscard]] std::string write_target(std::string_view path) const;

    std::filesystem::path home_;
    SandboxDenials counts_;
    std::map<std::string, std::uint64_t, std::less<>> targets_;
};

struct SandboxReport {
    LandrunMode mode{LandrunMode::off};
    /// Absent when the denials could not be read; `unavailable` says why.
    std::optional<SandboxDenials> denials = std::nullopt;
    std::string unavailable = {};
};

inline constexpr std::chrono::milliseconds kSandboxReportTimeout = std::chrono::seconds(10);

/// This Filo's denials since @p since, read from the system log. Only macOS
/// reports them where a user can read them; elsewhere the report says so.
[[nodiscard]] SandboxReport collect_sandbox_report(
    LandrunMode mode,
    std::chrono::system_clock::time_point since,
    std::chrono::milliseconds timeout = kSandboxReportTimeout);

} // namespace core::landrun
