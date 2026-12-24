#include "SandboxReport.hpp"

#include "../utils/PathUtils.hpp"
#include "../utils/ShellCommand.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <exception>
#include <format>
#include <unistd.h>

namespace core::landrun {
namespace {

/// Write locations the session report lists; the rest are only counted.
constexpr std::size_t kReportedTargets = 3;

struct ViolationReport {
    std::uint64_t count = 1;
    std::string_view operation;
    std::string_view target;
};

/// One kernel report, as `log stream --style compact` prints it:
///   `... [com.apple.sandbox.reporting:violation] Sandbox: mkdir(42) deny(1) file-write-create /path`
/// or, for repeats the kernel folded together,
///   `... [com.apple.sandbox.reporting:violation] 3 duplicate reports for Sandbox: ...`
[[nodiscard]] std::optional<ViolationReport> parse_report(std::string_view line) {
    constexpr std::string_view kSandbox = "Sandbox: ";
    constexpr std::string_view kDeny = ") deny(";
    constexpr std::string_view kDuplicate = " duplicate report";

    const auto at = line.find(kSandbox);
    if (at == std::string_view::npos) return std::nullopt;
    ViolationReport report;
    const auto prefix = line.substr(0, at);
    if (const auto duplicate = prefix.rfind(kDuplicate); duplicate != std::string_view::npos) {
        auto first = duplicate;
        while (first > 0 && std::isdigit(static_cast<unsigned char>(prefix[first - 1])) != 0) {
            --first;
        }
        const auto [end, error] = std::from_chars(
            prefix.data() + first, prefix.data() + duplicate, report.count);
        if (error != std::errc{} || end != prefix.data() + duplicate) return std::nullopt;
    }

    auto rest = line.substr(at + kSandbox.size());
    const auto deny = rest.find(kDeny);
    if (deny == std::string_view::npos) return std::nullopt;
    rest = rest.substr(deny + kDeny.size());
    const auto close = rest.find(") ");
    if (close == std::string_view::npos) return std::nullopt;
    rest = rest.substr(close + 2);
    const auto space = rest.find(' ');
    report.operation = rest.substr(0, space);
    if (space != std::string_view::npos) {
        report.target = rest.substr(space + 1);
        while (!report.target.empty()
               && std::isspace(static_cast<unsigned char>(report.target.back())) != 0) {
            report.target.remove_suffix(1);
        }
    }
    if (report.operation.empty()) return std::nullopt;
    return report;
}

} // namespace

std::string sandbox_report_label() {
    return std::format("filo[{}]", ::getpid());
}

SandboxDenialTally::SandboxDenialTally(std::filesystem::path home)
    : home_(home.lexically_normal()) {
    if (!home_.has_filename() && home_ != home_.root_path()) home_ = home_.parent_path();
}

void SandboxDenialTally::add_line(std::string_view line) {
    const auto report = parse_report(line);
    if (!report) return;
    const auto& operation = report->operation;
    if (operation.starts_with("file-write") && !report->target.starts_with("/dev/")) {
        counts_.writes += report->count;
        if (!report->target.empty()) targets_[write_target(report->target)] += report->count;
    } else if (operation.starts_with("file-read")) {
        counts_.reads += report->count;
    } else if (operation.starts_with("network")) {
        counts_.network += report->count;
    } else {
        counts_.system += report->count;
    }
}

SandboxDenials SandboxDenialTally::result(std::size_t max_targets) const {
    SandboxDenials denials = counts_;
    // Keep only the requested leaders, breaking ties in map order.
    denials.write_targets.resize(std::min(max_targets, targets_.size()));
    std::partial_sort_copy(targets_.begin(), targets_.end(),
                           denials.write_targets.begin(), denials.write_targets.end(),
                           [](const auto& a, const auto& b) {
                               return a.second != b.second ? a.second > b.second : a.first < b.first;
                           });
    return denials;
}

/// Groups a blocked path by its first three directories (below home when it
/// is under it), so a tool hammering one cache reads as one place.
std::string SandboxDenialTally::write_target(std::string_view target) const {
    constexpr int kKeptComponents = 3;
    const std::filesystem::path path(target);
    const auto below_home = core::utils::path::relative_within(path, home_);
    std::filesystem::path grouped = below_home ? home_ : path.root_path();
    int kept = 0;
    for (const auto& part : below_home ? *below_home : path.relative_path()) {
        if (kept++ == kKeptComponents) break;
        grouped /= part;
    }
    return core::utils::path::abbreviate_user_path(grouped, home_);
}

SandboxReportMonitor::SandboxReportMonitor(LandrunMode mode)
    : mode_(mode), tally_(core::utils::path::home_directory()) {
    if (!landrun_enabled(mode)) return;
#if defined(__APPLE__)
    unavailable_ = "log stream not ready";
    try {
        worker_ = std::jthread([this](std::stop_token stop) {
            try {
                // On macOS a subsystem-only subscription can miss kernel
                // violations unless another client is already streaming them.
                const auto command = std::format(
                    "exec /usr/bin/log stream --style compact --predicate "
                    "'process == \"kernel\" AND eventMessage CONTAINS \"{}\"'",
                    sandbox_report_label());
                std::string pending;
                core::utils::process::run_shell_command(
                    command, {.stop = stop}, [&](std::string_view chunk) {
                        pending.append(chunk);
                        std::lock_guard lock(mutex_);
                        unavailable_.clear();
                        std::size_t begin = 0;
                        for (auto end = pending.find('\n'); end != std::string::npos;
                             end = pending.find('\n', begin)) {
                            tally_.add_line(std::string_view(pending).substr(begin, end - begin));
                            begin = end + 1;
                        }
                        pending.erase(0, begin);
                    });
            } catch (const std::exception&) {
                // Optional diagnostics must never bring down the session.
            }
            if (!stop.stop_requested()) {
                std::lock_guard lock(mutex_);
                unavailable_ = "log stream unavailable";
            }
        });
    } catch (const std::system_error&) {
        unavailable_ = "log stream could not start";
    }
#else
    unavailable_ = "only reported on macOS";
#endif
}

SandboxReport SandboxReportMonitor::snapshot() const {
    std::lock_guard lock(mutex_);
    SandboxReport report{.mode = mode_, .unavailable = unavailable_};
    if (unavailable_.empty() && landrun_enabled(mode_)) report.denials = tally_.result(kReportedTargets);
    return report;
}

} // namespace core::landrun
