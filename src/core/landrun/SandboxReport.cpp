#include "SandboxReport.hpp"

#include "../utils/PathUtils.hpp"
#include "../utils/ShellCommand.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <ctime>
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

/// One kernel report, as `log show --style compact` prints it:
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
    denials.write_targets.assign(targets_.begin(), targets_.end());
    std::ranges::stable_sort(denials.write_targets, [](const auto& left, const auto& right) {
        return left.second > right.second;
    });
    if (denials.write_targets.size() > max_targets) denials.write_targets.resize(max_targets);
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

SandboxReport collect_sandbox_report(LandrunMode mode,
                                     std::chrono::system_clock::time_point since,
                                     std::chrono::milliseconds timeout) {
    SandboxReport report{.mode = mode};
#if !defined(__APPLE__)
    (void)since;
    (void)timeout;
    report.unavailable = "only reported on macOS";
    return report;
#else
    const std::time_t start = std::chrono::system_clock::to_time_t(since);
    std::tm local{};
    char stamp[32] = {};
    if (::localtime_r(&start, &local) == nullptr
        || std::strftime(stamp, sizeof stamp, "%Y-%m-%d %H:%M:%S", &local) == 0) {
        report.unavailable = "no session start time";
        return report;
    }
    // `exec`, so the timeout kills `log` itself and not just its shell.
    const auto command = std::format(
        "exec /usr/bin/log show --style compact --start '{}' --predicate "
        "'subsystem == \"com.apple.sandbox.reporting\" AND eventMessage CONTAINS \"{}\"'",
        stamp, sandbox_report_label());

    SandboxDenialTally tally(core::utils::path::home_directory());
    std::string pending;
    const auto result = core::utils::process::run_shell_command(
        command, {.timeout = timeout}, [&](std::string_view chunk) {
            pending.append(chunk);
            std::size_t begin = 0;
            for (auto end = pending.find('\n'); end != std::string::npos;
                 end = pending.find('\n', begin)) {
                tally.add_line(std::string_view(pending).substr(begin, end - begin));
                begin = end + 1;
            }
            pending.erase(0, begin);
        });
    if (!pending.empty()) tally.add_line(pending);

    if (!result.started) {
        report.unavailable = "log show could not start";
    } else if (result.timed_out) {
        report.unavailable = "log show timed out";
    } else if (result.exit_code != 0) {
        report.unavailable = std::format("log show failed (exit {})", result.exit_code);
    } else {
        report.denials = tally.result(kReportedTargets);
    }
    return report;
#endif
}

} // namespace core::landrun
