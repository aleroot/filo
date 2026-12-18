#include "ProcessUtils.hpp"

#include <cerrno>
#include <signal.h>
#include <time.h>

#if defined(__APPLE__)
#include <libproc.h>
#include <sys/proc.h>
#include <sys/proc_info.h>
#include <sys/sysctl.h>
#include <sys/time.h>
#else
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <unistd.h>
#endif

namespace core::utils::process {
namespace {

#if defined(__APPLE__)
/// The pids in @p group; @p complete is false when the list cannot be trusted.
std::vector<pid_t> list_group(int group, bool& complete) {
    complete = false;
    const int estimate = ::proc_listpids(PROC_PGRP_ONLY, static_cast<uint32_t>(group), nullptr, 0);
    if (estimate <= 0) return {};
    std::vector<pid_t> pids(static_cast<std::size_t>(estimate) / sizeof(pid_t) + 16);
    const int capacity = static_cast<int>(pids.size() * sizeof(pid_t));
    const int bytes = ::proc_listpids(PROC_PGRP_ONLY, static_cast<uint32_t>(group), pids.data(), capacity);
    if (bytes <= 0) return {};
    complete = bytes < capacity;
    pids.resize(static_cast<std::size_t>(bytes) / sizeof(pid_t));
    return pids;
}

bool has_running_member(int group) noexcept {
    bool complete = false;
    std::vector<pid_t> pids;
    try {
        pids = list_group(group, complete);
    } catch (...) {
        return true;
    }
    if (!complete) return true;  // Unknown, or more members than listed.
    for (const pid_t pid : pids) {
        proc_bsdshortinfo info{};
        errno = 0;
        if (::proc_pidinfo(pid, PROC_PIDT_SHORTBSDINFO, 0, &info, sizeof info) == sizeof info) {
            if (info.pbsi_status != SZOMB) return true;
        } else if (errno != ESRCH) {
            return true;  // A zombie answers ESRCH; anything else is unknown.
        }
    }
    return false;
}
#else
struct Stat {
    char state = 0;
    int parent = 0;
    int group = 0;
    unsigned long long started = 0;
};

/// The state and process group `/proc/<pid>/stat` records, or `false` when it
/// cannot be read: the process exited after it was listed.
bool read_stat(const char* pid, Stat& stat) noexcept {
    std::array<char, 64> path{};
    std::snprintf(path.data(), path.size(), "/proc/%s/stat", pid);
    std::FILE* file = std::fopen(path.data(), "re");
    if (file == nullptr) return false;
    // "pid (comm) state ppid pgrp ...": comm is at most 64 bytes and holds no
    // NUL, but may hold ')', so the fields start after the last ')'.
    std::array<char, 1024> line{};
    const bool read = std::fread(line.data(), 1, line.size() - 1, file) > 0;
    std::fclose(file);
    const char* close = read ? std::strrchr(line.data(), ')') : nullptr;
    // Fields 3-5 are state, ppid and pgrp; field 22 is starttime.
    return close != nullptr
        && std::sscanf(close + 1,
                       " %c %d %d %*d %*d %*d %*u %*u %*u %*u %*u %*u %*u %*d %*d %*d %*d"
                       " %*d %*d %llu",
                       &stat.state, &stat.parent, &stat.group, &stat.started) == 4;
}

/// Calls @p visit(pid, stat) for each process /proc lists in @p group until
/// it returns false. False when /proc cannot be read.
template <typename Visit>
bool for_each_in_group(int group, Visit&& visit) {
    DIR* proc = ::opendir("/proc");
    if (proc == nullptr) return false;
    while (const dirent* entry = ::readdir(proc)) {
        if (entry->d_name[0] < '1' || entry->d_name[0] > '9') continue;
        Stat stat;
        if (!read_stat(entry->d_name, stat) || stat.group != group) continue;
        if (!visit(std::atoi(entry->d_name), stat)) break;
    }
    ::closedir(proc);
    return true;
}

[[nodiscard]] bool is_zombie(const Stat& stat) noexcept {
    return stat.state == 'Z' || stat.state == 'X';
}

bool has_running_member(int group) noexcept {
    bool listed = false;
    bool running = false;
    const bool scanned = for_each_in_group(group, [&](int, const Stat& stat) {
        listed = true;
        running = !is_zombie(stat);
        return !running;
    });
    // A group that answers a signal but lists no member is hidden from this
    // process (hidepid), not gone.
    return !scanned || running || !listed;
}
#endif

} // namespace

bool group_may_exist(int group) noexcept {
    if (group <= 1) return true;
    if (::killpg(group, 0) != 0 && errno == ESRCH) return false;
    // A signal reaches zombies too, so only a running member proves the group live.
    return has_running_member(group);
}

std::vector<GroupMember> group_members(int group) {
    std::vector<GroupMember> members;
    if (group <= 1) return members;
#if defined(__APPLE__)
    // The group can grow between sizing the list and filling it.
    bool complete = false;
    std::vector<pid_t> pids;
    for (int attempt = 0; attempt < 3 && !complete; ++attempt) pids = list_group(group, complete);
    if (!complete) return members;
    for (const pid_t pid : pids) {
        proc_bsdinfo info{};
        if (::proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, &info, sizeof info) != sizeof info) continue;
        if (info.pbi_status == SZOMB || static_cast<int>(info.pbi_pgid) != group) continue;
        members.push_back({
            .pid = pid,
            .parent = static_cast<int>(info.pbi_ppid),
            .started = info.pbi_start_tvsec * 1'000'000ull + info.pbi_start_tvusec,
        });
    }
#else
    for_each_in_group(group, [&](int pid, const Stat& stat) {
        if (!is_zombie(stat)) {
            members.push_back({.pid = pid, .parent = stat.parent, .started = stat.started});
        }
        return true;
    });
#endif
    return members;
}

std::uint64_t process_clock_now() noexcept {
#if defined(__APPLE__)
    timeval now{};
    ::gettimeofday(&now, nullptr);
    return static_cast<std::uint64_t>(now.tv_sec) * 1'000'000ull
         + static_cast<std::uint64_t>(now.tv_usec);
#else
    // /proc's starttime counts clock ticks since boot, suspend included.
    timespec now{};
    ::clock_gettime(CLOCK_BOOTTIME, &now);
    const auto ticks = static_cast<std::uint64_t>(::sysconf(_SC_CLK_TCK));
    return static_cast<std::uint64_t>(now.tv_sec) * ticks
         + static_cast<std::uint64_t>(now.tv_nsec) * ticks / 1'000'000'000ull;
#endif
}

bool catches_signal(int pid, int signal) noexcept {
    if (pid <= 0 || signal <= 0 || signal > 64) return false;
#if defined(__APPLE__)
    int name[] = {CTL_KERN, KERN_PROC, KERN_PROC_PID, pid};
    kinfo_proc info{};
    std::size_t size = sizeof info;
    if (::sysctl(name, 4, &info, &size, nullptr, 0) != 0 || size != sizeof info) return false;
    return (info.kp_proc.p_sigcatch & sigmask(signal)) != 0;
#else
    std::array<char, 64> path{};
    std::snprintf(path.data(), path.size(), "/proc/%d/status", pid);
    std::FILE* file = std::fopen(path.data(), "re");
    if (file == nullptr) return false;
    bool caught = false;
    std::array<char, 256> line{};
    while (std::fgets(line.data(), static_cast<int>(line.size()), file) != nullptr) {
        unsigned long long mask = 0;
        if (std::sscanf(line.data(), "SigCgt: %llx", &mask) == 1) {
            caught = (mask >> (signal - 1)) & 1ull;
            break;
        }
    }
    std::fclose(file);
    return caught;
#endif
}

} // namespace core::utils::process
