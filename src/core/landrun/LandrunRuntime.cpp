#include "LandrunRuntime.hpp"
#include "LandrunSettings.hpp"

#include <array>
#include <cerrno>
#include <charconv>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <fcntl.h>
#include <signal.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

namespace core::landrun {

namespace {

constexpr std::string_view kRuntimePrefix = "filo-sandbox-";

/// The pid encoded in a runtime directory name `filo-sandbox-<pid>-XXXXXX`.
[[nodiscard]] std::optional<pid_t> runtime_owner(std::string_view name) {
    if (!name.starts_with(kRuntimePrefix)) return std::nullopt;
    name.remove_prefix(kRuntimePrefix.size());
    const auto dash = name.find('-');
    if (dash == std::string_view::npos || name.size() - dash - 1 != 6) return std::nullopt;
    pid_t pid = 0;
    const auto* end = name.data() + dash;
    const auto [ptr, error] = std::from_chars(name.data(), end, pid);
    if (error != std::errc{} || ptr != end || pid <= 0) return std::nullopt;
    return pid;
}

[[nodiscard]] bool process_alive(pid_t pid) noexcept {
    return ::kill(pid, 0) == 0 || errno == EPERM;
}

} // namespace

std::size_t remove_stale_landrun_runtimes(const std::filesystem::path& temp_root) {
    std::error_code ec;
    const auto self = ::getpid();
    const auto uid = ::getuid();
    std::size_t removed = 0;
    for (std::filesystem::directory_iterator it(temp_root, ec), end; !ec && it != end;
         it.increment(ec)) {
        const auto& path = it->path();
        const auto owner = runtime_owner(path.filename().string());
        if (!owner || *owner == self || process_alive(*owner)) continue;
        // O_NOFOLLOW: a symlink planted under this name must never lead the
        // removal outside the directory Filo created.
        const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
        if (fd < 0) continue;
        struct stat info {};
        // The lock settles what the pid cannot: an owner in another pid
        // namespace sharing this /tmp looks dead but still holds it.
        if (::fstat(fd, &info) == 0 && info.st_uid == uid
            && ::flock(fd, LOCK_EX | LOCK_NB) == 0) {
            std::error_code remove_error;
            if (std::filesystem::remove_all(path, remove_error) > 0 && !remove_error) {
                ++removed;
            }
        }
        ::close(fd);
    }
    return removed;
}

LandrunRuntime::LandrunRuntime() {
    std::error_code ec;
    const std::filesystem::path temp_root{"/tmp"};
    // A runtime orphaned by a crash or a forced exit never ran its destructor.
    remove_stale_landrun_runtimes(temp_root);
    std::string pattern = (temp_root
        / (std::string(kRuntimePrefix) + std::to_string(::getpid()) + "-XXXXXX")).string();
    char* created = ::mkdtemp(pattern.data());
    if (!created) {
        throw std::runtime_error(
            std::string("landrun cannot create private runtime: ") + std::strerror(errno));
    }
    root_ = std::filesystem::path(created).lexically_normal();
    // Held until this runtime is destroyed or the process dies, however it
    // dies: a sweep by another Filo never removes a runtime still in use.
    lock_.fd = ::open(root_.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (lock_.fd < 0 || ::flock(lock_.fd, LOCK_EX | LOCK_NB) != 0) {
        const int error = errno;
        std::filesystem::remove_all(root_, ec);
        throw std::runtime_error(
            std::string("landrun cannot lock private runtime: ") + std::strerror(error));
    }
    if (::chmod(root_.c_str(), S_IRWXU) != 0) {
        std::filesystem::remove_all(root_, ec);
        throw std::runtime_error(
            std::string("landrun cannot secure private runtime: ") + std::strerror(errno));
    }

    constexpr std::array<const char*, 7> directories{
        "home", "tmp", "cache", "config", "data", "state", "run"};
    for (const char* directory : directories) {
        const auto path = root_ / directory;
        if (!std::filesystem::create_directory(path, ec) || ec) {
            std::filesystem::remove_all(root_, ec);
            throw std::runtime_error("landrun cannot initialize private runtime directories");
        }
        if (::chmod(path.c_str(), S_IRWXU) != 0) {
            std::filesystem::remove_all(root_, ec);
            throw std::runtime_error("landrun cannot secure private runtime directories");
        }
    }
    LandrunSettings::instance().set_runtime_root(root_);
}

LandrunRuntime::~LandrunRuntime() {
    if (root_.empty()) return;
    if (LandrunSettings::instance().runtime_root() == root_) {
        LandrunSettings::instance().set_runtime_root({});
    }
    std::error_code ec;
    std::filesystem::remove_all(root_, ec);
}

LandrunRuntime::Lock::~Lock() {
    if (fd >= 0) ::close(fd);
}

} // namespace core::landrun
