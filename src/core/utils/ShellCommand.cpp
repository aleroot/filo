#include "ShellCommand.hpp"

#include <array>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <limits>
#include <string>
#include <system_error>

#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;

namespace core::utils::process {
namespace {

void close_fd(int& fd) noexcept {
    if (fd >= 0) ::close(fd);
    fd = -1;
}

[[nodiscard, maybe_unused]] bool set_cloexec(int fd) noexcept {
    const int flags = ::fcntl(fd, F_GETFD);
    return flags >= 0 && ::fcntl(fd, F_SETFD, flags | FD_CLOEXEC) == 0;
}

[[nodiscard]] bool set_nonblocking(int fd) noexcept {
    const int flags = ::fcntl(fd, F_GETFL);
    return flags >= 0 && ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0;
}

/// Both ends close-on-exec, so a command another thread starts never inherits
/// them and holds this call open. Atomic where the platform allows it.
[[nodiscard]] bool open_pipe(std::array<int, 2>& ends) noexcept {
#if defined(__linux__)
    return ::pipe2(ends.data(), O_CLOEXEC) == 0;
#else
    return ::pipe(ends.data()) == 0 && set_cloexec(ends[0]) && set_cloexec(ends[1]);
#endif
}

/// Writing to a command that exited early must fail with EPIPE, not raise
/// SIGPIPE, even in a process that has not ignored the signal. poll() already
/// reports a vanished reader as POLLHUP; this closes the race between the two.
[[nodiscard]] bool suppress_sigpipe([[maybe_unused]] int fd) noexcept {
#if defined(F_SETNOSIGPIPE)
    return ::fcntl(fd, F_SETNOSIGPIPE, 1) == 0;
#else
    return true;  // Linux: Filo ignores SIGPIPE process-wide (main.cpp).
#endif
}

[[nodiscard]] std::string start_directory(const ShellCommandOptions& options) {
    if (!options.working_directory.empty()) return options.working_directory.string();
    std::error_code ec;
    auto temp = std::filesystem::temp_directory_path(ec);
    return ec ? std::string("/") : temp.string();
}

/// Collects @p child and returns its exit status, 128 + signal when it was
/// signalled, or -1 when it could not be collected.
int wait_for(pid_t child) noexcept {
    int status = 0;
    pid_t waited = -1;
    while ((waited = ::waitpid(child, &status, 0)) < 0 && errno == EINTR) {}
    if (waited != child) return -1;
    if (WIFEXITED(status)) return WEXITSTATUS(status);
    if (WIFSIGNALED(status)) return 128 + WTERMSIG(status);
    return -1;
}

/// Whether @p child exits by @p deadline. It is left to be collected.
[[nodiscard]] bool exits_by(pid_t child,
                            std::chrono::steady_clock::time_point deadline,
                            const std::stop_token& stop) noexcept {
    for (;;) {
        siginfo_t info{};
        const int waited = ::waitid(P_PID, static_cast<id_t>(child), &info,
                                    WEXITED | WNOHANG | WNOWAIT);
        if (waited < 0) {
            if (errno == EINTR) continue;
            return true;  // nothing left to wait for; wait_for() reports it
        }
        if (info.si_pid == child) return true;
        if (stop.stop_requested() || std::chrono::steady_clock::now() >= deadline) return false;
        ::usleep(10 * 1000);
    }
}

} // namespace

ShellCommandResult run_shell_command(std::string_view command,
                                     const ShellCommandOptions& options,
                                     const std::function<void(std::string_view)>& consume) {
    ShellCommandResult result;
    if (options.stop.stop_requested()) return result;
    const bool feeds_input = !options.input.empty();
    // Without a consumer the output goes to /dev/null rather than a pipe: a
    // command that daemonizes (xclip, wl-copy) would otherwise hold the pipe
    // open and keep this call waiting for as long as it serves the clipboard.
    const bool captures_output = static_cast<bool>(consume);
    std::array<int, 2> out{-1, -1};
    std::array<int, 2> in{-1, -1};
    const auto close_all = [&] {
        for (int* fd : {&out[0], &out[1], &in[0], &in[1]}) close_fd(*fd);
    };
    if ((captures_output && !open_pipe(out))
        || (feeds_input && (!open_pipe(in) || !set_nonblocking(in[1]) || !suppress_sigpipe(in[1])))) {
        close_all();
        return result;
    }

    const std::string directory = start_directory(options);
    std::string shell = "/bin/sh";
    std::string dash_c = "-c";
    std::string text(command);
    std::array<char*, 4> argv{shell.data(), dash_c.data(), text.data(), nullptr};

    posix_spawn_file_actions_t actions;
    if (::posix_spawn_file_actions_init(&actions) != 0) {
        close_all();
        return result;
    }
    posix_spawnattr_t attributes;
    if (::posix_spawnattr_init(&attributes) != 0) {
        ::posix_spawn_file_actions_destroy(&actions);
        close_all();
        return result;
    }
    const auto discard = [&](int fd, int flags) {
        return ::posix_spawn_file_actions_addopen(&actions, fd, "/dev/null", flags, 0) == 0;
    };
    const auto attach = [&](int from, int to) {
        return ::posix_spawn_file_actions_adddup2(&actions, from, to) == 0;
    };
    // Filo ignores SIGPIPE; the command must not inherit that.
    sigset_t default_signals;
    const bool ready =
        (feeds_input ? attach(in[0], STDIN_FILENO) : discard(STDIN_FILENO, O_RDONLY))
        && (captures_output ? attach(out[1], STDOUT_FILENO) : discard(STDOUT_FILENO, O_WRONLY))
        && (options.merge_stderr ? ::posix_spawn_file_actions_adddup2(
                                       &actions, STDOUT_FILENO, STDERR_FILENO) == 0
                                 : discard(STDERR_FILENO, O_WRONLY))
        && ::posix_spawn_file_actions_addchdir(&actions, directory.c_str()) == 0
        && sigemptyset(&default_signals) == 0
        && sigaddset(&default_signals, SIGPIPE) == 0
        && ::posix_spawnattr_setsigdefault(&attributes, &default_signals) == 0
#ifdef POSIX_SPAWN_CLOEXEC_DEFAULT
        // Only the stdio set up above crosses into the command.
        && ::posix_spawnattr_setflags(&attributes,
                                      POSIX_SPAWN_SETSIGDEF | POSIX_SPAWN_CLOEXEC_DEFAULT) == 0;
#else
        && ::posix_spawnattr_setflags(&attributes, POSIX_SPAWN_SETSIGDEF) == 0;
#endif
    pid_t child = -1;
    const int spawn_error = ready
        ? ::posix_spawn(&child, argv[0], &actions, &attributes, argv.data(), environ)
        : EINVAL;
    ::posix_spawn_file_actions_destroy(&actions);
    ::posix_spawnattr_destroy(&attributes);
    close_fd(out[1]);
    close_fd(in[0]);
    if (spawn_error != 0) {
        close_all();
        return result;
    }
    result.started = true;

    std::size_t written = 0;
    std::array<char, 8192> buffer{};
    const bool bounded = options.timeout.count() > 0;
    const auto deadline = bounded ? std::chrono::steady_clock::now() + options.timeout
                                  : std::chrono::steady_clock::time_point::max();
    bool expired = false;
    try {
        // Killing an exec'd stream closes its pipe and wakes poll even when
        // silent. Unregister before reaping so the PID cannot be reused.
        std::stop_callback cancel(options.stop, [child] { ::kill(child, SIGKILL); });
        while (out[0] >= 0 || in[1] >= 0) {
            if (options.stop.stop_requested()) break;
            int wait_ms = -1;
            if (bounded) {
                const auto left = std::chrono::ceil<std::chrono::milliseconds>(
                    deadline - std::chrono::steady_clock::now());
                if (left.count() <= 0) {
                    expired = true;  // killed below
                    break;
                }
                wait_ms = static_cast<int>(std::min<std::chrono::milliseconds::rep>(
                    left.count(), std::numeric_limits<int>::max()));
            }
            std::array<pollfd, 2> fds{
                pollfd{.fd = out[0], .events = POLLIN, .revents = 0},
                pollfd{.fd = in[1], .events = POLLOUT, .revents = 0},
            };
            if (::poll(fds.data(), fds.size(), wait_ms) < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (fds[1].revents != 0) {
                if ((fds[1].revents & POLLOUT) != 0) {
                    const auto sent = ::write(in[1], options.input.data() + written,
                                              options.input.size() - written);
                    if (sent > 0) written += static_cast<std::size_t>(sent);
                    else if (sent < 0 && errno != EAGAIN && errno != EINTR) written = options.input.size();
                } else {
                    written = options.input.size();  // the reader is gone
                }
                if (written == options.input.size()) close_fd(in[1]);
            }
            if (fds[0].revents != 0) {
                const auto got = ::read(out[0], buffer.data(), buffer.size());
                if (got > 0) {
                    consume(std::string_view(buffer.data(), static_cast<std::size_t>(got)));
                } else if (got == 0 || errno != EINTR) {
                    close_fd(out[0]);
                }
            }
        }
    } catch (...) {
        // A silent stream may never write again to notice the closed pipe.
        ::kill(child, SIGKILL);
        close_all();
        (void)wait_for(child);
        throw;
    }
    close_all();
    // The deadline holds past the output too: a command can close it and
    // keep running, or exit while a child of its keeps the output open.
    if ((bounded || options.stop.stop_possible())
        && (expired || !exits_by(child, deadline, options.stop))) {
        ::kill(child, SIGKILL);
        result.timed_out = expired || !options.stop.stop_requested();
    }
    result.exit_code = wait_for(child);
    return result;
}

} // namespace core::utils::process
