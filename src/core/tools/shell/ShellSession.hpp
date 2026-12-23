#pragma once

#include "../../landrun/LandrunLaunch.hpp"
#include "../../landrun/LandrunPolicy.hpp"
#include "../../landrun/LandrunEnvironment.hpp"
#include "OutputCapture.hpp"
#include "ShellUtils.hpp"
#include "../../utils/ProcessUtils.hpp"

#include <algorithm>
#include <atomic>
#include <array>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <format>
#include <functional>
#include <optional>
#include <poll.h>
#include <spawn.h>
#include <random>
#include <signal.h>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#include <utility>
#include <vector>

extern char** environ;

namespace core::tools::detail {

enum class WriteAllResult {
    success,
    failed_no_progress,
    failed_partial_progress,
};

template <typename WriteFn>
[[nodiscard]] inline WriteAllResult write_all_classified(std::string_view data, WriteFn&& write_fn) {
    const char* ptr = data.data();
    std::size_t remaining = data.size();
    bool wrote_any = false;
    while (remaining > 0) {
        const ssize_t written = write_fn(ptr, remaining);
        if (written < 0) {
            if (errno == EINTR) continue;
            return wrote_any
                ? WriteAllResult::failed_partial_progress
                : WriteAllResult::failed_no_progress;
        }
        if (written == 0) {
            return wrote_any
                ? WriteAllResult::failed_partial_progress
                : WriteAllResult::failed_no_progress;
        }
        wrote_any = true;
        ptr += written;
        remaining -= static_cast<std::size_t>(written);
    }
    return WriteAllResult::success;
}

[[nodiscard]] constexpr bool should_retry_stdin_write(WriteAllResult result) noexcept {
    return result == WriteAllResult::failed_no_progress;
}

/**
 * @brief Persistent bash subprocess with pipe-based I/O.
 *
 * Maintains a single long-lived bash process.  State (environment variables,
 * working directory, shell functions, aliases) persists across run() calls.
 *
 * ### Completion detection
 * Model-authored text is first encoded as one shell string literal and passed
 * to @c eval.  Only Filo-authored, syntactically complete control statements
 * are written to bash's parser input.  After eval returns, a @c printf
 * sentinel containing its exit code is emitted.  This boundary is essential:
 * an unfinished quote, command substitution, heredoc, or compound statement
 * in model output reaches the finite end of the eval string and fails
 * immediately instead of consuming the sentinel and waiting for more bytes
 * on the persistent control pipe.
 *
 * An EXIT trap is installed at session start so commands like @c exit @c N
 * also produce the sentinel before the process terminates, allowing correct
 * exit-code reporting even when the session dies.
 *
 * ### Timeout handling
 * When a command exceeds its timeout, the entire bash process group is
 * killed with SIGKILL (compiler, spawned sub-processes included).  The session
 * is torn down so the next run() call gets a clean, fresh bash process.
 * The partial output collected up to that point is returned with exit_code=-1.
 *
 * ### Session restart
 * If bash exits for any reason (user called @c exit, OOM-kill, timeout kill,
 * etc.) the next call to run() transparently restarts the session.
 *
 * ### Process group / session
 * The child bash is started in a new session (setsid via POSIX_SPAWN_SETSID,
 * falling back to a dedicated process group where the flag is unavailable),
 * so it has no controlling terminal and is its own process-group leader
 * (pgid == pid).  killpg() therefore terminates bash and every sub-process
 * it spawned (compilers, linkers, sub-makes, etc.) atomically when the
 * session is torn down.  A timeout kills less: only the processes the
 * timed-out command started (see stop_command_processes), so the session's
 * state and the servers earlier commands left running survive it.
 * Having no controlling terminal is also what makes interactive prompts
 * fail fast for ANY program: opening /dev/tty fails (ENXIO), so passphrase,
 * credential, or confirmation prompts error out immediately instead of
 * blocking forever on input nobody can supply.  This is the same general
 * mechanism used by other agent runtimes (e.g. OpenAI codex spawns every
 * shell command with setsid + null stdin), and unlike per-tool environment
 * overrides (GIT_TERMINAL_PROMPT, SSH_ASKPASS, ...) it needs no knowledge
 * of which tool might prompt.
 *
 * ### Non-interactive execution
 * @c eval runs in the session shell, not a subshell, so cd/export and other
 * state changes still persist across run() calls.  Its stdin is redirected
 * from /dev/null, so a user command that reads stdin (ssh, cat, read, hooks...)
 * cannot consume Filo's control protocol.  Together with the missing
 * controlling terminal (above), this makes interactive prompts fail fast —
 * stdin reads hit EOF and /dev/tty opens fail — without tool-specific
 * environment overrides.
 *
 * ### Thread safety
 * NOT thread-safe.  Callers must serialize access with a mutex.
 */
class ShellSession {
public:
    // 10-minute default — covers compilation, npm install, docker build, etc.
    // Callers can override per-command via the timeout argument to run().
    static constexpr std::chrono::milliseconds kDefaultTimeout{600'000};
    static constexpr std::size_t               kMaxOutput{4 * 1024 * 1024};
    /// Output a command may still write once kMaxOutput is reached. Past it
    /// the command is treated as runaway (`yes`, a loop that never ends) and
    /// stopped: nothing it writes is kept, and draining it would otherwise
    /// busy a core until the timeout. Even a very noisy build stays far below.
    static constexpr std::size_t               kMaxDrainedOutput{256 * 1024 * 1024};
    /// Bytes of the output's end kept once it passes kMaxOutput.
    static constexpr std::size_t               kTailBytes{1024 * 1024};
    /// How long a timed-out command's shell gets to return to its prompt once
    /// the command's processes are killed, before the shell is restarted.
    static constexpr std::chrono::milliseconds kForegroundStopGrace{3000};
    /// Bytes read from the shell per syscall.
    static constexpr std::size_t               kReadChunkBytes{64 * 1024};
    /// Appended to the sentinel's status by the EXIT trap only.
    static constexpr std::string_view          kExitMarker{":exit"};

    struct Result {
        std::string output;
        int         exit_code{-1};
    };

    ShellSession()  = default;
    ~ShellSession() { stop(); }

    ShellSession(const ShellSession&)            = delete;
    ShellSession& operator=(const ShellSession&) = delete;

    void configure_landrun(core::landrun::LandrunPolicy policy) {
        if (policy == landrun_policy_) return;
        stop();
        landrun_policy_ = std::move(policy);
    }

    /**
     * @brief Execute a shell command and return its merged stdout+stderr.
     *
     * Starts (or restarts) the bash session as needed.  If the command
     * exceeds @p timeout, the processes it started are killed and the
     * session is kept; only a shell that then does not return to its prompt
     * (a loop in bash itself) has its process group killed and is reset.
     *
     * @param command  Arbitrary bash command string.
     * @param timeout  Maximum time to wait for the command to complete.
     *                 Defaults to kDefaultTimeout (10 minutes).
     * @param cancelled Polled while the command runs; true stops it and
     *                 resets the session, as interrupt() does.
     */
    Result run(std::string_view command,
               std::chrono::milliseconds timeout = kDefaultTimeout,
               const std::function<bool()>& cancelled = {}) {
        int stale_exit_code = -1;
        [[maybe_unused]] const bool reaped_stale =
            reap_if_exited(stale_exit_code, true);
        interrupted_.store(false, std::memory_order_release);
        if (!is_alive()) start();
        if (!is_alive()) {
            return {"[ShellSession] Failed to start bash process.\n", -1};
        }

        // Never concatenate raw model text with the control protocol.  It is
        // encoded as a single, balanced shell literal and parsed only by eval,
        // whose input has a real end-of-string.  Thus malformed syntax cannot
        // absorb the sentinel or leave bash reading the persistent stdin pipe.
        // eval is a builtin and executes in this shell, preserving cd/export,
        // functions, aliases, and activated-environment state.
        // A command that sets traps or extdebug could undo the timeout's skip
        // of the rest of a command, or be clobbered by it: such a session
        // keeps its own traps and gets the full reset on timeout instead.
        for (const std::string_view token : {"trap", "extdebug"}) {
            if (command.find(token) != std::string_view::npos) owns_debug_traps_ = true;
        }
        // Otherwise the trap is set again first, in case it was replaced.
        std::string full = owns_debug_traps_ ? std::string{} : usr1_trap();
        full += "command eval '";
        full += shell_single_quote(command);
        full += "' < /dev/null\n";

        // Keep the status expansion immediately after eval.  printf is used
        // instead of echo to avoid locale and option-dependent behaviour.
        full += "command printf '\\n";
        full += sentinel_;
        full += ":%d\\n' $?\n";

        // A stale zombie process can pass kill(pid, 0) briefly while stdin is
        // already closed. In that case, restart once and retry transparently.
        const auto send_command = [&]() {
            const WriteAllResult first_attempt = write_all(stdin_fd_, full);
            if (first_attempt == WriteAllResult::success) return true;
            if (!should_retry_stdin_write(first_attempt)) return false;

            stop();
            start();
            if (!is_alive()) return false;
            return write_all(stdin_fd_, full) == WriteAllResult::success;
        };

        // Whatever earlier commands left running started before they
        // finished. Start this one on a later clock reading so it tells them
        // apart from its own processes even at /proc's 10 ms resolution. The
        // wait is bounded: macOS reads the wall clock, which can step back.
        auto started = core::utils::process::process_clock_now();
        const auto wait_until = std::chrono::steady_clock::now() + std::chrono::milliseconds{20};
        while (started <= previous_finished_ && std::chrono::steady_clock::now() < wait_until) {
            std::this_thread::sleep_for(std::chrono::milliseconds{1});
            started = core::utils::process::process_clock_now();
        }
        command_started_ = started;
        if (!send_command()) {
            stop();
            return {"[ShellSession] Write to bash stdin failed.\n", -1};
        }

        auto result = read_until_done(timeout, cancelled);
        previous_finished_ = core::utils::process::process_clock_now();
        return result;
    }

    /// Returns true if the bash process is still running.
    [[nodiscard]] bool is_alive() const {
        const pid_t pid = pid_.load(std::memory_order_acquire);
        return pid > 0 && ::kill(pid, 0) == 0;
    }

    /// Kill the current session and start a fresh one.
    void reset() {
        stop();
        start();
    }

    bool interrupt() {
        interrupted_.store(true, std::memory_order_release);
        const pid_t pgid = pgid_.load(std::memory_order_acquire);
        if (pgid <= 0) return false;
        return ::killpg(pgid, SIGKILL) == 0 || errno == ESRCH;
    }

    bool quiesce() {
        const pid_t group = pgid_.load(std::memory_order_acquire);
        if (group <= 0) return true;
        kill_session();
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
        // A child forked while the group was signalled can miss the signal and
        // not be listed yet: signal what is left on every pass, and take the
        // group for gone once two in a row find it so.
        int empty_passes = 0;
        do {
            if (core::utils::process::group_may_exist(group)) {
                empty_passes = 0;
                ::killpg(group, SIGKILL);
            } else if (++empty_passes == 2) {
                return true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        } while (std::chrono::steady_clock::now() < deadline);
        return false;
    }
    int process_group() const noexcept { return pgid_.load(std::memory_order_acquire); }

private:
    // -----------------------------------------------------------------------
    // Internals
    // -----------------------------------------------------------------------

    static WriteAllResult write_all(int fd, std::string_view data) {
        return write_all_classified(data, [fd](const char* ptr, std::size_t remaining) {
            return ::write(fd, ptr, remaining);
        });
    }

    static std::string make_sentinel() {
        std::mt19937_64 rng{std::random_device{}()};
        std::uniform_int_distribution<uint64_t> dist;
        return std::format("FILO_END_{:016x}{:016x}", dist(rng), dist(rng));
    }

    void start() {
        sentinel_ = make_sentinel();

        core::landrun::LandrunLaunch launch;
        try {
            launch = core::landrun::prepare_shell_launch(landrun_policy_);
        } catch (...) {
            return;
        }

        std::vector<char*> launch_argv;
        launch_argv.reserve(launch.arguments.size() + 1);
        for (auto& argument : launch.arguments) {
            launch_argv.push_back(argument.data());
        }
        launch_argv.push_back(nullptr);

        auto environment_storage = core::landrun::build_landrun_environment(
            landrun_policy_, environ);
        std::vector<char*> spawn_environment;
        spawn_environment.reserve(environment_storage.size() + 1);
        for (auto& entry : environment_storage) {
            spawn_environment.push_back(entry.data());
        }
        spawn_environment.push_back(nullptr);

        int stdin_pipe[2];   // parent writes commands here
        int stdout_pipe[2];  // parent reads output from here

        if (::pipe(stdin_pipe) != 0) return;
        if (::pipe(stdout_pipe) != 0) {
            ::close(stdin_pipe[0]);
            ::close(stdin_pipe[1]);
            return;
        }

        posix_spawn_file_actions_t file_actions;
        if (::posix_spawn_file_actions_init(&file_actions) != 0) {
            ::close(stdin_pipe[0]);  ::close(stdin_pipe[1]);
            ::close(stdout_pipe[0]); ::close(stdout_pipe[1]);
            return;
        }
        posix_spawnattr_t attributes;
        if (::posix_spawnattr_init(&attributes) != 0) {
            ::posix_spawn_file_actions_destroy(&file_actions);
            ::close(stdin_pipe[0]);  ::close(stdin_pipe[1]);
            ::close(stdout_pipe[0]); ::close(stdout_pipe[1]);
            return;
        }

        const auto abandon_spawn_setup = [&] {
            ::posix_spawn_file_actions_destroy(&file_actions);
            ::posix_spawnattr_destroy(&attributes);
            ::close(stdin_pipe[0]);  ::close(stdin_pipe[1]);
            ::close(stdout_pipe[0]); ::close(stdout_pipe[1]);
        };
        const bool file_actions_ready =
            ::posix_spawn_file_actions_adddup2(
                &file_actions, stdin_pipe[0], STDIN_FILENO) == 0
            && ::posix_spawn_file_actions_adddup2(
                &file_actions, stdout_pipe[1], STDOUT_FILENO) == 0
            && ::posix_spawn_file_actions_adddup2(
                &file_actions, stdout_pipe[1], STDERR_FILENO) == 0
            && ::posix_spawn_file_actions_addclose(&file_actions, stdin_pipe[0]) == 0
            && ::posix_spawn_file_actions_addclose(&file_actions, stdin_pipe[1]) == 0
            && ::posix_spawn_file_actions_addclose(&file_actions, stdout_pipe[0]) == 0
            && ::posix_spawn_file_actions_addclose(&file_actions, stdout_pipe[1]) == 0;
        if (!file_actions_ready) {
            abandon_spawn_setup();
            return;
        }

        sigset_t default_signals;
        if (sigemptyset(&default_signals) != 0
            || sigaddset(&default_signals, SIGINT) != 0
            || ::posix_spawnattr_setsigdefault(&attributes, &default_signals) != 0) {
            abandon_spawn_setup();
            return;
        }
        short spawn_flags = POSIX_SPAWN_SETSIGDEF;
#ifdef POSIX_SPAWN_SETSID
        // New session: the child gets no controlling terminal, so nothing in
        // the process tree can block forever on an unanswerable /dev/tty
        // prompt.  setsid also makes the child its own process-group leader
        // (pgid == pid), which is exactly what killpg()-based teardown needs.
        spawn_flags |= POSIX_SPAWN_SETSID;
#else
        // Fall back to a dedicated process group; killpg() still reaches every
        // sub-process.  Residual limitation: the tree keeps the parent's
        // controlling terminal, so a program that opens /dev/tty directly can
        // still block until the timeout on such platforms (Linux and macOS
        // both provide POSIX_SPAWN_SETSID, so this path is not expected in
        // practice).
        if (::posix_spawnattr_setpgroup(&attributes, 0) != 0) {
            abandon_spawn_setup();
            return;
        }
        spawn_flags |= POSIX_SPAWN_SETPGROUP;
#endif
#ifdef POSIX_SPAWN_CLOEXEC_DEFAULT
        // Only stdio recreated by the file actions crosses the helper boundary.
        spawn_flags |= POSIX_SPAWN_CLOEXEC_DEFAULT;
#endif
        if (::posix_spawnattr_setflags(&attributes, spawn_flags) != 0) {
            abandon_spawn_setup();
            return;
        }

        pid_t child_pid = -1;
        const int spawn_error = ::posix_spawn(
            &child_pid,
            launch.executable.c_str(),
            &file_actions,
            &attributes,
            launch_argv.data(),
            spawn_environment.data());
        ::posix_spawn_file_actions_destroy(&file_actions);
        ::posix_spawnattr_destroy(&attributes);
        if (spawn_error != 0) {
            ::close(stdin_pipe[0]);  ::close(stdin_pipe[1]);
            ::close(stdout_pipe[0]); ::close(stdout_pipe[1]);
            pid_.store(-1, std::memory_order_release);
            return;
        }

        // ---- parent ----
#ifndef POSIX_SPAWN_SETSID
        // Mirror setpgid so there is no race: if the parent calls killpg()
        // before the child's setpgid() completes, it still finds the group.
        // (With POSIX_SPAWN_SETSID the child is a session leader in its own
        // group from the start, and setpgid() across sessions would fail.)
        ::setpgid(child_pid, child_pid);
#endif
        pid_.store(child_pid, std::memory_order_release);
        pgid_.store(child_pid, std::memory_order_release);

        ::close(stdin_pipe[0]);
        ::close(stdout_pipe[1]);
        stdin_fd_  = stdin_pipe[1];
        stdout_fd_ = stdout_pipe[0];

        // Install EXIT trap so that `exit N` still prints the sentinel before
        // the process terminates, giving us the correct exit code. Its
        // kExitMarker suffix tells read_until_done that the shell is going
        // away, so only that case waits to reap it.
        std::string trap_cmd = "trap 'printf \"\\n" + sentinel_ + ":%d"
                               + kExitMarker + "\\n\" \"$?\"' EXIT\n";
        owns_debug_traps_ = false;
        if (write_all(stdin_fd_, trap_cmd) != WriteAllResult::success) {
            stop();
            return;
        }
    }

    /// SIGUSR1 is sent when a command times out. Its processes are killed,
    /// but bash would go on with the rest of the command: `make; git commit`
    /// would commit. The trap makes a DEBUG trap skip every command
    /// (extdebug: a failing DEBUG trap skips the command) until the sentinel
    /// line, which then runs and removes the trap again.
    [[nodiscard]] std::string usr1_trap() const {
        return "trap 'shopt -s extdebug; trap \"if [[ \\$BASH_COMMAND == *" + sentinel_
             + "* ]]; then trap - DEBUG; shopt -u extdebug; else false; fi\" DEBUG' USR1\n";
    }

    void close_pipes() noexcept {
        if (stdin_fd_ >= 0)  { ::close(stdin_fd_);  stdin_fd_  = -1; }
        if (stdout_fd_ >= 0) { ::close(stdout_fd_); stdout_fd_ = -1; }
    }

    void clear_process_state() noexcept {
        pid_.store(-1, std::memory_order_release);
        pgid_.store(-1, std::memory_order_release);
    }

    [[nodiscard]] bool wait_for_child_exit(pid_t pid,
                                           std::chrono::milliseconds wait) noexcept {
        if (pid <= 0) return true;
        const auto deadline = std::chrono::steady_clock::now() + wait;
        int status = 0;
        while (true) {
            pid_t ret = -1;
            do {
                ret = ::waitpid(pid, &status, WNOHANG);
            } while (ret < 0 && errno == EINTR);

            if (ret == pid || (ret < 0 && errno == ECHILD)) return true;
            if (ret < 0) return false;
            if (std::chrono::steady_clock::now() >= deadline) return false;
            ::usleep(1'000);
        }
    }

    // Graceful shutdown, then terminate any remaining group members. Reaping
    // bash does not establish that a child which ignores SIGTERM exited.
    // Kills the entire process group so no orphaned sub-processes are left.
    void stop() {
        close_pipes();
        const pid_t pid = pid_.load(std::memory_order_acquire);
        const pid_t pgid = pgid_.load(std::memory_order_acquire);
        if (pid > 0) {
            if (pgid > 0) ::killpg(pgid, SIGTERM);
            const bool exited = wait_for_child_exit(pid, std::chrono::milliseconds{100});
            if (pgid > 0) ::killpg(pgid, SIGKILL);
            if (!exited) {
                [[maybe_unused]] const bool reaped =
                    wait_for_child_exit(pid, std::chrono::milliseconds{250});
            }
            clear_process_state();
        }
    }

    [[nodiscard]] static int exit_code_from_status(int status) noexcept {
        if (WIFEXITED(status)) return WEXITSTATUS(status);
        if (WIFSIGNALED(status)) return 128 + WTERMSIG(status);
        return -1;
    }

    [[nodiscard]] bool reap_if_exited(int& exit_code, bool kill_process_group) {
        const pid_t pid = pid_.load(std::memory_order_acquire);
        if (pid <= 0) return false;

        int status = 0;
        pid_t ret = -1;
        do {
            ret = ::waitpid(pid, &status, WNOHANG);
        } while (ret < 0 && errno == EINTR);

        if (ret == 0) return false;
        if (ret < 0 && errno != ECHILD) return false;

        exit_code = ret > 0 ? exit_code_from_status(status) : -1;
        const pid_t pgid = pgid_.load(std::memory_order_acquire);
        if (kill_process_group && pgid > 0) {
            ::killpg(pgid, SIGKILL);
        }
        close_pipes();
        pid_.store(-1, std::memory_order_release);
        pgid_.store(-1, std::memory_order_release);
        return true;
    }

    [[nodiscard]] bool reap_if_exited_for(int& exit_code,
                                          bool kill_process_group,
                                          std::chrono::milliseconds wait) {
        const auto deadline = std::chrono::steady_clock::now() + wait;
        while (true) {
            if (reap_if_exited(exit_code, kill_process_group)) return true;
            if (std::chrono::steady_clock::now() >= deadline) return false;
            ::usleep(1'000);
        }
    }

    // Immediate hard-kill used after a timeout.
    // No grace period - the command already exceeded its allowed time.
    void kill_session() {
        close_pipes();
        const pid_t pid = pid_.load(std::memory_order_acquire);
        const pid_t pgid = pgid_.load(std::memory_order_acquire);
        if (pid > 0) {
            if (pgid > 0) ::killpg(pgid, SIGKILL);
            [[maybe_unused]] const bool reaped =
                wait_for_child_exit(pid, std::chrono::milliseconds{250});
            clear_process_state();
        }
    }

    [[nodiscard]] bool consume_interrupt_requested() noexcept {
        return interrupted_.exchange(false, std::memory_order_acq_rel);
    }

    [[nodiscard]] Result interrupted_result(std::string raw) noexcept {
        raw += "\n[INTERRUPTED: command cancelled by user]\n";
        return {std::move(raw), -1};
    }

    /// Whether bash will skip the rest of a timed-out command when told to:
    /// no command touched its traps, and the kernel says SIGUSR1 is still
    /// caught (a `trap '' 10` would have it ignored, and bash go on).
    [[nodiscard]] bool can_skip_rest() const noexcept {
        return !owns_debug_traps_
            && core::utils::process::catches_signal(pid_.load(std::memory_order_acquire), SIGUSR1);
    }

    /// Kills what the running command started — every member of the session
    /// group that started after it, except descendants of older members —
    /// and spares the shell and what earlier commands left running, such as a
    /// server started in the background. With @p skip_rest, bash is also told
    /// to skip the rest of the command (see usr1_trap()). Returns how many it
    /// killed, or -1 when the group cannot be listed.
    int stop_command_processes(bool skip_rest = false) {
        const pid_t shell = pid_.load(std::memory_order_acquire);
        const pid_t group = pgid_.load(std::memory_order_acquire);
        if (shell <= 0 || group <= 0) return -1;
        const auto members = core::utils::process::group_members(group);
        if (members.empty()) return -1;  // The shell itself is always one.
        // Before the kills: bash acts on the signal once the command it waits
        // for is gone.
        if (skip_rest) ::kill(shell, SIGUSR1);
        std::unordered_set<int> spared;
        for (const auto& member : members) {
            if (member.pid != shell && member.started < command_started_) spared.insert(member.pid);
        }
        // A server's worker forked while this command ran is still the server's.
        for (bool grew = true; grew;) {
            grew = false;
            for (const auto& member : members) {
                if (member.pid != shell && !spared.contains(member.pid)
                    && spared.contains(member.parent)) {
                    spared.insert(member.pid);
                    grew = true;
                }
            }
        }
        int killed = 0;
        for (const auto& member : members) {
            if (member.pid != shell && !spared.contains(member.pid)) {
                ::kill(member.pid, SIGKILL);
                ++killed;
            }
        }
        return killed;
    }

    [[nodiscard]] static std::string timeout_note(std::chrono::milliseconds timeout,
                                                  bool session_kept) {
        const double seconds = static_cast<double>(timeout.count()) / 1000.0;
        if (session_kept) {
            return std::format(
                "\n[TIMEOUT after {:g}s: the command was stopped. The shell session was kept: "
                "its working directory, environment and background processes from earlier "
                "commands are unchanged. Run servers and other long-lived processes in the "
                "background with their output redirected to a log file (cmd > out.log 2>&1 &), or raise "
                "timeout_seconds.]\n",
                seconds);
        }
        return std::format(
            "\n[TIMEOUT after {:g}s: the command did not stop, so the shell was restarted. "
            "Its working directory and environment were reset, and background processes it "
            "had started were stopped.]\n",
            seconds);
    }

    Result read_until_done(std::chrono::milliseconds timeout,
                           const std::function<bool()>& cancelled = {}) {
        OutputCapture capture(kMaxOutput, kTailBytes, kMaxDrainedOutput);
        auto deadline = std::chrono::steady_clock::now() + timeout;
        const std::string prefix = "\n" + sentinel_ + ":";
        // Set once the command timed out and its processes are being killed:
        // the shell then gets kForegroundStopGrace to return to its prompt.
        bool stopping = false;
        auto last_sweep = std::chrono::steady_clock::time_point{};
        // The shell is gone; a timed-out command's result still says so.
        const auto ended = [&](int exit_code) -> Result {
            std::string out = capture.take();
            if (!stopping) return {std::move(out), exit_code};
            out += timeout_note(timeout, false);
            return {std::move(out), -1};
        };

        while (true) {
            if (const auto sentinel = capture.find(prefix)) {
                std::string& text = capture.active();
                const std::size_t code_start = sentinel->start + prefix.size();
                const std::string_view code_text(
                    text.data() + code_start, sentinel->end - code_start);
                const bool shell_exiting = code_text.ends_with(kExitMarker);

                int exit_code = 0;
                std::from_chars(code_text.data(), code_text.data() + code_text.size(), exit_code);

                text.resize(sentinel->start);

                // If the command exited the persistent shell, tear the session
                // down now. Descendants can keep stdout open after bash exits,
                // so EOF is not a reliable liveness signal. Only the EXIT trap
                // marks that case: waiting for it after every command cost
                // each one 10 ms. A shell that dies later anyway is reaped and
                // restarted by the next run().
                int ignored_exit_code = -1;
                [[maybe_unused]] const bool reaped = shell_exiting
                    ? reap_if_exited_for(ignored_exit_code, true, std::chrono::milliseconds{10})
                    : reap_if_exited(ignored_exit_code, true);

                if (stopping) {
                    // Whatever the command forked as it was being killed: a
                    // process listed, then killed, may have forked between.
                    for (int sweep = 0; !shell_exiting && sweep < 5; ++sweep) {
                        if (stop_command_processes() <= 0) break;
                        std::this_thread::sleep_for(std::chrono::milliseconds{5});
                    }
                    std::string out = capture.take();
                    out += timeout_note(timeout, !shell_exiting);
                    return {std::move(out), -1};
                }
                return {capture.take(), exit_code};
            }

            const auto now = std::chrono::steady_clock::now();
            if (cancelled && cancelled()) {
                kill_session();
                return interrupted_result(capture.take());
            }
            if (now >= deadline) {
                if (!stopping && can_skip_rest() && stop_command_processes(true) >= 0) {
                    stopping = true;
                    last_sweep = now;
                    deadline = now + kForegroundStopGrace;
                    continue;
                }
                // Hard-kill the bash process group — the running command
                // (e.g. a compiler) may still be alive and must not corrupt
                // subsequent commands with its leftover output.
                // The next run() call will transparently start a fresh session.
                kill_session();
                std::string out = capture.take();
                out += timeout_note(timeout, false);
                return {std::move(out), -1};
            }
            // A loop in the command keeps starting processes; each is killed
            // as it appears, until the shell gets back to its prompt.
            if (stopping && now - last_sweep >= std::chrono::milliseconds{20}) {
                stop_command_processes();
                last_sweep = now;
            }

            const auto remaining_ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(
                    deadline - now).count();

            const int poll_ms = static_cast<int>(
                std::min<std::int64_t>(remaining_ms, stopping ? 20 : 250));
            struct pollfd pfd{stdout_fd_, POLLIN | POLLHUP, 0};
            const int ret = ::poll(&pfd, 1, poll_ms);
            if (ret < 0 && errno == EINTR) continue;
            if (ret < 0) {
                kill_session();
                return ended(-1);
            }
            if (ret == 0) {
                int shell_exit_code = -1;
                if (reap_if_exited(shell_exit_code, true)) {
                    if (consume_interrupt_requested()) {
                        return interrupted_result(capture.take());
                    }
                    return ended(shell_exit_code);
                }
                continue;
            }

            if ((pfd.revents & (POLLIN | POLLHUP | POLLERR)) == 0) {
                int shell_exit_code = -1;
                if (reap_if_exited(shell_exit_code, true)) {
                    if (consume_interrupt_requested()) {
                        return interrupted_result(capture.take());
                    }
                    return ended(shell_exit_code);
                }
                continue;
            }

            std::array<char, kReadChunkBytes> buf;
            const ssize_t n = ::read(stdout_fd_, buf.data(), buf.size());
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) {
                int shell_exit_code = -1;
                if (reap_if_exited_for(
                        shell_exit_code,
                        true,
                        std::chrono::milliseconds{50})) {
                    if (consume_interrupt_requested()) {
                        return interrupted_result(capture.take());
                    }
                    return ended(shell_exit_code);
                }
                // stdout closed before the sentinel while the shell still
                // appears alive; reset instead of blocking in waitpid().
                kill_session();
                return ended(-1);
            }

            capture.append(std::string_view(buf.data(), static_cast<std::size_t>(n)));
            if (capture.runaway()) {
                // Nothing a command writes past this is kept, and reading it
                // would busy a core until the timeout.
                kill_session();
                std::string out = capture.take();
                out += std::format(
                    "\n[STOPPED: command kept writing past {} MB of output]\n",
                    (kMaxOutput + kMaxDrainedOutput) / (1024 * 1024));
                return {std::move(out), -1};
            }
        }
    }

    // -----------------------------------------------------------------------
    // State
    // -----------------------------------------------------------------------
    int                stdin_fd_{-1};
    int                stdout_fd_{-1};
    std::atomic<pid_t> pid_{-1};
    std::atomic<pid_t> pgid_{-1};   // process group id (== pid_ while alive)
    std::atomic<bool>  interrupted_{false};
    std::string        sentinel_;
    /// When the running command was sent, on process_clock_now()'s clock.
    std::uint64_t      command_started_{0};
    /// When the previous command finished, on the same clock.
    std::uint64_t      previous_finished_{0};
    /// A command of this session mentioned USR1, DEBUG or extdebug.
    bool               owns_debug_traps_{false};
    core::landrun::LandrunPolicy landrun_policy_;
};

} // namespace core::tools::detail
