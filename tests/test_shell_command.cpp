#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "core/scm/GitProvider.hpp"
#include "core/utils/ShellCommand.hpp"

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <future>
#include <thread>
#include <string>

#include <cerrno>
#include <csignal>
#include <stdexcept>

#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>

namespace fs = std::filesystem;
using core::utils::process::run_shell_command;
using Catch::Matchers::ContainsSubstring;

namespace {

fs::path fresh_directory(const std::string& name) {
    const auto path = fs::temp_directory_path()
        / ("filo-shell-command-" + name + "-" + std::to_string(::getpid()));
    fs::remove_all(path);
    fs::create_directories(path);
    return fs::canonical(path);
}

/// Leaves the process inside a directory that no longer exists — what a
/// running Filo sees when its launch folder is deleted or moved to the Trash.
class DeletedWorkingDirectory {
public:
    DeletedWorkingDirectory() : previous_(fs::current_path()) {
        const auto doomed = fresh_directory("deleted-cwd");
        fs::current_path(doomed);
        fs::remove_all(doomed);
    }
    ~DeletedWorkingDirectory() { fs::current_path(previous_); }
    DeletedWorkingDirectory(const DeletedWorkingDirectory&) = delete;
    DeletedWorkingDirectory& operator=(const DeletedWorkingDirectory&) = delete;

private:
    fs::path previous_;
};

/// Everything written to this process's standard error — the terminal the
/// TUI draws on — while it is alive.
class StderrCapture {
public:
    StderrCapture() : file_(fresh_directory("stderr") / "stderr.txt") {
        ::fflush(stderr);
        saved_ = ::dup(STDERR_FILENO);
        const int fd = ::open(file_.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
        ::dup2(fd, STDERR_FILENO);
        ::close(fd);
    }
    ~StderrCapture() { restore(); }
    StderrCapture(const StderrCapture&) = delete;
    StderrCapture& operator=(const StderrCapture&) = delete;

    std::string text() {
        restore();
        std::ifstream in(file_);
        return {std::istreambuf_iterator<char>(in), {}};
    }

private:
    void restore() {
        if (saved_ < 0) return;
        ::fflush(stderr);
        ::dup2(saved_, STDERR_FILENO);
        ::close(saved_);
        saved_ = -1;
    }

    fs::path file_;
    int saved_ = -1;
};

std::string capture(std::string_view command,
                    const core::utils::process::ShellCommandOptions& options = {}) {
    std::string output;
    const auto result = run_shell_command(
        command, options, [&](std::string_view chunk) { output.append(chunk); });
    REQUIRE(result.started);
    return output;
}

} // namespace

TEST_CASE("A deleted working directory never reaches the terminal", "[shell-command]") {
    DeletedWorkingDirectory deleted;
    StderrCapture terminal;

    CHECK(capture("echo ok") == "ok\n");
    CHECK(capture("echo ok 2>&1", {.merge_stderr = true}) == "ok\n");
    CHECK(run_shell_command("echo hidden").exit_code == 0);
    CHECK(terminal.text().empty());
}

TEST_CASE("The shell never starts in a deleted working directory", "[shell-command]") {
    // Independent of whether this system's /bin/sh complains about it (bash
    // does, dash does not): the command runs somewhere that exists.
    const auto directory = fresh_directory("target");
    DeletedWorkingDirectory deleted;
    CHECK(capture("pwd -P", {.working_directory = directory}) == directory.string() + "\n");
    CHECK(capture("pwd -P") == fs::canonical(fs::temp_directory_path()).string() + "\n");
    fs::remove_all(directory);
}

TEST_CASE("Git status survives a deleted working directory without printing", "[shell-command][scm]") {
    const auto repository = fresh_directory("repo");
    REQUIRE(run_shell_command("git init -q && git config user.email t@t && git config user.name t && git config commit.gpgsign false"
                              " && echo a > a.txt && git add a.txt && git commit -qm init"
                              " && echo b > b.txt",
                              {.working_directory = repository})
                .exit_code == 0);

    DeletedWorkingDirectory deleted;
    StderrCapture terminal;
    const auto status = core::scm::GitProvider(repository).get_status_summary();
    CHECK_THAT(status, ContainsSubstring("b.txt"));
    CHECK_THAT(status, !ContainsSubstring("shell-init"));
    CHECK(terminal.text().empty());
    fs::remove_all(repository);
}

TEST_CASE("Shell commands start where they are told and report their status", "[shell-command]") {
    const auto directory = fresh_directory("cwd");
    CHECK(capture("pwd -P", {.working_directory = directory}) == directory.string() + "\n");
    CHECK(run_shell_command("exit 7").exit_code == 7);
    CHECK(run_shell_command("kill -9 $$").exit_code == 128 + 9);
    CHECK(capture("echo out; echo err >&2") == "out\n");
    CHECK(capture("echo out; echo err >&2", {.merge_stderr = true}) == "out\nerr\n");
    fs::remove_all(directory);
}

TEST_CASE("A command that overruns its timeout is killed", "[shell-command]") {
    std::string output;
    const auto started = std::chrono::steady_clock::now();
    const auto result = run_shell_command(
        "echo early; exec sleep 30", {.timeout = std::chrono::milliseconds(200)},
        [&](std::string_view chunk) { output += chunk; });
    CHECK(std::chrono::steady_clock::now() - started < std::chrono::seconds(10));
    CHECK(result.timed_out);
    CHECK(result.exit_code == 128 + SIGKILL);
    CHECK(output == "early\n");  // what came before the deadline still arrives

    // Closing the output does not escape the deadline.
    const auto silent = run_shell_command(
        "exec >/dev/null; exec sleep 30", {.timeout = std::chrono::milliseconds(200)},
        [](std::string_view) {});
    CHECK(silent.timed_out);
    CHECK(silent.exit_code == 128 + SIGKILL);

    // A child that keeps the output open past the shell cuts the read short:
    // that is a timeout, not a success.
    const auto orphaned = run_shell_command(
        "sleep 2 & exit 0", {.timeout = std::chrono::milliseconds(200)},
        [](std::string_view) {});
    CHECK(orphaned.timed_out);

    const auto quick = run_shell_command("exit 3", {.timeout = std::chrono::seconds(10)},
                                         [](std::string_view) {});
    CHECK_FALSE(quick.timed_out);
    CHECK(quick.exit_code == 3);
}

TEST_CASE("Stopping a silent stream wakes the reader and reaps the command", "[shell-command]") {
    using namespace std::chrono_literals;
    std::promise<void> ready;
    auto started = ready.get_future();
    core::utils::process::ShellCommandResult result;
    std::jthread reader([&](std::stop_token stop) {
        result = run_shell_command("echo ready; exec sleep 10", {.timeout = 5s, .stop = stop},
                                   [&](std::string_view) { ready.set_value(); });
    });
    REQUIRE(started.wait_for(2s) == std::future_status::ready);
    const auto start = std::chrono::steady_clock::now();
    reader.request_stop();
    reader.join();
    CHECK(std::chrono::steady_clock::now() - start < 1s);
    CHECK_FALSE(result.timed_out);
    CHECK(result.exit_code == 128 + SIGKILL);
}

TEST_CASE("Input larger than a pipe buffer is fed while output is drained", "[shell-command]") {
    std::string input;
    for (int i = 0; i < 200'000; ++i) input += "line " + std::to_string(i) + "\n";
    CHECK(capture("cat", {.input = input}) == input);
}

TEST_CASE("A consumer that throws leaves no child behind", "[shell-command]") {
    pid_t shell = -1;
    CHECK_THROWS_AS(run_shell_command("echo $$; sleep 0.1", {},
                                      [&](std::string_view chunk) {
                                          shell = std::stoi(std::string(chunk));
                                          throw std::runtime_error("stop");
                                      }),
                    std::runtime_error);
    REQUIRE(shell > 0);
    // Already collected: that pid is no longer this process's child.
    CHECK(::waitpid(shell, nullptr, WNOHANG) == -1);
    CHECK(errno == ECHILD);
}

TEST_CASE("A command that daemonizes does not hold the call open", "[shell-command]") {
    // xclip and wl-copy fork a child that keeps serving the clipboard; with no
    // consumer the output is not a pipe that child could keep open.
    const auto started = std::chrono::steady_clock::now();
    const auto result = run_shell_command("cat >/dev/null; (sleep 5 &); exit 0", {.input = "copied"});
    CHECK(result.exit_code == 0);
    CHECK(std::chrono::steady_clock::now() - started < std::chrono::seconds(3));
}
