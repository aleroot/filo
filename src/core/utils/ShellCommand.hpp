#pragma once

#include <chrono>
#include <filesystem>
#include <functional>
#include <stop_token>
#include <string_view>

namespace core::utils::process {

struct ShellCommandOptions {
    /// Where the shell starts. Empty means the system temporary directory:
    /// never the process working directory, which may have been deleted or
    /// made unreadable since Filo chdir'd into it.
    std::filesystem::path working_directory{};
    /// Bytes written to the command's standard input before it is closed.
    /// Empty input is /dev/null.
    std::string_view input{};
    /// When true the command's standard error joins its output; otherwise it
    /// is discarded. It never reaches Filo's own standard error, which is the
    /// terminal the TUI draws on.
    bool merge_stderr = false;
    /// How long the command may run while its output is read; zero waits
    /// for as long as it takes. A command that overruns is killed, so it
    /// should `exec` the program that does the work.
    std::chrono::milliseconds timeout{0};
    /// Interrupt a running command. Like timeout, targets the direct child.
    std::stop_token stop{};
};

struct ShellCommandResult {
    bool started = false;
    /// The exit status, 128 + signal for a signalled command, -1 when it
    /// did not start or could not be collected.
    int exit_code = -1;
    /// The command overran ShellCommandOptions::timeout and was killed.
    bool timed_out = false;
};

/// Runs `/bin/sh -c command` and hands every chunk of its standard output to
/// @p consume. Without a consumer the output is discarded. Blocks until the
/// command exits (or, without a consumer, until its shell does).
///
/// popen() cannot do this safely: its shell inherits the process working
/// directory and standard error, so when that directory is gone the shell's
/// own startup complaint ("shell-init: error retrieving current directory")
/// is printed straight over the TUI, before any `2>/dev/null` in the command
/// takes effect.
ShellCommandResult run_shell_command(
    std::string_view command,
    const ShellCommandOptions& options = {},
    const std::function<void(std::string_view)>& consume = {});

} // namespace core::utils::process
