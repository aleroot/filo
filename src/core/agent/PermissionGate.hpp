#pragma once

#include "../permissions/CommandPolicy.hpp"
#include "../tools/ToolNames.hpp"
#include "../utils/JsonUtils.hpp"

#include <string>
#include <string_view>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>

namespace core::agent {

// ---------------------------------------------------------------------------
// PendingPermission — represents one in-flight permission request.
//
// The Agent worker thread creates this on the stack, moves it into
// PermissionGate, then blocks on its future.  The TUI thread calls
// resolve(true/false) to unblock the worker.
// ---------------------------------------------------------------------------
struct PendingPermission {
    std::string tool_name;
    std::string args_preview;   // first 300 chars of the JSON args
    std::shared_ptr<std::promise<bool>> promise;

    [[nodiscard]] bool valid() const noexcept { return promise != nullptr; }
};

// ---------------------------------------------------------------------------
// PermissionGate — singleton mediator between the Agent's worker thread
// (which needs approval) and the TUI thread (which shows the prompt).
//
// Thread-safety contract:
//   • request()  — called from a worker thread; blocks until resolve() is called.
//   • pop_pending() — called from TUI thread to retrieve the pending request.
//   • resolve()  — called from TUI thread to answer the pending request.
//   • set_request_ui_fn() — called once from TUI setup thread.
// ---------------------------------------------------------------------------
class PermissionGate {
public:
    static PermissionGate& get_instance() noexcept {
        static PermissionGate instance;
        return instance;
    }

    // Called once by MainApp to register a UI notification callback.
    // The callback is invoked (from the worker thread) when a permission
    // request arrives.  It must return quickly — it only signals the UI.
    void set_notify_fn(std::function<void()> fn) {
        std::lock_guard lock(mutex_);
        notify_fn_ = std::move(fn);
    }

    // Called by the Agent worker thread for each dangerous tool call.
    // Blocks until the TUI resolves the request.
    // Returns true  → proceed with the tool call.
    // Returns false → skip the tool call.
    [[nodiscard]] bool request(std::string_view tool_name, std::string_view raw_args) {
        auto prom = std::make_shared<std::promise<bool>>();
        auto fut  = prom->get_future();

        PendingPermission perm;
        perm.tool_name    = std::string(tool_name);
        perm.args_preview = raw_args.size() > 300
                            ? std::string(raw_args.substr(0, 300)) + "…"
                            : std::string(raw_args);
        perm.promise      = prom;

        std::function<void()> notify;
        {
            std::lock_guard lock(mutex_);
            pending_ = std::move(perm);
            notify   = notify_fn_;
        }

        if (notify) notify();   // signal the TUI (non-blocking)

        return fut.get();       // BLOCKS until TUI calls resolve()
    }

    // TUI thread: returns true if there is a pending request.
    [[nodiscard]] bool has_pending() const noexcept {
        std::lock_guard lock(mutex_);
        return pending_.has_value();
    }

    // TUI thread: retrieve a copy of the pending request for rendering.
    [[nodiscard]] std::optional<PendingPermission> peek_pending() const {
        std::lock_guard lock(mutex_);
        return pending_;
    }

    // TUI thread: resolve the pending request.  Must only be called when
    // has_pending() returns true.
    void resolve(bool allowed) {
        std::shared_ptr<std::promise<bool>> prom;
        {
            std::lock_guard lock(mutex_);
            if (!pending_.has_value()) return;
            prom = pending_->promise;
            pending_.reset();
        }
        if (prom) prom->set_value(allowed);
    }

private:
    PermissionGate() noexcept = default;

    mutable std::mutex mutex_;
    std::optional<PendingPermission> pending_;
    std::function<void()> notify_fn_;
};

// ---------------------------------------------------------------------------
// Permission Profiles
// ---------------------------------------------------------------------------

enum class PermissionProfile {
    Restricted,  // Read-only logic (usually enforced by tool filtering, but acts as "Always Ask" here)
    Interactive, // Ask for all destructive actions (Default)
    Standard,    // Allow file edits, ask for shell/task/lifecycle
    Autonomous   // Allow everything
};

// ---------------------------------------------------------------------------
// Helper: Checks if a tool requires permission under the given profile.
//
// For run_terminal_command the `tool_args` JSON blob is judged by the shell
// CommandPolicy, so commands its rules allow (ls, grep, git log, …) run
// without asking even in Interactive mode, while anything else (rm, git push,
// npm install, output redirections, …) prompts the user.
// ---------------------------------------------------------------------------

[[nodiscard]] inline bool needs_permission(std::string_view requested_tool,
                                           PermissionProfile profile = PermissionProfile::Interactive,
                                           std::string_view tool_args = {}) noexcept {
    // 1. Autonomous mode: Trust everything.
    if (profile == PermissionProfile::Autonomous) {
        return false;
    }

    // 2. Identify tool categories. ToolManager dispatches call aliases to the
    //    canonical tool, so classify the tool that will actually run: `shell`
    //    must be gated exactly like `run_terminal_command`.
    const std::string_view tool_name =
        core::tools::names::canonical_alias(requested_tool);
    const bool is_file_mod = core::tools::names::is_file_modification_tool(tool_name);

    const bool is_task = (tool_name == core::tools::names::kTask);
    // Starting a fork opens a thread that works on its own, as a task does.
    // Landing one writes its work into the user's checkout and deletes its
    // branch, as a merge would. The fork's other actions only read or report.
    const bool is_fork = tool_name == core::tools::names::kFork;
    const bool spawns_agent = is_task
        || (is_fork && core::utils::json::string_field(tool_args, "action") == "start");
    const bool lands_fork =
        is_fork && core::utils::json::string_field(tool_args, "action") == "land";
    const bool is_shell = core::tools::names::is_terminal_tool(tool_name);
    const bool is_verification =
        core::tools::names::is_verification_tool(tool_name);
    const bool is_web_access = core::tools::names::is_web_access_tool(tool_name);
    const bool is_python = (tool_name == core::tools::names::kPython);

    // 3. Standard mode: Allow file mods, gate shell/task.
    if (profile == PermissionProfile::Standard) {
        if (tool_name == core::tools::names::kDeleteFile
            && core::utils::json::bool_field(tool_args, "recursive")) return true;
        if (is_file_mod) return false;
        if (spawns_agent || lands_fork) return true;
        if (is_web_access) return true;
        if (is_python) return true;
        if (is_verification)
          return true;
        if (is_shell) {
            // Even in Standard mode, commands the policy allows run unprompted.
            return !core::permissions::shell_call_is_allowed(tool_args);
        }
        return false; // Safe tools (read, etc.) are always allowed.
    }

    // 4. Restricted: Ask for everything.
    if (profile == PermissionProfile::Restricted) {
      return is_file_mod || is_shell || is_verification || spawns_agent ||
             lands_fork || is_web_access || is_python;
    }

    // 5. Interactive: Ask for all side-effects, except shell commands the
    //    command policy allows.
    if (is_file_mod || is_verification || spawns_agent || lands_fork || is_web_access
        || is_python)
      return true;
    if (is_shell) {
        return !core::permissions::shell_call_is_allowed(tool_args);
    }
    return false;
}

} // namespace core::agent
