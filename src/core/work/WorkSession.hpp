#pragma once

// WorkSession — one run of work mode on a thread of its own.
//
// It claims the task source (one run per notebook), keeps the machine
// awake, tells routers until when expiring quota should be spent, runs a
// WorkRunner pass every period, and at the end writes the report and lets
// everything go, on the same thread that took it.

#include "WorkRunner.hpp"

#include "core/power/SleepInhibitor.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <expected>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

namespace core::work {

class WorkSession {
public:
    struct Options {
        /// Time between passes.
        std::chrono::milliseconds period = std::chrono::seconds(10);
        /// Keeps the machine awake while the run lasts; null: nothing does.
        std::shared_ptr<core::power::SleepInhibitor> awake = nullptr;
    };

    /// Starts a run. Fails, with nothing started, when the source cannot be
    /// claimed. @p forks and @p host must outlive the session.
    [[nodiscard]] static std::expected<std::unique_ptr<WorkSession>, std::string> start(
        std::unique_ptr<TaskSource> source, core::fork::ForkHost& forks, WorkHost& host, std::string caller,
        WorkSettings settings, Options options);

    /// Stops the run and waits for its report. Never call it from the host's
    /// callbacks: they run on the session's thread.
    ~WorkSession();
    void stop();

    WorkSession(const WorkSession&) = delete;
    WorkSession& operator=(const WorkSession&) = delete;

    /// False once the run ended on its own (its end time) or was stopped.
    [[nodiscard]] bool running() const noexcept { return running_.load(); }
    [[nodiscard]] WorkRunner::Summary summary() const { return runner_->summary(); }
    [[nodiscard]] const std::string& location() const noexcept { return runner_->location(); }
    [[nodiscard]] const WorkSettings& settings() const noexcept { return runner_->settings(); }
    /// What the run starts with, for the line that turns it on.
    [[nodiscard]] const std::string& start_text() const noexcept { return start_text_; }

private:
    WorkSession(std::unique_ptr<WorkRunner> runner, WorkHost& host, Options options);
    void run(std::stop_token stop, std::promise<std::expected<void, std::string>>& opened);

    std::unique_ptr<WorkRunner> runner_;
    WorkHost& host_;
    Options options_;
    std::string start_text_;
    std::atomic<bool> running_{true};
    std::mutex wait_mutex_;
    std::condition_variable_any wake_;
    std::jthread thread_;
};

} // namespace core::work
