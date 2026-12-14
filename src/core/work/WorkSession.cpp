#include "WorkSession.hpp"

#include "core/llm/routing/ProviderHealth.hpp"

#include <format>

namespace core::work {

std::expected<std::unique_ptr<WorkSession>, std::string> WorkSession::start(
    std::unique_ptr<TaskSource> source, core::fork::ForkHost& forks, WorkHost& host, std::string caller,
    WorkSettings settings, Options options) {
    auto runner = std::make_unique<WorkRunner>(std::move(source), forks, host, std::move(caller),
                                               std::move(settings), WorkClock::now());
    std::unique_ptr<WorkSession> session(new WorkSession(std::move(runner), host, std::move(options)));
    session->start_text_ = session->runner_->start_text();
    std::promise<std::expected<void, std::string>> opened;
    auto claimed = opened.get_future();
    session->thread_ = std::jthread([raw = session.get(), &opened](std::stop_token stop) { raw->run(stop, opened); });
    if (auto result = claimed.get(); !result) {
        session->stop();
        return std::unexpected(result.error());
    }
    return session;
}

WorkSession::WorkSession(std::unique_ptr<WorkRunner> runner, WorkHost& host, Options options)
    : runner_(std::move(runner)), host_(host), options_(std::move(options)) {}

WorkSession::~WorkSession() { stop(); }

void WorkSession::stop() {
    thread_.request_stop();
    wake_.notify_all();
    if (thread_.joinable()) thread_.join();
}

void WorkSession::run(std::stop_token stop, std::promise<std::expected<void, std::string>>& opened) {
    // The claim on the source and the sleep lease are taken and let go on
    // this thread: a file lock belongs to the thread that took it.
    if (auto claimed = runner_->source().open(); !claimed) {
        running_.store(false);
        opened.set_value(std::unexpected(claimed.error()));
        return;
    }
    std::shared_ptr<core::power::SleepInhibitionLease> awake;
    if (options_.awake) awake = options_.awake->inhibit("Filo's work mode is working through its tasks");
    // Routers spend the quota that expires before the end time first, and
    // wait for resets that come before it.
    const auto deadline = runner_->settings().deadline;
    if (deadline) core::llm::routing::set_quota_spend_deadline(deadline);
    opened.set_value({});  // `opened` belongs to start(), which returns now.

    while (!stop.stop_requested()) {
        if (const auto why = host_.cannot_continue()) {
            host_.report(std::format("\n⚙  Work mode ends: {}.\n", *why));
            break;
        }
        if (!runner_->pass(WorkClock::now(), stop)) break;
        host_.after_pass();
        std::unique_lock lock(wait_mutex_);
        wake_.wait_for(lock, stop, options_.period, [] { return false; });
    }

    if (deadline) core::llm::routing::set_quota_spend_deadline(std::nullopt);
    const auto message = runner_->finish(WorkClock::now());
    runner_->source().close();
    awake.reset();
    running_.store(false);
    host_.report(std::format("\n⚙  {}\n", message));
}

} // namespace core::work
