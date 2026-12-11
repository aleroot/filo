#include <catch2/catch_test_macros.hpp>

#include "core/agent/Agent.hpp"
#include "core/llm/LLMProvider.hpp"
#include "core/power/SleepInhibitor.hpp"
#include "core/power/WakeHold.hpp"
#include "core/tools/AskUserQuestionTool.hpp"
#include "core/tools/ToolManager.hpp"
#include "TestSessionContext.hpp"

#if defined(__APPLE__)
#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/pwr_mgt/IOPMLib.h>
#include <unistd.h>
#endif

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

struct InhibitionState {
    // Atomic: a turn's tools take and release leases on their own threads.
    std::atomic_int acquisitions{0};
    std::atomic_int active_leases{0};
    std::string reason;
};

class TestSleepInhibitionLease final : public core::power::SleepInhibitionLease {
public:
    explicit TestSleepInhibitionLease(std::shared_ptr<InhibitionState> state)
        : state_(std::move(state)) {
        ++state_->active_leases;
    }

    ~TestSleepInhibitionLease() override {
        --state_->active_leases;
    }

    [[nodiscard]] bool is_active() const noexcept override {
        return state_->active_leases > 0;
    }

private:
    std::shared_ptr<InhibitionState> state_;
};

class TestSleepInhibitor final : public core::power::SleepInhibitor {
public:
    explicit TestSleepInhibitor(std::shared_ptr<InhibitionState> state)
        : state_(std::move(state)) {}

    [[nodiscard]] std::shared_ptr<core::power::SleepInhibitionLease>
    inhibit(std::string_view reason) override {
        ++state_->acquisitions;
        state_->reason = reason;
        return std::make_shared<TestSleepInhibitionLease>(state_);
    }

private:
    std::shared_ptr<InhibitionState> state_;
};

class InhibitionObservingProvider final : public core::llm::LLMProvider {
public:
    explicit InhibitionObservingProvider(std::shared_ptr<InhibitionState> state)
        : state_(std::move(state)) {}

    void stream_response(
        const core::llm::ChatRequest&,
        std::function<void(const core::llm::StreamChunk&)> callback) override {
        observed_active_lease_ = state_->active_leases == 1;
        callback(core::llm::StreamChunk{.content = "done", .is_final = true});
    }

    [[nodiscard]] bool observed_active_lease() const noexcept {
        return observed_active_lease_;
    }

private:
    std::shared_ptr<InhibitionState> state_;
    bool observed_active_lease_ = false;
};

class RetainingCancellationProvider final : public core::llm::LLMProvider {
public:
    void stream_response(
        const core::llm::ChatRequest&,
        std::function<void(const core::llm::StreamChunk&)> callback) override {
        retained_callback_ = callback;
        callback(core::llm::StreamChunk{.content = "partial"});
        callback(core::llm::StreamChunk::make_final());
    }

    void cancel() override {
        cancel_calls_.fetch_add(1, std::memory_order_relaxed);
    }

    void emit_late_terminal_chunk() {
        retained_callback_(core::llm::StreamChunk::make_final());
    }

    [[nodiscard]] int cancel_calls() const noexcept {
        return cancel_calls_.load(std::memory_order_relaxed);
    }

private:
    std::function<void(const core::llm::StreamChunk&)> retained_callback_;
    std::atomic_int cancel_calls_{0};
};

#if defined(__APPLE__)
[[nodiscard]] std::optional<std::size_t>
native_assertion_count(std::string_view reason) {
    CFDictionaryRef assertions_by_process = nullptr;
    if (IOPMCopyAssertionsByProcess(&assertions_by_process) != kIOReturnSuccess
        || assertions_by_process == nullptr) {
        return std::nullopt;
    }

    const int process_id = static_cast<int>(::getpid());
    const CFNumberRef process_key = CFNumberCreate(
        kCFAllocatorDefault, kCFNumberIntType, &process_id);
    const CFStringRef reason_string = CFStringCreateWithBytes(
        kCFAllocatorDefault,
        reinterpret_cast<const UInt8*>(reason.data()),
        static_cast<CFIndex>(reason.size()),
        kCFStringEncodingUTF8,
        false);
    if (process_key == nullptr || reason_string == nullptr) {
        if (process_key != nullptr) CFRelease(process_key);
        if (reason_string != nullptr) CFRelease(reason_string);
        CFRelease(assertions_by_process);
        return std::nullopt;
    }

    std::size_t count = 0;
    const auto assertions = static_cast<CFArrayRef>(
        CFDictionaryGetValue(assertions_by_process, process_key));
    if (assertions != nullptr && CFGetTypeID(assertions) == CFArrayGetTypeID()) {
        const CFIndex assertion_count = CFArrayGetCount(assertions);
        for (CFIndex index = 0; index < assertion_count; ++index) {
            const auto assertion = static_cast<CFDictionaryRef>(
                CFArrayGetValueAtIndex(assertions, index));
            if (assertion == nullptr
                || CFGetTypeID(assertion) != CFDictionaryGetTypeID()) {
                continue;
            }
            const auto details = static_cast<CFStringRef>(
                CFDictionaryGetValue(assertion, kIOPMAssertionDetailsKey));
            if (details != nullptr
                && CFGetTypeID(details) == CFStringGetTypeID()
                && CFEqual(details, reason_string)) {
                ++count;
            }
        }
    }

    CFRelease(reason_string);
    CFRelease(process_key);
    CFRelease(assertions_by_process);
    return count;
}
#endif

} // namespace

TEST_CASE("Agent inhibits idle system sleep for the complete turn", "[agent][power]") {
    auto state = std::make_shared<InhibitionState>();
    auto provider = std::make_shared<InhibitionObservingProvider>(state);
    auto inhibitor = std::make_shared<TestSleepInhibitor>(state);
    auto& tool_manager = core::tools::ToolManager::get_instance();
    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        test_support::make_workspace_session_context(),
        core::agent::ToolResultStore::default_root(),
        inhibitor);

    bool lease_was_active_at_completion = false;
    agent->send_message(
        "Keep this turn awake",
        [](const std::string&) {},
        [](const std::string&, const std::string&) {},
        [&] { lease_was_active_at_completion = state->active_leases == 1; });

    CHECK(state->acquisitions == 1);
    CHECK(state->reason == "Filo is working on an agent turn");
    CHECK(provider->observed_active_lease());
    CHECK(lease_was_active_at_completion);
    CHECK(state->active_leases == 0);
}

TEST_CASE("Native sleep inhibitor can be acquired without throwing", "[power]") {
    const auto inhibitor = core::power::make_sleep_inhibitor();
    REQUIRE(inhibitor);
#if defined(__APPLE__)
    constexpr std::string_view reason = "Filo native assertion lifecycle test";
    const auto assertions_before = native_assertion_count(reason);
    REQUIRE(assertions_before.has_value());
    {
        const auto lease = inhibitor->inhibit(reason);
        REQUIRE(lease);
        CHECK(lease->is_active());
        CHECK(native_assertion_count(reason) == *assertions_before + 1);
    }
    CHECK(native_assertion_count(reason) == assertions_before);
#else
    const auto lease = inhibitor->inhibit("Filo sleep-inhibition test");
    if (lease) {
        CHECK(lease->is_active());
    }
#endif
}

TEST_CASE("Agent releases sleep inhibition deterministically after cancellation",
          "[agent][power][stop]") {
    auto state = std::make_shared<InhibitionState>();
    auto provider = std::make_shared<RetainingCancellationProvider>();
    auto inhibitor = std::make_shared<TestSleepInhibitor>(state);
    auto& tool_manager = core::tools::ToolManager::get_instance();
    auto agent = std::make_shared<core::agent::Agent>(
        provider,
        tool_manager,
        test_support::make_workspace_session_context(),
        core::agent::ToolResultStore::default_root(),
        inhibitor);

    int completion_calls = 0;
    bool lease_was_active_at_completion = false;
    agent->send_message(
        "Stop and release the assertion",
        [&](const std::string&) {
            if (!agent->is_stop_requested()) {
                agent->request_stop();
            }
        },
        [](const std::string&, const std::string&) {},
        [&] {
            ++completion_calls;
            lease_was_active_at_completion = state->active_leases == 1;
        });

    REQUIRE(provider->cancel_calls() == 1);
    CHECK(completion_calls == 1);
    CHECK(lease_was_active_at_completion);
    CHECK(state->active_leases == 0);

    // A provider may retain and accidentally invoke its callback after the
    // terminal event. It must not retain the power assertion or finish twice.
    provider->emit_late_terminal_chunk();
    CHECK(completion_calls == 1);
    CHECK(state->active_leases == 0);
}

TEST_CASE("A wake hold stands down while its work waits for the user", "[power][wake]") {
    auto state = std::make_shared<InhibitionState>();
    auto hold = std::make_shared<core::power::WakeHold>(
        std::make_shared<TestSleepInhibitor>(state), "working");
    CHECK(hold->holding());
    CHECK(state->active_leases == 1);
    CHECK(state->reason == "working");

    {
        const core::power::WorkingFor working(hold);
        CHECK(hold->holding());
        {
            const core::power::Waiting waiting;
            CHECK_FALSE(hold->holding());
            CHECK(state->active_leases == 0);
            {
                // Nested marks on one thread count once.
                const core::power::WorkingFor nested(hold);
                const core::power::Waiting again;
                CHECK(state->active_leases == 0);
            }
            CHECK(state->active_leases == 0);
        }
        CHECK(hold->holding());
    }
    CHECK(hold->holding());
    CHECK(state->acquisitions == 2);

    SECTION("a wait that outlives its work takes nothing back") {
        {
            const core::power::WorkingFor working(hold);
            const core::power::Waiting waiting;
            hold.reset();
            CHECK(state->active_leases == 0);
        }
        CHECK(state->active_leases == 0);
        CHECK(state->acquisitions == 2);
    }

    SECTION("a wait outside any work changes nothing") {
        const core::power::Waiting waiting;
        CHECK(hold->holding());
    }
}

TEST_CASE("A wake hold stays while another thread still works for it", "[power][wake]") {
    auto state = std::make_shared<InhibitionState>();
    const auto hold = std::make_shared<core::power::WakeHold>(
        std::make_shared<TestSleepInhibitor>(state), "turn");

    std::mutex mutex;
    std::condition_variable cv;
    bool started = false;
    bool finish = false;
    std::thread worker([&] {
        const core::power::WorkingFor working(hold);  // a command beside the prompt
        std::unique_lock lock(mutex);
        started = true;
        cv.notify_all();
        cv.wait(lock, [&] { return finish; });
    });
    {
        std::unique_lock lock(mutex);
        cv.wait(lock, [&] { return started; });
    }

    {
        const core::power::WorkingFor working(hold);
        const core::power::Waiting waiting;
        CHECK(hold->holding());
        {
            std::lock_guard lock(mutex);
            finish = true;
        }
        cv.notify_all();
        worker.join();
        CHECK_FALSE(hold->holding());  // now every thread at work waits
    }
    CHECK(hold->holding());
}

TEST_CASE("A wake hold tells waiting on delegated work from waiting on the user",
          "[power][wake]") {
    auto state = std::make_shared<InhibitionState>();
    const auto hold = std::make_shared<core::power::WakeHold>(
        std::make_shared<TestSleepInhibitor>(state), "turn");
    CHECK_FALSE(hold->waiting_on_delegates());  // streaming a reply

    const core::power::WorkingFor working(hold);
    CHECK_FALSE(hold->waiting_on_delegates());  // running a tool
    {
        const core::power::Waiting forks(core::power::WaitingOn::Delegates);
        CHECK(hold->waiting_on_delegates());
        CHECK_FALSE(hold->holding());  // the forks keep their own hold
        {
            // A nested wait counts as the outermost one says.
            const core::power::Waiting nested;
            CHECK(hold->waiting_on_delegates());
        }
    }
    CHECK_FALSE(hold->waiting_on_delegates());
    {
        const core::power::Waiting user;
        CHECK_FALSE(hold->waiting_on_delegates());
        CHECK_FALSE(hold->holding());
    }

    SECTION("a thread asking the user beside it is not waiting on delegates") {
        const core::power::Waiting forks(core::power::WaitingOn::Delegates);
        bool delegated_while_asking = true;
        std::thread asking([&] {
            const core::power::WorkingFor gate(hold);
            const core::power::Waiting user;
            delegated_while_asking = hold->waiting_on_delegates();
        });
        asking.join();
        CHECK_FALSE(delegated_while_asking);
        CHECK(hold->waiting_on_delegates());
    }

    SECTION("a thread still working beside it is not waiting on delegates") {
        const core::power::Waiting forks(core::power::WaitingOn::Delegates);
        bool delegated_while_running = true;
        std::thread command([&] {
            const core::power::WorkingFor running(hold);
            delegated_while_running = hold->waiting_on_delegates();
        });
        command.join();
        CHECK_FALSE(delegated_while_running);
    }
}

TEST_CASE("Waiting for the user sets aside every turn the request passes through",
          "[power][wake]") {
    auto state = std::make_shared<InhibitionState>();
    const auto inhibitor = std::make_shared<TestSleepInhibitor>(state);
    const auto parent = std::make_shared<core::power::WakeHold>(inhibitor, "parent");
    const auto child = std::make_shared<core::power::WakeHold>(inhibitor, "child");
    const auto sibling = std::make_shared<core::power::WakeHold>(inhibitor, "sibling");
    REQUIRE(state->active_leases == 3);
    {
        // A subagent's permission request passes through its own gate and then
        // its parent's, on the subagent's thread.
        const core::power::WorkingFor child_work(child);
        const core::power::WorkingFor parent_work(parent);
        const core::power::Waiting waiting;
        CHECK_FALSE(parent->holding());
        CHECK_FALSE(child->holding());
        CHECK(sibling->holding());  // a sibling subagent at work keeps it awake
    }
    CHECK(parent->holding());
    CHECK(child->holding());
    CHECK(state->active_leases == 3);
}

TEST_CASE("The question tool lets the computer sleep until it is answered",
          "[power][wake][tools]") {
    auto state = std::make_shared<InhibitionState>();
    const auto hold = std::make_shared<core::power::WakeHold>(
        std::make_shared<TestSleepInhibitor>(state), "turn");
    core::tools::AskUserQuestionTool tool;
    int leases_while_asking = -1;
    tool.setQuestionCallback([&](core::tools::QuestionRequest request) {
        leases_while_asking = state->active_leases;
        request.promise->set_value(
            std::vector<std::pair<std::string, std::string>>{{"Proceed?", "Yes"}});
    });

    const core::power::WorkingFor working(hold);
    const auto result = tool.execute(
        R"({"questions":[{"question":"Proceed?","options":[{"label":"Yes"},{"label":"No"}]}]})",
        test_support::make_workspace_session_context());
    CHECK(result.find("Yes") != std::string::npos);
    CHECK(leases_while_asking == 0);
    CHECK(state->active_leases == 1);
}

TEST_CASE("A turn lets the computer sleep while a permission prompt waits",
          "[agent][power][wake][permission]") {
    class WriteThenStopProvider final : public core::llm::LLMProvider {
    public:
        void stream_response(
            const core::llm::ChatRequest&,
            std::function<void(const core::llm::StreamChunk&)> callback) override {
            core::llm::StreamChunk chunk;
            chunk.is_final = true;
            if (++calls_ == 1) {
                core::llm::ToolCall call;
                call.index = 0;
                call.id = "tc-write";
                call.type = "function";
                call.function.name = "write_file";
                call.function.arguments = R"({"file_path":"tmp.txt","content":"x"})";
                chunk.tools = {call};
            } else {
                chunk.content = "done";
            }
            callback(chunk);
        }

    private:
        std::atomic<int> calls_{0};
    };

    // Shared with the turn's threads, which may outlive a failed wait.
    struct Probe {
        std::mutex mutex;
        std::condition_variable cv;
        bool done = false;
        std::atomic_int before{-1};
        std::atomic_int during{-1};
        std::atomic_int after{-1};
    };
    auto probe = std::make_shared<Probe>();
    auto state = std::make_shared<InhibitionState>();
    auto agent = std::make_shared<core::agent::Agent>(
        std::make_shared<WriteThenStopProvider>(),
        core::tools::ToolManager::get_instance(),
        test_support::make_workspace_session_context(),
        core::agent::ToolResultStore::default_root(),
        std::make_shared<TestSleepInhibitor>(state));

    agent->set_permission_fn([probe, state](std::string_view, std::string_view) {
        probe->before = state->active_leases.load();
        {
            const core::power::Waiting waiting;  // what a front end does
            probe->during = state->active_leases.load();
        }
        probe->after = state->active_leases.load();
        return false;
    });

    agent->send_message(
        "Write the file.",
        [](const std::string&) {},
        [](const std::string&, const std::string&) {},
        [probe] {
            {
                std::lock_guard lock(probe->mutex);
                probe->done = true;
            }
            probe->cv.notify_all();
        });
    {
        std::unique_lock lock(probe->mutex);
        REQUIRE(probe->cv.wait_for(lock, std::chrono::seconds(3), [&] { return probe->done; }));
    }

    CHECK(probe->before == 1);
    CHECK(probe->during == 0);
    CHECK(probe->after == 1);
    // The turn lets go right after reporting completion.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (state->active_leases != 0 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    CHECK(state->active_leases == 0);
}
