#pragma once

#include "../context/SessionContext.hpp"

#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>

namespace core::agent {
class Agent;
}

namespace core::llm {
class LLMProvider;
}

namespace core::task {

class TaskService {
public:
    struct ExecutionControl {
        void attach_agent(const std::shared_ptr<core::agent::Agent>& agent);
        void request_cancel();
        [[nodiscard]] bool cancel_requested() const noexcept {
            return cancel_requested_.load(std::memory_order_acquire);
        }

    private:
        std::atomic<bool> cancel_requested_{false};
        mutable std::mutex agent_mutex_;
        std::weak_ptr<core::agent::Agent> active_agent_;
    };

    static TaskService& get_instance();

    /// The conversation that called the tool. A worker without its own
    /// provider runs on this one, as `task` workers do; only a caller with no
    /// conversation (an MCP client) falls back to the configured default.
    struct Conversation {
        std::shared_ptr<core::llm::LLMProvider> provider;
        std::string provider_name;
        std::string model;
    };

    [[nodiscard]] std::string execute(
        std::string_view json_args,
        const core::context::SessionContext& context,
        std::shared_ptr<ExecutionControl> control = {},
        const Conversation& conversation = {});

private:
    TaskService() = default;
};

} // namespace core::task
