#pragma once

#include "Types.hpp"

#include "../agent/Agent.hpp"
#include "../llm/LLMProvider.hpp"

#include <chrono>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace core::review {

class PendingTurn;

class TurnRunner {
public:
    struct Request {
        std::string prompt;
        int max_tokens = kReviewMaxOutputTokens;
        int max_steps = kReviewMaxStepsPerTurn;
        std::string effort = std::string(kReviewEffort);
        bool json_object = true;
        /// Empty means no tools. A non-empty list is the exact allow-set
        /// (read-only tools). Never leave this empty while intending "all
        /// tools" — review must not be able to edit the tree.
        std::vector<std::string> allowed_tools = {};
        /// Send the prompt as the next message of the conversation this
        /// runner's last completed turn left, instead of starting a fresh
        /// one. The patch that conversation already holds is then a cached
        /// prefix rather than input sent again. A runner with no completed
        /// turn to extend answers with an error instead of sending a prompt
        /// that refers to a patch the model never saw.
        bool continue_conversation = false;
    };

    struct Response {
        /// Empty without an `error` when the model ended its turn saying
        /// nothing: an answer that is no review, not a provider failure.
        std::string text;
        bool interrupted = false;
        /// The turn stopped making progress (or ran past the hard cap) and
        /// was abandoned. Distinct from `interrupted`, which is the user's
        /// stop: a timeout fails this unit, not the campaign. The runner may
        /// still be finishing that turn, so it must not be given another.
        bool timed_out = false;
        std::string error;
        /// The error came from the model's provider or its transport (an
        /// exhausted quota, a sign-in, a server error) after the provider's
        /// own retries, not from what the model answered: another turn on the
        /// same reviewer would fail the same way.
        bool failed_at_provider = false;
        /// Tool calls the turn completed. Zero means the answer could only
        /// have come from the prompt, so nothing in it was checked in code.
        int tools_run = 0;
        /// Set on a turn that went quiet and was left running instead of
        /// being stopped: its answer may still come (one once arrived 5 s
        /// after the limit, with the only finding of its review). Dropping
        /// the handle stops the turn.
        std::shared_ptr<PendingTurn> pending = {};
    };

    virtual ~TurnRunner() = default;
    [[nodiscard]] virtual Response run(const Request& request) = 0;

    /// Return an independent runner when the underlying provider supports
    /// concurrent requests. A null result deliberately preserves serial
    /// execution for stateful or internally serialized providers.
    [[nodiscard]] virtual std::unique_ptr<TurnRunner>
    fork_for_parallel_request() const {
        return {};
    }
};

/// A turn that went quiet past the idle limit and is still running. The
/// engine races it against the same unit on another reviewer and keeps
/// whichever answers first.
class PendingTurn {
public:
    virtual ~PendingTurn() = default;
    /// The turn's response once it has ended, waiting up to @p timeout for
    /// it. A turn still running at the hard cap, or when the user stops the
    /// review, is stopped and reported as timed out or interrupted.
    [[nodiscard]] virtual std::optional<TurnRunner::Response>
    wait_for(std::chrono::milliseconds timeout) = 0;
    /// Stops the turn: its answer is no longer wanted.
    virtual void abandon() = 0;
};

// When AgentTurnRunner gives up on a turn. The limit is on silence, not on
// length: a turn that keeps streaming, stepping or calling tools is working.
// A turn that goes quiet is not stopped but handed back as a PendingTurn;
// the hard cap stops it.
struct TurnTimeouts {
    std::chrono::milliseconds idle = std::chrono::seconds(120);
    std::chrono::milliseconds hard_cap = std::chrono::minutes(15);
};

// Occupies the session Agent (turn_in_progress, Esc/stop, auth) and restores
// conversation history after each group so later files do not inherit the
// previous group's patch or JSON.
class AgentTurnRunner final : public TurnRunner {
public:
    /// Called with the runner's agent once each of its turns has ended, on
    /// this runner and on every fork of it.
    using TurnObserver = std::function<void(const core::agent::Agent&)>;

    explicit AgentTurnRunner(
        std::shared_ptr<core::agent::Agent> agent,
        std::function<bool()> cancellation_requested = {},
        TurnTimeouts timeouts = {},
        TurnObserver on_turn_end = {});
    /// Stops a turn this runner handed back that is still running and waits
    /// a bounded time for it to end, so no thread keeps using the agent
    /// after its runner is gone.
    ~AgentTurnRunner() override;

    AgentTurnRunner(const AgentTurnRunner&) = delete;
    AgentTurnRunner& operator=(const AgentTurnRunner&) = delete;

    [[nodiscard]] Response run(const Request& request) override;
    [[nodiscard]] std::unique_ptr<TurnRunner>
    fork_for_parallel_request() const override;

    /// The conversation the last completed turn left, which a
    /// `continue_conversation` request extends. Filled from the turn's own
    /// completion callback, so a turn that finishes after run() handed it
    /// back as pending still leaves it.
    struct Conversation {
        std::mutex mutex;
        std::vector<core::llm::Message> messages;
        bool complete = false;
    };

private:
    std::shared_ptr<core::agent::Agent> agent_;
    std::function<bool()> cancellation_requested_;
    TurnTimeouts timeouts_;
    TurnObserver on_turn_end_;
    std::shared_ptr<Conversation> conversation_ = std::make_shared<Conversation>();
    /// Set while a turn this runner handed back has not yet ended and left
    /// send_message on its thread; waits up to the given time for it.
    std::function<bool(std::chrono::milliseconds)> previous_turn_ended_;
};

// History-free completion used by unit tests and any caller that already owns
// an isolated provider. Forks when the provider allows parallel requests.
class ProviderTurnRunner final : public TurnRunner {
public:
    ProviderTurnRunner(std::shared_ptr<core::llm::LLMProvider> provider,
                       std::string model,
                       std::function<bool()> cancellation_requested = {});

    [[nodiscard]] Response run(const Request& request) override;
    [[nodiscard]] std::unique_ptr<TurnRunner>
    fork_for_parallel_request() const override;

private:
    std::shared_ptr<core::llm::LLMProvider> provider_;
    std::string model_;
    std::function<bool()> cancellation_requested_;
    /// The last completed exchange, for `continue_conversation`.
    std::vector<core::llm::Message> conversation_;
};

} // namespace core::review
