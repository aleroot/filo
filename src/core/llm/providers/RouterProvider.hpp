#pragma once

#include "../LLMProvider.hpp"
#include "../ProviderManager.hpp"
#include "../routing/CacheAffinity.hpp"
#include "../routing/ProviderHealth.hpp"
#include "../routing/RouterEngine.hpp"

#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace core::llm::providers {

class RouterProvider final : public LLMProvider {
public:
    RouterProvider(core::llm::ProviderManager& provider_manager,
                   std::shared_ptr<core::llm::routing::RouterEngine> router_engine,
                   std::unordered_map<std::string, std::string> provider_default_models,
                   bool isolate_target_requests = false,
                   std::shared_ptr<core::llm::routing::ProviderHealthRegistry> health = nullptr);

    void stream_response(const ChatRequest& request,
                         std::function<void(const StreamChunk&)> callback) override;

    [[nodiscard]] std::string get_last_model() const override;
    [[nodiscard]] ProviderCapabilities capabilities() const override;
    [[nodiscard]] std::shared_ptr<LLMProvider> fork_for_parallel_request() const override;
    [[nodiscard]] bool should_estimate_cost() const override;
    /// The profile of the provider that served the last request: that is
    /// the cache the conversation's prefix lives in. Never replay-renewable,
    /// because a replay is routed again.
    [[nodiscard]] PromptCacheProfile prompt_cache_profile(
        std::string_view model) const noexcept override;
    /// The window, measurement key and replay rules of the provider and model
    /// that served the last request: a router names a policy, not a model,
    /// and the conversation lives in whatever the last route reached.
    [[nodiscard]] int max_context_size_for(std::string_view model) const noexcept override;
    [[nodiscard]] std::string context_key(std::string_view model) const override;
    [[nodiscard]] bool replays(
        const ContinuationItem& item, std::string_view model) const noexcept override;
    [[nodiscard]] bool replays_reasoning_text(
        const Message& message, std::string_view model) const noexcept override;
    [[nodiscard]] std::size_t context_chars(
        const ContinuationItem& item, std::string_view model, bool before_turn) const noexcept override;
    [[nodiscard]] int usable_context_percent(std::string_view model) const noexcept override;
    void cancel() override;
    void end_response_early() override;
    void reset_conversation_state() override;

    [[nodiscard]] std::string active_policy() const;
    [[nodiscard]] bool set_active_policy(std::string policy_name);
    [[nodiscard]] std::string last_route_summary() const;
    [[nodiscard]] std::string last_guardrail_summary() const;

    /**
     * @brief Parks the current stream until a provider rate-limit reset.
     *
     * Emits non-error status chunks (waiting notice, throttled countdown
     * updates) so the transcript shows why the turn is paused.  Sleeps in
     * short ticks on the system clock so a laptop suspend naturally eats
     * into (or exhausts) the remaining wait.
     *
     * @return true when the reset moment was reached and routing should be
     *         retried; false when the wait was cancelled.
     */
    [[nodiscard]] bool wait_for_reset(
        std::chrono::system_clock::time_point target,
        const std::string& provider,
        const std::function<void(const StreamChunk&)>& callback);

private:
    /// The provider and model that served the last request.
    [[nodiscard]] std::pair<std::shared_ptr<LLMProvider>, std::string> last_route() const;
    /// Records @p route as @p conversation's cached route; state_mutex_ held.
    void remember_route_unlocked(const std::string& conversation,
                                 core::llm::routing::CacheAffinity route);
    /// The tier the configured classifier model gives this request's turn.
    /// Asked only by a turn's first request: later steps stay on the route
    /// the first one took. Empty when no classifier is configured or it gave
    /// no tier, so the smart strategy falls back to its keyword classifier.
    [[nodiscard]] std::optional<core::llm::routing::ClassifiedTier> classify_turn(
        const ChatRequest& request, const std::string& conversation, std::string_view prompt);

    core::llm::ProviderManager& provider_manager_;
    std::shared_ptr<core::llm::routing::RouterEngine> router_engine_;
    std::unordered_map<std::string, std::string> provider_default_models_;

    // Cross-request provider health (rate-limit cooldowns, breaker state).
    // Shared with forked instances so parallel requests pool their knowledge.
    std::shared_ptr<core::llm::routing::ProviderHealthRegistry> health_;

    // Set by cancel(): stops the turn's classification and an active
    // wait_for_reset park.
    std::atomic<bool> wait_aborted_{false};

    /// Runs @p action on the providers that may be serving this router's request.
    void for_each_serving_provider(const std::function<void(LLMProvider&)>& action);

    mutable std::mutex state_mutex_;
    std::string last_model_;
    std::string last_route_summary_;
    std::string last_guardrail_summary_;
    bool last_should_estimate_cost_ = true;
    PromptCacheProfile last_prompt_cache_profile_ = PromptCacheProfile::none();
    /// The provider that served the last request (with last_model_).
    std::shared_ptr<LLMProvider> last_provider_;
    /// Per conversation (ChatRequest::conversation_scope, else session_id),
    /// the route holding its prompt cache: routing prefers it so a turn never
    /// changes provider mid-way and a warm cache is not thrown away.
    std::unordered_map<std::string, core::llm::routing::CacheAffinity> cache_affinity_;
    bool isolate_target_requests_ = false;
    std::shared_ptr<LLMProvider> active_isolated_provider_;
};

} // namespace core::llm::providers
