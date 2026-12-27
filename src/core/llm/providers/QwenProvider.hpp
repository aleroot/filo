#pragma once

#include "core/llm/HttpLLMProvider.hpp"
#include "core/llm/ContextTokenEstimator.hpp"
#include "core/llm/ConversationDigest.hpp"

#include <unordered_set>

namespace core::llm::providers {

/// Qwen request policy layered over the existing, unmodified HTTP transport.
/// Owns budgeting and one pre-output repair; protocols own wire semantics.
class QwenProvider final : public HttpLLMProvider, public ContextTokenEstimator {
public:
    struct Options {
        std::string base_url;
        std::shared_ptr<core::auth::ICredentialSource> credentials;
        std::string model;
        std::string provider_name;
        std::string service_id = {};
        std::shared_ptr<const IModelCatalogSelector> model_selector = {};
        int thinking_budget = 0;
        std::string default_effort = {};
        std::optional<int32_t> context_window_limit = {};
        bool token_plan = false;
        bool responses = false;
        HttpStreamTransportOptions transport = {};
    };

    explicit QwenProvider(Options options);
    void stream_response(const ChatRequest& request,
                         std::function<void(const StreamChunk&)> callback) override;
    void cancel() override;
    void reset_conversation_state() override;
    [[nodiscard]] int max_context_size() const noexcept override;
    [[nodiscard]] int max_context_size_for(std::string_view model) const noexcept override;
    [[nodiscard]] std::size_t estimate_context_tokens(
        const std::vector<Message>& messages, std::string_view model) const noexcept override;
    [[nodiscard]] ReasoningCapabilities reasoning_capabilities(std::string_view model) const noexcept override;
    [[nodiscard]] std::shared_ptr<LLMProvider> fork_for_parallel_request() const override;

private:
    struct State {
        std::mutex mutex;
        std::unordered_set<std::string> required_thinking_models;
        std::size_t last_context_estimate = 0;
        int32_t last_prompt_tokens = 0;
        /// The conversation last_prompt_tokens measured; a request that does
        /// not extend it (compacted, rewound, edited) is not calibrated by it.
        conversation::Anchor last_anchor;
        // Per-attempt values; parallel callers receive independent forks.
        std::optional<int> requested_max_tokens;
        std::string model;
        std::size_t context_estimate = 0;
        conversation::Anchor anchor;
        int status = 0;
        std::string error_message;
        int32_t prompt_tokens = 0;
    };

    QwenProvider(Options options, std::shared_ptr<State> state);
    [[nodiscard]] static std::unique_ptr<protocols::ApiProtocolBase> make_protocol(
        const Options& options, const std::shared_ptr<State>& state);
    [[nodiscard]] static std::size_t calibrated_estimate(
        const State& state, std::span<const Message> messages, std::size_t estimate) noexcept;
    /// What a request has already been repaired for after a 400.
    struct RequestRepair {
        bool thinking = false;
        enum class Media { None, Targeted, All };
        Media media = Media::None;
    };
    /// Rewrites @p request after a 400 so it can be sent again; false when
    /// nothing is left to repair.
    [[nodiscard]] bool repair_request(ChatRequest& request, RequestRepair& repair);
    void record_context_usage();

    Options options_;
    std::shared_ptr<State> state_;
    std::atomic_bool cancelled_{false};
};
} // namespace core::llm::providers
