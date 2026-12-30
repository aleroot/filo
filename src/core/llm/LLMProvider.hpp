#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <functional>
#include <memory>
#include <vector>
#include <atomic>
#include <mutex>
#include <optional>
#include "Models.hpp"
#include "PromptCacheProfile.hpp"
#include "ReasoningCapabilities.hpp"
#include "protocols/RateLimitInfo.hpp"
#include "../config/ApiType.hpp"
#include "../utils/AtomicSharedPtr.hpp"

namespace core::auth {
class ICredentialSource;
}

namespace core::llm {

class IAdvisorSupport;
class IProviderClientIdentitySource;
class IUsageResets;
struct ModelInfo;

struct ProviderCapabilities {
    bool supports_tool_calls = true;
    bool is_local = false;
    bool supports_parallel_requests = false;
    bool supports_mid_turn_compaction = false;
    /// The provider can condense a conversation into its own opaque
    /// checkpoint (a ContinuationItem of kind kCheckpointContinuationKind)
    /// when a request sets ChatRequest::native_compaction.
    bool supports_native_compaction = false;
};

struct ProviderMetadata {
    core::config::ApiType api_type = core::config::ApiType::Unknown;
    std::string provider_name = {};
    // Stable identity of the effective service selected by routing. This may
    // differ from provider_name when a compatibility preset is transparently
    // routed to another service within the same provider family.
    std::string service_id = {};
    std::string base_url = {};
    std::string default_model = {};
    std::shared_ptr<core::auth::ICredentialSource> credential_source;
    std::shared_ptr<IProviderClientIdentitySource> client_identity_source = {};
};

class LLMProvider {
public:
    virtual ~LLMProvider() = default;

    /**
     * @brief Stream a response from the LLM based on the conversation history.
     *
     * Implementations own the transport for exactly one model request and must
     * not return before they have either emitted a terminal `is_final` chunk or
     * thrown a startup/transport exception. Callers that need non-blocking
     * behaviour should run this method on their own worker thread.
     *
     * @param request The chat request options.
     * @param callback A function called with each new chunk of response.
     *        The StreamChunk struct contains content, tool_calls, is_final flag,
     *        and is_error flag for HTTP/API errors.
     */
    virtual void stream_response(const ChatRequest& request,
                                 std::function<void(const StreamChunk&)> callback) = 0;

    /**
     * @brief Request cooperative cancellation of any in-flight stream owned by
     *        this provider.
     *
     * Implementations should make blocked network or inference work return as
     * promptly as their transport allows. The default is a no-op so simple test
     * providers do not need cancellation plumbing.
     */
    virtual void cancel() {}

    /**
     * @brief Ask the endpoint to end the response in flight and keep what it
     *        has finished, because the conversation has something new to say.
     *
     * The stream still ends by itself, with OpenTurn::Interrupted when the
     * endpoint complied. A no-op when nothing is in flight or the endpoint
     * cannot do it; the response then runs to its normal end. It returns
     * promptly and never waits for the stream: the caller holds it back from
     * ending the reply while it runs.
     */
    virtual void end_response_early() {}

    /**
     * @brief Return the effective model used by the most recent completed request.
     *        Providers that do not track this can return an empty string.
     */
    [[nodiscard]] virtual std::string get_last_model() const { return {}; }

    /**
     * @brief Report provider feature support so the agent loop can adapt request
     *        construction for local or reduced-capability backends.
     */
    [[nodiscard]] virtual ProviderCapabilities capabilities() const { return {}; }

    /**
     * @brief The conversation control items this provider wants recorded for
     *        a request.
     *
     * Some backends change how the next answer is produced with an item in
     * the conversation rather than only with the request parameter (a durable
     * reasoning-effort change, for example). The provider owns the item's
     * wire shape and decides whether its model accepts one; the caller only
     * records where the change happened, so the change survives in the
     * history and keeps the prompt cache intact.
     *
     * Empty when the provider has nothing to record.
     */
    [[nodiscard]] virtual std::vector<ContinuationItem>
    conversation_control_items([[maybe_unused]] const ChatRequest& request) const {
        return {};
    }

    /**
     * Create an independent provider instance for a concurrent request.
     * Providers may return null when they are internally serialized instead.
     */
    [[nodiscard]] virtual std::shared_ptr<LLMProvider>
    fork_for_parallel_request() const {
        return {};
    }

    /**
     * @brief Return transport/auth metadata for provider-aware local services.
     *
     * Non-HTTP or aggregate providers can return nullopt. Consumers must treat
     * this as capability discovery rather than downcasting to a concrete provider.
     */
    [[nodiscard]] virtual std::optional<ProviderMetadata>
    metadata() const {
        return std::nullopt;
    }

    /**
     * @brief Return whether heuristic USD cost estimation should be applied to
     *        the latest usage data reported by this provider.
     *        Local backends can override this to suppress synthetic pricing.
     */
    [[nodiscard]] virtual bool should_estimate_cost() const { return true; }

    /**
     * @brief What this provider's prompt cache does with an idle conversation.
     *
     * The default claims nothing: a provider that cannot describe its cache
     * never triggers cold-cache warnings. HTTP providers answer from their
     * wire protocol; aggregates answer for the provider they last used.
     */
    [[nodiscard]] virtual PromptCacheProfile prompt_cache_profile(
        [[maybe_unused]] std::string_view model) const noexcept {
        return PromptCacheProfile::none();
    }

    /** Reasoning controls supported by this provider for a concrete model. */
    [[nodiscard]] virtual ReasoningCapabilities reasoning_capabilities(
        [[maybe_unused]] std::string_view model) const noexcept {
        return {};
    }

    /// Whether @p model can be served fast here (FastMode.hpp), as the next
    /// request would find it: refusals the provider sent lately included.
    [[nodiscard]] virtual FastModeSupport fast_mode_support(
        [[maybe_unused]] std::string_view model) const {
        return FastModeSupport::no("this provider has no fast mode");
    }

    /**
     * @brief The effort this provider applies to a request that names none.
     *
     * Canonical, as parse_effort_selection returns it: "none" for off, a
     * level, or empty when nothing is configured and the model's own default
     * applies.
     */
    [[nodiscard]] virtual std::string configured_effort() const { return {}; }

    /**
     * @brief Replace configured_effort(), from the next request on.
     *
     * Reaches the instances already forked from this provider too, so a
     * default changed while Filo runs applies to every conversation on it.
     * A value parse_effort_selection does not know clears the level.
     */
    virtual void set_configured_effort([[maybe_unused]] std::string_view effort) {}

    /**
     * @brief The level published as @p model's default: by the provider's
     *        catalog, else by the model's registry card.
     *
     * Empty when neither names one. Answers from what is already known: it
     * never starts a discovery.
     */
    [[nodiscard]] virtual std::string catalog_default_effort(
        [[maybe_unused]] std::string_view model) const noexcept {
        return {};
    }

    /**
     * @brief The provider's advisor capability, when its wire has one.
     *
     * Null means the provider cannot run a second model inside a turn, so the
     * core never offers an advisor for it. The provider answers with the wire
     * protocol's capability; nothing else in Filo knows the vendor details.
     */
    [[nodiscard]] virtual std::shared_ptr<const IAdvisorSupport>
    advisor_support() const {
        return {};
    }

    /// The signed-in account's banked usage-limit resets (Codex reset
    /// credits, Claude reset grants); null when the provider has none.
    /// Cheap: the returned object makes its requests only when asked.
    [[nodiscard]] virtual std::shared_ptr<IUsageResets> usage_resets() const {
        return {};
    }

    /// Where this provider's out-of-band quota reading stands.
    enum class QuotaReadState : std::uint8_t {
        NotRead,     ///< Never asked.
        Reading,     ///< A reading is in flight.
        Read,        ///< The latest reading was published.
        Unavailable, ///< Nothing to read before a reply; the reply reports it.
        Failed,      ///< The usage endpoint gave no reading.
    };

    /// Reads the account's quota for @p model (empty: the default model)
    /// without a model request and publishes it as get_last_rate_limit_info(),
    /// so a model shows its quota before the first prompt. Blocking; meant
    /// for a background thread while the UI shows quota_read_state().
    protocols::QuotaReading refresh_rate_limit(std::string_view model) {
        std::uint64_t generation = 0;
        {
            std::lock_guard lock(quota_read_mutex_);
            generation = ++quota_read_generation_;
        }
        quota_reads_in_flight_.fetch_add(1, std::memory_order_acq_rel);
        auto reading = protocols::QuotaReading::Failed;
        protocols::RateLimitInfo info;
        try {
            reading = read_rate_limit(model, info);
        } catch (...) {
            reading = protocols::QuotaReading::Failed;
        }
        {
            // Only the latest of overlapping readings is published.
            std::lock_guard lock(quota_read_mutex_);
            if (quota_read_generation_ == generation) {
                if (reading == protocols::QuotaReading::Read) {
                    publish_rate_limit(info, /*answered_request=*/false);
                }
                quota_read_outcome_.store(
                    reading == protocols::QuotaReading::Read        ? QuotaReadState::Read
                    : reading == protocols::QuotaReading::Unavailable ? QuotaReadState::Unavailable
                                                                      : QuotaReadState::Failed,
                    std::memory_order_release);
            }
        }
        quota_reads_in_flight_.fetch_sub(1, std::memory_order_acq_rel);
        return reading;
    }

    [[nodiscard]] QuotaReadState quota_read_state() const noexcept {
        if (quota_reads_in_flight_.load(std::memory_order_acquire) > 0) {
            return QuotaReadState::Reading;
        }
        return quota_read_outcome_.load(std::memory_order_acquire);
    }

    /**
     * @brief Reset provider-managed conversation continuity state.
     *
     * Some providers maintain opaque response-chain state or server-side prompt
     * cache keys across turns. Filo calls this when it intentionally rotates or
     * compacts a session so the backend starts from the new handoff summary
     * rather than the old full transcript.
     */
    virtual void reset_conversation_state() {}

    /**
     * @brief Return the maximum context size (in tokens) for the current model.
     *        Returns 0 if unknown. Used for auto-compaction decisions.
     *        HTTP-based providers should override this based on the model's specs.
     */
    [[nodiscard]] virtual int max_context_size() const noexcept { return 0; }

    /// Context window for a specific model. Providers whose models do not share
    /// one window override this; the default is the provider's current model.
    [[nodiscard]] virtual int max_context_size_for(std::string_view) const noexcept {
        return max_context_size();
    }

    /// Who measures a request for @p model: provider, endpoint and model.
    /// A reported prompt size calibrates estimates for the same key only, so
    /// a conversation that moves between providers keeps one per target.
    [[nodiscard]] virtual std::string context_key(std::string_view model) const {
        const auto meta = metadata();
        return meta ? meta->provider_name + "|" + meta->base_url + "|" + std::string(model)
                    : std::string(model);
    }

    /// Whether a request for @p model would carry @p item. Opaque state
    /// another provider or model produced is dropped on the way out, so it
    /// takes no room in this model's context.
    [[nodiscard]] virtual bool replays(
        [[maybe_unused]] const ContinuationItem& item,
        [[maybe_unused]] std::string_view model) const noexcept {
        return true;
    }

    /// Whether a request for @p model sends @p message's plain reasoning text
    /// back when no replayed item carries it.
    [[nodiscard]] virtual bool replays_reasoning_text(
        [[maybe_unused]] const Message& message,
        [[maybe_unused]] std::string_view model) const noexcept {
        return true;
    }

    /// Characters @p item, which a request for @p model replays, adds to its
    /// prompt, for a chars/4 estimate. @p before_turn: the item precedes the
    /// latest user message, which some models drop opaque state before.
    [[nodiscard]] virtual std::size_t context_chars(
        const ContinuationItem& item,
        [[maybe_unused]] std::string_view model,
        [[maybe_unused]] bool before_turn) const noexcept {
        return item.payload.size();
    }

    /// Share (1-100) of @p model's window a prompt can fill; the rest is
    /// headroom the model keeps for its output (codex-rs
    /// ModelInfo::effective_context_window_percent).
    [[nodiscard]] virtual int usable_context_percent(
        [[maybe_unused]] std::string_view model) const noexcept {
        return 100;
    }

    /// Loads what the endpoint publishes about @p model (its live catalog),
    /// waiting as the first request for it would. A turn calls it before it
    /// frames its prompt, so the first turn reads the same card as the rest.
    virtual void prepare_model_metadata([[maybe_unused]] std::string_view model) const {}

    /// The card the endpoint serves @p model with, from its live catalog;
    /// nullopt when it publishes none. The prompt is framed from it, so the
    /// instructions match the request format the same card selects.
    [[nodiscard]] virtual std::optional<ModelInfo> catalog_card(std::string_view model) const;

    /// Optional provider catalog limit for automatic compaction of this model.
    [[nodiscard]] virtual std::optional<int> auto_compaction_limit(
        [[maybe_unused]] std::string_view model) const noexcept { return std::nullopt; }

    /**
     * @brief Return the token usage from the most recent completed request.
     *        Thread-safe: uses acquire/release atomics.
     *        Returns zero-initialized struct if the provider does not track usage.
     */
    [[nodiscard]] TokenUsage get_last_usage() const noexcept {
        auto snapshot = load_last_usage_snapshot();
        return snapshot ? *snapshot : TokenUsage{};
    }
    
    /**
     * @brief Return rate limit information from the most recent completed request.
     *
     * Thread-safe (lock-free): the full RateLimitInfo snapshot — including
     * the variable-length unified_windows vector — is published as an immutable
     * shared_ptr via atomic_load/atomic_store free functions. The render thread
     * can call this at 60 fps with no contention.
     *
     * Returns a zero-initialised RateLimitInfo when no response has been received.
     */
    [[nodiscard]] virtual protocols::RateLimitInfo get_last_rate_limit_info() const noexcept {
        auto snap = load_last_rate_limit_snapshot();
        return snap ? *snap : protocols::RateLimitInfo{};
    }

    /// Counts the rate-limit reports that came with answers to model
    /// requests (not quota reads), so a caller can tell a report that arrived
    /// after a moment from one older than it.
    [[nodiscard]] std::uint64_t rate_limit_revision() const noexcept {
        return rate_limit_revision_.load(std::memory_order_acquire);
    }

    /// The last rate-limit report that came with an answer to a model
    /// request; a quota read published since does not replace it.
    [[nodiscard]] protocols::RateLimitInfo last_response_rate_limit() const noexcept {
        auto snap = core::utils::atomic_load_acquire(last_response_rate_limit_snapshot_);
        return snap ? *snap : protocols::RateLimitInfo{};
    }

protected:
    /// The reading behind refresh_rate_limit(): fill @p info and say what
    /// happened; refresh_rate_limit() publishes a `Read`. Default: none.
    virtual protocols::QuotaReading read_rate_limit([[maybe_unused]] std::string_view model,
                                                    [[maybe_unused]] protocols::RateLimitInfo& info) {
        return protocols::QuotaReading::Unavailable;
    }

    /**
     * @brief Called by subclasses (from the streaming thread) when usage data
     *        is available.  Must be called BEFORE the final is_final=true callback
     *        to guarantee visibility at the call-site.
     */
    void set_last_usage(int32_t prompt, int32_t completion) noexcept {
        set_last_usage(TokenUsage{
            .prompt_tokens = prompt,
            .completion_tokens = completion,
            .total_tokens = prompt + completion,
        });
    }

    void set_last_usage(const TokenUsage& usage) noexcept {
        try {
            store_last_usage_snapshot(std::make_shared<const TokenUsage>(usage));
        } catch (...) {
            // OOM: retain the previous complete snapshot.
        }
    }

    /**
     * @brief Called by subclasses (from the streaming thread) when rate limit info
     *        is available.  Publishes a new immutable snapshot atomically so the
     *        render thread always sees a consistent, complete RateLimitInfo.
     *
     *        noexcept: if make_shared throws (OOM), the old snapshot is retained.
     */
    void set_last_rate_limit_info(const protocols::RateLimitInfo& info) noexcept {
        publish_rate_limit(info, /*answered_request=*/true);
    }

    /// Shows @p source's rate-limit state as this provider's (a router passing
    /// on its target's). It counts as a report answering this request only
    /// when @p source received one since its revision was @p source_revision.
    void relay_rate_limit_info(const LLMProvider& source, std::uint64_t source_revision) noexcept {
        // The report that answered the request, then whatever @p source
        // shows now (a quota read may have landed since), for display.
        if (source.rate_limit_revision() != source_revision) {
            publish_rate_limit(source.last_response_rate_limit(), /*answered_request=*/true);
        }
        publish_rate_limit(source.get_last_rate_limit_info(), /*answered_request=*/false);
    }

private:
    /// @p answered_request: the report came with an answer to a model request
    /// rather than from a quota read.
    void publish_rate_limit(const protocols::RateLimitInfo& info, bool answered_request) noexcept {
        try {
            protocols::RateLimitInfo merged = info;
            const auto previous = load_last_rate_limit_snapshot();
            if (merged.usage_windows.empty()
                && previous && !previous->usage_windows.empty()) {
                merged.usage_windows = previous->usage_windows;
            }
            // The subscription end date changes rarely and is not reported by
            // every response; retain the last known value when this update
            // carries none.
            if (merged.subscription_ends_at <= 0 && previous) {
                merged.subscription_ends_at = previous->subscription_ends_at;
            }

            auto snapshot = std::make_shared<const protocols::RateLimitInfo>(
                std::move(merged));
            if (answered_request) {
                core::utils::atomic_store_release(last_response_rate_limit_snapshot_, snapshot);
                rate_limit_revision_.fetch_add(1, std::memory_order_acq_rel);
            }
            store_last_rate_limit_snapshot(std::move(snapshot));
        } catch (...) {
            // OOM: silently retain the previous snapshot.
        }
    }

private:
    using TokenUsageSnapshotPtr = std::shared_ptr<const TokenUsage>;
    using RateLimitSnapshotPtr = std::shared_ptr<const protocols::RateLimitInfo>;

    [[nodiscard]] RateLimitSnapshotPtr load_last_rate_limit_snapshot() const noexcept {
        return core::utils::atomic_load_acquire(last_rate_limit_snapshot_);
    }

    void store_last_rate_limit_snapshot(RateLimitSnapshotPtr snapshot) noexcept {
        core::utils::atomic_store_release(last_rate_limit_snapshot_, std::move(snapshot));
    }

    [[nodiscard]] TokenUsageSnapshotPtr load_last_usage_snapshot() const noexcept {
        return core::utils::atomic_load_acquire(last_usage_snapshot_);
    }

    void store_last_usage_snapshot(TokenUsageSnapshotPtr snapshot) noexcept {
        core::utils::atomic_store_release(last_usage_snapshot_, std::move(snapshot));
    }

    core::utils::AtomicSharedPtr<const TokenUsage> last_usage_snapshot_{
        std::make_shared<const TokenUsage>()};

    // Immutable snapshot of the last rate-limit response.  Written by the
    // streaming thread via set_last_rate_limit_info(); read lock-free by the
    // render thread via get_last_rate_limit_info().
    core::utils::AtomicSharedPtr<const protocols::RateLimitInfo> last_rate_limit_snapshot_{
        std::make_shared<const protocols::RateLimitInfo>()};
    // The last report that answered a model request, and how many came.
    core::utils::AtomicSharedPtr<const protocols::RateLimitInfo> last_response_rate_limit_snapshot_{
        std::make_shared<const protocols::RateLimitInfo>()};
    std::atomic<std::uint64_t> rate_limit_revision_{0};

    std::mutex quota_read_mutex_;
    std::uint64_t quota_read_generation_ = 0; // guarded by quota_read_mutex_
    std::atomic<std::uint32_t> quota_reads_in_flight_{0};
    std::atomic<QuotaReadState> quota_read_outcome_{QuotaReadState::NotRead};
};

} // namespace core::llm
