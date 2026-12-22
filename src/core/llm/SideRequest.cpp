#include "SideRequest.hpp"

#include "ProviderFactory.hpp"
#include "ProviderManager.hpp"
#include "../config/ConfigManager.hpp"
#include "../utils/DetachedWorkTracker.hpp"

#include <algorithm>
#include <condition_variable>
#include <exception>
#include <format>
#include <mutex>
#include <thread>

namespace core::llm {
namespace {

/// How long a stopped provider gets to unwind before it is abandoned.
constexpr auto kCancelGrace = std::chrono::milliseconds(2000);

struct Stream {
    std::mutex mutex;
    std::condition_variable finished;
    bool done = false;
    SideRequestOutcome outcome;
};

/// @p text cut to at most @p bytes, on a character boundary.
[[nodiscard]] std::size_t utf8_cut(std::string_view text, std::size_t bytes) {
    if (bytes >= text.size()) return text.size();
    while (bytes > 0 && (static_cast<unsigned char>(text[bytes]) & 0xC0) == 0x80) --bytes;
    return bytes;
}

} // namespace

std::shared_ptr<LLMProvider> parallel_instance(std::shared_ptr<LLMProvider> provider) {
    if (!provider) return provider;
    if (auto fork = provider->fork_for_parallel_request()) return fork;
    return provider;
}

std::expected<std::shared_ptr<LLMProvider>, std::string> side_request_provider(
    std::string_view name,
    const std::shared_ptr<LLMProvider>& session_provider,
    std::string_view session_provider_name) {
    if (name.empty() || name == session_provider_name) {
        if (!session_provider) return std::unexpected("The conversation has no provider.");
        return parallel_instance(session_provider);
    }
    const std::string key(name);
    std::shared_ptr<LLMProvider> shared;
    try {
        shared = ProviderManager::get_instance().get_provider(key);
    } catch (const std::exception&) {
    }
    if (shared) {
        if (auto fork = shared->fork_for_parallel_request()) return fork;
    }
    const auto& config = core::config::ConfigManager::get_instance().get_config();
    if (const auto it = config.providers.find(key); it != config.providers.end()) {
        if (auto created = ProviderFactory::create_provider(key, it->second)) return created;
    }
    if (shared) return shared;
    return std::unexpected(std::format("Provider '{}' is not available.", name));
}

SideRequestOutcome run_side_request(const std::shared_ptr<LLMProvider>& provider,
                                    ChatRequest request,
                                    const SideRequestOptions& options) {
    if (!provider) return {.error = "no provider", .failed = true};
    if (options.cancelled && options.cancelled()) return {.stopped = true};

    // The stream owns its state through a shared handle, so a provider that
    // never returns cannot reach freed memory after the caller moved on.
    auto stream = std::make_shared<Stream>();
    const auto max_output = options.max_output_bytes;
    std::thread worker(core::utils::DetachedWorkTracker::track(
        [stream, provider, max_output, request = std::move(request)] {
            try {
                provider->stream_response(request, [&](const StreamChunk& chunk) {
                    std::lock_guard lock(stream->mutex);
                    auto& outcome = stream->outcome;
                    if (chunk.reset_attempt) {
                        outcome.output.clear();
                        outcome.overflowed = false;
                        return;
                    }
                    if (chunk.is_error) {
                        outcome.failed = true;
                        outcome.error += chunk.content;
                        return;
                    }
                    outcome.terminal |= chunk.is_final;
                    if (chunk.speed) outcome.speed = chunk.speed->served;
                    outcome.called_tools |= !chunk.tools.empty();
                    if (outcome.overflowed) return;
                    const auto room = max_output - outcome.output.size();
                    const auto take = utf8_cut(chunk.content, room);
                    outcome.overflowed = take < chunk.content.size();
                    outcome.output.append(chunk.content, 0, take);
                });
            } catch (const std::exception& error) {
                std::lock_guard lock(stream->mutex);
                stream->outcome.failed = true;
                stream->outcome.error = error.what();
            } catch (...) {
                std::lock_guard lock(stream->mutex);
                stream->outcome.failed = true;
                stream->outcome.error = "unknown provider error";
            }
            {
                std::lock_guard lock(stream->mutex);
                stream->done = true;
            }
            stream->finished.notify_all();
        }));

    const auto deadline = std::chrono::steady_clock::now() + options.timeout;
    bool stopped = false;
    {
        std::unique_lock lock(stream->mutex);
        while (!stream->done) {
            if ((options.cancelled && options.cancelled())
                || std::chrono::steady_clock::now() >= deadline) {
                stopped = true;
                break;
            }
            stream->finished.wait_for(lock, std::chrono::milliseconds(25));
        }
    }
    bool settled = !stopped;
    if (stopped) {
        try {
            provider->cancel();
        } catch (const std::exception&) {
        }
        // A caller that asked for a short deadline must not then wait out a
        // long grace period.
        const auto grace = std::min<std::chrono::milliseconds>(options.timeout, kCancelGrace);
        std::unique_lock lock(stream->mutex);
        settled = stream->finished.wait_for(lock, grace, [&] { return stream->done; });
    }
    if (!settled) {
        worker.detach();
        return {.stopped = true, .settled = false};
    }
    worker.join();
    SideRequestOutcome outcome = std::move(stream->outcome);
    outcome.stopped = stopped;
    // Only a provider that returned may be read: should_estimate_cost() reads
    // state stream_response updates (RouterProvider).
    outcome.usage = provider->get_last_usage();
    outcome.estimate_cost = provider->should_estimate_cost();
    return outcome;
}

} // namespace core::llm
