#include "PromptCacheRenewal.hpp"

#include "../utils/StringUtils.hpp"

#include <exception>
#include <utility>

namespace core::agent {

PromptCacheRefresh replay_to_first_output(core::llm::LLMProvider& worker,
                                          const core::llm::ChatRequest& request) {
    bool answered = false;
    std::string error;
    try {
        auto unthreaded = request;
        unthreaded.continuation_scope.clear();
        worker.stream_response(unthreaded, [&](const core::llm::StreamChunk& chunk) {
            if (chunk.is_final) {
                if (chunk.is_error && !answered) {
                    error = core::utils::str::trim_ascii_copy(chunk.content);
                }
                return;
            }
            // The first output proves the prompt was read.
            if (!answered
                && (!chunk.content.empty() || !chunk.reasoning_content.empty()
                    || !chunk.tools.empty())) {
                answered = true;
                worker.cancel();
            }
        });
    } catch (const std::exception& e) {
        if (!answered) error = e.what();
    } catch (...) {
        if (!answered) error = "unknown provider error";
    }
    return PromptCacheRefresh{
        .refreshed = error.empty(),
        .usage = worker.get_last_usage(),
        .error = std::move(error),
    };
}

} // namespace core::agent
