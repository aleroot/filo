#pragma once

#include "core/llm/HttpLLMProvider.hpp"

#include <chrono>

namespace test_support {

/// The default number of retries without its waits, which are seconds long.
inline core::llm::HttpStreamTransportOptions quick_retries() {
    core::llm::HttpStreamTransportOptions options;
    options.retries.initial_backoff = std::chrono::milliseconds(1);
    options.retries.minimum_delay = std::chrono::milliseconds(0);
    return options;
}

} // namespace test_support
