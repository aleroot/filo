#pragma once

#include "core/llm/Models.hpp"

#include <functional>

namespace test_support {

/// Answers a task worker's completion check (worker_completion) by keeping
/// the report, as a model whose report stands does. Fake providers in tests
/// about a worker's own requests call it first and record nothing when it
/// answered; tests/test_worker_completion.cpp covers the check itself.
[[nodiscard]] inline bool answer_completion_check(
    const core::llm::ChatRequest& request,
    const std::function<void(const core::llm::StreamChunk&)>& callback) {
    if (request.messages.empty()) return false;
    const auto& last = request.messages.back();
    if (last.role != "user" || !last.content.starts_with("[Completion check]")) return false;
    callback(core::llm::StreamChunk::make_content("REPORT_FINAL"));
    callback(core::llm::StreamChunk::make_final());
    return true;
}

} // namespace test_support
