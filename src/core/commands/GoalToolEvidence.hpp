#pragma once

#include "core/goal/WorkEvidence.hpp"
#include "core/llm/Models.hpp"

namespace core::commands {

/// Records a finished tool call as goal evidence: a command with its result,
/// or a file edit that went through. Other tools leave no evidence.
void record_tool_evidence(core::goal::WorkEvidence& evidence,
                          const core::llm::ToolCall& call,
                          const core::llm::Message& result);

} // namespace core::commands
