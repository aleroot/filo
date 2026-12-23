#pragma once

#include "GoalGraph.hpp"

#include <string>
#include <string_view>

namespace core::goal {

/// Adds what the host observed of @p node's current attempt to its evidence.
/// Earlier attempts stay: their changes are still in the workspace, and a
/// retry's diff holds only what it added. The oldest part goes first when the
/// whole outgrows Node::kMaxEvidenceChars.
void append_attempt(Node& node, std::string_view evidence);

/// The evidence of every step @p verify_id builds on, nearest first.
[[nodiscard]] std::string evidence_behind(const GoalGraph& graph, NodeId verify_id);

} // namespace core::goal
