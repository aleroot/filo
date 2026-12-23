#include "EvidenceTrail.hpp"

#include "../utils/Utf8.hpp"

#include <algorithm>
#include <cstddef>
#include <format>
#include <vector>

namespace core::goal {

namespace {

constexpr std::size_t kMaxTrailBytes = 32 * 1024;

} // namespace

void append_attempt(Node& node, std::string_view evidence) {
    if (evidence.empty()) return;
    if (!node.evidence.empty()) node.evidence += '\n';
    node.evidence += std::format("Attempt {}\n", node.attempts);
    node.evidence += evidence;
    node.evidence = core::utils::utf8::keep_end(node.evidence, Node::kMaxEvidenceChars);
}

std::string evidence_behind(const GoalGraph& graph, NodeId verify_id) {
    std::vector<NodeId> found;
    const auto visit = [&found](NodeId id) {
        if (id != kInvalidNodeId && !std::ranges::contains(found, id)) found.push_back(id);
    };
    if (const Node* verify = graph.node(verify_id)) visit(verify->retry_target);
    for (const Edge& edge : graph.in_edges(verify_id)) visit(edge.from);

    std::string out;
    std::size_t omitted = 0;
    for (std::size_t i = 0; i < found.size(); ++i) {  // found grows as it is walked
        const Node* node = graph.node(found[i]);
        if (node == nullptr) continue;
        for (const Edge& edge : graph.in_edges(node->id)) visit(edge.from);
        if (node->evidence.empty()) continue;
        std::string part = std::format("== Step \"{}\" ==\n", node->name);
        part += node->evidence;
        if (!part.ends_with('\n')) part += '\n';
        if (out.size() + part.size() > kMaxTrailBytes) {
            ++omitted;
            continue;
        }
        out += part;
    }
    if (omitted > 0) out += std::format("({} more step(s) left out for length)\n", omitted);
    return out;
}

} // namespace core::goal
