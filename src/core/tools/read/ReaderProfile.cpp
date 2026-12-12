#include "ReaderProfile.hpp"
#include "ReadTypes.hpp"

#include "core/logging/Logger.hpp"

#include <mutex>
#include <optional>
#include <string>

namespace core::tools::read {
namespace {

using core::llm::routing::PolicyDefinition;
using core::llm::routing::RouteCandidate;
using core::llm::routing::RouterConfig;

[[nodiscard]] bool usable(const RouteCandidate& candidate) noexcept {
    return !candidate.provider.empty() && !candidate.model.empty();
}

/// Mirrors RouterEngine's default-policy selection ("named default, else any
/// policy") but deterministically: unordered_map iteration order is
/// unspecified, so ties resolve to the lexicographically smallest name.
[[nodiscard]] std::optional<std::string> active_policy_name(const RouterConfig& router) {
    if (!router.default_policy.empty() && router.policies.contains(router.default_policy))
        return router.default_policy;
    std::optional<std::string> smallest;
    for (const auto& [name, policy] : router.policies) {
        static_cast<void>(policy);
        if (!smallest || name < *smallest) smallest = name;
    }
    return smallest;
}

/// First candidate explicitly pinned "fast", across policy defaults and rules
/// in declaration order. Only an explicit pin counts: an unpinned candidate
/// says nothing about cost, and Filo's built-in policy lists providers the
/// user may not even have an account for.
[[nodiscard]] const RouteCandidate* fast_tier_candidate(const PolicyDefinition& policy) noexcept {
    for (const auto& candidate : policy.defaults)
        if (usable(candidate) && candidate.tier == "fast") return &candidate;
    for (const auto& rule : policy.rules)
        for (const auto& candidate : rule.candidates)
            if (usable(candidate) && candidate.tier == "fast") return &candidate;
    return nullptr;
}

} // namespace

std::expected<ReaderProfileSelection, std::string>
resolve_reader_profile(const core::config::AppConfig& config) {
    std::string effort;
    if (const auto it = config.subagents.find(std::string(kReaderProfile));
        it != config.subagents.end()) {
        const auto& profile = it->second;
        effort = profile.reasoning_effort.value_or("");
        // One request answers a question, with no conversation to avoid and
        // nothing to retry on: the reader takes only its own model.
        if ((profile.alternatives && !profile.alternatives->empty()) || profile.avoid_conversation) {
            static std::once_flag announced;
            std::call_once(announced, [] {
                core::logging::warn("subagents.reader uses only its provider and model; "
                                    "alternatives and avoid_conversation are ignored");
            });
        }
        if (profile.enabled.value_or(true)
            && !profile.provider.empty() && !profile.model.empty()) {
            return ReaderProfileSelection{profile.provider, profile.model, std::move(effort)};
        }
    }
    if (const auto name = active_policy_name(config.router)) {
        const auto& policy = config.router.policies.at(*name);
        if (const RouteCandidate* candidate = fast_tier_candidate(policy))
            return ReaderProfileSelection{candidate->provider, candidate->model, std::move(effort)};
    }
    return std::unexpected(
        "Configure subagents.reader.provider and model, or pin a fast-tier "
        "candidate in a routing policy, to enable question answering.");
}

} // namespace core::tools::read
