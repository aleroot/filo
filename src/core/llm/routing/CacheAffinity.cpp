#include "CacheAffinity.hpp"

#include <algorithm>
#include <format>

namespace core::llm::routing {

void prefer_cached_route(std::vector<RouteDecision>& chain,
                         const CacheAffinity& affinity,
                         std::string_view turn,
                         std::chrono::system_clock::time_point now) {
    if (chain.empty() || affinity.provider.empty()) return;

    const bool same_turn = !turn.empty() && turn == affinity.turn;
    const bool warm = affinity.ttl.count() > 0 && now >= affinity.last_used
        && now - affinity.last_used < affinity.ttl;
    if (!same_turn && !warm) return;

    const auto cached = std::ranges::find_if(chain, [&](const RouteDecision& decision) {
        return decision.provider == affinity.provider && decision.model == affinity.model;
    });
    if (cached == chain.begin()) return;

    if (cached != chain.end()) {
        auto kept = std::move(*cached);
        chain.erase(cached);
        kept.reason = std::format("kept for its warm prompt cache; {}", kept.reason);
        chain.insert(chain.begin(), std::move(kept));
        return;
    }
    if (!same_turn) return;

    // The matched rule no longer lists the route this turn started on. The
    // turn stays on it all the same; the rule's own candidates follow as
    // fallback.
    RouteDecision kept = chain.front();
    kept.provider = affinity.provider;
    kept.model = affinity.model;
    kept.reason = "kept for this turn: switching would re-send the whole context";
    chain.insert(chain.begin(), std::move(kept));
}

} // namespace core::llm::routing
