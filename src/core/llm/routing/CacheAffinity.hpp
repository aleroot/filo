#pragma once

#include "PolicyConfig.hpp"

#include <chrono>
#include <string>
#include <string_view>
#include <vector>

namespace core::llm::routing {

/// The route that holds a conversation's prompt cache: who served its last
/// request, in which turn, and how long that cache lives.
struct CacheAffinity {
    std::string provider;
    std::string model;
    /// The agent turn of the last request (ChatRequest::transport_turn_id).
    std::string turn;
    /// When the last request started: providers count the lifetime from there.
    std::chrono::system_clock::time_point last_used;
    /// Zero when the provider keeps no billed cache.
    std::chrono::seconds ttl{0};
};

/// Puts the conversation's cached route first in @p chain, so a routed
/// conversation keeps reading its prompt cache instead of re-sending the whole
/// context to another provider. A switch costs that whole context at the new
/// provider's full (or cache-write) price, which routing between similar
/// models rarely saves.
///
///  * Within one turn the route is pinned even when the rule now matching
///    would not list it: a tool step must not change provider because tool
///    results appeared or a latency sample moved.
///  * In a later turn the route is kept only while its cache is warm and the
///    matched rule still lists it, so a rule that asks for another tier wins.
///
/// The rest of the chain keeps its order and still serves as fallback when the
/// cached route fails. @p chain entries must carry their resolved model.
void prefer_cached_route(std::vector<RouteDecision>& chain,
                         const CacheAffinity& affinity,
                         std::string_view turn,
                         std::chrono::system_clock::time_point now);

} // namespace core::llm::routing
