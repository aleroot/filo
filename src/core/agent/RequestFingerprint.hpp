#pragma once

#include "../llm/Models.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace core::agent {

/// A request reduced to hashes of the parts a provider's prompt cache keys
/// on, in wire order: settings, tools, system prompt, messages. Comparing two
/// consecutive requests of one conversation shows which part changed when the
/// second one missed the cache. Hashes compare only within one process.
struct RequestFingerprint {
    /// Model, effort, output cap, sampling, response format, advisor, cache
    /// scope and service tier: what changes the request outside its text.
    std::uint64_t settings = 0;
    std::uint64_t tools = 0;
    /// One per prompt-plan layer (or legacy system message), named.
    std::vector<std::pair<std::string, std::uint64_t>> system;
    /// One per non-system message. A media part counts by its file or URL,
    /// not by its bytes.
    std::vector<std::uint64_t> messages;
};

[[nodiscard]] RequestFingerprint fingerprint(const core::llm::ChatRequest& request);

/// fingerprint(request), given @p tools_json: Serializer::serialize of a
/// request carrying only @p request's tools, when the caller has it already.
[[nodiscard]] RequestFingerprint fingerprint(const core::llm::ChatRequest& request,
                                             std::string_view tools_json);

/// The `request_prefix` journal record of @p current: its message count and,
/// against @p previous (the same conversation's last request, null for the
/// first), the messages it kept and the parts that changed. A request that
/// kept every earlier message and changed nothing else should read the whole
/// previous prompt from the cache, so a miss on it points at the wire or the
/// provider rather than at Filo.
[[nodiscard]] std::string describe_prefix_change(const RequestFingerprint* previous,
                                                 const RequestFingerprint& current);

} // namespace core::agent
