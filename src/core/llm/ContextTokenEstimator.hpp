#pragma once

#include <cstddef>
#include <string_view>
#include <vector>

namespace core::llm {
struct Message;

/// Optional provider capability; transport implementations need not estimate
/// model context. Consumers discover it like ModelCatalogDiscoverable.
class ContextTokenEstimator {
public:
    virtual ~ContextTokenEstimator() = default;
    /// Tokens @p messages would take in a request for @p model, counting only
    /// what such a request carries, without its tools.
    [[nodiscard]] virtual std::size_t estimate_context_tokens(
        const std::vector<Message>& messages, std::string_view model) const noexcept = 0;
};
} // namespace core::llm
