#pragma once

#include "../session/RecurringPrompts.hpp"
#include "../session/SessionStore.hpp"

#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace core::memory {

/// A bounded, store-wide view of working preferences. The cache holds evidence
/// identifiers only. Prompt, tool and audit all use the same projection.
class UserInsights {
public:
    UserInsights(core::session::SessionStore sessions, std::filesystem::path store);

    using Requests = std::vector<core::session::RecurringPrompt>;
    [[nodiscard]] Requests requests(std::span<const std::string> hidden = {}) const;
    struct Card {
        std::string general;
        core::session::WorkflowHints workflows;
        std::size_t bytes = 0;
    };
    [[nodiscard]] Card card(std::span<const std::string> hidden, std::size_t budget) const;
    [[nodiscard]] std::string prompt_block(std::span<const std::string> hidden,
                                           std::size_t budget) const;
    [[nodiscard]] std::string audit(std::span<const std::string> hidden) const;
    /// True once the initial scan has published a snapshot, even an empty one.
    [[nodiscard]] bool ready() const;
    void refresh() const;

private:
    struct Snapshot;
    std::shared_ptr<Snapshot> snapshot_;
    core::session::SessionStore sessions_;
    std::filesystem::path store_;
    std::filesystem::path cache_;
};

} // namespace core::memory
