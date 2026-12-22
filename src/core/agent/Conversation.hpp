#pragma once

/**
 * @file Conversation.hpp
 * @brief The messages of one conversation, and what tells its readers they changed.
 *
 * Two counters describe a conversation's history. Its revision changes with
 * every message: a summary or a cached request drafted at one revision no
 * longer describes another, so it is not applied. Its generation changes when
 * the conversation is cleared, rewound or replaced: a turn started on an
 * older generation stops instead of writing into a conversation it does not
 * belong to. Every mutation goes through this class, so neither counter can
 * be forgotten.
 *
 * Not synchronised: its owner guards it with the lock that also guards the
 * prompt built from it, so a request always reads one consistent snapshot.
 */

#include "../llm/Models.hpp"

#include <concepts>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace core::agent {

class Conversation {
public:
    using Messages = std::vector<core::llm::Message>;

    [[nodiscard]] const Messages& messages() const noexcept { return messages_; }
    /// What compaction replaced, condensed; empty before the first compaction.
    [[nodiscard]] const std::string& summary() const noexcept { return summary_; }
    [[nodiscard]] std::uint64_t revision() const noexcept { return revision_; }
    [[nodiscard]] std::uint64_t generation() const noexcept { return generation_; }

    /// Changes the messages in place, and returns what @p change returns.
    template <std::invocable<Messages&> Change>
    decltype(auto) edit(Change&& change) {
        ++revision_;
        return std::invoke(std::forward<Change>(change), messages_);
    }

    /// Changes what the messages carry beside what the model reads (the file
    /// changes a turn made, their review notes, the prompt size a request
    /// measured): no revision, so a summary drafted before still describes
    /// them.
    template <std::invocable<Messages&> Change>
    decltype(auto) annotate(Change&& change) {
        return std::invoke(std::forward<Change>(change), messages_);
    }

    void append(core::llm::Message message) {
        edit([&](Messages& messages) { messages.push_back(std::move(message)); });
    }

    /// Sets the leading system message, rebuilt from the session's settings
    /// whenever they change. No revision: it is derived from settings, not
    /// part of what a summary condenses or a draft describes.
    void set_system_prompt(std::string prompt);

    /// Something every request of the conversation carries changed (its
    /// session): what was drafted before no longer describes it.
    void invalidate() noexcept { ++revision_; }

    /// Condenses the conversation: only the system message stays, and
    /// @p summary stands for what compaction replaced; the messages it
    /// retains are appended after. The conversation goes on, and so do its
    /// turns.
    void compact(std::string summary);

    /// Drops the messages from @p first on. A rewound conversation is
    /// another one: turns of the old one stop.
    void rewind_to(std::size_t first);

    /// Starts over with @p messages and @p summary, as when the conversation
    /// is cleared or a saved one is loaded. Turns of the old one stop.
    void replace(Messages messages = {}, std::string summary = {});

private:
    Messages messages_;
    std::string summary_;
    std::uint64_t revision_ = 0;
    std::uint64_t generation_ = 0;
};

} // namespace core::agent
