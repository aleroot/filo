#pragma once

/**
 * @file ConversationIdentity.hpp
 * @brief Who a conversation is to the provider: its thread, cache and turn tree.
 */

#include <string>
#include <string_view>

namespace core::agent {

/// How a conversation names itself on the wire. A delegated worker owns its
/// own conversation, so it continues its own thread and keeps its own prompt
/// cache, while its turns stay attributed to the tree that spawned it.
struct ConversationIdentity {
    /// The delegated worker this conversation runs as; empty for the one the
    /// user talks to.
    std::string subagent_label;
    /// The scope the provider keeps this conversation's thread and cache
    /// under; empty when the session id serves.
    std::string conversation_scope;
    /// See Agent::set_prompt_cache_key.
    std::string prompt_cache_key;
    /// The thread and the turn that spawned this conversation; empty for the
    /// conversation the user started.
    std::string parent_thread_id;
    std::string parent_turn_id;
    /// The first turn of the tree this conversation belongs to.
    std::string root_turn_id;

    /// The scope, or @p session_id when none was set.
    [[nodiscard]] std::string scope_or(std::string_view session_id) const {
        return conversation_scope.empty() ? std::string(session_id) : conversation_scope;
    }

    /// The prompt cache key, else the scope, else @p session_id.
    [[nodiscard]] std::string cache_key_or(std::string_view session_id) const {
        return prompt_cache_key.empty() ? scope_or(session_id) : prompt_cache_key;
    }

    /// The first turn of a conversation is the root of its tree; a delegated
    /// worker keeps the root it inherited.
    void adopt_root_turn(std::string_view turn_id) {
        if (root_turn_id.empty()) root_turn_id = turn_id;
    }
};

} // namespace core::agent
