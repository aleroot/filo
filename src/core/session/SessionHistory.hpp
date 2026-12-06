#pragma once

#include "ExecutionJournal.hpp"
#include "SessionData.hpp"

#include <span>
#include <string>
#include <vector>

namespace core::session {

/**
 * A saved conversation as it happened, not as it was last compacted.
 *
 * Compaction replaces the messages a session file keeps with a summary, so the
 * file alone can no longer show what was said before it: of 368 saved sessions
 * 40 had been compacted, one keeping 8 of the 130 messages it had exchanged.
 * The execution journal recorded every one of them as it was made. These
 * functions rebuild the conversation from it, so the `conversation` reader,
 * `#` digests and session search all see the same, complete history and number
 * its messages identically.
 */

/**
 * Replays the main agent's records of a journal (other actors are delegated
 * agents with their own conversations):
 *   - `message` appends;
 *   - `rewind` drops the turn the user took back, from their last prompt on;
 *   - `resume` seeds the conversation with the snapshot it restored, when the
 *     journal holds nothing before it (later resumes name only a count);
 *   - `detach` ... `reattach` sets aside the independent request in between
 *     (such as a review unit), whose messages belong to no conversation turn.
 * Compaction, `clear` and handoff records change nothing: what came before
 * them stays part of what happened in the session.
 *
 * With @p tool_output, a tool message recorded by reference to its
 * `tool_result` (`"content_in":"tool_result"`) gets that result back.
 */
[[nodiscard]] std::vector<core::llm::Message> replay_journal(std::span<const std::string> records,
                                                             bool tool_output = false);

/**
 * @p session with the journal's record of its conversation in place of the
 * messages its file kept, when that record has at least as many of the
 * user's prompts and at least as many messages. Otherwise (no journal, or one that began after the session had
 * already run, before journals were written) @p session as saved.
 */
[[nodiscard]] SessionData with_recorded_history(SessionData session,
                                                const ExecutionJournal& journal,
                                                bool tool_output = false);

} // namespace core::session
