#pragma once

/**
 * @file CompactionSummary.hpp
 * @brief The text a compacted conversation starts from.
 *
 * A compaction replaces the turns it condenses with one summary: the model's
 * own account, then what Filo keeps beside it word for word — the execution
 * record, the instructions of the skills in force, where the replaced turns
 * can still be read, and the files the conversation worked on as they are
 * now. Each part is a titled section, so a provider's native checkpoint can
 * later keep only the ones it lacks.
 */

#include "../llm/Models.hpp"

#include <span>
#include <string>
#include <string_view>

namespace core::agent {

/// The instructions of the Agent Skills the conversation activated, each
/// block once, verbatim.
[[nodiscard]] std::string collect_active_skill_context(std::span<const core::llm::Message> messages);

/// The parts of a compacted conversation's summary. An empty part is left out.
struct CompactedSummary {
    /// The model's account of the replaced turns.
    std::string_view summary;
    std::string_view execution_record;
    std::string_view skill_context;
    /// The session whose journal keeps the replaced turns word for word;
    /// empty when none does.
    std::string_view journal_session_id;
    /// The files the conversation worked on, read from disk now.
    std::string_view current_files;
};

[[nodiscard]] std::string compose_compacted_summary(const CompactedSummary& parts);

/// What a compacted conversation still needs beside the provider's own
/// checkpoint, which already condenses the turns: the skill instructions in
/// force, verbatim, and where the replaced turns can be read. The summary,
/// execution record and files would repeat the checkpoint (codex-rs
/// compact_remote_v2.rs sends only the retained user messages and it).
[[nodiscard]] std::string checkpoint_companion_sections(std::string_view summary);

} // namespace core::agent
